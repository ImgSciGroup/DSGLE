"""Native Mamba scan blocks, imported only when a block is constructed."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import get_valid_groups


class VMambaBlock(nn.Module):
    """Mamba sequence block with condition modulation and residual gating."""
    def __init__(self, d_model, d_state=32, expand=2):
        super().__init__()
        from mamba_ssm import Mamba

        self.d_model = d_model
        self.d_inner = int(d_model * expand)

        self.norm_in = nn.LayerNorm(d_model)
        self.proj_in = nn.Linear(d_model, self.d_inner * 2)

        self.mamba = Mamba(d_model=self.d_inner, d_state=d_state, expand=1)

        self.condition_modulator = nn.Sequential(nn.Linear(d_model, self.d_inner), nn.Sigmoid())

        self.norm_out = nn.LayerNorm(self.d_inner)
        self.gate = nn.Sequential(nn.Linear(d_model, self.d_inner), nn.SiLU())
        self.proj_out = nn.Linear(self.d_inner, d_model)

    def forward(self, x, cond=None):
        res = x

        x = self.norm_in(x)
        x, z = self.proj_in(x).chunk(2, dim=-1)
        x = F.silu(x)

        x = self.mamba(x)

        if cond is not None:
            cond_gate = self.condition_modulator(cond)
            x = x * cond_gate

        x = self.norm_out(x)
        gate = self.gate(res)
        x = x * gate * F.silu(z)

        x = self.proj_out(x)
        x = x + res

        return x


class GlobalMamba(nn.Module):
    """Combine four spatial scan directions with condition-dependent routing."""
    def __init__(self, d_model, d_state=16, expand=1, **kwargs):
        super().__init__()
        self.d_model = d_model

        self.mamba = VMambaBlock(d_model, d_state, expand)

        self.router = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 4))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_s, x_c):
        B, L, D = x_s.shape
        H = W = int(L**0.5)
        assert H * W == L, "Input must be square spatial dimensions"

        route = self.router(x_c)
        route = torch.softmax(route, dim=-1)

        x_s_dirs = [x_s]
        x_c_dirs = [x_c]

        x_s_dirs.append(torch.flip(x_s, dims=[1]))
        x_c_dirs.append(torch.flip(x_c, dims=[1]))

        x_s_up = x_s.view(B, H, W, D).transpose(1, 2).reshape(B, L, D)
        x_c_up = x_c.view(B, H, W, D).transpose(1, 2).reshape(B, L, D)
        x_s_dirs.append(x_s_up)
        x_c_dirs.append(x_c_up)

        x_s_down = torch.flip(x_s.view(B, H, W, D), dims=[2]).reshape(B, L, D)
        x_c_down = torch.flip(x_c.view(B, H, W, D), dims=[2]).reshape(B, L, D)
        x_s_dirs.append(x_s_down)
        x_c_dirs.append(x_c_down)

        x_s_cat = torch.cat(x_s_dirs, dim=0)
        x_c_cat = torch.cat(x_c_dirs, dim=0)

        out_s_cat = self.mamba(x_s_cat, x_c_cat)

        out_s_fwd = out_s_cat[0 * B:1 * B]
        out_s_bwd = out_s_cat[1 * B:2 * B]
        out_s_up = out_s_cat[2 * B:3 * B]
        out_s_down = out_s_cat[3 * B:4 * B]

        out_s_backward = torch.flip(out_s_bwd, dims=[1])

        out_s_up = out_s_up.view(B, W, H, D).transpose(1, 2).reshape(B, L, D)

        out_s_down = out_s_down.view(B, W, H, D).transpose(1, 2).reshape(B, L, D)
        out_s_down = torch.flip(out_s_down.view(B, H, W, D), dims=[2]).reshape(B, L, D)

        out = (route[..., 0:1] * out_s_fwd + route[..., 1:2] * out_s_backward +
               route[..., 2:3] * out_s_up + route[..., 3:4] * out_s_down)
        out = self.norm(out)

        return out


class WindowMamba(nn.Module):
    """Average four fixed scan orders over three-by-three spatial windows."""
    def __init__(self, dim, window_size=3, d_state=16, expand=2):
        super().__init__()
        from mamba_ssm import Mamba

        self.dim = dim

        self.mamba = Mamba(d_model=dim, d_state=d_state, expand=expand)

        self.norm = nn.GroupNorm(get_valid_groups(dim), dim)

        self.scan_orders = [
            torch.tensor([1 - 1, 2 - 1, 4 - 1, 7 - 1, 5 - 1, 3 - 1, 6 - 1, 8 - 1, 9 - 1]),
            torch.tensor([3 - 1, 6 - 1, 2 - 1, 1 - 1, 5 - 1, 9 - 1, 8 - 1, 4 - 1, 7 - 1]),
            torch.tensor([9 - 1, 8 - 1, 6 - 1, 3 - 1, 5 - 1, 7 - 1, 4 - 1, 2 - 1, 1 - 1]),
            torch.tensor([7 - 1, 4 - 1, 8 - 1, 9 - 1, 5 - 1, 1 - 1, 2 - 1, 6 - 1, 3 - 1]),
        ]

    def forward(self, x):
        B, D, H, W = x.shape
        window_size = 3

        pad_h = (window_size - H % window_size) % window_size
        pad_w = (window_size - W % window_size) % window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            _, _, H_pad, W_pad = x.shape
        else:
            H_pad, W_pad = H, W

        nH = H_pad // window_size
        nW = W_pad // window_size

        x_reshaped = x.reshape(B, D, nH, window_size, nW, window_size)

        x_window = x_reshaped.permute(0, 2, 4, 3, 5, 1)  # (B, nH, nW, window_h, window_w, D)
        x_window = x_window.reshape(B, nH, nW, window_size * window_size, D)  # (B, nH, nW, 9, D)

        all_outs = []
        for order_idx, order in enumerate(self.scan_orders):
            reorder_idx = order.to(x.device)

            x_reordered = x_window[..., reorder_idx, :]

            L = nH * nW * 9
            x_seq = x_reordered.reshape(B, L, D)

            out_seq = self.mamba(x_seq)

            out_window = out_seq.reshape(B, nH, nW, 9, D)

            inv_idx = torch.argsort(reorder_idx)
            out_window_orig = out_window[..., inv_idx, :]

            # Retain the original window-to-image reconstruction order.
            out_full = out_window_orig.permute(0, 3, 1, 2, 4).reshape(B, D, H_pad, W_pad)

            all_outs.append(out_full)

        scan_out = torch.stack(all_outs, dim=0).mean(dim=0)

        if pad_h > 0 or pad_w > 0:
            scan_out = scan_out[:, :, :H, :W]

        out = self.norm(x[:, :, :H, :W] + scan_out)

        return out
