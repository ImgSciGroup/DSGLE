"""Time embeddings, latent-state memory, and the velocity field."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import get_valid_groups
from .mamba import GlobalMamba, WindowMamba


def get_timestep_embedding(t, embedding_dim=32, device='cuda'):
    """Construct the original sinusoidal time embedding on the requested device."""
    half_dim = embedding_dim // 2
    emb = np.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=device) * -emb)
    emb = t.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1), mode='constant')
    return emb


class LatentMemoryModule(nn.Module):
    """Add a learned memory of the change between consecutive latent states."""
    def __init__(self, latent_dim=39):
        super().__init__()
        self.memory_conv = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1),
            nn.GroupNorm(get_valid_groups(latent_dim), latent_dim), nn.GELU(),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1), nn.Tanh())
        nn.init.kaiming_normal_(self.memory_conv[0].weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.memory_conv[-2].weight, mode='fan_out', nonlinearity='relu')

    def forward(self, S_current, S_prev):

        delta = S_current - S_prev
        memory_feat = self.memory_conv(delta)
        S_out = S_current + memory_feat
        return S_out


class TimeModulatedVelocityEvolver(nn.Module):
    """Predict velocity through global Mamba, local scans, and residual features."""
    def __init__(self, latent_dim=39, d_state=32, expand=2, time_dim=32, patch_size=2):
        super().__init__()
        self.latent_dim = latent_dim
        self.time_dim = time_dim
        self.patch_size = patch_size

        self.time_mlp = nn.Sequential(nn.Linear(time_dim, 64), nn.SiLU(), nn.Linear(64, latent_dim))

        self.patch_dim = latent_dim * (patch_size**2)
        self.global_input_proj_s = nn.Linear(self.patch_dim, latent_dim)
        self.global_input_proj_c = nn.Linear(self.patch_dim, latent_dim)
        self.global_norm_s = nn.LayerNorm(latent_dim)
        self.global_norm_c = nn.LayerNorm(latent_dim)

        self.mamba = GlobalMamba(d_model=latent_dim, d_state=d_state, expand=expand)
        self.global_velocity_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * (patch_size**2)), nn.Tanh())

        self.local_adaptive_scan = WindowMamba(dim=latent_dim, window_size=3, d_state=16, expand=2)

        residual_in_channels = 2 * latent_dim + time_dim
        self.residual_branch = nn.Sequential(
            # Depthwise 3x3
            nn.Conv2d(residual_in_channels,
                      residual_in_channels,
                      kernel_size=3,
                      padding=1,
                      groups=residual_in_channels),
            nn.GroupNorm(get_valid_groups(residual_in_channels), residual_in_channels),
            nn.GELU(),
            # Pointwise 1x1
            nn.Conv2d(residual_in_channels, 64, kernel_size=1),
            nn.GroupNorm(get_valid_groups(64), 64),
            nn.GELU(),
            # Final 1x1
            nn.Conv2d(64, latent_dim, kernel_size=1),
            nn.Tanh())

        self.residual_beta = nn.Parameter(torch.tensor(1.0))

        self.velocity_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, S_t, cond_feat, t_emb):
        from einops import rearrange

        B, D, H, W = S_t.shape
        p = self.patch_size

        assert H % p == 0 and W % p == 0, f"Image size ({H}, {W}) must be divisible by patch size {p}"
        assert (H // p) == (W // p), \
            f"GlobalMamba currently requires a square patch grid, got {(H // p)}x{(W // p)} from image size ({H}, {W})"
        assert cond_feat.shape == S_t.shape, \
            f"Condition feature shape must match latent state shape, got cond={tuple(cond_feat.shape)}, latent={tuple(S_t.shape)}"
        assert t_emb.dim() == 2 and t_emb.shape[0] == B and t_emb.shape[1] == self.time_dim, \
            f"Expected time embedding shape [B, {self.time_dim}], got {tuple(t_emb.shape)}"

        S_t_enhanced = S_t
        C_t_enhanced = cond_feat

        t_emb_expanded = t_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        time_bias = self.time_mlp(t_emb).unsqueeze(1)

        S_patch = rearrange(S_t_enhanced, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)', p1=p, p2=p)
        C_patch = rearrange(C_t_enhanced, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)', p1=p, p2=p)

        mamba_input_s = self.global_input_proj_s(S_patch)
        mamba_input_s = self.global_norm_s(mamba_input_s)
        mamba_input_s = mamba_input_s + time_bias

        mamba_input_c = self.global_input_proj_c(C_patch)
        mamba_input_c = self.global_norm_c(mamba_input_c)
        mamba_input_c = mamba_input_c + time_bias

        mamba_out = self.mamba(mamba_input_s, mamba_input_c)

        velocity_patch = self.global_velocity_proj(mamba_out)
        v_global = rearrange(velocity_patch,
                             'b (h w) (d p1 p2) -> b d (h p1) (w p2)',
                             h=H // p,
                             w=W // p,
                             p1=p,
                             p2=p)

        v_enhanced = self.local_adaptive_scan(v_global)

        all_feat = torch.cat([S_t_enhanced, cond_feat, t_emb_expanded], dim=1)
        v_residual = self.residual_branch(all_feat)

        v = v_enhanced + self.residual_beta * v_residual

        return v * self.velocity_scale
