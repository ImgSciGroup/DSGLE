"""SAR-guided condition initialization and time-scaled residual updates."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import get_valid_groups


class SARGuidedConditionEvolver(nn.Module):
    """Filter-guided residual condition update.

    The condition state is updated from a fixed filter-response residual rather
    than feature-level similarity. This keeps the module explicit and compact:

        E_t = F(S_t) - F(P(S_sar))
        T_t = TimeMLP([t, 1-t])
        I_t = E_t * P(S_sar)
        C_{t+1} = C_t + dt * T_t * Psi([C_t, E_t, P(S_sar), I_t])
    """
    def __init__(self, latent_dim=39, sar_state_dim=13, cond_dim=39):
        super().__init__()
        self.cond_dim = cond_dim
        self.sar_state_dim = sar_state_dim
        self.latent_dim = latent_dim

        self.sar_proj = nn.Conv2d(sar_state_dim, cond_dim, kernel_size=1)

        self.init_proj = nn.Sequential(nn.Conv2d(sar_state_dim, 64, kernel_size=3, padding=1),
                                       nn.GroupNorm(get_valid_groups(64), 64), nn.GELU(),
                                       nn.Conv2d(64, cond_dim, kernel_size=1))

        self.time_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(),
                                      nn.Linear(cond_dim, cond_dim), nn.Sigmoid())

        # Sobel magnitude + high-pass response -> compact structural residual
        self.response_proj = nn.Sequential(nn.Conv2d(cond_dim * 2, cond_dim, kernel_size=1),
                                           nn.GroupNorm(get_valid_groups(cond_dim), cond_dim),
                                           nn.GELU())

        update_in_channels = cond_dim * 4  # C_prev, filter residual, SAR projection, explicit interaction
        self.update_net = nn.Sequential(nn.Conv2d(update_in_channels, cond_dim, kernel_size=1),
                                        nn.Tanh())

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer("sobel_x_kernel", sobel_x)
        self.register_buffer("sobel_y_kernel", sobel_y)

    def initialize_condition(self, fusion_gate, S_sar):
        assert fusion_gate.shape == S_sar.shape, \
            f"Gate/SAR state shape mismatch: gate={tuple(fusion_gate.shape)}, S_sar={tuple(S_sar.shape)}"
        assert S_sar.dim() == 4 and S_sar.shape[1] == self.sar_state_dim, \
            f"Expected S_sar shape [B, {self.sar_state_dim}, H, W], got {tuple(S_sar.shape)}"
        return self.init_proj(fusion_gate * S_sar)

    def _depthwise_filter(self, x, kernel):
        C = x.shape[1]
        weight = kernel.to(dtype=x.dtype, device=x.device).repeat(C, 1, 1, 1)
        return F.conv2d(x, weight, padding=1, groups=C)

    def filter_response(self, x):
        eps = 1e-6
        grad_x = self._depthwise_filter(x, self.sobel_x_kernel)
        grad_y = self._depthwise_filter(x, self.sobel_y_kernel)
        sobel_mag = torch.sqrt(grad_x**2 + grad_y**2 + eps)

        low_freq = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high_pass = x - low_freq

        return self.response_proj(torch.cat([sobel_mag, high_pass], dim=1))

    def forward(self, C_prev, S_next, S_sar, dt=None, t=None):
        assert C_prev.shape == S_next.shape, \
            f"Condition/latent shape mismatch: C_prev={tuple(C_prev.shape)}, S_next={tuple(S_next.shape)}"
        assert S_sar.dim() == 4 and S_sar.shape[1] == self.sar_state_dim, \
            f"Expected S_sar shape [B, {self.sar_state_dim}, H, W], got {tuple(S_sar.shape)}"
        assert S_sar.shape[0] == C_prev.shape[0] and S_sar.shape[2:] == C_prev.shape[2:], \
            f"SAR/condition spatial mismatch: S_sar={tuple(S_sar.shape)}, C_prev={tuple(C_prev.shape)}"
        if t is not None:
            assert t.dim() == 1 and t.shape[0] == C_prev.shape[0], \
                f"Expected normalized time shape [B], got {tuple(t.shape)}"

        Ssar_proj = self.sar_proj(S_sar)

        latent_response = self.filter_response(S_next)
        sar_response = self.filter_response(Ssar_proj)
        filter_residual = latent_response - sar_response

        interaction = filter_residual * Ssar_proj
        update_feat = torch.cat([C_prev, filter_residual, Ssar_proj, interaction], dim=1)
        delta_C = self.update_net(update_feat)

        if t is None:
            time_scale = 1.0
        else:
            current_progress = t.clamp(0.0, 1.0)
            remaining_progress = (1.0 - current_progress).clamp(0.0, 1.0)
            time_control = torch.stack([current_progress, remaining_progress], dim=1)
            time_scale = self.time_mlp(time_control).unsqueeze(-1).unsqueeze(-1)

        dt_scale = 1.0 if dt is None else dt
        C_next = C_prev + dt_scale * time_scale * delta_C

        return C_next
