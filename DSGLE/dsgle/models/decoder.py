"""Residual texture decoder for restored optical imagery."""

import torch.nn as nn

from .common import SEBlock, get_valid_groups


class ResidualTextureDecoder(nn.Module):
    """Decode the final latent state with residual texture convolutions."""
    def __init__(self, latent_dim=39, opt_channels=13, mid_dim=64):
        super().__init__()

        self.input_proj = nn.Sequential(nn.Conv2d(latent_dim, mid_dim, kernel_size=3, padding=1),
                                        nn.GroupNorm(get_valid_groups(mid_dim), mid_dim), nn.GELU())

        self.depthwise1 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=mid_dim),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=1),  # Pointwise
            nn.GroupNorm(get_valid_groups(mid_dim), mid_dim),
            nn.GELU())

        self.dilated_conv = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=2, dilation=2, groups=mid_dim),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=1),  # Pointwise
            nn.GroupNorm(get_valid_groups(mid_dim), mid_dim),
            nn.GELU())

        self.depthwise2 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=mid_dim),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=1),  # Pointwise
            nn.GroupNorm(get_valid_groups(mid_dim), mid_dim),
            nn.GELU())

        self.se = SEBlock(mid_dim)

        self.output_conv = nn.Conv2d(mid_dim, opt_channels, kernel_size=3, padding=1)
        self.output_act = nn.Tanh()

    def forward(self, S_final):
        x = self.input_proj(S_final)

        residual = x
        x = self.depthwise1(x)
        x = self.dilated_conv(x)
        x = self.depthwise2(x)
        x = x + residual

        x = self.se(x)

        out = self.output_conv(x)
        out = self.output_act(out)

        return out
