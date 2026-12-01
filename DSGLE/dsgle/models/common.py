"""Shared convolution and channel-attention blocks."""

import torch
import torch.nn as nn


def get_valid_groups(num_channels, preferred_groups=[13, 4, 3, 1]):
    """Choose the first preferred GroupNorm group count that divides the channels."""
    for g in preferred_groups:
        if num_channels % g == 0:
            return g
    return 1


class SEBlock(nn.Module):
    """Channel attention using global average pooling and a two-layer gate."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, channels // reduction, bias=False),
                                nn.ReLU(inplace=True),
                                nn.Linear(channels // reduction, channels, bias=False),
                                nn.Sigmoid())

    def forward(self, x):
        B, C, _, _ = x.shape
        y = self.avg_pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1, 1)
        return x * y.expand_as(x)


class ConvNormAct(nn.Module):
    """Convolution followed by GroupNorm and an activation."""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, act=nn.GELU):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.norm = nn.GroupNorm(get_valid_groups(out_channels), out_channels)
        self.act = act()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class InteractionBlock(nn.Module):
    """Transform features with a normalized convolution and projection."""
    def __init__(self,
                 in_channels,
                 mid_channels,
                 out_channels,
                 kernel1=3,
                 kernel2=1,
                 padding1=1,
                 padding2=0,
                 act=nn.GELU):
        super().__init__()
        self.conv_block = ConvNormAct(in_channels,
                                      mid_channels,
                                      kernel_size=kernel1,
                                      padding=padding1,
                                      act=act)
        self.proj = nn.Conv2d(mid_channels, out_channels, kernel_size=kernel2, padding=padding2)

    def forward(self, x):
        x = self.conv_block(x)
        x = self.proj(x)
        return x
