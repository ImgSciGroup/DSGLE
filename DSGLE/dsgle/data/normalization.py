"""Original optical reflectance and SAR normalization contracts."""

import torch


def normalize_optical(x):
    """归一化光学影像：[0, 10000] -> [-1, 1]"""
    x = torch.clamp(x, 0, 10000)
    x = x / 10000.0
    x = x * 2 - 1
    return x


def normalize_sar(x):
    """归一化SAR影像：[-25, 0] -> [-1, 1]"""
    x = torch.clamp(x, -25, 0)
    x = (x + 25) / 25.0
    x = x * 2 - 1
    return x


def denormalize_optical(x):
    """反归一化光学影像：[-1, 1] -> [0, 10000]"""
    x = (x + 1) / 2
    x = x * 10000
    return x


def to_zero_one(x):
    """将[-1, 1]范围转换为[0, 1]"""
    return (x + 1) / 2
