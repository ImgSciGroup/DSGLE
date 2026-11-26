"""Original six-metric evaluation protocol.

RMSE/MAE/SSIM/PSNR operate on [0, 1] optical values. SAM is in radians;
SID uses denormalized optical bands. Metric definitions match the experiment.
"""

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

from .data.normalization import denormalize_optical, to_zero_one


def spectral_information_divergence(pred, target):
    """计算光谱信息散度(SID)，衡量光谱分布差异。"""
    pred = denormalize_optical(pred)
    target = denormalize_optical(target)

    pred = pred.clamp(min=1e-8)
    target = target.clamp(min=1e-8)

    pred_sum = pred.sum(dim=1, keepdim=True)
    target_sum = target.sum(dim=1, keepdim=True)
    p = pred / pred_sum
    q = target / target_sum

    sid = torch.sum(p * torch.log(p / q) + q * torch.log(q / p), dim=1)
    return sid.mean().item()


def root_mean_squared_error(pred, target):
    """计算均方根误差(RMSE)。"""
    pred_01 = to_zero_one(pred)
    target_01 = to_zero_one(target)
    mse = torch.mean((pred_01 - target_01)**2)
    return torch.sqrt(mse).item()


def mean_absolute_error(pred, target):
    """计算平均绝对误差(MAE)"""
    pred_01 = to_zero_one(pred)
    target_01 = to_zero_one(target)
    return torch.mean(torch.abs(pred_01 - target_01)).item()


def spectral_angle_mapper(pred, target):
    """计算光谱角度映射(SAM)，衡量光谱向量角度差异。"""
    pred_denorm = denormalize_optical(pred)
    target_denorm = denormalize_optical(target)

    pred_norm = torch.norm(pred_denorm, p=2, dim=1)
    target_norm = torch.norm(target_denorm, p=2, dim=1)

    dot_product = torch.sum(pred_denorm * target_denorm, dim=1)

    sam = torch.acos(torch.clamp(dot_product / (pred_norm * target_norm + 1e-8), -1, 1))
    return torch.mean(sam).item()


def calculate_metrics(pred, target):
    """综合计算六项指标：SID, SSIM, PSNR, RMSE, MAE, SAM"""
    pred_01 = to_zero_one(pred).detach().cpu().numpy().transpose(0, 2, 3, 1)
    target_01 = to_zero_one(target).detach().cpu().numpy().transpose(0, 2, 3, 1)

    sid = spectral_information_divergence(pred, target)
    rmse = root_mean_squared_error(pred, target)
    mae = mean_absolute_error(pred, target)
    sam = spectral_angle_mapper(pred, target)

    B, H, W, C = pred_01.shape
    win_size = min(3, H, W)
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 1:
        win_size = 1

    try:
        if B == 1:
            ssim_val = ssim(pred_01[0],
                            target_01[0],
                            channel_axis=2,
                            data_range=1.0,
                            win_size=win_size)
        else:
            ssim_vals = []
            for i in range(B):
                ssim_vals.append(
                    ssim(pred_01[i],
                         target_01[i],
                         channel_axis=2,
                         data_range=1.0,
                         win_size=win_size))
            ssim_val = np.mean(ssim_vals)
    except Exception as e:
        print(f"SSIM calculation failed: {e}")
        ssim_val = 0.0

    psnr_val = psnr(pred_01, target_01, data_range=1.0)

    return {"SID": sid, "SSIM": ssim_val, "PSNR": psnr_val, "RMSE": rmse, "MAE": mae, "SAM": sam}
