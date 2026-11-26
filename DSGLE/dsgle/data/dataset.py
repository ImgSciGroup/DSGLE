"""Raster input loading for training and single-image evaluation."""

import os

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class SEN12MSCRDataset(Dataset):
    """SEN12MS-CR数据集类：加载cloudy光学、SAR、target清晰影像并归一化。"""
    def __init__(self, cloudy_paths, sar_paths, target_paths):
        assert len(cloudy_paths) == len(sar_paths) == len(target_paths), \
            f"Path count mismatch: cloudy={len(cloudy_paths)}, sar={len(sar_paths)}, target={len(target_paths)}"
        assert len(cloudy_paths) > 0, "Dataset is empty after pairing."
        self.cloudy_paths = cloudy_paths
        self.sar_paths = sar_paths
        self.target_paths = target_paths

    def __len__(self):
        return len(self.cloudy_paths)

    def __getitem__(self, idx):
        with rasterio.open(self.cloudy_paths[idx]) as src:
            cloudy = src.read().astype(np.float32, copy=False)

        with rasterio.open(self.sar_paths[idx]) as src:
            sar = src.read().astype(np.float32, copy=False)

        with rasterio.open(self.target_paths[idx]) as src:
            target = src.read().astype(np.float32, copy=False)

        assert cloudy.ndim == 3 and cloudy.shape[0] == 13, \
            f"{self.cloudy_paths[idx]}: expected cloudy shape [13, H, W], got {cloudy.shape}"
        assert sar.ndim == 3 and sar.shape[0] == 2, \
            f"{self.sar_paths[idx]}: expected SAR shape [2, H, W], got {sar.shape}"
        assert target.ndim == 3 and target.shape[0] == 13, \
            f"{self.target_paths[idx]}: expected target shape [13, H, W], got {target.shape}"
        assert cloudy.shape[1:] == sar.shape[1:] == target.shape[1:], \
            f"Spatial shape mismatch: cloudy={cloudy.shape}, sar={sar.shape}, target={target.shape}"

        np.clip(cloudy, 0, 10000, out=cloudy)
        cloudy = cloudy / 10000.0 * 2 - 1

        np.clip(sar, -25, 0, out=sar)
        sar = (sar + 25) / 25.0 * 2 - 1

        np.clip(target, 0, 10000, out=target)
        target = target / 10000.0 * 2 - 1

        cond = np.concatenate([cloudy, sar], axis=0)

        return {
            'target': torch.from_numpy(target),
            'cond': torch.from_numpy(cond),
            'filename': os.path.basename(self.cloudy_paths[idx])
        }


def load_single_image(cloudy_path, sar_path, target_path):
    with rasterio.open(cloudy_path) as src:
        cloudy = src.read().astype(np.float32)
        profile = src.profile

    with rasterio.open(sar_path) as src:
        sar = src.read().astype(np.float32)

    with rasterio.open(target_path) as src:
        target = src.read().astype(np.float32)

    np.clip(cloudy, 0, 10000, out=cloudy)
    cloudy_norm = cloudy / 10000.0 * 2 - 1

    np.clip(sar, -25, 0, out=sar)
    sar_norm = (sar + 25) / 25.0 * 2 - 1

    np.clip(target, 0, 10000, out=target)
    target_norm = target / 10000.0 * 2 - 1

    cond = np.concatenate([cloudy_norm, sar_norm], axis=0)

    return {
        "cloudy": torch.from_numpy(cloudy_norm).unsqueeze(0),
        "sar": torch.from_numpy(sar_norm).unsqueeze(0),
        "target": torch.from_numpy(target_norm).unsqueeze(0),
        "cond": torch.from_numpy(cond).unsqueeze(0),
        "profile": profile,
        "filename": os.path.basename(cloudy_path),
    }
