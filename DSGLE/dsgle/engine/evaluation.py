"""Cloud-cover-group evaluation with metric reporting only."""

import os

import numpy as np
import torch

from ..data.dataset import load_single_image
from ..data.paths import build_cloud_cover_test_paths
from ..metrics import calculate_metrics
from ..runtime import select_device
from ..utils.checkpoints import find_checkpoint, load_checkpoint


def average_metrics(metrics_list):
    if not metrics_list:
        return None
    return {
        "SID": np.mean([m["SID"] for m in metrics_list]),
        "SSIM": np.mean([m["SSIM"] for m in metrics_list]),
        "PSNR": np.mean([m["PSNR"] for m in metrics_list]),
        "RMSE": np.mean([m["RMSE"] for m in metrics_list]),
        "MAE": np.mean([m["MAE"] for m in metrics_list]),
        "SAM": np.mean([m["SAM"] for m in metrics_list]),
    }


def print_metrics(title, metrics):
    print(f"\n{title}:")
    print(f"  SID: {metrics['SID']:.4f}, SSIM: {metrics['SSIM']:.4f}, "
          f"PSNR: {metrics['PSNR']:.2f}, RMSE: {metrics['RMSE']:.4f}, "
          f"MAE: {metrics['MAE']:.4f}, SAM: {metrics['SAM']:.4f}")


def write_metrics(f, title, metrics):
    f.write(f"{title}:\n")
    f.write(f"  SID: {metrics['SID']:.4f}\n")
    f.write(f"  SSIM: {metrics['SSIM']:.4f}\n")
    f.write(f"  PSNR: {metrics['PSNR']:.2f}\n")
    f.write(f"  RMSE: {metrics['RMSE']:.4f}\n")
    f.write(f"  MAE: {metrics['MAE']:.4f}\n")
    f.write(f"  SAM: {metrics['SAM']:.4f}\n\n")


def run_evaluation(config):
    dataset_root = config.data_root
    output_root = config.output_dir
    device = select_device(config.device)
    checkpoint_path = find_checkpoint(config.checkpoint)
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")
    trainer = load_checkpoint(
        checkpoint_path,
        device,
        strict=not config.allow_partial_checkpoint,
    )

    grouped_test_paths = build_cloud_cover_test_paths(dataset_root)
    os.makedirs(output_root, exist_ok=True)

    cloud_cover_order = [group[0] for group in grouped_test_paths]
    cloud_cover_metrics = {cloud_cover: [] for cloud_cover in cloud_cover_order}
    overall_metrics = []
    num_samples = sum(len(group[1]) for group in grouped_test_paths)
    sample_no = 0

    for cloud_cover, test_cloudy, test_sar, test_target in grouped_test_paths:
        for cloudy_path, sar_path, target_path in zip(test_cloudy, test_sar, test_target):
            sample_no += 1
            print(f"\nProcessing test sample {sample_no}/{num_samples} "
                  f"[{cloud_cover}]: {os.path.basename(cloudy_path)}")

            data = load_single_image(cloudy_path, sar_path, target_path)
            cond = data["cond"].to(device)
            target = data["target"].to(device)

            with torch.no_grad():
                pred = trainer.restore(cond)

            metrics = calculate_metrics(pred, target)
            cloud_cover_metrics[cloud_cover].append(metrics)
            overall_metrics.append(metrics)
            print(f"  Metrics - SID: {metrics['SID']:.4f}, SSIM: {metrics['SSIM']:.4f}, "
                  f"PSNR: {metrics['PSNR']:.2f}, RMSE: {metrics['RMSE']:.4f}, "
                  f"MAE: {metrics['MAE']:.4f}, SAM: {metrics['SAM']:.4f}")

    cloud_cover_avg_metrics = {}
    for cloud_cover in cloud_cover_order:
        avg = average_metrics(cloud_cover_metrics[cloud_cover])
        if avg is not None:
            cloud_cover_avg_metrics[cloud_cover] = avg
            print_metrics(
                f"{cloud_cover} Cloud Cover Average Metrics ({len(cloud_cover_metrics[cloud_cover])} samples)",
                avg,
            )

    overall_avg_metrics = average_metrics(overall_metrics)
    print_metrics(f"OVERALL TEST Average Metrics ({len(overall_metrics)} samples)",
                  overall_avg_metrics)

    log_path = os.path.join(output_root, "test_results.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("DSGLE Model Test Results\n")
        f.write(f"Dataset: {dataset_root}\n")
        f.write("Split: Data_LuojiaSET-OSFCR/test cloud-cover bins, each paired by cloud/S1/S2\n")
        f.write(f"evolve_steps={trainer.evolve_steps}, "
                f"loss_alpha={trainer.loss_alpha:g} (Charbonnier), "
                f"edge_weight={1 - trainer.loss_alpha:g}\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write("=" * 80 + "\n\n")
        for cloud_cover in cloud_cover_order:
            if cloud_cover in cloud_cover_avg_metrics:
                write_metrics(
                    f,
                    f"{cloud_cover} Cloud Cover Average Metrics ({len(cloud_cover_metrics[cloud_cover])} samples)",
                    cloud_cover_avg_metrics[cloud_cover],
                )
        write_metrics(
            f,
            f"OVERALL TEST Average Metrics ({len(overall_metrics)} samples)",
            overall_avg_metrics,
        )

    print(f"\nResults saved to: {log_path}")
    print("\nTest completed!")
    return {
        "overall": overall_avg_metrics,
        "groups": cloud_cover_avg_metrics,
        "num_samples": len(overall_metrics),
        "checkpoint": str(checkpoint_path),
    }
