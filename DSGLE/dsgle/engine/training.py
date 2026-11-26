"""Original optimizer, accumulation, validation and checkpoint training loop."""

from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.dataset import SEN12MSCRDataset
from ..data.paths import build_dataset_split_paths
from ..metrics import calculate_metrics
from ..models.network import TimeModulatedLatentEvolution
from ..runtime import select_device
from ..utils.checkpoints import load_model_state
from .trainer import TimeModulatedEvolutionTrainer


def train_time_modulated_evolution(train_cloudy,
                                   train_sar,
                                   train_target,
                                   val_cloudy,
                                   val_sar,
                                   val_target,
                                   epochs=500,
                                   batch_size=1,
                                   lr=5e-5,
                                   device='cuda',
                                   checkpoint_dir='checkpoints/train',
                                   early_stopping_patience=10,
                                   resume=True,
                                   evolve_steps=3,
                                   use_amp=False,
                                   latent_dim=39,
                                   loss_alpha=0.8,
                                   target_ssim=0.95,
                                   target_psnr=34.0,
                                   num_workers=2):
    if evolve_steps < 2 or batch_size < 1 or num_workers < 0:
        raise ValueError("Require evolve_steps >= 2, batch_size >= 1, num_workers >= 0")
    device = torch.device(device)
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_dataset = SEN12MSCRDataset(train_cloudy, train_sar, train_target)
    val_dataset = SEN12MSCRDataset(val_cloudy, val_sar, val_target)

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=True,
                              prefetch_factor=2 if num_workers > 0 else None,
                              persistent_workers=num_workers > 0,
                              drop_last=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=True,
                            prefetch_factor=2 if num_workers > 0 else None,
                            persistent_workers=num_workers > 0)

    model = TimeModulatedLatentEvolution(opt_channels=13,
                                         cond_channels=15,
                                         latent_dim=latent_dim,
                                         evolve_steps=evolve_steps)

    trainer = TimeModulatedEvolutionTrainer(model=model,
                                            device=device,
                                            evolve_steps=evolve_steps,
                                            loss_alpha=loss_alpha)

    print(
        f"[INFO] Loss weight: total_loss = {loss_alpha:.2f} * Charbonnier + "
        f"{(1.0 - loss_alpha):.2f} * Edge",
        flush=True)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-6)

    use_amp = use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    warmup_steps = 500
    global_step = 0
    accum_steps = max(1, 8 // batch_size)

    best_ssim = 0.0
    patience_counter = 0
    start_epoch = 0

    latest_checkpoint = os.path.join(checkpoint_dir, 'mamba_rf_latest.pth')
    best_checkpoint = os.path.join(checkpoint_dir, 'mamba_rf_best.pth')
    log_file = os.path.join(checkpoint_dir, 'training_log.txt')

    if resume and os.path.exists(latest_checkpoint):
        checkpoint = torch.load(latest_checkpoint, map_location=device)
        state_dict = checkpoint['model_state_dict']
        load_model_state(model, state_dict)
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except ValueError as e:
            print(f"Warning: Failed to load optimizer state dict: {e}", flush=True)
            print("Continuing with fresh optimizer...", flush=True)
        if 'scaler' in checkpoint and use_amp:
            try:
                scaler.load_state_dict(checkpoint['scaler'])
            except Exception as e:
                print(f"Warning: Failed to load scaler state dict: {e}", flush=True)
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint.get('global_step', 0)
        print(f"Resuming training from epoch {start_epoch}", flush=True)

        if os.path.exists(best_checkpoint):
            best_ckpt = torch.load(best_checkpoint, map_location=device)
            best_ssim = best_ckpt.get('val_ssim', 0.0)
    else:
        with open(log_file, 'w') as f:
            f.write(
                "Epoch, Train_Loss, Train_Charbonnier_Loss, Train_Edge_Loss, Val_SID, Val_SSIM, Val_PSNR, Val_RMSE, Val_MAE, Val_SAM\n"
            )

    def run_optimizer_step(step_label):
        scaler.unscale_(optimizer)
        parameters = [p for p in model.parameters() if p.grad is not None]

        grad_bad = any(not torch.isfinite(p.grad).all() for p in parameters if p.grad is not None)
        if grad_bad:
            print(f"Warning: {step_label} has non-finite gradients, skipping optimizer step",
                  flush=True)
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            return False

        torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if global_step < warmup_steps:
            lr_scale = min(1.0, float(global_step + 1) / warmup_steps)
            for pg in optimizer.param_groups:
                pg['lr'] = lr * lr_scale
        else:
            scheduler.step()

        return True

    for epoch in range(start_epoch, epochs):
        gc.collect()
        torch.cuda.empty_cache()

        model.train()
        train_loss_total = 0.0
        train_loss_char = 0.0
        train_loss_edge = 0.0
        nan_count = 0
        valid_train_batches = 0
        pending_accum_steps = 0

        train_bar = tqdm(train_loader,
                         desc=f"Epoch {epoch+1}/{epochs} (Steps={trainer.evolve_steps})",
                         leave=True,
                         mininterval=0.5,
                         maxinterval=2.0,
                         dynamic_ncols=True,
                         file=sys.stdout)
        for batch_idx, batch in enumerate(train_bar):
            target = batch['target'].to(device, non_blocking=True)
            cond = batch['cond'].to(device, non_blocking=True)

            # 数据数值检查
            if not torch.isfinite(target).all() or not torch.isfinite(cond).all():
                print(f"Warning: Batch {batch_idx} contains non-finite values, skipping",
                      flush=True)
                continue

            target = torch.clamp(target, -2, 2)
            cond = torch.clamp(cond, -2, 2)

            try:
                with torch.cuda.amp.autocast(enabled=use_amp):
                    loss, loss_char_val, loss_edge_val, _ = trainer.training_step(target, cond)
                    loss = loss / accum_steps

                # 检查损失是否为 NaN/Inf
                if not torch.isfinite(loss):
                    print(f"Warning: Batch {batch_idx} has non-finite loss, skipping", flush=True)
                    nan_count += 1
                    continue

            except Exception as e:
                print(f"Error in training_step: {type(e).__name__}: {e}", flush=True)
                import traceback
                traceback.print_exc()
                raise

            scaler.scale(loss).backward()
            pending_accum_steps += 1

            if pending_accum_steps == accum_steps:
                if not run_optimizer_step(f"Batch {batch_idx}"):
                    pending_accum_steps = 0
                    global_step += 1
                    continue
                pending_accum_steps = 0

            train_loss_total += loss.item() * accum_steps
            train_loss_char += loss_char_val
            train_loss_edge += loss_edge_val
            valid_train_batches += 1
            global_step += 1

            if (batch_idx + 1) % 20 == 0:
                torch.cuda.empty_cache()

            train_bar.set_postfix({
                'Total': f"{loss.item()*accum_steps:.4f}",
                'Char': f"{loss_char_val:.4f}",
                'Edge': f"{loss_edge_val:.4f}"
            })

        if nan_count > 0:
            print(f"Warning: {nan_count} batches skipped due to NaN loss", flush=True)
        if pending_accum_steps > 0:
            run_optimizer_step(
                f"Epoch {epoch+1} tail accumulation ({pending_accum_steps}/{accum_steps})")
            pending_accum_steps = 0

        model.eval()
        val_metrics = {"SID": 0.0, "SSIM": 0.0, "PSNR": 0.0, "RMSE": 0.0, "MAE": 0.0, "SAM": 0.0}

        with torch.no_grad():
            val_bar = tqdm(val_loader,
                           desc="Validation",
                           leave=True,
                           mininterval=0.5,
                           maxinterval=2.0,
                           dynamic_ncols=True,
                           file=sys.stdout)
            for batch in val_bar:
                target = batch['target'].to(device, non_blocking=True)
                cond = batch['cond'].to(device, non_blocking=True)

                pred = trainer.restore(cond)
                metrics = calculate_metrics(pred, target)

                for k in metrics:
                    val_metrics[k] += metrics[k]

                torch.cuda.empty_cache()

        if valid_train_batches == 0:
            raise RuntimeError("No valid training batches in this epoch.")

        train_loss_total /= valid_train_batches
        train_loss_char /= valid_train_batches
        train_loss_edge /= valid_train_batches
        for k in val_metrics:
            val_metrics[k] /= len(val_loader)

        print(f"\nEpoch {epoch+1}", flush=True)
        print(
            f"Train - Total: {train_loss_total:.4f}, Charbonnier: {train_loss_char:.4f}, Edge: {train_loss_edge:.4f}",
            flush=True)
        print(
            f"Val   - SID: {val_metrics['SID']:.4f}, SSIM: {val_metrics['SSIM']:.4f}, PSNR: {val_metrics['PSNR']:.2f}, RMSE: {val_metrics['RMSE']:.4f}, MAE: {val_metrics['MAE']:.4f}, SAM: {val_metrics['SAM']:.4f}",
            flush=True)

        with open(log_file, 'a') as f:
            f.write(
                f"{epoch+1}, {train_loss_total:.4f}, {train_loss_char:.4f}, {train_loss_edge:.4f}, "
                f"{val_metrics['SID']:.4f}, {val_metrics['SSIM']:.4f}, {val_metrics['PSNR']:.2f}, "
                f"{val_metrics['RMSE']:.4f}, {val_metrics['MAE']:.4f}, {val_metrics['SAM']:.4f}\n")

        save_dict = {
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler': scaler.state_dict() if use_amp else None,
            'evolve_steps': evolve_steps,
            'latent_dim': latent_dim,
            'loss_alpha': loss_alpha,
        }

        if val_metrics['SSIM'] > best_ssim:
            best_ssim = val_metrics['SSIM']
            patience_counter = 0
            save_dict['val_ssim'] = best_ssim
            save_dict['val_metrics'] = val_metrics
            torch.save(save_dict, best_checkpoint)
            print(f"Saved best model! (SSIM: {best_ssim:.4f})", flush=True)
        else:
            patience_counter += 1
            print(f"Early stopping patience: {patience_counter}/{early_stopping_patience}",
                  flush=True)

        torch.save(save_dict, latest_checkpoint)

        if val_metrics['SSIM'] > target_ssim and val_metrics['PSNR'] > target_psnr:
            print(
                f"\nTarget metrics reached after {epoch+1} epochs: "
                f"SSIM={val_metrics['SSIM']:.4f} > {target_ssim:.4f}, "
                f"PSNR={val_metrics['PSNR']:.2f} > {target_psnr:.2f}",
                flush=True)
            print(f"Best validation SSIM: {best_ssim:.4f}", flush=True)
            break

        if patience_counter >= early_stopping_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs!", flush=True)
            print(f"Best validation SSIM: {best_ssim:.4f}", flush=True)
            break

        if epoch < 20 or (epoch + 1) % 20 == 0:
            epoch_checkpoint = os.path.join(checkpoint_dir, f'mamba_rf_epoch_{epoch+1}.pth')
            torch.save(save_dict, epoch_checkpoint)
            print(f"Saved checkpoint for epoch {epoch+1}", flush=True)

        torch.cuda.empty_cache()
        gc.collect()

    return trainer


def run_training(config):
    """Train using a validated TrainConfig; paths are relative to the working directory."""
    device = select_device(config.device)
    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = config.seed is None

    train_paths = build_dataset_split_paths(config.data_root, "train")
    val_paths = build_dataset_split_paths(config.data_root, "val")
    print(f"Dataset: {config.data_root}")
    print(f"Training samples: {len(train_paths[0])}; validation samples: {len(val_paths[0])}")
    print(f"Device: {device}; time-grid points: {config.evolve_steps}")
    directory = Path(config.checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    values = asdict(config)
    for name in ("data_root", "seed"):
        values.pop(name)
    values["device"] = device
    return train_time_modulated_evolution(*train_paths, *val_paths, **values)
