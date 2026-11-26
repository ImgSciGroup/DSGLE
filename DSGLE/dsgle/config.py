"""Portable configuration; command-line options override flat JSON files.

Paths are resolved from the current working directory, including paths in JSON.
This module deliberately depends only on the Python standard library.
"""

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path


@dataclass
class TrainConfig:
    data_root: str = "data"
    checkpoint_dir: str = "checkpoints/train"
    device: str = "cuda"
    epochs: int = 500
    batch_size: int = 1
    lr: float = 5e-5
    early_stopping_patience: int = 10
    evolve_steps: int = 3
    latent_dim: int = 39
    loss_alpha: float = 0.8
    target_ssim: float = 0.95
    target_psnr: float = 34.0
    num_workers: int = 2
    resume: bool = True
    use_amp: bool = False
    seed: int | None = None


@dataclass
class TestConfig:
    data_root: str = "data/test"
    checkpoint: str = "checkpoints/train"
    output_dir: str = "outputs/test"
    device: str = "cuda"
    allow_partial_checkpoint: bool = False


def _validate(config):
    for field in fields(config):
        value = getattr(config, field.name)
        if field.name == "seed":
            if value is not None and type(value) is not int:
                raise ValueError("seed must be an integer or null")
        elif field.type is bool:
            if type(value) is not bool:
                raise ValueError(f"{field.name} must be true or false")
        elif field.type is int:
            if type(value) is not int:
                raise ValueError(f"{field.name} must be an integer")
        elif field.type is float:
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        elif field.type is str and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field.name} must be a nonempty string")
    if isinstance(config, TrainConfig):
        for name in ("epochs", "batch_size", "early_stopping_patience"):
            if getattr(config, name) < 1:
                raise ValueError(f"{name} must be positive")
        if config.evolve_steps < 2:
            raise ValueError("evolve_steps must be at least 2 (number of time-grid points)")
        if config.latent_dim != 39:
            raise ValueError(
                "This architecture uses latent_dim=39 (13 optical + 13 mediation + 13 SAR)")
        if config.num_workers < 0 or config.lr <= 0:
            raise ValueError("num_workers must be nonnegative and lr must be positive")
        if not 0 <= config.loss_alpha <= 1 or not 0 <= config.target_ssim <= 1:
            raise ValueError("loss_alpha and target_ssim must lie in [0, 1]")
        if config.seed is not None and not 0 <= config.seed < 2**32:
            raise ValueError("seed must lie in [0, 2**32)")
    return config


def _read_configuration(parser, config_type, argv):
    options = vars(parser.parse_args(argv))
    config_path = options.pop("config", None)
    values = asdict(config_type())
    try:
        if config_path is not None:
            loaded = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
            if not isinstance(loaded, dict):
                raise ValueError("The JSON configuration must be an object")
            unknown = set(loaded) - set(values)
            if unknown:
                raise ValueError(f"Unknown configuration options: {', '.join(sorted(unknown))}")
            values.update(loaded)
        values.update(options)
        return _validate(config_type(**values))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


def parse_train_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train DSGLE on paired optical/SAR GeoTIFFs.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--config", help="Optional flat JSON configuration file")
    parser.add_argument("--data-root", help="Dataset root containing train/ and val/")
    parser.add_argument("--checkpoint-dir", help="Checkpoint and training-log directory")
    parser.add_argument("--device", help="CUDA device, e.g. cuda or cuda:0")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--evolve-steps",
                        type=int,
                        help="Time-grid points; updates = evolve_steps - 1")
    parser.add_argument("--latent-dim", type=int, help="Supported latent dimension: 39")
    parser.add_argument("--loss-alpha",
                        type=float,
                        help="Charbonnier weight; edge weight is 1 - alpha")
    parser.add_argument("--target-ssim", type=float)
    parser.add_argument("--target-psnr", type=float)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction)
    parser.add_argument("--amp", dest="use_amp", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed",
                        type=int,
                        help="Optional random seed; default preserves unseeded behavior")
    return _read_configuration(parser, TrainConfig, argv)


def parse_test_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate DSGLE by cloud-cover group and report metrics.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--config", help="Optional flat JSON configuration file")
    parser.add_argument("--data-root", help="Test split containing cloud-cover groups")
    parser.add_argument("--checkpoint",
                        help="Checkpoint file, or directory containing best/latest weights")
    parser.add_argument("--output-dir", help="Metric report output directory")
    parser.add_argument("--device", help="CUDA device, e.g. cuda or cuda:0")
    parser.add_argument("--allow-partial-checkpoint",
                        action=argparse.BooleanOptionalAction,
                        help="Opt in to non-strict loading with missing/unexpected-key warnings")
    return _read_configuration(parser, TestConfig, argv)
