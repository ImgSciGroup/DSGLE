"""Checkpoint discovery and compatibility with the original training scripts."""

from pathlib import Path
import warnings


def find_checkpoint(path):
    """Accept a file, or prefer the best checkpoint over the latest in a directory."""
    path = Path(path)
    if path.is_file():
        return path
    for name in ("mamba_rf_best.pth", "mamba_rf_latest.pth"):
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No checkpoint found at {path}")


def convert_legacy_state_dict_keys(state_dict):
    """Keep weights trained before velocity_predictor was renamed."""
    return {
        key.replace("velocity_predictor.", "velocity_evolver."): value
        for key, value in state_dict.items()
    }


def load_model_state(model, state_dict, strict=True):
    result = model.load_state_dict(convert_legacy_state_dict_keys(state_dict), strict=strict)
    if result.missing_keys or result.unexpected_keys:
        warnings.warn(
            f"Partial checkpoint: missing keys={result.missing_keys}; "
            f"unexpected keys={result.unexpected_keys}",
            stacklevel=2,
        )
    return result


def load_checkpoint(checkpoint_path, device, strict=True):
    """Restore the model and inference wrapper using checkpoint architecture metadata."""
    import torch

    from ..engine.trainer import TimeModulatedEvolutionTrainer
    from ..models.network import TimeModulatedLatentEvolution

    checkpoint = torch.load(find_checkpoint(checkpoint_path), map_location=device)
    steps = checkpoint.get("evolve_steps", 3)
    latent_dim = checkpoint.get("latent_dim", 39)
    if steps < 2 or latent_dim != 39:
        raise ValueError("Expected checkpoint evolve_steps >= 2 and latent_dim = 39")
    model = TimeModulatedLatentEvolution(
        opt_channels=13,
        cond_channels=15,
        latent_dim=latent_dim,
        evolve_steps=steps,
    )
    load_model_state(model, checkpoint["model_state_dict"], strict=strict)
    model.to(device).eval()
    return TimeModulatedEvolutionTrainer(
        model,
        device,
        evolve_steps=steps,
        loss_alpha=checkpoint.get("loss_alpha", 0.8),
    )
