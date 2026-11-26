"""Checkpoint selection and old parameter-prefix compatibility."""

from pathlib import Path
import tempfile
import unittest

import torch


class CheckpointTests(unittest.TestCase):
    def module(self):
        try:
            from dsgle.utils import checkpoints
        except ImportError as exc:
            self.fail(f"Checkpoint support is unavailable: {exc}")
        return checkpoints

    def test_best_then_latest_then_missing(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                module.find_checkpoint(root)
            latest = root / "mamba_rf_latest.pth"
            latest.touch()
            self.assertEqual(module.find_checkpoint(root), latest)
            best = root / "mamba_rf_best.pth"
            best.touch()
            self.assertEqual(module.find_checkpoint(root), best)
            self.assertEqual(module.find_checkpoint(latest), latest)

    def test_legacy_velocity_prefix_loads_into_current_module(self):
        model = torch.nn.Module()
        model.velocity_evolver = torch.nn.Linear(2, 1)
        legacy = {
            "velocity_predictor.weight": torch.tensor([[2.0, 3.0]]),
            "velocity_predictor.bias": torch.tensor([1.0]),
        }
        self.module().load_model_state(model, legacy)
        output = model.velocity_evolver(torch.tensor([[1.0, 2.0]]))
        self.assertEqual(output.item(), 9.0)

    def test_incomplete_checkpoint_is_rejected_by_default(self):
        with self.assertRaises(RuntimeError):
            self.module().load_model_state(torch.nn.Linear(2, 1), {})


if __name__ == "__main__":
    unittest.main()
