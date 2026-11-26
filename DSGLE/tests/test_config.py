"""Configuration and command-line contracts for the standalone project."""

import json
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ConfigurationTests(unittest.TestCase):
    def config_module(self):
        try:
            from dsgle import config
        except ImportError as exc:
            self.fail(f"Standalone configuration is unavailable: {exc}")
        return config

    def test_defaults_match_original_training_entry_point(self):
        config = self.config_module().parse_train_args([])
        self.assertEqual(config.epochs, 500)
        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.lr, 5e-5)
        self.assertEqual(config.evolve_steps, 3)
        self.assertFalse(config.use_amp)

    def test_cli_overrides_json_and_explicit_false_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.json"
            path.write_text(json.dumps({"lr": 0.001, "resume": True, "batch_size": 4}))
            config = self.config_module().parse_train_args(
                ["--config", str(path), "--lr", "0.0002", "--no-resume"])
        self.assertEqual(config.lr, 0.0002)
        self.assertEqual(config.batch_size, 4)
        self.assertFalse(config.resume)

    def test_invalid_json_values_and_unknown_keys_are_rejected(self):
        bad_settings = [
            {
                "evolve_steps": 1
            },
            {
                "batch_size": 0
            },
            {
                "lr": "fast"
            },
            {
                "resume": "false"
            },
            {
                "epohs": 5
            },
            {
                "loss_alpha": 1.5
            },
            {
                "latent_dim": 13
            },
            {
                "lr": float("nan")
            },
        ]
        module = self.config_module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for settings in bad_settings:
                with self.subTest(settings=settings):
                    path.write_text(json.dumps(settings))
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                        module.parse_train_args(["--config", str(path)])
                    self.assertEqual(caught.exception.code, 2)

    def test_test_configuration_accepts_checkpoint_file_and_paths_with_spaces(self):
        config = self.config_module().parse_test_args(
            ["--data-root", "dataset with spaces/test", "--checkpoint", "weights/best.pth"])
        self.assertEqual(config.data_root, "dataset with spaces/test")
        self.assertEqual(config.checkpoint, "weights/best.pth")

    def test_both_scripts_offer_help_without_loading_model_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        for script in ("train.py", "test.py"):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, "-S", str(root / script), "--help"],
                    cwd=root,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--config", result.stdout)


if __name__ == "__main__":
    unittest.main()
