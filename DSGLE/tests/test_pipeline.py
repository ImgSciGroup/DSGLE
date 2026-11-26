"""Small real-CUDA training/evaluation checks; no data or weights are downloaded."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

try:
    import mamba_ssm
    import rasterio
    from rasterio.transform import from_origin
except ImportError:
    HAS_BACKEND = False
else:
    HAS_BACKEND = torch.cuda.is_available()


def write_triplet(directory, suffix=".tif"):
    name = "sample_s2_cloudy_1_p0" + suffix
    for modality, channels in (("cloud", 13), ("S1", 2), ("S2", 13)):
        folder = directory / modality
        folder.mkdir(parents=True)
        filename = name.replace("_s2_cloudy_", "_s1_") if modality == "S1" else name
        values = np.linspace(0, 1, channels * 6 * 6, dtype=np.float32).reshape(channels, 6, 6)
        values = -25 + 25 * values if modality == "S1" else 10000 * values
        with rasterio.open(
                folder / filename,
                "w",
                driver="GTiff",
                height=6,
                width=6,
                count=channels,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(10, 20, 0.01, 0.01),
        ) as image:
            image.write(values)
    return name


@unittest.skipUnless(HAS_BACKEND, "Requires real mamba-ssm, rasterio and CUDA")
class PipelineTests(unittest.TestCase):
    def test_evaluation_writes_only_metrics_report(self):
        try:
            from dsgle.engine.evaluation import run_evaluation
        except ImportError as exc:
            self.fail(f"Standalone evaluation is unavailable: {exc}")
        from dsgle.config import TestConfig
        from dsgle.models.network import TimeModulatedLatentEvolution

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_triplet(root / "test/0-20%", suffix=".tiff")
            weights = root / "weights.pth"
            model = TimeModulatedLatentEvolution(evolve_steps=2)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "evolve_steps": 2,
                    "loss_alpha": 0.7,
                    "latent_dim": 39
                }, weights)
            result = run_evaluation(
                TestConfig(
                    data_root=str(root / "test"),
                    checkpoint=str(weights),
                    output_dir=str(root / "outputs"),
                ))
            self.assertEqual(result["num_samples"], 1)
            self.assertEqual(
                sorted(path.name for path in (root / "outputs").iterdir()),
                ["test_results.txt"],
            )
            metric_names = {"SID", "SSIM", "PSNR", "RMSE", "MAE", "SAM"}
            self.assertEqual(set(result["overall"]), metric_names)
            self.assertEqual(set(result["groups"]), {"0-20%"})
            self.assertEqual(set(result["groups"]["0-20%"]), metric_names)
            self.assertTrue(all(np.isfinite(value) for value in result["overall"].values()))
            report = (root / "outputs/test_results.txt").read_text(encoding="utf-8")
            self.assertIn("evolve_steps=2", report)
            self.assertIn("0.7", report)
            self.assertIn("0-20% Cloud Cover Average Metrics", report)
            self.assertIn("OVERALL TEST Average Metrics", report)
            for name in metric_names:
                self.assertIn(f"{name}:", report)

    def test_one_epoch_then_resume_preserves_optimizer_and_scheduler(self):
        from dsgle.config import TrainConfig
        from dsgle.engine.training import run_training

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_triplet(root / "data/train")
            write_triplet(root / "data/val")
            config = TrainConfig(
                data_root=str(root / "data"),
                checkpoint_dir=str(root / "weights"),
                epochs=1,
                num_workers=0,
                evolve_steps=2,
                resume=False,
                seed=7,
                target_ssim=1.0,
                target_psnr=999.0,
            )
            run_training(config)
            latest = root / "weights/mamba_rf_latest.pth"
            first = torch.load(latest, map_location="cpu")
            self.assertEqual(first["epoch"], 0)
            self.assertIn("scheduler_state_dict", first)
            config.epochs, config.resume = 2, True
            run_training(config)
            resumed = torch.load(latest, map_location="cpu")
            self.assertEqual(resumed["epoch"], 1)
            self.assertGreater(resumed["global_step"], first["global_step"])
            self.assertTrue(
                any(not torch.equal(first["model_state_dict"][key], value)
                    for key, value in resumed["model_state_dict"].items()))
            outputs = [path for path in (root / "weights").rglob("*") if path.is_file()]
            self.assertTrue(outputs)
            self.assertTrue(all(path.suffix in {".pth", ".txt", ".json"} for path in outputs))


if __name__ == "__main__":
    unittest.main()
