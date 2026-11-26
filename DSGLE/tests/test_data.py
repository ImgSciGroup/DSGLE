"""Dataset and path contracts, using temporary standalone fixtures."""

import contextlib
import importlib.util
import io
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


class PathTests(unittest.TestCase):
    def setUp(self):
        from dsgle.data import paths

        self.paths = paths
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def pair(self, root, name, lower=False, same_target=False):
        cloudy = root / "cloud" / name
        sar = root / ("s1" if lower else "S1") / name.replace("_s2_cloudy_", "_s1_")
        target = root / ("s2" if lower else "S2") / (name if same_target else name.replace(
            "_s2_cloudy_", "_s2_"))
        for path in (cloudy, sar, target):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return tuple(str(path) for path in (cloudy, sar, target))

    def test_paths_import_does_not_require_array_or_model_dependencies(self):
        result = subprocess.run(
            [
                sys.executable, "-c", "import sys; import dsgle.data.paths; "
                "assert not {'torch', 'numpy', 'rasterio', 'PIL', 'mamba_ssm'} & sys.modules.keys()"
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_filename_pairing_sorts_shared_ids(self):
        second = self.pair(self.root, "region_s2_cloudy_1_p2.tif")
        first = self.pair(self.root, "region_s2_cloudy_1_p1.tif")
        actual = self.paths.build_paired_paths(self.root / "cloud", self.root / "S1",
                                               self.root / "S2")
        self.assertEqual(actual, tuple([pair[i] for pair in (first, second)] for i in range(3)))

    def test_legacy_pairing_warns_and_keeps_only_complete_triplets(self):
        pair = self.pair(self.root, "region_s2_cloudy_1_p1.tif")
        (self.root / "cloud" / "region_s2_cloudy_1_p2.tif").touch()
        messages = io.StringIO()
        with contextlib.redirect_stdout(messages):
            actual = self.paths.build_paired_paths(self.root / "cloud", self.root / "S1",
                                                   self.root / "S2")
        self.assertEqual(actual, tuple([path] for path in pair))
        self.assertIn("cloudy_without_sar=1", messages.getvalue())

    def test_duplicate_sample_ids_are_rejected(self):
        self.pair(self.root, "region_s2_cloudy_1_p1.tif")
        self.pair(self.root, "region_s2_cloudy_2_p1.tif")
        with self.assertRaisesRegex(ValueError, "Duplicate cloudy"):
            self.paths.build_paired_paths(self.root / "cloud", self.root / "S1", self.root / "S2")

    def test_filelist_order_and_same_name_target_precedence(self):
        name_b = "region_s2_cloudy_1_p2.tif"
        name_a = "region_s2_cloudy_1_p1.tiff"
        b = self.pair(self.root / "train", name_b, lower=True, same_target=True)
        a = self.pair(self.root / "train", name_a, lower=True)
        alternate = self.root / "train" / "s2" / name_b.replace("_s2_cloudy_", "_s2_")
        alternate.touch()
        (self.root / "train_set.txt").write_text(f"{name_b}\n\n{name_a}\n", encoding="utf-8")
        actual = self.paths.build_dataset_split_paths(str(self.root), "train")
        self.assertEqual(tuple([Path(path) for path in paths] for paths in actual),
                         tuple([Path(pair[i]) for pair in (b, a)] for i in range(3)))

    def test_split_without_filelist_uses_sorted_tif_and_tiff_names(self):
        b = self.pair(self.root / "val", "region_s2_cloudy_1_p2.TIF")
        a = self.pair(self.root / "val", "region_s2_cloudy_1_p1.tiff")
        actual = self.paths.build_dataset_split_paths(str(self.root), "val")
        self.assertEqual(actual, tuple([pair[i] for pair in (a, b)] for i in range(3)))

    def test_split_missing_sar_or_target_fails(self):
        pair = self.pair(self.root / "train", "region_s2_cloudy_1_p1.tif")
        Path(pair[1]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.paths.build_dataset_split_paths(str(self.root), "train")
        Path(pair[2]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.paths.build_dataset_split_paths(str(self.root), "train")

    def test_empty_split_file_is_rejected(self):
        self.pair(self.root / "train", "region_s2_cloudy_1_p1.tif")
        (self.root / "train_set.txt").write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Empty split file"):
            self.paths.build_dataset_split_paths(str(self.root), "train")

    def test_test_groups_skip_missing_bins_and_empty_bins_in_fixed_order(self):
        b = self.pair(self.root / "80%-100%", "region_s2_cloudy_1_p2.tif")
        a = self.pair(self.root / "0-20%", "region_s2_cloudy_1_p1.tiff", lower=True)
        for modality in ("cloud", "S1", "S2"):
            (self.root / "40%-60%" / modality).mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()):
            groups = self.paths.build_cloud_cover_test_paths(str(self.root))
        self.assertEqual([group[0] for group in groups], ["0-20%", "80%-100%"])
        self.assertEqual(tuple([Path(path) for path in paths] for paths in groups[0][1:]),
                         tuple([Path(path)] for path in a))
        self.assertEqual(groups[1][1:], tuple([path] for path in b))

    def test_train_cloud_cover_bins_merge_in_fixed_order(self):
        expected = []
        for cloud_cover in ("0-20%", "20%-40%", "40%-60%", "60%-80%", "80%-100%"):
            expected.append(self.pair(self.root / "test" / cloud_cover,
                                      "region_s2_cloudy_1_p1.tif"))
        with contextlib.redirect_stdout(io.StringIO()):
            actual = self.paths.build_dataset_split_paths(str(self.root), "test")
        self.assertEqual(actual, tuple([pair[i] for pair in expected] for i in range(3)))

    def test_empty_test_root_and_incomplete_test_group_fail(self):
        with self.assertRaises(ValueError):
            self.paths.build_cloud_cover_test_paths(str(self.root))
        pair = self.pair(self.root / "0-20%", "region_s2_cloudy_1_p1.tif")
        Path(pair[1]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.paths.build_cloud_cover_test_paths(str(self.root))

    def test_split_preserves_triplets_and_does_not_modify_global_rng(self):
        cloudy = [f"cloud{i}" for i in range(10)]
        sar = [f"sar{i}" for i in range(10)]
        target = [f"target{i}" for i in range(10)]
        state = random.getstate()
        shuffled = self.paths.split_paired_paths(cloudy, sar, target, seed=42)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(
            shuffled["train"][0],
            ["cloud7", "cloud3", "cloud2", "cloud8", "cloud5", "cloud6", "cloud9", "cloud4"])
        self.assertEqual(shuffled["val"], (["cloud0"], ["sar0"], ["target0"]))
        self.assertEqual(shuffled["test"], (["cloud1"], ["sar1"], ["target1"]))
        ordered = self.paths.split_paired_paths_in_order(cloudy, sar, target)
        self.assertEqual(ordered["val"], (["cloud8"], ["sar8"], ["target8"]))
        self.assertEqual(ordered["test"], (["cloud9"], ["sar9"], ["target9"]))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "rasterio")),
                     "torch, numpy and rasterio are required")
class DatasetTests(unittest.TestCase):
    def test_normalization_clips_and_uses_original_physical_ranges(self):
        import torch
        from dsgle.data.normalization import denormalize_optical, normalize_optical, normalize_sar, to_zero_one

        torch.testing.assert_close(
            normalize_optical(torch.tensor([-5., 0., 5000., 10000., 10005.])),
            torch.tensor([-1., -1., 0., 1., 1.]))
        torch.testing.assert_close(normalize_sar(torch.tensor([-30., -25., -12.5, 0., 3.])),
                                   torch.tensor([-1., -1., 0., 1., 1.]))
        torch.testing.assert_close(denormalize_optical(torch.tensor([-1., 0., 1.])),
                                   torch.tensor([0., 5000., 10000.]))
        torch.testing.assert_close(to_zero_one(torch.tensor([-1., 0., 1.])),
                                   torch.tensor([0., .5, 1.]))

    def test_real_tiff_dataset_and_single_image_have_matching_scaled_condition(self):
        import numpy as np
        import rasterio
        import torch
        from rasterio.transform import from_origin
        from dsgle.data.dataset import SEN12MSCRDataset, load_single_image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            optical = np.broadcast_to(np.array([-50., 0., 5000., 11000.], dtype=np.float32),
                                      (13, 3, 4)).copy()
            sar = np.broadcast_to(np.array([-30., -25., -12.5, 5.], dtype=np.float32),
                                  (2, 3, 4)).copy()
            paths = [root / "cloud.tif", root / "sar.tif", root / "target.tif"]
            profile = dict(driver="GTiff",
                           width=4,
                           height=3,
                           dtype="float32",
                           transform=from_origin(100., 50., 10., 10.),
                           crs="EPSG:4326")
            for path, array in zip(paths, (optical, sar, optical)):
                with rasterio.open(path, "w", count=array.shape[0], **profile) as dst:
                    dst.write(array)
            dataset = SEN12MSCRDataset([str(paths[0])], [str(paths[1])], [str(paths[2])])
            sample = dataset[0]
            single = load_single_image(*map(str, paths))
            self.assertEqual(len(dataset), 1)
            self.assertEqual(sample["filename"], "cloud.tif")
            self.assertEqual(tuple(sample["cond"].shape), (15, 3, 4))
            torch.testing.assert_close(sample["cond"][0, 0], torch.tensor([-1., -1., 0., 1.]))
            torch.testing.assert_close(sample["cond"][13, 0], torch.tensor([-1., -1., 0., 1.]))
            torch.testing.assert_close(sample["cond"], single["cond"][0])
            torch.testing.assert_close(sample["target"], single["target"][0])
            self.assertEqual(single["profile"]["crs"], rasterio.crs.CRS.from_epsg(4326))
            self.assertEqual(single["profile"]["transform"], profile["transform"])

    def test_dataset_rejects_empty_or_mismatched_path_lists(self):
        from dsgle.data.dataset import SEN12MSCRDataset

        with self.assertRaises(AssertionError):
            SEN12MSCRDataset([], [], [])
        with self.assertRaises(AssertionError):
            SEN12MSCRDataset(["cloud.tif"], [], ["target.tif"])


if __name__ == "__main__":
    unittest.main()
