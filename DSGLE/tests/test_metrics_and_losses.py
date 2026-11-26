"""Numeric regression checks for the published training/evaluation scales."""

import unittest

import torch


class NumericTests(unittest.TestCase):
    def test_identical_images_have_zero_edge_loss_and_epsilon_charbonnier(self):
        try:
            from dsgle.losses import charbonnier_loss, edge_loss
        except ImportError as exc:
            self.fail(f"Loss implementation is unavailable: {exc}")
        image = torch.zeros(1, 13, 6, 6)
        self.assertAlmostEqual(charbonnier_loss(image, image).item(), 1e-6, places=10)
        self.assertEqual(edge_loss(image, image).item(), 0.0)

    def test_errors_use_zero_one_scale(self):
        try:
            from dsgle.metrics import mean_absolute_error, root_mean_squared_error
        except ImportError as exc:
            self.fail(f"Metric implementation is unavailable: {exc}")
        pred, target = torch.ones(1, 13, 3, 3), torch.zeros(1, 13, 3, 3)
        self.assertEqual(mean_absolute_error(pred, target), 0.5)
        self.assertEqual(root_mean_squared_error(pred, target), 0.5)


if __name__ == "__main__":
    unittest.main()
