"""Standalone behavior checks; native Mamba inference requires CUDA."""

import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from dsgle.models.condition import SARGuidedConditionEvolver
from dsgle.models.evolution import get_timestep_embedding
from dsgle.models.fusion import StrictPhysicalLatentGenerator


class FusionTests(unittest.TestCase):
    def test_latent_bands_keep_optical_mediation_sar_order(self):
        torch.manual_seed(12)
        generator = StrictPhysicalLatentGenerator().eval()
        optical = torch.randn(1, 13, 6, 6)
        sar = torch.randn(1, 2, 6, 6)
        with torch.no_grad():
            latent, gate, optical_state, sar_state, mediation = generator(optical, sar)
        self.assertEqual(tuple(latent.shape), (1, 39, 6, 6))
        torch.testing.assert_close(latent[:, 0::3], optical_state)
        torch.testing.assert_close(latent[:, 1::3], mediation)
        torch.testing.assert_close(latent[:, 2::3], sar_state)
        self.assertTrue(torch.isfinite(latent).all().item())
        self.assertTrue(((gate >= 0) & (gate <= 1)).all().item())

    def test_constant_modalities_produce_finite_latents_and_gradients(self):
        generator = StrictPhysicalLatentGenerator()
        optical = torch.ones(1, 13, 6, 6, requires_grad=True)
        sar = torch.zeros(1, 2, 6, 6, requires_grad=True)
        latent, *_ = generator(optical, sar)
        latent.square().mean().backward()
        self.assertTrue(torch.isfinite(latent).all().item())
        self.assertTrue(torch.isfinite(optical.grad).all().item())
        self.assertTrue(torch.isfinite(sar.grad).all().item())

    def test_wrong_sar_channels_are_rejected(self):
        with self.assertRaises(AssertionError):
            StrictPhysicalLatentGenerator()(torch.zeros(1, 13, 6, 6), torch.zeros(1, 3, 6, 6))


class ConditionTests(unittest.TestCase):
    def test_zero_step_leaves_condition_unchanged(self):
        evolver = SARGuidedConditionEvolver().eval()
        previous = torch.randn(2, 39, 6, 6)
        updated = evolver(previous, torch.randn_like(previous), torch.randn(2, 13, 6, 6), dt=0.0)
        torch.testing.assert_close(updated, previous, rtol=0, atol=0)

    def test_time_control_and_step_size_scale_residual_update(self):
        evolver = SARGuidedConditionEvolver().eval()
        with torch.no_grad():
            for parameter in evolver.time_mlp.parameters():
                parameter.zero_()
            evolver.update_net[0].weight.zero_()
            evolver.update_net[0].bias.fill_(torch.atanh(torch.tensor(0.25)).item())
        previous = torch.zeros(2, 39, 6, 6)
        sar = torch.randn(2, 13, 6, 6)
        with torch.no_grad():
            updated = evolver(previous,
                              torch.ones_like(previous),
                              sar,
                              dt=0.5,
                              t=torch.tensor([0.0, 1.0]))
        # Sigmoid(0) * tanh(atanh(0.25)) * dt = 0.5 * 0.25 * 0.5.
        torch.testing.assert_close(updated, torch.full_like(previous, 0.0625))

    def test_initial_condition_uses_gate_and_sar_state(self):
        evolver = SARGuidedConditionEvolver().eval()
        sar = torch.randn(1, 13, 6, 6)
        with torch.no_grad():
            gated = evolver.initialize_condition(torch.zeros_like(sar), sar)
            zero_input = evolver.initialize_condition(torch.ones_like(sar), torch.zeros_like(sar))
            visible = evolver.initialize_condition(torch.ones_like(sar), sar)
        torch.testing.assert_close(gated, zero_input, rtol=0, atol=0)
        self.assertFalse(torch.allclose(gated, visible))


class ImportAndEmbeddingTests(unittest.TestCase):
    def test_component_imports_do_not_load_optional_native_dependencies(self):
        root = str(Path(__file__).resolve().parents[1])
        code = """
import importlib.abc
import sys
class BlockNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'mamba_ssm', 'einops'}:
            raise ImportError('Optional native dependency intentionally unavailable')
sys.meta_path.insert(0, BlockNative())
from dsgle.models import TimeModulatedLatentEvolution
from dsgle.models.fusion import StrictPhysicalLatentGenerator
from dsgle.models.condition import SARGuidedConditionEvolver
StrictPhysicalLatentGenerator()
SARGuidedConditionEvolver()
assert 'mamba_ssm' not in sys.modules
assert 'einops' not in sys.modules
"""
        completed = subprocess.run([sys.executable, "-c", code],
                                   cwd=root,
                                   capture_output=True,
                                   text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_embedding_at_zero_and_odd_dimension(self):
        embedding = get_timestep_embedding(torch.tensor([0.0]), embedding_dim=5, device="cpu")
        torch.testing.assert_close(embedding, torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]]))


@unittest.skipUnless(torch.cuda.is_available()
                     and importlib.util.find_spec("mamba_ssm") is not None,
                     "Native Mamba inference requires mamba-ssm and CUDA")
class NativeModelTests(unittest.TestCase):
    def test_checkpoint_round_trip_and_native_evolution(self):
        from dsgle.models import TimeModulatedLatentEvolution

        torch.manual_seed(7)
        model = TimeModulatedLatentEvolution().cuda().eval()
        state = model.state_dict()
        self.assertEqual(tuple(state["latent_generator.bcc_module.band_embed"].shape), (13, 1, 1))
        self.assertEqual(tuple(state["cond_evolver.sobel_x_kernel"].shape), (1, 1, 3, 3))
        self.assertEqual(tuple(state["velocity_evolver.mamba.mamba.mamba.in_proj.weight"].shape),
                         (156, 78))
        self.assertEqual(tuple(state["decoder.output_conv.weight"].shape), (13, 64, 3, 3))
        self.assertEqual(tuple(state["latent_memory.memory_conv.0.weight"].shape), (39, 39, 3, 3))
        checkpoint = io.BytesIO()
        torch.save(state, checkpoint)
        checkpoint.seek(0)
        restored = TimeModulatedLatentEvolution().cuda().eval()
        result = restored.load_state_dict(torch.load(checkpoint, map_location="cuda"), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        condition = torch.randn(1, 15, 6, 6, device="cuda")
        with torch.no_grad():
            initial, initial_condition, sar_state, _ = model.get_initial_state(condition)
            states, conditions, velocities = model.evolve_latent(initial, initial_condition,
                                                                 sar_state, [0.0, 0.5, 1.0])
            prediction = model.decoder(states[-1])
            other_initial, other_condition, other_sar, _ = restored.get_initial_state(condition)
            other_states, _, _ = restored.evolve_latent(other_initial, other_condition, other_sar,
                                                        [0.0, 0.5, 1.0])
            other_prediction = restored.decoder(other_states[-1])
        self.assertEqual(len(states), 3)
        self.assertEqual(len(conditions), 3)
        self.assertEqual(len(velocities), 2)
        self.assertEqual(tuple(prediction.shape), (1, 13, 6, 6))
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertTrue((prediction.abs() <= 1).all().item())
        torch.testing.assert_close(other_prediction, prediction, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
