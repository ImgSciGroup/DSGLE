"""Complete time-modulated latent evolution network."""

import torch
import torch.nn as nn

from .condition import SARGuidedConditionEvolver
from .decoder import ResidualTextureDecoder
from .evolution import LatentMemoryModule, TimeModulatedVelocityEvolver, get_timestep_embedding
from .fusion import StrictPhysicalLatentGenerator


class TimeModulatedLatentEvolution(nn.Module):
    """Couple physical latent generation, condition updates, and latent evolution."""
    def __init__(self,
                 opt_channels=13,
                 cond_channels=15,
                 latent_dim=39,
                 time_dim=32,
                 evolve_steps=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.opt_channels = opt_channels
        self.time_dim = time_dim
        self.evolve_steps = evolve_steps

        self.latent_generator = StrictPhysicalLatentGenerator(opt_channels=opt_channels,
                                                              sar_channels=2,
                                                              mediation_dim=13,
                                                              cond_dim=latent_dim)

        self.cond_evolver = SARGuidedConditionEvolver(latent_dim=latent_dim,
                                                      sar_state_dim=13,
                                                      cond_dim=latent_dim)

        self.velocity_evolver = TimeModulatedVelocityEvolver(latent_dim=latent_dim,
                                                             time_dim=time_dim)

        self.decoder = ResidualTextureDecoder(latent_dim=latent_dim, opt_channels=opt_channels)

        self.latent_memory = LatentMemoryModule(latent_dim=latent_dim)

    def get_initial_state(self, cond):
        assert cond.dim() == 4 and cond.shape[1] == 15, \
            f"Expected condition shape [B, 15, H, W] = 13 optical + 2 SAR, got {tuple(cond.shape)}"
        cloudy_opt = cond[:, :13, :, :]
        sar = cond[:, 13:, :, :]

        S_0, fusion_gate, Sopt, Ssar, Sm = self.latent_generator(cloudy_opt, sar)

        C_0 = self.cond_evolver.initialize_condition(fusion_gate, Ssar)

        return S_0, C_0, Ssar, cloudy_opt

    def forward_step(self, S_t, C_t, t, S_sar, dt):
        t_emb = get_timestep_embedding(t, self.time_dim, S_t.device)

        v = self.velocity_evolver(S_t, C_t, t_emb)

        S_next = S_t + dt * v

        S_next = self.latent_memory(S_next, S_t)

        C_next = self.cond_evolver(C_t, S_next, S_sar, dt, t)

        return v, S_next, C_next

    def evolve_latent(self, S_0, C_0, S_sar, time_steps):
        S_t = S_0
        C_t = C_0
        dt = 1.0 / (self.evolve_steps - 1)

        S_seq = [S_t]
        C_seq = [C_t]
        v_seq = []

        for t_val in time_steps[1:]:
            v, S_t, C_t = self.forward_step(
                S_t, C_t,
                torch.tensor([t_val], device=S_t.device).repeat(S_t.shape[0]), S_sar, dt)
            S_seq.append(S_t)
            C_seq.append(C_t)
            v_seq.append(v.detach().cpu().numpy())

        return S_seq, C_seq, v_seq
