"""Differentiable training step and restoration over the shared evolution model."""

import torch

from ..losses import charbonnier_loss, edge_loss


class TimeModulatedEvolutionTrainer:
    def __init__(self, model, device, evolve_steps=3, loss_alpha=0.8):
        self.model = model.to(device)
        self.device = device
        self.evolve_steps = evolve_steps
        self.dt = 1.0 / (self.evolve_steps - 1)
        self.model.evolve_steps = evolve_steps
        self.loss_alpha = float(loss_alpha)

    def training_step(self, x_clear, cond):
        B, C, H, W = x_clear.shape
        assert C == 13, f"Expected clear target with 13 channels, got {C}"
        assert cond.dim() == 4 and cond.shape[1] == 15, \
            f"Expected condition with 15 channels, got {tuple(cond.shape)}"
        assert cond.shape[0] == B and cond.shape[2:] == (H, W), \
            f"Target/condition shape mismatch: target={tuple(x_clear.shape)}, cond={tuple(cond.shape)}"

        S_0, C_0, S_sar, _ = self.model.get_initial_state(cond)
        time_steps = torch.linspace(0.0, 1.0, self.evolve_steps, device=self.device)

        S_seq, _, _ = self.model.evolve_latent(S_0, C_0, S_sar, time_steps)
        S_final = S_seq[-1]

        x_final = self.model.decoder(S_final)

        x_final = torch.nan_to_num(x_final, nan=0.0, posinf=1.0, neginf=-1.0)

        char_loss = charbonnier_loss(x_final, x_clear)
        edge_loss_val = edge_loss(x_final, x_clear)
        total_loss = self.loss_alpha * char_loss + (1.0 - self.loss_alpha) * edge_loss_val

        return (total_loss, char_loss.item(), edge_loss_val.item(), x_final.clamp(-1, 1))

    def restore(self, cond, return_velocity=False, return_cond=False):
        S_0, C_0, S_sar, _ = self.model.get_initial_state(cond)
        time_steps = torch.linspace(0.0, 1.0, self.evolve_steps, device=self.device)
        S_seq, C_seq, v_seq = self.model.evolve_latent(S_0, C_0, S_sar, time_steps)
        final_pred = self.model.decoder(S_seq[-1])

        if return_velocity and return_cond:
            return final_pred.clamp(-1, 1), S_seq, v_seq, C_seq
        elif return_velocity:
            return final_pred.clamp(-1, 1), S_seq, v_seq
        elif return_cond:
            return final_pred.clamp(-1, 1), S_seq, C_seq
        else:
            return final_pred.clamp(-1, 1)
