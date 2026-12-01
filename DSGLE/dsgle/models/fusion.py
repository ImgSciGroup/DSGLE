"""Structure-aware optical/SAR fusion and physical latent construction."""

import torch
import torch.nn as nn

from .common import InteractionBlock


class StructureAwareFusionModule(nn.Module):
    """Fuse optical and SAR states using spatial Z-score agreement."""
    def __init__(self, opt_channels=13, sar_channels=2):
        super().__init__()
        self.opt_channels = opt_channels
        self.sar_state_dim = opt_channels

        self.opt_encoder = InteractionBlock(in_channels=opt_channels,
                                            mid_channels=32,
                                            out_channels=opt_channels,
                                            kernel2=3,
                                            padding2=1)

        self.sar_identity = nn.Conv2d(sar_channels, self.sar_state_dim, kernel_size=1)
        self.sar_encoder = InteractionBlock(in_channels=sar_channels,
                                            mid_channels=32,
                                            out_channels=self.sar_state_dim,
                                            kernel2=3,
                                            padding2=1)

        self.sar_projection = nn.Conv2d(sar_channels, opt_channels, kernel_size=1)

        self.reliability_head = nn.Sequential(
            InteractionBlock(in_channels=26, mid_channels=32, out_channels=13), nn.Sigmoid())

    def forward(self, optical, sar):
        eps = 1e-6

        Sopt = optical + self.opt_encoder(optical)
        Ssar = self.sar_identity(sar) + self.sar_encoder(sar)

        sar_proj = self.sar_projection(sar)

        mean_opt = optical.mean(dim=(2, 3), keepdim=True)
        std_opt = optical.std(dim=(2, 3), keepdim=True).clamp(min=eps)
        opt_z = (optical - mean_opt) / std_opt
        opt_z = opt_z.clamp(-10, 10)

        mean_sar = sar_proj.mean(dim=(2, 3), keepdim=True)
        std_sar = sar_proj.std(dim=(2, 3), keepdim=True).clamp(min=eps)
        sar_z = (sar_proj - mean_sar) / std_sar
        sar_z = sar_z.clamp(-10, 10)

        diff_map = torch.abs(opt_z - sar_z)

        dot_product = (opt_z * sar_z).sum(dim=1, keepdim=True)
        norm_opt = torch.norm(opt_z, p=2, dim=1, keepdim=True).clamp(min=eps)
        norm_sar = torch.norm(sar_z, p=2, dim=1, keepdim=True).clamp(min=eps)
        cos_sim = dot_product / (norm_opt * norm_sar)
        cos_sim = torch.clamp(cos_sim, -1, 1)

        mean_cos = cos_sim.mean(dim=(2, 3), keepdim=True)
        std_cos = cos_sim.std(dim=(2, 3), keepdim=True).clamp(min=eps)
        cos_norm = (cos_sim - mean_cos) / std_cos
        cos_norm = cos_norm.clamp(-10, 10)

        Fc = cos_norm.repeat(1, 13, 1, 1)
        F_rel = torch.cat([diff_map, Fc], dim=1)
        fusion_gate = self.reliability_head(F_rel)

        old_opt, old_sar = Sopt, Ssar
        Sopt = old_opt + fusion_gate * old_sar
        Ssar = old_sar + (1 - fusion_gate) * old_opt

        return Sopt, Ssar, fusion_gate


class CrossFusionBlock(nn.Module):
    """Extract joint optical, SAR, and multiplicative interaction features."""
    def __init__(self, channels=13):
        super().__init__()
        self.coevolution_net = InteractionBlock(in_channels=3 * channels,
                                                mid_channels=32,
                                                out_channels=channels)

    def forward(self, opt_state, sar_state):
        correlation = opt_state * sar_state
        coevolution_feat = torch.cat([opt_state, sar_state, correlation], dim=1)
        G = self.coevolution_net(coevolution_feat)
        return G


class BandCollaborativeConstructionModule(nn.Module):
    """Build interleaved optical, mediation, and SAR latent bands."""
    def __init__(self, opt_channels=13, mediation_dim=13):
        super().__init__()
        self.opt_channels = opt_channels
        self.mediation_dim = mediation_dim

        self.band_embed = nn.Parameter(torch.randn(opt_channels, 1, 1))

        self.global_coextractor = CrossFusionBlock(13)

        self.band_q_proj = nn.Conv2d(1, 1, kernel_size=1)
        self.g_k_proj = nn.Conv2d(13, 13, kernel_size=1)
        self.g_v_proj = nn.Conv2d(13, 13, kernel_size=1)
        self.sar_k_proj = nn.Conv2d(13, 13, kernel_size=1)
        self.sar_v_proj = nn.Conv2d(13, 13, kernel_size=1)

        self.mediation_block = InteractionBlock(in_channels=1 + 1 + 13 + 13,
                                                mid_channels=32,
                                                out_channels=1)

        self.sm_fusion = nn.Conv2d(mediation_dim, mediation_dim, kernel_size=1)

    def forward(self, Sopt, Ssar):
        global_context = self.global_coextractor(Sopt, Ssar)

        G_k = self.g_k_proj(global_context)
        G_v = self.g_v_proj(global_context)
        Ssar_k = self.sar_k_proj(Ssar)
        Ssar_v = self.sar_v_proj(Ssar)

        G_k = G_k.clamp(-10, 10)
        Ssar_k = Ssar_k.clamp(-10, 10)

        Sm_list = []
        for i in range(self.opt_channels):
            Oi = Sopt[:, i:i + 1, :, :]
            ci = self.band_embed[i:i + 1, :, :].expand(Oi.shape[0], -1, Oi.shape[2], Oi.shape[3])

            Q_i = self.band_q_proj(Oi).clamp(-10, 10)

            # Select across all 13 channels for each optical band.
            att_G_i = torch.softmax(Q_i * G_k, dim=1)
            selected_G = att_G_i * G_v

            att_Ssar_i = torch.softmax(Q_i * Ssar_k, dim=1)
            selected_Ssar = att_Ssar_i * Ssar_v

            fuse_feat = torch.cat([Oi, ci, selected_G, selected_Ssar], dim=1)  # 1+1+13+13=28
            Mi = self.mediation_block(fuse_feat)
            Sm_list.append(Mi)

        Sm = torch.cat(Sm_list, dim=1)
        Sm = self.sm_fusion(Sm)

        # Preserve per-band optical/mediation/SAR ordering for existing weights.
        interleaved_fusion = torch.stack([Sopt, Sm, Ssar], dim=2).flatten(1, 2)
        S0 = interleaved_fusion

        return S0, Sm


class StrictPhysicalLatentGenerator(nn.Module):
    """Create the initial physical latent state through two fusion stages."""
    def __init__(self, opt_channels=13, sar_channels=2, mediation_dim=13, cond_dim=39):
        super().__init__()
        self.opt_channels = opt_channels
        self.latent_dim = opt_channels + mediation_dim + opt_channels
        self.cond_dim = cond_dim

        self.saf_module = StructureAwareFusionModule(opt_channels=opt_channels,
                                                     sar_channels=sar_channels)

        self.bcc_module = BandCollaborativeConstructionModule(opt_channels=opt_channels,
                                                              mediation_dim=mediation_dim)

    def forward(self, optical, sar):
        assert optical.dim() == 4 and optical.shape[1] == self.opt_channels, \
            f"Expected optical shape [B, {self.opt_channels}, H, W], got {tuple(optical.shape)}"
        assert sar.dim() == 4 and sar.shape[1] == 2, \
            f"Expected SAR shape [B, 2, H, W], got {tuple(sar.shape)}"
        assert optical.shape[0] == sar.shape[0] and optical.shape[2:] == sar.shape[2:], \
            f"Optical/SAR shape mismatch: optical={tuple(optical.shape)}, sar={tuple(sar.shape)}"

        Sopt, Ssar, fusion_gate = self.saf_module(optical, sar)

        S0, Sm = self.bcc_module(Sopt, Ssar)

        return S0, fusion_gate, Sopt, Ssar, Sm
