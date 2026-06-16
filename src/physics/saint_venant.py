import torch
import torch.nn as nn
import torch.nn.functional as F

from .analytical_solver import MinimumPotentialSolver
from .decomposition import ForceDecomposition
from .stiffness_net import StiffnessNet
from .geometric_utils import compute_centroid


def _weighted_l2(field: torch.Tensor, area: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    field: (B,N,3) or (B,N,1)
    area : (B,N,1)
    return: (B,1) weighted L2 norm
    """
    if field.dim() == 2:
        field = field.unsqueeze(-1)
    sq = (field ** 2).sum(dim=-1, keepdim=True)  # (B,N,1)
    val = torch.sum(sq * area, dim=1)  # (B,1)
    return torch.sqrt(val + eps)


class SaintVenantModule(nn.Module):
    """
    Phase-2 Lifting Module:
    (F, M)  ->  pseudo nodal force field p(x) on local manifold domain.

    Design principle (paper-friendly):
      1) Base field p_base is analytic (Saint-Venant / minimum potential).
      2) Learned modulation gamma(x) is *small* and *smooth* (mechanism regularized).
      3) A physics projection step corrects residual to satisfy exact equilibrium.
    """

    def __init__(self, geo_dim=3 + 16, force_stats=None, stress_stats=None):
        super().__init__()
        self.solver = MinimumPotentialSolver()
        self.decomposer = ForceDecomposition()

        # stiffness field network (returns positive K)
        self.stiffness_net = StiffnessNet(geo_feat_dim=geo_dim, ctx_dim=64, hidden_dim=128)

        # === [修改点 1] 存储 Min/Max 而非 Mean/Std ===
        if force_stats is None:
            # 默认值防崩
            self.force_min = nn.Parameter(torch.zeros(6), requires_grad=False)
            self.force_max = nn.Parameter(torch.ones(6), requires_grad=False)
        else:
            self.force_min = nn.Parameter(force_stats['min'].float().clone().detach(), requires_grad=False)
            self.force_max = nn.Parameter(force_stats['max'].float().clone().detach(), requires_grad=False)

        if stress_stats is None:
            self.stress_min = nn.Parameter(torch.tensor(0.0), requires_grad=False)
            self.stress_max = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        else:
            self.stress_min = nn.Parameter(stress_stats['min'].float().clone().detach(), requires_grad=False)
            self.stress_max = nn.Parameter(stress_stats['max'].float().clone().detach(), requires_grad=False)

    @torch.no_grad()
    def _compute_FM(self, nodes_real: torch.Tensor, p: torch.Tensor, area: torch.Tensor):
        """
        nodes_real: (B,N,3) physical coords
        p        : (B,N,3) nodal forces (already integrated over area)
        area     : (B,N,1) area weights for centroid
        """
        centroid = compute_centroid(nodes_real, area)  # (B,3)
        r = nodes_real - centroid.unsqueeze(1)         # (B,N,3)
        F_pred = torch.sum(p, dim=1)                   # (B,3)
        M_pred = torch.sum(torch.cross(r, p, dim=-1), dim=1)  # (B,3)
        return F_pred, M_pred

    def forward(self, nodes, hks, macro_force_norm, area, geo_scale, true_stress=None, return_debug=False):
        """
        nodes: (B,N,3) normalized coords
        hks  : (B,N,T)
        macro_force_norm: (B,6) normalized (F,M)
        area : (B,N,1)  (sum approx 1)
        geo_scale: (B,) or scalar tensor
        true_stress: (B,N) or (B,N,1) normalized stress (optional; only for weak shape loss)
        """
        device = nodes.device
        B, N, _ = nodes.shape
        scale_view = geo_scale.view(-1, 1, 1).to(device)

        # === [修改点 2] 反归一化 Force (Min-Max Inverse) ===
        # 公式: real = (norm + 1) / 2 * (max - min) + min
        f_range = self.force_max - self.force_min
        real_force_vec = (macro_force_norm + 1.0) / 2.0 * f_range + self.force_min

        target_F = real_force_vec[:, 0:3]
        target_M = real_force_vec[:, 3:6]

        Fr = torch.norm(target_F, dim=1, keepdim=True) + 1e-12
        Mr = torch.norm(target_M, dim=1, keepdim=True) + 1e-12

        # ctx from decomposition (still uses normalized macro for stability)
        alpha, ctx_vec = self.decomposer(macro_force_norm)

        # base lifting (physical nodal forces)
        p_base = self.solver(nodes, target_F, target_M, area, coord_scale=scale_view)

        # learned modulation
        geo_input = torch.cat([nodes, hks], dim=-1)  # (B,N,3+T)
        K = self.stiffness_net(geo_input, ctx_vec, alpha)   # (B,N,1), positive

        # normalize K to avoid trivial scaling drift (area-weighted mean = 1)
        K_avg = torch.sum(K * area, dim=1, keepdim=True) / (torch.sum(area, dim=1, keepdim=True) + 1e-12)
        gamma = K / (K_avg + 1e-12)                  # (B,N,1)

        # pre-projection field
        p_tilde = p_base * gamma                     # (B,N,3)

        # compute pre-projection residual
        nodes_real = nodes * scale_view
        centroid_real = compute_centroid(nodes_real, area)
        r_real = nodes_real - centroid_real.unsqueeze(1)
        F_tilde = torch.sum(p_tilde, dim=1)
        M_tilde = torch.sum(torch.cross(r_real, p_tilde, dim=-1), dim=1)
        dF = target_F - F_tilde
        dM = target_M - M_tilde

        res = torch.sqrt((torch.norm(dF, dim=1, keepdim=True) / Fr) ** 2 +
                         (torch.norm(dM, dim=1, keepdim=True) / Mr) ** 2)  # (B,1)

        # projection correction dp (exact equilibrium correction)
        dp = self.solver(nodes, dF, dM, area, coord_scale=scale_view)
        p_final = p_tilde + dp

        # post-check (should be near machine precision)
        F_final = torch.sum(p_final, dim=1)
        M_final = torch.sum(torch.cross(r_real, p_final, dim=-1), dim=1)
        relF = torch.norm(F_final - target_F, dim=1, keepdim=True) / Fr
        relM = torch.norm(M_final - target_M, dim=1, keepdim=True) / Mr

        # proj correction ratio
        proj_rel = _weighted_l2(dp, area) / (_weighted_l2(p_tilde, area) + 1e-12)  # (B,1)

        # regularizers: keep modulation mild (not frequency yet)
        loss_gamma_amp = torch.mean((gamma - 1.0) ** 2)
        loss_smooth = torch.mean(torch.abs(gamma - 1.0))  # simple; frequency regularization should be done in canonical domain

        # === [修改点 3] 反归一化 Stress (用于 loss_shape) ===
        loss_shape = torch.tensor(0.0, device=device)
        if true_stress is not None:
            if true_stress.dim() == 3:
                true_stress = true_stress.squeeze(-1)

            # 公式: real = (norm + 1) / 2 * (max - min) + min
            s_range = self.stress_max - self.stress_min
            true_stress_phys = (true_stress + 1.0) / 2.0 * s_range + self.stress_min

            s = true_stress_phys.view(B, -1)
            p_norm = torch.norm(p_final, dim=-1).view(B, -1)
            loss_shape = 1.0 - F.cosine_similarity(p_norm, s, dim=1).mean()

        losses = {
            "relF": relF.mean(),
            "relM": relM.mean(),
            "res": res.mean(),
            "proj_rel": proj_rel.mean(),
            "loss_gamma_amp": loss_gamma_amp,
            "loss_smooth": loss_smooth,
            "loss_shape": loss_shape,
            "gamma_min": gamma.min().detach(),
            "gamma_max": gamma.max().detach(),
            "gamma_mean": gamma.mean().detach(),
        }

        if return_debug:
            debug = {
                "p_base": p_base.detach(),
                "p_tilde": p_tilde.detach(),
                "dp": dp.detach(),
                "gamma": gamma.detach(),
            }
            return p_final, losses, debug

        return p_final, losses
