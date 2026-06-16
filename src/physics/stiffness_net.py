import torch
import torch.nn as nn
import torch.nn.functional as F


class StiffnessNet(nn.Module):
    """
    Phase-2 / Stage-B: Mixture-of-Experts stiffness/modulation field predictor

    The network predicts a *log-modulation* field g(x) (not stiffness K directly).
    Downstream we map it into a bounded modulation gamma(x) = exp(beta * tanh(g(x))).

    Architecture:
        geo_features -> shared encoder -> FiLM(ctx) -> expert heads -> MoE mix via alpha

    Inputs:
        geo_features: (B, N, D_geo)     e.g. concat([nodes, HKS])
        ctx_vec     : (B, D_ctx)        from ForceDecomposition
        alpha       : (B, num_modes)    MoE gating weights

    Output:
        g: (B, N, 1)    log-modulation field
    """

    def __init__(
        self,
        geo_feat_dim: int,
        ctx_dim: int = 64,
        hidden_dim: int = 128,
        num_modes: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_modes = int(num_modes)
        self.hidden_dim = int(hidden_dim)

        # Shared geometry feature encoder
        self.geo_encoder = nn.Sequential(
            nn.Linear(geo_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # FiLM modulation (feature-wise linear modulation)
        self.film_scale = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.film_shift = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.dropout = nn.Dropout(p=float(dropout)) if dropout and dropout > 0 else nn.Identity()

        # Expert heads: each predicts g_m(x)
        self.expert_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            for _ in range(self.num_modes)
        ])

    def forward(
        self,
        geo_features: torch.Tensor,
        ctx_vec: torch.Tensor,
        alpha: torch.Tensor,
        return_experts: bool = False,
    ):
        """
        Args:
            geo_features: (B, N, D_geo)
            ctx_vec: (B, D_ctx)
            alpha: (B, num_modes) or None (uniform mix)
            return_experts: if True, also return g_stack (B, N, num_modes)
        Returns:
            g: (B, N, 1)
            (optional) g_stack: (B, N, num_modes)
        """
        if geo_features.dim() != 3:
            raise ValueError(f"geo_features must be (B,N,D), got {tuple(geo_features.shape)}")
        if ctx_vec.dim() != 2:
            raise ValueError(f"ctx_vec must be (B,D), got {tuple(ctx_vec.shape)}")

        B, N, _ = geo_features.shape

        x = self.geo_encoder(geo_features)  # (B, N, H)

        # FiLM modulation (small scale for stability)
        scale = self.film_scale(ctx_vec).unsqueeze(1)  # (B,1,H)
        shift = self.film_shift(ctx_vec).unsqueeze(1)  # (B,1,H)
        x = x * (1.0 + 0.1 * scale) + 0.1 * shift
        x = F.silu(x)
        x = self.dropout(x)

        # Experts
        g_list = [head(x) for head in self.expert_heads]  # list of (B,N,1)
        g_stack = torch.cat(g_list, dim=-1)               # (B,N,num_modes)

        # MoE mix
        if alpha is None:
            alpha = torch.full((B, self.num_modes), 1.0 / self.num_modes, device=g_stack.device, dtype=g_stack.dtype)
        else:
            if alpha.dim() != 2 or alpha.size(-1) != self.num_modes:
                raise ValueError(f"alpha must be (B,{self.num_modes}), got {tuple(alpha.shape)}")

        g = torch.sum(g_stack * alpha.unsqueeze(1), dim=-1, keepdim=True)  # (B,N,1)

        if return_experts:
            return g, g_stack
        return g
