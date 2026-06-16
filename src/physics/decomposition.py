import torch
import torch.nn as nn
import torch.nn.functional as F


class ForceDecomposition(nn.Module):
    """
    Phase-2 / Stage-B: Macro load decomposition (MoE gating)

    Input:  macro force/moment vector f in R^6 (typically normalized by dataset stats)
            f = [Fx, Fy, Fz, Mx, My, Mz]

    Output:
        alpha  : (B, num_modes)  simplex weights (softmax), used as MoE gating weights
        ctx_vec: (B, embed_dim)  context embedding used for FiLM modulation

    Notes
    -----
    - alpha is intended to *actually* gate multiple expert heads downstream (MoE),
      not only as a feature for FiLM.
    - We keep ctx_vec as the force embedding itself (can be extended later).
    """

    def __init__(self, embed_dim: int = 64, num_modes: int = 6, temperature: float = 1.0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_modes = int(num_modes)
        self.temperature = float(temperature)

        # Macro force encoder
        self.force_mlp = nn.Sequential(
            nn.Linear(6, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

        # Learnable mode queries (Q): represent canonical load patterns.
        # NOTE: These are *not* hard-coded physical modes; they are learnable prototypes.
        self.mode_queries = nn.Parameter(torch.randn(num_modes, embed_dim))

    def forward(self, force_vec: torch.Tensor):
        """
        Args:
            force_vec: (B, 6)
        Returns:
            alpha: (B, num_modes)
            ctx_vec: (B, embed_dim)
        """
        if force_vec.dim() != 2 or force_vec.size(-1) != 6:
            raise ValueError(f"force_vec must be (B, 6), got {tuple(force_vec.shape)}")

        f_emb = self.force_mlp(force_vec)  # (B, D)

        # Similarity scores between force embedding and each mode query.
        # Scale by sqrt(D) for stability (Transformer-style).
        scores = torch.matmul(f_emb, self.mode_queries.T) / (self.embed_dim ** 0.5)

        # Temperature-controlled softmax gating
        alpha = F.softmax(scores / max(self.temperature, 1e-6), dim=-1)

        # Context vector for FiLM (can be replaced by alpha-weighted queries if desired)
        ctx_vec = f_emb

        return alpha, ctx_vec
