import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralBasisDecoder(nn.Module):
    """
    [修正版] 物理引导的神经基解码器
    Physics-Guided Neural Basis Decoder

    核心逻辑:
    1. 显式物理映射 (Physical Mapping): 利用 LBO 基函数将谱系数投影回点云空间。
       公式: S_base = Phi @ Z_local
    2. 神经残差修正 (Neural Correction): 利用 Cross-Attention 修复高频细节。
       公式: S_pred = S_base + Neural_Delta
    """

    def __init__(self, k_geo, hidden_dim=256, num_heads=4, out_dim=1):
        super().__init__()

        # --- 1. 几何编码器 (Query Encoder) ---
        # 输入: LBO特征向量 Phi (N, k_geo) -> 代表了物理空间中每个点的"坐标"
        self.geo_encoder = nn.Sequential(
            nn.Linear(k_geo, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # --- 2. 谱特征编码器 (Key/Value Encoder) ---
        # 输入: 局部谱系数 Z_local (k_geo, 1) -> 代表了频率域的能量分布
        self.coeff_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # --- 3. 交叉注意力 (Cross-Attention) ---
        # 作用: 将"谱空间特征"映射到"物理点云空间"
        # Query: 物理点特征 (我要在这个点预测应力)
        # Key/Value: 全局谱特征 (参考这些频率成分)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1
        )

        self.norm = nn.LayerNorm(hidden_dim)

        # --- 4. 残差映射头 (Residual MLP) ---
        # 将 Attention 的高维特征映射为 1D 的应力修正值
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, z_local, evecs):
        """
        Args:
            z_local: (B, k_geo, 1) 局部 LBO 谱系数 (已由 C_inv 映射回)
            evecs:   (B, N, k_geo) LBO 特征向量 (Phi 矩阵，定义在物理点云上)
        Returns:
            s_final: (B, N, 1)     最终预测的物理应力值
        """
        B, N, k_geo = evecs.shape

        # ========================================================
        # 步骤 1: 显式物理映射 (Explicit LBO Reconstruction)
        # ========================================================
        # 这就是您要求的"将谱空间的值映射到原始物理点云空间"！
        # 数学含义: S(x) = sum_i ( z_i * phi_i(x) )
        # 维度变换: (B, N, k) @ (B, k, 1) -> (B, N, 1)
        # 结果 s_analytical 是纯粹由谱理论决定的低频物理应力场。
        s_analytical = torch.matmul(evecs, z_local)

        # ========================================================
        # 步骤 2: 神经残差修正 (Neural Residual Correction)
        # ========================================================
        # 仅靠步骤1可能丢失高频细节（因为 k_geo 是截断的），
        # 我们用神经网络来修补这些细节。

        # 2.1 构建 Query (物理点云特征)
        # 告诉网络："我在这个几何位置 (evecs)，基础应力是 (s_analytical)"
        # 我们把基础解也喂给网络，让它知道在此基础上修补
        # (B, N, k) -> (B, N, H)
        query = self.geo_encoder(evecs)

        # 2.2 构建 Key/Value (谱空间特征)
        # (B, k, 1) -> (B, k, H)
        content = self.coeff_encoder(z_local)

        # 2.3 Cross-Attention
        # "对于每个物理点 (Query)，去谱空间 (Key) 里找需要的特征，加权聚合 (Value)"
        # Output: (B, N, H) -> 每个物理点的神经特征
        attn_out, _ = self.cross_attn(query, content, content)

        # 残差连接 + Norm
        x_features = self.norm(attn_out + query)

        # 2.4 映射为标量残差
        # (B, N, H) -> (B, N, 1)
        delta_s = self.head(x_features)

        # ========================================================
        # 步骤 3: 最终融合 (Final Fusion)
        # ========================================================
        # 物理基础解 + 神经修正量
        s_final = s_analytical + delta_s

        return s_final