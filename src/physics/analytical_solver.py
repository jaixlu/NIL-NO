import torch
import torch.nn as nn
from src.physics.geometric_utils import compute_centroid, compute_inertia_tensor


class MinimumPotentialSolver(nn.Module):
    """
    Stage-2: 基础分布生成 (Area-Weighted Physics)

    修正逻辑:
    1. 引入 coord_scale (反归一化因子)，在计算物理量(惯性张量、力臂)时临时恢复真实尺寸。
    2. 平动: f_i = (F_total / Area_total) * Area_i
    3. 转动: 基于最小势能原理，在真实物理空间求解角加速度，再映射回节点力。
    """

    def __init__(self):
        super().__init__()

    def forward(self, nodes, target_F, target_M, area, coord_scale=1.0):
        """
        Args:
            nodes: (B, N, 3) 归一化后的坐标 [-1, 1]
            target_F: (B, 3) 真实的物理力 (Newtons)
            target_M: (B, 3) 真实的物理力矩 (N*m 或 N*mm)
            area: (B, N, 1) 节点面积权重 (sum=1)
            coord_scale: (B, 1, 1) 或 float. 坐标缩放因子 (Real = Norm * Scale)
        Returns:
            p_base: (B, N, 3) 基础节点力分布 (Physical Newtons)
        """
        B, N, _ = nodes.shape
        device = nodes.device

        # --- 1. 临时恢复物理尺度的几何 (仅用于计算力臂和惯性) ---
        # 这样 r_real 的量级就是真实的物理长度
        nodes_real = nodes * coord_scale

        # 计算基于真实尺度的质心
        centroid_real = compute_centroid(nodes_real, area)  # (B, 3)

        # 计算基于真实尺度的惯性张量 J (B, 3, 3)
        J_real = compute_inertia_tensor(nodes_real, centroid_real, area)

        # r_real: 真实的物理力臂 (B, N, 3)
        r_real = nodes_real - centroid_real.unsqueeze(1)

        # --- 2. 平动部分 (Translational Component) ---
        # 理论公式: sigma = F / Total_Area
        # 由于我们归一化了 area (sum=1), 所以 Total_Area = 1
        # p_trans = F * area_i

        # total_area = torch.sum(area, dim=1, keepdim=True) # 应该是 1.0
        sigma_trans = target_F.unsqueeze(1)  # (B, 1, 3) Broadcast
        p_trans = sigma_trans * area  # (B, N, 3)

        # --- 3. 转动部分 (Rotational Component) ---
        # 求解: M = J * w  => w = J^-1 * M
        # 因为我们用了 J_real，这里的 w 是物理真实的角加速度项 (Force/Length)

        # 加微小正则项防止奇异
        J_reg = J_real + 1e-6 * torch.eye(3, device=device).unsqueeze(0) * J_real.mean(dim=(1, 2), keepdim=True)

        # w: (B, 3)
        w = torch.linalg.solve(J_reg, target_M.unsqueeze(-1)).squeeze(-1)

        # p_rot = (w x r_real) * area
        # 量纲分析: [w] * [r_real] * [area] = (F/L) * L * 1 = F (Force) -> 正确!
        w_expand = w.unsqueeze(1)  # (B, 1, 3)
        cross_term = torch.cross(w_expand.expand(-1, N, -1), r_real, dim=-1)

        p_rot = cross_term * area

        # --- 4. 组合 ---
        p_base = p_trans + p_rot

        return p_base