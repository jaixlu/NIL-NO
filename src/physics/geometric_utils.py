import torch


def compute_centroid(nodes, area):
    """
    计算加权质心
    Args:
        nodes: (B, N, 3)
        area: (B, N, 1)  <-- 新增输入: 节点控制面积
    Returns:
        centroid: (B, 3)
    """
    # 物理公式: C = \sum (x_i * m_i) / \sum m_i
    # 这里的 mass 对应 area
    total_area = torch.sum(area, dim=1, keepdim=True) + 1e-8
    weighted_nodes = nodes * area
    centroid = torch.sum(weighted_nodes, dim=1) / total_area.squeeze(1)

    return centroid


def compute_inertia_tensor(nodes, centroid, area):
    """
    计算加权惯性张量 J
    Args:
        nodes: (B, N, 3)
        centroid: (B, 3)
        area: (B, N, 1) <-- 新增输入
    """
    B, N, _ = nodes.shape
    # r: 相对坐标 (B, N, 3)
    r = nodes - centroid.unsqueeze(1)

    x = r[..., 0]
    y = r[..., 1]
    z = r[..., 2]

    # 获取面积权重 (B, N)
    w = area.squeeze(-1)

    # 加权积分 I = \sum (r^2) * dA
    Ixx = torch.sum((y ** 2 + z ** 2) * w, dim=1)
    Iyy = torch.sum((x ** 2 + z ** 2) * w, dim=1)
    Izz = torch.sum((x ** 2 + y ** 2) * w, dim=1)

    Ixy = -torch.sum(x * y * w, dim=1)
    Ixz = -torch.sum(x * z * w, dim=1)
    Iyz = -torch.sum(y * z * w, dim=1)

    # 组装
    r0 = torch.stack([Ixx, Ixy, Ixz], dim=1)
    r1 = torch.stack([Ixy, Iyy, Iyz], dim=1)
    r2 = torch.stack([Ixz, Iyz, Izz], dim=1)

    I_tensor = torch.stack([r0, r1, r2], dim=1)  # (B, 3, 3)

    return I_tensor


def compute_cross_product_matrix(r):
    """
    构造向量 r 的反对称叉乘矩阵 [r]_x (保持不变)
    """
    zeros = torch.zeros_like(r[..., 0])
    x, y, z = r[..., 0], r[..., 1], r[..., 2]

    row0 = torch.stack([zeros, -z, y], dim=-1)
    row1 = torch.stack([z, zeros, -x], dim=-1)
    row2 = torch.stack([-y, x, zeros], dim=-1)

    return torch.stack([row0, row1, row2], dim=-2)