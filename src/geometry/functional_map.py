'''


'''


import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np



from src.geometry.spectral_ops import SpectralOps


class CanonicalSpace:
    """
    对应 A2: 管理 Canonical Space 的构建
    """

    def __init__(self, k_can=64):
        self.k_can = k_can
        self.U_can = None  # (k_geo, k_can) 投影基
        self.s_values = None  # 奇异值 (用于 scree plot)

    def fit(self, all_spectral_coefficients):
        """
        对所有几何的 Probe 谱系数做 PCA
        Args:
            all_spectral_coefficients: list of (k_geo, S) arrays
        """
        # 拼接构建大矩阵 A: (k_geo, Total_Probes)
        A = np.hstack(all_spectral_coefficients)

        # SVD: A = U * Sigma * V^T
        # U 的前 k_can 列即为 Canonical Basis
        U, S, Vt = np.linalg.svd(A, full_matrices=False)

        self.U_can = U[:, :self.k_can]
        self.s_values = S
        print(
            f"Canonical Space built. Explained variance ratio (top {self.k_can}): {np.sum(S[:self.k_can]) / np.sum(S):.4f}")

    def get_canonical_basis(self):
        return torch.tensor(self.U_can, dtype=torch.float32)


class FunctionalMapSolver(nn.Module):
    """
    对应 A4, A5: 求解单个几何的映射矩阵 C_i
    """

    def __init__(self, k_geo, k_can, device='cpu'):
        super().__init__()
        self.k_geo = k_geo
        self.k_can = k_can
        self.device = device

        # C_i 是我们要优化的参数 (k_can, k_geo)
        # 也就是将几何谱系数 (k_geo, 1) 映射到 Canonical 谱系数 (k_can, 1)
        # beta = C @ alpha
        self.C = nn.Parameter(torch.eye(k_can, k_geo))

    def init_closed_form(self, alpha_geo, alpha_can, lambda_reg=1e-3):
        """
        A4: 闭式解初始化 (Ridge Regression)
        min || C * alpha_geo - alpha_can ||^2
        """
        # alpha_geo: (k_geo, num_descs)
        # alpha_can: (k_can, num_descs)

        # C = B * A^T * (A * A^T + lambda * I)^-1
        A = alpha_geo.to(self.device)
        B = alpha_can.to(self.device)

        # Ridge solution
        rhs = torch.matmul(A, A.T) + lambda_reg * torch.eye(self.k_geo).to(self.device)
        lhs = torch.matmul(B, A.T)

        C_init = torch.linalg.solve(rhs, lhs.T).T  # solve AX=B -> X

        with torch.no_grad():
            self.C.data = C_init

    def compute_loss(self, alpha_geo, alpha_can, evals_geo, evals_can, lambda_params):
        """
        A5: 计算复合 Loss (包含修复后的 Commutativity 项)
        Args:
            evals_geo: (k_geo,) 当前几何的特征值
            evals_can: (k_can,) Canonical 空间的特征值 (通常取所有几何特征值的均值)
        """
        # 1. Descriptor Loss (对齐)
        term_desc = torch.norm(torch.matmul(self.C, alpha_geo) - alpha_can, p='fro') ** 2

        # 2. Commutativity Loss (对易性) - 修复版
        # 目标: || W_c * (C * Lambda_geo - Lambda_can * C) ||^2

        # 构建对角矩阵
        Lambda_geo_mat = torch.diag(evals_geo)  # (k_geo, k_geo)
        Lambda_can_mat = torch.diag(evals_can)  # (k_can, k_can)

        # 算子交换误差: (k_can, k_geo)
        # C @ L_geo -> 把几何频率映射过去
        # L_can @ C -> 在 Canonical 空间应用频率算子
        comm_err = torch.matmul(self.C, Lambda_geo_mat) - torch.matmul(Lambda_can_mat, self.C)

        # 频谱权重 W_c (如图 A5 所述: 强调低频)
        # 我们构建一个对角权重矩阵，索引越小权重越大
        # 简单策略: exp(-index / scale) 或者 1/sqrt(index+1)
        if not hasattr(self, 'W_c_diag'):
            # 在第一次运行时初始化权重 (放到 GPU)
            indices = torch.arange(self.k_can, device=self.device, dtype=torch.float32)
            # 权重设计：前 20 个权重为 1.0，后面衰减。或者用平滑衰减。
            # 这里用 inverse 衰减：w_i = 1 / (1 + i/10)
            weights = 1.0 / (1.0 + indices / 10.0)
            self.W_c_diag = torch.diag(weights)

        # 加权
        weighted_comm_err = torch.matmul(self.W_c_diag, comm_err)
        term_comm = torch.norm(weighted_comm_err, p='fro') ** 2

        # 3. Orthogonality Loss
        I = torch.eye(self.k_can).to(self.device)
        term_orth = torch.norm(torch.matmul(self.C, self.C.T) - I, p='fro') ** 2

        # 4. Tikhonov
        term_reg = torch.norm(self.C, p='fro') ** 2

        # 总 Loss
        total_loss = (term_desc
                      + lambda_params.get('comm', 0.5) * term_comm
                      + lambda_params.get('orth', 1.0) * term_orth
                      + lambda_params.get('reg', 0.01) * term_reg)

        return total_loss

    def optimize(self, alpha_geo, alpha_can, evals_geo, evals_can, steps=2000, lr=1e-3):
        """
        A5: 梯度下降精调
        """
        optimizer = optim.Adam([self.C], lr=lr)
        lambdas = {'orth': 1.0, 'reg': 0.1}

        alpha_geo = alpha_geo.to(self.device)
        alpha_can = alpha_can.to(self.device)
        evals_geo = evals_geo.to(self.device)
        evals_can = evals_can.to(self.device)

        for i in range(steps):
            optimizer.zero_grad()
            loss = self.compute_loss(alpha_geo, alpha_can, evals_geo, evals_can, lambdas)
            loss.backward()
            optimizer.step()

            if i % 500 == 0:
                print(f"Step {i}, Loss: {loss.item():.6f}")

        return self.C.detach()