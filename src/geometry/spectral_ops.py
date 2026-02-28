'''
Phase 1: 几何计算与特征提取

'''


import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.neighbors import kneighbors_graph
import torch


class SpectralOps:
    """
    几何谱分析工具类：负责 LBO 计算、特征分解、描述子计算
    """

    @staticmethod
    def compute_graph_laplacian(vertices, k=10):
        """
        [修改版] 引入质量矩阵 M (Mass Matrix)
        针对点云数据，使用 k-NN 构建 Graph Laplacian 和基于逆密度的 Mass Matrix。
        """
        n_vertices = vertices.shape[0]

        # 1. 构建 k-NN 邻接图 (根据欧氏距离)
        # mode='distance' 返回距离权重
        adj_matrix = kneighbors_graph(vertices, n_neighbors=k, mode='distance', include_self=False)

        # --- [新增] Mass Matrix 计算开始 ---
        # 计算每个点到其 k 个邻居的距离之和
        # adj_matrix 是 CSR 格式，sum(axis=1) 可以快速按行求和
        sum_dist = np.array(adj_matrix.sum(axis=1)).flatten()

        # 计算平均距离 (每个点有 k 个邻居)
        avg_dist = sum_dist / k

        # 估算局部面积 A_i ~ avg_dist^2
        # 这是对 Voronoi 面积的一种经验性近似
        area_approx = avg_dist ** 2

        # [关键] 归一化总面积为 1
        # 这消除了点数密度(N)和几何物理尺寸对特征值量级的影响
        total_area = np.sum(area_approx)
        if total_area > 0:
            area_approx = area_approx / total_area
        else:
            # 极个别情况防崩
            area_approx = np.ones(n_vertices) / n_vertices

        # 构建对角质量矩阵 M
        M = sp.diags(area_approx)
        # --- [新增] Mass Matrix 计算结束 ---

        # 2. 构建高斯权重矩阵 W_ij = exp(-dist^2 / sigma^2)
        # 估算 sigma 为平均距离的平方 (或者使用刚才算的 avg_dist 的平均值)
        distances = adj_matrix.data
        sigma = np.mean(distances)

        # 注意：这里直接修改 adj_matrix.data，会改变原始距离数据
        # 但我们上面已经用完了距离数据，所以没关系
        adj_matrix.data = np.exp(- (distances ** 2) / (2 * sigma ** 2))

        # 3. 构建拉普拉斯矩阵 L = D - W
        degree = np.array(adj_matrix.sum(axis=1)).flatten()
        D = sp.diags(degree)
        L = D - adj_matrix

        # 返回 L 和 M (不再是单位矩阵)
        return L.tocsr(), M.tocsr()

    # @staticmethod
    # def compute_lbo(vertices, k_eig=128, neighbors=15):
    #     """
    #     步骤 A1: 计算前 k 个特征对
    #     Returns:
    #         evals: (k,)
    #         evecs: (N, k)
    #     """
    #     L, M = SpectralOps.compute_graph_laplacian(vertices, k=neighbors)
    #
    #     # 求解广义特征值问题 L * phi = lambda * M * phi
    #     # sigma=1e-8 用于查找接近 0 的特征值 (shift-invert mode)
    #     try:
    #         evals, evecs = spla.eigsh(L, k=k_eig, M=M, sigma=1e-8, which='LM')
    #     except RuntimeError:
    #         # 备用方案：如果不收敛，尝试不带 M
    #         evals, evecs = spla.eigsh(L, k=k_eig, sigma=1e-8, which='LM')
    #
    #     return evals, evecs, M.diagonal()

    # @staticmethod
    # def compute_lbo(vertices, k_eig=128, neighbors=15):
    #     """
    #     [修复版] 增加符号校正与归一化
    #     """
    #     # 1. 计算 L 和 M (保持不变)
    #     L, M = SpectralOps.compute_graph_laplacian(vertices, k=neighbors)
    #
    #     # 2. 求解特征值 (增加 sigma=1e-8 以避免奇异性，求 k_eig + 1 个)
    #     # 我们多求一个，以防第0个是常数模态，我们需要丢弃它
    #     try:
    #         # Shift-Invert 模式寻找接近 0 的特征值
    #         evals, evecs = spla.eigsh(L, k=k_eig + 1, M=M, sigma=1e-8, which='LM')
    #     except RuntimeError:
    #         evals, evecs = spla.eigsh(L, k=k_eig + 1, sigma=1e-8, which='LM')
    #
    #     # 3. [关键修复] 过滤掉常数模态 (Eigenvalue ≈ 0)
    #     # 通常 eigsh 返回是按特征值排序的，但有时会有精度误差
    #     # 我们根据特征值的绝对值排序
    #     idx = np.argsort(np.abs(evals))
    #     evals = evals[idx]
    #     evecs = evecs[:, idx]
    #
    #     # 如果第一个特征值非常接近 0 (例如 < 1e-5)，且特征向量近似常数
    #     # 往往第 0 个就是常数模态，我们应该取 [1:k_eig+1]
    #     # 这里简单起见，如果你发现截面6/7的那种全负情况，说明第0个混进来了
    #     # 建议直接丢弃第一个 (index 0)，只保留后 k_eig 个
    #     if k_eig < evecs.shape[1]:
    #         evals = evals[1:]
    #         evecs = evecs[:, 1:]
    #
    #     # 4. [关键修复] 符号校正 (Sign Correction)
    #     # 规则：找到绝对值最大的元素，强制其符号为正
    #     for i in range(evecs.shape[1]):
    #         # 找到绝对值最大值的索引
    #         max_idx = np.argmax(np.abs(evecs[:, i]))
    #         sign = np.sign(evecs[max_idx, i])
    #         # 如果是负，翻转
    #         if sign < 0:
    #             evecs[:, i] *= -1
    #
    #     # 5. [关键修复] L2 归一化 (防止截面6/7那种 -10 的情况)
    #     # 确保每个特征向量的尺度一致
    #     # evecs shape: (N, k)
    #     norms = np.linalg.norm(evecs, axis=0, keepdims=True)  # (1, k)
    #     evecs = evecs / (norms + 1e-10)
    #
    #     # 乘以 sqrt(N) 可以让数值大约保持在 O(1) 量级，类似 -2~2
    #     evecs = evecs * np.sqrt(vertices.shape[0])
    #
    #     return evals, evecs, M.diagonal()

    @staticmethod
    def compute_lbo(vertices, k_eig=128, neighbors=15):
        """
        [Corrected] 修正版 LBO 计算
        重点修复：严格保证 Mass-Orthogonality (Phi.T @ M @ Phi = I)
        """
        N = vertices.shape[0]
        # 1. 计算 L 和 M
        L, M = SpectralOps.compute_graph_laplacian(vertices, k=neighbors)

        # 2. 求解特征值 (多求 1 个，用于丢弃第0个)
        try:
            evals, evecs = spla.eigsh(L, k=k_eig + 1, M=M, sigma=1e-8, which='LM')
        except RuntimeError:
            # 如果 M 奇异，回退到标准特征值问题 (虽不理想但能跑)
            print(f"[Warn] LBO solver fallback (No Mass Matrix) for N={N}")
            evals, evecs = spla.eigsh(L, k=k_eig + 1, sigma=1e-8, which='LM')

        # 3. 排序
        idx = np.argsort(np.abs(evals))
        evals = evals[idx]
        evecs = evecs[:, idx]

        # 4. 丢弃第 0 个模态 (常数模态)
        # 注意：严格来说第0模态是特征值为0的项。
        evals = evals[1:]
        evecs = evecs[:, 1:]

        # 5. [核心修复] 强制 Mass-Normalization
        # 确保 phi_i^T * M * phi_i = 1
        # eigsh 通常已经保证了这一点，但为了数值稳定性，我们再次强制执行
        m_vec = M.diagonal()  # (N,)

        # 计算每个向量的广义模长: sqrt(phi^T M phi)
        # evecs: (N, k) -> evecs^2 * m: (N, k) -> sum -> (k,)
        mass_norms = np.sqrt(np.sum((evecs ** 2) * m_vec[:, None], axis=0))

        # 归一化
        evecs = evecs / (mass_norms[None, :] + 1e-12)

        # 6. 符号校正 (Sign Flipping)
        # 规则：找到绝对值最大的点，强制该点为正
        for i in range(evecs.shape[1]):
            max_idx = np.argmax(np.abs(evecs[:, i]))
            sign = np.sign(evecs[max_idx, i])
            if sign < 0:
                evecs[:, i] *= -1

        # 注意：这里千万不要再做 (evecs - mean) 或 (evecs / L2_norm)
        # 只要满足 Phi^T M Phi = I，特征向量在稠密区域值小，稀疏区域值大，这是符合物理的。

        return evals, evecs, m_vec

    @staticmethod
    def compute_hks(evals, evecs, time_scales):
        """
        步骤 A3: 计算热核签名 (Heat Kernel Signature)
        HKS(x, t) = sum_i exp(-lambda_i * t) * phi_i(x)^2

        Args:
            evals: (k,)
            evecs: (N, k)
            time_scales: list or array of t values
        Returns:
            hks: (N, len(time_scales))
        """
        # 确保 evecs 是平方
        phi_sq = evecs ** 2

        hks_list = []
        for t in time_scales:
            # exp_vals: (k,)
            exp_vals = np.exp(-np.abs(evals) * t)
            # (N, k) * (k,) -> Sum over k -> (N,)
            hks_t = phi_sq.dot(exp_vals)
            hks_list.append(hks_t)

        return np.column_stack(hks_list)

    # @staticmethod
    # def generate_probes(vertices, num_probes=20, method='mix'):
    #     """
    #     步骤 A2.1: 生成 Probe 函数 f: V -> R
    #     Args:
    #         method: 'mix' (坐标 + 高斯), 'coordinate', 'gaussian'
    #     """
    #     N = vertices.shape[0]
    #     probes = []
    #
    #     # 1. 坐标 Probes (捕捉全局方向)
    #     if method in ['mix', 'coordinate']:
    #         # 归一化坐标到 [-1, 1]
    #         v_min, v_max = vertices.min(0), vertices.max(0)
    #         v_norm = 2 * (vertices - v_min) / (v_max - v_min + 1e-6) - 1
    #         probes.append(v_norm[:, 0])  # x
    #         probes.append(v_norm[:, 1])  # y
    #         probes.append(v_norm[:, 2])  # z
    #         # 可以加入二阶项 x^2, y^2...
    #
    #     # 2. 随机高斯 Probes (捕捉局部响应)
    #     if method in ['mix', 'gaussian']:
    #         num_gauss = num_probes - len(probes)
    #         if num_gauss > 0:
    #             # 随机选择中心点索引
    #             indices = np.random.choice(N, num_gauss, replace=False)
    #             centers = vertices[indices]
    #
    #             # 计算每个点到中心的距离
    #             # 简单起见，使用欧氏距离。更严谨应使用测地距离(Geodesic)
    #             from scipy.spatial.distance import cdist
    #             dists = cdist(vertices, centers)  # (N, num_gauss)
    #
    #             # Sigma 设为平均距离的一定比例
    #             avg_dist = np.mean(dists)
    #             sigma = avg_dist * 0.5
    #
    #             gaussian_fields = np.exp(- (dists ** 2) / (2 * sigma ** 2))
    #             for i in range(num_gauss):
    #                 probes.append(gaussian_fields[:, i])
    #
    #     return np.column_stack(probes)  # (N, S)

    # @staticmethod
    # def generate_probes(vertices, num_probes=32, method='mix'):
    #     """
    #     [修改版] 基于 FPS (最远点采样) 的确定性 Probes 生成
    #     """
    #     N = vertices.shape[0]
    #     probes = []
    #
    #     # 1. 坐标 Probes (建议还是用 PCA 对齐后的，参考方案一的前半部分)
    #     # 这里为了演示 FPS，先用普通归一化
    #     v_min, v_max = vertices.min(0), vertices.max(0)
    #     v_norm = 2 * (vertices - v_min) / (v_max - v_min + 1e-6) - 1
    #
    #     if method in ['mix', 'coordinate']:
    #         probes.append(v_norm[:, 0])
    #         probes.append(v_norm[:, 1])
    #         probes.append(v_norm[:, 2])
    #
    #     # 2. FPS 高斯 Probes
    #     if method in ['mix', 'gaussian']:
    #         num_gauss = num_probes - len(probes)
    #         if num_gauss > 0:
    #             # --- FPS 算法开始 ---
    #             fps_indices = []
    #
    #             # 步骤 1: 确定性起始点 (例如离重心最近的点，或者索引0如果不随机的话)
    #             # 为了鲁棒，选距离原点(0,0,0)最远的点作为起始
    #             dists_to_zero = np.sum(v_norm ** 2, axis=1)
    #             start_idx = np.argmax(dists_to_zero)
    #             fps_indices.append(start_idx)
    #
    #             # 初始化距离数组 (每个点到当前已选点集的最小距离)
    #             # 初始为到第一个点的距离
    #             dists = np.sum((v_norm - v_norm[start_idx]) ** 2, axis=1)
    #
    #             for _ in range(num_gauss - 1):
    #                 # 选距离当前集合最远的点
    #                 new_idx = np.argmax(dists)
    #                 fps_indices.append(new_idx)
    #
    #                 # 更新距离数组
    #                 new_dists = np.sum((v_norm - v_norm[new_idx]) ** 2, axis=1)
    #                 dists = np.minimum(dists, new_dists)
    #
    #             # --- FPS 算法结束 ---
    #
    #             # 在选出的 FPS 点上生成高斯
    #             # 计算所有点到 FPS 点的距离矩阵
    #             from scipy.spatial.distance import cdist
    #             centers = v_norm[fps_indices]  # (num_gauss, 3)
    #             dists_matrix = cdist(v_norm, centers)  # (N, num_gauss)
    #
    #             # 动态 Sigma: 根据点之间的平均距离设定
    #             # 这里简单设为固定值，或者基于 FPS 半径
    #             sigma = 0.5
    #
    #             for i in range(num_gauss):
    #                 g_field = np.exp(- (dists_matrix[:, i] ** 2) / (2 * sigma ** 2))
    #                 probes.append(g_field)
    #
    #     return np.column_stack(probes)

    @staticmethod
    def generate_probes(vertices, num_probes=32, method='mix'):
        """
        [Correction] 基于轴对齐包围盒 (AABB) 的固定网格 Probe
        适用于: Hypermesh 等工程软件导出的、已对齐但比例不同的数据。
        特点: 不旋转 (No Rotation)，仅缩放 (Scaling)，绝对稳定。
        """
        N = vertices.shape[0]
        probes = []

        # --- 1. 轴对齐归一化 (AABB Normalization) ---
        # 不做 PCA，直接用原始坐标，仅归一化到 [-1, 1] 以便网络处理
        v_min, v_max = vertices.min(0), vertices.max(0)

        # 计算包围盒尺寸
        scale = v_max - v_min
        scale[scale < 1e-6] = 1.0  # 防止除以0

        # 归一化公式: 2 * (x - min) / (max - min) - 1
        # 这样所有截面都被“缩放”进同一个单位盒子里，但方向保持不变
        v_norm = 2 * (vertices - v_min) / scale - 1

        # --- 2. 生成坐标 Probes (XYZ) ---
        # 这些是描述几何总体分布的最强信号
        if method in ['mix', 'coordinate']:
            probes.append(v_norm[:, 0])  # X 梯度 (左右)
            probes.append(v_norm[:, 1])  # Y 梯度 (上下)
            probes.append(v_norm[:, 2])  # Z 梯度 (前后)
            # 可以增加高频项，增强对细节的捕捉
            # probes.append(np.sin(np.pi * v_norm[:, 0]))

        # --- 3. 生成固定网格高斯 Probes (Fixed Grid) ---
        if method in ['mix', 'gaussian']:
            num_gauss = num_probes - len(probes)
            if num_gauss > 0:
                # 生成一个覆盖 [-0.8, 0.8] 的均匀 3D 网格
                # 我们不依赖数据点，而是依赖绝对空间位置

                # 针对你的截面数据（可能是薄壁），我们依然生成 3D 网格以防万一
                # 如果 num_gauss 约 29 个，我们可以生成 3x3x3=27 个点
                grid_density = int(np.cbrt(num_gauss))  # 比如 3
                if grid_density < 2: grid_density = 2

                linspace = np.linspace(-0.8, 0.8, grid_density)
                gx, gy, gz = np.meshgrid(linspace, linspace, linspace)

                # (M, 3) 固定锚点
                anchors = np.column_stack([gx.flatten(), gy.flatten(), gz.flatten()])

                # 如果锚点不够，随机补一点；如果多了，截断
                if anchors.shape[0] < num_gauss:
                    extra = np.zeros((num_gauss - anchors.shape[0], 3))  # 补零点
                    anchors = np.vstack([anchors, extra])

                # 按固定顺序取前 num_gauss 个
                # 因为 meshgrid 生成顺序是固定的，所以第 i 个 Probe 永远在空间的同一个位置
                anchors = anchors[:num_gauss]

                # 计算高斯响应
                from scipy.spatial.distance import cdist
                # v_norm: (N, 3), anchors: (M, 3)
                dists = cdist(v_norm, anchors)  # (N, M)

                # Sigma 稍微大一点，保证覆盖
                sigma = 0.4

                for i in range(num_gauss):
                    g_field = np.exp(- (dists[:, i] ** 2) / (2 * sigma ** 2))
                    probes.append(g_field)

        # 组合
        res = np.column_stack(probes)

        # 兜底：确保维度正确
        if res.shape[1] < num_probes:
            padding = np.zeros((N, num_probes - res.shape[1]))
            res = np.hstack([res, padding])
        elif res.shape[1] > num_probes:
            res = res[:, :num_probes]

        return res

    @staticmethod
    def project_to_spectral(signals, evecs, M_diag=None):
        """
        将空间域信号投影到谱域
        alpha = Phi^T * M * f
        Args:
            signals: (N, S)
            evecs: (N, k)
            M_diag: (N,) mass matrix diagonal. If None, assume Identity (Point cloud)
        Returns:
            coeffs: (k, S)
        """
        if M_diag is not None:
            weighted_signals = signals * M_diag[:, None]
        else:
            weighted_signals = signals

        return evecs.T @ weighted_signals