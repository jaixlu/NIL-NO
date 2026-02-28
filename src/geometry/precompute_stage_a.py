import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- 路径配置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 导入自定义模块
from src.geometry.spectral_ops import SpectralOps
from src.geometry.functional_map import CanonicalSpace, FunctionalMapSolver
from src.train.dataset import build_dataset

# --- 配置参数 ---
CONFIG = {
    'k_eig': 128,  # LBO 截断频率
    'k_can': 64,  # Canonical 空间维度
    'num_probes': 32,  # Probe 函数数量
    'hks_times': np.logspace(-2, 0, 16),  # HKS 时间尺度
    'save_dir': os.path.join(current_dir, 'data', 'processed', 'geometry'),
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def phase_1_extract_features(dataset):
    """
    第一阶段：计算所有唯一截面的 LBO, HKS 和 Probe 系数
    [Updated] 适配新的 Dataset 字典返回格式
    """
    print(f"\n[Phase 1] Extracting Geometric Features (LBO, HKS, Probes)...")

    processed_sections = {}  # sec_id -> feature_dict
    section_map = {}  # sec_id -> sample_idx

    # 1. 扫描数据集，找到所有唯一的截面 ID
    # 由于 dataset[i] 现在返回字典，我们直接使用它来保证兼容性
    print("Scanning dataset for unique sections...")
    for idx in range(len(dataset)):
        # 为了速度，我们尝试直接访问 dataset.dataset (raw list)
        # 如果 dataset.dataset 是 list of tuples: (nodes, stresses, ..., sec_id, scale)
        # 根据你提供的 dataset.py，sec_id 是倒数第二个元素 (-2)
        raw_sample = dataset.dataset[idx]
        sec_id = int(raw_sample[-2])  # 直接从 tuple 获取，避免经过 __getitem__ 的开销

        if sec_id not in section_map:
            section_map[sec_id] = idx

    print(f"Found {len(section_map)} unique sections.")

    for sec_id, idx in tqdm(section_map.items(), desc="Processing Sections"):
        # 这里使用 dataset[idx] 会调用 __getitem__，返回字典
        # {'nodes': ..., 'sec_id': ..., 'geo_scale': ...}
        sample = dataset[idx]

        nodes = sample['nodes']  # Tensor (N, 3)
        if isinstance(nodes, torch.Tensor):
            nodes = nodes.numpy()

        # 1. 计算 LBO
        evals, evecs, M_diag = SpectralOps.compute_lbo(nodes, k_eig=CONFIG['k_eig'])

        # 2. 计算 HKS
        # HKS: (N, T)
        hks = SpectralOps.compute_hks(evals, evecs, CONFIG['hks_times'])
        # 投影 HKS 到谱域时，传入 M_diag
        alpha_hks = SpectralOps.project_to_spectral(hks, evecs, M_diag=M_diag)

        # 3. 生成 Probes
        # 使用 'mix' 模式：包含坐标(XYZ) + 随机高斯
        probes = SpectralOps.generate_probes(nodes, num_probes=CONFIG['num_probes'], method='mix')
        # 投影 Probes 到谱域时，传入 M_diag
        alpha_probes = SpectralOps.project_to_spectral(probes, evecs, M_diag=M_diag)

        debug_phase_1(nodes, evals, evecs, hks) # 调试时可开启

        processed_sections[sec_id] = {
            'nodes': nodes,
            'evals': evals,  # numpy
            'evecs': evecs,  # numpy
            'alpha_hks': alpha_hks,  # numpy (k, T)
            'alpha_probes': alpha_probes,  # numpy (k, S)
            'hks_spatial': hks,  # (N, T) 用于后续可视化或GNN
            'area_weights': M_diag  # 必须保存这个！
        }

    return processed_sections


def phase_2_build_canonical(processed_sections):
    """
    第二阶段：收集所有 Probe 系数，PCA 构建 Canonical Space
    """
    print(f"\n[Phase 2] Building Canonical Space via PCA...")

    # 收集所有截面的 probe 系数
    # List of (k_geo, S)
    all_probe_coeffs = [data['alpha_probes'] for data in processed_sections.values()]

    # 实例化 CanonicalSpace 管理器
    cs = CanonicalSpace(k_can=CONFIG['k_can'])
    cs.fit(all_probe_coeffs)

    # 计算平均特征值作为 Lambda_can
    all_evals = [data['evals'] for data in processed_sections.values()]
    all_evals_stack = np.vstack(all_evals)  # (Num_Sections, k_geo)

    # 截取前 k_can 个并求平均
    mean_evals = np.mean(all_evals_stack, axis=0)[:CONFIG['k_can']]

    # 确保它是递增的
    mean_evals = np.sort(mean_evals)

    return cs, mean_evals


def phase_3_solve_maps(processed_sections, canonical_space, evals_can_np):
    """
    第三阶段：求解每个截面的映射矩阵 C_i
    [Fix] 修复 C 矩阵坍缩问题：对初始化数据(Probes)和优化数据(Full)分别独立归一化
    """
    print(f"\n[Phase 3] Solving Functional Maps (Ci) for each section...")

    U_can = canonical_space.get_canonical_basis().to(CONFIG['device'])  # (k_geo, k_can)
    evals_can = torch.tensor(evals_can_np, dtype=torch.float32).to(CONFIG['device'])

    results = {}

    for sec_id, data in tqdm(processed_sections.items(), desc="Optimizing Maps"):
        # --- 1. 准备数据 ---
        # Source (Geometry)
        alpha_geo_probe = torch.tensor(data['alpha_probes'], dtype=torch.float32).to(CONFIG['device'])
        alpha_geo_hks = torch.tensor(data['alpha_hks'], dtype=torch.float32).to(CONFIG['device'])
        evals_geo = torch.tensor(data['evals'], dtype=torch.float32).to(CONFIG['device'])

        # Target (Canonical) - 投影得到
        alpha_can_probe = torch.matmul(U_can.T, alpha_geo_probe)
        alpha_can_hks = torch.matmul(U_can.T, alpha_geo_hks)

        # --- 2. 实例化求解器 ---
        solver = FunctionalMapSolver(k_geo=CONFIG['k_eig'], k_can=CONFIG['k_can'], device=CONFIG['device'])
        solver.to(CONFIG['device'])

        # --- 3. 初始化 (Closed Form) ---
        # [关键修复] 使用 Probes 自身的范数进行归一化，而不是总范数
        # 这样保证输入 Ridge Regression 的数值是 O(1)，避免被 lambda_reg 吞没
        scale_geo_probe = torch.norm(alpha_geo_probe, p='fro') + 1e-8
        scale_can_probe = torch.norm(alpha_can_probe, p='fro') + 1e-8

        # 输入归一化后的 Probes
        solver.init_closed_form(
            alpha_geo_probe / scale_geo_probe,
            alpha_can_probe / scale_can_probe
        )

        # --- 4. 优化 (Optimization) ---
        # 拼接全量特征
        alpha_geo_full = torch.cat([alpha_geo_probe, alpha_geo_hks], dim=1)
        alpha_can_full = torch.cat([alpha_can_probe, alpha_can_hks], dim=1)

        # 计算全量特征的范数 (用于优化阶段的归一化)
        scale_geo_full = torch.norm(alpha_geo_full, p='fro') + 1e-8
        scale_can_full = torch.norm(alpha_can_full, p='fro') + 1e-8

        # 优化 C (输入归一化后的全量数据)
        # 此时 C 已经被初始化为接近正交，优化过程会微调它
        C_opt = solver.optimize(
            alpha_geo_full / scale_geo_full,
            alpha_can_full / scale_can_full,
            evals_geo, evals_can,
            steps=2500, lr=1e-3
        )

        # Debug: 检查 C 的量级 (应该是 1.0 左右)
        # if len(results) == 0:
        debug_phase_2(C_opt)
        #     print(f"DEBUG: C Norm = {torch.norm(C_opt)}")

        # 存回结果
        results[sec_id] = {
            'C': C_opt.cpu(),  # Tensor
            'evals': data['evals'],
            'evecs': data['evecs'],
            'nodes': data['nodes'],
            'hks': data['hks_spatial'],
            'alpha_probes': data['alpha_probes'],
            'area_weights': data['area_weights']
        }

    return results, U_can.cpu()


def save_artifacts(results, U_can):
    """
    保存最终处理结果
    """
    save_path = CONFIG['save_dir']
    ensure_dir(save_path)

    print(f"\n[Saving] Writing processed data to {save_path}...")

    # 1. 保存全局 Canonical Basis
    torch.save(U_can, os.path.join(save_path, 'canonical_basis.pt'))

    # 2. 保存每个 Section 的数据
    for sec_id, res in results.items():
        fname = os.path.join(save_path, f'section_{sec_id}_geo.pt')
        torch.save(res, fname)

    print("Done! Precomputation Stage A finished.")


def debug_phase_1(nodes, evals, evecs, hks):
    """
    可视化检查
    """
    # Check 1: 特征值
    plt.figure(figsize=(6, 4))
    plt.plot(evals)
    plt.title("Eigenvalues (Should be increasing & non-negative)")
    plt.grid(True)
    plt.show()

    # Check 2: 特征向量可视化
    fig = plt.figure(figsize=(15, 5))
    for i, idx in enumerate([1, 4, 8]):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        p = ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=evecs[:, idx], cmap='coolwarm', s=5)
        ax.set_title(f"Eigenvector {idx}")
        plt.colorbar(p, ax=ax)
    plt.show()

    # Check 3: HKS 可视化
    fig = plt.figure(figsize=(10, 5))
    times_to_show = [0, -1]
    for i, t_idx in enumerate(times_to_show):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d')
        p = ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=hks[:, t_idx], cmap='magma', s=5)
        ax.set_title(f"HKS (Time idx {t_idx})")
        plt.colorbar(p, ax=ax)
    plt.show()


def debug_phase_2(C_matrix):
    """
    C_matrix: tensor or numpy (k_can, k_geo)
    """
    if isinstance(C_matrix, torch.Tensor):
        C = C_matrix.detach().cpu().numpy()
    else:
        C = C_matrix

    plt.figure(figsize=(10, 4))

    # Plot C Matrix
    plt.subplot(1, 2, 1)
    plt.imshow(C, aspect='auto', cmap='viridis')
    plt.colorbar()
    plt.title("Functional Map C")

    # Plot Orthogonality
    plt.subplot(1, 2, 2)
    ortho = C.T @ C
    plt.imshow(ortho, aspect='auto', cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar()
    plt.title("C^T @ C (Orthogonality)")

    plt.show()


def main():
    # 0. 准备数据
    data_root = "../../data"
    dataset = build_dataset(data_root)

    if len(dataset) == 0:
        print("Dataset is empty. Check data path.")
        return

    # 1. 特征提取
    processed_sections = phase_1_extract_features(dataset)

    # 2. 构建空间
    canonical_space, mean_evals = phase_2_build_canonical(processed_sections)

    # 3. 求解映射
    results, U_can = phase_3_solve_maps(processed_sections, canonical_space, mean_evals)

    # 4. 保存
    save_artifacts(results, U_can)


if __name__ == "__main__":
    main()