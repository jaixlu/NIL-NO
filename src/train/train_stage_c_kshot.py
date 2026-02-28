import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

# --- Path Hack ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.train.dataset import build_dataset
from src.model.spectral_backbone import SpectralOperator
from src.train.data_bridge import DataBridge
# from src.train.losses import HybridStressLoss
from src.train.losses import WeightedHybridStressLoss

# ==========================================
# 核心修改 1: K-Shot 数据集划分逻辑
# ==========================================
# def split_dataset_k_shot_adaptation(dataset, k_shot=5):
#     """
#     K-Shot 划分策略：
#     1. 随机选 1 个截面作为 'Target Section' (测试对象)。
#     2. 从该截面中随机抽取 k_shot 个样本加入 'Train Set' (用于适配)。
#     3. 该截面剩余样本作为 'Test Set' (用于评估)。
#     4. 其他所有截面的样本全部放入 'Train Set' (基础知识)。
#     """
#     print(f"\n[Dataset Split] Executing {k_shot}-Shot Adaptation Split...")
#
#     sec_id_map = {}
#     raw_data = dataset.dataset
#
#     # 1. 按截面分组索引
#     for idx, sample in enumerate(raw_data):
#         sec_id = int(sample[-2])
#         if sec_id not in sec_id_map:
#             sec_id_map[sec_id] = []
#         sec_id_map[sec_id].append(idx)
#
#     unique_sections = sorted(list(sec_id_map.keys()))
#     num_total_secs = len(unique_sections)
#     print(f"Detected sections: {unique_sections}")
#
#     if num_total_secs < 2:
#         raise ValueError("Need at least 2 sections to perform split.")
#
#     # 2. 随机选择测试截面
#     target_sec_id = np.random.choice(unique_sections)
#     base_train_secs = [s for s in unique_sections if s != target_sec_id]
#
#     print(f"Target Section (Test): {target_sec_id}")
#     print(f"Base Sections (Train): {base_train_secs}")
#
#     # 根据合力对test进行工况排序，均匀选择k=5对测试集采样
#
#
#     # 3. 处理 Target Section (划分 K-shot 和 Test)
#     target_indices = np.array(sec_id_map[target_sec_id])
#     # 打乱顺序以随机选择 K-shot
#     np.random.shuffle(target_indices)
#
#     if len(target_indices) <= k_shot:
#         raise ValueError(f"Section {target_sec_id} has only {len(target_indices)} samples, cannot split {k_shot}-shot.")
#
#     # 这里的 k_shot_indices 是被"偷"到训练集里的测试截面样本
#     k_shot_indices = target_indices[:k_shot].tolist()
#     real_test_indices = target_indices[k_shot:].tolist()
#
#     # 4. 构建训练集索引 (Base Sections + K-Shot Target)
#     train_indices = []
#     # 添加基础截面样本
#     for sid in base_train_secs:
#         train_indices.extend(sec_id_map[sid])
#
#     # 记录基础训练样本的索引以便后续可视化选择
#     base_train_indices_only = list(train_indices)
#
#     # 添加 K-shot 样本
#     train_indices.extend(k_shot_indices)
#
#     # 5. 构建 Subset
#     train_set = Subset(dataset, train_indices)
#     test_set = Subset(dataset, real_test_indices)
#
#     # 专门为可视化构建的 K-Shot Subset
#     k_shot_subset = Subset(dataset, k_shot_indices)
#
#     print(f"Split Result:")
#     print(f"  > Train Set : {len(train_set)} samples (Includes {k_shot} from Target Sec {target_sec_id})")
#     print(f"  > Test Set  : {len(test_set)} samples (Remainder of Target Sec {target_sec_id})")
#
#     return train_set, test_set, k_shot_subset, base_train_indices_only

# ==========================================
# 核心修改 1: K-Shot 数据集划分逻辑 (基于合力均匀采样 + MinMax反归一化)【第二版】
# ==========================================
# def split_dataset_k_shot_adaptation(dataset, k_shot=5):
#     """
#     K-Shot 划分策略 (优化版)：
#     1. 随机选 1 个截面作为 'Target Section' (测试对象)。
#     2. 计算该截面所有工况的'真实合力大小'并排序。
#     3. 均匀选取 k_shot 个样本 (覆盖最小到最大载荷) 加入 'Train Set'。
#     4. 该截面剩余样本作为 'Test Set'。
#     5. 其他所有截面的样本全部放入 'Train Set' (基础知识)。
#     """
#     print(f"\n[Dataset Split] Executing {k_shot}-Shot Adaptation Split (Sorted Uniform Sampling)...")
#
#     sec_id_map = {}
#     raw_data = dataset.dataset
#
#     # 1. 按截面分组索引
#     for idx, sample in enumerate(raw_data):
#         # sample结构: (nodes, stresses, forces, load_id, ..., sec_id, scale)
#         # sec_id 是倒数第二个
#         sec_id = int(sample[-2])
#         if sec_id not in sec_id_map:
#             sec_id_map[sec_id] = []
#         sec_id_map[sec_id].append(idx)
#
#     unique_sections = sorted(list(sec_id_map.keys()))
#     num_total_secs = len(unique_sections)
#
#     if num_total_secs < 2:
#         raise ValueError("Need at least 2 sections to perform split.")
#
#     # 2. 随机选择测试截面
#     target_sec_id = np.random.choice(unique_sections)
#     base_train_secs = [s for s in unique_sections if s != target_sec_id]
#
#     print(f"Target Section (Test): {target_sec_id}")
#
#     # --- [核心修改] 基于合力排序并均匀采样 ---
#     target_indices = sec_id_map[target_sec_id]
#
#     # [Fix] 获取 Min/Max 统计量 (而不是 Mean/Std)
#     # dataset.stats 包含: 'force_min', 'force_max', 'stress_min', 'stress_max'
#     force_min = dataset.stats['force_min'].float().cpu()
#     force_max = dataset.stats['force_max'].float().cpu()
#     f_range = force_max - force_min
#
#     # 计算并收集 (index, magnitude)
#     magnitudes = []
#     for idx in target_indices:
#         # raw_data[idx][2] 是归一化后的力 norm_forces (范围 -1 到 1)
#         norm_f = raw_data[idx][2].float().cpu()
#
#         # [Fix] Min-Max 反归一化公式:
#         # real = (norm + 1) / 2 * (max - min) + min
#         real_f = (norm_f + 1.0) / 2.0 * f_range + force_min
#
#         # 计算合力大小 (前3分量是 Force Fx,Fy,Fz)
#         f_vec = real_f[:3]
#         mag = torch.norm(f_vec).item()
#         magnitudes.append(mag)
#
#     # 根据合力大小排序 (从小到大)
#     # sorted_pairs: [(idx, mag), ...]
#     sorted_pairs = sorted(zip(target_indices, magnitudes), key=lambda x: x[1])
#     sorted_indices = [x[0] for x in sorted_pairs]
#     sorted_mags = [x[1] for x in sorted_pairs]
#
#     total_samples = len(sorted_indices)
#     if total_samples <= k_shot:
#         raise ValueError(f"Section {target_sec_id} has only {total_samples} samples, cannot split {k_shot}-shot.")
#
#     # 均匀采样索引: np.linspace(0, N-1, k)
#     # 例如 100个样本选5个 -> [0, 24, 49, 74, 99] (覆盖两端和中间)
#     sample_points = np.linspace(0, total_samples - 1, k_shot, dtype=int)
#
#     # 选出的 K-Shot 样本索引
#     k_shot_indices = [sorted_indices[i] for i in sample_points]
#     k_shot_set = set(k_shot_indices)
#
#     # 剩余样本作为测试集
#     real_test_indices = [idx for idx in sorted_indices if idx not in k_shot_set]
#
#     # --- 4. 构建训练集索引 ---
#     train_indices = []
#     # 添加基础截面样本
#     for sid in base_train_secs:
#         train_indices.extend(sec_id_map[sid])
#
#     base_train_indices_only = list(train_indices)  # 备份用于可视化
#
#     # 添加 K-shot 样本
#     train_indices.extend(k_shot_indices)
#
#     # 5. 构建 Subset
#     train_set = Subset(dataset, train_indices)
#     test_set = Subset(dataset, real_test_indices)
#     k_shot_subset = Subset(dataset, k_shot_indices)
#
#     print(f"Split Result:")
#     print(f"  > Target Force Range: {min(sorted_mags):.2f} N - {max(sorted_mags):.2f} N")
#     print(
#         f"  > Selected K-Shot Forces: {[f'{m:.2f}' for i, m in sorted_pairs if i in target_indices and i in k_shot_set]}")  # Fix print logic
#     print(f"  > Train Set : {len(train_set)} samples")
#     print(f"  > Test Set  : {len(test_set)} samples")
#
#     # return train_set, test_set, k_shot_subset, base_train_indices_only
#     # [修改] 多返回一个 target_sec_id
#     return train_set, test_set, k_shot_subset, base_train_indices_only, target_sec_id

# ==========================================
# 辅助函数: 基于 MATLAB 脚本的危险工况排序
# ==========================================
def calculate_domination_score(force_vectors_8d):
    """
    实现 MATLAB 脚本中的四级支配关系排序算法
    Input: force_vectors_8d (numpy array, shape [N, 8])
           Columns: [Fx, Fy, Fz, Mx, My, Mz, Fr, Mr] (建议取绝对值，代表量级)
    Output: scores (numpy array, shape [N,])
    """
    num_cases, num_params = force_vectors_8d.shape

    # 1. 参数预处理 (Normalize)
    # 避免除以0，加上 eps
    param_mean = np.mean(force_vectors_8d, axis=0) + 1e-8
    normalized_data = force_vectors_8d / param_mean

    # 2. 权重计算模块 (Weight Calculation)
    # 2.1 一级权重 (Primary Weights)
    # Fx~Mz (idx 0-5) 设为 4/6, Fr, Mr (idx 6-7) 设为 0.3
    primary_weights = np.ones(num_params) * (4.0 / 6.0)
    primary_weights[6:8] = 0.3

    # 2.2 二级权重 (Secondary Weights - based on mean proportion)
    # F_group: 0,1,2 | M_group: 3,4,5
    f_means = param_mean[0:3]
    m_means = param_mean[3:6]

    f_weights = f_means / (np.sum(f_means) + 1e-8)
    m_weights = m_means / (np.sum(m_means) + 1e-8)

    # 2.3 合成最终权重 (Final Weights)
    final_weights = primary_weights.copy()
    final_weights[0:3] = final_weights[0:3] * f_weights
    final_weights[3:6] = final_weights[3:6] * m_weights

    # 3. 支配关系判断模块 (Domination Matrix)
    # 1 表示 i 支配 j (i 更危险), -1 表示 j 支配 i
    domination_matrix = np.zeros((num_cases, num_cases))

    # 使用广播机制加速计算或使用双重循环保证逻辑严格一致
    # 这里为了严格复刻 MATLAB 的 if-elseif 逻辑，使用双重循环
    # (考虑到 K-Shot 中单截面样本数 N 通常不大，比如 100-200，循环是可以接受的)

    for i in range(num_cases):
        for j in range(num_cases):
            if i == j:
                continue

            # 提取数据
            raw_i, raw_j = force_vectors_8d[i], force_vectors_8d[j]
            norm_i, norm_j = normalized_data[i], normalized_data[j]

            # --- Level 1: 一级支配 (Raw Data) ---
            if np.all(raw_i > raw_j):
                domination_matrix[i, j] = 1
                continue
            elif np.all(raw_i < raw_j):
                domination_matrix[i, j] = -1
                continue

            # --- Level 2: 二级支配 (Normalized Data) ---
            if np.all(norm_i > norm_j):
                domination_matrix[i, j] = 1
                continue
            elif np.all(norm_i < norm_j):
                domination_matrix[i, j] = -1
                continue

            # --- Level 3: 三级支配 (Fr & Mr Comparison) ---
            # MATLAB: idx 7 is Fr (6 in py), idx 8 is Mr (7 in py)
            fr_diff = norm_i[6] - norm_j[6]
            mr_diff = norm_i[7] - norm_j[7]

            if fr_diff > 0 and mr_diff > 0:
                domination_matrix[i, j] = 1
                continue
            elif fr_diff < 0 and mr_diff < 0:
                domination_matrix[i, j] = -1
                continue

            # --- Level 4: 四级支配 (Weighted Sum / Raw Sum) ---
            # MATLAB active code: weighted_sum = sum(param_diff)
            # MATLAB commented code uses final_weights.
            # 考虑到量纲混合(N vs Nm)，使用 Raw Sum 其实物理意义不明确。
            # 但为了遵从脚本逻辑，我们采用 MATLAB 中"未注释"的逻辑: sum(raw_diff)
            param_diff = raw_i - raw_j
            weighted_sum = np.sum(param_diff)  # Active logic in MATLAB

            # 如果需要使用权重 (更科学的方式):
            # weighted_sum = np.sum(param_diff * final_weights)

            domination_matrix[i, j] = np.sign(weighted_sum)

    # 4. 计算得分
    # Score = count(1) - count(-1)
    domination_scores = np.sum(domination_matrix == 1, axis=1) - np.sum(domination_matrix == -1, axis=1)

    return domination_scores


# ==========================================
# 核心修改: K-Shot 数据集划分逻辑 (基于 MATLAB 支配排序)
# ==========================================
def split_dataset_k_shot_adaptation(dataset, k_shot=5):
    """
    K-Shot 划分策略 (MATLAB 支配排序版)：
    1. 随机选 1 个截面作为 'Target Section'。
    2. 提取该截面所有工况的 6分量力数据，计算 Fr, Mr 扩展为 8维特征。
    3. 调用 calculate_domination_score 进行危险度打分排序。
    4. 均匀选取 k_shot 个样本 (覆盖 低危 -> 高危) 加入 'Train Set'。
    """
    print(f"\n[Dataset Split] Executing {k_shot}-Shot Adaptation Split (Domination Sort)...")

    sec_id_map = {}
    raw_data = dataset.dataset

    # 1. 按截面分组索引
    for idx, sample in enumerate(raw_data):
        # sample结构: (..., sec_id, scale)
        sec_id = int(sample[-2])
        if sec_id not in sec_id_map:
            sec_id_map[sec_id] = []
        sec_id_map[sec_id].append(idx)

    unique_sections = sorted(list(sec_id_map.keys()))
    if len(unique_sections) < 2:
        raise ValueError("Need at least 2 sections to perform split.")

    # 2. 随机选择测试截面
    # target_sec_id = np.random.choice(unique_sections)
    target_sec_id = 5
    base_train_secs = [s for s in unique_sections if s != target_sec_id]

    print(f"Target Section (Test): {target_sec_id}")

    # --- [核心修改] 数据准备与排序 ---
    target_indices = sec_id_map[target_sec_id]

    # 获取反归一化参数
    force_min = dataset.stats['force_min'].float().numpy()
    force_max = dataset.stats['force_max'].float().numpy()
    f_range = force_max - force_min

    # 准备 (N, 8) 矩阵
    # 8 cols: Fx, Fy, Fz, Mx, My, Mz, Fr, Mr (All Abs Values)
    force_vectors_list = []

    for idx in target_indices:
        # 1. 反归一化
        norm_f = raw_data[idx][2].float().numpy()  # [6]

        # =========== [修改开始] ===========
        # 添加 .flatten() 确保它是 1D 向量 (6,)
        # 这样即使 force_min 是 (1, 6)，结果也会被压平，避免变成 2D 导致后续切片和拼接出错
        real_f = ((norm_f + 1.0) / 2.0 * f_range + force_min).flatten()
        # =========== [修改结束] ===========

        # 2. 取绝对值
        real_f_abs = np.abs(real_f)

        # 3. 计算 Fr (合力) 和 Mr (合力矩)
        # 现在 real_f 保证是 (6,)，real_f[0:3] 才是正确的 Fx,Fy,Fz
        fr = np.linalg.norm(real_f[0:3])
        mr = np.linalg.norm(real_f[3:6])

        # 4. 拼接成 8 维向量
        # 此时 real_f_abs 是 (6,), [fr, mr] 是 (2,), 都是 1D，可以拼接
        vec_8d = np.concatenate([real_f_abs, [fr, mr]])
        force_vectors_list.append(vec_8d)

    force_vectors_8d = np.array(force_vectors_list)  # (N, 8)

    # --- 调用 MATLAB 移植的排序算法 ---
    scores = calculate_domination_score(force_vectors_8d)

    # 组合 (index, score) 并排序
    # MATLAB: sortrows(..., 'descend') -> 分数高的排前面 (最危险)
    sorted_pairs = sorted(zip(target_indices, scores), key=lambda x: x[1])  # 默认升序
    # 如果要完全对应 MATLAB 的 rank (从最危险到最安全)，应该反转?
    # split_dataset 中我们要 "均匀采样"，所以顺序方向不关键，只要是有序的即可。
    # sorted_pairs: [(idx, score_min), ..., (idx, score_max)]

    sorted_indices = [x[0] for x in sorted_pairs]
    sorted_scores = [x[1] for x in sorted_pairs]

    total_samples = len(sorted_indices)
    if total_samples <= k_shot:
        raise ValueError(f"Section {target_sec_id} has only {total_samples} samples.")

    # 均匀采样索引 (覆盖最安全、中间、最危险)
    sample_points = np.linspace(0, total_samples - 1, k_shot, dtype=int)

    # 选出的 K-Shot 样本索引
    k_shot_indices = [sorted_indices[i] for i in sample_points]
    k_shot_set = set(k_shot_indices)

    real_test_indices = [idx for idx in sorted_indices if idx not in k_shot_set]

    # --- 4. 构建训练集索引 ---
    train_indices = []
    for sid in base_train_secs:
        train_indices.extend(sec_id_map[sid])
    base_train_indices_only = list(train_indices)
    train_indices.extend(k_shot_indices)

    # 5. 构建 Subset
    train_set = Subset(dataset, train_indices)
    test_set = Subset(dataset, real_test_indices)
    k_shot_subset = Subset(dataset, k_shot_indices)

    print(f"Split Result (Domination Sort):")
    print(f"  > Score Range: {min(sorted_scores)} to {max(sorted_scores)}")
    print(f"  > Selected K-Shot Scores: {[s for i, s in sorted_pairs if i in k_shot_set]}")
    print(f"  > Train Set : {len(train_set)} samples")
    print(f"  > Test Set  : {len(test_set)} samples")

    return train_set, test_set, k_shot_subset, base_train_indices_only, target_sec_id


# ==========================================
# Helper: Count Parameters
# ==========================================
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n" + "=" * 40)
    print(f"Model Structure Info:")
    print(f"  > Total Parameters:     {total_params:,}")
    print(f"  > Trainable Parameters: {trainable_params:,}")
    print("=" * 40 + "\n")


# ==========================================
# Helper: Visualize Prediction (Advanced Dashboard)
# ==========================================
def visualize_prediction(nodes, true_stress, pred_stress, epoch, sample_name, save_dir, prefix="Test"):
    """
    绘制并保存可视化图表 (包含相对误差)
    """
    os.makedirs(save_dir, exist_ok=True)

    # --- 1. 计算统计指标 ---
    abs_error = np.abs(true_stress - pred_stress)
    mse = np.mean((true_stress - pred_stress) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(abs_error)
    max_err = np.max(abs_error)

    # 相对误差 (防止除零)
    safe_true = np.abs(true_stress) + 1e-6
    # rel_error_map = abs_error / safe_true
    rel_error_map = abs_error
    mean_rel_err = np.mean(rel_error_map/safe_true) * 100

    # R2 Score
    ss_res = np.sum((true_stress - pred_stress) ** 2)
    ss_tot = np.sum((true_stress - np.mean(true_stress)) ** 2)
    r2_score = 1 - (ss_res / (ss_tot + 1e-8))

    # PSNR
    data_range = true_stress.max() - true_stress.min()
    psnr = 20 * np.log10(data_range / (rmse + 1e-8))

    # --- 2. 统一色标 ---
    vmin = min(true_stress.min(), pred_stress.min())
    vmax = max(true_stress.max(), pred_stress.max())

    # --- 3. 绘图布局 ---
    fig = plt.figure(figsize=(24, 12))
    grid = plt.GridSpec(2, 6, figure=fig, hspace=0.3, wspace=0.3)

    point_size = 20
    view_elev, view_azim = 20, 45
    stress_cmap = 'turbo'

    # Top-Left: GT
    ax1 = fig.add_subplot(grid[0, 0:2], projection='3d')
    p1 = ax1.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=true_stress,
                     cmap=stress_cmap, s=point_size, vmin=vmin, vmax=vmax, edgecolors='none')
    ax1.set_title(f'[Ground Truth]\nRange: [{true_stress.min():.2e}, {true_stress.max():.2e}]', fontsize=12)
    ax1.axis('off')
    ax1.view_init(view_elev, view_azim)
    plt.colorbar(p1, ax=ax1, fraction=0.03, pad=0.01, label='Stress (Pa)')

    # Top-Center: Prediction
    ax2 = fig.add_subplot(grid[0, 2:4], projection='3d')
    p2 = ax2.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=pred_stress,
                     cmap=stress_cmap, s=point_size, vmin=vmin, vmax=vmax, edgecolors='none')
    ax2.set_title(f'[Prediction]\nRange: [{pred_stress.min():.2e}, {pred_stress.max():.2e}]', fontsize=12)
    ax2.axis('off')
    ax2.view_init(view_elev, view_azim)
    plt.colorbar(p2, ax=ax2, fraction=0.03, pad=0.01, label='Stress (Pa)')

    # Top-Right: Relative Error (Log Scale)
    ax3 = fig.add_subplot(grid[0, 4:6], projection='3d')
    from matplotlib.colors import LogNorm
    # 限制显示范围 0.1% - 100%
    # p3 = ax3.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=rel_error_map,
    #                  cmap='Reds', s=point_size,
    #                  norm=LogNorm(vmin=min(true_stress), vmax=max(true_stress)),
    #                  edgecolors='none')
    p3 = ax3.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=rel_error_map,
                     cmap='Reds', s=point_size,
                     vmin=min(true_stress), vmax=max(true_stress),
                     edgecolors='none')
    ax3.set_title(f'[Relative Error Map]\n(Log Scale, Red=High)', fontsize=12)
    ax3.axis('off')
    ax3.view_init(view_elev, view_azim)
    plt.colorbar(p3, ax=ax3, fraction=0.03, pad=0.01, label='Rel Error')

    # Bottom-Left: Regression
    ax4 = fig.add_subplot(grid[1, 0:3])
    ax4.plot([vmin, vmax], [vmin, vmax], 'r--', alpha=0.6, label='Ideal', linewidth=2)
    ax4.scatter(true_stress, pred_stress, alpha=0.2, s=10, c='dodgerblue', edgecolors='none')
    ax4.set_xlabel('GT Stress')
    ax4.set_ylabel('Pred Stress')
    ax4.set_title(f'Regression ($R^2$={r2_score:.4f})', fontsize=14)
    ax4.grid(True, linestyle=':', alpha=0.6)

    # Bottom-Right: Histogram & Metrics
    ax5 = fig.add_subplot(grid[1, 3:6])
    ax5.hist(abs_error, bins=60, color='salmon', alpha=0.75, log=True)
    ax5.set_title('Abs Error Distribution', fontsize=14)
    ax5.grid(True, linestyle=':', alpha=0.6)

    metrics_text = (
        f"MAE:      {mae:.4e}\n"
        f"RMSE:     {rmse:.4e}\n"
        f"Max Err:  {max_err:.4e}\n"
        f"Mean Rel: {mean_rel_err:.2f}%\n"
        f"R2 Score: {r2_score:.4f}\n"
        f"PSNR:     {psnr:.2f} dB"
    )
    ax5.text(0.95, 0.95, metrics_text, transform=ax5.transAxes, fontsize=12, family='monospace',
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))

    plt.suptitle(f'{prefix} | Epoch {epoch} | {sample_name}', fontsize=18, y=0.98)

    # 构造文件名
    save_path = os.path.join(save_dir, f'vis_ep{epoch:03d}_{prefix}_{sample_name}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_history(history, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history['train_loss']) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color=color)
    ax1.plot(epochs, history['train_loss'], color=color, label='Train Loss')
    ax1.plot(epochs, history['test_loss'], color='tab:orange', linestyle='--', label='Test Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('LR', color=color)
    ax2.plot(epochs, history['lr'], color=color, linestyle=':', alpha=0.7, label='LR')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('K-Shot Adaptation Training')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'))
    plt.close()

# ==========================================
# Helper: Robust R2 Calculation
# ==========================================
def compute_robust_r2(y_true, y_pred, eps=1e-6):
    """
    计算 R2，但对于低方差样本返回 NaN 或特定标记，避免误导
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    # 如果真值的方差极小 (比如全是 -1.0)，说明是均匀场
    # 此时 R2 无意义。如果 MSE 也很小，我们认为拟合是完美的。
    if ss_tot < eps:
        if ss_res < eps:
            return 1.0  # 完美拟合了常数场
        else:
            return -999.0  # 没拟合好常数场 (幻觉)

    return 1 - (ss_res / ss_tot)


# ==========================================
# Main Training Function
# ==========================================
def train_stage_c():
    # --- Config ---
    CONFIG = {
        'batch_size': 1,
        'lr': 1e-3,
        'epochs': 100,
        'k_shot': 5,  # [New] K-Shot 数量
        'vis_test_num': 20,  # [New] 测试集可视化数量

        # Dimensions
        'k_can': 64,
        'k_geo': 128,
        'num_probes': 32,
        'ctx_dim': 256,

        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'data_root': project_root,

        'save_dir': os.path.join(project_root, 'data/checkpoints_kshot'),  # 区分文件夹
        'vis_dir': os.path.join(project_root, 'data/vis_results_kshot-加入训练策略/载荷宏观调制-0shot,sec5'),
        'vis_interval': 10,
    }

    os.makedirs(CONFIG['save_dir'], exist_ok=True)
    os.makedirs(CONFIG['vis_dir'], exist_ok=True)
    print(f"Running Stage C (K-Shot Adaptation) on {CONFIG['device']}")

    # --- 1. Build & Split Dataset ---
    full_dataset = build_dataset(os.path.join(CONFIG['data_root'], 'data'))

    # [核心修改] 使用 K-Shot 划分
    # train_set, test_set, k_shot_subset, base_train_indices = split_dataset_k_shot_adaptation(
    #     full_dataset,
    #     k_shot=CONFIG['k_shot']
    # )
    # [修改] 接收 target_sec_id
    train_set, test_set, k_shot_subset, base_train_indices, target_sec_id = split_dataset_k_shot_adaptation(
        full_dataset,
        k_shot=CONFIG['k_shot']
    )

    # --- Custom Collate Function ---
    def custom_collate(batch):
        elem = batch[0]
        batch_dict = {}
        stack_keys = ['forces', 'sec_id', 'load_id', 'geo_scale']
        for key in elem:
            if key in stack_keys:
                try:
                    vals = [d[key] for d in batch]
                    if isinstance(vals[0], torch.Tensor):
                        batch_dict[key] = torch.stack(vals)
                    else:
                        batch_dict[key] = torch.tensor(vals)
                except Exception as e:
                    print(f"Warning: Failed to stack {key}, falling back to list. Error: {e}")
                    batch_dict[key] = [d[key] for d in batch]
            else:
                batch_dict[key] = [d[key] for d in batch]
        return batch_dict

    # 主要训练和测试加载器
    train_loader = DataLoader(train_set, batch_size=CONFIG['batch_size'], shuffle=True, collate_fn=custom_collate)
    test_loader = DataLoader(test_set, batch_size=CONFIG['batch_size'], shuffle=False, collate_fn=custom_collate)

    # --- [核心修改 2] 构建专门的可视化 Loaders ---

    # A. 基础训练集可视化 (随机选6个不同的Base截面样本)
    print("Selecting samples for Base Training Visualization...")
    vis_base_indices = []
    seen_sections = set()
    # 遍历原始 indices 找到不同的 sec_id (注意: 需要映射回 dataset)
    # 因为Subset比较复杂，这里直接遍历 full_dataset 中的 base_train_indices
    for idx in base_train_indices:
        sec_id = full_dataset[idx]['sec_id'].item()
        if sec_id not in seen_sections:
            vis_base_indices.append(idx)
            seen_sections.add(sec_id)
        if len(vis_base_indices) >= 6:
            break
    vis_base_subset = Subset(full_dataset, vis_base_indices)
    vis_base_loader = DataLoader(vis_base_subset, batch_size=1, shuffle=False, collate_fn=custom_collate)

    # B. K-Shot 训练集可视化 (直接用 split 出来的 k_shot_subset)
    vis_kshot_loader = DataLoader(k_shot_subset, batch_size=1, shuffle=False, collate_fn=custom_collate)

    # C. 测试集可视化 (固定选前 10 个)
    print(f"Selecting {CONFIG['vis_test_num']} samples for Test Visualization...")
    # 从 test_set 中取前 10 个 (test_set 已经是 Subset)
    # 我们可以再做一个 Subset
    num_test = len(test_set)
    vis_test_indices = list(range(min(num_test, CONFIG['vis_test_num'])))
    vis_test_subset = Subset(test_set, vis_test_indices)
    vis_test_loader = DataLoader(vis_test_subset, batch_size=1, shuffle=False, collate_fn=custom_collate)

    # --- 2. Initialize Bridge & Model ---
    print("Initializing Data Bridge...")
    # 注意：务必关闭 lowpass_k 以避免混叠
    bridge = DataBridge(data_root=CONFIG['data_root'], device=CONFIG['device'], lowpass_k=None)

    model = SpectralOperator(
        k_can=CONFIG['k_can'],
        k_geo=CONFIG['k_geo'],
        num_probes=CONFIG['num_probes'],
        ctx_dim=CONFIG['ctx_dim'],
        hidden_dim=256,
        num_res_blocks=10
    ).to(CONFIG['device'])

    # 零初始化 Decoder head (推荐的 Trick)
    if hasattr(model.decoder.head[-1], 'weight'):
        torch.nn.init.constant_(model.decoder.head[-1].weight, 0.0)
        torch.nn.init.constant_(model.decoder.head[-1].bias, 0.0)
        print("Applied Zero-Init to Decoder Head.")

    count_parameters(model)

    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
    history = {'train_loss': [], 'test_loss': [], 'lr': []}

    # [New] 初始化混合 Loss
    # criterion = HybridStressLoss(alpha_mse=1.0, alpha_stats=0.0, alpha_shape=0.0)  # 初始只用 MSE
    # 修改 Loss 定义，增加 alpha_rel
    criterion = WeightedHybridStressLoss(
        alpha_mse=0.0,  # 降低 MSE 权重，因为它数值太大
        alpha_rel=1.0,  # [关键] 大幅提高相对误差权重，强迫模型拟合小值
        alpha_stats=10.0,
        alpha_shape=20.0  # 形状依然重要
    )

    # --- 3. Training Loop ---
    for epoch in range(CONFIG['epochs']):
        # [Curriculum Learning Strategy]
        # 前 30 Epoch: 纯 MSE，让模型先学会由于力产生的基本数值范围
        # 30-100 Epoch: 加入 Shape Loss，强制模型学习应力集中位置（即使数值很小）
        # if epoch == 20:
        #     print("\n[Curriculum] Phase 2: Enabling Shape Loss (Cosine Similarity)...")
        #     criterion.alpha_shape = 5.0  # 赋予 10% 的权重关注形状
        #     criterion.alpha_stats = 2.0  # 赋予 10% 的权重关注统计量
        # if epoch == 40:
        #     print("\n[Curriculum] Phase 3: Boosting Shape Loss...")
        #     criterion.alpha_shape = 5.0  # 提高到 50%
        #     criterion.alpha_stats = 5.0  # 赋予 30% 的权重关注统计量
        # if epoch == 60:
        #     print("\n[Curriculum] Phase 4: Shape and std Loss...")
        #     criterion.alpha_shape = 2  # 提高到 50%
        #     criterion.alpha_stats = 1  # 赋予 50% 的权重关注统计量

        # === Training ===
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Ep {epoch + 1}/{CONFIG['epochs']} [Train]")

        for batch in pbar:
            optimizer.zero_grad()
            (T_can, P_can), _, info_list = bridge.process_batch(batch)

            batch_evecs = torch.stack([info['evecs'] for info in info_list])
            batch_C = torch.stack([info['C'] for info in info_list])
            batch_S_true_phys = torch.stack([info['S_true_phys'] for info in info_list])

            S_pred_phys, _ = model(T_can, P_can, batch_evecs, batch_C)
            # === [核心修改] 计算样本权重 ===
            batch_sec_ids = batch['sec_id'].to(CONFIG['device'])

            # loss = F.mse_loss(S_pred_phys, batch_S_true_phys)
            # [修改] 使用混合 Loss
            # loss, loss_dict = criterion(S_pred_phys, batch_S_true_phys)

            # 初始化所有样本权重为 1.0
            sample_weights = torch.ones(batch_sec_ids.shape[0], device=CONFIG['device'])

            # 识别 K-Shot 样本
            # 逻辑：在训练集中，凡是属于 target_sec_id 的样本，一定就是那 K 个样本
            # (因为 target section 的其余样本都在 test_set 里)
            is_kshot = (batch_sec_ids == target_sec_id)

            # 赋予高权重 (例如 20.0)
            # 这相当于告诉模型："学好这 1 个样本，顶得上学好 20 个普通样本"
            kshot_weight_factor = 70.0
            sample_weights[is_kshot] = kshot_weight_factor

            # === [核心修改] 计算加权 Loss ===
            loss, loss_dict = criterion(S_pred_phys, batch_S_true_phys, weights=sample_weights)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.5f},mse_loss:{loss_dict['mse']:.5f},mse_loss:{loss_dict['rel']},stats_loss:{loss_dict['stats']:.5f},shape_loss:{loss_dict['shape']:.5f}"})

        avg_train_loss = train_loss / len(train_loader)

        # === Validation ===
        model.eval()
        test_loss = 0
        do_vis = (epoch + 1) % CONFIG['vis_interval'] == 0

        with torch.no_grad():
            for batch in test_loader:
                (T_can, P_can), _, info_list = bridge.process_batch(batch)
                batch_evecs = torch.stack([info['evecs'] for info in info_list])
                batch_C = torch.stack([info['C'] for info in info_list])
                batch_S_true_phys = torch.stack([info['S_true_phys'] for info in info_list])

                S_pred_phys, _ = model(T_can, P_can, batch_evecs, batch_C)

                # [修改] 使用混合 Loss
                loss, loss_dict = criterion(S_pred_phys, batch_S_true_phys)
                # loss = F.mse_loss(S_pred_phys, batch_S_true_phys)
                test_loss += loss.item()

        # === Visualization Block ===
        if do_vis:
            print(f"\n[Visualization] Generating plots for Epoch {epoch + 1}...")

            # Helper function to run vis loop
            def run_vis_loop(loader, prefix_tag):
                for i, batch in enumerate(loader):
                    (T_can, P_can), _, info_list = bridge.process_batch(batch)
                    batch_evecs = torch.stack([info['evecs'] for info in info_list])
                    batch_C = torch.stack([info['C'] for info in info_list])
                    batch_S_true_phys = torch.stack([info['S_true_phys'] for info in info_list])

                    S_pred_phys, _ = model(T_can, P_can, batch_evecs, batch_C)

                    sec_id = batch['sec_id'][0].item()
                    load_id = batch['load_id'][0].item()

                    nodes_vis = bridge.get_section_geo(sec_id)['nodes'].cpu().numpy()
                    true_vis = batch_S_true_phys[0].cpu().numpy().flatten()
                    pred_vis = S_pred_phys[0].detach().cpu().numpy().flatten()

                    # Name: SecID_LoadID
                    s_name = f"Sec{sec_id}_Ld{load_id}"

                    visualize_prediction(
                        nodes_vis, true_vis, pred_vis,
                        epoch + 1, s_name, CONFIG['vis_dir'],
                        prefix=prefix_tag
                    )

            # 1. Visualize Base Train (Old Knowledge)
            run_vis_loop(vis_base_loader, "Train_Base")

            # 2. Visualize K-Shot Adaptation (New Knowledge)
            run_vis_loop(vis_kshot_loader, "Train_KShot")

            # 3. Visualize Test (Generalization)
            run_vis_loop(vis_test_loader, "Test_Set")

            # Update Plot
            plot_training_history(history, CONFIG['vis_dir'])
            print("Visualization Done.")

        # === Stats & Saving ===
        avg_test_loss = test_loss / len(test_loader)
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_test_loss)

        history['train_loss'].append(avg_train_loss)
        history['test_loss'].append(avg_test_loss)
        history['lr'].append(current_lr)

        print(f"Epoch {epoch + 1}: TrLoss={avg_train_loss:.6f}, TeLoss={avg_test_loss:.6f}, LR={current_lr:.6f}")

        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(CONFIG['save_dir'], f'keso_kshot_ep{epoch + 1}.pth')
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'opt': optimizer.state_dict(),
                'config': CONFIG,
                'history': history
            }, save_path)

if __name__ == "__main__":
    train_stage_c()