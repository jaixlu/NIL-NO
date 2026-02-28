import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Subset
from scipy.spatial import cKDTree, ConvexHull
import warnings
import torch

warnings.filterwarnings("ignore", category=RuntimeWarning)


# =========================================================
# 1) 配置管理工具
# =========================================================

def save_config(config, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True)
    print(f"[Config] Saved to {os.path.join(save_dir, 'config.yaml')}")


def load_config(save_dir):
    config_path = os.path.join(save_dir, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"[Config] Loaded from {config_path}")
    return config


# ==========================================
# 2. 危险度排序 (Domination Score)
# ==========================================

def calculate_domination_score_standalone(force_vectors_8d):
    """
    独立实现的危险度排序算法 (复刻 Phase 3 逻辑)
    Input: force_vectors_8d (numpy array, shape [N, 8])
           Columns: [Fx, Fy, Fz, Mx, My, Mz, Fr, Mr] (绝对值)
    Output: scores (numpy array, shape [N,]) - 分数越高越危险
    """
    num_cases, num_params = force_vectors_8d.shape

    # 1. 参数归一化 (避免除以0)
    param_mean = np.mean(force_vectors_8d, axis=0) + 1e-8
    normalized_data = force_vectors_8d / param_mean

    # 2. 支配关系矩阵计算
    # 1 表示 i 支配 j (i 更危险), -1 表示 j 支配 i
    domination_matrix = np.zeros((num_cases, num_cases))

    for i in range(num_cases):
        for j in range(num_cases):
            if i == j: continue

            raw_i, raw_j = force_vectors_8d[i], force_vectors_8d[j]
            norm_i, norm_j = normalized_data[i], normalized_data[j]

            # Level 1: 原始数据全维度支配
            if np.all(raw_i > raw_j):
                domination_matrix[i, j] = 1
                continue
            elif np.all(raw_i < raw_j):
                domination_matrix[i, j] = -1
                continue

            # Level 2: 归一化数据全维度支配
            if np.all(norm_i > norm_j):
                domination_matrix[i, j] = 1
                continue
            elif np.all(norm_i < norm_j):
                domination_matrix[i, j] = -1
                continue

            # Level 3: 合力(Fr)与合力矩(Mr)支配
            fr_diff = norm_i[6] - norm_j[6]
            mr_diff = norm_i[7] - norm_j[7]
            if fr_diff > 0 and mr_diff > 0:
                domination_matrix[i, j] = 1
                continue
            elif fr_diff < 0 and mr_diff < 0:
                domination_matrix[i, j] = -1
                continue

            # Level 4: 加权和/原始和 支配 (Soft Fallback)
            # 使用简单的求和判断剩余情况
            diff_sum = np.sum(raw_i - raw_j)
            domination_matrix[i, j] = np.sign(diff_sum)

    # 3. 计算最终得分: 支配了多少人 - 被多少人支配
    scores = np.sum(domination_matrix == 1, axis=1) - np.sum(domination_matrix == -1, axis=1)
    return scores


# ==========================================
# 3. 数据划分器 (ID vs OOD)
# ==========================================

def split_exp1_extrapolation(dataset, target_sec_id, ood_ratio=0.1, test_id_ratio=0.1, seed=2024):
    """
    实验一专用划分逻辑：
    1. 计算目标截面所有工况的危险度分数。
    2. 按分数排序。
    3. Top 20% -> OOD Test (外推测试)
    4. Bottom 80% -> ID Pool (同分布池)
       -> 从 ID Pool 均匀抽取 10% -> Test ID
       -> 剩余部分 -> Train (80%) / Val (20%)

    Returns:
        Dict 包含 Subsets, Indices map, 和 Scores map
    """
    print(f"\n[Exp1 Split] Splitting Section {target_sec_id} (OOD Ratio={ood_ratio})...")
    np.random.seed(seed)

    # ---------------------------------------------------------------------
    # [Compatibility Patch] Allow passing rr directly as a numpy array / tensor
    # - Keeps return structure unchanged (train/val/test_id/test_ood as Subset)
    # - Does NOT modify metrics / visualization code paths
    # ---------------------------------------------------------------------
    if isinstance(dataset, (np.ndarray, torch.Tensor)):
        rr = dataset.detach().cpu().numpy() if isinstance(dataset, torch.Tensor) else dataset
        rr = np.asarray(rr)

        if rr.ndim != 2 or rr.shape[1] != 8:
            raise ValueError(f"[Exp1 Split] rr must have shape (Ns, 8), got {rr.shape}")

        # Treat all samples as belonging to this section
        target_indices = list(range(rr.shape[0]))

        # 2) Compute danger scores from abs(rr)
        force_vecs = np.abs(rr)
        scores = calculate_domination_score_standalone(force_vecs)

        # 3) Sort (safe -> dangerous)
        sorted_pairs = sorted(zip(target_indices, scores), key=lambda x: x[1])
        sorted_indices = [x[0] for x in sorted_pairs]

        total = len(sorted_indices)
        cutoff_ood = int(total * (1 - ood_ratio))

        id_pool = np.array(sorted_indices[:cutoff_ood], dtype=int)
        ood_indices = np.array(sorted_indices[cutoff_ood:], dtype=int)

        # 4) ID test: uniformly sample a fixed proportion of TOTAL (same as GeoFNO baseline)
        num_test_id = int(total * test_id_ratio)
        num_test_id = max(1, num_test_id)
        if len(id_pool) <= num_test_id + 1:
            raise ValueError(
                f"[Exp1 Split] ID pool too small ({len(id_pool)}) for num_test_id={num_test_id}. "
                f"Try reducing test_id_ratio or ood_ratio."
            )
        pick_pos = np.linspace(0, len(id_pool) - 1, num_test_id).astype(int)
        test_id_indices = id_pool[pick_pos].tolist()

        # Remaining ID pool -> train/val (80/20)
        mask = np.ones(len(id_pool), dtype=bool)
        mask[pick_pos] = False
        train_val_pool = id_pool[mask]
        np.random.shuffle(train_val_pool)

        n_val = max(1, int(0.2 * len(train_val_pool)))
        val_indices = train_val_pool[:n_val].tolist()
        train_indices = train_val_pool[n_val:].tolist()

        # Build a lightweight torch Dataset to keep return type stable (Subset)
        from torch.utils.data import Dataset as _TorchDataset

        class _RR8Dataset(_TorchDataset):
            def __init__(self, rr8: np.ndarray, sec_id: int):
                self.rr8 = rr8.astype(np.float32)
                self.sec_id = int(sec_id) if sec_id is not None else -1

            def __len__(self):
                return self.rr8.shape[0]

            def __getitem__(self, idx):
                # Return a minimal sample; downstream training typically uses indices only.
                return {"rr": torch.from_numpy(self.rr8[idx]), "sec_id": self.sec_id, "case_id": int(idx)}

        base_ds = _RR8Dataset(rr, target_sec_id)

        score_map = {idx: s for idx, s in sorted_pairs}

        print(f"[Exp1 Split] (rr input) total={total} | ID_pool={len(id_pool)} | OOD={len(ood_indices)}")
        print(f"  > Train (ID)      : {len(train_indices)} samples")
        print(f"  > Val   (ID)      : {len(val_indices)} samples")
        print(f"  > Test  (ID)      : {len(test_id_indices)} samples")
        print(f"  > Test  (OOD-High): {len(ood_indices)} samples")

        return {
            'train': Subset(base_ds, train_indices),
            'val': Subset(base_ds, val_indices),
            'test_id': Subset(base_ds, test_id_indices),
            'test_ood': Subset(base_ds, ood_indices.tolist()),
            'indices': {
                'train': train_indices,
                'val': val_indices,
                'test_id': test_id_indices,
                'test_ood': ood_indices.tolist()
            },
            'scores': score_map
        }

    raw_data = dataset.dataset
    target_indices = []

    # 1. 筛选目标截面样本索引
    for idx, sample in enumerate(raw_data):
        # sample[-2] 是 sec_id
        if int(sample[-2]) == target_sec_id:
            target_indices.append(idx)

    if len(target_indices) == 0:
        raise ValueError(f"Section {target_sec_id} not found in dataset!")

    # 2. 准备数据进行危险度排序
    # 获取反归一化参数
    force_min = dataset.stats['force_min'].float().numpy()
    force_max = dataset.stats['force_max'].float().numpy()
    f_range = force_max - force_min

    force_vecs = []
    for idx in target_indices:
        # raw_data[idx][2] 是归一化后的力 (6,)
        norm_f = raw_data[idx][2].float().numpy()
        # 反归一化
        real_f = ((norm_f + 1.0) / 2.0 * f_range + force_min).flatten()
        real_f_abs = np.abs(real_f)

        # 计算合力和合力矩
        fr = np.linalg.norm(real_f[0:3])
        mr = np.linalg.norm(real_f[3:6])

        # 拼接为 8D 向量 [Fx...Mz, Fr, Mr]
        force_vecs.append(np.concatenate([real_f_abs, [fr, mr]]))

    # 计算分数
    scores = calculate_domination_score_standalone(np.array(force_vecs))

    # 3. 排序 (从小到大: 安全 -> 危险)
    sorted_pairs = sorted(zip(target_indices, scores), key=lambda x: x[1])
    sorted_indices = [x[0] for x in sorted_pairs]

    total = len(sorted_indices)
    cutoff_ood = int(total * (1 - ood_ratio))

    # 划分 OOD (最危险的 Top 20%)
    id_pool = sorted_indices[:cutoff_ood]  # Low + Mid load cases
    ood_indices = sorted_indices[cutoff_ood:]  # High load cases

    # 4. 划分 Test-ID (从 ID Pool 中均匀抽取)
    # 使用均匀间隔采样，保证覆盖 Low 和 Mid 的分布，而不是随机只采到某一类
    num_id = len(id_pool)
    num_test_id = int(total * test_id_ratio)  # 总量的 10%
    if num_test_id < 1: num_test_id = 1

    test_id_locs = np.linspace(0, num_id - 1, num_test_id, dtype=int)
    test_id_indices = [id_pool[i] for i in test_id_locs]
    test_id_set = set(test_id_indices)

    # 5. 剩余 ID 样本用于 Train/Val
    train_val_pool = [idx for idx in id_pool if idx not in test_id_set]

    # 随机打乱 Train/Val
    np.random.shuffle(train_val_pool)
    num_val = int(len(train_val_pool) * 0.2)  # 20% Val

    val_indices = train_val_pool[:num_val]
    train_indices = train_val_pool[num_val:]

    print(f"Split Stats (Sec {target_sec_id}):")
    print(
        f"  > OOD-High (Test) : {len(ood_indices)} samples (Score > {scores[sorted_pairs[cutoff_ood][1] if cutoff_ood < total else -1]:.1f})")
    print(f"  > Test-ID         : {len(test_id_indices)} samples")
    print(f"  > Train (ID)      : {len(train_indices)} samples")
    print(f"  > Val   (ID)      : {len(val_indices)} samples")

    # 构建 score map {global_idx: score} 供后续绘图使用
    score_map = {idx: s for idx, s in sorted_pairs}

    return {
        'train': Subset(dataset, train_indices),
        'val': Subset(dataset, val_indices),
        'test_id': Subset(dataset, test_id_indices),
        'test_ood': Subset(dataset, ood_indices),
        'indices': {
            'train': train_indices,
            'val': val_indices,
            'test_id': test_id_indices,
            'test_ood': ood_indices
        },
        'scores': score_map
    }

# def split_exp1_extrapolation(dataset, target_sec_id, ood_ratio=0.2, seed=2024):
#     """
#     实验1专用划分逻辑：
#     1. 仅提取 target_sec_id 的样本。
#     2. 计算合力大小 (L2 Norm) 并排序。
#     3. Top 20% 最危险工况 -> Test OOD。
#     4. 剩余 80% -> ID Pool -> (Train, Val, Test ID)。
#     """
#     print(f"\n[Exp1 Split] Splitting Section {target_sec_id} based on Force Magnitude...")
#     np.random.seed(seed)
#
#     # 1. 获取该截面的所有索引
#     if not hasattr(dataset, "section_ids"):
#         # 兜底：如果没有预注入，尝试现场提取（较慢）
#         print("[Warning] dataset.section_ids not found, extracting manually...")
#         dataset.section_ids = [int(item[-2]) for item in dataset.dataset]
#
#     sec_ids = np.asarray(dataset.section_ids, dtype=np.int64)
#     # [修正] 只取等于 target_sec_id 的样本
#     target_indices = np.where(sec_ids == int(target_sec_id))[0]
#
#     if len(target_indices) == 0:
#         raise ValueError(f"Section {target_sec_id} not found in dataset!")
#
#     # 2. 计算合力大小 (Danger Score)
#     # 我们需要访问 dataset 中的 force 数据来进行排序
#     # dataset[i] 返回的是 dict，或者 dataset.dataset[i] 是 tuple
#     # 假设 dataset.dataset 是 list of tuples: (nodes, stress, force, ..., sec_id, scale)
#     # force 是第2个元素 (索引2)
#
#     magnitudes = []
#     # 这一步只读取目标截面的力，速度很快
#     raw_data = dataset.dataset
#
#     # 获取全局统计量用于反归一化 (如果需要更精确的物理排序)
#     # 这里直接用归一化后的力排序也可以，因为同分布下大小关系不变
#     # 但为了严谨，我们计算模长
#     for idx in target_indices:
#         # data tuple: (nodes, stress, force, ...)
#         # force shape: (6,)
#         f_vec = raw_data[idx][2]
#         if isinstance(f_vec, torch.Tensor):
#             f_vec = f_vec.numpy()
#
#         # 计算合力 (前3分量) + 力矩 (后3分量) 的综合模长，或者只看合力
#         # 简单起见，计算 6分量 L2 范数
#         mag = np.linalg.norm(f_vec)
#         magnitudes.append(mag)
#
#     # 3. 排序 (从小到大)
#     # sorted_pairs: [(original_idx, mag), ...]
#     sorted_pairs = sorted(zip(target_indices, magnitudes), key=lambda x: x[1])
#     sorted_indices = [x[0] for x in sorted_pairs]
#     sorted_scores = [x[1] for x in sorted_pairs]
#
#     total_samples = len(sorted_indices)
#
#     # 4. 划分 OOD (高载荷区域 - 后 20%)
#     n_ood = int(total_samples * ood_ratio)
#     # OOD 取最危险的 n_ood 个 (列表尾部)
#     ood_indices = sorted_indices[-n_ood:]
#
#     # ID Pool (剩余的安全区域)
#     id_pool_indices = sorted_indices[:-n_ood]
#
#     # 5. 划分 ID 内部 (Train / Val / Test-ID)
#     # 打乱 ID Pool，保证训练集均匀覆盖 Low 和 Mid
#     np.random.shuffle(id_pool_indices)
#
#     n_id_total = len(id_pool_indices)
#     # 预留 20% 给 Test-ID (同分布测试)
#     n_test_id = int(n_id_total * 0.2)
#     # 预留 10% 给 Val
#     n_val = int(n_id_total * 0.1)
#
#     test_id_indices = id_pool_indices[:n_test_id]
#     val_indices = id_pool_indices[n_test_id: n_test_id + n_val]
#     train_indices = id_pool_indices[n_test_id + n_val:]
#
#     print(f"[Exp1 Split] Total Samples in Sec {target_sec_id}: {total_samples}")
#     print(f"  > OOD (High Load): {len(ood_indices)} (Range: {sorted_scores[-n_ood]:.2f} ~ {sorted_scores[-1]:.2f})")
#     print(
#         f"  > ID Pool (Safe):  {len(id_pool_indices)} (Range: {sorted_scores[0]:.2f} ~ {sorted_scores[-n_ood - 1]:.2f})")
#     print(f"    -> Train:   {len(train_indices)}")
#     print(f"    -> Val:     {len(val_indices)}")
#     print(f"    -> Test ID: {len(test_id_indices)}")
#
#     # 记录每个样本的 Danger Score (这里用 Magnitude 近似)
#     scores_dict = {idx: mag for idx, mag in sorted_pairs}
#
#     return {
#         "train": Subset(dataset, train_indices),
#         "val": Subset(dataset, val_indices),
#         "test_id": Subset(dataset, test_id_indices),
#         "test_ood": Subset(dataset, ood_indices),
#         "indices": {
#             "train": train_indices,
#             "val": val_indices,
#             "test_id": test_id_indices,
#             "test_ood": ood_indices,
#         },
#         "scores": scores_dict,
#     }


# =========================================================
# 3) 工程指标计算器（字段名与 eval_exp1.py 汇总严格一致）
# =========================================================

class EngineeringMetrics:
    @staticmethod
    def compute(y_pred, y_true, nodes=None):
        """
        返回 dict，必须包含 eval_exp1.py 汇总用到的字段：
        Rel_L2, Top1_MAE, Max_Stress_Rel_Err, E_max, Peak_Loc_Err
        """
        eps = 1e-6
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

        diff = y_pred - y_true
        abs_diff = np.abs(diff)

        metrics = {}
        metrics["MAE"] = float(np.mean(abs_diff))
        metrics["RMSE"] = float(np.sqrt(np.mean(diff ** 2)))
        metrics["Rel_L2"] = float(np.linalg.norm(diff) / (np.linalg.norm(y_true) + eps))

        # cosine similarity：衡量应力“形状”相似度（越接近 1 越好）
        denom = (np.linalg.norm(y_pred) * np.linalg.norm(y_true)) + eps
        metrics["cosin"] = float(np.dot(y_pred, y_true) / denom) if denom > 0 else 0.0

        metrics["E_max"] = float(np.max(abs_diff))
        metrics["P95"] = float(np.percentile(abs_diff, 95))

        k = max(1, int(y_true.size * 0.01))
        top_idx = np.argpartition(y_true, -k)[-k:]
        metrics["Top1_MAE"] = float(np.mean(abs_diff[top_idx]))

        true_max = float(np.max(y_true))
        metrics["Max_Stress_Rel_Err"] = float(np.abs(float(np.max(y_pred)) - true_max) / (abs(true_max) + eps))

        if nodes is not None:
            nodes = np.asarray(nodes, dtype=np.float64)
            metrics["Peak_Loc_Err"] = float(np.linalg.norm(nodes[np.argmax(y_true)] - nodes[np.argmax(y_pred)]))
        else:
            metrics["Peak_Loc_Err"] = -1.0

        return metrics


# =========================================================
# 4) 退化曲线绘制
# =========================================================

def plot_degradation_curve(df, save_dir):
    import matplotlib.gridspec as gridspec

    os.makedirs(save_dir, exist_ok=True)

    # === 1. 样式与配置 (保持学术风) ===
    plt.rcParams.update({
        'font.size': 14,
        'font.family': 'serif',  # 衬线体
        'axes.labelsize': 16,
        'axes.titlesize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14
    })

    colors = {
        "test_id": "#1f77b4",  # Muted Blue
        "test_ood": "#d62728"  # Muted Red
    }
    labels = {
        "test_id": "In-Distribution (ID)",
        "test_ood": "Extrapolation (OOD)"
    }
    markers = {
        "test_id": "o",
        "test_ood": "^"
    }

    # === 2. 布局定义 (1行2列) ===
    # width_ratios=[6, 1]: 让散点图占据主要宽度，右侧直方图作为辅助
    fig = plt.figure(figsize=(11, 7))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[6, 1], wspace=0.05)

    ax_main = fig.add_subplot(gs[0])
    # sharey 保证直方图和散点图的 Y 轴完全对齐
    ax_right = fig.add_subplot(gs[1], sharey=ax_main)

    splits = ["test_id", "test_ood"]

    # === 3. 绘图循环 ===
    for split in splits:
        subset = df[df["Split"] == split]
        if len(subset) == 0:
            continue

        x = subset["Danger_Score"].values
        y = subset["Rel_L2"].values
        c = colors.get(split, "gray")
        lbl = labels.get(split, split)
        m = markers.get(split, "o")

        # --- A. 主散点图 ---
        ax_main.scatter(
            x, y,
            alpha=0.65, c=c, label=lbl,
            edgecolors="white", linewidth=0.8, s=80, marker=m
        )

        # --- B. 添加回归趋势线 (Linear Regression) ---
        if len(x) > 1:
            slope, intercept = np.polyfit(x, y, 1)
            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept

            # 绘制虚线
            ax_main.plot(x_fit, y_fit, color=c, linestyle='--', linewidth=2, alpha=0.8)

        # --- C. 右侧直方图 (Error Distribution) ---
        # orientation='horizontal' 让直方图横过来
        ax_right.hist(
            y, bins=20, color=c, alpha=0.5, density=True,
            orientation='horizontal', edgecolor=c,
            histtype='stepfilled', linewidth=1.5
        )

    # === 4. 装饰与美化 ===

    # 主图轴标签
    ax_main.set_xlabel("Danger Score (Latent Distance)")
    ax_main.set_ylabel("Relative L2 Error")
    ax_main.grid(True, linestyle='--', alpha=0.4)

    # 右侧直方图装饰
    plt.setp(ax_right.get_xticklabels(), visible=False)  # 隐藏 X 刻度
    plt.setp(ax_right.get_yticklabels(), visible=False)  # 隐藏 Y 刻度 (因为共享了)
    ax_right.grid(False)
    ax_right.axis('off')  # 甚至可以完全关闭边框，显得更干净，或者保留 'on' 看边框

    # Legend 设置 (放在左上角，带背景框)
    ax_main.legend(
        loc='upper left',
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        edgecolor='gray',
        fontsize=14,
        markerscale=1.5
    )

    # === 5. 保存 ===
    save_path = os.path.join(save_dir, "degradation_curve_academic.png")
    # save_path_pdf = os.path.join(save_dir, "degradation_curve_academic.pdf")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    # plt.savefig(save_path_pdf, bbox_inches="tight")
    plt.close()

    print(f"[Plot] Degradation curve saved to {save_path} (and .pdf)")


# =========================================================
# 5) 新增：单独导出颜色棒工具
# =========================================================

def export_standalone_colorbars(save_dir, ood_vmax=200):
    """
    导出三个独立的颜色棒：
    1. ID Stress: 0-50
    2. OOD Stress: 0-ood_vmax
    3. Error: 0-50
    """
    import matplotlib as mpl
    os.makedirs(save_dir, exist_ok=True)

    # 保持学术字体
    plt.rcParams.update({'font.family': 'serif'})

    def _save_bar(vmin, vmax, cmap, name, title):
        fig, ax = plt.subplots(figsize=(6, 1.2))
        fig.subplots_adjust(bottom=0.5)

        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        cb = fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=ax, orientation='horizontal'
        )
        cb.set_label(title, fontsize=14)
        cb.ax.tick_params(labelsize=12)

        out_file = os.path.join(save_dir, name)
        plt.savefig(out_file, bbox_inches='tight', dpi=300)
        plt.close()
        print(f"[Colorbar] Saved {out_file}")

    # 1. ID (0-50)
    _save_bar(0, 50, 'jet', 'Colorbar_ID_Stress_0-50.png', 'Stress (MPa)')

    # 2. OOD (0-ood_vmax)
    _save_bar(0, ood_vmax, 'jet', f'Colorbar_OOD_Stress_0-{ood_vmax}.png', 'Stress (MPa)')

    # 3. Error (0-50)
    _save_bar(0, 50, 'jet', 'Colorbar_Error_0-50.png', 'Absolute Error (MPa)')

# =========================================================
# 5) 可视化：几何重建 + 标量插值（核心）
# =========================================================
def _robust_knn_outlier_mask(pts, k=16, z=3.5):
    """用kNN距离的MAD做鲁棒离群点剔除（不改索引顺序时不要用于nodes_src，只用于重建几何nodes_geom）"""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] < max(50, k+1):
        return np.ones((pts.shape[0],), dtype=bool)
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=min(k, pts.shape[0]-1))
    dk = d[:, -1]
    med = np.median(dk)
    mad = np.median(np.abs(dk - med)) + 1e-12
    score = 0.6745 * (dk - med) / mad
    return np.abs(score) < z

def _pca_frame(pts):
    """返回 mean, R；使得 local = (pts-mean)@R，R[:,0] 为主轴"""
    pts = np.asarray(pts, dtype=np.float64)
    mean = pts.mean(axis=0)
    X = pts - mean
    C = (X.T @ X) / max(1, X.shape[0] - 1)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    R = V[:, order]  # columns
    # 保证右手系（可选）
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1
    return mean, R

def _densify_closed_polyline(poly_uv, step):
    """对闭合折线均匀加密采样"""
    poly_uv = np.asarray(poly_uv, dtype=np.float64)
    m = poly_uv.shape[0]
    out = []
    for i in range(m):
        a = poly_uv[i]
        b = poly_uv[(i+1) % m]
        ab = b - a
        L = float(np.linalg.norm(ab))
        if L < 1e-12:
            continue
        n = max(1, int(np.ceil(L / step)))
        for t in np.linspace(0.0, 1.0, n, endpoint=False):
            out.append(a + t * ab)
    return np.asarray(out, dtype=np.float64)

def _order_poly_ccw(poly_uv: np.ndarray) -> np.ndarray:
    """将 2D 多边形点按逆时针排序，避免角点顺序翻转导致对角线/裂缝。"""
    poly_uv = np.asarray(poly_uv, dtype=np.float64)
    c = poly_uv.mean(axis=0)
    ang = np.arctan2(poly_uv[:, 1] - c[1], poly_uv[:, 0] - c[0])
    order = np.argsort(ang)
    return poly_uv[order]


def augment_wingbox_points_by_slice_hull(
    nodes,
    n_slices=120,
    min_pts_per_slice=30,
    hull_expand=0.005,
    edge_step_factor=0.25,
    outlier_k=16,
    outlier_z=3.5,
    boundary_mode="obb",   # "obb"(推荐) 或 "hull"
):
    """
    用“沿主轴切片 + 边界补点 + 边界加密采样”生成更多外包络点，提升重建稳定性。

    boundary_mode="obb": 每个切片强制用 PCA-OBB 的四角矩形作为边界（棱角更分明）
    boundary_mode="hull": 使用凸包边界（更贴合原始点，但边更“圆”、更抖）
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.shape[0] < 200:
        return nodes.copy()

    # 1) 轻度离群点剔除（避免凸包/OBB被极端点拉歪）
    mask_in = ~_robust_knn_outlier_mask(nodes, k=outlier_k, z=outlier_z)
    pts = nodes[mask_in]
    if pts.shape[0] < 200:
        pts = nodes.copy()

    # 2) PCA：取主轴 s，并构造局部坐标系 (s, u, v)
    center, R = _pca_frame(pts)  # R: 3x3，列向量为主方向
    local = (pts - center) @ R   # (N,3): [s, u, v]
    s = local[:, 0]
    uv = local[:, 1:3]

    s_min, s_max = float(s.min()), float(s.max())
    h = _knn_scale(pts, k=8)  # 点云平均间距尺度
    edge_step = max(edge_step_factor * h, 1e-6)

    from scipy.spatial import ConvexHull
    bins = np.linspace(s_min, s_max, int(n_slices) + 1)
    new_local_pts = []

    def _obb_corners_2d(uv2d, q=0.02):
        """在 uv 平面上做 2D PCA-OBB，返回四角点（矩形环顺序）。"""
        c = uv2d.mean(axis=0)
        X = uv2d - c
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        R2 = Vt.T  # 2x2
        uv_pca = X @ R2
        umin, umax = np.quantile(uv_pca[:, 0], [q, 1.0 - q])
        vmin, vmax = np.quantile(uv_pca[:, 1], [q, 1.0 - q])
        corners_pca = np.array([[umin, vmin], [umin, vmax], [umax, vmax], [umax, vmin]], dtype=np.float64)
        return corners_pca @ R2.T + c

    for i in range(len(bins) - 1):
        a, b = bins[i], bins[i + 1]
        idx = (s >= a) & (s <= b)
        if idx.sum() < min_pts_per_slice:
            continue

        uv_i = uv[idx]
        corn = _obb_corners_2d(uv_i, q=0.02)

        if boundary_mode.lower() == "obb":
            poly = _order_poly_ccw(corn)   # 关键：强制角点顺序一致
        else:
            uv_aug = np.vstack([uv_i, corn])
            try:
                hull = ConvexHull(uv_aug)
                poly = uv_aug[hull.vertices]
            except Exception:
                hull = ConvexHull(uv_i)
                poly = uv_i[hull.vertices]

        # 3) 小外扩：既补覆盖，又避免“鼓包/圆润化”
        c = poly.mean(axis=0)
        poly = c + (poly - c) * (1.0 + float(hull_expand))

        # 4) 沿边界加密采样：保证边界分辨率
        dense_uv = _densify_closed_polyline(poly, step=edge_step)

        s_mid = 0.5 * (a + b)
        dense_local = np.column_stack([np.full((dense_uv.shape[0],), s_mid), dense_uv])
        new_local_pts.append(dense_local)

    if not new_local_pts:
        return pts.copy()

    new_local = np.vstack(new_local_pts)
    new_global = new_local @ R.T + center
    nodes_geom = np.vstack([pts, new_global])
    return nodes_geom



def _try_import_pyvista():
    try:
        import pyvista as pv  # noqa
        return pv
    except Exception:
        return None


def _knn_scale(points, k=2):
    """
    点云典型尺度：median(kNN 距离)
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] < 4:
        return 1.0
    tree = cKDTree(points)
    kk = min(int(k), points.shape[0])
    d, _ = tree.query(points, k=kk)
    d = np.asarray(d)
    if d.ndim == 1:
        return float(np.median(d))
    return float(np.median(d[:, -1]))


def _reconstruct_surface_alpha3d(
    nodes,
    alpha_factors=(4.0, 6.0, 8.0, 12.0, 18.0, 25.0, 35.0),
    hole_factor=3.5,
    hole_cap_factor=6.0,
    knn_k=8,
    clean_tol_factor=1e-3,
    prefer_max_alpha_closed=False,
    open_edges_threshold=None,
    fill_holes=True,
):
    """
    delaunay_3d(alpha) -> extract_surface

    关键改造：
    1) fill_holes 只修“小孔”，避免把应当中空/开口的区域用大三角封死；
    2) clean tolerance 改为 tol = clean_tol_factor*h（h 为点间距尺度），否则裂缝不会被清掉。
    """
    pv = _try_import_pyvista()
    if pv is None:
        raise RuntimeError("PyVista/VTK not available. Install: pip install pyvista vtk")

    pts = np.asarray(nodes, dtype=np.float64)

    h = _knn_scale(pts, k=int(knn_k))
    tol = max(float(clean_tol_factor) * float(h), 1e-9)

    cloud = pv.PolyData(pts).clean(tolerance=tol)

    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) + 1e-12

    base_hole = float(hole_factor) * float(h)
    hole_cap = float(hole_cap_factor) * float(h)
    hole_cap = max(hole_cap, 0.005 * diag)  # 防止 cap 过小

    best = None
    best_score = -1e18
    closed_candidates = []

    for af in alpha_factors:
        alpha = float(af) * float(h)

        try:
            vol = cloud.delaunay_3d(alpha=alpha)
            surf = vol.extract_surface().clean(tolerance=tol)
        except Exception:
            continue

        try:
            surf = surf.connectivity(largest=True)
        except Exception:
            pass

        if fill_holes:
            for mult in (1.0, 1.5, 2.0):
                hole_size = min(mult * base_hole, hole_cap)
                try:
                    surf = surf.fill_holes(hole_size).clean(tolerance=tol)
                except Exception:
                    pass

        surf = surf.triangulate().clean(tolerance=tol)

        open_edges = float(getattr(surf, "n_open_edges", 0))
        score = float(surf.n_cells) - 25.0 * open_edges

        if open_edges_threshold is not None and open_edges <= float(open_edges_threshold):
            closed_candidates.append((alpha, surf))

        if score > best_score:
            best_score = score
            best = surf

    if best is None:
        try:
            vol = cloud.delaunay_3d(alpha=float(alpha_factors[0]) * float(h))
            best = vol.extract_surface().triangulate().clean(tolerance=tol)
        except Exception:
            best = cloud.delaunay_3d().extract_surface().triangulate().clean(tolerance=tol)

    if prefer_max_alpha_closed and closed_candidates:
        closed_candidates.sort(key=lambda x: x[0])
        return closed_candidates[-1][1]

    return best

def _idw_knn_interpolate(src_pts, src_val, tgt_pts, k=32, p=2.0, eps=1e-12):
    """
    纯 kNN-IDW：保证每个 tgt 点都有标量（不会产生 NaN），用于彻底解决“白面/只部分着色”。
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    src_val = np.asarray(src_val, dtype=np.float64).reshape(-1)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)

    finite = np.isfinite(src_val)
    if finite.sum() < 8:
        raise ValueError(f"[Interp] Too few finite source values: {finite.sum()}/{len(src_val)}")

    pts = src_pts[finite]
    val = src_val[finite]

    tree = cKDTree(pts)
    k = int(max(1, min(k, len(pts))))
    d, idx = tree.query(tgt_pts, k=k)

    if k == 1:
        out = val[idx]
        return np.where(np.isfinite(out), out, 0.0)

    d = np.maximum(d, eps)
    w = 1.0 / (d ** p)

    out = np.empty((tgt_pts.shape[0],), dtype=np.float64)
    for i in range(tgt_pts.shape[0]):
        vi = val[idx[i]]
        wi = w[i]
        wi = wi / (np.sum(wi) + eps)
        out[i] = float(np.sum(vi * wi))

    out = np.where(np.isfinite(out), out, 0.0)
    return out


def _mesh_scalar_laplacian_smooth_faces(faces_tri, scalars, n_points, n_iter=6, lam=0.35):
    """
    在三角网格邻接上对标量做轻量平滑（不改几何），改善色块。
    """
    faces_tri = np.asarray(faces_tri, dtype=np.int64)
    x = np.asarray(scalars, dtype=np.float64).copy()

    adj = [[] for _ in range(int(n_points))]
    for a, b, c in faces_tri:
        adj[a].extend([b, c])
        adj[b].extend([a, c])
        adj[c].extend([a, b])

    for _ in range(int(n_iter)):
        x_new = x.copy()
        for i in range(int(n_points)):
            nb = adj[i]
            if not nb:
                continue
            nb = np.asarray(nb, dtype=np.int64)
            x_new[i] = (1.0 - lam) * x[i] + lam * float(np.mean(x[nb]))
        x = x_new

    x = np.where(np.isfinite(x), x, 0.0)
    return x


# =========================================================
# 7) 单图渲染 (PyVista) - Updated: 支持隐藏颜色棒
# =========================================================

def _render_single_pyvista(mesh, scalars, title, cmap, clim, out_path, camera="no", show_bar=False, bar_title=""):
    pv = _try_import_pyvista()
    if pv is None:
        raise RuntimeError("PyVista/VTK not available")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    pl = pv.Plotter(off_screen=True, window_size=(1800, 1300))
    pl.set_background("white")

    try:
        pl.enable_anti_aliasing("ssaa")
    except Exception:
        try:
            pl.enable_anti_aliasing()
        except Exception:
            pass

    try:
        pl.enable_two_sided_lighting()
    except Exception:
        pass

    m = mesh.copy(deep=True)
    s = np.asarray(scalars, dtype=np.float64).reshape(-1)
    if s.shape[0] != m.n_points:
        raise ValueError(f"[Render] Scalar length mismatch: {s.shape[0]} vs mesh.n_points={m.n_points}")
    s = np.where(np.isfinite(s), s, 0.0)
    m.point_data["field"] = s

    # 逻辑修改：只有当 show_bar=True 时才传入 scalar_bar_args
    scalar_bar_args = None
    if show_bar:
        scalar_bar_args = {
            "title": bar_title,
            "vertical": True,
            "position_x": 0.88,
            "position_y": 0.25,
            "height": 0.52,
            "width": 0.06,
            "fmt": "%.3g",
        }

    pl.add_mesh(
        m,
        scalars="field",
        cmap=cmap,
        clim=clim,
        smooth_shading=True,
        interpolate_before_map=True,
        show_edges=False,
        backface_culling=False,
        lighting=True,
        ambient=0.45,
        diffuse=0.75,
        specular=0.12,
        specular_power=20,
        show_scalar_bar=show_bar, # 关键开关
        scalar_bar_args=scalar_bar_args,
    )

    try:
        feat = m.extract_feature_edges(
            feature_angle=50.0,
            boundary_edges=False,
            feature_edges=True,
            manifold_edges=False,
            non_manifold_edges=False,
        )
        pl.add_mesh(feat, color="black", line_width=2, render_lines_as_tubes=True)
    except Exception:
        pass

    pl.add_text(title, font_size=18, color="black", position="upper_left")

    center = np.array(m.center)
    bounds = np.array(m.bounds)
    diag = np.linalg.norm([bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4]]) + 1e-12

    if camera == "high":
        pos = center + np.array([1.6, -1.4, 1.8]) * diag
        viewup = (0, 0, 1)
    elif camera == "top":
        pos = center + np.array([0.0, 0.0, 2.5]) * diag
        viewup = (0, 1, 0)
    else:
        pos = center + np.array([1, -1, 1]) * diag
        viewup = (0, 0.8, 1)

    pl.camera_position = (tuple(pos), tuple(center), viewup)
    pl.enable_parallel_projection()
    pl.show(screenshot=out_path, auto_close=True)

def _render_triplet_montage(img_paths, out_path, title=None):
    """
    将三张 PNG 合成一张（1x3），保证 eval_exp1.py 原 save_path 仍有输出文件。
    """
    try:
        from PIL import Image
    except Exception:
        return

    imgs = [Image.open(p).convert("RGB") for p in img_paths]
    w = max(im.size[0] for im in imgs)
    h = max(im.size[1] for im in imgs)

    canvas = Image.new("RGB", (w * 3, h), (255, 255, 255))
    for i, im in enumerate(imgs):
        # 居中贴图
        x0 = i * w + (w - im.size[0]) // 2
        y0 = (h - im.size[1]) // 2
        canvas.paste(im, (x0, y0))

    if title:
        # 不强制加标题（论文里你可能不需要），这里保留接口
        pass

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


# =========================================================
# 6) 主入口：Worst-case 可视化（VTK优先，MPL兜底）
# =========================================================

def visualize_worst_case(nodes, y_true, y_pred, danger_score, metrics, save_path):
    """
    输出：
      - save_path：合成图（1x3）
      - save_path 去后缀 + _GT/_Pred/_Err：三张单图（你论文用）
    """
    # export_standalone_colorbars(save_path, ood_vmax=200)

    nodes = np.asarray(nodes, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    base, ext = os.path.splitext(save_path)
    out_gt = base + "_GT.png"
    out_pr = base + "_Pred.png"
    out_er = base + "_Err.png"

    # 统一色标范围：GT 与 Pred 必须一致
    vmin = float(min(np.min(y_true), np.min(y_pred)))
    vmax = float(max(np.max(y_true), np.max(y_pred)))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        vmin, vmax = 0.0, 1.0

    # 误差色标：使用 99 分位，防止极端点压缩对比
    err_raw = np.abs(y_true - y_pred)
    finite_err = err_raw[np.isfinite(err_raw)]
    err_max = float(np.percentile(finite_err, 99)) if finite_err.size else 1.0
    err_max = max(err_max, 1e-12)

    sec_id = metrics.get("Sec_ID", "N/A")
    rel_l2 = float(metrics.get("Rel_L2", 0.0))

    pv = _try_import_pyvista()
    if pv is None:
        print("[Plot][VTK] PyVista/VTK not available, fallback to Matplotlib.")
        _visualize_worst_case_mpl(nodes, y_true, y_pred, danger_score, metrics, save_path)
        return

    try:
        # 1) 几何重建（alpha3d）
        nodes_src = nodes  # 保留原始，用于标量插值
        nodes_geom = augment_wingbox_points_by_slice_hull(
            nodes_src,
            n_slices=100,
            min_pts_per_slice=30,
            hull_expand=0.01,
            edge_step_factor=0.35,
            boundary_mode="obb",
        )

        # 与点云尺度相关的 clean 容差：消除“裂缝/重复点”造成的细缝
        h_geom = _knn_scale(nodes_geom, k=8)
        tol = max(1e-3 * h_geom, 1e-9)

        surf = _reconstruct_surface_alpha3d(
            nodes_geom,
            knn_k=8,
            clean_tol_factor=1e-3,
            hole_factor=2.5,
            hole_cap_factor=6.0,
            prefer_max_alpha_closed=False,  # 翼盒可能存在天然开口，不强求闭合
            open_edges_threshold=None,
            fill_holes=False,
        )

        surf = surf.clean(tolerance=tol)
        try:
            surf = surf.connectivity(largest=True)
        except Exception:
            pass

        # 2) 强制三角化（Loop 细分必须全三角）
        surf = surf.triangulate().clean(tolerance=1e-12)

        # 3) Loop 细分：让面片更密、更圆滑（很关键）
        # nsub 取 1~3；2 通常就明显改善，3 会更细更慢
        try:
            surf = surf.subdivide(1, subfilter="loop").clean(tolerance=1e-12)
        except Exception:
            # 某些版本参数名不同，兜底
            try:
                surf = surf.subdivide(1).clean(tolerance=1e-12)
            except Exception:
                pass

        # 4) Taubin 平滑：比普通 Laplacian 更不“收缩变形”
        # n_iter 可调大一点；pass_band 影响平滑频带
        try:
            surf = surf.smooth_taubin(
                n_iter=120,
                pass_band=0.10,
                feature_smoothing=True,
                boundary_smoothing=False,
                feature_angle=45.0,
            )
        except Exception:
            # 兜底：普通 smooth（会稍微收缩，但比不平滑强）
            try:
                surf = surf.smooth(n_iter=120, relaxation_factor=0.02,
                                   feature_smoothing=False, boundary_smoothing=True)
            except Exception:
                pass

        # 5) 重算法线（避免阴影/暗面）——避免 split_vertices 造成“假裂缝”
        try:
            surf = surf.compute_normals(
                point_normals=True, cell_normals=False,
                auto_orient_normals=True, consistent_normals=True,
                split_vertices=False,  # 关键：不要拆点，否则容易出现“阴影裂缝”
                feature_angle=80.0  # 可选：提高阈值，减少被当成“特征边”的区域
            )
        except Exception:
            pass

        # 保险：再三角化一次
        surf = surf.triangulate().clean(tolerance=1e-12)

        # 4) 关键修复：标量用 kNN-IDW 插值到 mesh 顶点，保证每个点都有值（无 NaN -> 无白面）
        s_true = _idw_knn_interpolate(nodes_src, y_true, np.asarray(surf.points), k=32, p=2.0)
        s_pred = _idw_knn_interpolate(nodes_src, y_pred, np.asarray(surf.points), k=32, p=2.0)
        s_err = np.abs(s_true - s_pred)

        # 5) 标量轻微平滑，增强“商业FEA”连续感
        faces = np.asarray(surf.faces).reshape(-1, 4)[:, 1:]  # (M,3)
        s_true = _mesh_scalar_laplacian_smooth_faces(faces, s_true, surf.n_points, n_iter=6, lam=0.35)
        s_pred = _mesh_scalar_laplacian_smooth_faces(faces, s_pred, surf.n_points, n_iter=6, lam=0.35)
        s_err = np.abs(s_true - s_pred)

        # 6) 诊断输出：如果这里仍有 NaN，那就是上游数据异常
        nan_true = int(np.sum(~np.isfinite(s_true)))
        nan_pred = int(np.sum(~np.isfinite(s_pred)))
        nan_err = int(np.sum(~np.isfinite(s_err)))
        print(f"[Diag] mesh: n_points={surf.n_points}, n_cells={surf.n_cells}, n_open_edges={getattr(surf, 'n_open_edges', 'NA')}")
        print(f"[Diag] scalars NaN count: true={nan_true}, pred={nan_pred}, err={nan_err}")

        # 7) 渲染三张独立图（论文用）
        _render_single_pyvista(
            surf, s_true,
            title=f"Ground Truth (FEA) - Section {sec_id}",
            bar_title="Stress (MPa)",
            cmap="jet",
            clim=(0.0, 150.0),
            show_bar=False,
            out_path=out_gt
        )
        _render_single_pyvista(
            surf, s_pred,
            title=f"Prediction (AI) - Section {sec_id}",
            bar_title="Stress (MPa)",
            cmap="jet",
            clim=(0.0, 150.0),
            show_bar=False,
            out_path=out_pr
        )
        _render_single_pyvista(
            surf, s_err,
            title=f"Absolute Error - Rel L2: {rel_l2:.4f}",
            bar_title="Error (MPa)",
            cmap="jet",
            clim=(0.0, 30.0),
            show_bar=False,
            out_path=out_er
        )

        # 8) 合成一张到原 save_path（保证 eval 流程兼容）
        _render_triplet_montage([out_gt, out_pr, out_er], save_path)

        print("[Plot][VTK] Saved:")
        print(f"  {out_gt}")
        print(f"  {out_pr}")
        print(f"  {out_er}")
        print(f"  {save_path} (montage)")
        return

    except Exception as e:
        print(f"[Plot][VTK] Failed, fallback to Matplotlib. Reason: {e}")
        _visualize_worst_case_mpl(nodes, y_true, y_pred, danger_score, metrics, save_path)


# =========================================================
# 7) Matplotlib 兜底（不追求商业级，仅保证能看到）
# =========================================================

def _visualize_worst_case_mpl(nodes, y_true, y_pred, danger_score, metrics, save_path):
    from matplotlib import tri as mtri

    nodes = np.asarray(nodes, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    err = np.abs(y_true - y_pred)

    base, _ = os.path.splitext(save_path)
    out_gt = base + "_GT.png"
    out_pr = base + "_Pred.png"
    out_er = base + "_Err.png"

    # 统一色标范围
    vmin = float(min(np.min(y_true), np.min(y_pred)))
    vmax = float(max(np.max(y_true), np.max(y_pred)))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-12:
        vmin, vmax = 0.0, 1.0

    finite_err = err[np.isfinite(err)]
    err_max = float(np.percentile(finite_err, 99)) if finite_err.size else 1.0
    err_max = max(err_max, 1e-12)

    # 用主平面投影做三角化（兜底）
    var = np.var(nodes, axis=0)
    drop = int(np.argmin(var))
    keep = [0, 1, 2]
    keep.remove(drop)
    u = nodes[:, keep[0]]
    v = nodes[:, keep[1]]
    triang = mtri.Triangulation(u, v)

    def _plot_one(field, title, cbar_label, clim, cmap, out_path):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_trisurf(
            nodes[:, 0], nodes[:, 1], nodes[:, 2],
            triangles=triang.triangles,
            linewidth=0.0, edgecolor="none",
            cmap=cmap, antialiased=True, shade=True
        )
        surf.set_array(np.asarray(field, dtype=np.float64))
        surf.set_clim(clim[0], clim[1])
        ax.set_axis_off()
        ax.view_init(elev=20, azim=135)
        cb = fig.colorbar(surf, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label(cbar_label)
        ax.set_title(title)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()

    sec_id = metrics.get("Sec_ID", "N/A")
    rel_l2 = float(metrics.get("Rel_L2", 0.0))

    _plot_one(y_true, f"Ground Truth (FEA) - Section {sec_id}", "Stress (MPa)", (vmin, vmax), "viridis", out_gt)
    _plot_one(y_pred, f"Prediction (AI) - Section {sec_id}", "Stress (MPa)", (vmin, vmax), "viridis", out_pr)
    _plot_one(err, f"Absolute Error - Rel L2: {rel_l2:.4f}", "Error (MPa)", (0.0, err_max), "plasma", out_er)

    # 合成
    _render_triplet_montage([out_gt, out_pr, out_er], save_path)

    print("[Plot][MPL] Saved:")
    print(f"  {out_gt}")
    print(f"  {out_pr}")
    print(f"  {out_er}")
    print(f"  {save_path} (montage)")
