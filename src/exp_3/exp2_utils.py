# -*- coding: utf-8 -*-
"""exp2_utils.py

实验 2 / M3：跨几何 LOFO-Kshot（K=5，Support/Query）工具库。

对齐 Exp1 的 exp1_utils：
1) 数据划分：LOFO（按 sec_id 留一折） + K-shot support/query
2) 指标计算：先提供训练/调试必需的基础指标（Rel-L2 等），后续可扩展论文指标
3) 基础可视化：应力三联图（GT / Pred / Error）

注意：本实验只服务于你们自己的模型（joint training），不包含 baseline。
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch

# 可视化（Exp1 风格）依赖：scipy / pyvista (可选)
from scipy.spatial import cKDTree


# =========================================================
# 0) 通用小工具
# =========================================================

def ensure_dir(path: str) -> str:
    """确保目录存在，并返回目录路径。"""
    os.makedirs(path, exist_ok=True)
    return path


def now_ts() -> str:
    """返回一个可用于 run_tag 的时间戳字符串。"""
    return time.strftime("%Y%m%d_%H%M%S")


def seed_everything(seed: int) -> None:
    """固定随机性，保证 split 与训练可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 下面两行会牺牲一点速度但更稳
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_config(config: Dict[str, Any], save_dir: str, filename: str = "config.yaml") -> str:
    """保存配置。优先使用 YAML；如果环境没有 yaml，则退化为 json。"""
    ensure_dir(save_dir)
    path = os.path.join(save_dir, filename)
    try:
        import yaml  # type: ignore

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, allow_unicode=True)
    except Exception:
        # fallback
        if not path.endswith(".json"):
            path = os.path.join(save_dir, os.path.splitext(filename)[0] + ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"[Config] Saved: {path}")
    return path


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================
# 1) Collate：复用你们 Stage-C 的 batch 字典结构
# =========================================================

def custom_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """兼容变长张量（nodes/stresses 等）的 collate。

    - forces/sec_id/load_id/geo_scale 这些是固定形状，可 stack。
    - 其余字段保持 list。

    该实现基本等同于你们 train_stage_c_kshot.py 中的 custom_collate。
    """
    if len(batch) == 0:
        return {}

    elem = batch[0]
    batch_dict: Dict[str, Any] = {}

    # 这些 key 的 tensor 形状固定，可以 stack
    stack_keys = ["forces", "sec_id", "load_id", "geo_scale"]

    for key in elem:
        if key in stack_keys:
            vals = [d[key] for d in batch]
            try:
                if isinstance(vals[0], torch.Tensor):
                    batch_dict[key] = torch.stack(vals)
                else:
                    batch_dict[key] = torch.tensor(vals)
            except Exception as e:
                print(f"[Collate] Warning: failed stack {key}, fallback to list. err={e}")
                batch_dict[key] = vals
        else:
            batch_dict[key] = [d[key] for d in batch]

    return batch_dict


# =========================================================
# 2) LOFO + K-shot Support/Query 划分
# =========================================================

def build_sec_index_map(dataset) -> Dict[int, List[int]]:
    """建立 sec_id -> [sample_idx] 的索引映射。

    兼容两种情况：
    - dataset 有 .dataset（list[tuple]）的“原始样本列表”（你们 build_dataset 的返回类型）
    - dataset 只有 __getitem__，我们逐个读取 dataset[i]['sec_id']
    """
    sec_map: Dict[int, List[int]] = {}

    raw_list = getattr(dataset, "dataset", None)
    if isinstance(raw_list, list) and len(raw_list) > 0 and isinstance(raw_list[0], tuple):
        # 你们的 sample tuple: (..., sec_id, geo_scale)
        for idx, sample in enumerate(raw_list):
            sec_id = int(sample[-2])
            sec_map.setdefault(sec_id, []).append(idx)
        return sec_map

    # fallback：逐个 __getitem__
    for idx in range(len(dataset)):
        item = dataset[idx]
        sec_id = int(item["sec_id"].item() if isinstance(item["sec_id"], torch.Tensor) else item["sec_id"])
        sec_map.setdefault(sec_id, []).append(idx)

    return sec_map


def _get_norm_force_for_idx(dataset, idx: int) -> np.ndarray:
    """取出第 idx 个样本的“归一化力（6维）”，返回 numpy (6,)"""
    raw_list = getattr(dataset, "dataset", None)
    if isinstance(raw_list, list) and len(raw_list) > 0 and isinstance(raw_list[0], tuple):
        norm_f = raw_list[idx][2]  # 第 3 个是 norm_forces
        if isinstance(norm_f, torch.Tensor):
            norm_f = norm_f.detach().cpu().numpy()
        return np.asarray(norm_f).reshape(-1).astype(np.float32)

    item = dataset[idx]
    norm_f = item["forces"]
    if isinstance(norm_f, torch.Tensor):
        norm_f = norm_f.detach().cpu().numpy()
    return np.asarray(norm_f).reshape(-1).astype(np.float32)


def denormalize_force_minmax(norm_f: np.ndarray, force_min: np.ndarray, force_max: np.ndarray) -> np.ndarray:
    """你们数据集里采用的 [-1, 1] Min-Max 归一化的反变换。

    norm_f: (6,)
    force_min/max: (6,) 或 (1,6)
    """
    fmin = np.asarray(force_min).reshape(-1)
    fmax = np.asarray(force_max).reshape(-1)
    frange = fmax - fmin
    frange = np.where(np.abs(frange) < 1e-12, 1.0, frange)
    real = (norm_f + 1.0) / 2.0 * frange + fmin
    return real.reshape(-1).astype(np.float32)


def calculate_domination_score(force_vectors_8d: np.ndarray) -> np.ndarray:
    """四级支配关系危险度打分（分数越大越危险）。

    Input: force_vectors_8d: (N, 8)
      列建议是 [Fx, Fy, Fz, Mx, My, Mz, Fr, Mr]，取绝对值/量级。

    复刻你们 Stage-C 脚本的逻辑（Level 1~4 + fallback sum）。
    """
    num_cases, num_params = force_vectors_8d.shape
    assert num_params == 8, "force_vectors_8d 必须是 8 维特征"

    # Normalize（避免除以 0）
    param_mean = np.mean(force_vectors_8d, axis=0) + 1e-8
    normalized_data = force_vectors_8d / param_mean

    domination_matrix = np.zeros((num_cases, num_cases), dtype=np.int8)

    for i in range(num_cases):
        for j in range(num_cases):
            if i == j:
                continue
            raw_i, raw_j = force_vectors_8d[i], force_vectors_8d[j]
            norm_i, norm_j = normalized_data[i], normalized_data[j]

            # Level 1: raw 全维度支配
            if np.all(raw_i > raw_j):
                domination_matrix[i, j] = 1
                continue
            if np.all(raw_i < raw_j):
                domination_matrix[i, j] = -1
                continue

            # Level 2: normalized 全维度支配
            if np.all(norm_i > norm_j):
                domination_matrix[i, j] = 1
                continue
            if np.all(norm_i < norm_j):
                domination_matrix[i, j] = -1
                continue

            # Level 3: Fr & Mr
            fr_diff = norm_i[6] - norm_j[6]
            mr_diff = norm_i[7] - norm_j[7]
            if fr_diff > 0 and mr_diff > 0:
                domination_matrix[i, j] = 1
                continue
            if fr_diff < 0 and mr_diff < 0:
                domination_matrix[i, j] = -1
                continue

            # Level 4: fallback（复刻你们“active logic”）
            diff_sum = np.sum(raw_i - raw_j)
            domination_matrix[i, j] = int(np.sign(diff_sum))

    scores = np.sum(domination_matrix == 1, axis=1) - np.sum(domination_matrix == -1, axis=1)
    return scores.astype(np.int32)


def _compute_force_vectors_8d(dataset, indices: List[int]) -> np.ndarray:
    """将若干样本的 6D 力（Fx..Mz）扩展为 8D（+Fr, +Mr），并取绝对值。"""
    if getattr(dataset, "stats", None) is None:
        raise ValueError("dataset.stats 不存在。请确认 build_dataset 已正确生成 stats（force_min/force_max）。")

    stats = dataset.stats
    force_min = stats["force_min"].detach().cpu().numpy() if isinstance(stats["force_min"], torch.Tensor) else np.asarray(stats["force_min"])
    force_max = stats["force_max"].detach().cpu().numpy() if isinstance(stats["force_max"], torch.Tensor) else np.asarray(stats["force_max"])

    vecs: List[np.ndarray] = []
    for idx in indices:
        norm_f = _get_norm_force_for_idx(dataset, idx)[:6]
        real_f = denormalize_force_minmax(norm_f, force_min, force_max).reshape(-1)

        # 取绝对值作为量级
        real_abs = np.abs(real_f[:6])

        fr = float(np.linalg.norm(real_f[0:3]))
        mr = float(np.linalg.norm(real_f[3:6]))

        vec_8d = np.concatenate([real_abs, np.array([fr, mr], dtype=np.float32)], axis=0)
        vecs.append(vec_8d)

    return np.stack(vecs, axis=0)  # (N, 8)


def select_kshot_support_domination_uniform(
    dataset,
    target_indices: List[int],
    k_shot: int = 5,
    seed: int = 0,
) -> Tuple[List[int], Dict[int, int], Dict[str, Any]]:
    """在 target_indices 内选择 K-shot support。

    策略：
    1) 计算 8D 力特征（6力矩分量 + 合力/合力矩）
    2) domination score 排序
    3) 在排序序列上均匀采样 K 个点（覆盖低危->高危）

    Returns:
      support_indices: 选中的样本 idx 列表
      score_by_idx: {idx: score}
      meta: 选择过程的摘要信息（用于 meta.json 保存）
    """
    if len(target_indices) <= k_shot:
        raise ValueError(f"target_indices 数量不足：{len(target_indices)} <= k_shot={k_shot}")

    seed_everything(seed)

    force_vecs_8d = _compute_force_vectors_8d(dataset, target_indices)
    scores = calculate_domination_score(force_vecs_8d)  # (N,)

    pairs = list(zip(target_indices, scores.tolist()))
    # 从低到高排序（低危 -> 高危）
    pairs_sorted = sorted(pairs, key=lambda x: x[1])

    sorted_indices = [p[0] for p in pairs_sorted]
    sorted_scores = [p[1] for p in pairs_sorted]

    total = len(sorted_indices)
    sample_points = np.linspace(0, total - 1, k_shot, dtype=int).tolist()

    support_indices = [sorted_indices[i] for i in sample_points]
    support_set = set(support_indices)

    score_by_idx = {idx: int(s) for idx, s in pairs}

    meta = {
        "num_target": total,
        "k_shot": k_shot,
        "score_min": int(min(sorted_scores)),
        "score_max": int(max(sorted_scores)),
        "sample_points": sample_points,
        "selected": [{"idx": int(idx), "score": int(score_by_idx[idx])} for idx in support_indices],
        "selected_scores": [int(score_by_idx[idx]) for idx in support_indices],
        # 只保存前后若干用于快速 sanity check（避免 meta 过大）
        "sorted_head": [{"idx": int(i), "score": int(s)} for i, s in pairs_sorted[: min(10, total)]],
        "sorted_tail": [{"idx": int(i), "score": int(s)} for i, s in pairs_sorted[max(0, total - 10):]],
        "support_set_hash": hash(tuple(sorted(list(support_set)))),
    }

    return support_indices, score_by_idx, meta


def make_lofo_splits(
    dataset,
    splits_dir: str,
    k_shot: int = 5,
    seed: int = 0,
    overwrite: bool = False,
) -> List[int]:
    """生成 LOFO splits，并写入 splits_dir。

    目录结构：
      splits_dir/
        fold_00/
          base_train_idx.npy
          support_k5_idx.npy
          query_idx.npy
          meta.json
        ...

    fold 名称这里直接使用 target_sec_id（因此 fold_05 就表示 target_sec_id=5）。
    """
    ensure_dir(splits_dir)

    sec_map = build_sec_index_map(dataset)
    sections = sorted(sec_map.keys())

    for target_sec_id in sections:
        fold_dir = os.path.join(splits_dir, f"fold_{target_sec_id:02d}")

        if os.path.exists(fold_dir) and (not overwrite):
            # 若已经存在且不覆盖，则跳过
            continue

        ensure_dir(fold_dir)

        target_indices = list(sec_map[target_sec_id])
        support_indices, score_by_idx, support_meta = select_kshot_support_domination_uniform(
            dataset,
            target_indices=target_indices,
            k_shot=k_shot,
            seed=seed,
        )

        support_set = set(support_indices)
        query_indices = [i for i in target_indices if i not in support_set]

        base_train_indices: List[int] = []
        for sec_id, idxs in sec_map.items():
            if sec_id == target_sec_id:
                continue
            base_train_indices.extend(idxs)

        # 保存
        np_base = np.asarray(base_train_indices, dtype=np.int64)
        np_support = np.asarray(support_indices, dtype=np.int64)
        np_query = np.asarray(query_indices, dtype=np.int64)

        np.save(os.path.join(fold_dir, "base_train_idx.npy"), np_base)
        np.save(os.path.join(fold_dir, "support_k5_idx.npy"), np_support)
        np.save(os.path.join(fold_dir, "query_idx.npy"), np_query)

        meta = {
            "target_sec_id": int(target_sec_id),
            "sections": [int(s) for s in sections],
            "k_shot": int(k_shot),
            "seed": int(seed),
            "num_base_train": int(len(base_train_indices)),
            "num_target": int(len(target_indices)),
            "num_support": int(len(support_indices)),
            "num_query": int(len(query_indices)),
            "support_meta": support_meta,
        }

        with open(os.path.join(fold_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(
            f"[Splits] fold={target_sec_id:02d} | base={len(base_train_indices)} | "
            f"support={len(support_indices)} | query={len(query_indices)} | saved={fold_dir}"
        )

    return sections


def load_fold_splits(splits_dir: str, target_sec_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """读取某个 fold 的 base/support/query indices 与 meta。"""
    fold_dir = os.path.join(splits_dir, f"fold_{int(target_sec_id):02d}")
    base = np.load(os.path.join(fold_dir, "base_train_idx.npy"))
    support = np.load(os.path.join(fold_dir, "support_k5_idx.npy"))
    query = np.load(os.path.join(fold_dir, "query_idx.npy"))
    meta = load_json(os.path.join(fold_dir, "meta.json"))
    return base, support, query, meta


# =========================================================
# 3) 指标（先做训练期必需项）
# =========================================================

def compute_rel_l2(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-9) -> float:
    """Rel-L2 = ||pred-gt||_2 / (||gt||_2 + eps)"""
    diff = (pred - gt).reshape(-1)
    gt_flat = gt.reshape(-1)
    num = torch.linalg.norm(diff, ord=2)
    den = torch.linalg.norm(gt_flat, ord=2) + eps
    return float((num / den).detach().cpu().item())


# =========================================================
# 4) 基础可视化：三联图（GT / Pred / Error）
# =========================================================

def visualize_triplet_pointcloud(
    nodes: np.ndarray,
    gt_stress: np.ndarray,
    pred_stress: np.ndarray,
    save_path: str,
    title: Optional[str] = None,
    point_size: int = 12,
    elev: int = 20,
    azim: int = 45,
) -> None:
    """点云三联图：GT、Pred、Abs Error。

    说明：
    - 这里只提供基础版本，便于你快速看到“应力分布差异”。
    - 后续如果你希望与 Exp1 的云图风格完全一致，可以把 Exp1 的可视化函数迁移过来。
    """
    import matplotlib.pyplot as plt

    ensure_dir(os.path.dirname(save_path))

    nodes = np.asarray(nodes)
    gt = np.asarray(gt_stress).reshape(-1)
    pred = np.asarray(pred_stress).reshape(-1)

    err = np.abs(gt - pred)

    vmin = float(min(gt.min(), pred.min()))
    vmax = float(max(gt.max(), pred.max()))

    fig = plt.figure(figsize=(18, 6))

    # --- GT ---
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    p1 = ax1.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=gt, s=point_size, vmin=vmin, vmax=vmax, cmap="turbo", edgecolors="none")
    ax1.set_title("GT")
    ax1.axis("off")
    ax1.view_init(elev=elev, azim=azim)
    fig.colorbar(p1, ax=ax1, fraction=0.03, pad=0.01)

    # --- Pred ---
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    p2 = ax2.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=pred, s=point_size, vmin=vmin, vmax=vmax, cmap="turbo", edgecolors="none")
    ax2.set_title("Pred")
    ax2.axis("off")
    ax2.view_init(elev=elev, azim=azim)
    fig.colorbar(p2, ax=ax2, fraction=0.03, pad=0.01)

    # --- Error ---
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    p3 = ax3.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=err, s=point_size, cmap="Reds", edgecolors="none")
    ax3.set_title("Abs Error")
    ax3.axis("off")
    ax3.view_init(elev=elev, azim=azim)
    fig.colorbar(p3, ax=ax3, fraction=0.03, pad=0.01)

    if title:
        fig.suptitle(title, y=0.98)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)



# =========================================================
# 4.1) Exp1 风格应力云图（三联图）：GT / Pred / Abs Error
#
# 说明：
# - 你在最新需求里强调：Exp2 的应力云图必须严格参考 Exp1。
# - 因此这里直接把 Exp1 的 visualize_worst_case 及其依赖逻辑迁移过来。
# - 输出行为与 Exp1 完全一致：
#     save_path                : 1x3 拼接图
#     save_path 去后缀 + _GT   : 单独 GT 图
#     save_path 去后缀 + _Pred : 单独 Pred 图
#     save_path 去后缀 + _Err  : 单独 Abs Error 图
#
# 依赖：
# - SciPy（cKDTree / ConvexHull）
# - PyVista/VTK（可选；若不可用则自动 fallback 到 Matplotlib）
# =========================================================


def _robust_knn_outlier_mask(points, k=16, z=3.5):
    """kNN 距离的鲁棒离群检测（返回 True=离群）。"""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < max(50, k + 1):
        return np.zeros((pts.shape[0],), dtype=bool)
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=min(k, pts.shape[0] - 1))
    dk = d[:, -1]
    med = np.median(dk)
    mad = np.median(np.abs(dk - med)) + 1e-12
    score = 0.6745 * (dk - med) / mad
    return np.abs(score) > z


def _pca_frame(pts):
    """返回 mean, R；使得 local = (pts-mean)@R，R[:,0] 为主轴"""
    pts = np.asarray(pts, dtype=np.float64)
    mean = pts.mean(axis=0)
    X = pts - mean
    C = (X.T @ X) / max(1, X.shape[0] - 1)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    R = V[:, order]  # columns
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
        b = poly_uv[(i + 1) % m]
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
    boundary_mode="obb",  # "obb"(推荐) 或 "hull"
):
    """沿主轴切片 + 边界补点 + 边界加密采样，生成更稳定的外包络点集（Exp1 原实现）。"""
    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.shape[0] < 200:
        return nodes.copy()

    # 1) 轻度离群点剔除
    mask_in = ~_robust_knn_outlier_mask(nodes, k=outlier_k, z=outlier_z)
    pts = nodes[mask_in]
    if pts.shape[0] < 200:
        pts = nodes.copy()

    # 2) PCA：取主轴 s，并构造局部坐标系 (s, u, v)
    center, R = _pca_frame(pts)
    local = (pts - center) @ R
    s = local[:, 0]
    uv = local[:, 1:3]

    s_min, s_max = float(s.min()), float(s.max())
    h = _knn_scale(pts, k=8)
    edge_step = max(edge_step_factor * h, 1e-6)

    from scipy.spatial import ConvexHull

    bins = np.linspace(s_min, s_max, int(n_slices) + 1)
    new_local_pts = []

    def _obb_corners_2d(uv2d, q=0.02):
        c = uv2d.mean(axis=0)
        X = uv2d - c
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        R2 = Vt.T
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
            poly = _order_poly_ccw(corn)
        else:
            uv_aug = np.vstack([uv_i, corn])
            try:
                hull = ConvexHull(uv_aug)
                poly = uv_aug[hull.vertices]
            except Exception:
                hull = ConvexHull(uv_i)
                poly = uv_i[hull.vertices]

        c = poly.mean(axis=0)
        poly = c + (poly - c) * (1.0 + float(hull_expand))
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
    """点云典型尺度：median(kNN 距离)"""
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
    """delaunay_3d(alpha) -> extract_surface（Exp1 原实现）。"""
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
    hole_cap = max(hole_cap, 0.005 * diag)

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
    """纯 kNN-IDW：保证每个 tgt 点都有标量（不会产生 NaN）。"""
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
    """在三角网格邻接上对标量做轻量平滑（不改几何）。"""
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
        show_scalar_bar=show_bar,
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
    diag = np.linalg.norm([bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]]) + 1e-12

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
    """将三张 PNG 合成一张（1x3）。"""
    try:
        from PIL import Image
    except Exception:
        return

    imgs = [Image.open(p).convert("RGB") for p in img_paths]
    w = max(im.size[0] for im in imgs)
    h = max(im.size[1] for im in imgs)

    canvas = Image.new("RGB", (w * 3, h), (255, 255, 255))
    for i, im in enumerate(imgs):
        x0 = i * w + (w - im.size[0]) // 2
        y0 = (h - im.size[1]) // 2
        canvas.paste(im, (x0, y0))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


def visualize_worst_case(nodes, y_true, y_pred, danger_score, metrics, save_path):
    """Exp1 风格输出：三张单图 + 一张 1x3 拼接图。"""

    nodes = np.asarray(nodes, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    base, _ = os.path.splitext(save_path)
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
        _visualize_worst_case_mpl(nodes, y_true, y_pred, metrics, save_path)
        return

    try:
        nodes_src = nodes
        nodes_geom = augment_wingbox_points_by_slice_hull(
            nodes_src,
            n_slices=100,
            min_pts_per_slice=30,
            hull_expand=0.01,
            edge_step_factor=0.35,
            boundary_mode="obb",
        )

        h_geom = _knn_scale(nodes_geom, k=8)
        tol = max(1e-3 * h_geom, 1e-9)

        surf = _reconstruct_surface_alpha3d(
            nodes_geom,
            knn_k=8,
            clean_tol_factor=1e-3,
            hole_factor=2.5,
            hole_cap_factor=6.0,
            prefer_max_alpha_closed=False,
            open_edges_threshold=None,
            fill_holes=False,
        )

        surf = surf.clean(tolerance=tol)
        try:
            surf = surf.connectivity(largest=True)
        except Exception:
            pass

        surf = surf.triangulate().clean(tolerance=1e-12)

        # Loop 细分
        try:
            surf = surf.subdivide(1, subfilter="loop").clean(tolerance=1e-12)
        except Exception:
            try:
                surf = surf.subdivide(1).clean(tolerance=1e-12)
            except Exception:
                pass

        # Taubin 平滑
        try:
            surf = surf.smooth_taubin(
                n_iter=120,
                pass_band=0.10,
                feature_smoothing=True,
                boundary_smoothing=False,
                feature_angle=45.0,
            )
        except Exception:
            try:
                surf = surf.smooth(n_iter=120, relaxation_factor=0.02,
                                   feature_smoothing=False, boundary_smoothing=True)
            except Exception:
                pass

        # 重算法线（不拆点）
        try:
            surf = surf.compute_normals(
                point_normals=True,
                cell_normals=False,
                auto_orient_normals=True,
                consistent_normals=True,
                split_vertices=False,
                feature_angle=80.0,
            )
        except Exception:
            pass

        surf = surf.triangulate().clean(tolerance=1e-12)

        # 标量插值（IDW）到 mesh
        s_true = _idw_knn_interpolate(nodes_src, y_true, np.asarray(surf.points), k=32, p=2.0)
        s_pred = _idw_knn_interpolate(nodes_src, y_pred, np.asarray(surf.points), k=32, p=2.0)
        s_err = np.abs(s_true - s_pred)

        faces = np.asarray(surf.faces).reshape(-1, 4)[:, 1:]
        s_true = _mesh_scalar_laplacian_smooth_faces(faces, s_true, surf.n_points, n_iter=6, lam=0.35)
        s_pred = _mesh_scalar_laplacian_smooth_faces(faces, s_pred, surf.n_points, n_iter=6, lam=0.35)
        s_err = np.abs(s_true - s_pred)

        # 渲染三张独立图
        _render_single_pyvista(
            surf,
            s_true,
            title=f"Ground Truth (FEA) - Section {sec_id}",
            bar_title="Stress (MPa)",
            cmap="jet",
            clim=(0.0, 150.0),
            show_bar=False,
            out_path=out_gt,
        )
        _render_single_pyvista(
            surf,
            s_pred,
            title=f"Prediction (AI) - Section {sec_id}",
            bar_title="Stress (MPa)",
            cmap="jet",
            clim=(0.0, 150.0),
            show_bar=False,
            out_path=out_pr,
        )
        _render_single_pyvista(
            surf,
            s_err,
            title=f"Absolute Error - Rel L2: {rel_l2:.4f}",
            bar_title="Error (MPa)",
            cmap="jet",
            clim=(0.0, 50.0),
            show_bar=False,
            out_path=out_er,
        )

        _render_triplet_montage([out_gt, out_pr, out_er], save_path)
        return

    except Exception as e:
        print(f"[Plot][VTK] Failed, fallback to Matplotlib. Reason: {e}")
        _visualize_worst_case_mpl(nodes, y_true, y_pred, metrics, save_path)


def _visualize_worst_case_mpl(nodes, y_true, y_pred, metrics, save_path):
    """Matplotlib 兜底（不追求商业级，仅保证能看到）。"""
    import matplotlib.pyplot as plt
    from matplotlib import tri as mtri

    nodes = np.asarray(nodes, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    err = np.abs(y_true - y_pred)

    base, _ = os.path.splitext(save_path)
    out_gt = base + "_GT.png"
    out_pr = base + "_Pred.png"
    out_er = base + "_Err.png"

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
            nodes[:, 0],
            nodes[:, 1],
            nodes[:, 2],
            triangles=triang.triangles,
            linewidth=0.0,
            edgecolor="none",
            cmap=cmap,
            antialiased=True,
            shade=True,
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
    _plot_one(err, f"Absolute Error - Rel L2: {rel_l2:.4f}", "Error (MPa)", (0.0, err_max), "magma", out_er)
    _render_triplet_montage([out_gt, out_pr, out_er], save_path)



# =========================================================
# 5) 工程指标（与 Exp1 字段对齐，便于后续加入 baseline 横向对比）
# =========================================================

class EngineeringMetrics:
    """工程指标集合（尽量与 exp1_utils.EngineeringMetrics 字段一致）。

    返回 dict，至少包含：
      - Rel_L2
      - Top1_MAE
      - Max_Stress_Rel_Err
      - E_max
      - Peak_Loc_Err
      - P95
      - MAE
      - RMSE

    说明：
    - 本实现用于 Stage-C 应力标量场（N,1）。
    - 若你后续有 Ēmax/MME 的更精确定义，可在此处替换/新增字段。
    """

    @staticmethod
    def compute(y_pred, y_true, nodes=None):
        import numpy as np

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

        # Top-1% hotspot MAE（以 true 的最大区域为 hotspot）
        k = max(1, int(y_true.size * 0.01))
        top_idx = np.argpartition(y_true, -k)[-k:]
        metrics["Top1_MAE"] = float(np.mean(abs_diff[top_idx]))

        true_max = float(np.max(y_true))
        metrics["Max_Stress_Rel_Err"] = float(np.abs(float(np.max(y_pred)) - true_max) / (abs(true_max) + eps))

        # Peak location error（需要 nodes: (N,3)）
        if nodes is not None:
            nodes = np.asarray(nodes, dtype=np.float64)
            metrics["Peak_Loc_Err"] = float(np.linalg.norm(nodes[int(np.argmax(y_true))] - nodes[int(np.argmax(y_pred))]))
        else:
            metrics["Peak_Loc_Err"] = -1.0

        return metrics


def to_numpy(x):
    """把 torch.Tensor / list / np 转为 numpy（便于存 CSV 与绘图）。"""
    import numpy as np
    import torch

    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compute_engineering_metrics_torch(pred, gt, nodes=None):
    """torch.Tensor -> dict 指标。

    pred: (N,1) or (N,)
    gt:   (N,1) or (N,)
    nodes: (N,3) 可选
    """
    import numpy as _np
    import torch as _torch

    if isinstance(pred, _torch.Tensor):
        pred_np = pred.detach().cpu().numpy()
    else:
        pred_np = _np.asarray(pred)

    if isinstance(gt, _torch.Tensor):
        gt_np = gt.detach().cpu().numpy()
    else:
        gt_np = _np.asarray(gt)

    nodes_np = None
    if nodes is not None:
        if isinstance(nodes, _torch.Tensor):
            nodes_np = nodes.detach().cpu().numpy()
        else:
            nodes_np = _np.asarray(nodes)

    return EngineeringMetrics.compute(pred_np, gt_np, nodes=nodes_np)

if __name__ == "__main__":
    print("[exp2_utils] module loaded OK")
