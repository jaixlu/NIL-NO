# -*- coding: utf-8 -*-
"""exp3_utils.py

实验 3 / M4：载荷外推 OOD（LOFO + 危险度分层）工具库。

【定位】
- 只服务于你们自己的模型（joint training），不包含 baseline。
- 在实验 2（M3）的基础上，主要修改数据集的划分：
  - 目标几何（target_sec_id）内：按“多级支配关系危险度”排序
  - Top ood_ratio（默认 20%）作为 High（OOD Query）
  - Low+Mid 作为 ID pool
  - K-shot support 只从 Low+Mid 中抽取（均匀覆盖 Low→Mid）
  - 训练集 = 其余 6 个几何（全量） + support_k（目标几何 Low+Mid 中的 K）

【输出 splits 目录（每 fold 一个文件夹）】
  splits_dir/
    fold_00/
      base_train_idx.npy
      support_k5_idx.npy
      query_high_idx.npy
      query_id_idx.npy              # 可选：ID pool 剩余部分（便于做 ID vs OOD-High）
      target_sorted_idx.npy         # 目标几何全量索引，按风险从低到高排序
      target_sorted_score.npy       # 与 target_sorted_idx 对应的危险度分数
      meta.json

备注：
- 这里的危险度打分与 Exp1/Exp2 一致：四级支配关系（raw / normalized / Fr&Mr / fallback sum）。
- 这里默认采用“Top 20% 风险 = OOD High”范式。

"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch

# 复用 Exp2 的一些通用工具（路径创建、sec_id 索引等）
from exp2_utils import (
    ensure_dir,
    seed_everything,
    build_sec_index_map,
    denormalize_force_minmax,
    calculate_domination_score,
)


# =========================================================
# 1) 风险分数计算（基于 forces 的反归一化）
# =========================================================


def _get_norm_force_for_idx(dataset, idx: int) -> np.ndarray:
    """取出第 idx 个样本的“归一化力（6维）”，返回 numpy (6,)。

    兼容两种数据存储：
    1) dataset.dataset 是 list[tuple]（你们早期实现）
    2) dataset[idx] 返回 dict（你们 Stage-C 实现）
    """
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


def compute_force_vectors_8d(dataset, indices: List[int]) -> np.ndarray:
    """将若干样本的 6D 力（Fx..Mz，归一化）扩展为 8D（+Fr, +Mr，取绝对值/量级）。

    Returns:
        np.ndarray of shape (N, 8)
        columns: [|Fx|,|Fy|,|Fz|,|Mx|,|My|,|Mz|, Fr, Mr]
    """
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

        # 合力 / 合力矩
        fr = float(np.linalg.norm(real_f[0:3]))
        mr = float(np.linalg.norm(real_f[3:6]))

        vec_8d = np.concatenate([real_abs, np.array([fr, mr], dtype=np.float32)], axis=0)
        vecs.append(vec_8d)

    return np.stack(vecs, axis=0)


def rank_indices_by_risk(
    dataset,
    target_indices: List[int],
) -> Tuple[List[int], List[int], Dict[int, int]]:
    """对 target_indices 计算危险度并排序（从低到高）。

    Returns:
        sorted_indices: List[int]  (low -> high)
        sorted_scores:  List[int]  (与 sorted_indices 对齐)
        score_by_idx:   Dict[idx -> score]
    """
    force_vecs_8d = compute_force_vectors_8d(dataset, target_indices)
    scores = calculate_domination_score(force_vecs_8d)  # (N,)

    pairs = list(zip(target_indices, scores.tolist()))
    pairs_sorted = sorted(pairs, key=lambda x: x[1])  # low -> high

    sorted_indices = [int(i) for i, _ in pairs_sorted]
    sorted_scores = [int(s) for _, s in pairs_sorted]
    score_by_idx = {int(i): int(s) for i, s in pairs}

    return sorted_indices, sorted_scores, score_by_idx


# =========================================================
# 2) M4：LOFO + 风险分层 splits
# =========================================================


def _uniform_pick_from_sorted(sorted_indices: List[int], k: int) -> Tuple[List[int], List[int]]:
    """在一个已排序序列上均匀选 k 个点。

    Returns:
        picked_indices: 选中的样本 idx
        sample_points:  在序列中的位置（用于 meta 记录）
    """
    n = len(sorted_indices)
    if n <= k:
        raise ValueError(f"无法均匀采样：n={n} <= k={k}")
    sample_points = np.linspace(0, n - 1, k, dtype=int).tolist()
    picked = [int(sorted_indices[i]) for i in sample_points]
    return picked, sample_points


def make_m4_splits(
    dataset,
    splits_dir: str,
    *,
    k_shot: int = 5,
    ood_ratio: float = 0.2,
    seed: int = 0,
    overwrite: bool = False,
    save_query_id: bool = True,
) -> List[int]:
    """生成 M4（载荷外推 OOD）splits。

    每个 fold（=target_sec_id）执行：
    1) 目标几何样本按风险从低到高排序；
    2) Top ood_ratio -> query_high（OOD）
    3) Low+Mid -> id_pool
    4) support_k 从 id_pool 均匀采样
    5) base_train = 其余几何全量

    Returns:
        sections: 所有可用 sec_id（fold 列表）
    """
    ensure_dir(splits_dir)
    seed_everything(seed)

    if not (0.0 < ood_ratio < 1.0):
        raise ValueError(f"ood_ratio 必须在 (0,1) 内，当前={ood_ratio}")

    sec_map = build_sec_index_map(dataset)
    sections = sorted(sec_map.keys())

    for target_sec_id in sections:
        fold_dir = os.path.join(splits_dir, f"fold_{int(target_sec_id):02d}")

        if os.path.exists(fold_dir) and (not overwrite):
            # 已存在则跳过
            continue

        ensure_dir(fold_dir)

        # --- 1) 目标几何：风险排序 ---
        target_indices = list(sec_map[target_sec_id])
        if len(target_indices) <= (k_shot + 1):
            raise ValueError(
                f"target_sec_id={target_sec_id} 样本数过少：{len(target_indices)}，无法做 k_shot={k_shot} + query"
            )

        sorted_idx, sorted_score, score_by_idx = rank_indices_by_risk(dataset, target_indices)

        total = len(sorted_idx)
        cutoff = int(total * (1.0 - float(ood_ratio)))
        cutoff = max(cutoff, k_shot + 1)  # 至少给 Low+Mid 留够 k_shot
        cutoff = min(cutoff, total - 1)   # 至少给 High 留 1

        id_pool = sorted_idx[:cutoff]        # Low + Mid
        query_high = sorted_idx[cutoff:]     # High (OOD)

        # --- 2) support 从 Low+Mid 均匀采样 ---
        support_k, sample_points = _uniform_pick_from_sorted(id_pool, k_shot)
        support_set = set(support_k)

        # --- 3) query_id：Low+Mid 剩余（可选，用于 ID vs OOD-High） ---
        query_id = [int(i) for i in id_pool if int(i) not in support_set] if save_query_id else []

        # --- 4) base_train：其余几何全量 ---
        base_train: List[int] = []
        for sec_id, idxs in sec_map.items():
            if int(sec_id) == int(target_sec_id):
                continue
            base_train.extend([int(i) for i in idxs])

        # --- 保存 ---
        np.save(os.path.join(fold_dir, "base_train_idx.npy"), np.asarray(base_train, dtype=np.int64))
        np.save(os.path.join(fold_dir, "support_k5_idx.npy"), np.asarray(support_k, dtype=np.int64))
        np.save(os.path.join(fold_dir, "query_high_idx.npy"), np.asarray(query_high, dtype=np.int64))
        if save_query_id:
            np.save(os.path.join(fold_dir, "query_id_idx.npy"), np.asarray(query_id, dtype=np.int64))

        # 风险排序信息（便于 Fig6 / 调试）
        np.save(os.path.join(fold_dir, "target_sorted_idx.npy"), np.asarray(sorted_idx, dtype=np.int64))
        np.save(os.path.join(fold_dir, "target_sorted_score.npy"), np.asarray(sorted_score, dtype=np.int32))

        # meta（不要塞太大的内容，保持可读）
        meta: Dict[str, Any] = {
            "target_sec_id": int(target_sec_id),
            "sections": [int(s) for s in sections],
            "seed": int(seed),
            "k_shot": int(k_shot),
            "ood_ratio": float(ood_ratio),
            "num_base_train": int(len(base_train)),
            "num_target_total": int(total),
            "num_id_pool": int(len(id_pool)),
            "num_query_high": int(len(query_high)),
            "num_query_id": int(len(query_id)) if save_query_id else None,
            "risk_score_min": int(min(sorted_score)),
            "risk_score_max": int(max(sorted_score)),
            "risk_cutoff_pos": int(cutoff),
            "risk_cutoff_score": int(sorted_score[cutoff]) if 0 <= cutoff < len(sorted_score) else None,
            "support_sampling": {
                "strategy": "uniform_on_lowmid_sorted",
                "sample_points": sample_points,
                "selected": [{"idx": int(i), "score": int(score_by_idx[int(i)])} for i in support_k],
            },
            "sorted_head": [{"idx": int(i), "score": int(s)} for i, s in zip(sorted_idx[:10], sorted_score[:10])],
            "sorted_tail": [{"idx": int(i), "score": int(s)} for i, s in zip(sorted_idx[-10:], sorted_score[-10:])],
        }

        with open(os.path.join(fold_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(
            f"[M4 Splits] fold={int(target_sec_id):02d} | base={len(base_train)} | "
            f"support={len(support_k)} | id_pool={len(id_pool)} | high={len(query_high)} | saved={fold_dir}"
        )

    return sections


def load_fold_splits_m4(
    splits_dir: str,
    target_sec_id: int,
    *,
    require_query_id: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """读取某个 fold 的 base/support/query_high/query_id 与 meta。"""
    fold_dir = os.path.join(splits_dir, f"fold_{int(target_sec_id):02d}")

    base = np.load(os.path.join(fold_dir, "base_train_idx.npy"))
    support = np.load(os.path.join(fold_dir, "support_k5_idx.npy"))
    query_high = np.load(os.path.join(fold_dir, "query_high_idx.npy"))

    query_id_path = os.path.join(fold_dir, "query_id_idx.npy")
    if os.path.exists(query_id_path):
        query_id = np.load(query_id_path)
    else:
        query_id = None
        if require_query_id:
            raise FileNotFoundError(f"query_id_idx.npy 不存在：{query_id_path}")

    with open(os.path.join(fold_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    return base, support, query_high, query_id, meta
