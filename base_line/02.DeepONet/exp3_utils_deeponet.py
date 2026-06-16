# -*- coding: utf-8 -*-
"""
exp3_utils_deeponet.py

实验三 / M4：载荷外推 OOD（LOFO + 风险分层）——DeepONet baseline 工具库。

与实验二（M3）的关键差异：
- 目标截面(target_sec)的工况按照危险度排序（低->高）
- Top 20% 作为 query_high（OOD-High，仅用于最终 OOD 评估）
- Low+Mid 作为 id_pool
- K-shot support 只能从 id_pool 中选择（均匀覆盖 Low->Mid）
- query_id = id_pool 去掉 support（用于 best checkpoint 的选择，避免用 OOD High 选模型）

split 落盘结构（与 Ours 的 exp3 保持一致，便于后续统一汇总）：
  run_dir/splits/
    fold_sec1/
      support_k5_idx.npy
      query_high_idx.npy
      query_id_idx.npy
      target_sorted_idx.npy
      target_sorted_score.npy
      meta.json
    fold_sec2/
    ...

注意：
- 这里的索引都是“目标截面内局部索引”（0..Ns-1），因为 DeepONet baseline 是 per-section 数据。
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple, Optional, Any

import numpy as np

# 复用实验二工具：数据读取、force8维处理、云图/指标等
import exp2_utils_deeponet as U2
import exp1_utils


# ============ 基础 IO ============
def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def save_json(obj: dict, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============ 风险排序（低->高） ============
def rank_cases_by_risk(force8: np.ndarray) -> Tuple[List[int], List[int], List[int]]:
    """
    输入:
      force8: (Ns,8)

    输出:
      sorted_idx: 目标截面内局部索引，按风险从低到高排序
      sorted_score: 与 sorted_idx 对齐的危险度分数（int）
      score_all: 长度 Ns 的分数（按原顺序）
    """
    force8 = np.asarray(force8, dtype=np.float32)
    # 你们实验二是对 abs(force8) 算危险度
    score_all = exp1_utils.calculate_domination_score_standalone(np.abs(force8))
    score_all = np.asarray(score_all, dtype=np.int32)
    sorted_idx = np.argsort(score_all).astype(int).tolist()          # low -> high
    sorted_score = score_all[np.asarray(sorted_idx, dtype=int)].tolist()
    return sorted_idx, sorted_score, score_all.tolist()


def _uniform_pick_from_sorted(sorted_indices: List[int], k: int) -> Tuple[List[int], List[int]]:
    """
    在一个已排序（低->高）的序列上均匀选 k 个点。
    返回:
      picked: 选中的“局部索引”
      sample_points: 选中位置（用于 meta 记录）
    """
    n = len(sorted_indices)
    if n <= k:
        raise ValueError(f"无法均匀采样：n={n} <= k={k}")
    sample_points = np.linspace(0, n - 1, k, dtype=int).tolist()
    picked = [int(sorted_indices[i]) for i in sample_points]

    # 去重并补齐
    picked = list(dict.fromkeys(picked))
    if len(picked) < k:
        remain = [i for i in sorted_indices if i not in set(picked)]
        picked += remain[: (k - len(picked))]
    return picked, sample_points


# ============ M4 split（单 fold） ============
def make_m4_split_for_fold(
    section_mats: Dict[int, U2.SectionMat],
    *,
    target_sec: int,
    k_shot: int = 5,
    seed: int = 0,
    ood_ratio: float = 0.2,
    high_count: Optional[int] = None,
    save_query_id: bool = True,
) -> dict:
    """
    返回 dict（用于训练/评估共享），全部是“目标截面内局部索引”。

    - query_high: 高风险 Top20%
    - id_pool: 低+中风险
    - support: 从 id_pool 均匀采样 K 个
    - query_id: id_pool 去掉 support（用于选 best，不使用 OOD High 做 early selection）
    """
    if target_sec not in section_mats:
        raise KeyError(f"target_sec={target_sec} not in section_mats")

    rng = np.random.RandomState(int(seed) + 131 * int(target_sec))

    target = section_mats[target_sec]
    Ns = int(target.force.shape[0])

    sorted_idx, sorted_score, score_all = rank_cases_by_risk(target.force)

    # 计算 cutoff（id_pool 的长度）
    if high_count is not None:
        high_count = int(high_count)
        if high_count <= 0 or high_count >= Ns:
            raise ValueError(f"high_count={high_count} 非法（Ns={Ns}）")
        cutoff = Ns - high_count
    else:
        if not (0.0 < float(ood_ratio) < 1.0):
            raise ValueError(f"ood_ratio 必须在 (0,1) 内，当前={ood_ratio}")
        cutoff = int(np.floor(Ns * (1.0 - float(ood_ratio))))

    # 兜底：至少给 id_pool 留够 k_shot+1
    cutoff = max(cutoff, k_shot + 1)
    cutoff = min(cutoff, Ns - 1)

    id_pool = sorted_idx[:cutoff]         # Low+Mid
    query_high = sorted_idx[cutoff:]      # High(OOD)

    # support 只能从 Low+Mid 中采
    # 为了可复现，support 的均匀采样不需要 rng；如需随机扰动可扩展
    support_idx, sample_points = _uniform_pick_from_sorted(id_pool, k_shot)
    support_set = set(support_idx)

    query_id = [int(i) for i in id_pool if int(i) not in support_set] if save_query_id else []

    base_secs = [s for s in sorted(section_mats.keys()) if s != target_sec]

    meta: Dict[str, Any] = {
        "seed": int(seed),
        "target_sec": int(target_sec),
        "base_train_secs": [int(s) for s in base_secs],
        "k_shot": int(k_shot),
        "ood_ratio": float(ood_ratio),
        "high_count": int(high_count) if high_count is not None else None,
        "Ns_target_total": int(Ns),
        "cutoff": int(cutoff),
        "num_id_pool": int(len(id_pool)),
        "num_query_high": int(len(query_high)),
        "num_query_id": int(len(query_id)) if save_query_id else None,
        "risk_score_min": int(min(sorted_score)) if len(sorted_score) else None,
        "risk_score_max": int(max(sorted_score)) if len(sorted_score) else None,
        "support_sampling": {
            "strategy": "uniform_on_lowmid_sorted",
            "sample_points": sample_points,
            "support_idx": [int(i) for i in support_idx],
            "support_scores": [int(score_all[int(i)]) for i in support_idx],
        },
        "sorted_head": [{"idx": int(i), "score": int(score_all[int(i)])} for i in sorted_idx[:10]],
        "sorted_tail": [{"idx": int(i), "score": int(score_all[int(i)])} for i in sorted_idx[-10:]],
    }

    return {
        "meta": meta,
        "base_train_secs": base_secs,
        "support_idx": [int(i) for i in support_idx],
        "query_high_idx": [int(i) for i in query_high],
        "query_id_idx": [int(i) for i in query_id],
        "target_sorted_idx": [int(i) for i in sorted_idx],
        "target_sorted_score": [int(s) for s in sorted_score],
        "danger_scores_all": [int(s) for s in score_all],   # 长度 Ns（原顺序）
        "case_ids": target.case_ids.tolist(),
    }


def save_m4_split_folder(split: dict, folder: str) -> None:
    """
    保存成 splits/fold_secX/ 结构（npy + meta.json）
    """
    ensure_dir(folder)
    np.save(os.path.join(folder, "support_k5_idx.npy"), np.asarray(split["support_idx"], dtype=np.int64))
    np.save(os.path.join(folder, "query_high_idx.npy"), np.asarray(split["query_high_idx"], dtype=np.int64))
    np.save(os.path.join(folder, "query_id_idx.npy"), np.asarray(split.get("query_id_idx", []), dtype=np.int64))
    np.save(os.path.join(folder, "target_sorted_idx.npy"), np.asarray(split["target_sorted_idx"], dtype=np.int64))
    np.save(os.path.join(folder, "target_sorted_score.npy"), np.asarray(split["target_sorted_score"], dtype=np.int32))
    save_json(split["meta"], os.path.join(folder, "meta.json"))


def load_m4_split_folder(folder: str) -> dict:
    """
    读取 splits/fold_secX/ 结构
    """
    meta = load_json(os.path.join(folder, "meta.json"))
    out = {
        "meta": meta,
        "base_train_secs": meta["base_train_secs"],
        "support_idx": np.load(os.path.join(folder, "support_k5_idx.npy")).astype(int).tolist(),
        "query_high_idx": np.load(os.path.join(folder, "query_high_idx.npy")).astype(int).tolist(),
        "query_id_idx": np.load(os.path.join(folder, "query_id_idx.npy")).astype(int).tolist()
        if os.path.exists(os.path.join(folder, "query_id_idx.npy")) else [],
        "target_sorted_idx": np.load(os.path.join(folder, "target_sorted_idx.npy")).astype(int).tolist(),
        "target_sorted_score": np.load(os.path.join(folder, "target_sorted_score.npy")).astype(int).tolist(),
    }
    return out


# ============ 复用 exp2 的指标/云图接口（便于后续评估脚本一致调用） ============
SectionMat = U2.SectionMat
load_section_mat = U2.load_section_mat
list_section_mat_files = U2.list_section_mat_files
set_seed = U2.set_seed

compute_metrics = U2.compute_metrics
visualize_triplet_cloud = U2.visualize_triplet_cloud
pick_best_worst = U2.pick_best_worst
ensure_force_8d = U2.ensure_force_8d
