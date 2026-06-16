#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp3_utils_nrom.py

实验3 / M4：载荷外推 OOD（LOFO + 危险度分层）—— NROM/MeshNO baseline 工具库（仅数据与 splits）。

【定位】
- 基于实验2 的 exp2_utils_nrom.py 扩展：保留“按截面建 DataLoader / 全局归一化 / joint-training”范式。
- 主要新增：目标截面内按危险度排序，并划分 ID( Low+Mid ) vs OOD-High( High )。
- K-shot support 只从 ID pool (Low+Mid) 中均匀抽取，然后与 base-train 一起 joint-training（不是微调）。

【输出 splits 目录（每 fold=target_sec 一个文件夹）】
splits_dir/
  fold_sec1/
    base_train.json
    support_k5.json
    query_id.json        # ID pool 剩余（便于后续做 ID vs OOD-High）
    query_high.json      # OOD-High（Top ood_ratio）
    target_sorted.json   # 目标截面：按危险度从低到高排序的 local_idx 与 score（用于调试/可视化）
    meta.json
  fold_sec2/...

备注：
- 危险度打分沿用 exp2_utils_nrom.calculate_domination_score（多级支配关系）。
- “High=Top ood_ratio” 的 cut-off 逻辑与我们模型的 exp3_utils.py 对齐，避免极端比例导致 ID pool 不够选 K。

"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 复用实验2工具库：数据读取/缓存/归一化/loader 等都沿用
from exp2_utils_nrom import (  # noqa: F401
    SectionData,
    build_section_cache,
    build_section_loaders,
    calculate_domination_score,
    ensure_dir,
    list_available_sections,
    load_section_mat,
    resolve_section_mat,
    save_json,
    seed_everything,
)

# ---------------------------------------------------------
# 1) 风险排序 + LowMid/High 划分 + support 选择
# ---------------------------------------------------------

def _unique_keep_order(xs: List[int]) -> List[int]:
    """去重且保持顺序（linspace 可能在极端情况下重复）。"""
    seen = set()
    out: List[int] = []
    for x in xs:
        if x in seen:
            continue
        seen.add(x)
        out.append(int(x))
    return out


def rank_local_indices_by_risk(rr8: np.ndarray) -> Tuple[List[int], List[int], Dict[int, int]]:
    """对一个截面内部所有工况（local idx）计算危险度并排序（低->高）。

    Args:
        rr8: (Ns,8) or (8,Ns)

    Returns:
        sorted_idx: List[int]   local_idx（低->高）
        sorted_scores: List[int]与 sorted_idx 对齐的 score
        score_by_idx: Dict[local_idx -> score]
    """
    rr = np.asarray(rr8)
    if rr.ndim != 2:
        raise ValueError(f"rr8 must be 2D, got {rr.shape}")
    if rr.shape[0] == 8 and rr.shape[1] != 8:
        rr = rr.T
    if rr.shape[1] != 8:
        raise ValueError(f"rr8 must have 8 dims, got {rr.shape}")

    scores = calculate_domination_score(rr)  # (Ns,)
    pairs = list(enumerate(scores.tolist()))
    pairs_sorted = sorted(pairs, key=lambda x: x[1])  # low -> high

    sorted_idx = [int(i) for i, _ in pairs_sorted]
    sorted_scores = [int(s) for _, s in pairs_sorted]
    score_by_idx = {int(i): int(s) for i, s in pairs}
    return sorted_idx, sorted_scores, score_by_idx


def split_id_high_and_pick_support(
    rr8: np.ndarray,
    *,
    k_shot: int = 5,
    ood_ratio: float = 0.2,
    seed: int = 0,
) -> Tuple[List[int], List[int], List[int], Dict[str, Any]]:
    """目标截面：按危险度排序 -> 划分 ID pool 与 OOD-High -> 从 ID pool 均匀选 K-shot support。

    Returns:
        support_local: List[int]
        query_id_local: List[int]    (ID pool 剩余)
        query_high_local: List[int]  (OOD-High)
        meta: Dict[str, Any]
    """
    seed_everything(int(seed))
    if not (0.0 < float(ood_ratio) < 1.0):
        raise ValueError(f"ood_ratio must be in (0,1), got {ood_ratio}")

    sorted_idx, sorted_score, score_by = rank_local_indices_by_risk(rr8)
    Ns = len(sorted_idx)
    if Ns <= k_shot + 1:
        raise ValueError(f"Ns={Ns} too small for k_shot={k_shot}")

    # cut-off：High 为 Top ood_ratio
    cutoff = int(Ns * (1.0 - float(ood_ratio)))
    cutoff = max(cutoff, k_shot + 1)  # 至少给 Low+Mid 留够 k_shot
    cutoff = min(cutoff, Ns - 1)      # 至少给 High 留 1

    id_pool = sorted_idx[:cutoff]     # Low+Mid
    query_high = sorted_idx[cutoff:]  # High

    # support：只在 id_pool 上均匀取 K
    points = np.linspace(0, len(id_pool) - 1, int(k_shot), dtype=int).tolist()
    support = [id_pool[p] for p in points]
    support = _unique_keep_order(support)
    if len(support) < k_shot:
        # 兜底补齐
        remain = [i for i in id_pool if i not in set(support)]
        support += remain[: (k_shot - len(support))]

    support_set = set(support)
    query_id = [int(i) for i in id_pool if int(i) not in support_set]

    meta = {
        "Ns": int(Ns),
        "k_shot": int(k_shot),
        "ood_ratio": float(ood_ratio),
        "risk_cutoff_pos": int(cutoff),
        "risk_score_min": int(min(sorted_score)),
        "risk_score_max": int(max(sorted_score)),
        "id_pool_size": int(len(id_pool)),
        "query_high_size": int(len(query_high)),
        "support_points": points,
        "support_selected": [{"local_idx": int(i), "score": int(score_by[int(i)])} for i in support],
        "sorted_head": [{"local_idx": int(i), "score": int(s)} for i, s in zip(sorted_idx[:10], sorted_score[:10])],
        "sorted_tail": [{"local_idx": int(i), "score": int(s)} for i, s in zip(sorted_idx[-10:], sorted_score[-10:])],
    }
    return support, query_id, query_high, meta


def _pairs(sec_id: int, local_indices: List[int]) -> List[Dict[str, int]]:
    return [{"sec": int(sec_id), "idx": int(i)} for i in local_indices]


# ---------------------------------------------------------
# 2) 生成 / 读取 M4 splits
# ---------------------------------------------------------

def make_m4_splits(
    mat_dir: str | Path,
    splits_dir: str | Path,
    *,
    section_ids: Optional[List[int]] = None,
    k_shot: int = 5,
    ood_ratio: float = 0.2,
    seed: int = 0,
    overwrite: bool = False,
    expect_range: Tuple[int, int] = (1, 7),
) -> List[int]:
    """生成实验3(M4) splits，并落盘。

    base_train：其余 6 个截面全样本
    support_k5：目标截面 ID pool 中均匀抽 K
    query_id：目标截面 ID pool 剩余
    query_high：目标截面 High（Top ood_ratio）

    返回：section_ids（排序后）
    """
    splits_dir = Path(splits_dir)
    ensure_dir(splits_dir)

    if section_ids is None:
        section_ids = list_available_sections(mat_dir, expect_range=expect_range)
    section_ids = sorted([int(s) for s in section_ids])

    for target_sec in section_ids:
        fold_dir = splits_dir / f"fold_sec{int(target_sec)}"
        if fold_dir.exists() and (not overwrite):
            continue
        ensure_dir(fold_dir)

        target_path = resolve_section_mat(mat_dir, target_sec)
        target_sd = load_section_mat(target_path)
        rr_target = target_sd.rr8
        Ns_target = int(rr_target.shape[0]) if rr_target.ndim == 2 else int(target_sd.Ns)

        support_local, query_id_local, query_high_local, risk_meta = split_id_high_and_pick_support(
            rr_target, k_shot=int(k_shot), ood_ratio=float(ood_ratio), seed=int(seed)
        )

        # base-train：其余 6 个截面全样本
        base_pairs: List[Dict[str, int]] = []
        for sid in section_ids:
            if sid == int(target_sec):
                continue
            sd = load_section_mat(resolve_section_mat(mat_dir, sid))
            base_pairs.extend(_pairs(int(sid), list(range(int(sd.Ns)))))

        support_pairs = _pairs(int(target_sec), support_local)
        query_id_pairs = _pairs(int(target_sec), query_id_local)
        query_high_pairs = _pairs(int(target_sec), query_high_local)

        save_json(base_pairs, fold_dir / "base_train.json")
        save_json(support_pairs, fold_dir / "support_k5.json")
        save_json(query_id_pairs, fold_dir / "query_id.json")
        save_json(query_high_pairs, fold_dir / "query_high.json")

        # 目标截面完整排序信息（用于调试/风险桶可视化）
        sorted_idx, sorted_scores, _ = rank_local_indices_by_risk(rr_target)
        target_sorted = [{"local_idx": int(i), "score": int(s)} for i, s in zip(sorted_idx, sorted_scores)]
        save_json(target_sorted, fold_dir / "target_sorted.json")

        meta = {
            "target_sec_id": int(target_sec),
            "section_ids": [int(s) for s in section_ids],
            "seed": int(seed),
            "k_shot": int(k_shot),
            "ood_ratio": float(ood_ratio),
            "Ns_target": int(Ns_target),
            "num_base_train": int(len(base_pairs)),
            "num_support": int(len(support_pairs)),
            "num_query_id": int(len(query_id_pairs)),
            "num_query_high": int(len(query_high_pairs)),
            "risk_meta": risk_meta,
            "support_cases": [int(target_sd.case_ids[i]) for i in support_local],
            "query_id_cases_head": [int(target_sd.case_ids[i]) for i in query_id_local[: min(10, len(query_id_local))]],
            "query_high_cases_head": [int(target_sd.case_ids[i]) for i in query_high_local[: min(10, len(query_high_local))]],
        }
        save_json(meta, fold_dir / "meta.json")

        print(
            f"[M4 Splits] fold_sec{int(target_sec)} | base={len(base_pairs)} | "
            f"support={len(support_pairs)} | id={len(query_id_pairs)} | high={len(query_high_pairs)} | saved={fold_dir}"
        )

    return section_ids


def load_fold_splits_m4(
    splits_dir: str | Path,
    target_sec: int,
) -> Tuple[List[Dict[str, int]], List[Dict[str, int]], List[Dict[str, int]], List[Dict[str, int]], Dict[str, Any]]:
    """读取某个 fold 的 base/support/query_id/query_high 与 meta。"""
    fold_dir = Path(splits_dir) / f"fold_sec{int(target_sec)}"

    with open(fold_dir / "base_train.json", "r", encoding="utf-8") as f:
        base_pairs = json.load(f)
    with open(fold_dir / "support_k5.json", "r", encoding="utf-8") as f:
        support_pairs = json.load(f)
    with open(fold_dir / "query_id.json", "r", encoding="utf-8") as f:
        query_id_pairs = json.load(f)
    with open(fold_dir / "query_high.json", "r", encoding="utf-8") as f:
        query_high_pairs = json.load(f)
    with open(fold_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    return base_pairs, support_pairs, query_id_pairs, query_high_pairs, meta
