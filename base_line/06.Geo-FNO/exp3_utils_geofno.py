# -*- coding: utf-8 -*-
"""
exp3_utils_geofno.py

实验三 / M4：载荷外推 OOD（LOFO + 危险度分层）——Geo-FNO baseline 工具库

核心变化（相对实验二 M3）：
- 对目标截面 target_sec 内部所有工况按危险度（domination score）从低到高排序
- Top 20% 作为 query_high（OOD，仅用于最终评估）
- Low+Mid（Bottom 80%）作为 ID pool
- K-shot support 只能从 ID pool 内均匀采样（覆盖 Low->Mid）
- query_id = ID pool 去掉 support（用于训练过程 best checkpoint 选择；避免用 OOD high 做模型选择）

落盘结构（沿用你们 exp2_utils_geofno 的 splits 组织方式，便于复用脚本）：
  splits_dir/
    fold_sec1/
      base_train.json
      support_k5.json
      query_high.json
      query_id.json              # 建议一定保存
      target_sorted_idx.npy
      target_sorted_score.npy
      meta.json
    fold_sec2/
    ...

说明：
- pairs 使用 {"sec":sid,"idx":local_idx} 与 exp2_utils_geofno 保持一致
- target_sorted_* 用于后续 Fig6 风险-误差曲线（分位分箱）
"""

from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

# 直接复用实验二 Geo-FNO 工具（危险度、读写、数据读取）
import exp2_utils_geofno as U2


# =========================================================
# 0) 基础 IO
# =========================================================

ensure_dir = U2.ensure_dir
save_json = U2.save_json
load_json = U2.load_json
seed_everything = U2.seed_everything
list_available_sections = U2.list_available_sections
load_section = U2.load_section
calculate_domination_score = U2.calculate_domination_score


def _pairs(sec_id: int, local_indices: List[int]) -> List[Dict[str, int]]:
    return [{"sec": int(sec_id), "idx": int(i)} for i in local_indices]


def _uniform_pick_from_sorted(sorted_indices: List[int], k: int) -> Tuple[List[int], List[int]]:
    """
    在已排序（低->高）的序列上均匀采 k 个点。
    返回：picked_indices（局部索引），sample_points（位置点，写入 meta）
    """
    n = len(sorted_indices)
    if n <= k:
        raise ValueError(f"uniform pick failed: n={n} <= k={k}")
    points = np.linspace(0, n - 1, k, dtype=int).tolist()
    picked = [int(sorted_indices[p]) for p in points]

    # 去重补齐（防止极端情况 linspace 重复）
    picked = list(dict.fromkeys(picked))
    if len(picked) < k:
        remain = [int(i) for i in sorted_indices if int(i) not in set(picked)]
        picked += remain[: (k - len(picked))]
    return picked, points


# =========================================================
# 1) M4 split：生成单个 fold
# =========================================================

def make_m4_split_for_fold(
    processed_root: str,
    section_ids: List[int],
    target_sec: int,
    *,
    k_shot: int = 5,
    seed: int = 0,
    ood_ratio: float = 0.2,
    high_count: Optional[int] = None,
    save_query_id: bool = True,
) -> Dict[str, Any]:
    """
    生成一个 fold 的 split（M4）：
      - base_train：其余 6 个截面全量
      - support：目标截面 Low+Mid 的均匀 K-shot
      - query_high：目标截面 Top 20%（或 high_count）高危险度
      - query_id：目标截面 Low+Mid 去掉 support

    返回 dict 便于写 meta 与落盘。
    """
    seed_everything(int(seed) + 31 * int(target_sec))

    # 读取 target 截面 rr
    target_data = load_section(processed_root, target_sec, device="cpu")
    rr_target = target_data["rr"].cpu().numpy()      # (Ns,8)
    cases_target = target_data["cases"]
    Ns = int(rr_target.shape[0])

    # 计算危险度分数（分数越大越危险）
    scores = calculate_domination_score(rr_target)   # (Ns,)
    scores = np.asarray(scores, dtype=np.int32)

    # low -> high 排序
    sorted_idx = np.argsort(scores).astype(int).tolist()
    sorted_score = scores[np.asarray(sorted_idx, dtype=int)].tolist()

    # cutoff：Low+Mid 的长度
    if high_count is not None:
        high_count = int(high_count)
        if high_count <= 0 or high_count >= Ns:
            raise ValueError(f"high_count={high_count} 非法（Ns={Ns}）")
        cutoff = Ns - high_count
    else:
        if not (0.0 < float(ood_ratio) < 1.0):
            raise ValueError(f"ood_ratio 必须在 (0,1) 内，当前={ood_ratio}")
        cutoff = int(np.floor(Ns * (1.0 - float(ood_ratio))))

    # 兜底：ID pool 至少留 k_shot+1 个
    cutoff = max(cutoff, k_shot + 1)
    cutoff = min(cutoff, Ns - 1)

    id_pool = sorted_idx[:cutoff]        # Low+Mid
    query_high = sorted_idx[cutoff:]     # High(OOD)

    # support 只能从 id_pool 中采
    support_idx, sample_points = _uniform_pick_from_sorted(id_pool, k_shot)
    support_set = set(support_idx)

    query_id = [int(i) for i in id_pool if int(i) not in support_set] if save_query_id else []

    # base_train：其余截面全量 pairs
    base_pairs: List[Dict[str, int]] = []
    for sid in section_ids:
        if int(sid) == int(target_sec):
            continue
        sec_data = load_section(processed_root, int(sid), device="cpu")
        Ns_sid = int(sec_data["rr"].shape[0])
        base_pairs.extend(_pairs(int(sid), list(range(Ns_sid))))

    support_pairs = _pairs(int(target_sec), support_idx)
    query_high_pairs = _pairs(int(target_sec), query_high)
    query_id_pairs = _pairs(int(target_sec), query_id)

    meta = {
        "target_sec_id": int(target_sec),
        "section_ids": [int(s) for s in section_ids],
        "seed": int(seed),
        "k_shot": int(k_shot),
        "ood_ratio": float(ood_ratio),
        "high_count": int(high_count) if high_count is not None else None,

        "Ns_target_total": int(Ns),
        "cutoff_id_pool": int(cutoff),
        "num_base_train": int(len(base_pairs)),
        "num_support": int(len(support_pairs)),
        "num_query_high": int(len(query_high_pairs)),
        "num_query_id": int(len(query_id_pairs)) if save_query_id else None,

        "risk_score_min": int(min(sorted_score)) if sorted_score else None,
        "risk_score_max": int(max(sorted_score)) if sorted_score else None,

        "support_sampling": {
            "strategy": "uniform_on_lowmid_sorted",
            "sample_points": sample_points,
            "selected": [{"local_idx": int(i), "score": int(scores[int(i)])} for i in support_idx],
        },

        # 方便人工 sanity check：记录 case 名
        "support_cases": [str(cases_target[i]) for i in support_idx],
        "query_high_cases_head": [str(cases_target[i]) for i in query_high[: min(10, len(query_high))]],
        "query_id_cases_head": [str(cases_target[i]) for i in query_id[: min(10, len(query_id))]],
    }

    return {
        "base_pairs": base_pairs,
        "support_pairs": support_pairs,
        "query_high_pairs": query_high_pairs,
        "query_id_pairs": query_id_pairs,
        "sorted_idx": sorted_idx,
        "sorted_score": sorted_score,
        "meta": meta,
    }


# =========================================================
# 2) 批量生成 M4 splits（LOFO）
# =========================================================

def make_m4_splits(
    processed_root: str,
    splits_dir: str,
    section_ids: Optional[List[int]] = None,
    *,
    k_shot: int = 5,
    seed: int = 0,
    ood_ratio: float = 0.2,
    high_count: Optional[int] = None,
    save_query_id: bool = True,
    overwrite: bool = False,
) -> List[int]:
    """
    生成全部 fold 的 splits（M4）。
    """
    if section_ids is None:
        section_ids = list_available_sections(processed_root)
    section_ids = sorted([int(s) for s in section_ids])

    ensure_dir(splits_dir)

    for target_sec in section_ids:
        fold_dir = os.path.join(splits_dir, f"fold_sec{int(target_sec)}")
        meta_path = os.path.join(fold_dir, "meta.json")
        if os.path.exists(meta_path) and (not overwrite):
            continue

        ensure_dir(fold_dir)

        split = make_m4_split_for_fold(
            processed_root=processed_root,
            section_ids=section_ids,
            target_sec=int(target_sec),
            k_shot=int(k_shot),
            seed=int(seed),
            ood_ratio=float(ood_ratio),
            high_count=high_count,
            save_query_id=bool(save_query_id),
        )

        save_json(split["base_pairs"], os.path.join(fold_dir, "base_train.json"))
        save_json(split["support_pairs"], os.path.join(fold_dir, "support_k5.json"))
        save_json(split["query_high_pairs"], os.path.join(fold_dir, "query_high.json"))
        if save_query_id:
            save_json(split["query_id_pairs"], os.path.join(fold_dir, "query_id.json"))

        # 用于 Fig6：风险-误差关联曲线
        np.save(os.path.join(fold_dir, "target_sorted_idx.npy"), np.asarray(split["sorted_idx"], dtype=np.int64))
        np.save(os.path.join(fold_dir, "target_sorted_score.npy"), np.asarray(split["sorted_score"], dtype=np.int32))

        save_json(split["meta"], os.path.join(fold_dir, "meta.json"))

        print(
            f"[M4 Splits] fold_sec{target_sec} | base={len(split['base_pairs'])} | "
            f"support={len(split['support_pairs'])} | high={len(split['query_high_pairs'])} | "
            f"id={len(split.get('query_id_pairs', []))} | saved={fold_dir}"
        )

    return section_ids


def load_fold_splits_m4(
    splits_dir: str,
    target_sec_id: int,
) -> Tuple[List[Dict[str, int]], List[Dict[str, int]], List[Dict[str, int]], List[Dict[str, int]], Dict[str, Any]]:
    """
    返回：
      base_pairs, support_pairs, query_high_pairs, query_id_pairs, meta
    """
    fold_dir = os.path.join(splits_dir, f"fold_sec{int(target_sec_id)}")
    base = load_json(os.path.join(fold_dir, "base_train.json"))
    support = load_json(os.path.join(fold_dir, "support_k5.json"))
    query_high = load_json(os.path.join(fold_dir, "query_high.json"))
    query_id_path = os.path.join(fold_dir, "query_id.json")
    query_id = load_json(query_id_path) if os.path.exists(query_id_path) else []
    meta = load_json(os.path.join(fold_dir, "meta.json"))
    return base, support, query_high, query_id, meta


# =========================================================
# 3) 直接复用 exp2 的训练相关工具（减少改动）
# =========================================================
compute_norm_stats_from_pairs = U2.compute_norm_stats_from_pairs
build_section_loaders = U2.build_section_loaders
build_single_loader = U2.build_single_loader
group_pairs_by_section = U2.group_pairs_by_section
apply_norm = U2.apply_norm
