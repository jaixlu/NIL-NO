"""exp2_utils_deeponet.py

实验二（M3：跨几何 LOFO-Kshot, K=5）DeepONet baseline 工具库。

目标：尽量贴近你们实验一的 baseline 风格：
- split（LOFO + K-shot）
- 指标计算（统一口径：Rel_L2 等）
- Top10 best/worst 可视化（严格复用 exp1_utils.visualize_worst_case 的应力云图逻辑）

数据接口（每个截面一个 .mat）：
  nodes      : (Np,3)
  stress     : (Ns,Np)
  force_data : (Ns, 1+d)  # 第1列为 Load_case_ID，其余为载荷特征
  force      : (Ns, d)    # 一般等于 force_data(:,2:end)

重要：
- 不做 force 的额外计算，只在 Python 侧保证维度为 8（若 d==6，则补 Fr/Mr）。
- K-shot 选择：使用你们已有的“危险度分数 + 均匀抽样覆盖”的简化版高维包络法。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import scipy.io as sio

# 复用你们实验一的指标与可视化（云图）
import exp1_utils


# =========================
# 0) 基础工具
# =========================

def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def ensure_force_8d(force: np.ndarray) -> np.ndarray:
    """将 force 统一成 (Ns,8)。

    你们 exp1 的 DeepONet 训练里有同款逻辑：
    - 若是 6 维 [Fx,Fy,Fz,Mx,My,Mz]，补 Fr/Mr
    - 若已是 8 维，直接返回
    """
    force = np.asarray(force, dtype=np.float32)
    if force.ndim != 2:
        raise ValueError(f"force must be 2D, got {force.shape}")

    # 有些 mat 可能是 (d,Ns)
    if force.shape[1] not in (6, 8) and force.shape[0] in (6, 8):
        force = force.T

    if force.shape[1] == 8:
        return force
    if force.shape[1] == 6:
        Fx, Fy, Fz, Mx, My, Mz = [force[:, i] for i in range(6)]
        Fr = np.sqrt(Fx**2 + Fy**2 + Fz**2)
        Mr = np.sqrt(Mx**2 + My**2 + Mz**2)
        out = np.stack([Fx, Fy, Fz, Mx, My, Mz, Fr, Mr], axis=1)
        return out.astype(np.float32)

    raise ValueError(f"force dim must be 6 or 8, got {force.shape}")


@dataclass
class SectionMat:
    sec_id: int
    nodes: np.ndarray        # (Np,3)
    stress: np.ndarray       # (Ns,Np)
    force_data: np.ndarray   # (Ns,1+d)
    force: np.ndarray        # (Ns,d) or (Ns,8)
    case_ids: np.ndarray     # (Ns,)  Load_case_ID


def load_section_mat(mat_path: str, sec_id: int) -> SectionMat:
    """读取 per-section .mat，并做最小的 shape 兼容处理。"""
    data = sio.loadmat(mat_path)
    for req in ["nodes", "stress", "force_data", "force"]:
        if req not in data:
            keys = [k for k in data.keys() if not k.startswith("__")]
            raise KeyError(f"{mat_path} missing key '{req}'. keys={keys}")

    nodes = np.asarray(data["nodes"], dtype=np.float32)
    stress = np.asarray(data["stress"], dtype=np.float32)
    force_data = np.asarray(data["force_data"], dtype=np.float32)
    force = np.asarray(data["force"], dtype=np.float32)

    # nodes: (Np,3)
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError(f"nodes must be (Np,3), got {nodes.shape}")

    # stress: (Ns,Np)
    if stress.ndim == 3 and stress.shape[-1] == 1:
        stress = stress[..., 0]
    if stress.ndim != 2:
        raise ValueError(f"stress must be 2D, got {stress.shape}")
    if stress.shape[1] != nodes.shape[0] and stress.shape[0] == nodes.shape[0]:
        stress = stress.T
    if stress.shape[1] != nodes.shape[0]:
        raise ValueError(f"stress shape not compatible. stress={stress.shape}, nodes={nodes.shape}")

    # case_ids: force_data(:,1)
    if force_data.ndim != 2 or force_data.shape[1] < 2:
        raise ValueError(f"force_data must be (Ns,1+d), got {force_data.shape}")
    case_ids = force_data[:, 0].astype(np.int64)

    # force：若 force 字段与 force_data(:,2:) 不一致，优先使用 force 字段
    # 但我们仍会在训练时使用 force_data(:,2:) 来保持与 exp1 一致。
    if force.ndim != 2:
        raise ValueError(f"force must be 2D, got {force.shape}")

    # 最终把 force 统一成 8D（必要时补 Fr/Mr）
    force8 = ensure_force_8d(force)

    Ns = stress.shape[0]
    if force_data.shape[0] != Ns or force8.shape[0] != Ns:
        raise ValueError(
            f"Ns mismatch: stress={stress.shape}, force_data={force_data.shape}, force={force8.shape}")

    return SectionMat(
        sec_id=sec_id,
        nodes=nodes,
        stress=stress,
        force_data=force_data,
        force=force8,
        case_ids=case_ids,
    )


def list_section_mat_files(mat_dir: str, sections: List[int]) -> Dict[int, str]:
    """根据 sec_id=1..7 生成文件路径映射。"""
    out: Dict[int, str] = {}
    for sec in sections:
        p = os.path.join(mat_dir, f"DeepONet_dataTransfer_sec{sec}.mat")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"mat not found: {p}")
        out[sec] = p
    return out


# =========================
# 1) LOFO + K-shot split
# =========================

def select_kshot_support_indices(force8: np.ndarray, k: int, seed: int) -> Tuple[List[int], List[float]]:
    """从目标截面的 Ns 个工况中选择 K 个 support。

    方法：
    - 使用 exp1_utils.calculate_domination_score_standalone(abs(force8)) 得到危险度分数
    - 按分数排序（低->高）
    - 在排序序列上用 linspace 均匀取 K 个点（覆盖低危到高危）

    返回：
    - support_indices: list[int] (长度 K)
    - scores: list[float] (长度 Ns)
    """
    set_seed(seed)

    force8 = np.asarray(force8, dtype=np.float32)
    scores = exp1_utils.calculate_domination_score_standalone(np.abs(force8))
    scores = np.asarray(scores, dtype=np.float32)

    Ns = force8.shape[0]
    if Ns < k:
        raise ValueError(f"Ns={Ns} < k={k}")

    sorted_idx = np.argsort(scores)  # 低危险 -> 高危险
    pos = np.linspace(0, Ns - 1, k, dtype=int)
    support = [int(sorted_idx[i]) for i in pos]

    # 去重（极端情况下 linspace 可能重复）
    support = list(dict.fromkeys(support))
    if len(support) < k:
        # 兜底：从未选中的位置补齐
        remain = [i for i in sorted_idx.tolist() if i not in set(support)]
        support += remain[: (k - len(support))]

    return support, scores.tolist()


def make_lofo_split_for_fold(
    section_mats: Dict[int, SectionMat],
    target_sec: int,
    k_shot: int,
    seed: int,
) -> dict:
    """为某个 fold(target_sec) 生成 split。"""
    if target_sec not in section_mats:
        raise KeyError(f"target_sec={target_sec} not in section_mats")

    target = section_mats[target_sec]
    Ns = target.force.shape[0]

    support_idx, scores = select_kshot_support_indices(target.force, k=k_shot, seed=seed)
    support_set = set(support_idx)
    query_idx = [i for i in range(Ns) if i not in support_set]

    base_secs = [s for s in sorted(section_mats.keys()) if s != target_sec]

    return {
        "seed": int(seed),
        "target_sec": int(target_sec),
        "base_train_secs": base_secs,
        "k_shot": int(k_shot),
        "support_idx": support_idx,
        "query_idx": query_idx,
        "danger_scores": scores,  # 长度 Ns
        "case_ids": target.case_ids.tolist(),
    }


def save_split_json(split: dict, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(split, f, ensure_ascii=False, indent=2)


def load_split_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================
# 2) 指标与可视化（复用 exp1_utils）
# =========================

def compute_metrics(y_pred: np.ndarray, y_true: np.ndarray, nodes: np.ndarray, sec_id: int) -> dict:
    m = exp1_utils.EngineeringMetrics.compute(y_pred=y_pred, y_true=y_true, nodes=nodes)
    m["Sec_ID"] = int(sec_id)
    return m


def visualize_triplet_cloud(
    nodes: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    danger_score: float,
    metrics: dict,
    save_path: str,
) -> None:
    """严格复用你们实验一的应力云图可视化。"""
    exp1_utils.visualize_worst_case(
        nodes=nodes,
        y_true=y_true,
        y_pred=y_pred,
        danger_score=float(danger_score),
        metrics=metrics,
        save_path=save_path,
    )


# =========================
# 3) 评估选择 Top-N best/worst
# =========================

def pick_best_worst(case_rows: List[dict], metric_key: str, n_best: int, n_worst: int):
    """从 per-sample 结果中选 best/worst。

    case_rows: list of dict，每个 dict 至少包含 metric_key。
    """
    vals = np.asarray([r.get(metric_key, np.nan) for r in case_rows], dtype=np.float64)
    ok = np.isfinite(vals)
    idx = np.where(ok)[0]
    if idx.size == 0:
        return [], []

    sorted_idx = idx[np.argsort(vals[idx])]  # 小->大
    best = sorted_idx[:n_best].tolist()
    worst = sorted_idx[-n_worst:].tolist()[::-1]  # 大->小
    return best, worst
