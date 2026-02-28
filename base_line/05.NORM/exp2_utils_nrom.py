#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp2_utils_nrom.py

实验2 (M3) 跨几何 LOFO-Kshot (K=5) —— NROM/MeshNO baseline 工具库

关键实验设定（与论文大纲一致）：
- LOFO 7 折：每次留一个截面为 target，其余 6 个截面为 base-train。
- K-shot 适配：target 截面的 K=5 support 样本 **直接并入训练集共同训练**（joint-training），不是微调。
- 不同截面节点数 Np 不同，因此：
  - 必须“按截面建 DataLoader”，每个 loader 内部 Np 固定。
  - 训练时对不同截面 batch 交错采样，实现跨截面联合训练。

数据格式假设（方案A：每个截面一个 .mat）：
- 每个 .mat 至少包含：
  - nodes: (Np,3)
  - stress: (Ns,Np) 或 (Np,Ns)
  - force_data: (Ns, 1+8) 或 (Ns,8)   （若有第1列 Load_case_ID，则取后 8 维）
  - elements: (Ne,4)  （MeshNO 计算 LBO basis 必需；若缺失训练脚本会报友好错误）

本文件提供：
- 生成 splits（base_train.json / support_k5.json / query.json / meta.json）
- K-shot 支持集选择：多级支配危险度 + 均匀采样
- 构建 per-section DataLoader（支持不同 Np）
- 训练集上的全局归一化统计（X: 8D 向量按通道；y: stress 用全局标量 mean/std）

注意：本工具库不写任何模型/训练逻辑；训练脚本会调用这里的函数。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# 0) 通用工具
# =========================================================

def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str | Path) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(_to_jsonable(k)): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# =========================================================
# 1) 读取 per-section .mat
# =========================================================

_SEC_RE = re.compile(r"sec(\d+)")


def list_available_sections(mat_dir: str | Path, expect_range: Tuple[int, int] = (1, 7)) -> List[int]:
    """扫描 mat_dir 下包含 'sec{数字}' 的 .mat 文件，返回可用 sec_id 列表。"""
    mat_dir = Path(mat_dir)
    if not mat_dir.exists():
        raise FileNotFoundError(f"mat_dir not found: {mat_dir}")

    secs: set[int] = set()
    for p in mat_dir.glob("*.mat"):
        m = _SEC_RE.search(p.stem)
        if m:
            try:
                secs.add(int(m.group(1)))
            except Exception:
                pass

    lo, hi = expect_range
    secs = {s for s in secs if lo <= s <= hi}
    return sorted(secs)


def resolve_section_mat(mat_dir: str | Path, sec_id: int) -> Path:
    """给定 sec_id，尽量在 mat_dir 找到对应 .mat。

    支持常见命名：
    - NROM_dataTransfer_sec{sec}.mat
    - NORM_dataTransfer_sec{sec}.mat
    - DeepONet_dataTransfer_sec{sec}.mat
    - 任意包含 'sec{sec}' 的 .mat
    """
    mat_dir = Path(mat_dir)
    candidates = [
        mat_dir / f"NROM_dataTransfer_sec{sec_id}.mat",
        mat_dir / f"NORM_dataTransfer_sec{sec_id}.mat",
        mat_dir / f"DeepONet_dataTransfer_sec{sec_id}.mat",
    ]
    for c in candidates:
        if c.exists():
            return c

    # fallback: glob
    hits = sorted(mat_dir.glob(f"*sec{sec_id}*.mat"))
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        # 如果出现多个，优先选择包含 dataTransfer 的
        hits2 = [h for h in hits if "transfer" in h.stem.lower()]
        return hits2[0] if hits2 else hits[0]

    raise FileNotFoundError(f"Cannot find .mat for sec{sec_id} under: {mat_dir}")


@dataclass
class SectionData:
    sec_id: int
    nodes: np.ndarray            # (Np,3)
    elements: Optional[np.ndarray]  # (Ne,4) 可能缺失
    stress: np.ndarray           # (Ns,Np)
    force8: np.ndarray           # (Ns,8)
    rr8: np.ndarray              # (Ns,8)
    case_ids: np.ndarray         # (Ns,)

    @property
    def Ns(self) -> int:
        return int(self.force8.shape[0])

    @property
    def Np(self) -> int:
        return int(self.stress.shape[1])


def _maybe_transpose_to_Ns_first(arr: np.ndarray, Ns: int) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"expect 2D array, got {arr.shape}")
    if arr.shape[0] == Ns:
        return arr
    if arr.shape[1] == Ns:
        return arr.T
    return arr


def load_section_mat(mat_path: str | Path, force_channels: int = 8) -> SectionData:
    """读取单个截面 .mat，统一输出 stress=(Ns,Np)、force8=(Ns,8)。"""
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"MAT not found: {mat_path}")

    data = sio.loadmat(str(mat_path))

    # nodes
    if "nodes" not in data:
        raise KeyError(f"MAT missing 'nodes': {mat_path}")
    nodes = np.asarray(data["nodes"])  # (Np,3)

    # elements（允许缺失，但训练阶段会要求存在）
    elements = None
    if "elements" in data:
        elements = np.asarray(data["elements"])  # (Ne,4)

    # stress
    if "stress" not in data:
        raise KeyError(f"MAT missing 'stress': {mat_path}")
    stress = np.asarray(data["stress"])  # (Ns,Np) or (Np,Ns)

    # force_data / force
    if "force_data" in data:
        fraw = np.asarray(data["force_data"])  # (Ns,1+8) or (1+8,Ns)
    elif "force" in data:
        fraw = np.asarray(data["force"])  # 可能 (Ns,8) 或 (Ns,1+8)
    else:
        raise KeyError(f"MAT missing 'force_data' or 'force': {mat_path}")

    if fraw.ndim != 2:
        raise ValueError(f"force_data/force must be 2D, got {fraw.shape} in {mat_path}")

    # 尝试保证第0维是 Ns
    # 情况1：force_data 是 (Ns, 1+8)
    # 情况2：force_data 是 (1+8, Ns) => 转置
    if fraw.shape[0] in (force_channels, force_channels + 1) and fraw.shape[1] not in (force_channels, force_channels + 1):
        fraw = fraw.T

    Ns_guess = fraw.shape[0]

    # 拆出 case_id + 8D
    if fraw.shape[1] == force_channels + 1:
        case_ids = fraw[:, 0].astype(np.int64)
        force8 = fraw[:, 1:1 + force_channels]
    elif fraw.shape[1] == force_channels:
        case_ids = np.arange(Ns_guess, dtype=np.int64)
        force8 = fraw[:, :force_channels]
    else:
        raise ValueError(
            f"Unexpected force_data shape {fraw.shape} in {mat_path}. "
            f"Expect (Ns,8) or (Ns,9)."
        )

    # 修正 stress 形状
    if stress.ndim != 2:
        raise ValueError(f"stress must be 2D, got {stress.shape} in {mat_path}")
    stress = _maybe_transpose_to_Ns_first(stress, Ns=int(force8.shape[0]))

    if stress.shape[0] != force8.shape[0]:
        raise ValueError(
            f"Ns mismatch in {mat_path}: force Ns={force8.shape[0]}, stress shape={stress.shape}"
        )

    rr8 = force8.copy()

    # sec_id 从文件名里解析（没有就置 -1）
    m = _SEC_RE.search(mat_path.stem)
    sec_id = int(m.group(1)) if m else -1

    return SectionData(
        sec_id=sec_id,
        nodes=nodes.astype(np.float32),
        elements=elements,
        stress=stress.astype(np.float32),
        force8=force8.astype(np.float32),
        rr8=rr8.astype(np.float32),
        case_ids=case_ids,
    )


def build_section_cache(mat_dir: str | Path, section_ids: List[int], force_channels: int = 8, verbose: bool = True) -> Dict[int, SectionData]:
    cache: Dict[int, SectionData] = {}
    for sid in sorted(section_ids):
        p = resolve_section_mat(mat_dir, sid)
        sd = load_section_mat(p, force_channels=force_channels)
        # 强制使用外部 sid
        sd.sec_id = int(sid)
        cache[int(sid)] = sd
        if verbose:
            print(f"[Load] sec{sid}: mat={p.name} | Ns={sd.Ns} | Np={sd.Np} | elements={'Y' if sd.elements is not None else 'N'}")
    return cache


# =========================================================
# 2) K-shot 选择（多级支配危险度 + 均匀采样）
# =========================================================


def calculate_domination_score(rr8: np.ndarray) -> np.ndarray:
    """多级支配关系的危险度（与 exp2_utils_geofno 对齐）。

    rr8: (Ns,8)

    返回：scores (Ns,)
    """
    rr = np.asarray(rr8)
    if rr.ndim != 2:
        raise ValueError(f"rr8 must be 2D, got {rr.shape}")
    if rr.shape[1] != 8 and rr.shape[0] == 8:
        rr = rr.T
    if rr.shape[1] != 8:
        raise ValueError(f"rr8 must have 8 dims, got {rr.shape}")

    Ns = rr.shape[0]
    dom = np.zeros((Ns, Ns), dtype=np.int8)

    # 各维归一化到 [0,1]（避免尺度影响）
    rr_min = rr.min(axis=0)
    rr_max = rr.max(axis=0)
    denom = np.where(rr_max - rr_min < 1e-12, 1.0, rr_max - rr_min)
    rr_norm = (rr - rr_min) / denom

    for i in range(Ns):
        for j in range(Ns):
            if i == j:
                continue
            raw_i, raw_j = rr[i], rr[j]
            norm_i, norm_j = rr_norm[i], rr_norm[j]

            # Level1: 全维严格支配
            if np.all(norm_i > norm_j):
                dom[i, j] = 1
                continue
            if np.all(norm_i < norm_j):
                dom[i, j] = -1
                continue

            # Level2: 前6维（Fx..Mz 的前6个分量）
            if np.all(norm_i[:6] > norm_j[:6]):
                dom[i, j] = 1
                continue
            if np.all(norm_i[:6] < norm_j[:6]):
                dom[i, j] = -1
                continue

            # Level3: Fr & Mr（第7、8维）
            fr_diff = norm_i[6] - norm_j[6]
            mr_diff = norm_i[7] - norm_j[7]
            if fr_diff > 0 and mr_diff > 0:
                dom[i, j] = 1
                continue
            if fr_diff < 0 and mr_diff < 0:
                dom[i, j] = -1
                continue

            # Level4: fallback
            dom[i, j] = int(np.sign(np.sum(raw_i - raw_j)))

    scores = np.sum(dom == 1, axis=1) - np.sum(dom == -1, axis=1)
    return scores.astype(np.int32)


def select_kshot_support_domination_uniform(rr_target: np.ndarray, k_shot: int = 5, seed: int = 0) -> Tuple[List[int], Dict[int, int], Dict[str, Any]]:
    """在一个截面内部选择 K-shot support（返回 local indices）。

    策略：
      1) domination score 排序
      2) 在排序序列上均匀采样 K 个点（覆盖低危->高危）
    """
    seed_everything(int(seed))

    rr = np.asarray(rr_target)
    if rr.ndim != 2:
        raise ValueError(f"rr_target must be 2D, got {rr.shape}")
    if rr.shape[0] == 8 and rr.shape[1] != 8:
        rr = rr.T
    if rr.shape[1] != 8:
        raise ValueError(f"rr_target must have 8 dims, got {rr.shape}")

    Ns = rr.shape[0]
    if Ns <= k_shot:
        raise ValueError(f"Ns={Ns} <= k_shot={k_shot}")

    scores = calculate_domination_score(rr)

    pairs = list(enumerate(scores.tolist()))  # (local_idx, score)
    pairs_sorted = sorted(pairs, key=lambda x: x[1])  # low -> high

    sorted_idx = [i for i, _ in pairs_sorted]
    sorted_scores = [s for _, s in pairs_sorted]

    points = np.linspace(0, Ns - 1, k_shot, dtype=int).tolist()
    support = [sorted_idx[p] for p in points]

    score_by = {i: int(s) for i, s in pairs}
    meta = {
        "Ns": int(Ns),
        "k_shot": int(k_shot),
        "score_min": int(min(sorted_scores)),
        "score_max": int(max(sorted_scores)),
        "sample_points": points,
        "selected": [{"local_idx": int(i), "score": int(score_by[i])} for i in support],
        "sorted_head": [{"local_idx": int(i), "score": int(s)} for i, s in pairs_sorted[: min(10, Ns)]],
        "sorted_tail": [{"local_idx": int(i), "score": int(s)} for i, s in pairs_sorted[max(0, Ns - 10):]],
    }
    return support, score_by, meta


# =========================================================
# 3) LOFO splits
# =========================================================


def _pairs(sec_id: int, local_indices: List[int]) -> List[Dict[str, int]]:
    return [{"sec": int(sec_id), "idx": int(i)} for i in local_indices]


def group_pairs_by_section(pairs_list: List[Dict[str, int]]) -> Dict[int, List[int]]:
    grouped: Dict[int, List[int]] = {}
    for p in pairs_list:
        grouped.setdefault(int(p["sec"]), []).append(int(p["idx"]))
    for k in grouped:
        grouped[k] = sorted(grouped[k])
    return grouped


def make_lofo_splits(
    mat_dir: str | Path,
    splits_dir: str | Path,
    section_ids: Optional[List[int]] = None,
    k_shot: int = 5,
    seed: int = 0,
    overwrite: bool = False,
    expect_range: Tuple[int, int] = (1, 7),
) -> List[int]:
    """生成 LOFO splits，并落盘：

    splits_dir/
      fold_sec1/
        base_train.json
        support_k5.json
        query.json
        meta.json
      fold_sec2/...

    返回：section_ids（排序后）
    """
    splits_dir = Path(splits_dir)
    ensure_dir(splits_dir)

    if section_ids is None:
        section_ids = list_available_sections(mat_dir, expect_range=expect_range)
    section_ids = sorted(section_ids)

    # 为了生成 splits，只需要 Ns/rr8，因此只加载必要字段
    for target_sec in section_ids:
        fold_dir = splits_dir / f"fold_sec{int(target_sec)}"
        if fold_dir.exists() and (not overwrite):
            continue
        ensure_dir(fold_dir)

        target_path = resolve_section_mat(mat_dir, target_sec)
        target_sd = load_section_mat(target_path)
        rr_target = target_sd.rr8
        Ns_target = rr_target.shape[0]

        support_local, score_by_local, support_meta = select_kshot_support_domination_uniform(
            rr_target, k_shot=int(k_shot), seed=int(seed)
        )
        support_set = set(support_local)
        query_local = [i for i in range(Ns_target) if i not in support_set]

        # base-train：其余 6 个截面全样本
        base_pairs: List[Dict[str, int]] = []
        for sid in section_ids:
            if sid == target_sec:
                continue
            sd = load_section_mat(resolve_section_mat(mat_dir, sid))
            base_pairs.extend(_pairs(sid, list(range(sd.Ns))))

        support_pairs = _pairs(target_sec, support_local)
        query_pairs = _pairs(target_sec, query_local)

        save_json(base_pairs, fold_dir / "base_train.json")
        save_json(support_pairs, fold_dir / "support_k5.json")
        save_json(query_pairs, fold_dir / "query.json")

        meta = {
            "target_sec_id": int(target_sec),
            "section_ids": [int(s) for s in section_ids],
            "seed": int(seed),
            "k_shot": int(k_shot),
            "Ns_target": int(Ns_target),
            "num_base_train": int(len(base_pairs)),
            "num_support": int(len(support_pairs)),
            "num_query": int(len(query_pairs)),
            "support_meta": support_meta,
            "support_cases": [int(target_sd.case_ids[i]) for i in support_local],
            "query_cases_head": [int(target_sd.case_ids[i]) for i in query_local[: min(10, len(query_local))]],
        }
        save_json(meta, fold_dir / "meta.json")

        print(
            f"[Splits] fold_sec{target_sec} | base={len(base_pairs)} | "
            f"support={len(support_pairs)} | query={len(query_pairs)} | saved={fold_dir}"
        )

    return section_ids


def load_fold_splits(splits_dir: str | Path, target_sec_id: int) -> Tuple[List[Dict[str, int]], List[Dict[str, int]], List[Dict[str, int]], Dict[str, Any]]:
    fold_dir = Path(splits_dir) / f"fold_sec{int(target_sec_id)}"
    base = load_json(fold_dir / "base_train.json")
    support = load_json(fold_dir / "support_k5.json")
    query = load_json(fold_dir / "query.json")
    meta = load_json(fold_dir / "meta.json")
    return base, support, query, meta


# =========================================================
# 4) 归一化统计 + DataLoader
# =========================================================


def compute_global_norm_stats(sec_cache: Dict[int, SectionData], pairs_list: List[Dict[str, int]]) -> Dict[str, Any]:
    """在训练集 pairs 上统计：

    - X: 8D force 向量按通道 mean/std
    - y: stress 使用全局标量 mean/std（因为各截面 Np 不同，不便逐点统计）

    返回：dict 包含 x_mean/x_std/y_mean/y_std
    """
    grouped = group_pairs_by_section(pairs_list)

    # X stats
    sum_x = np.zeros((8,), dtype=np.float64)
    sum_x2 = np.zeros((8,), dtype=np.float64)
    cnt_x = 0

    # y stats
    sum_y = 0.0
    sum_y2 = 0.0
    cnt_y = 0

    for sid, idxs in grouped.items():
        sd = sec_cache[int(sid)]
        X = sd.force8[idxs]  # (n,8)
        sum_x += X.sum(axis=0)
        sum_x2 += (X ** 2).sum(axis=0)
        cnt_x += int(X.shape[0])

        Y = sd.stress[idxs]  # (n,Np)
        sum_y += float(Y.sum())
        sum_y2 += float((Y ** 2).sum())
        cnt_y += int(Y.size)

    if cnt_x <= 1 or cnt_y <= 1:
        raise ValueError(f"Too few samples to compute stats: cnt_x={cnt_x}, cnt_y={cnt_y}")

    x_mean = (sum_x / cnt_x).astype(np.float32)
    x_var = (sum_x2 / cnt_x) - (x_mean.astype(np.float64) ** 2)
    x_std = np.sqrt(np.maximum(x_var, 1e-12)).astype(np.float32)

    y_mean = float(sum_y / cnt_y)
    y_var = float(sum_y2 / cnt_y - y_mean ** 2)
    y_std = float(np.sqrt(max(y_var, 1e-12)))

    return {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "cnt_x": int(cnt_x),
        "cnt_y": int(cnt_y),
    }


def encode_x(x: torch.Tensor, x_mean: torch.Tensor, x_std: torch.Tensor) -> torch.Tensor:
    return (x - x_mean) / x_std


def encode_y(y: torch.Tensor, y_mean: float, y_std: float) -> torch.Tensor:
    return (y - y_mean) / y_std


def decode_y(y_norm: torch.Tensor, y_mean: float, y_std: float) -> torch.Tensor:
    return y_norm * y_std + y_mean


def save_norm_stats(stats: Dict[str, Any], out_dir: str | Path) -> None:
    """保存归一化统计到 out_dir/Norm/ 下，格式与其它 baseline 保持一致。"""
    out_dir = Path(out_dir)
    norm_dir = out_dir / "Norm"
    ensure_dir(norm_dir)

    torch.save({"mean": torch.tensor(stats["x_mean"], dtype=torch.float32), "std": torch.tensor(stats["x_std"], dtype=torch.float32)}, norm_dir / "norm_force.pt")
    torch.save({"mean": float(stats["y_mean"]), "std": float(stats["y_std"])}, norm_dir / "norm_stress.pt")


def load_norm_stats(out_dir: str | Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    px = torch.load(out_dir / "Norm" / "norm_force.pt", map_location="cpu")
    py = torch.load(out_dir / "Norm" / "norm_stress.pt", map_location="cpu")
    return {
        "x_mean": px["mean"].float(),
        "x_std": px["std"].float(),
        "y_mean": float(py["mean"]),
        "y_std": float(py["std"]),
    }


def build_section_loaders(
    sec_cache: Dict[int, SectionData],
    pairs_list: List[Dict[str, int]],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    stats: Dict[str, Any],
    drop_last: bool = False,
) -> Dict[int, DataLoader]:
    """按截面构建 DataLoader。

    返回：{sec_id: DataLoader}

    DataLoader 输出：
      xb: (B,8)
      yb: (B,Np,1)
    """
    grouped = group_pairs_by_section(pairs_list)

    x_mean = torch.tensor(stats["x_mean"], dtype=torch.float32)
    x_std = torch.tensor(stats["x_std"], dtype=torch.float32)
    y_mean = float(stats["y_mean"])
    y_std = float(stats["y_std"])

    loaders: Dict[int, DataLoader] = {}

    for sid, idxs in grouped.items():
        sd = sec_cache[int(sid)]
        X = torch.tensor(sd.force8[idxs], dtype=torch.float32)              # (n,8)
        Y = torch.tensor(sd.stress[idxs], dtype=torch.float32).unsqueeze(-1)  # (n,Np,1)

        Xn = encode_x(X, x_mean, x_std)
        Yn = encode_y(Y, y_mean, y_std)

        ds = TensorDataset(Xn, Yn)
        dl = DataLoader(
            ds,
            batch_size=int(batch_size),
            shuffle=bool(shuffle),
            num_workers=int(num_workers),
            drop_last=bool(drop_last),
        )
        loaders[int(sid)] = dl

    return loaders
