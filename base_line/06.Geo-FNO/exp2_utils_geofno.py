# -*- coding: utf-8 -*-
"""exp2_utils_geofno.py

实验 2 / M3：跨几何 LOFO-Kshot（K=5）—— Geo-FNO Baseline 工具库。

Geo-FNO 的数据转换（convert_csv_to_geofno.py）输出：
  processed/sec{sid}/
    XY_sec{sid}.npy      (Np,2,Ns) 或 (2,Np,Ns)
    Sigma_sec{sid}.npy   (Np,Ns)
    rr_sec{sid}.npy      (8,Ns)  -> [Fx,Fy,Fz,Mx,My,Mz,Fr,Mr]
    XYZ_sec{sid}.npy     (Np,3)
    meta_sec{sid}.json

本实验的关键约束：不同截面的节点数量 Np 不同，训练/评估必须按 section 分 DataLoader。

你们的 K-shot 适配定义：
- K-shot support 样本直接加入训练集 joint-training（不是先训练 base 再微调）。

本文件提供：
- 数据读取：load_section()
- LOFO splits：make_lofo_splits()
- K-shot 选择（多级支配危险度 + 均匀采样）：select_kshot_support_domination_uniform()
- 归一化统计：compute_norm_stats_from_pairs()
- 训练/评估 DataLoader 构建：build_section_loaders() / build_single_loader()

尽量对齐 DeepONet baseline 的脚本风格（CONFIG dict + 清晰落盘）。
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# 0) 通用小工具
# =========================================================

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(obj: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_available_sections(processed_root: str, preferred: Optional[List[int]] = None) -> List[int]:
    """扫描 processed_root 下存在的 secX 目录。"""
    if preferred is None:
        preferred = list(range(1, 8))
    out: List[int] = []
    for sid in preferred:
        sec_dir = os.path.join(processed_root, f"sec{sid}")
        if os.path.isdir(sec_dir):
            out.append(sid)
    # fallback: 自动枚举
    if not out:
        for name in os.listdir(processed_root):
            if name.startswith("sec"):
                try:
                    out.append(int(name[3:]))
                except Exception:
                    pass
    return sorted(list(set(out)))


# =========================================================
# 1) 数据读取
# =========================================================

def load_section(processed_root: str, section_id: int, device: str = "cpu") -> Dict[str, Any]:
    """读取一个截面，并返回统一格式。

    Returns dict keys:
      rr      : torch.FloatTensor (Ns,8)
      sigma   : torch.FloatTensor (Ns,Np,1)  物理量（未归一化）
      mesh_uv : torch.FloatTensor (Ns,Np,2)  uv_norm
      nodes   : np.ndarray (Np,3)            xyz
      meta    : dict
      cases   : List[str]
    """
    sec_dir = os.path.join(processed_root, f"sec{section_id}")
    xy_path = os.path.join(sec_dir, f"XY_sec{section_id}.npy")
    sg_path = os.path.join(sec_dir, f"Sigma_sec{section_id}.npy")
    rr_path = os.path.join(sec_dir, f"rr_sec{section_id}.npy")
    xyz_path = os.path.join(sec_dir, f"XYZ_sec{section_id}.npy")
    meta_path = os.path.join(sec_dir, f"meta_sec{section_id}.json")

    for p in [xy_path, sg_path, rr_path, meta_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"[GeoFNO] missing file: {p}")

    XY = np.load(xy_path)          # (Np,2,Ns) 或 (2,Np,Ns)
    Sigma = np.load(sg_path)       # (Np,Ns)
    rr = np.load(rr_path)          # (8,Ns)
    meta = load_json(meta_path)
    cases = [str(c) for c in meta.get("cases", [str(i) for i in range(rr.shape[1])])]

    # rr -> (Ns,8)
    rr_t = torch.tensor(rr, dtype=torch.float32, device=device).permute(1, 0).contiguous()

    # sigma -> (Ns,Np,1)
    sigma_t = torch.tensor(Sigma, dtype=torch.float32, device=device).permute(1, 0).unsqueeze(-1).contiguous()

    # mesh uv_norm -> (Ns,Np,2)
    if XY.ndim != 3:
        raise ValueError(f"XY must be 3D, got {XY.shape}")
    if XY.shape[0] == 2:
        mesh_t = torch.tensor(XY, dtype=torch.float32, device=device).permute(2, 1, 0).contiguous()
    elif XY.shape[1] == 2:
        mesh_t = torch.tensor(XY, dtype=torch.float32, device=device).permute(2, 0, 1).contiguous()
    else:
        raise ValueError(f"Unrecognized XY shape {XY.shape}, expected (2,Np,Ns) or (Np,2,Ns)")

    nodes = None
    if os.path.exists(xyz_path):
        nodes = np.load(xyz_path)

    return {
        "rr": rr_t,
        "sigma": sigma_t,
        "mesh_uv": mesh_t,
        "nodes": nodes,
        "meta": meta,
        "cases": cases,
        "section_id": int(section_id),
    }


# =========================================================
# 2) K-shot 选择：多级支配危险度 + 均匀采样
# =========================================================

def calculate_domination_score(force_vectors_8d: np.ndarray) -> np.ndarray:
    """四级支配关系危险度打分（分数越大越危险）。

    复刻你们 Ours exp2_utils 的逻辑：Level1(raw) -> Level2(normalized) -> Level3(Fr/Mr) -> Level4(sum).

    输入：force_vectors_8d (N,8)
    输出：scores (N,) int
    """
    X = np.asarray(force_vectors_8d, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 8:
        raise ValueError(f"force_vectors_8d must be (N,8), got {X.shape}")

    # 取绝对值作为量级（更符合"危险度"语义；Fr/Mr 本身通常为正）
    X = np.abs(X)

    n = X.shape[0]
    mean = np.mean(X, axis=0) + 1e-8
    Xn = X / mean

    dom = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            raw_i, raw_j = X[i], X[j]
            norm_i, norm_j = Xn[i], Xn[j]

            # Level1
            if np.all(raw_i > raw_j):
                dom[i, j] = 1
                continue
            if np.all(raw_i < raw_j):
                dom[i, j] = -1
                continue

            # Level2
            if np.all(norm_i > norm_j):
                dom[i, j] = 1
                continue
            if np.all(norm_i < norm_j):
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


def select_kshot_support_domination_uniform(
    rr_target: np.ndarray,
    k_shot: int = 5,
    seed: int = 0,
) -> Tuple[List[int], Dict[int, int], Dict[str, Any]]:
    """在一个截面内部选择 K-shot support（返回 local indices）。

    rr_target: (Ns,8) 或 (8,Ns)

    策略：
      1) domination score 排序
      2) 在排序序列上均匀采样 K 个点（覆盖低危->高危）

    Returns:
      support_local_idx: List[int]
      score_by_local   : Dict[local_idx -> score]
      meta             : 选择过程摘要（写入 split meta）
    """
    seed_everything(seed)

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

    scores = calculate_domination_score(rr)  # (Ns,)

    pairs = list(enumerate(scores.tolist()))  # (local_idx, score)
    pairs_sorted = sorted(pairs, key=lambda x: x[1])  # low -> high

    sorted_idx = [i for i, _ in pairs_sorted]
    sorted_scores = [s for _, s in pairs_sorted]

    points = np.linspace(0, Ns - 1, k_shot, dtype=int).tolist()
    support = [sorted_idx[p] for p in points]
    support_set = set(support)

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
        "support_hash": hash(tuple(sorted(list(support_set)))),
    }
    return support, score_by, meta


# =========================================================
# 3) LOFO splits（按截面留一折）
# =========================================================

def _pairs(sec_id: int, local_indices: List[int]) -> List[Dict[str, int]]:
    return [{"sec": int(sec_id), "idx": int(i)} for i in local_indices]


def group_pairs_by_section(pairs_list: List[Dict[str, int]]) -> Dict[int, List[int]]:
    grouped: Dict[int, List[int]] = {}
    for p in pairs_list:
        grouped.setdefault(int(p["sec"]), []).append(int(p["idx"]))
    # 保证顺序稳定
    for k in grouped:
        grouped[k] = sorted(grouped[k])
    return grouped


def make_lofo_splits(
    processed_root: str,
    splits_dir: str,
    section_ids: Optional[List[int]] = None,
    k_shot: int = 5,
    seed: int = 0,
    overwrite: bool = False,
) -> List[int]:
    """生成 LOFO 7折 splits。

    保存结构：
      splits_dir/
        fold_sec1/
          base_train.json
          support_k5.json
          query.json
          meta.json
        fold_sec2/...

    Returns: section_ids（排序后）
    """
    if section_ids is None:
        section_ids = list_available_sections(processed_root)
    section_ids = sorted(section_ids)

    ensure_dir(splits_dir)

    for target_sec in section_ids:
        fold_dir = os.path.join(splits_dir, f"fold_sec{int(target_sec)}")
        if os.path.exists(fold_dir) and (not overwrite):
            continue
        ensure_dir(fold_dir)

        # 读取目标截面的 rr 用于 K-shot 选择
        target_data = load_section(processed_root, target_sec, device="cpu")
        rr_target = target_data["rr"].cpu().numpy()  # (Ns,8)
        cases_target = target_data["cases"]
        Ns_target = rr_target.shape[0]

        support_local, score_by_local, support_meta = select_kshot_support_domination_uniform(
            rr_target, k_shot=k_shot, seed=seed
        )
        support_set = set(support_local)
        query_local = [i for i in range(Ns_target) if i not in support_set]

        # base-train：其余 6 个截面全样本
        base_pairs: List[Dict[str, int]] = []
        for sid in section_ids:
            if sid == target_sec:
                continue
            sec_data = load_section(processed_root, sid, device="cpu")
            Ns = int(sec_data["rr"].shape[0])
            base_pairs.extend(_pairs(sid, list(range(Ns))))

        support_pairs = _pairs(target_sec, support_local)
        query_pairs = _pairs(target_sec, query_local)

        save_json(base_pairs, os.path.join(fold_dir, "base_train.json"))
        save_json(support_pairs, os.path.join(fold_dir, "support_k5.json"))
        save_json(query_pairs, os.path.join(fold_dir, "query.json"))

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
            # 方便人工 sanity check：保存 support/query 的 case 名
            "support_cases": [cases_target[i] for i in support_local],
            "query_cases_head": [cases_target[i] for i in query_local[: min(10, len(query_local))]],
        }
        save_json(meta, os.path.join(fold_dir, "meta.json"))

        print(
            f"[Splits] fold_sec{target_sec} | base={len(base_pairs)} | "
            f"support={len(support_pairs)} | query={len(query_pairs)} | saved={fold_dir}"
        )

    return section_ids


def load_fold_splits(splits_dir: str, target_sec_id: int) -> Tuple[List[Dict[str, int]], List[Dict[str, int]], List[Dict[str, int]], Dict[str, Any]]:
    fold_dir = os.path.join(splits_dir, f"fold_sec{int(target_sec_id)}")
    base = load_json(os.path.join(fold_dir, "base_train.json"))
    support = load_json(os.path.join(fold_dir, "support_k5.json"))
    query = load_json(os.path.join(fold_dir, "query.json"))
    meta = load_json(os.path.join(fold_dir, "meta.json"))
    return base, support, query, meta


# =========================================================
# 4) 归一化统计（基于训练样本）
# =========================================================

def compute_norm_stats_from_pairs(
    sec_cache: Dict[int, Dict[str, Any]],
    train_pairs: List[Dict[str, int]],
    out_dir: str,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """基于 train_pairs 统计 rr_mean/std 与 sigma_mean/std，并落盘 rr_norm.pt / sigma_norm.pt。

    - rr_mean/std: (1,8)
    - sigma_mean/std: 标量 tensor
    """
    ensure_dir(out_dir)

    grouped = group_pairs_by_section(train_pairs)

    # rr: 向量统计
    rr_sum = torch.zeros(8, dtype=torch.float64)
    rr_sumsq = torch.zeros(8, dtype=torch.float64)
    rr_count = 0

    # sigma: 标量统计（所有点+样本）
    sig_sum = torch.tensor(0.0, dtype=torch.float64)
    sig_sumsq = torch.tensor(0.0, dtype=torch.float64)
    sig_count = 0

    for sec_id, idxs in grouped.items():
        if sec_id not in sec_cache:
            raise KeyError(f"sec_cache missing sec{sec_id}")
        rr = sec_cache[sec_id]["rr"].detach().cpu()          # (Ns,8)
        sigma = sec_cache[sec_id]["sigma"].detach().cpu()    # (Ns,Np,1)

        tidx = torch.tensor(idxs, dtype=torch.long)
        rr_sel = rr[tidx].double()  # (N,8)
        rr_sum += rr_sel.sum(dim=0)
        rr_sumsq += (rr_sel ** 2).sum(dim=0)
        rr_count += int(rr_sel.shape[0])

        sig_sel = sigma[tidx].double()  # (N,Np,1)
        sig_sum += sig_sel.sum()
        sig_sumsq += (sig_sel ** 2).sum()
        sig_count += int(sig_sel.numel())

    if rr_count <= 1 or sig_count <= 1:
        raise RuntimeError(f"Not enough samples to compute stats: rr_count={rr_count}, sig_count={sig_count}")

    rr_mean = (rr_sum / rr_count).float().view(1, 8)
    rr_var = (rr_sumsq / rr_count).float() - rr_mean.view(-1) ** 2
    rr_var = torch.clamp(rr_var, min=0.0)
    rr_std = torch.sqrt(rr_var + eps).view(1, 8)

    sig_mean = (sig_sum / sig_count).float()
    sig_var = (sig_sumsq / sig_count).float() - sig_mean ** 2
    sig_var = torch.clamp(sig_var, min=0.0)
    sig_std = torch.sqrt(sig_var + eps)

    torch.save({"rr_mean": rr_mean, "rr_std": rr_std}, os.path.join(out_dir, "rr_norm.pt"))
    torch.save({"sigma_mean": sig_mean, "sigma_std": sig_std}, os.path.join(out_dir, "sigma_norm.pt"))

    return rr_mean, rr_std, sig_mean, sig_std


def apply_norm(
    rr: torch.Tensor,
    sigma: torch.Tensor,
    rr_mean: torch.Tensor,
    rr_std: torch.Tensor,
    sigma_mean: torch.Tensor,
    sigma_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对 rr 与 sigma 做归一化（shape 不变）。"""
    rr_n = (rr - rr_mean.to(rr.device)) / rr_std.to(rr.device)
    sigma_n = (sigma - sigma_mean.to(sigma.device)) / sigma_std.to(sigma.device)
    return rr_n, sigma_n


# =========================================================
# 5) DataLoader 构建（按 section）
# =========================================================

def build_section_loaders(
    sec_cache: Dict[int, Dict[str, Any]],
    pairs_list: List[Dict[str, int]],
    rr_mean: torch.Tensor,
    rr_std: torch.Tensor,
    sigma_mean: torch.Tensor,
    sigma_std: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    device: str = "cpu",
) -> Dict[int, DataLoader]:
    """按 section 构建多个 DataLoader（返回 dict: sec_id -> loader）。"""
    grouped = group_pairs_by_section(pairs_list)
    loaders: Dict[int, DataLoader] = {}

    for sec_id, idxs in grouped.items():
        data = sec_cache[sec_id]
        rr = data["rr"].to(device)
        sigma = data["sigma"].to(device)
        mesh = data["mesh_uv"].to(device)

        rr_n, sigma_n = apply_norm(rr, sigma, rr_mean, rr_std, sigma_mean, sigma_std)

        tidx = torch.tensor(idxs, dtype=torch.long, device=device)
        ds = TensorDataset(rr_n[tidx], sigma_n[tidx], mesh[tidx])
        loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
        loaders[int(sec_id)] = loader

    return loaders


def build_single_loader(
    sec_cache: Dict[int, Dict[str, Any]],
    pairs_list: List[Dict[str, int]],
    rr_mean: torch.Tensor,
    rr_std: torch.Tensor,
    sigma_mean: torch.Tensor,
    sigma_std: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    device: str = "cpu",
) -> DataLoader:
    """把 pairs_list 视为同一截面的子集时的快捷 loader（强制要求只包含一个 sec）。"""
    grouped = group_pairs_by_section(pairs_list)
    if len(grouped) != 1:
        raise ValueError(f"build_single_loader expects exactly 1 section, got {list(grouped.keys())}")
    sec_id = list(grouped.keys())[0]
    idxs = grouped[sec_id]
    data = sec_cache[sec_id]

    rr = data["rr"].to(device)
    sigma = data["sigma"].to(device)
    mesh = data["mesh_uv"].to(device)

    rr_n, sigma_n = apply_norm(rr, sigma, rr_mean, rr_std, sigma_mean, sigma_std)

    tidx = torch.tensor(idxs, dtype=torch.long, device=device)
    ds = TensorDataset(rr_n[tidx], sigma_n[tidx], mesh[tidx])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
