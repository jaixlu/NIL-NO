#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10_train_joint_nrom.py

实验2 (M3) 跨几何 LOFO-Kshot(K=5) —— NROM/MeshNO baseline 训练脚本

你当前的约束/偏好：
- 不使用 argparse；用脚本顶部 CONFIG 字典手动改路径与参数。
- K-shot 适配=把 K=5 support 样本并入训练集联合训练（joint-training），不是微调。

训练逻辑：
- 对每个 fold_sec{t}：
  - K=0: 用其余 6 个截面所有样本训练（base_train）
  - K=5: base_train + target 截面选出的 5 个 support
- 每个截面节点数 Np 不同：
  - 每个截面单独 DataLoader
  - 训练时随机选择一个截面 batch（k5 时会以一定概率采样 support batch，并可对其 loss 加权）
- 预算控制：默认每个 epoch 的 step 数由 base_train 的 batch 总数决定（k0 与 k5 一致）

依赖：
- utilsLNO.py 里的 MeshNO
- utilities3.py 里的 LpLoss
- lapy (Solver, TetMesh) 用于计算 LBO basis

"""

from __future__ import annotations

import os
import sys
import time
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn.functional as F

# -------------------------------------------------
# 让脚本无论从哪里运行都能 import 到项目根目录
# -------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_THIS_DIR)
if _PROJ_DIR not in sys.path:
    sys.path.insert(0, _PROJ_DIR)
_MODELS_DIR = os.path.join(_PROJ_DIR, "models")
if os.path.isdir(_MODELS_DIR) and _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

from exp2_utils_nrom import (
    SectionData,
    build_section_cache,
    compute_global_norm_stats,
    build_section_loaders,
    ensure_dir,
    list_available_sections,
    save_json,
    save_norm_stats,
    seed_everything,
)

from exp3_utils_nrom import (
    make_m4_splits,
    load_fold_splits_m4,
)

# -------------------------------------------------
# NROM / MeshNO 依赖（兼容两种 import 路径）
# -------------------------------------------------
try:
    from core.utilsLNO import MeshNO  # type: ignore
except Exception:
    from utilsLNO import MeshNO  # type: ignore

try:
    from core.utilities3 import LpLoss  # type: ignore
except Exception:
    from utilities3 import LpLoss  # type: ignore

# LBO basis 用 lapy
from lapy import Solver, TetMesh


# =========================================================
# 配置（手动在这里改）
# =========================================================

CONFIG: Dict[str, Any] = {
    # -------- 数据（per-section .mat） --------
    # 目录内应存在形如：NROM_dataTransfer_sec1.mat ... sec7.mat
    "mat_dir": "../Data/05.NORM",

    # -------- 输出（runs） --------
    # 建议给 NROM 单独一个 runs 根目录
    "run_dir": "../results/05.NORM",  # None 则自动创建 runs/nrom_exp3_<timestamp>

    # -------- LOFO / Kshot --------
    "k_shot": 5,
    "seed": 2024,
    "section_ids": None,  # None 则自动扫描 1..7
    "overwrite_splits": False,
    "ood_ratio": 0.2,      # High=Top ood_ratio，ID=Low+Mid（support 从 ID pool 选）

    # -------- 训练超参 --------
    "epochs": 150,
    "batch_size": 64,
    "learning_rate": 1e-5,
    "weight_decay": 1e-4,
    "scheduler_step": 10,
    "scheduler_gamma": 0.8,
    "early_stop_patience": 80,  # <=0 关闭

    # -------- 验证集划分（重要：不能用 target query 做验证） --------
    # 像 DeepONet 一样：从 base_train 中划分出 base_val，用它做模型选择/早停。
    "val_ratio": 0.1,           # 每个 base 截面划出的验证比例
    "val_min_per_section": 20,  # 每个 base 截面最少验证样本数（避免太小不稳定）


    # -------- 预算 / 适配策略（目的3：固定预算） --------
    # steps_per_epoch=None：自动 = base_train 所有截面 batch 数之和
    "steps_per_epoch": None,
    # k5 训练时抽到 support batch 的概率（预算仍固定为 steps_per_epoch）
    "support_prob": 0.25,
    # support batch 的 loss 权重（>1 则更重视 support）
    "kshot_weight": 3.0,

    # -------- 模型超参（MeshNO） --------
    "modes": 64,
    "width": 64,
    "lbo_k": 128,
    "cache_basis": True,

    # -------- 运行开关 --------
    "train_k0": False,
    "train_k5": True,

    # -------- 设备 --------
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 0,
}


# =========================================================
# Basis 计算（从 exp1 训练脚本抽出的最小集合）
# =========================================================

def _fix_elements(elements: np.ndarray) -> np.ndarray:
    e = np.asarray(elements).astype(np.int64)
    if e.min() == 1:
        e = e - 1
    return e


def build_sin_dlo_basis(n: int, modes: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """1D Dirichlet Laplacian 的解析正交正弦基（避免大规模特征分解）"""
    j = torch.arange(1, n + 1, device=device, dtype=torch.float32).unsqueeze(1)  # (n,1)
    k = torch.arange(1, modes + 1, device=device, dtype=torch.float32).unsqueeze(0)  # (1,modes)
    E = torch.sqrt(torch.tensor(2.0 / (n + 1), device=device)) * torch.sin(np.pi * j * k / (n + 1))
    E_inv = E.transpose(0, 1).contiguous()
    return E, E_inv


def compute_lbo_basis(
    nodes: np.ndarray,
    elements: np.ndarray,
    lbo_k: int,
    modes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """用 lapy 在四面体网格上计算 LBO eigenvectors，并构造 pseudo-inverse"""
    nodes64 = np.asarray(nodes, dtype=np.float64)
    elems = _fix_elements(elements)

    mesh = TetMesh(nodes64, elems)
    fem = Solver(mesh)

    ret = fem.eigs(k=int(lbo_k))
    if isinstance(ret, (tuple, list)) and len(ret) == 2:
        _, eigvecs = ret
    else:
        eigvecs = ret
    eigvecs = np.asarray(eigvecs, dtype=np.float32)
    if eigvecs.ndim != 2 or eigvecs.shape[0] != nodes64.shape[0]:
        raise RuntimeError(f"Unexpected eigvecs shape: {eigvecs.shape}")

    LBO = torch.tensor(eigvecs[:, : int(modes)], dtype=torch.float32, device=device)  # (Np,modes)

    MtM = LBO.transpose(0, 1) @ LBO
    INV = torch.linalg.solve(MtM, LBO.transpose(0, 1))  # (modes,Np)
    return LBO, INV


def set_meshno_basis(
    model: MeshNO,
    LBO_MATRIX: torch.Tensor,
    LBO_INVERSE: torch.Tensor,
    E: torch.Tensor,
    E_inverse: torch.Tensor,
) -> None:
    """把某个截面的 basis 注入到 MeshNO（最小侵入式：直接替换属性）"""
    model.LBO_MATRIX = LBO_MATRIX
    model.LBO_INVERSE = LBO_INVERSE
    model.LBO1D_MATRIX = E
    model.LBO1D_INVERSE = E_inverse
    model.nodes = int(LBO_MATRIX.shape[0])

    # conv1 用 basis 做矩阵乘法
    if hasattr(model, "conv1") and hasattr(model.conv1, "basis"):
        model.conv1.basis = LBO_MATRIX

    # conv2/3 持有 LBO 矩阵
    for name in ["conv2", "conv3"]:
        if hasattr(model, name):
            conv = getattr(model, name)
            if hasattr(conv, "LBO_MATRIX"):
                conv.LBO_MATRIX = LBO_MATRIX
            if hasattr(conv, "LBO_INVERSE"):
                conv.LBO_INVERSE = LBO_INVERSE


# =========================================================
# 训练
# =========================================================

def _now_tag() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _pick_weighted(keys: List[int], weights: List[float]) -> int:
    """按 weights 抽样一个 key"""
    r = random.random() * sum(weights)
    acc = 0.0
    for k, w in zip(keys, weights):
        acc += w
        if r <= acc:
            return k
    return keys[-1]


def get_or_compute_basis(
    sec: SectionData,
    sid: int,
    basis_dir: Path,
    lbo_k: int,
    modes: int,
    device: torch.device,
    cache_basis: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """为指定截面获取/计算 basis（并缓存到磁盘）"""
    if sec.elements is None:
        raise RuntimeError(
            f"[NROM] sec{sid} 的 .mat 缺少 elements，无法计算 LBO basis。\n"
            f"请在数据转换脚本中把 elements(Ne,4) 一并保存进每个 sec 的 .mat。"
        )

    Np = int(sec.stress.shape[1])
    basis_dir.mkdir(parents=True, exist_ok=True)
    basis_file = basis_dir / f"sec{sid}_lbo{int(lbo_k)}_modes{int(modes)}_Np{Np}.pt"

    if cache_basis and basis_file.exists():
        payload = torch.load(str(basis_file), map_location="cpu")
        LBO = payload["LBO_MATRIX"].to(device)
        INV = payload["LBO_INVERSE"].to(device)
        # 1D basis 可以重新算（很快），也可从文件里读
        E = payload.get("E", None)
        Einv = payload.get("E_inverse", None)
        if E is None or Einv is None:
            E, Einv = build_sin_dlo_basis(n=Np, modes=int(modes), device=device)
        else:
            E = E.to(device)
            Einv = Einv.to(device)
        return LBO, INV, E, Einv

    t0 = time.time()
    LBO, INV = compute_lbo_basis(
        nodes=sec.nodes,
        elements=sec.elements,
        lbo_k=int(lbo_k),
        modes=int(modes),
        device=device,
    )
    E, Einv = build_sin_dlo_basis(n=Np, modes=int(modes), device=device)
    dt = time.time() - t0
    print(f"[Basis] sec{sid}: computed in {dt:.2f}s | Np={Np} modes={modes}")

    if cache_basis:
        torch.save(
            {
                "LBO_MATRIX": LBO.detach().cpu(),
                "LBO_INVERSE": INV.detach().cpu(),
                "E": E.detach().cpu(),
                "E_inverse": Einv.detach().cpu(),
                "nodes": torch.tensor(sec.nodes, dtype=torch.float32),
            },
            str(basis_file),
        )
        print(f"[Basis] sec{sid}: saved -> {basis_file}")

    return LBO, INV, E, Einv


def train_one_setting(
    *,
    run_dir: Path,
    target_sec: int,
    setting: str,
    sec_cache: Dict[int, SectionData],
    base_pairs: List[Dict[str, int]],
    support_pairs: List[Dict[str, int]],
    query_id_pairs: List[Dict[str, int]],
    query_high_pairs: List[Dict[str, int]],
    cfg: Dict[str, Any],
) -> None:
    """训练一个 setting（k0 或 k5）

    ⚠️ 重要（按你提出的实验规范修正）：
    - query_id / query_high **只用于最终测试**，不能用于模型选择、早停、学习率调度等。
    - 本脚本采用与 DeepONet 一致的做法：
      从 base_train 中划分 base_val，用 base_val 做验证来选择 best checkpoint。
    """

    device = torch.device(cfg["device"])
    seed_everything(int(cfg["seed"]))

    fold_dir = run_dir / f"fold_sec{int(target_sec)}" / setting
    ckpt_dir = fold_dir / "Checkpoints"
    logs_dir = fold_dir / "Logs"
    basis_dir = fold_dir / "Basis"
    # 这里不直接使用 norm_dir 作为 save_norm_stats 的入参，避免出现 Norm/Norm
    for d in [ckpt_dir, logs_dir, basis_dir]:
        ensure_dir(d)
    ensure_dir(fold_dir / "Norm")

    # -------------------------------------------------
    # 1) 从 base_pairs 划分 base_train / base_val
    #    - 只对 base 截面做划分（target 截面不会出现在 base_pairs）
    #    - 按截面内随机划分，保证每个截面都有验证样本
    # -------------------------------------------------
    def _split_base_train_val(pairs_list: List[Dict[str, int]]) -> Tuple[List[Dict[str, int]], List[Dict[str, int]]]:
        # 分组：sec -> [idx,...]
        grouped: Dict[int, List[int]] = {}
        for p in pairs_list:
            grouped.setdefault(int(p["sec"]), []).append(int(p["idx"]))

        base_train: List[Dict[str, int]] = []
        base_val: List[Dict[str, int]] = []

        # DeepONet baseline 的做法：
        # rng 只依赖 (seed + 17 * target_sec)，然后对每个 base 截面依次 shuffle
        val_ratio = float(cfg.get("val_ratio", 0.1))
        rng = np.random.RandomState(int(cfg["seed"]) + 17 * int(target_sec))

        for sid in sorted(grouped.keys()):
            idxs = list(sorted(set(grouped[sid])))
            n = len(idxs)
            if n <= 1:
                # 样本太少：全部进训练
                base_train += [{"sec": int(sid), "idx": int(i)} for i in idxs]
                continue

            perm = np.array(idxs, dtype=np.int64)
            rng.shuffle(perm)

            # DeepONet: n_val = max(1, ceil(val_ratio * Ns))
            n_val = int(np.ceil(val_ratio * n))
            n_val = max(1, n_val)
            # 保证训练集不为空
            n_val = min(n_val, n - 1)

            val_ids = set(int(x) for x in perm[:n_val].tolist())
            for i in idxs:
                if int(i) in val_ids:
                    base_val.append({"sec": int(sid), "idx": int(i)})
                else:
                    base_train.append({"sec": int(sid), "idx": int(i)})

        return base_train, base_val

    base_train_pairs, base_val_pairs = _split_base_train_val(base_pairs)

    # 保存划分，方便你复核（不会引入泄漏）
    save_json(base_train_pairs, fold_dir / "base_train_split.json")
    save_json(base_val_pairs, fold_dir / "base_val.json")

    # -------------------------------------------------
    # 2) 构造训练集（joint training）
    #    - K=0: base_train
    #    - K=5: base_train + support
    # -------------------------------------------------
    if setting == "k5":
        train_pairs = list(base_train_pairs) + list(support_pairs)
    else:
        train_pairs = list(base_train_pairs)

    # -------------------------------------------------
    # 3) 归一化统计：只用训练集（train_pairs）计算
    # -------------------------------------------------
    stats = compute_global_norm_stats(sec_cache, train_pairs)
    # save_norm_stats 会在 fold_dir 下创建 Norm/
    save_norm_stats(stats, fold_dir)

    # -------------------------------------------------
    # 4) 构建 loaders（按截面）
    # -------------------------------------------------
    base_train_loaders = build_section_loaders(
        sec_cache,
        base_train_pairs,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        stats=stats,
        drop_last=False,
    )
    base_val_loaders = build_section_loaders(
        sec_cache,
        base_val_pairs,
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["num_workers"]),
        stats=stats,
        drop_last=False,
    )

    support_loaders = {}
    if setting == "k5":
        support_loaders = build_section_loaders(
            sec_cache,
            support_pairs,
            batch_size=int(cfg["batch_size"]),
            shuffle=True,
            num_workers=int(cfg["num_workers"]),
            stats=stats,
            drop_last=False,
        )

    # -------------------------------------------------
    # 5) 决定每个 epoch 的 step 数（固定预算）
    #    默认用 base_train 的 batch 总数（k0 与 k5 一致）
    # -------------------------------------------------
    base_steps = int(sum(len(dl) for dl in base_train_loaders.values()))
    steps_per_epoch = cfg.get("steps_per_epoch", None)
    if steps_per_epoch is None:
        steps_per_epoch = base_steps
    steps_per_epoch = int(steps_per_epoch)

    # -------------------------------------------------
    # 6) basis cache（按截面）
    #    训练：base 截面 +（k5时）target截面 support
    #    验证：base 截面（base_val）
    #    注意：这里不会在训练过程中对 target query 做任何评估
    # -------------------------------------------------
    basis_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _need_basis_for(sids: List[int]) -> None:
        for sid in sids:
            if sid in basis_cache:
                continue
            LBO, INV, E, Einv = get_or_compute_basis(
                sec_cache[int(sid)],
                sid=int(sid),
                basis_dir=basis_dir,
                lbo_k=int(cfg["lbo_k"]),
                modes=int(cfg["modes"]),
                device=device,
                cache_basis=bool(cfg.get("cache_basis", True)),
            )
            basis_cache[int(sid)] = (LBO, INV, E, Einv)

    base_sec_ids = sorted(list(base_train_loaders.keys()))
    need_sids = list(base_sec_ids)
    if setting == "k5":
        # 训练会抽到 target 的 support batch，因此需要 target basis
        need_sids += [int(target_sec)]
    _need_basis_for(need_sids)

    # --- 初始化 model：用任意一个 base 截面的 basis ---
    init_sid = base_sec_ids[0]
    LBO0, INV0, E0, Einv0 = basis_cache[int(init_sid)]

    model = MeshNO(
        modes=int(cfg["modes"]),
        width=int(cfg["width"]),
        LBO_MATRIX=LBO0,
        LBO_INVERSE=INV0,
        E=E0,
        E_inverse=Einv0,
        in_channels=8,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[NROM][{setting}] fold_sec{target_sec} | params={n_params:,} | steps/ep={steps_per_epoch} | val=base_val")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(cfg["scheduler_step"]),
        gamma=float(cfg["scheduler_gamma"]),
    )

    lploss = LpLoss(size_average=True)

    # --- 构造每个截面的循环迭代器 ---
    def _cycle(dl):
        it = iter(dl)
        while True:
            try:
                yield next(it)
            except StopIteration:
                it = iter(dl)

    base_iters = {sid: _cycle(dl) for sid, dl in base_train_loaders.items()}
    base_len = {sid: max(1, len(dl)) for sid, dl in base_train_loaders.items()}
    base_keys = list(base_iters.keys())
    base_weights = [float(base_len[sid]) for sid in base_keys]

    support_iter = None
    if setting == "k5":
        if int(target_sec) not in support_loaders:
            raise RuntimeError(f"support loaders missing target sec {target_sec}?")
        support_iter = _cycle(support_loaders[int(target_sec)])

    # --- base_val loaders（多个截面） ---
    val_keys = sorted(list(base_val_loaders.keys()))

    best_val = float("inf")
    best_ep = -1
    patience = int(cfg.get("early_stop_patience", 0))
    no_improve = 0
    log_rows: List[Dict[str, Any]] = []

    t_train0 = time.time()
    for ep in range(1, int(cfg["epochs"]) + 1):
        model.train()
        t0 = time.time()

        train_mse = 0.0
        train_rel = 0.0
        n_train = 0
        n_support_steps = 0

        for step in range(steps_per_epoch):
            use_support = False
            if setting == "k5" and support_iter is not None:
                if random.random() < float(cfg.get("support_prob", 0.25)):
                    use_support = True

            if use_support:
                sid = int(target_sec)
                xb, yb = next(support_iter)  # type: ignore
                n_support_steps += 1
                # 训练会访问 target basis
                if sid not in basis_cache:
                    _need_basis_for([sid])
            else:
                sid = int(_pick_weighted(base_keys, base_weights))
                xb, yb = next(base_iters[sid])

            # 切换到该截面的 basis
            LBO, INV, E, Einv = basis_cache[sid]
            set_meshno_basis(model, LBO, INV, E, Einv)

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)  # (B,Np,1)

            mse = F.mse_loss(out, yb)
            rel = lploss(out, yb)

            loss = mse
            if use_support:
                loss = loss * float(cfg.get("kshot_weight", 1.0))

            loss.backward()
            optimizer.step()

            bs = int(xb.shape[0])
            n_train += bs
            train_mse += float(mse.item()) * bs
            train_rel += float(rel.item()) * bs

        train_mse /= max(1, n_train)
        train_rel /= max(1, n_train)

        # -------------------------------------------------
        # 验证：base_val（多个截面）
        # -------------------------------------------------
        model.eval()
        val_mse = 0.0
        val_rel = 0.0
        n_val = 0
        with torch.no_grad():
            for sid in val_keys:
                # base_val 一定是 base 截面
                if sid not in basis_cache:
                    _need_basis_for([sid])
                LBO, INV, E, Einv = basis_cache[int(sid)]
                set_meshno_basis(model, LBO, INV, E, Einv)
                for xb, yb in base_val_loaders[int(sid)]:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    out = model(xb)
                    mse = F.mse_loss(out, yb)
                    rel = lploss(out, yb)
                    bs = int(xb.shape[0])
                    n_val += bs
                    val_mse += float(mse.item()) * bs
                    val_rel += float(rel.item()) * bs

        val_mse /= max(1, n_val)
        val_rel /= max(1, n_val)

        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        row = {
            "epoch": ep,
            "lr": lr,
            "train_mse": train_mse,
            "train_rel_l2": train_rel,
            "val_mse": val_mse,
            "val_rel_l2": val_rel,
            "val_source": "base_val",
            "support_steps": int(n_support_steps),
            "steps_per_epoch": int(steps_per_epoch),
            "sec": dt,
        }
        log_rows.append(row)

        if ep == 1 or ep % 10 == 0:
            print(
                f"Ep {ep:04d} | lr={lr:.2e} | "
                f"train rel={train_rel:.4e} mse={train_mse:.4e} | "
                f"val(base) rel={val_rel:.4e} mse={val_mse:.4e} | "
                f"support_steps={n_support_steps}/{steps_per_epoch} | {dt:.1f}s"
            )

        improved = val_rel < best_val - 1e-12
        if improved:
            best_val = float(val_rel)
            best_ep = int(ep)
            no_improve = 0
            ckpt = {
                "epoch": int(ep),
                "best_val_rel_l2": float(best_val),
                "config": cfg,
                "setting": setting,
                "target_sec": int(target_sec),
                "state_dict": model.state_dict(),
                "norm": {
                    "x_mean": np.asarray(stats["x_mean"]).tolist(),
                    "x_std": np.asarray(stats["x_std"]).tolist(),
                    "y_mean": float(stats["y_mean"]),
                    "y_std": float(stats["y_std"]),
                },
                "basis_meta": {
                    "modes": int(cfg["modes"]),
                    "lbo_k": int(cfg["lbo_k"]),
                },
                "val_source": "base_val",
            }
            torch.save(ckpt, str(ckpt_dir / "best.pt"))
        else:
            if patience > 0:
                no_improve += 1

        if patience > 0 and no_improve >= patience:
            print(f"[EarlyStop] patience={patience} reached. Stop at ep={ep}. Best ep={best_ep} val={best_val:.4e}")
            break

    t_train = time.time() - t_train0

    # 保存 last
    ckpt_last = {
        "epoch": int(ep),
        "best_val_rel_l2": float(best_val),
        "config": cfg,
        "setting": setting,
        "target_sec": int(target_sec),
        "state_dict": model.state_dict(),
        "norm": {
            "x_mean": np.asarray(stats["x_mean"]).tolist(),
            "x_std": np.asarray(stats["x_std"]).tolist(),
            "y_mean": float(stats["y_mean"]),
            "y_std": float(stats["y_std"]),
        },
        "basis_meta": {
            "modes": int(cfg["modes"]),
            "lbo_k": int(cfg["lbo_k"]),
        },
        "val_source": "base_val",
    }
    torch.save(ckpt_last, str(ckpt_dir / "last.pt"))

    df = pd.DataFrame(log_rows)
    df.to_csv(str(logs_dir / "train_log.csv"), index=False)

    summary = {
        "setting": setting,
        "target_sec": int(target_sec),
        "best_epoch": int(best_ep),
        "best_val_rel_l2": float(best_val),
        "val_source": "base_val",
        "train_time_sec": float(t_train),
        "steps_per_epoch": int(steps_per_epoch),
        "support_prob": float(cfg.get("support_prob", 0.0)),
        "kshot_weight": float(cfg.get("kshot_weight", 1.0)),
        "num_base_pairs": int(len(base_pairs)),
        "num_base_train_split": int(len(base_train_pairs)),
        "num_base_val": int(len(base_val_pairs)),
        "num_support_pairs": int(len(support_pairs)),
        "num_query_id_pairs": int(len(query_id_pairs)),
        "num_query_high_pairs": int(len(query_high_pairs)),
        "note": "query_id / query_high 未用于验证；请用 30_eval_query_nrom 在 target/query_id & query_high 上做最终测试",
    }
    save_json(summary, fold_dir / "run_summary.json")

    print(f"[Done] fold_sec{target_sec}/{setting} | best(base_val)={best_val:.4e} (ep={best_ep}) | {t_train/60:.1f} min")


def main() -> None:
    cfg = dict(CONFIG)
    seed_everything(int(cfg["seed"]))

    mat_dir = Path(cfg["mat_dir"])
    if not mat_dir.exists():
        raise FileNotFoundError(f"mat_dir not found: {mat_dir}")

    if cfg.get("run_dir") is None:
        run_dir = Path("runs") / f"nrom_exp3_{_now_tag()}"
    else:
        run_dir = Path(cfg["run_dir"])
    ensure_dir(run_dir)

    # 保存总配置
    cfg_save = dict(cfg)
    cfg_save["run_dir"] = str(run_dir)
    save_json(cfg_save, run_dir / "config.json")

    # section_ids
    if cfg.get("section_ids") is None:
        section_ids = list_available_sections(str(mat_dir), expect_range=(1, 7))
    else:
        section_ids = sorted([int(x) for x in cfg["section_ids"]])

    if len(section_ids) == 0:
        raise RuntimeError(f"No sections found in {mat_dir}")

    # splits
    splits_dir = run_dir / "Splits"
    make_m4_splits(
        mat_dir=str(mat_dir),
        splits_dir=str(splits_dir),
        section_ids=section_ids,
        k_shot=int(cfg["k_shot"]),
        ood_ratio=float(cfg.get("ood_ratio", 0.2)),
        seed=int(cfg["seed"]),
        overwrite=bool(cfg.get("overwrite_splits", False)),
    )

    # 预加载所有截面（7 个 .mat）到内存，避免反复读盘
    print("\n[Cache] Loading all sections into memory ...")
    sec_cache = build_section_cache(
        mat_dir=str(mat_dir),
        section_ids=section_ids,
        force_channels=8,
        verbose=True,
    )

    # 循环每个 fold
    for target_sec in section_ids:
        base_pairs, support_pairs, query_id_pairs, query_high_pairs, meta = load_fold_splits_m4(str(splits_dir), int(target_sec))

        # 写 meta 备查
        fold_meta_path = run_dir / f"fold_sec{int(target_sec)}" / "meta.json"
        ensure_dir(fold_meta_path.parent)
        save_json(meta, fold_meta_path)

        # 额外把 query_id / query_high 写到 run_dir/fold_secX 下，方便你直接查看（评估脚本也可直接读 splits_dir）。
        fold_dir = run_dir / f"fold_sec{int(target_sec)}"
        ensure_dir(fold_dir)
        save_json(query_id_pairs, fold_dir / "query_id.json")
        save_json(query_high_pairs, fold_dir / "query_high.json")

        if bool(cfg.get("train_k0", True)):
            train_one_setting(
                run_dir=run_dir,
                target_sec=int(target_sec),
                setting="k0",
                sec_cache=sec_cache,
                base_pairs=base_pairs,
                support_pairs=support_pairs,
                query_id_pairs=query_id_pairs,
                query_high_pairs=query_high_pairs,
                cfg=cfg,
            )

        if bool(cfg.get("train_k5", True)):
            train_one_setting(
                run_dir=run_dir,
                target_sec=int(target_sec),
                setting="k5",
                sec_cache=sec_cache,
                base_pairs=base_pairs,
                support_pairs=support_pairs,
                query_id_pairs=query_id_pairs,
                query_high_pairs=query_high_pairs,
                cfg=cfg,
            )

    print("\nAll folds finished.")
    print(f"Run dir: {run_dir}")


if __name__ == "__main__":
    main()
