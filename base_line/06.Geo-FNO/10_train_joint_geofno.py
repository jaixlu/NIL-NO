# -*- coding: utf-8 -*-
"""
10_train_joint_geofno.py

实验三 / M4：载荷外推 OOD —— Geo-FNO baseline joint-training 训练脚本。

相对实验二（M3）改动点：
1) splits 改为 M4：目标截面按危险度分层 -> Low+Mid(ID pool) / High(OOD)
2) support 只能从 Low+Mid 里抽 K=5，并入训练集（joint-training，不是微调）
3) query_high 仅用于最终评估，不参与训练/验证
4) best checkpoint 的选择：使用 query_id（ID pool 去掉 support），避免用 OOD high “挑模型”
   ——该点与 DeepONet 的实验三实施方法一致。

注意：
- 不同截面节点数不同，训练仍按 section 构建多个 DataLoader，交错采样。
- 仍然使用 CONFIG 字典手动设置参数（不使用 argparse）。
"""

from __future__ import annotations

import os
import json
import time
import random
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.optim as optim

from exp3_utils_geofno import (
    ensure_dir,
    seed_everything,
    list_available_sections,
    load_section,
    make_m4_splits,
    load_fold_splits_m4,
    compute_norm_stats_from_pairs,
    build_section_loaders,
    build_single_loader,
)

# -------- 模型 & loss：尽量兼容你们现有项目结构 --------
try:
    from model.geofno_v2_model import FNO2d, IPHI  # type: ignore
except Exception:
    from geofno_v2_model import FNO2d, IPHI  # type: ignore

try:
    from model.utilities3 import LpLoss  # type: ignore
except Exception:
    from utilities3 import LpLoss  # type: ignore

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


# =========================================================
# 1) 配置（你只需要改这里）
# =========================================================
CONFIG: Dict[str, Any] = {
    # 数据
    "processed_root": "processed",
    "section_ids": None,  # None -> 自动扫描 sec1..sec7；或传 [1,2,3,4,5,6,7]

    # 实验设置
    "k_shot": 5,
    "seed": 2024,
    "folds": None,  # None -> 跑全部截面；或传 [1,3,5] 只跑部分

    # ===== M4（实验三）split 参数 =====
    "ood_ratio": 0.2,       # Top20% 作为 query_high
    "high_count": None,     # 如果你要固定 high=155，就设 155（优先于 ood_ratio）
    "save_query_id": True,  # 强烈建议 True：best selection 用 query_id

    # 输出
    "run_dir": "../results/04.GeoFNO",  # 你自行设置到实验三目录

    # 训练超参（预算固定，后续 baseline 对比要用同一预算）
    "epochs": 150,
    "batch_size": 16,
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "modes": 12,
    "width": 32,

    # - None: steps_per_epoch = sum(len(loader) for loader in base loaders)
    # - 指定整数：每个 epoch 固定跑这么多步（k0/k5 一致）
    "steps_per_epoch": None,

    # K-shot support 的训练权重与采样概率（预算固定下提升）
    "kshot_weight": 5.0,
    "support_sampling_prob": 0.25,

    # 训练开关
    "train_k0": False,
    "train_k5": True,

    # device
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    # ===== best checkpoint 选择方式 =====
    # "query_id": 用目标截面 ID pool（去掉 support）的 rel 做 best（推荐：对齐 DeepONet M4）
    # "base_val": 仍然只在 base_train 内做 val（更保守，但与 M4 “目标几何 ID” 选 best 不一致）
    "best_select": "query_id",
}


# =========================================================
# 2) 内部工具
# =========================================================

def _make_run_dir(cfg: Dict[str, Any]) -> str:
    ensure_dir(cfg["run_dir"])
    with open(os.path.join(cfg["run_dir"], "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg["run_dir"]


def _ensure_setting_dirs(setting_dir: str) -> Dict[str, str]:
    d = {
        "Save": setting_dir,
        "Checkpoints": os.path.join(setting_dir, "Checkpoints"),
        "Logs": os.path.join(setting_dir, "Logs"),
    }
    for v in d.values():
        ensure_dir(v)
    return d


def _build_loader_choice(base_loaders: Dict[int, Any]) -> Tuple[List[int], List[float]]:
    """按各 section loader 的 batch 数量做权重，避免小截面被过采样。"""
    secs = sorted(list(base_loaders.keys()))
    weights = [float(len(base_loaders[s])) for s in secs]
    weights = [w if w > 0 else 1.0 for w in weights]
    return secs, weights


def _eval_rel_l2_single_loader(model, iphi, loader, loss_fn, device: str) -> float:
    model.eval(); iphi.eval()
    rels: List[float] = []
    with torch.no_grad():
        for rr_b, sigma_b, mesh_b in loader:
            rr_b = rr_b.to(device)
            sigma_b = sigma_b.to(device)
            mesh_b = mesh_b.to(device)
            pred = model(mesh_b, code=rr_b, iphi=iphi)
            B = pred.shape[0]
            rel = loss_fn(pred.view(B, -1), sigma_b.view(B, -1)).item()
            rels.append(float(rel))
    return float(np.mean(rels)) if rels else float("inf")


# =========================================================
# 3) 训练主逻辑（单 setting）
# =========================================================

def train_one_setting(
    setting_name: str,
    fold_dir: str,
    target_sec_id: int,
    sec_cache: Dict[int, Dict[str, Any]],
    base_pairs: List[Dict[str, int]],
    support_pairs: List[Dict[str, int]],
    query_id_pairs: List[Dict[str, int]],
    query_high_pairs: List[Dict[str, int]],
    cfg: Dict[str, Any],
) -> None:
    device = cfg["device"]
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    modes = int(cfg["modes"])
    width = int(cfg["width"])

    kshot_weight = float(cfg["kshot_weight"])
    p_support = float(cfg["support_sampling_prob"])

    setting_dir = os.path.join(fold_dir, setting_name)
    dirs = _ensure_setting_dirs(setting_dir)

    # ---- 1) 训练 pairs：joint-training（与 M3 一致，但 M4 的 support 来自 Low+Mid）----
    if setting_name == "k0":
        train_pairs = base_pairs
        use_support = False
    elif setting_name == "k5":
        train_pairs = base_pairs + support_pairs
        use_support = (len(support_pairs) > 0)
    else:
        raise ValueError(f"unknown setting: {setting_name}")

    # ---- 2) 归一化统计：只基于训练集（不能混入 query_high）----
    rr_mean, rr_std, sigma_mean, sigma_std = compute_norm_stats_from_pairs(
        sec_cache=sec_cache,
        train_pairs=train_pairs,
        out_dir=dirs["Save"],
    )

    # ---- 3) DataLoaders（按 section）----
    base_loaders = build_section_loaders(
        sec_cache=sec_cache,
        pairs_list=base_pairs,
        rr_mean=rr_mean,
        rr_std=rr_std,
        sigma_mean=sigma_mean,
        sigma_std=sigma_std,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        device="cpu",
    )

    support_loader = None
    if use_support and len(support_pairs) > 0:
        support_loader = build_single_loader(
            sec_cache=sec_cache,
            pairs_list=support_pairs,
            rr_mean=rr_mean,
            rr_std=rr_std,
            sigma_mean=sigma_mean,
            sigma_std=sigma_std,
            batch_size=min(batch_size, len(support_pairs)),
            shuffle=True,
            drop_last=True,
            device="cpu",
        )

    # ===== M4：best selection loader（推荐：query_id）=====
    # 注意：query_high 不参与 best selection（避免用 OOD high 挑模型）
    val_id_loader = None
    if str(cfg.get("best_select", "query_id")).lower() == "query_id":
        if len(query_id_pairs) > 0:
            val_id_loader = build_single_loader(
                sec_cache=sec_cache,
                pairs_list=query_id_pairs,
                rr_mean=rr_mean,
                rr_std=rr_std,
                sigma_mean=sigma_mean,
                sigma_std=sigma_std,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                device="cpu",
            )

    # steps_per_epoch：默认只按 base loaders 的 batch 数量（保证 k0/k5 预算一致）
    if cfg.get("steps_per_epoch") is None:
        steps_per_epoch = int(sum(len(ld) for ld in base_loaders.values()))
        steps_per_epoch = max(1, steps_per_epoch)
    else:
        steps_per_epoch = int(cfg["steps_per_epoch"])

    # ---- 4) 模型 ----
    model = FNO2d(modes, modes, width, in_channels=2, out_channels=1).to(device)
    iphi = IPHI(width=width, code_dim=8).to(device)

    loss_fn = LpLoss(size_average=True)
    optimizer = optim.Adam(list(model.parameters()) + list(iphi.parameters()), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=20)

    best_val = float("inf")
    best_path = os.path.join(dirs["Checkpoints"], "best_model.pth")
    last_path = os.path.join(dirs["Checkpoints"], "last_model.pth")

    log_path = os.path.join(dirs["Logs"], "train_log.csv")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("epoch,lr,train_rel,val_id_rel,steps_per_epoch,use_support,p_support,kshot_weight\n")

    sec_keys, sec_weights = _build_loader_choice(base_loaders)

    print(f"\n[Train-M4-{setting_name}] epochs={epochs} steps_per_epoch={steps_per_epoch} device={device}")
    print(f"[Train-M4-{setting_name}] base_secs={sec_keys} | support={len(support_pairs)} | query_id={len(query_id_pairs)} | query_high={len(query_high_pairs)}")

    # ---- 5) 训练循环 ----
    for ep in range(1, epochs + 1):
        model.train(); iphi.train()
        train_losses: List[float] = []

        base_iters = {sid: iter(ld) for sid, ld in base_loaders.items()}
        support_iter = iter(support_loader) if support_loader is not None else None

        step_iter = range(steps_per_epoch)
        if tqdm is not None:
            step_iter = tqdm(step_iter, desc=f"{setting_name} Ep {ep}/{epochs}", ncols=100)

        for _ in step_iter:
            is_support = (support_loader is not None) and (random.random() < p_support)
            if is_support:
                try:
                    rr_b, sigma_b, mesh_b = next(support_iter)  # type: ignore
                except StopIteration:
                    support_iter = iter(support_loader)  # type: ignore
                    rr_b, sigma_b, mesh_b = next(support_iter)  # type: ignore
                w = kshot_weight
            else:
                sid = random.choices(sec_keys, weights=sec_weights, k=1)[0]
                it = base_iters[sid]
                try:
                    rr_b, sigma_b, mesh_b = next(it)
                except StopIteration:
                    it = iter(base_loaders[sid])
                    base_iters[sid] = it
                    rr_b, sigma_b, mesh_b = next(it)
                w = 1.0

            rr_b = rr_b.to(device)
            sigma_b = sigma_b.to(device)
            mesh_b = mesh_b.to(device)

            pred = model(mesh_b, code=rr_b, iphi=iphi)
            B = pred.shape[0]
            loss = loss_fn(pred.view(B, -1), sigma_b.view(B, -1))
            loss = loss * w

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))
            if tqdm is not None:
                step_iter.set_postfix({"train": float(np.mean(train_losses)), "lr": optimizer.param_groups[0]["lr"]})

        train_rel = float(np.mean(train_losses)) if train_losses else float("inf")

        # ===== val：query_id（推荐），否则 val=inf 仅保存 last =====
        if val_id_loader is not None:
            val_id_rel = _eval_rel_l2_single_loader(model, iphi, val_id_loader, loss_fn, device)
        else:
            val_id_rel = float("inf")

        scheduler.step(val_id_rel)

        # 保存 last
        torch.save({
            "epoch": ep,
            "model": model.state_dict(),
            "iphi": iphi.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val": best_val,
            "setting": setting_name,
        }, last_path)

        # 保存 best（基于 query_id）
        if val_id_loader is not None and val_id_rel < best_val:
            best_val = val_id_rel
            torch.save({
                "epoch": ep,
                "model": model.state_dict(),
                "iphi": iphi.state_dict(),
                "best_val": best_val,
                "setting": setting_name,
            }, best_path)
            print(f"  >>> [Train-M4-{setting_name}] Best saved: val_id_rel={best_val:.6f} @ epoch={ep}")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{ep},{optimizer.param_groups[0]['lr']},{train_rel},{val_id_rel},{steps_per_epoch},{int(use_support)},{p_support},{kshot_weight}\n")

        print(f"[Train-M4-{setting_name}] Ep {ep:03d}/{epochs} | Train: {train_rel:.6f} | Val_ID: {val_id_rel:.6f}")

    print(f"[Train-M4-{setting_name}] Done. best_val_id_rel={best_val:.6f}")


# =========================================================
# 4) main
# =========================================================

def main() -> None:
    cfg = dict(CONFIG)
    seed_everything(int(cfg["seed"]))

    run_dir = _make_run_dir(cfg)
    processed_root = cfg["processed_root"]

    # sections
    section_ids = cfg.get("section_ids")
    if section_ids is None:
        section_ids = list_available_sections(processed_root)
    section_ids = [int(s) for s in section_ids]

    folds = cfg.get("folds")
    if folds is None:
        folds = section_ids
    folds = [int(f) for f in folds]

    # 1) 预加载所有截面数据（CPU）
    sec_cache: Dict[int, Dict[str, Any]] = {}
    for sid in section_ids:
        sec_cache[sid] = load_section(processed_root, sid)

    # 2) 生成 M4 splits
    splits_root = os.path.join(run_dir, "Splits")
    ensure_dir(splits_root)
    make_m4_splits(
        processed_root=processed_root,
        splits_dir=splits_root,
        section_ids=section_ids,
        k_shot=int(cfg["k_shot"]),
        seed=int(cfg["seed"]),
        ood_ratio=float(cfg.get("ood_ratio", 0.2)),
        high_count=(None if cfg.get("high_count", None) in (None, "None") else int(cfg["high_count"])),
        save_query_id=bool(cfg.get("save_query_id", True)),
        overwrite=False,
    )

    # 3) 逐 fold 训练
    for target_sec_id in folds:
        target_sec_id = int(target_sec_id)
        fold_dir = os.path.join(run_dir, f"fold_sec{target_sec_id}")
        ensure_dir(fold_dir)

        # 写个 ref（方便你快速定位 split 文件夹）
        with open(os.path.join(fold_dir, "split_ref.txt"), "w", encoding="utf-8") as f:
            f.write(os.path.join(splits_root, f"fold_sec{target_sec_id}") + "\n")

        base_pairs, support_pairs, query_high_pairs, query_id_pairs, meta = load_fold_splits_m4(
            splits_root, target_sec_id
        )

        print("\n" + "=" * 80)
        print(f"[Fold-M4] target_sec={target_sec_id} | base={len(base_pairs)} | support={len(support_pairs)} | "
              f"query_id={len(query_id_pairs)} | query_high={len(query_high_pairs)}")
        print("=" * 80)

        if cfg.get("train_k0", True):
            train_one_setting(
                setting_name="k0",
                fold_dir=fold_dir,
                target_sec_id=target_sec_id,
                sec_cache=sec_cache,
                base_pairs=base_pairs,
                support_pairs=support_pairs,
                query_id_pairs=query_id_pairs,
                query_high_pairs=query_high_pairs,
                cfg=cfg,
            )

        if cfg.get("train_k5", True):
            train_one_setting(
                setting_name="k5",
                fold_dir=fold_dir,
                target_sec_id=target_sec_id,
                sec_cache=sec_cache,
                base_pairs=base_pairs,
                support_pairs=support_pairs,
                query_id_pairs=query_id_pairs,
                query_high_pairs=query_high_pairs,
                cfg=cfg,
            )


if __name__ == "__main__":
    main()
