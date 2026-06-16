# -*- coding: utf-8 -*-
"""
scripts/10_train_joint_deeponet.py

实验三 / M4（载荷外推 OOD）DeepONet baseline 训练脚本（CONFIG 字典驱动）。

关键点（对齐你们 Ours 的实验三适配逻辑）：
- LOFO：每次一个 target_sec；其余 6 个截面作为 base-train 全量
- K-shot 联合训练（不是微调）：
  - K=0：训练只用 base-train 6 个截面
  - K=5：训练用 base-train 6 个截面 + target_sec 的 support(来自 Low+Mid)
- 风险分层 split（实验三）：
  - target_sec 按危险度排序（低->高）
  - Top 20% 为 query_high（OOD，仅最终评估）
  - Low+Mid 为 id_pool
  - support 只能从 id_pool 中选
  - query_id = id_pool 去掉 support（用于选 best checkpoint）
- best 选择：使用 query_id 的 val_rel_l2（不使用 query_high）

输出结构：
- run_dir/fold_secX/k0 或 k5
  - checkpoints/best_model.pth, last_model.pth
  - logs/train_log.csv
  - norm/norm.json
- run_dir/splits/fold_secX/ (npy + meta.json)
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model.deeponet_torch import DeepONetCartesian
from model.utilities3 import UnitGaussianNormalizer, GaussianNormalizer, get_parameter_number

import exp3_utils_deeponet as U


# ---------------------------
# 0) CONFIG（你只需要在这里改路径/超参）
# ---------------------------

CONFIG = {
    # 数据：per-section .mat 的目录（包含 DeepONet_dataTransfer_sec1.mat ... sec7.mat）
    "mat_dir": "../Data/02.DeepOnet",

    # 输出：实验三结果目录（建议单独建一个）
    "run_root": "../results/02.DeepOnet",
    "run_tag": None,  # None -> 自动时间戳

    # 训练设置
    "seed": 2024,
    "sections": [1, 2, 3, 4, 5, 6, 7],
    "folds": [1, 2, 3, 4, 5, 6, 7],

    # M4 split（实验三）
    "k_shot": 5,
    "ood_ratio": 0.2,       # Top 20% = query_high
    "high_count": None,     # 若你要强制 High=155，可设置 155（优先于 ood_ratio）
    "save_query_id": True,  # 强烈建议 True（用于 best selection）

    # Kshot 权重
    "kshot_weight": 5.0,    # target support 损失权重

    # budget
    "epochs": 150,
    "batch_size": 16,
    "lr": 1e-3,
    "weight_decay": 1e-6,

    # 是否训练 k0/k5
    "train_k0": False,
    "train_k5": True,

    # 模型结构
    "act": "relu",
    "branch_width": 512,
    "trunk_width": 512,
    "latent_dim": 128,
}


# ---------------------------
# 1) 文件结构
# ---------------------------

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_run_dirs(run_root: str, run_tag: str) -> Dict[str, str]:
    run_dir = os.path.join(run_root, run_tag)
    dirs = {
        "run_dir": run_dir,
        "splits": os.path.join(run_dir, "splits"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def make_fold_setting_dirs(run_dir: str, target_sec: int, setting: str) -> Dict[str, str]:
    base = os.path.join(run_dir, f"fold_sec{target_sec}", setting)
    dirs = {
        "base": base,
        "checkpoints": os.path.join(base, "checkpoints"),
        "logs": os.path.join(base, "logs"),
        "norm": os.path.join(base, "norm"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


# ---------------------------
# 2) 归一化（跨截面统一标尺）
# ---------------------------

def compute_nodes_range_ab(nodes_list: List[np.ndarray], low: float = 0.0, high: float = 1.0) -> Tuple[float, float]:
    all_nodes = np.concatenate(nodes_list, axis=0).astype(np.float32)
    mymin = float(np.min(all_nodes))
    mymax = float(np.max(all_nodes))
    if not np.isfinite(mymin) or not np.isfinite(mymax) or abs(mymax - mymin) < 1e-12:
        return 1.0, 0.0
    a = (high - low) / (mymax - mymin)
    b = -a * mymax + high
    return float(a), float(b)


def encode_nodes(nodes: np.ndarray, a: float, b: float) -> torch.Tensor:
    return torch.from_numpy((a * nodes + b).astype(np.float32))


# ---------------------------
# 3) loss：Rel-L2（按样本）
# ---------------------------

def rel_l2_per_sample(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    diff = torch.norm(pred - target, dim=1)
    denom = torch.norm(target, dim=1).clamp_min(eps)
    return diff / denom


@torch.no_grad()
def eval_rel_l2_on_loader(model, device: str, trunk: torch.Tensor, loader: DataLoader) -> float:
    model.eval()
    rels = []
    trunk = trunk.to(device)
    for f_b, y_b in loader:
        f_b = f_b.to(device)
        y_b = y_b.to(device)
        pred = model(f_b, trunk)
        rels.append(float(rel_l2_per_sample(pred, y_b).mean().item()))
    return float(np.mean(rels)) if rels else float("inf")


# ---------------------------
# 4) 训练单个 fold + setting
# ---------------------------

def train_one_setting(
    *,
    config: dict,
    section_mats: Dict[int, U.SectionMat],
    split: dict,
    target_sec: int,
    setting: str,   # "k0" or "k5"
    out_dirs: Dict[str, str],
) -> None:
    assert setting in ("k0", "k5")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    base_secs = split["base_train_secs"]
    support_idx = split.get("support_idx", [])
    query_id_idx = split.get("query_id_idx", [])  # 实验三：用于 best selection（ID pool 剩余）

    # --- 4.1 构造训练索引（base 全量 + target support） ---
    base_train_idx: Dict[int, List[int]] = {}
    for sec in base_secs:
        Ns = int(section_mats[sec].stress.shape[0])
        base_train_idx[sec] = list(range(Ns))  # 实验三：base 全量训练（与 Ours 统一）

    target_train_idx: List[int] = []
    if setting == "k5":
        target_train_idx = sorted([int(i) for i in support_idx])

    # --- 4.2 计算全局归一化统计量（仅用训练集） ---
    force_train_list = []
    stress_train_flat_list = []
    nodes_train_list = []

    for sec in base_secs:
        m = section_mats[sec]
        trn = base_train_idx[sec]
        force_train_list.append(m.force[trn])
        stress_train_flat_list.append(m.stress[trn].reshape(-1))
        nodes_train_list.append(m.nodes)

    if setting == "k5":
        m = section_mats[target_sec]
        trn = target_train_idx
        force_train_list.append(m.force[trn])
        stress_train_flat_list.append(m.stress[trn].reshape(-1))
        nodes_train_list.append(m.nodes)

    force_train = torch.from_numpy(np.concatenate(force_train_list, axis=0)).float()
    stress_train_flat = torch.from_numpy(np.concatenate(stress_train_flat_list, axis=0)).float()

    norm_force = UnitGaussianNormalizer(force_train)
    norm_stress = GaussianNormalizer(stress_train_flat)

    nodes_a, nodes_b = compute_nodes_range_ab(nodes_train_list)

    norm_json = {
        "force_mean": norm_force.mean.cpu().numpy().tolist(),
        "force_std": norm_force.std.cpu().numpy().tolist(),
        "stress_mean": float(norm_stress.mean.cpu().numpy()),
        "stress_std": float(norm_stress.std.cpu().numpy()),
        "nodes_a": float(nodes_a),
        "nodes_b": float(nodes_b),
    }
    with open(os.path.join(out_dirs["norm"], "norm.json"), "w", encoding="utf-8") as f:
        json.dump(norm_json, f, ensure_ascii=False, indent=2)

    # --- 4.3 预编码所有 section 的 force/stress/nodes（同一套 norm） ---
    force_n_by_sec: Dict[int, torch.Tensor] = {}
    stress_n_by_sec: Dict[int, torch.Tensor] = {}
    trunk_by_sec: Dict[int, torch.Tensor] = {}

    for sec, m in section_mats.items():
        f = torch.from_numpy(m.force).float()
        y = torch.from_numpy(m.stress).float()
        f_n = norm_force.encode(f).float()
        y_n = norm_stress.encode(y).float()
        force_n_by_sec[sec] = f_n
        stress_n_by_sec[sec] = y_n
        trunk_by_sec[sec] = encode_nodes(m.nodes, nodes_a, nodes_b).float()

    # --- 4.4 dataloaders ---
    def make_loader(sec: int, idx_list: List[int], shuffle: bool) -> DataLoader:
        idx_t = torch.tensor(idx_list, dtype=torch.long)
        ds = TensorDataset(force_n_by_sec[sec][idx_t], stress_n_by_sec[sec][idx_t])
        return DataLoader(ds, batch_size=int(config["batch_size"]), shuffle=shuffle, drop_last=False)

    train_loaders: Dict[int, DataLoader] = {}

    for sec in base_secs:
        train_loaders[sec] = make_loader(sec, base_train_idx[sec], shuffle=True)

    if setting == "k5":
        train_loaders[target_sec] = make_loader(target_sec, target_train_idx, shuffle=True)

    # 实验三：best 选择使用 query_id（ID pool 余量）
    # 若 query_id 为空，则退化为不做 best selection（best 永远=inf），只保存 last
    val_loader_target: Optional[DataLoader] = None
    if isinstance(query_id_idx, list) and len(query_id_idx) > 0:
        val_loader_target = make_loader(target_sec, [int(i) for i in query_id_idx], shuffle=False)

    # --- 4.5 模型 ---
    act = str(config.get("act", "relu"))
    branch_width = int(config.get("branch_width", 512))
    trunk_width = int(config.get("trunk_width", 512))
    latent_dim = int(config.get("latent_dim", 128))

    branch_layers = [8, branch_width, branch_width, latent_dim]
    trunk_layers = [3, trunk_width, trunk_width, trunk_width, latent_dim]

    model = DeepONetCartesian(branch_layers, trunk_layers, act=act).to(device)
    print(f"[Fold {target_sec}][{setting}] params = {get_parameter_number(model)}")

    opt = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=float(config.get("weight_decay", 0.0)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=20, factor=0.5, verbose=True)

    # --- 4.6 训练循环 ---
    best_val = float("inf")
    best_path = os.path.join(out_dirs["checkpoints"], "best_model.pth")
    last_path = os.path.join(out_dirs["checkpoints"], "last_model.pth")
    log_csv = os.path.join(out_dirs["logs"], "train_log.csv")

    records = []
    t0 = time.time()

    kshot_weight = float(config.get("kshot_weight", 1.0))

    for ep in range(1, int(config["epochs"]) + 1):
        model.train()
        train_rels = []

        # 逐截面训练（每个 batch 内 trunk 固定）
        for sec, loader in train_loaders.items():
            trunk = trunk_by_sec[sec].to(device)
            sec_weight = kshot_weight if (setting == "k5" and sec == target_sec) else 1.0

            for f_b, y_b in loader:
                f_b = f_b.to(device)
                y_b = y_b.to(device)

                pred = model(f_b, trunk)
                rel = rel_l2_per_sample(pred, y_b)
                loss = rel.mean() * sec_weight

                opt.zero_grad()
                loss.backward()
                opt.step()

                train_rels.append(float(rel.mean().item()))

        train_rel = float(np.mean(train_rels)) if train_rels else float("inf")

        # ===== 实验三 best selection：val = target query_id（ID pool 剩余）=====
        if val_loader_target is not None:
            val_rel = eval_rel_l2_on_loader(model, device, trunk_by_sec[target_sec], val_loader_target)
        else:
            val_rel = float("inf")

        scheduler.step(val_rel)
        lr_now = opt.param_groups[0]["lr"]

        records.append({
            "epoch": ep,
            "train_rel_l2": train_rel,
            "val_rel_l2_id": val_rel,
            "lr": lr_now,
        })

        # 保存 last
        torch.save({
            "epoch": ep,
            "model_state_dict": model.state_dict(),
            "branch_layers": branch_layers,
            "trunk_layers": trunk_layers,
            "act": act,
            "norm": norm_json,
            "target_sec": int(target_sec),
            "setting": setting,
            "seed": int(config["seed"]),
            "mat_dir": str(config["mat_dir"]),
        }, last_path)

        # 保存 best（仅当有 query_id 才有意义）
        if val_loader_target is not None and val_rel < best_val:
            best_val = val_rel
            torch.save({
                "epoch": ep,
                "best_val": best_val,
                "model_state_dict": model.state_dict(),
                "branch_layers": branch_layers,
                "trunk_layers": trunk_layers,
                "act": act,
                "norm": norm_json,
                "target_sec": int(target_sec),
                "setting": setting,
                "seed": int(config["seed"]),
                "mat_dir": str(config["mat_dir"]),
            }, best_path)

        if ep == 1 or ep % 10 == 0:
            print(
                f"[Fold {target_sec}][{setting}][Ep {ep:04d}] "
                f"train={train_rel:.6f} val_id={val_rel:.6f} best={best_val:.6f} lr={lr_now:.2e}"
            )

    # 保存训练日志
    try:
        import pandas as pd
        pd.DataFrame(records).to_csv(log_csv, index=False)
    except Exception:
        with open(log_csv.replace(".csv", ".json"), "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"[Fold {target_sec}][{setting}] Done. best_val={best_val:.6f}, time={time.time() - t0:.1f}s")


# ---------------------------
# 5) main
# ---------------------------

def main(config: dict | None = None) -> None:
    if config is None:
        config = CONFIG

    U.set_seed(int(config.get("seed", 2024)))

    run_root = str(config["run_root"])
    run_tag = config.get("run_tag") or f"run_{_timestamp()}"
    root_dirs = make_run_dirs(run_root, run_tag)

    # 保存总 config
    with open(os.path.join(root_dirs["run_dir"], "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # 加载全部截面（一次性）
    sections = [int(s) for s in config.get("sections", [1, 2, 3, 4, 5, 6, 7])]
    mat_map = U.list_section_mat_files(str(config["mat_dir"]), sections)
    section_mats: Dict[int, U.SectionMat] = {}
    for sec in sections:
        section_mats[sec] = U.load_section_mat(mat_map[sec], sec_id=sec)

    folds = [int(f) for f in config.get("folds", sections)]

    # ====== split 生成/复用（实验三：folder 模式） ======
    splits_root = root_dirs["splits"]

    for target_sec in folds:
        fold_split_dir = os.path.join(splits_root, f"fold_sec{target_sec}")
        meta_path = os.path.join(fold_split_dir, "meta.json")

        if os.path.exists(meta_path):
            split = U.load_m4_split_folder(fold_split_dir)
            # 注意：load_m4_split_folder 返回 {meta, base_train_secs, support_idx, query_*}
            split["base_train_secs"] = split["base_train_secs"]
            split["support_idx"] = split["support_idx"]
            split["query_id_idx"] = split["query_id_idx"]
            split["query_high_idx"] = split["query_high_idx"]
        else:
            split_full = U.make_m4_split_for_fold(
                section_mats,
                target_sec=target_sec,
                k_shot=int(config["k_shot"]),
                seed=int(config["seed"]),
                ood_ratio=float(config.get("ood_ratio", 0.2)),
                high_count=(None if config.get("high_count", None) in (None, "None") else int(config["high_count"])),
                save_query_id=bool(config.get("save_query_id", True)),
            )
            U.save_m4_split_folder(split_full, fold_split_dir)
            split = split_full
            print(f"[Split M4] saved -> {fold_split_dir}")

        # ====== 训练两个 setting ======
        if bool(config.get("train_k0", True)):
            dirs_k0 = make_fold_setting_dirs(root_dirs["run_dir"], target_sec, "k0")
            train_one_setting(config=config, section_mats=section_mats, split=split, target_sec=target_sec, setting="k0", out_dirs=dirs_k0)

        if bool(config.get("train_k5", True)):
            dirs_k5 = make_fold_setting_dirs(root_dirs["run_dir"], target_sec, "k5")
            train_one_setting(config=config, section_mats=section_mats, split=split, target_sec=target_sec, setting="k5", out_dirs=dirs_k5)

    print(f"\n[All Done] run_dir = {root_dirs['run_dir']}")


if __name__ == "__main__":
    main()
