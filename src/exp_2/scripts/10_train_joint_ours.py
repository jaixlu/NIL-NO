# -*- coding: utf-8 -*-
"""10_train_joint_ours.py

M3（跨几何 LOFO-Kshot, K=5）训练脚本（仅 Ours）。

核心思想（与 Exp1 一致）：
- 一个训练脚本 = 负责：
  1) 读取数据集
  2) 生成/读取 LOFO splits
  3) 在同一 split 下分别训练：K=0 与 K=5（joint training）
  4) 保存 checkpoint + 训练曲线（便于后续 eval/plot 汇总）

注意：
- 这里的 K-shot 不是“先训 base 再微调”。
  我们直接把 K 个 support 样本加入训练集一起训练（joint），
  并在 loss 中对 support 样本赋予更高权重（可控）。

你后续要写 baseline 时，只需要保证：
- 用同一 splits（support/query indices 完全一致）
- 用同一训练预算（epochs/lr/可训练层等）

"""

import json
import os
import sys
import math  # [MOD-LR] 新增：用于判断 NaN
from typing import Dict, Any, Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


# =========================================================
# 0) 项目根目录定位 + 导入你们现有模块
# =========================================================

def find_project_root(start_dir: str) -> str:
    """从 start_dir 向上查找，直到找到包含 src/ 的目录作为项目根目录。"""
    cur = os.path.abspath(start_dir)
    while True:
        if os.path.isdir(os.path.join(cur, "src")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            raise RuntimeError(
                "无法定位项目根目录（未找到 src/）。请确认本脚本在项目目录内运行。"
            )
        cur = parent


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = find_project_root(THIS_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---- 你们的工程模块 ----
from src.train.dataset import build_dataset
from src.train.data_bridge import DataBridge
from src.model.spectral_backbone import SpectralOperator
from src.train.losses import WeightedHybridStressLoss

# ---- 实验工具库（本实验目录下） ----
# 让 exp2_utils 可被找到：把实验目录加入 sys.path
EXP_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from exp2_utils import (
    ensure_dir,
    now_ts,
    seed_everything,
    save_config,
    custom_collate,
    make_lofo_splits,
    load_fold_splits,
    compute_rel_l2,
)


# =========================================================
# 1) 实验配置（你只需要改这里）
# =========================================================
#
# 说明：你不喜欢 argparse，那我们就把所有可调参数集中在一个 CONFIG 里。
# 运行时直接：
#   python scripts/10_train_joint_ours.py
#
# 你只需要改：folds / seed / 输出目录 / 训练预算等。

CONFIG: Dict[str, Any] = {
    # --- 实验控制 ---
    "seed": 2024,
    # 你可以填一个 fold（例如 [5]），也可以一次跑 7 折（list(range(7)))。
    "folds": list(range(7)),
    # 输出目录：None 表示自动创建 runs/run_<timestamp>。
    # 你也可以写死，比如："/path/to/your/run_dir" 或 os.path.join(EXP_DIR, "runs", "debug")。
    "run_dir": "../../results",
    # 如果 splits 已存在，是否强制重建（一般 False，保证可复现）。
    "overwrite_splits": False,

    # --- 训练设置（只服务你们模型） ---
    "train": {
        # data
        "data_dir": os.path.join(PROJECT_ROOT, "data"),
        "device": "cuda" if torch.cuda.is_available() else "cpu",

        # model
        "k_can": 64,
        "k_geo": 128,
        "num_probes": 32,
        "ctx_dim": 256,
        "hidden_dim": 256,
        "num_res_blocks": 10,

        # budget（M3 必须固定）
        "epochs": 150,
        "batch_size": 1,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,

        # [MOD-LR] 新增：学习率自动调整（scheduler）配置
        # 说明：
        # - type="plateau"：根据 query 指标不再下降时自动降 lr（顶刊/工程里最常用、也最稳）
        # - monitor="query_rel_l2"：用 query_rel_l2 作为“要最小化”的指标（你们 M3 更关心泛化）
        # - 如果你想关闭自动调 lr，直接把 type 改成 "none"
        "scheduler": {
            "type": "plateau",          # "plateau" / "cosine" / "none"
            "monitor": "query_rel_l2",  # "query_rel_l2" / "query_loss"
            "mode": "min",
            "patience": 10,
            "factor": 0.5,
            "min_lr": 1e-6,
            "cooldown": 0,
            "threshold": 1e-4,
            "threshold_mode": "rel",
            "verbose": True,
            # 仅当 type="cosine" 时有意义（可先不管）
            "T_max": None,     # None 表示默认用 epochs
            "eta_min": 0.0,
        },

        # K-shot
        "k_shot": 5,
        "kshot_weight": 70.0,  # 仅对 support 样本加权（和你们 Stage-C 训练一致）

        # bookkeeping
        "eval_interval": 1,           # 每个 epoch 在 query 上评估一次（调试友好）
        "save_best_by": "rel_l2",    # "rel_l2" 或 "loss"
    },

    # --- 开关：你可以只训 K=0 或只训 K=5 ---
    "train_k0": False,
    "train_k5": True,
}


# =========================================================
# 2) 训练一个 setting（K=0 或 K=5）
# =========================================================

def build_model(cfg: Dict[str, Any]) -> SpectralOperator:
    model = SpectralOperator(
        k_can=cfg["k_can"],
        k_geo=cfg["k_geo"],
        num_probes=cfg["num_probes"],
        ctx_dim=cfg["ctx_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_res_blocks=cfg["num_res_blocks"],
    )

    # 推荐的小 trick：decoder head 零初始化（你们 Stage-C 脚本里也做了）
    try:
        if hasattr(model.decoder, "head") and hasattr(model.decoder.head[-1], "weight"):
            torch.nn.init.constant_(model.decoder.head[-1].weight, 0.0)
            torch.nn.init.constant_(model.decoder.head[-1].bias, 0.0)
            print("[Init] Applied zero-init to decoder head.")
    except Exception as e:
        print(f"[Init] Skip zero-init (decoder structure mismatch). err={e}")

    return model


@torch.no_grad()
def eval_on_loader(
    model: SpectralOperator,
    bridge: DataBridge,
    loader: DataLoader,
    device: str,
    criterion: WeightedHybridStressLoss,
) -> Tuple[float, float]:
    """在 Query（或任意 loader）上评估：返回 (avg_loss, avg_rel_l2)。"""
    model.eval()

    total_loss = 0.0
    total_rel = 0.0
    n = 0

    for batch in loader:
        (T_can, P_can), _, info_list = bridge.process_batch(batch)

        batch_evecs = torch.stack([info["evecs"] for info in info_list]).to(device)
        batch_C = torch.stack([info["C"] for info in info_list]).to(device)
        batch_S_true = torch.stack([info["S_true_phys"] for info in info_list]).to(device)

        S_pred, _ = model(T_can.to(device), P_can.to(device), batch_evecs, batch_C)

        loss, _ = criterion(S_pred, batch_S_true)
        total_loss += float(loss.item())

        # Rel-L2 按 batch 做一次（当前 batch_size 默认 1）
        total_rel += compute_rel_l2(S_pred, batch_S_true)
        n += 1

    if n == 0:
        return 0.0, 0.0

    return total_loss / n, total_rel / n


def _build_scheduler(optimizer: optim.Optimizer, cfg_train: Dict[str, Any]):
    """[MOD-LR] 新增：根据 CONFIG['train']['scheduler'] 创建 scheduler。"""
    sched_cfg = cfg_train.get("scheduler", {}) or {}
    stype = str(sched_cfg.get("type", "none")).lower()

    if stype == "none":
        return None, sched_cfg

    if stype == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(sched_cfg.get("mode", "min")),
            patience=int(sched_cfg.get("patience", 10)),
            factor=float(sched_cfg.get("factor", 0.5)),
            min_lr=float(sched_cfg.get("min_lr", 0.0)),
            cooldown=int(sched_cfg.get("cooldown", 0)),
            threshold=float(sched_cfg.get("threshold", 1e-4)),
            threshold_mode=str(sched_cfg.get("threshold_mode", "rel")),
            verbose=bool(sched_cfg.get("verbose", True)),
        )
        return scheduler, sched_cfg

    if stype == "cosine":
        T_max = sched_cfg.get("T_max", None)
        if T_max is None:
            T_max = int(cfg_train["epochs"])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(T_max),
            eta_min=float(sched_cfg.get("eta_min", 0.0)),
        )
        return scheduler, sched_cfg

    raise ValueError(f"Unknown scheduler.type={stype}. Use 'plateau'/'cosine'/'none'.")


def train_one_setting(
    cfg: Dict[str, Any],
    full_dataset,
    target_sec_id: int,
    train_indices,
    query_indices,
    out_dir: str,
    setting_name: str,
) -> None:
    """训练一个 setting（K=0 或 K=5）。

    Args:
      train_indices: 用于训练的样本 index（base 或 base+support）
      query_indices: 用于评估的样本 index（同 target sec 剩余工况）
      setting_name: "k0" 或 "k5"
    """
    ensure_dir(out_dir)

    device = cfg["device"]

    # --- DataLoader ---
    train_set = Subset(full_dataset, train_indices)
    query_set = Subset(full_dataset, query_indices)

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=custom_collate,
    )
    query_loader = DataLoader(
        query_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=custom_collate,
    )

    # --- Bridge & Model ---
    print("[Bridge] Initializing DataBridge (Stage A/B -> Stage C inputs)...")
    bridge = DataBridge(data_root=PROJECT_ROOT, device=device, lowpass_k=None)

    model = build_model(cfg).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    # [MOD-LR] 新增：创建 scheduler（plateau/cosine/none）
    scheduler, sched_cfg = _build_scheduler(optimizer, cfg)
    if scheduler is None:
        print("[LR] Scheduler: none (fixed lr)")
    else:
        print(f"[LR] Scheduler: {sched_cfg.get('type')} | monitor={sched_cfg.get('monitor', 'query_rel_l2')}")

    criterion = WeightedHybridStressLoss(
        alpha_mse=0.01,
        alpha_rel=0.0,
        alpha_shape=100.0,
        alpha_stats=0.0,
    ).to(device)

    # --- 记录训练过程（后续 summarize 会用） ---
    history = {
        "epoch": [],
        "train_loss": [],
        "query_loss": [],
        "query_rel_l2": [],
        "lr": [],
    }

    best_metric = float("inf")
    best_path = None

    # --- Training Loop ---
    print(f"\n[Train] setting={setting_name} | target_sec_id={target_sec_id} | train={len(train_set)} | query={len(query_set)}")

    for epoch in range(cfg["epochs"]):
        model.train()
        running = 0.0

        pbar = tqdm(train_loader, desc=f"{setting_name} Ep {epoch+1}/{cfg['epochs']} [Train]")

        for batch in pbar:
            optimizer.zero_grad()

            (T_can, P_can), _, info_list = bridge.process_batch(batch)

            batch_evecs = torch.stack([info["evecs"] for info in info_list]).to(device)
            batch_C = torch.stack([info["C"] for info in info_list]).to(device)
            batch_S_true = torch.stack([info["S_true_phys"] for info in info_list]).to(device)

            S_pred, _ = model(T_can.to(device), P_can.to(device), batch_evecs, batch_C)

            # --- K-shot 样本加权（仅 k5） ---
            weights = None
            if setting_name.lower() == "k5":
                # 在 train_set 里，凡 sec_id==target_sec_id 的样本就是 support
                batch_sec_ids = batch["sec_id"].to(device)
                weights = torch.ones(batch_sec_ids.shape[0], device=device)
                weights[batch_sec_ids == target_sec_id] = float(cfg["kshot_weight"])

            loss, loss_dict = criterion(S_pred, batch_S_true, weights=weights)
            loss.backward()

            if cfg.get("grad_clip", None) is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))

            optimizer.step()

            running += float(loss.item())
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "mse": f"{loss_dict['mse']:.4f}",
                "rel": f"{loss_dict['rel']:.4f}",
                "shape": f"{loss_dict['shape']:.4f}",
                "stats": f"{loss_dict['stats']:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        avg_train_loss = running / max(1, len(train_loader))

        # --- Eval on Query ---
        if (epoch + 1) % int(cfg.get("eval_interval", 1)) == 0:
            q_loss, q_rel = eval_on_loader(model, bridge, query_loader, device, criterion)
        else:
            q_loss, q_rel = float("nan"), float("nan")

        # [MOD-LR] 关键修改：在“拿到 q_loss/q_rel 之后”再做 scheduler.step()
        # - plateau：必须用 metric（比如 query_rel_l2 / query_loss），所以只能放在这里
        # - cosine：每个 epoch step 一次即可
        if scheduler is not None:
            stype = str(sched_cfg.get("type", "none")).lower()
            if stype == "plateau":
                monitor = str(sched_cfg.get("monitor", "query_rel_l2"))
                metric = q_rel if monitor == "query_rel_l2" else q_loss
                # 如果 eval_interval > 1，会出现 NaN，这种情况下跳过 step（否则会报错/或无意义）
                if not (isinstance(metric, float) and math.isnan(metric)):
                    scheduler.step(metric)
                else:
                    print("[LR] Skip scheduler.step() because monitored metric is NaN (eval_interval > 1).")
            else:
                # cosine / step 等非 plateau 的 scheduler
                scheduler.step()

        # --- Save history ---
        history["epoch"].append(int(epoch + 1))
        history["train_loss"].append(float(avg_train_loss))
        history["query_loss"].append(float(q_loss))
        history["query_rel_l2"].append(float(q_rel))
        # [MOD-LR] 记录“step 后”的 lr（即下一 epoch 将使用的 lr），便于你看到调整是否生效
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        # --- Select best ckpt ---
        metric_name = cfg.get("save_best_by", "rel_l2")
        cur_metric = q_rel if metric_name == "rel_l2" else q_loss

        if cur_metric == cur_metric:  # not NaN
            if cur_metric < best_metric:
                best_metric = cur_metric
                best_path = os.path.join(out_dir, "checkpoints", f"best_{setting_name}.pth")
                ensure_dir(os.path.dirname(best_path))
                torch.save(model.state_dict(), best_path)

        # 每个 epoch 都存 last（方便你调试/回溯）
        last_path = os.path.join(out_dir, "checkpoints", f"last_{setting_name}.pth")
        ensure_dir(os.path.dirname(last_path))
        torch.save(model.state_dict(), last_path)

        # 控制台 summary
        print(
            f"[Epoch {epoch+1:03d}] train_loss={avg_train_loss:.6f} | "
            f"query_loss={q_loss:.6f} | query_rel_l2={q_rel:.6f} | "
            f"lr={optimizer.param_groups[0]['lr']:.3e} | best={best_metric:.6f}"
        )

    # --- 保存 history ---
    hist_path = os.path.join(out_dir, "metrics", f"history_{setting_name}.json")
    ensure_dir(os.path.dirname(hist_path))
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"[Done] setting={setting_name} | best_ckpt={best_path}")


def main() -> None:
    # -------------------------
    # 0) 读取配置
    # -------------------------
    exp_cfg = CONFIG
    seed = int(exp_cfg.get("seed", 2024))
    folds = [int(x) for x in exp_cfg.get("folds", [0])]
    train_k0_on = bool(exp_cfg.get("train_k0", True))
    train_k5_on = bool(exp_cfg.get("train_k5", True))

    seed_everything(seed)

    # 训练配置（device / 超参）
    cfg: Dict[str, Any] = dict(exp_cfg.get("train", {}))

    # -------------------------
    # 1) 输出目录
    # -------------------------
    if exp_cfg.get("run_dir", None) is None:
        run_dir = ensure_dir(os.path.join(EXP_DIR, "runs", f"run_{now_ts()}"))
    else:
        run_dir = ensure_dir(str(exp_cfg["run_dir"]))

    # 保存 config（便于复现 + 你回看）
    save_config(
        {
            "seed": seed,
            "folds": folds,
            "project_root": PROJECT_ROOT,
            "exp_dir": EXP_DIR,
            "config": exp_cfg,
        },
        save_dir=run_dir,
        filename="config.yaml",
    )

    # -------------------------
    # 2) 构建数据集
    # -------------------------
    print(f"[Data] Loading dataset from: {cfg.get('data_dir')}")
    full_dataset = build_dataset(cfg["data_dir"])
    print(f"[Data] total samples: {len(full_dataset)}")

    # -------------------------
    # 3) splits（一次生成，全实验复用）
    # -------------------------
    splits_dir = ensure_dir(os.path.join(run_dir, "splits"))
    need_make = bool(exp_cfg.get("overwrite_splits", False))
    if not need_make:
        for f in folds:
            if not os.path.exists(os.path.join(splits_dir, f"fold_{f:02d}")):
                need_make = True
                break

    if need_make:
        print("[Splits] generating LOFO splits ...")
        make_lofo_splits(
            dataset=full_dataset,
            splits_dir=splits_dir,
            k_shot=int(cfg.get("k_shot", 5)),
            seed=seed,
            overwrite=bool(exp_cfg.get("overwrite_splits", False)),
        )
    else:
        print("[Splits] found existing splits, will reuse.")

    # -------------------------
    # 4) 逐 fold 训练（K=0 与 K=5）
    # -------------------------
    for target_sec_id in folds:
        base_idx, support_idx, query_idx, meta = load_fold_splits(splits_dir, target_sec_id=target_sec_id)

        train_k0 = base_idx.tolist()
        train_k5 = base_idx.tolist() + support_idx.tolist()

        # 输出子目录（按 fold 组织；同一个 run_dir 内允许你一次跑多个 fold）
        fold_out = ensure_dir(os.path.join(run_dir, f"fold_{target_sec_id:02d}"))

        # 保存 meta 的拷贝（便于你查看 support/query 是否正确）
        with open(os.path.join(fold_out, "split_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        if train_k0_on:
            train_one_setting(
                cfg=cfg,
                full_dataset=full_dataset,
                target_sec_id=target_sec_id,
                train_indices=train_k0,
                query_indices=query_idx.tolist(),
                out_dir=fold_out,
                setting_name="k0",
            )

        if train_k5_on:
            train_one_setting(
                cfg=cfg,
                full_dataset=full_dataset,
                target_sec_id=target_sec_id,
                train_indices=train_k5,
                query_indices=query_idx.tolist(),
                out_dir=fold_out,
                setting_name="k5",
            )

        print(f"\n[Fold Done] fold={target_sec_id:02d} | seed={seed} | out={fold_out}")

    print(f"\n[All Done] run_dir={run_dir} | folds={folds} | seed={seed}")


if __name__ == "__main__":
    main()
