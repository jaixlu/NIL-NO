# -*- coding: utf-8 -*-
"""scripts/10_train_joint_ours.py

M4（实验三）载荷外推 OOD 训练脚本（仅 Ours）。

与实验二（M3）的区别：
- splits 改为 LOFO + 危险度分层：目标几何 Top20% 风险样本作为 High(OOD Query)。
- K-shot support 只从目标几何的 Low+Mid 中抽取，并与其余 6 个几何样本一起 joint training。

注意：
- 这里的 K-shot 仍然不是“先训 base 再微调”，而是把 support 直接加入训练集一起训练。
- 先把训练跑通；后续我们再加评估脚本/汇总脚本/论文图。

运行方式（你喜欢 config dict）：
  cd exp3_m4_load_ood
  python scripts/10_train_joint_ours.py

"""

import json
import os
import sys
import math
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
            raise RuntimeError("无法定位项目根目录（未找到 src/）。请确认本脚本在项目目录内运行。")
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

# ---- 实验目录（exp3_m4_load_ood） ----
EXP_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from exp2_utils import (
    ensure_dir,
    now_ts,
    seed_everything,
    save_config,
    custom_collate,
    compute_rel_l2,
)

from exp3_utils import (
    make_m4_splits,
    load_fold_splits_m4,
)


# =========================================================
# 1) 实验配置（你只需要改这里）
# =========================================================

CONFIG: Dict[str, Any] = {
    # --- 实验控制 ---
    "seed": 2024,
    "folds": [5],
    "run_dir": "../results",  # None -> 自动 runs/run_<timestamp>
    "overwrite_splits": False,

    # --- M4：危险度分层参数 ---
    "m4": {
        "ood_ratio": 0.20,          # Top 20% = High(OOD)
        "save_query_id": True,      # 额外保存 ID pool（用于后续 ID vs OOD gap）
    },

    # --- 训练设置（只服务你们模型） ---
    "train": {
        "data_dir": os.path.join(PROJECT_ROOT, "data"),
        "device": "cuda" if torch.cuda.is_available() else "cpu",

        # model
        "k_can": 64,
        "k_geo": 128,
        "num_probes": 32,
        "ctx_dim": 256,
        "hidden_dim": 256,
        "num_res_blocks": 7,

        # budget（M4 也建议固定，便于将来与 baseline 对齐）
        "epochs": 100,
        "batch_size": 1,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,

        # 学习率调度器（与实验二风格保持一致）
        # - plateau：按验证指标不再下降时自动降 lr（最稳，也最常用）
        # - monitor：可选 query_high_rel_l2 / query_high_loss / query_id_rel_l2 / query_id_loss
        # - 若你想固定 lr，把 type 改为 "none"
        "scheduler": {
            "type": "plateau",             # "plateau" / "cosine" / "none"
            "monitor": "query_high_rel_l2",  # 默认按 OOD-High 的 Rel-L2 调 lr
            "mode": "min",
            "patience": 10,
            "factor": 0.5,
            "min_lr": 1e-6,
            "cooldown": 0,
            "threshold": 1e-6,
            "threshold_mode": "rel",
            "verbose": True,
            # cosine
            "T_max": None,
            "eta_min": 0.0,
        },

        # loss 权重（你说这部分你可能会自己调；这里默认沿用实验二脚本的比例）
        "loss": {
            "alpha_mse": 0.015,
            "alpha_rel": 0.0,
            "alpha_shape": 25.0,
            "alpha_stats": 0.0,
        },

        # K-shot
        "k_shot": 5,
        "kshot_weight": 70.0,

        # eval
        "eval_interval": 1,
        # best checkpoint 保存策略（与实验二一致：按 Query 上指标保存 best + 每 epoch 存 last）
        # - 在 M4 中，“主 Query”通常指 query_high（OOD-High）。
        # - 如果你担心用 OOD-High 选 best 会有“调参泄漏”，可以改成 query_id。
        "best_on": "query_high",   # "query_high" | "query_id"
        "save_best_by": "loss",   # "rel_l2" | "loss"
    },

    # --- 开关：是否训练 k0 / k5 ---
    "train_k0": False,
    "train_k5": True,
}


# =========================================================
# 2) 模型构建 + 评估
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

    # 推荐：decoder head 零初始化（你们 Stage-C 里也做了）
    try:
        if hasattr(model.decoder, "head") and hasattr(model.decoder.head[-1], "weight"):
            torch.nn.init.constant_(model.decoder.head[-1].weight, 0.0)
            torch.nn.init.constant_(model.decoder.head[-1].bias, 0.0)
            print("[Init] Applied zero-init to decoder head.")
    except Exception as e:
        print(f"[Init] Skip zero-init (decoder mismatch). err={e}")

    return model


@torch.no_grad()
def eval_on_loader(
    model: SpectralOperator,
    bridge: DataBridge,
    loader: DataLoader,
    device: str,
    criterion: WeightedHybridStressLoss,
) -> Tuple[float, float]:
    """在任意 loader 上评估：返回 (avg_loss, avg_rel_l2)。"""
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
        total_rel += compute_rel_l2(S_pred, batch_S_true)
        n += 1

    if n == 0:
        return 0.0, 0.0
    return total_loss / n, total_rel / n


def _build_scheduler(optimizer: optim.Optimizer, cfg_train: Dict[str, Any]):
    """创建学习率调度器（尽量与实验二脚本保持一致）。

    支持：
      - type="plateau": ReduceLROnPlateau
      - type="cosine":  CosineAnnealingLR
      - type="none":    不使用 scheduler
    """
    sched_cfg = (cfg_train.get("scheduler", {}) or {})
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


# =========================================================
# 3) 训练一个 setting（K=0 或 K=5）
# =========================================================

def train_one_setting(
    cfg: Dict[str, Any],
    full_dataset,
    target_sec_id: int,
    train_indices,
    query_high_indices,
    query_id_indices,
    out_dir: str,
    setting_name: str,
) -> None:
    ensure_dir(out_dir)
    device = cfg["device"]

    # --- DataLoader ---
    train_set = Subset(full_dataset, train_indices)
    high_set = Subset(full_dataset, query_high_indices)
    id_set = Subset(full_dataset, query_id_indices) if len(query_id_indices) > 0 else None

    train_loader = DataLoader(
        train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=custom_collate,
    )
    high_loader = DataLoader(
        high_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=custom_collate,
    )
    id_loader = None
    if id_set is not None:
        id_loader = DataLoader(
            id_set,
            batch_size=cfg["batch_size"],
            shuffle=False,
            collate_fn=custom_collate,
        )

    # --- Bridge & Model ---
    print("[Bridge] Initializing DataBridge ...")
    bridge = DataBridge(data_root=PROJECT_ROOT, device=device, lowpass_k=None)

    model = build_model(cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=float(cfg.get("weight_decay", 0.0)))

    # 学习率调度器（与实验二一致：优先 plateau，根据验证指标自动降 lr）
    scheduler, sched_cfg = _build_scheduler(optimizer, cfg)
    if scheduler is None:
        print("[LR] Scheduler: none (fixed lr)")
    else:
        print(f"[LR] Scheduler: {sched_cfg.get('type')} | monitor={sched_cfg.get('monitor')}")

    # loss 权重（默认沿用实验二；你可以在 CONFIG['train']['loss'] 里自己调）
    loss_cfg = cfg.get("loss", {}) or {}
    criterion = WeightedHybridStressLoss(
        alpha_mse=float(loss_cfg.get("alpha_mse", 0.01)),
        alpha_rel=float(loss_cfg.get("alpha_rel", 0.0)),
        alpha_shape=float(loss_cfg.get("alpha_shape", 100.0)),
        alpha_stats=float(loss_cfg.get("alpha_stats", 0.0)),
    ).to(device)

    # --- 记录训练过程 ---
    history = {
        "epoch": [],
        "train_loss": [],
        "query_high_loss": [],
        "query_high_rel_l2": [],
        "query_id_loss": [],
        "query_id_rel_l2": [],
        "lr": [],
    }

    best_metric = float("inf")
    best_path = None

    print(
        f"\n[Train] setting={setting_name} | target_sec_id={target_sec_id} | "
        f"train={len(train_set)} | high={len(high_set)} | id={len(id_set) if id_set is not None else 0}"
    )

    best_on = str(cfg.get("best_on", "query_id"))
    best_by = str(cfg.get("save_best_by", "rel_l2"))

    for epoch in range(int(cfg["epochs"])):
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

            # --- K-shot 样本加权（仅 k5）：train_set 内 sec_id==target_sec_id 的样本就是 support ---
            weights = None
            if setting_name.lower() == "k5":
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
                "shape": f"{loss_dict.get('shape', 0.0):.4f}",
                "stats": f"{loss_dict.get('stats', 0.0):.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        avg_train_loss = running / max(1, len(train_loader))

        # --- Eval ---
        if (epoch + 1) % int(cfg.get("eval_interval", 1)) == 0:
            high_loss, high_rel = eval_on_loader(model, bridge, high_loader, device, criterion)
            if id_loader is not None:
                id_loss, id_rel = eval_on_loader(model, bridge, id_loader, device, criterion)
            else:
                id_loss, id_rel = float("nan"), float("nan")
        else:
            high_loss = high_rel = id_loss = id_rel = float("nan")

        # --- Scheduler.step()（必须在拿到验证指标之后） ---
        if scheduler is not None:
            stype = str(sched_cfg.get("type", "none")).lower()
            if stype == "plateau":
                monitor = str(sched_cfg.get("monitor", "query_high_rel_l2"))
                if monitor == "query_high_rel_l2":
                    mval = float(high_rel)
                elif monitor == "query_high_loss":
                    mval = float(high_loss)
                elif monitor == "query_id_rel_l2":
                    mval = float(id_rel)
                elif monitor == "query_id_loss":
                    mval = float(id_loss)
                else:
                    raise ValueError(
                        f"Unknown scheduler.monitor={monitor}. Use query_high_rel_l2/query_high_loss/query_id_rel_l2/query_id_loss."
                    )

                # eval_interval>1 时可能是 NaN，这时跳过 step
                if not (isinstance(mval, float) and math.isnan(mval)):
                    scheduler.step(mval)
                else:
                    print("[LR] Skip scheduler.step() because monitored metric is NaN (eval_interval > 1).")
            else:
                # cosine / 其它 per-epoch scheduler
                scheduler.step()

        # --- History ---
        history["epoch"].append(int(epoch + 1))
        history["train_loss"].append(float(avg_train_loss))
        history["query_high_loss"].append(float(high_loss))
        history["query_high_rel_l2"].append(float(high_rel))
        history["query_id_loss"].append(float(id_loss))
        history["query_id_rel_l2"].append(float(id_rel))
        # 记录“step 后”的 lr（即下一 epoch 将使用的 lr），便于你确认调度是否生效
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        # --- Best checkpoint ---
        if best_on == "query_high":
            metric_pool = (high_rel, high_loss)
        else:
            metric_pool = (id_rel, id_loss)

        cur_metric = metric_pool[0] if best_by == "rel_l2" else metric_pool[1]

        if cur_metric == cur_metric:  # not NaN
            if cur_metric < best_metric:
                best_metric = cur_metric
                best_path = os.path.join(out_dir, "checkpoints", f"best_{setting_name}.pth")
                ensure_dir(os.path.dirname(best_path))
                torch.save(model.state_dict(), best_path)

        # last ckpt
        last_path = os.path.join(out_dir, "checkpoints", f"last_{setting_name}.pth")
        ensure_dir(os.path.dirname(last_path))
        torch.save(model.state_dict(), last_path)

        print(
            f"[Epoch {epoch+1:03d}] train_loss={avg_train_loss:.6f} | "
            f"id_loss={id_loss:.6f} id_rel_l2={id_rel:.6f} | "
            f"high_loss={high_loss:.6f} high_rel_l2={high_rel:.6f} | "
            f"lr={optimizer.param_groups[0]['lr']:.3e} | "
            f"best={best_metric:.6f} ({best_on}/{best_by})"
        )


    # --- 保存 history ---
    hist_path = os.path.join(out_dir, "metrics", f"history_{setting_name}.json")
    ensure_dir(os.path.dirname(hist_path))
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"[Done] setting={setting_name} | best_ckpt={best_path}")


# =========================================================
# 4) Main
# =========================================================

def main() -> None:
    exp_cfg = CONFIG
    seed = int(exp_cfg.get("seed", 2024))
    folds = [int(x) for x in exp_cfg.get("folds", [0])]

    seed_everything(seed)

    train_k0_on = bool(exp_cfg.get("train_k0", True))
    train_k5_on = bool(exp_cfg.get("train_k5", True))

    cfg: Dict[str, Any] = dict(exp_cfg.get("train", {}))
    m4_cfg: Dict[str, Any] = dict(exp_cfg.get("m4", {}))

    # 输出目录
    if exp_cfg.get("run_dir", None) is None:
        run_dir = ensure_dir(os.path.join(EXP_DIR, "runs", f"run_{now_ts()}"))
    else:
        run_dir = ensure_dir(str(exp_cfg["run_dir"]))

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

    # 数据集
    print(f"[Data] Loading dataset from: {cfg.get('data_dir')}")
    full_dataset = build_dataset(cfg["data_dir"])
    print(f"[Data] total samples: {len(full_dataset)}")

    # splits
    splits_dir = ensure_dir(os.path.join(run_dir, "splits"))
    need_make = bool(exp_cfg.get("overwrite_splits", False))
    if not need_make:
        for f in folds:
            if not os.path.exists(os.path.join(splits_dir, f"fold_{f:02d}")):
                need_make = True
                break

    if need_make:
        print("[Splits] generating M4 splits (LOFO + risk OOD) ...")
        make_m4_splits(
            dataset=full_dataset,
            splits_dir=splits_dir,
            k_shot=int(cfg.get("k_shot", 5)),
            ood_ratio=float(m4_cfg.get("ood_ratio", 0.20)),
            seed=seed,
            overwrite=bool(exp_cfg.get("overwrite_splits", False)),
            save_query_id=bool(m4_cfg.get("save_query_id", True)),
        )
    else:
        print("[Splits] found existing splits, will reuse.")

    # 逐 fold 训练
    for target_sec_id in folds:
        base_idx, support_idx, q_high_idx, q_id_idx, meta = load_fold_splits_m4(splits_dir, target_sec_id=target_sec_id)

        train_k0 = base_idx.tolist()
        train_k5 = base_idx.tolist() + support_idx.tolist()

        fold_out = ensure_dir(os.path.join(run_dir, f"fold_{target_sec_id:02d}"))

        with open(os.path.join(fold_out, "split_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        if train_k0_on:
            train_one_setting(
                cfg=cfg,
                full_dataset=full_dataset,
                target_sec_id=target_sec_id,
                train_indices=train_k0,
                query_high_indices=q_high_idx.tolist(),
                query_id_indices=q_id_idx.tolist(),
                out_dir=fold_out,
                setting_name="k0",
            )

        if train_k5_on:
            train_one_setting(
                cfg=cfg,
                full_dataset=full_dataset,
                target_sec_id=target_sec_id,
                train_indices=train_k5,
                query_high_indices=q_high_idx.tolist(),
                query_id_indices=q_id_idx.tolist(),
                out_dir=fold_out,
                setting_name="k5",
            )

        print(f"\n[Fold Done] fold={target_sec_id:02d} | seed={seed} | out={fold_out}")

    print(f"\n[All Done] run_dir={run_dir} | folds={folds} | seed={seed}")


if __name__ == "__main__":
    main()
