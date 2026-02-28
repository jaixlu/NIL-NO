# -*- coding: utf-8 -*-
"""
scripts/30_eval_query_ours.py

实验三 / M4：载荷外推 OOD 评估脚本（仅 Ours）

核心功能：
1) 读取训练 run_dir 下的 splits（M4）：
   - query_high_idx.npy: 高风险 Top20%（OOD-High Query）
   - query_id_idx.npy:   Low+Mid 去掉 support 的剩余（ID Query，可选）
2) 对每个 fold、每个 setting（k0/k5）分别推理并输出 per-sample CSV：
   - fold_XX/metrics/query_high_k5.csv
   - fold_XX/metrics/query_id_k5.csv（若存在）
3) 对指定 group（默认只对 query_high）输出：
   - 10 个最好工况 + 10 个最差工况
   - 每个工况输出三联云图（GT/Pred/Error），严格复用实验一 visualize_worst_case 的风格

依赖：
- 你们项目代码：src/train/dataset.py, src/train/data_bridge.py, src/model/spectral_backbone.py
- 实验工具：exp3_utils.py（load_fold_splits_m4）, exp1_utils.py（EngineeringMetrics + visualize_worst_case）
"""

from __future__ import annotations

import os
import sys
import csv
import json
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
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

# ---- 你们工程模块 ----
from src.train.dataset import build_dataset
from src.train.data_bridge import DataBridge
from src.model.spectral_backbone import SpectralOperator

# ---- 实验目录（exp3） ----
EXP_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from exp2_utils import ensure_dir, seed_everything, custom_collate

from exp3_utils import load_fold_splits_m4

# 指标与云图：严格复用实验一
try:
    from exp1_utils import EngineeringMetrics, visualize_worst_case
except Exception as e:
    raise ImportError(
        "找不到 exp1_utils.py（或其中的 EngineeringMetrics / visualize_worst_case）。\n"
        "请确保 exp1_utils.py 放在实验三目录同级（EXP_DIR）或可被 Python import 到。"
    ) from e


# =========================================================
# 1) 配置（你只需要改这里）
# =========================================================

CONFIG: Dict[str, Any] = {
    # 训练输出目录（非常关键！）
    # 例：.../results_exp3/run_xxx
    "run_dir": "../results",

    # 评估哪些 fold（默认自动从 run_dir/splits 里扫；你也可以手动指定）
    "folds": [5],   # None -> 自动扫描；或 [0,1,2...]

    # 评估哪些 setting
    "settings": ["k5"],

    # 评估哪些 query group
    "query_groups": ["query_high", "query_id"],

    # 数据与设备
    "data_dir": os.path.join(PROJECT_ROOT, "data"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    # 模型超参（尽量与训练一致；若你训练 config.yaml 可读，也可以改成自动读取）
    "model": {
        "k_can": 64,
        "k_geo": 128,
        "num_probes": 32,
        "ctx_dim": 256,
        "hidden_dim": 256,
        "num_res_blocks": 7,
    },

    # 可视化设置
    "viz": {
        "enabled": True,
        "viz_groups": ["query_high", "query_id"],   # 建议只对 OOD-High 输出云图
        "plot_settings": ["k5"],        # 只画 k5 的 best/worst（你也可加 "k0"）
        "rank_by": "Rel_L2",
        "num_best": 20,
        "num_worst": 1,
    },

    # 输出
    "overwrite_csv": True,
    "overwrite_fig": True,
    "seed": 2024,

    # 评估用哪个 ckpt：
    # - "best": 强制 best_{setting}.pth
    # - "last": 强制 last_{setting}.pth
    # - "auto": 优先 best，找不到再用 last（等同你现在的默认行为）
    "ckpt_tag": "best",
}


# =========================================================
# 2) 工具函数
# =========================================================

def _scan_folds_from_splits(splits_dir: str) -> List[int]:
    folds = []
    if not os.path.isdir(splits_dir):
        return folds
    for name in os.listdir(splits_dir):
        if name.startswith("fold_"):
            try:
                folds.append(int(name.split("_")[1]))
            except Exception:
                pass
    return sorted(folds)


def _build_model(model_cfg: Dict[str, Any], device: str) -> SpectralOperator:
    model = SpectralOperator(
        k_can=int(model_cfg["k_can"]),
        k_geo=int(model_cfg["k_geo"]),
        num_probes=int(model_cfg["num_probes"]),
        ctx_dim=int(model_cfg["ctx_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_res_blocks=int(model_cfg["num_res_blocks"]),
    ).to(device)
    model.eval()
    return model

def resolve_ckpt_path(fold_dir: str, setting: str, ckpt_tag: str) -> str:
    ckpt_tag = str(ckpt_tag).lower()
    ckpt_dir = os.path.join(fold_dir, "checkpoints")

    best_path = os.path.join(ckpt_dir, f"best_{setting}.pth")
    last_path = os.path.join(ckpt_dir, f"last_{setting}.pth")

    if ckpt_tag == "best":
        return best_path
    if ckpt_tag == "last":
        return last_path
    if ckpt_tag == "auto":
        return best_path if os.path.exists(best_path) else last_path

    raise ValueError(f"未知 ckpt_tag={ckpt_tag}，请用 'best' / 'last' / 'auto'")



@torch.no_grad()
def _infer_batch(model: SpectralOperator, bridge: DataBridge, batch: Dict[str, Any], device: str):
    """
    返回：
      S_pred: (B, N) torch.Tensor
      S_true: (B, N) torch.Tensor
      nodes_list: List[np.ndarray]  (每个样本的节点坐标)
      sec_ids, load_ids: (B,) tensor
    """
    (T_can, P_can), _, info_list = bridge.process_batch(batch)

    batch_evecs = torch.stack([info["evecs"] for info in info_list]).to(device)
    batch_C = torch.stack([info["C"] for info in info_list]).to(device)
    S_true = torch.stack([info["S_true_phys"] for info in info_list]).to(device)

    S_pred, _ = model(T_can.to(device), P_can.to(device), batch_evecs, batch_C)

    # nodes：尽量从 info_list 取；取不到再从 batch 里取
    nodes_list = []
    for i, info in enumerate(info_list):
        if "nodes" in info:
            nodes = info["nodes"]
            if isinstance(nodes, torch.Tensor):
                nodes = nodes.detach().cpu().numpy()
            nodes_list.append(np.asarray(nodes))
        else:
            # fallback：batch 里可能有 nodes
            if "nodes" in batch:
                nodes = batch["nodes"][i]
                if isinstance(nodes, torch.Tensor):
                    nodes = nodes.detach().cpu().numpy()
                nodes_list.append(np.asarray(nodes))
            else:
                nodes_list.append(None)

    sec_ids = batch["sec_id"] if "sec_id" in batch else None
    load_ids = batch["load_id"] if "load_id" in batch else None
    return S_pred, S_true, nodes_list, sec_ids, load_ids


def _load_risk_maps(splits_dir: str, fold: int) -> Tuple[Dict[int, int], Dict[int, float]]:
    """
    读取 splits/fold_XX 下的：
      - target_sorted_idx.npy
      - target_sorted_score.npy
    返回：
      score_by_idx: {global_idx -> risk_score(int)}
      pct_by_idx:   {global_idx -> risk_pct(float 0~100)}
    """
    fold_dir = os.path.join(splits_dir, f"fold_{fold:02d}")
    idx_path = os.path.join(fold_dir, "target_sorted_idx.npy")
    sc_path = os.path.join(fold_dir, "target_sorted_score.npy")

    score_by_idx: Dict[int, int] = {}
    pct_by_idx: Dict[int, float] = {}

    if (not os.path.exists(idx_path)) or (not os.path.exists(sc_path)):
        return score_by_idx, pct_by_idx

    sorted_idx = np.load(idx_path).astype(int).tolist()
    sorted_sc = np.load(sc_path).astype(int).tolist()

    n = len(sorted_idx)
    pos_by_idx = {int(g): i for i, g in enumerate(sorted_idx)}

    for g, sc in zip(sorted_idx, sorted_sc):
        g = int(g)
        score_by_idx[g] = int(sc)
        if n <= 1:
            pct_by_idx[g] = 0.0
        else:
            pct_by_idx[g] = 100.0 * (pos_by_idx[g] / (n - 1))
    return score_by_idx, pct_by_idx


@torch.no_grad()
def _infer_one_and_plot(
    dataset,
    model: SpectralOperator,
    bridge: DataBridge,
    device: str,
    global_idx: int,
    row_meta: Dict[str, Any],
    save_path: str,
):
    """
    对单个样本推理，并调用 visualize_worst_case 输出三联图（GT/Pred/Error + montage）。
    """
    ds = Subset(dataset, [global_idx])
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=custom_collate)
    batch = next(iter(loader))

    S_pred, S_true, nodes_list, _, _ = _infer_batch(model, bridge, batch, device)

    y_pred = S_pred[0].detach().cpu().numpy()
    y_true = S_true[0].detach().cpu().numpy()
    nodes = nodes_list[0]
    danger = float(row_meta.get("Risk_Score", 0.0))

    # visualize_worst_case 会输出：
    #   save_path（montage） + save_path_Gt/Pred/Err 三张单图
    visualize_worst_case(nodes, y_true, y_pred, danger, row_meta, save_path)


# =========================================================
# 3) 主流程：评估一个 fold + 一个 setting + 一个 query group
# =========================================================

def eval_one_group(
    *,
    dataset,
    bridge: DataBridge,
    model: SpectralOperator,
    device: str,
    fold: int,
    setting: str,
    qname: str,
    q_indices: List[int],
    score_by_idx: Dict[int, int],
    pct_by_idx: Dict[int, float],
    out_metrics_csv: str,
    out_fig_dir: str,
    viz_cfg: Dict[str, Any],
    overwrite_csv: bool,
    overwrite_fig: bool,
) -> List[Dict[str, Any]]:
    """
    返回 rows（每个样本一行 dict），并在需要时输出 best/worst 云图。
    """
    ensure_dir(os.path.dirname(out_metrics_csv))
    ensure_dir(out_fig_dir)

    if (not overwrite_csv) and os.path.exists(out_metrics_csv):
        print(f"[Skip CSV] exists: {out_metrics_csv}")
        return []

    subset = Subset(dataset, q_indices)
    loader = DataLoader(subset, batch_size=1, shuffle=False, collate_fn=custom_collate)

    rows: List[Dict[str, Any]] = []

    pbar = tqdm(loader, desc=f"[Eval] fold={fold:02d} {qname} {setting}", ncols=120)
    for i, batch in enumerate(pbar):
        global_idx = int(q_indices[i])  # loader 顺序与 q_indices 一致（shuffle=False）

        S_pred, S_true, nodes_list, sec_ids, load_ids = _infer_batch(model, bridge, batch, device)

        y_pred = S_pred[0].detach().cpu().numpy()
        y_true = S_true[0].detach().cpu().numpy()
        nodes = nodes_list[0]

        m = EngineeringMetrics.compute(y_pred=y_pred, y_true=y_true, nodes=nodes)

        sec_id = int(sec_ids[0].item()) if sec_ids is not None else -1
        load_id = int(load_ids[0].item()) if load_ids is not None else -1

        row = {
            "Fold": int(fold),
            "Setting": str(setting),
            "Query_Group": str(qname),
            "Global_Idx": int(global_idx),
            "Sec_ID": sec_id,
            "Load_ID": load_id,
            # 风险信息（用于 Fig6）
            "Risk_Score": int(score_by_idx.get(global_idx, 0)),
            "Risk_Pct": float(pct_by_idx.get(global_idx, 0.0)),
        }
        # 指标字段（至少包含论文表格要的 6 项）
        row.update(m)

        rows.append(row)

        pbar.set_postfix({
            "Rel_L2": f"{row.get('Rel_L2', 0.0):.4f}",
            "E_max": f"{row.get('E_max', 0.0):.2f}",
            "P95": f"{row.get('P95', 0.0):.2f}",
        })

    # 写 CSV
    if len(rows) > 0:
        # 统一列顺序：先 meta，再指标
        metric_keys = [k for k in rows[0].keys() if k not in ["Fold", "Setting", "Query_Group", "Global_Idx", "Sec_ID", "Load_ID", "Risk_Score", "Risk_Pct"]]
        fieldnames = ["Fold", "Setting", "Query_Group", "Global_Idx", "Sec_ID", "Load_ID", "Risk_Score", "Risk_Pct"] + metric_keys

        with open(out_metrics_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)

        print(f"[Saved CSV] {out_metrics_csv} | n={len(rows)}")

    # 可视化 best/worst
    if viz_cfg.get("enabled", True):
        if (qname in viz_cfg.get("viz_groups", [])) and (setting in viz_cfg.get("plot_settings", [])):
            rank_by = str(viz_cfg.get("rank_by", "Rel_L2"))
            num_best = int(viz_cfg.get("num_best", 10))
            num_worst = int(viz_cfg.get("num_worst", 10))

            # 过滤掉 NaN
            valid_rows = [r for r in rows if (rank_by in r) and np.isfinite(float(r[rank_by]))]
            valid_rows_sorted = sorted(valid_rows, key=lambda x: float(x[rank_by]))

            best_rows = valid_rows_sorted[:num_best]
            worst_rows = valid_rows_sorted[-num_worst:] if len(valid_rows_sorted) >= num_worst else valid_rows_sorted

            # best
            best_dir = os.path.join(out_fig_dir, qname, setting, f"best{len(best_rows)}_{rank_by}")
            worst_dir = os.path.join(out_fig_dir, qname, setting, f"worst{len(worst_rows)}_{rank_by}")
            ensure_dir(best_dir); ensure_dir(worst_dir)

            print(f"[Viz] {qname}/{setting} best={len(best_rows)} worst={len(worst_rows)} by {rank_by}")

            for r in best_rows:
                g = int(r["Global_Idx"])
                tag = f"idx{g}_sec{r['Sec_ID']}_load{r['Load_ID']}_{rank_by}{float(r[rank_by]):.4f}"
                save_path = os.path.join(best_dir, f"{tag}.png")
                if (not overwrite_fig) and os.path.exists(save_path):
                    continue
                _infer_one_and_plot(dataset, model, bridge, device, g, r, save_path)

            for r in worst_rows:
                g = int(r["Global_Idx"])
                tag = f"idx{g}_sec{r['Sec_ID']}_load{r['Load_ID']}_{rank_by}{float(r[rank_by]):.4f}"
                save_path = os.path.join(worst_dir, f"{tag}.png")
                if (not overwrite_fig) and os.path.exists(save_path):
                    continue
                _infer_one_and_plot(dataset, model, bridge, device, g, r, save_path)

    return rows


# =========================================================
# 4) Main
# =========================================================

def main() -> None:
    cfg = CONFIG
    seed_everything(int(cfg.get("seed", 2024)))

    run_dir = cfg.get("run_dir", None)
    if run_dir is None:
        raise ValueError("CONFIG['run_dir'] 不能为空：请指向你的训练输出目录（含 splits/ 和 fold_XX/）。")
    run_dir = os.path.abspath(run_dir)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir 不存在：{run_dir}")

    splits_dir = os.path.join(run_dir, "splits")
    if not os.path.isdir(splits_dir):
        raise FileNotFoundError(f"找不到 splits 目录：{splits_dir}")

    folds = cfg.get("folds", None)
    if folds is None:
        folds = _scan_folds_from_splits(splits_dir)
    folds = [int(x) for x in folds]
    if len(folds) == 0:
        raise ValueError(f"未发现 folds：请检查 {splits_dir} 下是否有 fold_XX 目录。")

    settings = [str(x) for x in cfg.get("settings", ["k0", "k5"])]
    query_groups = [str(x) for x in cfg.get("query_groups", ["query_high"])]

    device = str(cfg.get("device", "cpu"))
    data_dir = str(cfg.get("data_dir", os.path.join(PROJECT_ROOT, "data")))

    # 1) 数据集
    print(f"[Data] Loading dataset: {data_dir}")
    dataset = build_dataset(data_dir)
    print(f"[Data] total samples: {len(dataset)}")

    # 2) Bridge（推理阶段仍然需要）
    print("[Bridge] Initializing DataBridge ...")
    bridge = DataBridge(data_root=PROJECT_ROOT, device=device, lowpass_k=None)

    # 3) 输出根目录
    figs_root = ensure_dir(os.path.join(run_dir, "figures_m4_eval"))
    print(f"[Out] figures_root: {figs_root}")

    # 4) 主循环：fold -> setting -> query_group
    for fold in folds:
        fold_dir = os.path.join(run_dir, f"fold_{fold:02d}")
        if not os.path.isdir(fold_dir):
            print(f"[Skip] fold dir not found: {fold_dir}")
            continue

        # 读取 splits（M4）
        base_idx, support_idx, q_high, q_id, meta = load_fold_splits_m4(splits_dir=splits_dir, target_sec_id=fold)
        qmap = {
            "query_high": q_high.tolist(),
            "query_id": ([] if q_id is None else q_id.tolist()),
        }

        # 风险映射（用于 Fig6）
        score_by_idx, pct_by_idx = _load_risk_maps(splits_dir, fold)

        # 保存 split meta（便于你调试）
        ensure_dir(fold_dir)
        with open(os.path.join(fold_dir, "split_meta_eval.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        ckpt_tag = str(cfg.get("ckpt_tag", "auto"))

        for setting in settings:
            ckpt_path = resolve_ckpt_path(fold_dir, setting, ckpt_tag)

            if not os.path.exists(ckpt_path):
                print(f"[Skip] checkpoint not found for fold={fold:02d} setting={setting} tag={ckpt_tag}: {ckpt_path}")
                continue

            # 构建模型并加载权重
            model = _build_model(cfg["model"], device)
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state, strict=True)
            model.eval()
            print(f"[Model] Loaded: fold={fold:02d} setting={setting} tag={ckpt_tag} ckpt={ckpt_path}")

            metrics_dir = ensure_dir(os.path.join(fold_dir, "metrics_m4"))
            fig_dir = ensure_dir(os.path.join(figs_root, f"fold_{fold:02d}"))

            for qname in query_groups:
                q_indices = qmap.get(qname, [])
                if qname == "query_id" and len(q_indices) == 0:
                    print(f"[Skip] query_id empty for fold {fold:02d} (可能 splits 未保存 query_id)")
                    continue

                out_csv = os.path.join(metrics_dir, f"{qname}_{setting}.csv")
                eval_one_group(
                    dataset=dataset,
                    bridge=bridge,
                    model=model,
                    device=device,
                    fold=fold,
                    setting=setting,
                    qname=qname,
                    q_indices=q_indices,
                    score_by_idx=score_by_idx,
                    pct_by_idx=pct_by_idx,
                    out_metrics_csv=out_csv,
                    out_fig_dir=fig_dir,
                    viz_cfg=cfg.get("viz", {}),
                    overwrite_csv=bool(cfg.get("overwrite_csv", True)),
                    overwrite_fig=bool(cfg.get("overwrite_fig", True)),
                )

        print(f"\n[Fold Done] fold={fold:02d}")

    print(f"\n[All Done] run_dir={run_dir} | folds={folds} | settings={settings} | groups={query_groups}")


if __name__ == "__main__":
    main()
