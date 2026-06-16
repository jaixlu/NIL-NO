# -*- coding: utf-8 -*-
"""
scripts/30_eval_query_geofno.py

实验三 / M4：载荷外推 OOD（Geo-FNO baseline）评估脚本
- 评估逻辑严格沿用实验二 Geo-FNO 的评估方式（逐样本推理 + EngineeringMetrics + best/worst 三联云图）
- 唯一关键变化：splits 读取方式（M4: query_high / query_id）+ 增加 Risk_Score/Risk_Pct

输出：
<run_dir>/
  fold_sec{sec}/
    metrics_m4/
      query_high_k5.csv
      query_id_k5.csv (若存在)
  figures_m4_eval_geofno/
    fold_sec{sec}/query_high/k5/best10_Rel_L2/*.png
    fold_sec{sec}/query_high/k5/worst10_Rel_L2/*.png
"""

from __future__ import annotations

import os
import re
import json
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from exp2_utils_geofno import (
    ensure_dir,
    seed_everything,
    load_section,
    load_json,
)

# 实验一论文级三联图 + 工程指标
from exp1_utils import EngineeringMetrics, visualize_worst_case

# 你们的 domination score（如果想做兜底）
try:
    from exp2_utils_geofno import calculate_domination_score
except Exception:
    calculate_domination_score = None  # type: ignore


# =========================================================
# 1) 手动配置
# =========================================================

CONFIG: Dict[str, Any] = {
    "run_dir": "../results/04.GeoFNO",
    "processed_root": "processed",

    # None -> 自动扫描 run_dir/Splits 下 fold_sec*
    "secs": None,

    # 评估哪些 setting
    "settings": ["k5"],

    # 评估哪些 query group（M4）
    "query_groups": ["query_high", "query_id"],

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "batch_size": 8,

    # checkpoint 选择：best/last/auto
    "ckpt_choice": "best",

    # 可视化
    "rank_metric": "Rel_L2",
    "num_best": 20,
    "num_worst": 10,
    "overwrite_fig": True,

    "overwrite_csv": True,
    "seed": 2024,
}


# =========================================================
# 2) helper
# =========================================================

def _find_fold_secs_from_splits(splits_dir: str) -> List[int]:
    secs: List[int] = []
    if not os.path.isdir(splits_dir):
        return secs
    for name in os.listdir(splits_dir):
        m = re.match(r"fold_sec(\d+)", name)
        if m:
            secs.append(int(m.group(1)))
    return sorted(set(secs))


def _find_ckpt(ckpt_dir: str, which: str = "auto") -> str:
    which = str(which).lower().strip()
    best_cand = [
        os.path.join(ckpt_dir, "best_model.pth"),
        os.path.join(ckpt_dir, "best.pth"),
        os.path.join(ckpt_dir, "best.pt"),
    ]
    last_cand = [
        os.path.join(ckpt_dir, "last_model.pth"),
        os.path.join(ckpt_dir, "last.pth"),
        os.path.join(ckpt_dir, "latest.pth"),
        os.path.join(ckpt_dir, "last.pt"),
    ]

    cand = best_cand if which == "best" else last_cand if which == "last" else (best_cand + last_cand)
    for p in cand:
        if os.path.isfile(p):
            return p

    files = sorted([fn for fn in os.listdir(ckpt_dir) if fn.endswith((".pth", ".pt"))])
    if files:
        return os.path.join(ckpt_dir, files[0])
    raise FileNotFoundError(f"No checkpoint found under: {ckpt_dir}")


def _sanitize_state_dict(sd: dict) -> dict:
    new = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        new[k] = v
    return new


def _build_model_and_load(ckpt_path: str, device: str):
    """
    Geo-FNO 训练 ckpt 通常为:
      {"model": state_dict, "iphi": state_dict, "modes":..., "width":...}
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    modes = int(ckpt.get("modes", 12)) if isinstance(ckpt, dict) else 12
    width = int(ckpt.get("width", 32)) if isinstance(ckpt, dict) else 32

    try:
        from model.geofno_v2_model import FNO2d, IPHI  # type: ignore
    except Exception:
        from geofno_v2_model import FNO2d, IPHI  # type: ignore

    model = FNO2d(modes, modes, width, in_channels=2, out_channels=1).to(device)
    iphi = IPHI(width=width, code_dim=8).to(device)

    if isinstance(ckpt, dict) and ("model" in ckpt):
        model_sd = _sanitize_state_dict(ckpt["model"])
        model.load_state_dict(model_sd, strict=True)
        if "iphi" in ckpt:
            iphi_sd = _sanitize_state_dict(ckpt["iphi"])
            iphi.load_state_dict(iphi_sd, strict=True)
    else:
        model.load_state_dict(_sanitize_state_dict(ckpt), strict=False)

    model.eval()
    iphi.eval()
    return model, iphi, {"modes": modes, "width": width}


def _load_query_pairs_m4(splits_dir: str, sec: int, qname: str) -> List[Dict[str, int]]:
    """
    M4 splits：run_dir/Splits/fold_sec{sec}/{qname}.json
    每个元素通常是 {"sec": sec_id, "idx": local_idx}
    """
    fold_dir = os.path.join(splits_dir, f"fold_sec{int(sec)}")
    p = os.path.join(fold_dir, f"{qname}.json")

    if not os.path.exists(p):
        return []

    obj = load_json(p)
    if isinstance(obj, dict) and "pairs" in obj:
        pairs = obj["pairs"]
    elif isinstance(obj, list):
        pairs = obj
    else:
        raise ValueError(f"Unrecognized split format: {p}")

    out: List[Dict[str, int]] = []
    for it in pairs:
        if not isinstance(it, dict):
            continue
        out.append({k: int(v) for k, v in it.items() if k in ["sec", "idx"]})
    return out


def _pairs_to_local_indices(pairs: List[Dict[str, int]], sec: int) -> List[int]:
    """
    关键修复：实验二/三 Geo-FNO splits 用的是 idx，不是 local_idx。
    """
    local = []
    for p in pairs:
        s = int(p.get("sec", sec))
        if s != int(sec):
            continue
        if "idx" in p:
            local.append(int(p["idx"]))
        elif "local_idx" in p:  # 兼容你可能的旧格式
            local.append(int(p["local_idx"]))
        else:
            raise KeyError(f"Split pair 缺少 idx/local_idx 字段：{p}")
    return local


def _load_risk_maps(splits_dir: str, sec: int) -> Tuple[Dict[int, int], Dict[int, float]]:
    """
    从 Splits/fold_sec{sec}/target_sorted_idx.npy + target_sorted_score.npy 读取
    返回 local_idx -> Risk_Score/Risk_Pct
    """
    fold_dir = os.path.join(splits_dir, f"fold_sec{int(sec)}")
    idx_path = os.path.join(fold_dir, "target_sorted_idx.npy")
    sc_path = os.path.join(fold_dir, "target_sorted_score.npy")

    if (not os.path.exists(idx_path)) or (not os.path.exists(sc_path)):
        return {}, {}

    sorted_idx = np.load(idx_path).astype(int).tolist()
    sorted_sc = np.load(sc_path).astype(int).tolist()

    n = len(sorted_idx)
    pos_by_idx = {int(g): i for i, g in enumerate(sorted_idx)}

    score_by: Dict[int, int] = {}
    pct_by: Dict[int, float] = {}
    for g, sc in zip(sorted_idx, sorted_sc):
        g = int(g)
        score_by[g] = int(sc)
        pct_by[g] = 0.0 if n <= 1 else 100.0 * (pos_by_idx[g] / (n - 1))
    return score_by, pct_by


# =========================================================
# 3) eval one (sec, setting, query_group)
# =========================================================

def eval_one_group(
    *,
    run_dir: str,
    processed_root: str,
    splits_dir: str,
    sec: int,
    setting: str,
    qname: str,
    device: str,
    batch_size: int,
    ckpt_choice: str,
    rank_metric: str,
    num_best: int,
    num_worst: int,
    overwrite_csv: bool,
    overwrite_fig: bool,
) -> Optional[str]:

    fold_dir = os.path.join(run_dir, f"fold_sec{sec}")
    setting_dir = os.path.join(fold_dir, setting)
    if not os.path.isdir(setting_dir):
        print(f"[Skip] missing setting dir: {setting_dir}")
        return None

    # 1) 读取 M4 splits（pairs 格式：sec/idx）
    pairs = _load_query_pairs_m4(splits_dir, sec, qname)
    query_local = _pairs_to_local_indices(pairs, sec)
    if len(query_local) == 0:
        print(f"[Skip] empty {qname} for fold_sec{sec}")
        return None

    # 2) load section data
    sec_data = load_section(processed_root, sec, device="cpu")
    rr = sec_data["rr"].cpu()             # (Ns,8)
    sigma_gt = sec_data["sigma"].cpu()    # (Ns,Np,1) physical
    mesh_uv = sec_data["mesh_uv"].cpu()   # (Ns,Np,2)
    nodes_xyz = sec_data.get("nodes", None)
    meta = sec_data.get("meta", {})
    cases = sec_data.get("cases", [str(i) for i in range(int(rr.shape[0]))])

    if nodes_xyz is None:
        # 如果你们 exp2_utils_geofno.load_section 没给 nodes，这里只能兜底用 uv 平面
        uvn = mesh_uv[0].numpy()
        nodes_xyz = np.concatenate([uvn, np.zeros((uvn.shape[0], 1), dtype=np.float64)], axis=1)

    # 3) risk maps（M4）
    risk_score_by, risk_pct_by = _load_risk_maps(splits_dir, sec)

    # 如果没有 risk maps，就兜底用 domination score（非必须）
    danger_scores = None
    if (len(risk_score_by) == 0) and (calculate_domination_score is not None):
        try:
            danger_scores = calculate_domination_score(rr.numpy())
        except Exception:
            danger_scores = None

    # 4) load norm + ckpt
    rr_norm_p = os.path.join(setting_dir, "rr_norm.pt")
    sg_norm_p = os.path.join(setting_dir, "sigma_norm.pt")
    if (not os.path.isfile(rr_norm_p)) or (not os.path.isfile(sg_norm_p)):
        raise FileNotFoundError(f"Missing norm files under {setting_dir}: rr_norm.pt / sigma_norm.pt")

    rr_norm = torch.load(rr_norm_p, map_location=device)
    sg_norm = torch.load(sg_norm_p, map_location=device)
    rr_mean, rr_std = rr_norm["rr_mean"].to(device), rr_norm["rr_std"].to(device)
    sigma_mean, sigma_std = sg_norm["sigma_mean"].to(device), sg_norm["sigma_std"].to(device)

    ckpt_dir = os.path.join(setting_dir, "Checkpoints")
    ckpt_path = _find_ckpt(ckpt_dir, which=ckpt_choice)
    model, iphi, _ = _build_model_and_load(ckpt_path, device=device)
    print(f"[Model] Loaded sec={sec} setting={setting} q={qname} ckpt={ckpt_path}")

    # 5) dataloader
    rr_n_all = (rr.to(device) - rr_mean) / rr_std
    tidx = torch.tensor(query_local, dtype=torch.long)

    ds = TensorDataset(rr_n_all.cpu()[tidx], sigma_gt[tidx], mesh_uv[tidx])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # 6) infer + metrics
    rows: List[Dict[str, Any]] = []
    ptr = 0

    for rr_b, sigma_b, mesh_b in tqdm(loader, desc=f"[Eval] sec={sec} {qname} {setting}", ncols=120):
        bs = int(rr_b.shape[0])
        rr_b = rr_b.to(device)
        mesh_b = mesh_b.to(device)
        sigma_b = sigma_b.to(device)  # physical GT

        with torch.no_grad():
            pred_n = model(mesh_b, code=rr_b, iphi=iphi)    # normalized pred
            pred = pred_n * sigma_std + sigma_mean          # decode -> physical

        pred_np = pred.detach().cpu().numpy()
        gt_np = sigma_b.detach().cpu().numpy()

        for i in range(bs):
            local_idx = int(query_local[ptr + i])
            case_name = str(cases[local_idx]) if local_idx < len(cases) else str(local_idx)

            met = EngineeringMetrics.compute(
                y_pred=pred_np[i].reshape(-1),
                y_true=gt_np[i].reshape(-1),
                nodes=np.asarray(nodes_xyz),
            )

            risk_score = int(risk_score_by.get(local_idx, 0))
            risk_pct = float(risk_pct_by.get(local_idx, 0.0))

            met.update({
                "Fold_Sec": int(sec),
                "Setting": str(setting),
                "Query_Group": str(qname),
                "Local_Idx": int(local_idx),
                "Case": case_name,
                "Risk_Score": risk_score,
                "Risk_Pct": risk_pct,
                # 兼容旧字段：如果你后面总结脚本还看 Danger_Score，也不会炸
                "Danger_Score": float(risk_score) if risk_score != 0 else (float(danger_scores[local_idx]) if danger_scores is not None else 0.0),
            })
            rows.append(met)

        ptr += bs

    df = pd.DataFrame(rows)

    # 7) save CSV（实验三标准：metrics_m4）
    metrics_dir = ensure_dir(os.path.join(fold_dir, "metrics_m4"))
    out_csv = os.path.join(metrics_dir, f"{qname}_{setting}.csv")
    if (not overwrite_csv) and os.path.exists(out_csv):
        print(f"[Skip CSV] exists: {out_csv}")
    else:
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[OK] saved: {out_csv} (n={len(df)})")

    # 8) qualitative best/worst（三联图严格复用 exp1_utils）
    if rank_metric not in df.columns:
        print(f"[Warn] rank_metric='{rank_metric}' not found, skip qualitative.")
        return out_csv

    fig_root = ensure_dir(os.path.join(run_dir, "figures_m4_eval_geofno"))
    out_fig_dir = ensure_dir(os.path.join(fig_root, f"fold_sec{sec}", qname, setting))

    best_dir = ensure_dir(os.path.join(out_fig_dir, f"best{num_best}_{rank_metric}"))
    worst_dir = ensure_dir(os.path.join(out_fig_dir, f"worst{num_worst}_{rank_metric}"))

    df_rank = df.sort_values(rank_metric, ascending=True).reset_index(drop=True)
    df_best = df_rank.head(int(num_best))
    df_worst = df_rank.tail(int(num_worst)).sort_values(rank_metric, ascending=False)

    # 为了画图，只对少量 best/worst 再 forward 一次
    for tag, sub_df, out_dir in [("best", df_best, best_dir), ("worst", df_worst, worst_dir)]:
        for _, r in sub_df.iterrows():
            local_idx = int(r["Local_Idx"])
            case_name = str(r.get("Case", local_idx))
            safe_case = re.sub(r"[^0-9a-zA-Z_\-]+", "_", case_name)

            save_path = os.path.join(out_dir, f"{tag}_{rank_metric}_{local_idx:05d}_{safe_case}.png")
            if (not overwrite_fig) and os.path.isfile(save_path):
                continue

            y_true = sigma_gt[local_idx].numpy().reshape(-1)

            with torch.no_grad():
                rr1 = rr_n_all[local_idx: local_idx + 1].to(device)
                mesh1 = mesh_uv[local_idx: local_idx + 1].to(device)
                pred_n1 = model(mesh1, code=rr1, iphi=iphi)
                pred1 = (pred_n1 * sigma_std + sigma_mean).detach().cpu().numpy().reshape(-1)

            metrics_dict = {k: float(r[k]) for k in [
                "Rel_L2", "E_max", "P95", "Top1_MAE", "Max_Stress_Rel_Err", "Peak_Loc_Err"
            ] if k in r.index}
            metrics_dict["Sec_ID"] = int(sec)
            metrics_dict["Query_Group"] = str(qname)
            metrics_dict["Setting"] = str(setting)

            visualize_worst_case(
                nodes=np.asarray(nodes_xyz),
                y_true=y_true,
                y_pred=pred1,
                danger_score=float(r.get("Risk_Score", r.get("Danger_Score", 0.0))),
                metrics=metrics_dict,
                save_path=save_path,
            )

    return out_csv


# =========================================================
# 4) main
# =========================================================

def main(cfg: Dict[str, Any] | None = None) -> None:
    if cfg is None:
        cfg = CONFIG

    seed_everything(int(cfg.get("seed", 2024)))

    run_dir = os.path.abspath(str(cfg["run_dir"]))
    processed_root = os.path.abspath(str(cfg["processed_root"]))
    device = str(cfg.get("device", "cpu"))

    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir not found: {run_dir}")
    if not os.path.isdir(processed_root):
        raise FileNotFoundError(f"processed_root not found: {processed_root}")

    # Splits 目录兼容大小写
    splits_dir = os.path.join(run_dir, "Splits")
    if not os.path.isdir(splits_dir):
        splits_dir = os.path.join(run_dir, "splits")
    if not os.path.isdir(splits_dir):
        raise FileNotFoundError(f"找不到 Splits/splits 目录：{run_dir}")

    secs = cfg.get("secs", None)
    if secs is None:
        secs = _find_fold_secs_from_splits(splits_dir)
    secs = [int(s) for s in secs]
    if len(secs) == 0:
        raise ValueError(f"未发现 fold_secX：请检查 {splits_dir}")

    settings = [str(x) for x in cfg.get("settings", ["k0", "k5"])]
    query_groups = [str(x) for x in cfg.get("query_groups", ["query_high"])]

    print(f"[Eval][Geo-FNO][M4] run_dir={run_dir}")
    print(f"[Eval][Geo-FNO][M4] processed_root={processed_root}")
    print(f"[Eval][Geo-FNO][M4] secs={secs} settings={settings} groups={query_groups} device={device}")

    for sec in secs:
        for setting in settings:
            for qname in query_groups:
                eval_one_group(
                    run_dir=run_dir,
                    processed_root=processed_root,
                    splits_dir=splits_dir,
                    sec=int(sec),
                    setting=str(setting),
                    qname=str(qname),
                    device=device,
                    batch_size=int(cfg.get("batch_size", 8)),
                    ckpt_choice=str(cfg.get("ckpt_choice", "best")),
                    rank_metric=str(cfg.get("rank_metric", "Rel_L2")),
                    num_best=int(cfg.get("num_best", 10)),
                    num_worst=int(cfg.get("num_worst", 10)),
                    overwrite_csv=bool(cfg.get("overwrite_csv", True)),
                    overwrite_fig=bool(cfg.get("overwrite_fig", True)),
                )

        print(f"\n[Fold Done] fold_sec{sec}")

    print("\n[Done] Geo-FNO M4 evaluation finished.")


if __name__ == "__main__":
    main()
