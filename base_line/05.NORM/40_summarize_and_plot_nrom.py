# -*- coding: utf-8 -*-
"""
scripts/40_summarize_and_plot_nrom.py

实验三 / M4（载荷外推 OOD）——NROM baseline：汇总 + 论文级可视化（对齐 Ours 的 Exp3 标准）

【输入】(兼容两种评估输出路径；优先 Ours 标准)
A) Ours 标准（推荐）：
  run_dir/fold_XX/metrics_m4/
    query_high_k0.csv
    query_high_k5.csv
    query_id_k0.csv
    query_id_k5.csv

B) 当前 NROM eval 脚本默认（fold_sec + setting/eval）：
  run_dir/fold_secX/<setting>/eval/
    query_high_<setting>.csv
    query_id_<setting>.csv

每个 CSV 为“逐样本长表”，建议包含：
  Fold/Fold_ID, Setting, Query_Group, Global_Idx/Sample_Idx,
  Risk_Score, Risk_Pct,
  以及指标列：Rel_L2 / E_max / P95 / Top1_MAE / Max_Stress_Rel_Err / Peak_Loc_Err 等

【输出】（严格对齐 Ours 的 Exp3 目录与命名）
  run_dir/
    tables_m4/
      all_long_m4.csv
      Table_M4_mean_std_by_fold.csv
      Table_M4_mean_std_across_folds.csv
      Table_M4_query_high_mean_std_across_folds.csv
      Table_M4_query_id_mean_std_across_folds.csv
      Table_M4_kshot_gain_by_fold.csv
      Table_M4_kshot_gain_across_folds.csv
      Table_M4_id_vs_high_gap_by_fold.csv
      Table_M4_id_vs_high_gap_across_folds.csv

    figures_m4_summary/
      <query_group>/<setting>/
        <metric>_raincloud.png / ecdf / ridgeline / pointrange
      gain_curves/
      risk_error_curves/

【说明】
- 统计口径：先按 fold 求 mean/std，再“跨 folds”求 mean±std（避免样本量不一致导致加权偏置）
- 可视化：复用 exp2_pub_viz 的顶刊风格（Okabe-Ito 调色板 + raincloud/ecdf/ridgeline/pointrange）
- Exp3 额外：Risk–Error curve（用 exp3_viz_m4.plot_risk_error_curve），以及 K-shot gain 曲线

不使用 argparse：仅修改 CONFIG 即可运行。
"""

from __future__ import annotations

import os
import re
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 让能 import 到 exp2_pub_viz.py / exp3_viz_m4.py
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
import sys
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from exp2_pub_viz import (
    set_pub_style,
    plot_raincloud_by_group,
    plot_ecdf_by_group,
    plot_ridgeline_density,
    plot_pointrange_stats,
)

# 风险曲线工具（对齐 Ours 标准）
try:
    from exp3_viz_m4 import plot_risk_error_curve
except Exception:
    plot_risk_error_curve = None


# =========================================================
# 1) 配置（只需要改这里）
# =========================================================

CONFIG: Dict[str, object] = {
    # 训练输出目录（与 10_train_joint_nrom_exp3.py 的 run_dir 一致）
    "run_dir": "../results/05.NORM",

    # 评估组别 / setting
    "query_groups": ["query_high", "query_id"],   # 若 query_id 没有，会自动跳过
    "settings": ["k5"],                     # 建议两个都保留：gain 需要 k0 与 k5

    # 你想汇总/画图的指标列（必须与 eval 输出列名一致；不一致就用 metric_alias 映射）
    "metric_cols": [
        "Rel_L2",
        "E_max",
        "P95",
        "Top1_MAE",
        "Max_Stress_Rel_Err",
        "Peak_Loc_Err",
        "cosin",
    ],

    # 指标别名映射：key=标准列名，value=CSV 实际列名
    "metric_alias": {
        # "Max_Stress_Rel_Err": "MaxStressRelErr",
    },

    # y 轴坐标系（部分指标可设 log）
    "yscale": {
        "Rel_L2": "linear",
        "Max_Stress_Rel_Err": "linear",
        "Top1_MAE": "linear",
    },

    # folds：None -> 自动扫描 run_dir 下 fold_XX 或 fold_secX
    "folds": None,

    # x 轴显示：使用 Sec-? 标签（建议 True）
    "use_section_name": True,

    # 输出是否保存 pdf（论文矢量图）
    "save_pdf": False,

    # 兼容输入路径：
    # - 若你已经把 NROM eval 输出改为 Ours 标准，则放到 fold_XX/metrics_m4
    # - 否则走 fold_secX/<setting>/eval
    "metrics_subdir": "metrics_m4",

    # 输出目录（严格对齐 Ours 标准）
    "tables_dir": "tables_m4",
    "figures_dir": "figures_m4_summary",

    # 风险分箱（Fig6）
    "risk_bins": [80, 85, 90, 95, 100],
    "risk_curve_metrics": ["Rel_L2", "Max_Stress_Rel_Err"],

    # K-shot gain 图要画哪些指标（从 metric_cols 里挑）
    "gain_metrics": ["Rel_L2", "Max_Stress_Rel_Err"],

    # 图标题（可选，不填就用指标名）
    "title": {
        "Rel_L2": "Rel-L2",
        "Max_Stress_Rel_Err": "Max-stress relative error",
        "Top1_MAE": "Top-1% Hotspot MAE",
    },
}


# =========================================================
# 2) IO 辅助
# =========================================================

def _find_fold_dirs(run_dir: str) -> List[Tuple[int, str, str]]:
    """
    返回 [(fold_id, fold_path, fold_label), ...]
    兼容两种目录命名：
      - fold_XX
      - fold_secX
    fold_id 统一用 int；fold_label 默认 Sec-(id+1)（若 id 从 1 起则 Sec-id）
    """
    out: List[Tuple[int, str, str]] = []

    # fold_XX
    for name in os.listdir(run_dir):
        m = re.match(r"fold_(\d+)$", name)
        if m:
            fid = int(m.group(1))
            out.append((fid, os.path.join(run_dir, name), f"Sec-{fid+1}"))
    # fold_secX
    for name in os.listdir(run_dir):
        m = re.match(r"fold_sec(\d+)$", name)
        if m:
            sid = int(m.group(1))
            # sid 可能是 0~6 或 1~7，这里用最安全的“如果出现 0 则整体 +1”
            out.append((sid, os.path.join(run_dir, name), f"Sec-{sid+1}"))

    # 去重：同一个 fold_id 可能重复（如果同时存在两种目录），优先 fold_XX
    dedup: Dict[int, Tuple[int, str, str]] = {}
    for fid, fpath, flab in out:
        if fid not in dedup:
            dedup[fid] = (fid, fpath, flab)
        else:
            # 优先 fold_XX
            if os.path.basename(fpath).startswith("fold_"):
                dedup[fid] = (fid, fpath, flab)

    out2 = list(dedup.values())
    out2.sort(key=lambda x: x[0])

    # 如果 fold_id 从 1 开始，不要 Sec-(id+1)，改成 Sec-id（更符合论文命名）
    if out2:
        min_id = min(x[0] for x in out2)
        if min_id >= 1:
            out2 = [(fid, fpath, f"Sec-{fid}") for (fid, fpath, _) in out2]

    return out2


def _load_label_for_fold(fold_path: str, fold_id: int, default_label: str) -> str:
    """
    尝试读取 fold 目录里的 meta（可选），否则返回 default_label。
    这里兼容 Ours 的 split_meta.json / split_meta_eval.json。
    """
    for meta_name in ["split_meta.json", "split_meta_eval.json", "meta.json"]:
        meta_path = os.path.join(fold_path, meta_name)
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if "target_sec_id" in meta:
                    sec = int(meta["target_sec_id"])
                    # 同样做 +1 显示
                    return f"Sec-{sec+1}"
            except Exception:
                pass
    return default_label


def _load_per_sample_csv(
    fold_path: str,
    metrics_subdir: str,
    qname: str,
    setting: str,
) -> Optional[pd.DataFrame]:
    """
    兼容两种输入布局：
    A) fold_xx/metrics_m4/query_high_k5.csv
    B) fold_secX/k5/eval/query_high_k5.csv (文件名为 query_high_k5.csv 或 query_high_k5.csv)
       或 fold_secX/k5/eval/query_high_k5.csv (旧版：query_high_k5.csv)
    """
    # A) Ours 标准
    cand1 = os.path.join(fold_path, metrics_subdir, f"{qname}_{setting}.csv")
    if os.path.exists(cand1):
        df = pd.read_csv(cand1)
        df["__source_file__"] = os.path.relpath(cand1, os.path.dirname(fold_path))
        return df

    # B) NROM baseline 目录：fold_secX/<setting>/eval/{qname}_{setting}.csv
    cand2 = os.path.join(fold_path, setting, "eval", f"{qname}_{setting}.csv")
    if os.path.exists(cand2):
        df = pd.read_csv(cand2)
        df["__source_file__"] = os.path.relpath(cand2, os.path.dirname(fold_path))
        return df

    # 兼容极少数情况：eval/ 直接在 fold_dir 下
    cand3 = os.path.join(fold_path, "eval", f"{qname}_{setting}.csv")
    if os.path.exists(cand3):
        df = pd.read_csv(cand3)
        df["__source_file__"] = os.path.relpath(cand3, os.path.dirname(fold_path))
        return df

    return None


# =========================================================
# 3) 统计表格（与 Ours 标准一致）
# =========================================================

def _agg_by_fold_mean_std(df: pd.DataFrame, metric_cols: List[str]) -> pd.DataFrame:
    """
    输出：每个 (Query_Group, Setting, Fold_ID, Fold) 的 mean/std/n
    """
    gcols = ["Query_Group", "Setting", "Fold_ID", "Fold"]
    keep = [c for c in metric_cols if c in df.columns]

    rows = []
    for keys, sub in df.groupby(gcols):
        out = dict(zip(gcols, keys))
        out["n"] = int(len(sub))
        for c in keep:
            vals = sub[c].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            out[c + "_mean"] = float(np.mean(vals)) if vals.size else np.nan
            out[c + "_std"] = float(np.std(vals, ddof=0)) if vals.size else np.nan
        rows.append(out)

    return pd.DataFrame(rows)


def _agg_across_folds_mean_std(df_fold_stats: pd.DataFrame, metric_cols: List[str]) -> pd.DataFrame:
    """
    输入：按 fold 的 mean（列名 xxx_mean）
    输出：跨 folds 的 mean±std（用于论文表）
    """
    keep = [c for c in metric_cols if (c + "_mean") in df_fold_stats.columns]
    out_rows = []

    for (q, s), sub in df_fold_stats.groupby(["Query_Group", "Setting"]):
        out = {"Query_Group": q, "Setting": s, "num_folds": int(len(sub))}
        for c in keep:
            x = sub[c + "_mean"].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            out[c + "_mean_across_folds"] = float(np.mean(x)) if x.size else np.nan
            out[c + "_std_across_folds"] = float(np.std(x, ddof=0)) if x.size else np.nan
        out_rows.append(out)

    return pd.DataFrame(out_rows)


def _make_kshot_gain_tables(df_fold_stats: pd.DataFrame, metric_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    gain = k0 - k5（正值代表 k5 更好）
    """
    keep = [c for c in metric_cols if (c + "_mean") in df_fold_stats.columns]
    rows = []

    # per fold
    for (q, fold_id), sub in df_fold_stats.groupby(["Query_Group", "Fold_ID"]):
        sub_k0 = sub[sub["Setting"] == "k0"]
        sub_k5 = sub[sub["Setting"] == "k5"]
        if len(sub_k0) == 0 or len(sub_k5) == 0:
            continue

        r = {
            "Query_Group": q,
            "Fold_ID": int(fold_id),
            "Fold": sub_k0["Fold"].iloc[0],
        }
        for c in keep:
            k0 = float(sub_k0[c + "_mean"].iloc[0])
            k5 = float(sub_k5[c + "_mean"].iloc[0])
            r[c + "_gain(k0-k5)"] = k0 - k5
        rows.append(r)

    gain_cols = ["Query_Group", "Fold_ID", "Fold"] + [c + "_gain(k0-k5)" for c in keep]
    df_gain_by_fold = pd.DataFrame(rows, columns=gain_cols)

    if df_gain_by_fold.empty:
        df_gain_across_cols = (
            ["Query_Group", "num_folds"]
            + [c + "_gain_mean" for c in keep]
            + [c + "_gain_std" for c in keep]
        )
        df_gain_across = pd.DataFrame(columns=df_gain_across_cols)
        return df_gain_by_fold, df_gain_across

    # across folds
    rows2 = []
    for q, sub in df_gain_by_fold.groupby("Query_Group"):
        out = {"Query_Group": q, "num_folds": int(len(sub))}
        for c in keep:
            g = sub[c + "_gain(k0-k5)"].to_numpy(dtype=float)
            g = g[np.isfinite(g)]
            out[c + "_gain_mean"] = float(np.mean(g)) if g.size else np.nan
            out[c + "_gain_std"] = float(np.std(g, ddof=0)) if g.size else np.nan
        rows2.append(out)

    df_gain_across = pd.DataFrame(rows2)
    return df_gain_by_fold, df_gain_across


def _make_id_vs_high_gap_tables(df_fold_stats: pd.DataFrame, metric_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    gap = High - ID（正值代表 OOD 更差）
    """
    keep = [c for c in metric_cols if (c + "_mean") in df_fold_stats.columns]
    rows = []

    for (setting, fold_id), sub in df_fold_stats.groupby(["Setting", "Fold_ID"]):
        sub_high = sub[sub["Query_Group"] == "query_high"]
        sub_id = sub[sub["Query_Group"] == "query_id"]
        if len(sub_high) == 0 or len(sub_id) == 0:
            continue

        r = {
            "Setting": setting,
            "Fold_ID": int(fold_id),
            "Fold": sub_high["Fold"].iloc[0],
        }
        for c in keep:
            hi = float(sub_high[c + "_mean"].iloc[0])
            di = float(sub_id[c + "_mean"].iloc[0])
            r[c + "_gap(high-id)"] = hi - di
        rows.append(r)

    df_gap_by_fold = pd.DataFrame(rows)

    rows2 = []
    if not df_gap_by_fold.empty:
        for setting, sub in df_gap_by_fold.groupby(["Setting"]):
            out = {"Setting": setting, "num_folds": int(len(sub))}
            for c in keep:
                g = sub[c + "_gap(high-id)"].to_numpy(dtype=float)
                g = g[np.isfinite(g)]
                out[c + "_gap_mean"] = float(np.mean(g)) if g.size else np.nan
                out[c + "_gap_std"] = float(np.std(g, ddof=0)) if g.size else np.nan
            rows2.append(out)

    df_gap_across = pd.DataFrame(rows2)
    return df_gap_by_fold, df_gap_across


# =========================================================
# 4) 可视化：K-shot gain 曲线
# =========================================================

def _plot_kshot_gain_curve(
    df_gain_by_fold: pd.DataFrame,
    *,
    metric: str,
    query_group: str,
    out_png: str,
    out_pdf: Optional[str],
    title: str,
) -> None:
    """
    x：fold（Sec-1..）
    y：gain = k0 - k5（正值= k5 更好）
    """
    sub = df_gain_by_fold[df_gain_by_fold["Query_Group"] == query_group].copy()
    col = metric + "_gain(k0-k5)"
    if col not in sub.columns or len(sub) == 0:
        return

    sub = sub.sort_values("Fold_ID")
    x_labels = sub["Fold"].tolist()
    y = sub[col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.axhline(0.0, linestyle="--", linewidth=1.2, alpha=0.6)

    ax.plot(np.arange(len(y)), y, marker="o", linewidth=2.0)
    ax.set_xticks(np.arange(len(y)))
    ax.set_xticklabels(x_labels, rotation=15, ha="right")

    ax.set_xlabel("Section / Fold")
    ax.set_ylabel(f"Gain (k0 - k5) on {metric}")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# 5) 主逻辑（与 Ours 标准一致）
# =========================================================

def main() -> None:
    run_dir = os.path.abspath(str(CONFIG["run_dir"]))
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir not found: {run_dir}")

    query_groups = [str(x) for x in CONFIG.get("query_groups", ["query_high"])]
    settings = [str(x) for x in CONFIG.get("settings", ["k5"])]

    metric_cols = [str(x) for x in CONFIG.get("metric_cols", ["Rel_L2"])]
    metric_alias: Dict[str, str] = dict(CONFIG.get("metric_alias", {}))  # type: ignore

    yscale_map: Dict[str, str] = dict(CONFIG.get("yscale", {}))  # type: ignore
    title_map: Dict[str, str] = dict(CONFIG.get("title", {}))  # type: ignore

    folds_allow = CONFIG.get("folds", None)
    metrics_subdir = str(CONFIG.get("metrics_subdir", "metrics_m4"))

    save_pdf = bool(CONFIG.get("save_pdf", False))
    out_tables = os.path.join(run_dir, str(CONFIG.get("tables_dir", "tables_m4")))
    out_figs = os.path.join(run_dir, str(CONFIG.get("figures_dir", "figures_m4_summary")))
    os.makedirs(out_tables, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    fold_dirs = _find_fold_dirs(run_dir)
    if folds_allow is not None:
        allow = set(int(x) for x in folds_allow)  # type: ignore
        fold_dirs = [x for x in fold_dirs if x[0] in allow]
    if len(fold_dirs) == 0:
        raise RuntimeError(f"No fold_XX or fold_secX found under: {run_dir}")

    # 统一风格
    set_pub_style(fontsize=11)

    # 读入所有 CSV，拼成长表 df_all
    all_rows: List[pd.DataFrame] = []
    loaded = 0

    for fold_id, fold_path, default_label in fold_dirs:
        fold_label = _load_label_for_fold(fold_path, fold_id, default_label) if bool(CONFIG.get("use_section_name", True)) else f"fold_{fold_id:02d}"

        for qname in query_groups:
            for setting in settings:
                df = _load_per_sample_csv(fold_path, metrics_subdir, qname, setting)
                if df is None:
                    continue
                df = df.copy()

                # 统一 Query_Group / Setting（以脚本配置为准）
                df["Query_Group"] = qname
                df["Setting"] = setting

                # 统一 Fold_ID / Fold
                df["Fold_ID"] = int(fold_id)
                df["Fold"] = fold_label

                # 指标列别名映射
                for std_name, real_name in metric_alias.items():
                    if real_name in df.columns and std_name not in df.columns:
                        df.rename(columns={real_name: std_name}, inplace=True)

                df["__source_file__"] = df.get("__source_file__", f"{qname}_{setting}.csv")
                all_rows.append(df)
                loaded += 1
                print(f"[Load] fold={fold_id:02d} {fold_label} | {qname}/{setting} | n={len(df)}")

    if loaded == 0:
        raise RuntimeError(
            "No CSV loaded.\n"
            "请检查：\n"
            "  A) fold_XX/metrics_m4/query_high_k5.csv\n"
            "或 B) fold_secX/k5/eval/query_high_k5.csv\n"
            "路径是否存在。"
        )

    df_all = pd.concat(all_rows, ignore_index=True)

    # 保存全量长表（溯源用）
    df_all_path = os.path.join(out_tables, "all_long_m4.csv")
    df_all.to_csv(df_all_path, index=False)
    print(f"[Saved] {df_all_path}")

    # =============== 表格输出 ===============
    # 统计口径：按 fold 聚合
    df_fold_stats = _agg_by_fold_mean_std(df_all, metric_cols)
    df_fold_stats_path = os.path.join(out_tables, "Table_M4_mean_std_by_fold.csv")
    df_fold_stats.to_csv(df_fold_stats_path, index=False)

    # 跨 folds 汇总
    df_across = _agg_across_folds_mean_std(df_fold_stats, metric_cols)
    df_across_path = os.path.join(out_tables, "Table_M4_mean_std_across_folds.csv")
    df_across.to_csv(df_across_path, index=False)

    # 按 query_group 另外存一份（更贴近论文 Table）
    for q in ["query_high", "query_id"]:
        sub = df_across[df_across["Query_Group"] == q].copy()
        if len(sub) == 0:
            continue
        sub.to_csv(os.path.join(out_tables, f"Table_M4_{q}_mean_std_across_folds.csv"), index=False)

    # K-shot gain
    df_gain_by_fold, df_gain_across = _make_kshot_gain_tables(df_fold_stats, metric_cols)
    df_gain_by_fold.to_csv(os.path.join(out_tables, "Table_M4_kshot_gain_by_fold.csv"), index=False)
    df_gain_across.to_csv(os.path.join(out_tables, "Table_M4_kshot_gain_across_folds.csv"), index=False)

    # ID vs High gap
    df_gap_by_fold, df_gap_across = _make_id_vs_high_gap_tables(df_fold_stats, metric_cols)
    df_gap_by_fold.to_csv(os.path.join(out_tables, "Table_M4_id_vs_high_gap_by_fold.csv"), index=False)
    df_gap_across.to_csv(os.path.join(out_tables, "Table_M4_id_vs_high_gap_across_folds.csv"), index=False)

    print("[Tables] saved:")
    print(" -", df_fold_stats_path)
    print(" -", df_across_path)

    # =============== 可视化输出（复用实验二顶刊图） ===============
    # 目录：figures_m4_summary/<query_group>/<setting>/<metric>_*
    for qname in query_groups:
        for setting in settings:
            df_qs = df_all[(df_all["Query_Group"] == qname) & (df_all["Setting"] == setting)].copy()
            if len(df_qs) == 0:
                continue

            for metric in metric_cols:
                if metric not in df_qs.columns:
                    continue

                yscale = str(yscale_map.get(metric, "linear"))
                title = title_map.get(metric, metric)
                title_full = f"{title} | {qname} | {setting}"

                # 按 fold 组织成 values_by_group
                values_by_group = []
                group_labels = []
                fold_sizes = []
                for fid, sub in df_qs.groupby("Fold_ID"):
                    lab = sub["Fold"].iloc[0]
                    vals = sub[metric].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    values_by_group.append(vals)
                    group_labels.append(lab)
                    fold_sizes.append(int(vals.size))

                if len(values_by_group) == 0:
                    continue

                out_dir = os.path.join(out_figs, qname, setting)
                os.makedirs(out_dir, exist_ok=True)
                prefix = metric.lower().replace("/", "_").replace(" ", "_").replace("-", "_")

                plot_raincloud_by_group(
                    values_by_group=values_by_group,
                    group_labels=group_labels,
                    out_png=os.path.join(out_dir, f"{prefix}_raincloud.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_raincloud.pdf") if save_pdf else None,
                    ylabel=metric,
                    title=title_full,
                    yscale=yscale,
                )

                plot_ecdf_by_group(
                    values_by_group=values_by_group,
                    group_labels=group_labels,
                    out_png=os.path.join(out_dir, f"{prefix}_ecdf.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_ecdf.pdf") if save_pdf else None,
                    xlabel=metric,
                    title=title_full + " (ECDF)",
                )

                plot_ridgeline_density(
                    values_by_group=values_by_group,
                    group_labels=group_labels,
                    out_png=os.path.join(out_dir, f"{prefix}_ridgeline.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_ridgeline.pdf") if save_pdf else None,
                    xlabel=metric,
                    title=title_full + " (Ridgeline)",
                )

                plot_pointrange_stats(
                    values_by_group=values_by_group,
                    group_labels=[f"{lab}\n(n={n})" for lab, n in zip(group_labels, fold_sizes)],
                    out_png=os.path.join(out_dir, f"{prefix}_pointrange.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_pointrange.pdf") if save_pdf else None,
                    ylabel=metric,
                    title=title_full + " (Median/IQR/P95)",
                )

    # =============== 额外新增图：K-shot gain 曲线（按 fold） ===============
    gain_metrics = [m for m in CONFIG.get("gain_metrics", [])]
    for qname in ["query_high", "query_id"]:
        for metric in gain_metrics:
            if metric not in metric_cols:
                continue
            if metric + "_gain(k0-k5)" not in df_gain_by_fold.columns:
                continue
            out_dir = os.path.join(out_figs, "gain_curves")
            os.makedirs(out_dir, exist_ok=True)

            title = f"K-shot gain (k0→k5) | {qname} | {metric}"
            _plot_kshot_gain_curve(
                df_gain_by_fold,
                metric=metric,
                query_group=qname,
                out_png=os.path.join(out_dir, f"gain_{qname}_{metric}.png"),
                out_pdf=os.path.join(out_dir, f"gain_{qname}_{metric}.pdf") if save_pdf else None,
                title=title,
            )

    # =============== 额外新增图：Fig6 风险-误差曲线（默认对 query_high） ===============
    risk_bins = [float(x) for x in CONFIG.get("risk_bins", [80, 85, 90, 95, 100])]
    risk_metrics = [m for m in CONFIG.get("risk_curve_metrics", [])]

    if plot_risk_error_curve is not None and "Risk_Pct" in df_all.columns:
        out_dir = os.path.join(out_figs, "risk_error_curves")
        os.makedirs(out_dir, exist_ok=True)

        for metric in risk_metrics:
            if metric not in df_all.columns:
                continue
            title = f"Risk–Error curve | query_high | {metric}"
            plot_risk_error_curve(
                df_all,
                metric=metric,
                query_group="query_high",
                settings=["k0", "k5"],
                bins=risk_bins,
                title=title,
                out_png=os.path.join(out_dir, f"risk_error_query_high_{metric}.png"),
                out_pdf=os.path.join(out_dir, f"risk_error_query_high_{metric}.pdf") if save_pdf else None,
                ci_bootstrap=True,
            )
    else:
        print("[Info] Risk_Pct not found or exp3_viz_m4.plot_risk_error_curve unavailable; skip risk-error curve.")

    print("\n[Done] Summary outputs:")
    print(f"  Tables:  {out_tables}")
    print(f"  Figures: {out_figs}")


if __name__ == "__main__":
    main()
