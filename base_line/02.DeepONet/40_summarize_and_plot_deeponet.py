# -*- coding: utf-8 -*-
"""
scripts/40_summarize_and_plot_deeponet.py

实验三 / M4（载荷外推 OOD）——DeepONet baseline：汇总 + 论文级可视化
目标：输出结构与 Ours 统一，便于后续拼图/合表。

输入（来自 DeepONet 的 eval 脚本 30_eval_query_deeponet.py）：
  run_dir/fold_XX/metrics_m4/
    query_high_k0.csv
    query_high_k5.csv
    query_id_k0.csv        (可选)
    query_id_k5.csv        (可选)

每个 CSV 为逐样本指标长表，建议包含至少：
  Fold, Setting, Query_Group, Global_Idx, Sec_ID, Load_ID,
  Risk_Score, Risk_Pct,
  以及指标列：Rel_L2 / E_max / P95 / Top1_MAE / Max_Stress_Rel_Err / Peak_Loc_Err 等

输出（与 Ours 对齐）：
  run_dir/
    tables_m4/                 # 各类表格（csv）
    figures_m4_summary/        # 论文图（png/pdf）
      ├─ <query_group>/<setting>/
      │    ├─ rel_l2_raincloud.png / ecdf / ridgeline / pointrange ...
      │    └─ ...
      ├─ gain_curves/
      └─ risk_error_curves/

依赖：
  - exp2_pub_viz.py：跨折分布顶刊风格图（raincloud/ecdf/ridgeline/pointrange）
  - exp3_viz_m4.py：Risk–Error curve（实验三新增图）

用法：
  1) 在 CONFIG['run_dir'] 填你 DeepONet 的训练/评估输出目录；
  2) 运行：
       python scripts/40_summarize_and_plot_deeponet.py
"""

from __future__ import annotations

import os
import re
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1) 配置（你只需要改这里）
# =========================================================

CONFIG: Dict[str, object] = {
    # DeepONet 的训练输出目录（与 10_train_joint_deeponet.py 的 run_dir 一致）
    # 建议填绝对路径，避免相对路径混乱
    "run_dir": "../results/02.DeepOnet/run_20260123_112036",

    # 评估组别 / setting（缺失会自动跳过）
    "query_groups": ["query_high", "query_id"],
    "settings": ["k5"],

    # 你想汇总/画图的指标列（与 Ours Table 3 对齐）
    "metric_cols": [
        "Rel_L2",
        "E_max",
        "P95",
        "Top1_MAE",
        "Max_Stress_Rel_Err",
        "Peak_Loc_Err",
        "cosin",
    ],

    # 如果你的 CSV 里列名不一致，在这里映射：key=标准列名，value=CSV实际列名
    "metric_alias": {
        # "Max_Stress_Rel_Err": "MaxStressRelErr",
    },

    # y 轴坐标系（某些指标可设 log）
    "yscale": {
        "Rel_L2": "linear",
        "Max_Stress_Rel_Err": "linear",
        "Top1_MAE": "linear",
    },

    # folds：None -> 自动扫描 run_dir 下 fold_XX
    "folds": None,

    # x 轴显示：优先使用 split_meta.json 的 Sec-? 标签（建议 True）
    "use_section_name": True,

    # 输出是否保存 pdf（论文矢量图）
    "save_pdf": False,

    # 输入目录名：eval 脚本写到 fold_XX/metrics_m4
    "metrics_subdir": "metrics_m4",

    # 输出目录
    "tables_dir": "tables_m4",
    "figures_dir": "figures_m4_summary",

    # 风险分箱（Fig6 / M4）
    "risk_bins": [80, 85, 90, 95, 100],
    "risk_curve_metrics": ["Rel_L2", "Max_Stress_Rel_Err"],

    # K-shot gain 图要画哪些指标（k0 -> k5 的提升曲线）
    "gain_metrics": ["Rel_L2", "Max_Stress_Rel_Err"],

    # 图标题（可选，不填就自动生成）
    "title": {
        "Rel_L2": "Rel-L2",
        "Max_Stress_Rel_Err": "Max-stress relative error",
    },
}


# =========================================================
# 2) import 绘图工具（与 Ours 统一）
# =========================================================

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

# 实验三新增图：Risk–Error curve
try:
    from exp3_viz_m4 import plot_risk_error_curve
except Exception:
    plot_risk_error_curve = None


# =========================================================
# 3) IO 辅助
# =========================================================

def _find_fold_dirs(run_dir: str) -> List[Tuple[int, str]]:
    out = []
    for name in os.listdir(run_dir):
        m = re.match(r"fold_(\d+)", name)
        if not m:
            continue
        fold = int(m.group(1))
        out.append((fold, os.path.join(run_dir, name)))
    out.sort(key=lambda x: x[0])
    return out


def _load_label_for_fold(fold_dir: str, fold_id: int) -> str:
    """
    优先读 split_meta.json（训练/评估保存）。
    兼容 key: target_sec_id / target_sec / target_section_id 等。
    """
    for meta_name in ["split_meta.json", "split_meta_eval.json"]:
        meta_path = os.path.join(fold_dir, meta_name)
        if not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            # 兼容不同字段名
            sec = None
            for k in ["target_sec_id", "target_sec", "target_section_id", "sec_id", "sec"]:
                if k in meta:
                    try:
                        sec = int(meta[k])
                        break
                    except Exception:
                        pass

            if sec is None:
                # 兜底：fold_id
                sec = int(fold_id)

            # 你们论文习惯从 1 开始标号
            return f"Sec-{sec + 1}"
        except Exception:
            pass

    return f"Sec-{fold_id + 1}"


def _load_per_sample_csv(
    fold_dir: str,
    metrics_subdir: str,
    qname: str,
    setting: str,
) -> Optional[pd.DataFrame]:
    metrics_dir = os.path.join(fold_dir, metrics_subdir)
    if not os.path.isdir(metrics_dir):
        return None

    fn = f"{qname}_{setting}.csv"
    path = os.path.join(metrics_dir, fn)
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path)
    df["__source_file__"] = fn
    return df


# =========================================================
# 4) 统计表格：按 fold mean/std，再跨 folds mean±std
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
    输出：跨 folds 的 mean±std（用于论文表：mean±std across folds）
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
    k-shot gain：k0 -> k5 的提升，定义为 gain = k0_mean - k5_mean（正值表示 k5 更好）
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

    # ⭐没有 gain 数据就直接返回空结果，避免 groupby KeyError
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
    计算 ID vs High gap：High - ID（正值=OOD更差）
    在每个 setting 内分别算 gap，再跨 folds 汇总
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
# 5) 可视化：K-shot gain 曲线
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
# 6) 主逻辑
# =========================================================

def main() -> None:
    run_dir = os.path.abspath(str(CONFIG["run_dir"]))
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir not found: {run_dir}")

    query_groups = [str(x) for x in CONFIG.get("query_groups", ["query_high"])]
    settings = [str(x) for x in CONFIG.get("settings", ["k0", "k5"])]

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
        raise RuntimeError(f"No fold_XX found under: {run_dir}")

    # 读入所有 CSV，拼成长表 df_all
    all_rows: List[pd.DataFrame] = []
    loaded = 0

    for fold_id, fold_path in fold_dirs:
        fold_label = _load_label_for_fold(fold_path, fold_id) if bool(CONFIG.get("use_section_name", True)) else f"fold_{fold_id:02d}"

        for qname in query_groups:
            for setting in settings:
                df = _load_per_sample_csv(fold_path, metrics_subdir, qname, setting)
                if df is None:
                    continue
                df = df.copy()

                # 统一必要列（覆盖 CSV 原有同名列，保证一致）
                df["Fold_ID"] = int(fold_id)
                df["Fold"] = fold_label
                if "Query_Group" not in df.columns:
                    df["Query_Group"] = qname
                if "Setting" not in df.columns:
                    df["Setting"] = setting

                all_rows.append(df)
                loaded += 1
                print(f"[Load] fold={fold_id:02d} {fold_label} | {qname}/{setting} | n={len(df)} | file={df['__source_file__'].iloc[0]}")

    if loaded == 0:
        raise RuntimeError(f"No CSV loaded. 请检查 fold_XX/{metrics_subdir}/ 下是否存在 query_high_k5.csv 等文件。")

    df_all = pd.concat(all_rows, ignore_index=True)

    # 列名映射（把 CSV 实际列名重命名成标准列名）
    for std_name, real_name in metric_alias.items():
        if real_name in df_all.columns and std_name not in df_all.columns:
            df_all.rename(columns={real_name: std_name}, inplace=True)

    # 保存全量长表（溯源用）
    df_all_path = os.path.join(out_tables, "all_long_m4.csv")
    df_all.to_csv(df_all_path, index=False)
    print(f"[Saved] {df_all_path}")

    # 统一风格
    set_pub_style(fontsize=11)

    # =============== 表格输出 ===============
    df_fold_stats = _agg_by_fold_mean_std(df_all, metric_cols)
    df_fold_stats_path = os.path.join(out_tables, "Table_M4_mean_std_by_fold.csv")
    df_fold_stats.to_csv(df_fold_stats_path, index=False)

    df_across = _agg_across_folds_mean_std(df_fold_stats, metric_cols)
    df_across_path = os.path.join(out_tables, "Table_M4_mean_std_across_folds.csv")
    df_across.to_csv(df_across_path, index=False)

    # 按 query 分开存一份（更贴近论文 Table 写法）
    for q in ["query_high", "query_id"]:
        sub = df_across[df_across["Query_Group"] == q].copy()
        if len(sub) == 0:
            continue
        sub.to_csv(os.path.join(out_tables, f"Table_M4_{q}_mean_std_across_folds.csv"), index=False)

    # k-shot gain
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

                # 1) Raincloud
                plot_raincloud_by_group(
                    values_by_group=values_by_group,
                    group_labels=group_labels,
                    out_png=os.path.join(out_dir, f"{prefix}_raincloud.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_raincloud.pdf") if save_pdf else None,
                    ylabel=metric,
                    title=title_full,
                    yscale=yscale,
                )

                # 2) ECDF
                plot_ecdf_by_group(
                    values_by_group=values_by_group,
                    group_labels=group_labels,
                    out_png=os.path.join(out_dir, f"{prefix}_ecdf.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_ecdf.pdf") if save_pdf else None,
                    xlabel=metric,
                    title=title_full + " (ECDF)",
                )

                # 3) Ridgeline
                plot_ridgeline_density(
                    values_by_group=values_by_group,
                    group_labels=group_labels,
                    out_png=os.path.join(out_dir, f"{prefix}_ridgeline.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_ridgeline.pdf") if save_pdf else None,
                    xlabel=metric,
                    title=title_full + " (Ridgeline)",
                )

                # 4) Point-range
                plot_pointrange_stats(
                    values_by_group=values_by_group,
                    group_labels=[f"{lab}\n(n={n})" for lab, n in zip(group_labels, fold_sizes)],
                    out_png=os.path.join(out_dir, f"{prefix}_pointrange.png"),
                    out_pdf=os.path.join(out_dir, f"{prefix}_pointrange.pdf") if save_pdf else None,
                    ylabel=metric,
                    title=title_full + " (Median/IQR/P95)",
                )

    # =============== 额外新增图：K-shot gain 曲线（按 fold） ===============
    gain_metrics = [m for m in CONFIG.get("gain_metrics", [])]  # type: ignore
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

    # =============== 额外新增图：Fig6 风险-误差曲线（默认只对 query_high） ===============
    risk_bins = [float(x) for x in CONFIG.get("risk_bins", [80, 85, 90, 95, 100])]  # type: ignore
    risk_metrics = [m for m in CONFIG.get("risk_curve_metrics", [])]  # type: ignore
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
                n_boot=2000,
                ci=0.95,
                seed=0,
            )

    print("\n[Done] Summary outputs (DeepONet M4):")
    print(f"  Tables:  {out_tables}")
    print(f"  Figures: {out_figs}")


if __name__ == "__main__":
    main()
