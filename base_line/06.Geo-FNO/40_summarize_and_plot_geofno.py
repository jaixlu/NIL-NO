# -*- coding: utf-8 -*-
"""
scripts/40_summarize_and_plot_geofno.py

实验三 / M4（载荷外推 OOD）—— Geo-FNO baseline：汇总 + 论文级可视化
目标：与 Ours 的实验三汇总脚本保持统一输出（表格结构 + 可视化类型）。

输入（来自实验三 Geo-FNO 评估脚本 30_eval_query_geofno.py）：
  <run_dir>/fold_sec{sec}/metrics_m4/
      query_high_k0.csv / query_high_k5.csv
      query_id_k0.csv   / query_id_k5.csv   (可选)

每个 CSV 为逐样本指标长表，至少包含：
  Query_Group, Setting, Fold_Sec/Fold_ID(可选), Local_Idx(可选), Risk_Pct(可选),
  以及指标列（默认）：
    Rel_L2, E_max, P95, Top1_MAE, Max_Stress_Rel_Err, Peak_Loc_Err

输出（与 Ours 对齐）：
  <run_dir>/
    tables_m4/
      all_long_m4.csv
      Table_M4_mean_std_by_fold.csv
      Table_M4_mean_std_across_folds.csv
      Table_M4_query_high_mean_std_across_folds.csv
      Table_M4_query_id_mean_std_across_folds.csv (若存在)
      Table_M4_kshot_gain_by_fold.csv / _across_folds.csv   (需要同时有 k0/k5)
      Table_M4_id_vs_high_gap_by_fold.csv / _across_folds.csv (需要同时有 query_id/query_high)
    figures_m4_summary/
      <query_group>/<setting>/
        <metric>_raincloud.png / _ecdf.png / _ridgeline.png / _pointrange.png
      gain_curves/
      risk_error_curves/

依赖：
  - exp2_pub_viz.py：跨折分布图（Raincloud/ECDF/Ridgeline/Point-range）
  - exp3_viz_m4.py：Risk–Error curve（Fig6）

用法：
  1) 修改本脚本 CONFIG['run_dir']
  2) python scripts/40_summarize_and_plot_geofno.py
"""

from __future__ import annotations

import os
import re
import sys
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1) 配置（只需要改这里）
# =========================================================

CONFIG: Dict[str, object] = {
    # Geo-FNO 实验三 run 目录（包含 fold_sec* 子目录）
    "run_dir": "../results/04.GeoFNO",

    # eval 输出子目录名（与你们 eval 脚本一致）
    "metrics_subdir": "metrics_m4",

    # 汇总哪些 query group / setting
    "query_groups": ["query_high", "query_id"],      # 若 query_id 不存在会自动跳过
    "settings": ["k0", "k5"],                        # 若只有 k5，也能运行（但 gain 表会为空）

    # 指标列（与 Ours 对齐）
    "metric_cols": [
        "Rel_L2",
        "E_max",
        "P95",
        "Top1_MAE",
        "Max_Stress_Rel_Err",
        "Peak_Loc_Err",
        "cosin",
    ],

    # 如果你的 CSV 指标列名不一致，在这里映射：key=标准名, value=CSV真实名
    "metric_alias": {
        # "Max_Stress_Rel_Err": "max_stress_rel_err",
    },

    # yscale（某些指标分布偏斜可设 log）
    "yscale": {
        "Rel_L2": "linear",
        "Max_Stress_Rel_Err": "linear",
        "Top1_MAE": "linear",
    },

    # fold 选择：None -> 自动扫描 run_dir 下 fold_sec*
    "secs": None,

    # fold 显示标签：sec 从 0 开始则显示 Sec-(sec+1)，否则 Sec-sec
    "use_section_name": True,

    # 输出目录名（与 Ours 对齐）
    "tables_dir": "tables_m4",
    "figures_dir": "figures_m4_summary",

    # 是否保存 pdf（论文矢量图）
    "save_pdf": False,

    # M4 风险曲线（Fig6）
    "risk_bins": [80, 85, 90, 95, 100],
    "risk_curve_metrics": ["Rel_L2", "Max_Stress_Rel_Err"],

    # K-shot gain 曲线要画哪些指标
    "gain_metrics": ["Rel_L2", "Max_Stress_Rel_Err"],

    # 图标题映射（可选）
    "title": {
        "Rel_L2": "Rel-L2",
        "Max_Stress_Rel_Err": "Max-stress relative error",
        "E_max": "E_max / MME",
        "P95": "P95 error",
        "Top1_MAE": "Top-1% Hotspot-MAE",
        "Peak_Loc_Err": "Peak location error",
    },
}


# =========================================================
# 2) import 可视化工具（保持与 Ours 一致）
# =========================================================

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

# 论文级分布图工具
from exp2_pub_viz import (
    set_pub_style,
    plot_raincloud_by_group,
    plot_ecdf_by_group,
    plot_ridgeline_density,
    plot_pointrange_stats,
)

# M4 风险-误差曲线工具
try:
    from exp3_viz_m4 import plot_risk_error_curve
except Exception:
    plot_risk_error_curve = None


# =========================================================
# 3) IO / 辅助函数
# =========================================================

def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _slug(s: str) -> str:
    return s.lower().replace("/", "_").replace(" ", "_").replace("-", "_")


def _find_fold_sec_dirs(run_dir: str) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for name in os.listdir(run_dir):
        m = re.match(r"fold_sec(\d+)", name)
        if m:
            sec = int(m.group(1))
            out.append((sec, os.path.join(run_dir, name)))
    out.sort(key=lambda x: x[0])
    return out


def _sec_label(sec: int, sec_min: int) -> str:
    if not bool(CONFIG.get("use_section_name", True)):
        return f"fold_sec{sec}"
    # 若 sec 从 0 起步，则显示 +1
    if sec_min == 0:
        return f"Sec-{sec + 1}"
    return f"Sec-{sec}"


def _load_per_sample_csv(fold_dir: str, metrics_subdir: str, qname: str, setting: str) -> Optional[pd.DataFrame]:
    p = os.path.join(fold_dir, metrics_subdir, f"{qname}_{setting}.csv")
    if not os.path.isfile(p):
        return None
    df = pd.read_csv(p)
    df["__source_file__"] = os.path.relpath(p, os.path.dirname(fold_dir))
    return df


# =========================================================
# 4) 表格汇总
# =========================================================

def _agg_by_fold_mean_std(df: pd.DataFrame, metric_cols: List[str]) -> pd.DataFrame:
    """每个 (Query_Group, Setting, Fold_ID, Fold) 的 mean/std/n"""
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
    """跨 folds：对 fold 均值再做 mean±std（用于论文表）"""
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
    """gain = k0 - k5（正值表示 k5 更好）"""
    keep = [c for c in metric_cols if (c + "_mean") in df_fold_stats.columns]
    rows = []

    for (q, fold_id), sub in df_fold_stats.groupby(["Query_Group", "Fold_ID"]):
        sub_k0 = sub[sub["Setting"] == "k0"]
        sub_k5 = sub[sub["Setting"] == "k5"]
        if len(sub_k0) == 0 or len(sub_k5) == 0:
            continue
        r = {"Query_Group": q, "Fold_ID": int(fold_id), "Fold": sub_k0["Fold"].iloc[0]}
        for c in keep:
            k0 = float(sub_k0[c + "_mean"].iloc[0])
            k5 = float(sub_k5[c + "_mean"].iloc[0])
            r[c + "_gain(k0-k5)"] = k0 - k5
        rows.append(r)

    gain_cols = ["Query_Group", "Fold_ID", "Fold"] + [c + "_gain(k0-k5)" for c in keep]
    df_gain_by_fold = pd.DataFrame(rows, columns=gain_cols)

    if df_gain_by_fold.empty:
        df_gain_across = pd.DataFrame(columns=["Query_Group", "num_folds"] + [c + "_gain_mean" for c in keep] + [c + "_gain_std" for c in keep])
        return df_gain_by_fold, df_gain_across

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
    """gap = High - ID（正值表示 OOD 更差）"""
    keep = [c for c in metric_cols if (c + "_mean") in df_fold_stats.columns]
    rows = []
    for (setting, fold_id), sub in df_fold_stats.groupby(["Setting", "Fold_ID"]):
        sub_high = sub[sub["Query_Group"] == "query_high"]
        sub_id = sub[sub["Query_Group"] == "query_id"]
        if len(sub_high) == 0 or len(sub_id) == 0:
            continue
        r = {"Setting": setting, "Fold_ID": int(fold_id), "Fold": sub_high["Fold"].iloc[0]}
        for c in keep:
            hi = float(sub_high[c + "_mean"].iloc[0])
            di = float(sub_id[c + "_mean"].iloc[0])
            r[c + "_gap(high-id)"] = hi - di
        rows.append(r)
    df_gap_by_fold = pd.DataFrame(rows)

    if df_gap_by_fold.empty:
        df_gap_across = pd.DataFrame(columns=["Setting", "num_folds"] + [c + "_gap_mean" for c in keep] + [c + "_gap_std" for c in keep])
        return df_gap_by_fold, df_gap_across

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
# 5) 额外图：gain 曲线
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
# 6) main
# =========================================================

def main() -> None:
    run_dir = os.path.abspath(str(CONFIG["run_dir"]))
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"run_dir not found: {run_dir}")

    metrics_subdir = str(CONFIG.get("metrics_subdir", "metrics_m4"))
    query_groups = [str(x) for x in CONFIG.get("query_groups", ["query_high"])]
    settings = [str(x) for x in CONFIG.get("settings", ["k5"])]
    metric_cols = [str(x) for x in CONFIG.get("metric_cols", ["Rel_L2"])]

    metric_alias: Dict[str, str] = dict(CONFIG.get("metric_alias", {}))  # type: ignore
    yscale_map: Dict[str, str] = dict(CONFIG.get("yscale", {}))  # type: ignore
    title_map: Dict[str, str] = dict(CONFIG.get("title", {}))  # type: ignore

    save_pdf = bool(CONFIG.get("save_pdf", False))

    out_tables = _ensure_dir(os.path.join(run_dir, str(CONFIG.get("tables_dir", "tables_m4"))))
    out_figs = _ensure_dir(os.path.join(run_dir, str(CONFIG.get("figures_dir", "figures_m4_summary"))))

    # folds
    fold_dirs = _find_fold_sec_dirs(run_dir)
    if len(fold_dirs) == 0:
        raise RuntimeError(f"未发现 fold_sec*：{run_dir}")

    secs_allow = CONFIG.get("secs", None)
    if secs_allow is not None:
        allow = set(int(x) for x in secs_allow)  # type: ignore
        fold_dirs = [x for x in fold_dirs if x[0] in allow]

    sec_min = min([sec for sec, _ in fold_dirs])

    # 读入 CSV 长表
    all_rows: List[pd.DataFrame] = []
    loaded = 0
    for sec, fold_path in fold_dirs:
        fold_label = _sec_label(sec, sec_min)

        for qname in query_groups:
            for setting in settings:
                df = _load_per_sample_csv(fold_path, metrics_subdir, qname, setting)
                if df is None:
                    continue
                df = df.copy()
                df["Fold_ID"] = int(sec)
                df["Fold"] = fold_label

                # 兜底：如果 eval 没写这两列
                if "Query_Group" not in df.columns:
                    df["Query_Group"] = qname
                if "Setting" not in df.columns:
                    df["Setting"] = setting

                all_rows.append(df)
                loaded += 1
                print(f"[Load] fold_sec{sec} {fold_label} | {qname}/{setting} | n={len(df)}")

    if loaded == 0:
        raise RuntimeError(f"没有加载任何 CSV：请检查 fold_sec*/{metrics_subdir} 下是否存在 query_high_k5.csv 等文件。")

    df_all = pd.concat(all_rows, ignore_index=True)

    # 列名映射：把 CSV 实际列名重命名成标准名
    for std, real in metric_alias.items():
        if real in df_all.columns and std not in df_all.columns:
            df_all.rename(columns={real: std}, inplace=True)

    # 保存全量长表
    df_all_path = os.path.join(out_tables, "all_long_m4.csv")
    df_all.to_csv(df_all_path, index=False, encoding="utf-8-sig")
    print(f"[Saved] {df_all_path}")

    # 统一风格（只影响 matplotlib 全局 rcParams）
    set_pub_style(fontsize=11)

    # -------------------------
    # 表格
    # -------------------------
    df_fold_stats = _agg_by_fold_mean_std(df_all, metric_cols)
    df_fold_stats.to_csv(os.path.join(out_tables, "Table_M4_mean_std_by_fold.csv"), index=False, encoding="utf-8-sig")

    df_across = _agg_across_folds_mean_std(df_fold_stats, metric_cols)
    df_across.to_csv(os.path.join(out_tables, "Table_M4_mean_std_across_folds.csv"), index=False, encoding="utf-8-sig")

    for q in ["query_high", "query_id"]:
        sub = df_across[df_across["Query_Group"] == q].copy()
        if len(sub) == 0:
            continue
        sub.to_csv(os.path.join(out_tables, f"Table_M4_{q}_mean_std_across_folds.csv"), index=False, encoding="utf-8-sig")

    df_gain_by_fold, df_gain_across = _make_kshot_gain_tables(df_fold_stats, metric_cols)
    df_gain_by_fold.to_csv(os.path.join(out_tables, "Table_M4_kshot_gain_by_fold.csv"), index=False, encoding="utf-8-sig")
    df_gain_across.to_csv(os.path.join(out_tables, "Table_M4_kshot_gain_across_folds.csv"), index=False, encoding="utf-8-sig")

    df_gap_by_fold, df_gap_across = _make_id_vs_high_gap_tables(df_fold_stats, metric_cols)
    df_gap_by_fold.to_csv(os.path.join(out_tables, "Table_M4_id_vs_high_gap_by_fold.csv"), index=False, encoding="utf-8-sig")
    df_gap_across.to_csv(os.path.join(out_tables, "Table_M4_id_vs_high_gap_across_folds.csv"), index=False, encoding="utf-8-sig")

    # -------------------------
    # 分布图：按 fold
    # -------------------------
    for qname in query_groups:
        for setting in settings:
            df_qs = df_all[(df_all["Query_Group"] == qname) & (df_all["Setting"] == setting)].copy()
            if len(df_qs) == 0:
                continue

            for metric in metric_cols:
                if metric not in df_qs.columns:
                    continue

                title = title_map.get(metric, metric)
                title_full = f"{title} | {qname} | {setting}"
                yscale = str(yscale_map.get(metric, "linear"))

                values_by_group: List[np.ndarray] = []
                group_labels: List[str] = []
                fold_sizes: List[int] = []

                for fid, sub in df_qs.groupby("Fold_ID"):
                    lab = str(sub["Fold"].iloc[0])
                    vals = sub[metric].to_numpy(dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        continue
                    values_by_group.append(vals)
                    group_labels.append(lab)
                    fold_sizes.append(int(vals.size))

                if len(values_by_group) == 0:
                    continue

                out_dir = _ensure_dir(os.path.join(out_figs, qname, setting))
                prefix = _slug(metric)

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

    # -------------------------
    # 额外图：K-shot gain 曲线
    # -------------------------
    gain_metrics = [str(x) for x in CONFIG.get("gain_metrics", [])]
    out_gain = _ensure_dir(os.path.join(out_figs, "gain_curves"))
    for qname in ["query_high", "query_id"]:
        for metric in gain_metrics:
            if metric + "_gain(k0-k5)" not in df_gain_by_fold.columns:
                continue
            _plot_kshot_gain_curve(
                df_gain_by_fold,
                metric=metric,
                query_group=qname,
                out_png=os.path.join(out_gain, f"gain_{qname}_{metric}.png"),
                out_pdf=os.path.join(out_gain, f"gain_{qname}_{metric}.pdf") if save_pdf else None,
                title=f"K-shot gain (k0→k5) | {qname} | {metric}",
            )

    # -------------------------
    # 额外图：Risk–Error curve（Fig6）
    # -------------------------
    if plot_risk_error_curve is not None and ("Risk_Pct" in df_all.columns):
        out_risk = _ensure_dir(os.path.join(out_figs, "risk_error_curves"))
        bins = [float(x) for x in CONFIG.get("risk_bins", [80, 85, 90, 95, 100])]
        risk_metrics = [str(x) for x in CONFIG.get("risk_curve_metrics", [])]

        for metric in risk_metrics:
            if metric not in df_all.columns:
                continue
            plot_risk_error_curve(
                df_all,
                metric=metric,
                query_group="query_high",
                settings=["k0", "k5"],
                bins=bins,
                title=f"Risk–Error curve | query_high | {metric}",
                out_png=os.path.join(out_risk, f"risk_error_query_high_{metric}.png"),
                out_pdf=os.path.join(out_risk, f"risk_error_query_high_{metric}.pdf") if save_pdf else None,
                ci_bootstrap=True,
                n_boot=1500,
                ci=0.95,
                seed=0,
            )

    print("\n[Done] Geo-FNO M4 summary finished.")
    print(f"  Tables : {out_tables}")
    print(f"  Figures: {out_figs}")


if __name__ == "__main__":
    main()
