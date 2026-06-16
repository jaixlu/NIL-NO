# -*- coding: utf-8 -*-
"""
exp3_viz_m4.py

实验三 / M4：载荷外推 OOD 的新增论文图工具（对齐 Ours 标准）

- Fig6：Risk percentile -> Error 曲线（带 bootstrap CI）
- 可选：K-shot gain 曲线（与 summary 输出保持一致）

依赖：
- matplotlib, numpy, pandas
- 若存在 exp2_pub_viz.set_pub_style，则复用其全局风格（推荐）

说明：
- 为保证“标准统一”，本文件尽量保持轻量、无外部依赖（不使用 seaborn）。
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 复用实验二的全局风格（字体/线宽/axes）
try:
    from exp2_pub_viz import set_pub_style
except Exception:
    set_pub_style = None


def _okabe_ito() -> List[str]:
    # 色盲友好，顶刊常用
    return ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def _bootstrap_mean_ci(
    x: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0
) -> Tuple[float, float, float]:
    """
    返回 (mean, lo, hi)
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = float(np.mean(x))
    if x.size == 1:
        return m, m, m
    boots = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    alpha = (1 - ci) / 2
    lo = float(np.quantile(boots, alpha))
    hi = float(np.quantile(boots, 1 - alpha))
    return m, lo, hi


def _bin_stats_by_risk(
    df: pd.DataFrame,
    metric: str,
    risk_col: str = "Risk_Pct",
    bins: List[float] = [80, 85, 90, 95, 100],
    ci_bootstrap: bool = True,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    bins: [80,85,90,95,100] -> 分成 4 段 [80,85), [85,90), [90,95), [95,100]
    返回：
      x_mid, mean, lo, hi, count
    """
    if risk_col not in df.columns:
        raise KeyError(f"df 缺少列 {risk_col}，请确认评估脚本已写入 Risk_Pct。")
    if metric not in df.columns:
        raise KeyError(f"df 缺少指标列 {metric}")

    x_mid, mean, lo, hi, cnt = [], [], [], [], []
    for a, b in zip(bins[:-1], bins[1:]):
        sub = df[(df[risk_col] >= a) & (df[risk_col] < b)]
        vals = sub[metric].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        x_mid.append((a + b) / 2)

        if vals.size == 0:
            mean.append(np.nan); lo.append(np.nan); hi.append(np.nan); cnt.append(0)
            continue

        if ci_bootstrap:
            m, l, h = _bootstrap_mean_ci(vals, n_boot=n_boot, ci=ci, seed=seed)
        else:
            m = float(np.mean(vals))
            s = float(np.std(vals, ddof=0))
            l, h = m - s, m + s

        mean.append(m); lo.append(l); hi.append(h); cnt.append(int(vals.size))

    return {
        "x_mid": np.asarray(x_mid, dtype=float),
        "mean": np.asarray(mean, dtype=float),
        "lo": np.asarray(lo, dtype=float),
        "hi": np.asarray(hi, dtype=float),
        "count": np.asarray(cnt, dtype=int),
    }


def plot_risk_error_curve(
    df_all: pd.DataFrame,
    *,
    metric: str = "Rel_L2",
    query_group: str = "query_high",
    settings: List[str] = ["k0", "k5"],
    bins: List[float] = [80, 85, 90, 95, 100],
    title: Optional[str] = None,
    out_png: str = "risk_error_curve.png",
    out_pdf: Optional[str] = None,
    ci_bootstrap: bool = True,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> None:
    """
    Fig6：风险分位（Risk_Pct）分箱后的误差曲线（k0 vs k5）
    """
    if set_pub_style is not None:
        set_pub_style(fontsize=11)

    pal = _okabe_ito()
    fig, ax = plt.subplots(figsize=(7.5, 4.3))

    for si, setting in enumerate(settings):
        sub = df_all.copy()
        if "Query_Group" in sub.columns:
            sub = sub[sub["Query_Group"] == query_group]
        if "Setting" in sub.columns:
            sub = sub[sub["Setting"] == setting]

        if len(sub) == 0:
            continue

        stats = _bin_stats_by_risk(
            sub, metric, bins=bins,
            ci_bootstrap=ci_bootstrap, n_boot=n_boot, ci=ci, seed=seed + 17 * si
        )

        x = stats["x_mid"]
        y = stats["mean"]
        ylo = stats["lo"]
        yhi = stats["hi"]

        ax.plot(x, y, marker="o", linewidth=2.0, label=setting, color=pal[si % len(pal)])
        ax.fill_between(x, ylo, yhi, alpha=0.18, color=pal[si % len(pal)])

    ax.set_xlabel("Risk percentile bin (higher = more OOD / more dangerous)")
    ax.set_ylabel(metric)
    ax.set_xticks([(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])])
    ax.set_xticklabels([f"{int(a)}–{int(b)}" for a, b in zip(bins[:-1], bins[1:])])

    if title is None:
        title = f"Risk–Error curve ({query_group})"
    ax.set_title(title)

    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_kshot_gain_curve(
    df_gain_by_fold: pd.DataFrame,
    *,
    metric_col: str,
    query_group: str,
    out_png: str,
    out_pdf: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """
    统一风格的 K-shot gain 曲线：
      x: Fold label（Sec-1..）
      y: gain = k0 - k5（正值代表 k5 更好）
    输入 df 需要列：
      Query_Group, Fold, <metric_col>
    """
    if set_pub_style is not None:
        set_pub_style(fontsize=11)

    if "Query_Group" not in df_gain_by_fold.columns or "Fold" not in df_gain_by_fold.columns:
        raise KeyError("df_gain_by_fold 必须包含列：Query_Group, Fold")
    if metric_col not in df_gain_by_fold.columns:
        raise KeyError(f"df_gain_by_fold 缺少列：{metric_col}")

    sub = df_gain_by_fold[df_gain_by_fold["Query_Group"] == query_group].copy()
    if len(sub) == 0:
        return

    # 尽量按 Fold_ID 排序（如果存在）
    if "Fold_ID" in sub.columns:
        sub = sub.sort_values("Fold_ID")
    else:
        sub = sub.sort_values("Fold")

    x_labels = sub["Fold"].astype(str).tolist()
    y = sub[metric_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.axhline(0.0, linestyle="--", linewidth=1.2, alpha=0.6)
    ax.plot(np.arange(len(y)), y, marker="o", linewidth=2.0)

    ax.set_xticks(np.arange(len(y)))
    ax.set_xticklabels(x_labels, rotation=15, ha="right")
    ax.set_xlabel("Section / Fold")
    ax.set_ylabel(f"Gain (k0 - k5) on {metric_col}")

    if title is None:
        title = f"K-shot gain | {query_group} | {metric_col}"
    ax.set_title(title)

    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
