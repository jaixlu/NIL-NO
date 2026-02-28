# -*- coding: utf-8 -*-
"""exp2_pub_viz.py

面向论文级别（顶刊风格）的可视化工具：
- 重点解决：跨折（截面）分布的美观呈现，避免“均值掩盖崩溃”。
- 默认以 Rel_L2 为示例，你也可以传入任意指标列。

本文件不依赖 seaborn；仅使用 matplotlib + numpy（可选 scipy 用于 KDE）。

推荐输出：PNG(300dpi) + PDF(矢量)。

图形类型（都会保存到同一文件夹）：
1) Raincloud（半小提琴 + 箱线 + 抖动散点）——单图就能同时看分布形状、离群点、箱线统计。
2) ECDF 曲线——对比尾部误差（特别适合看“是否有折崩溃”）。
3) Ridgeline（密度脊线图）——强调各折分布形状差异，审美更像 Nature/Cell 单细胞图风格。
4) Point-range（中位数 + IQR + P95 标记）——用于报告统计量，阅读成本最低。

配色：采用色盲友好 Okabe-Ito 调色板（常用于科研图）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


# -----------------------------
# 0) 风格与调色板
# -----------------------------

OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#000000",  # black
]


def set_pub_style(fontsize: int = 11) -> None:
    """设置接近顶刊审稿友好的 matplotlib 风格。

    目标：干净、对比清晰、印刷友好（黑白也可读）。
    """
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": fontsize,
        "font.family": "DejaVu Sans",
        "axes.titlesize": fontsize + 1,
        "axes.labelsize": fontsize+5,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "grid.color": "0.9",
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "legend.frameon": False,
    })


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _bootstrap_ci(x: np.ndarray, n_boot: int = 400, ci: float = 0.95, seed: int = 0) -> Tuple[float, float]:
    """对 median 做 bootstrap CI（用于更“论文化”的统计表达）。"""
    x = np.asarray(x).astype(float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(n_boot):
        xs = rng.choice(x, size=x.size, replace=True)
        meds.append(np.median(xs))
    lo = np.percentile(meds, (1 - ci) / 2 * 100)
    hi = np.percentile(meds, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def _kde_1d(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """KDE（优先 scipy；否则退化为平滑直方图）。"""
    x = np.asarray(x).astype(float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return np.zeros_like(grid)

    try:
        from scipy.stats import gaussian_kde  # type: ignore

        kde = gaussian_kde(x)
        y = kde(grid)
        y = y / (y.max() + 1e-12)
        return y
    except Exception:
        # fallback: hist + simple smoothing
        hist, edges = np.histogram(x, bins=40, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        y = np.interp(grid, centers, hist, left=0.0, right=0.0)
        # tiny smoothing
        k = 5
        y = np.convolve(y, np.ones(k) / k, mode="same")
        y = y / (y.max() + 1e-12)
        return y


# -----------------------------
# 1) Raincloud plot
# -----------------------------

@dataclass
class RaincloudStyle:
    width_violin: float = 0.34
    width_box: float = 0.18
    jitter: float = 0.10
    point_size: float = 10.0
    point_alpha: float = 0.35
    violin_alpha: float = 0.55


def plot_raincloud_by_group(
    values_by_group: Sequence[np.ndarray],
    group_labels: Sequence[str],
    out_png: str,
    out_pdf: Optional[str] = None,
    title: str = "",
    ylabel: str = "Rel-L2",
    yscale: str = "linear",
    style: RaincloudStyle = RaincloudStyle(),
    seed: int = 0,
    fontsize: Optional[int] = None,
) -> None:
    """半小提琴 + 箱线 + 抖动散点（Raincloud）。

    视觉逻辑（常见于 Nature/Cell 等分布图）：
    - 半小提琴显示密度形状
    - 箱线给出中位数与 IQR（不显示离群点，避免噪声）
    - 抖动点显示每个样本（避免平均值掩盖崩溃）
    """
    if fontsize is None:
        set_pub_style()
    else:
        set_pub_style(fontsize=fontsize)
    _ensure_dir(os.path.dirname(out_png))

    labels = list(group_labels)
    data = [np.asarray(v).astype(float) for v in values_by_group]

    # figure size: 横向更适合多折
    fig_w = max(6.0, 0.85 * len(labels))
    fig_h = 3.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # 全局 y 范围
    allv = np.concatenate([v[np.isfinite(v)] for v in data if v.size > 0])
    if allv.size == 0:
        raise ValueError("No finite values for plotting")

    # 让上界留白一点
    y_min = float(np.nanmin(allv))
    y_max = float(np.nanmax(allv))
    pad = 0.08 * (y_max - y_min + 1e-12)
    ax.set_ylim(y_min - pad, y_max + 1.6 * pad)

    ax.set_yscale("linear" if yscale is None else yscale)
    ax.grid(True, axis="y")

    rng = np.random.default_rng(seed)

    positions = np.arange(1, len(labels) + 1)

    # --- 1) 半小提琴（左半边） ---
    vp = ax.violinplot(
        data,
        positions=positions,
        widths=style.width_violin * 2.0,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for i, body in enumerate(vp["bodies"]):
        color = OKABE_ITO[i % len(OKABE_ITO)]
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(style.violin_alpha)

        # clip to left half: 把所有 x > center 的点裁掉
        path = body.get_paths()[0]
        verts = path.vertices
        center = positions[i]
        verts[:, 0] = np.minimum(verts[:, 0], center)

    # --- 2) 箱线图（中间偏右一点） ---
    box_pos = positions + 0.12
    bp = ax.boxplot(
        data,
        positions=box_pos,
        widths=style.width_box,
        vert=True,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="white", edgecolor="0.2", linewidth=1.0),
        medianprops=dict(color="0.1", linewidth=1.4),
        whiskerprops=dict(color="0.2", linewidth=1.0),
        capprops=dict(color="0.2", linewidth=1.0),
    )
    for patch in bp["boxes"]:
        patch.set_alpha(0.95)

    # --- 3) 抖动散点（右侧） ---
    for i, v in enumerate(data):
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        color = OKABE_ITO[i % len(OKABE_ITO)]
        x = np.full(v.shape[0], positions[i] + 0.30)
        x = x + rng.uniform(-style.jitter, style.jitter, size=v.shape[0])
        ax.scatter(
            x,
            v,
            s=style.point_size,
            c=color,
            alpha=style.point_alpha,
            edgecolors="none",
            rasterized=True,
        )

        # --- 4) 论文友好的统计标注：median + bootstrap CI ---
        med = float(np.median(v))
        lo, hi = _bootstrap_ci(v, seed=seed + i)
        ax.plot([positions[i] - 0.05, positions[i] + 0.05], [med, med], color="0.1", lw=2.0)
        ax.plot([positions[i], positions[i]], [lo, hi], color="0.1", lw=1.4)

        # n 标签（放在上方）
        # ax.text(
        #     positions[i],
        #     y_max + 1.10 * pad,
        #     f"n={v.size}",
        #     ha="center",
        #     va="bottom",
        #     fontsize=9,
        #     color="0.25",
        # )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


# -----------------------------
# 2) ECDF
# -----------------------------

def plot_ecdf_by_group(
    values_by_group: Sequence[np.ndarray],
    group_labels: Sequence[str],
    out_png: str,
    out_pdf: Optional[str] = None,
    title: str = "",
    xlabel: str = "Rel-L2",
    fontsize: Optional[int] = None,
) -> None:
    """ECDF：更敏感地观察 tail（是否有折明显崩溃）。"""
    if fontsize is None:
        set_pub_style()
    else:
        set_pub_style(fontsize=fontsize)
    _ensure_dir(os.path.dirname(out_png))

    fig_w = 6.2
    fig_h = 3.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for i, (lab, v) in enumerate(zip(group_labels, values_by_group)):
        v = np.asarray(v).astype(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        v = np.sort(v)
        y = np.arange(1, v.size + 1) / v.size
        ax.step(v, y, where="post", lw=1.8, color=OKABE_ITO[i % len(OKABE_ITO)], label=lab)

        # median marker
        med = float(np.median(v))
        ax.plot([med], [0.5], marker="o", ms=4.5, color=OKABE_ITO[i % len(OKABE_ITO)])

    ax.set_xlabel(xlabel)
    ax.set_ylabel("ECDF")
    ax.grid(True, which="both")
    if title:
        ax.set_title(title)

    # legend：放外面更干净
    ax.legend(ncol=2, fontsize=9, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


# -----------------------------
# 3) Ridgeline（密度脊线）
# -----------------------------

def plot_ridgeline_density(
    values_by_group: Sequence[np.ndarray],
    group_labels: Sequence[str],
    out_png: str,
    out_pdf: Optional[str] = None,
    title: str = "",
    xlabel: str = "Rel-L2",
    fontsize: Optional[int] = None,
) -> None:
    """Ridgeline：强调分布形状差异（像单细胞文章里常见的脊线图风格）。"""
    if fontsize is None:
        set_pub_style()
    else:
        set_pub_style(fontsize=fontsize)
    _ensure_dir(os.path.dirname(out_png))

    # x grid
    allv = np.concatenate([np.asarray(v).astype(float)[np.isfinite(v)] for v in values_by_group if len(v) > 0])
    if allv.size == 0:
        raise ValueError("No finite values for plotting")
    x_min, x_max = float(np.min(allv)), float(np.max(allv))
    pad = 0.08 * (x_max - x_min + 1e-12)
    grid = np.linspace(x_min - pad, x_max + pad, 240)

    fig_w = 6.8
    fig_h = max(3.0, 0.45 * len(group_labels) + 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    y_offsets = np.arange(len(group_labels))[::-1]  # top -> bottom

    for i, (lab, v) in enumerate(zip(group_labels, values_by_group)):
        v = np.asarray(v).astype(float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        dens = _kde_1d(v, grid)
        y0 = y_offsets[i]
        color = OKABE_ITO[i % len(OKABE_ITO)]

        ax.fill_between(grid, y0, y0 + 0.8 * dens, color=color, alpha=0.55, linewidth=0.0)
        ax.plot(grid, y0 + 0.8 * dens, color="0.2", lw=0.8)

        # median
        med = float(np.median(v))
        ax.plot([med, med], [y0, y0 + 0.75], color="0.15", lw=1.0)

        ax.text(grid[0], y0 + 0.15, lab, ha="left", va="bottom", fontsize=10, color="0.15")

    ax.set_xlabel(xlabel)
    ax.set_yticks([])
    ax.grid(False)
    if title:
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


# -----------------------------
# 4) Point-range（中位数/IQR/P95）
# -----------------------------

def plot_pointrange_stats(
    values_by_group: Sequence[np.ndarray],
    group_labels: Sequence[str],
    out_png: str,
    out_pdf: Optional[str] = None,
    title: str = "",
    ylabel: str = "Rel-L2",
    fontsize: Optional[int] = None,
) -> None:
    """对每个折给出：median + IQR + P95。

    用途：
    - 审稿人快速扫一眼就能判断“哪一折崩了”。
    - 也适合作为 Table 的图形化补充。
    """
    if fontsize is None:
        set_pub_style()
    else:
        set_pub_style(fontsize=fontsize)
    _ensure_dir(os.path.dirname(out_png))

    labels = list(group_labels)
    data = [np.asarray(v).astype(float) for v in values_by_group]

    med = np.array([np.nanmedian(v) for v in data])
    q25 = np.array([np.nanpercentile(v, 25) for v in data])
    q75 = np.array([np.nanpercentile(v, 75) for v in data])
    p95 = np.array([np.nanpercentile(v, 95) for v in data])

    x = np.arange(len(labels))
    fig_w = max(6.0, 0.85 * len(labels))
    fig_h = 3.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.grid(True, axis="y")

    for i in range(len(labels)):
        color = OKABE_ITO[i % len(OKABE_ITO)]
        ax.plot([x[i], x[i]], [q25[i], q75[i]], color="0.25", lw=4.0, solid_capstyle="round")
        ax.plot([x[i], x[i]], [q25[i], q75[i]], color=color, lw=2.0, solid_capstyle="round")
        ax.plot([x[i]], [med[i]], marker="o", ms=6, color="0.1")
        ax.plot([x[i]], [p95[i]], marker="^", ms=6, color="0.1")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)

    # 图例说明（median / p95）
    ax.plot([], [], marker="o", color="0.1", linestyle="None", label="Median")
    ax.plot([], [], marker="^", color="0.1", linestyle="None", label="P95")
    ax.legend(loc="upper left", fontsize=9)

    if title:
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


# -----------------------------
# 5) 一键保存所有跨折对比图
# -----------------------------

def save_all_fold_comparison_plots(
    values_by_group: Sequence[np.ndarray],
    group_labels: Sequence[str],
    out_dir: str,
    metric_name: str = "Rel_L2",
    title_prefix: str = "",
) -> Dict[str, str]:
    """一次性产出 4 张图，全部保存到同一文件夹。"""
    out_dir = _ensure_dir(out_dir)

    files: Dict[str, str] = {}

    # 1) raincloud
    p1 = os.path.join(out_dir, f"{metric_name}_raincloud.png")
    plot_raincloud_by_group(
        values_by_group,
        group_labels,
        out_png=p1,
        out_pdf=os.path.join(out_dir, f"{metric_name}_raincloud.pdf"),
        title=f"{title_prefix}{metric_name} across folds (raincloud)",
        ylabel=metric_name,
    )
    files["raincloud"] = p1

    # 2) ecdf
    p2 = os.path.join(out_dir, f"{metric_name}_ecdf.png")
    plot_ecdf_by_group(
        values_by_group,
        group_labels,
        out_png=p2,
        out_pdf=os.path.join(out_dir, f"{metric_name}_ecdf.pdf"),
        title=f"{title_prefix}{metric_name} across folds (ECDF)",
        xlabel=metric_name,
    )
    files["ecdf"] = p2

    # 3) ridgeline
    p3 = os.path.join(out_dir, f"{metric_name}_ridgeline.png")
    plot_ridgeline_density(
        values_by_group,
        group_labels,
        out_png=p3,
        out_pdf=os.path.join(out_dir, f"{metric_name}_ridgeline.pdf"),
        title=f"{title_prefix}{metric_name} across folds (ridgeline)",
        xlabel=metric_name,
    )
    files["ridgeline"] = p3

    # 4) pointrange
    p4 = os.path.join(out_dir, f"{metric_name}_pointrange.png")
    plot_pointrange_stats(
        values_by_group,
        group_labels,
        out_png=p4,
        out_pdf=os.path.join(out_dir, f"{metric_name}_pointrange.pdf"),
        title=f"{title_prefix}{metric_name} across folds (median/IQR/P95)",
        ylabel=metric_name,
    )
    files["pointrange"] = p4

    return files

