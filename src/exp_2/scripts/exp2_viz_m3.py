# -*- coding: utf-8 -*-
"""exp2_viz_m3.py

实验二 / M3 专属可视化（仅 Ours）：
- Fig3a：跨折分布图（箱线图 / 小提琴图）
- Fig3b：K-shot 增益图（K0 -> K5 的改变量）

本文件只负责“画图函数”。
数据读取与统计汇总在 scripts/40_summarize_and_plot_ours.py。
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 视觉风格（顶刊风格：干净、克制、可读性强）
# =========================================================


def set_publication_style() -> None:
    """设置一套相对“顶刊友好”的 matplotlib 样式。

    说明：这里**允许**自定义配色/样式（与训练无关）。
    """
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def _default_palette(n: int) -> List[str]:
    """柔和、可区分的配色（Tableau 风格）。"""
    base = [
        "#4C78A8",
        "#F58518",
        "#54A24B",
        "#E45756",
        "#72B7B2",
        "#B279A2",
        "#FF9DA6",
        "#9D755D",
        "#BAB0AC",
    ]
    if n <= len(base):
        return base[:n]
    # 不够就循环（n 通常<=7）
    out = []
    for i in range(n):
        out.append(base[i % len(base)])
    return out


def plot_metric_distribution_by_fold(
    *,
    all_rows: List[Dict],
    metric: str,
    setting: str,
    fold_labels: Dict[int, str],
    save_path: str,
    kind: str = "violin",
    title: str | None = None,
    jitter: bool = True,
    seed: int = 0,
) -> None:
    """跨折分布图（横轴=折/截面，纵轴=样本级指标分布）。

    这是你要的“避免平均值掩盖崩溃”的稳定性可视化：
    - 每个折（=目标截面/几何）在 Query 上会有很多样本。
    - 我们对每折画一个 violin/box 展示该折样本指标分布。

    Args:
      all_rows: 逐样本长表（来自 query_k?.csv 读取后的拼接），必须包含 Fold/Setting/metric。
      metric: 例如 "Rel_L2"
      setting: "k0" 或 "k5"
      fold_labels: {fold_id: "sec_name"}，用于 x 轴标签。
      kind: "violin" 或 "box"
    """
    set_publication_style()

    # 过滤出指定 setting
    rows = [r for r in all_rows if str(r.get("Setting")) == str(setting)]
    if len(rows) == 0:
        print(f"[DistByFold] No rows for setting={setting}")
        return

    # fold -> values
    fold_to_vals: Dict[int, List[float]] = {}
    for r in rows:
        try:
            f = int(r.get("Fold"))
        except Exception:
            continue
        try:
            v = float(r.get(metric))
        except Exception:
            continue
        if v != v:
            continue
        fold_to_vals.setdefault(f, []).append(v)

    folds_sorted = [f for f in sorted(fold_to_vals.keys()) if f in fold_labels]
    if len(folds_sorted) == 0:
        folds_sorted = sorted(fold_to_vals.keys())

    values = [fold_to_vals[f] for f in folds_sorted]
    labels = [fold_labels.get(f, f"sec_{f:02d}") for f in folds_sorted]

    # 画布尺寸随折数自适应
    w = max(7.5, 0.9 * len(folds_sorted) + 2.0)
    h = 4.6
    fig, ax = plt.subplots(figsize=(w, h))

    palette = _default_palette(len(folds_sorted))

    if kind == "box":
        bp = ax.boxplot(
            values,
            labels=labels,
            patch_artist=True,
            showfliers=False,
            widths=0.55,
        )
        for i, box in enumerate(bp["boxes"]):
            box.set_facecolor(palette[i])
            box.set_alpha(0.55)
            box.set_edgecolor("#222222")
            box.set_linewidth(1.0)
        for k in ["medians", "whiskers", "caps"]:
            for line in bp[k]:
                line.set_color("#222222")
                line.set_linewidth(1.0)
    else:
        parts = ax.violinplot(
            values,
            showmeans=False,
            showmedians=True,
            showextrema=False,
            widths=0.82,
        )
        # violin 主体
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor(palette[i])
            body.set_edgecolor("#222222")
            body.set_alpha(0.55)
            body.set_linewidth(0.9)
        # 中位数线
        if "cmedians" in parts:
            parts["cmedians"].set_color("#222222")
            parts["cmedians"].set_linewidth(1.2)
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels)

        # 叠加一个窄 box（更利于论文阅读）
        bp = ax.boxplot(
            values,
            widths=0.15,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.2},
            boxprops={"edgecolor": "#222222", "linewidth": 1.0},
            whiskerprops={"color": "#222222", "linewidth": 1.0},
            capprops={"color": "#222222", "linewidth": 1.0},
        )
        for b in bp["boxes"]:
            b.set_facecolor("white")
            b.set_alpha(0.75)

    # 抖动散点（展示离群/崩溃）
    if jitter:
        rng = np.random.default_rng(seed)
        for i, vals in enumerate(values, start=1):
            if len(vals) == 0:
                continue
            xs = rng.normal(loc=i, scale=0.06, size=len(vals))
            ax.scatter(xs, vals, s=10, c="#111111", alpha=0.20, linewidths=0)

    # 美化
    ax.set_ylabel(metric)
    if title is None:
        title = f"Cross-fold distribution on Query ({metric}, setting={setting})"
    ax.set_title(title, pad=10)

    # 只画 y 方向浅网格
    ax.yaxis.grid(True, linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    # x 标签太长则旋转
    if any(len(x) > 6 for x in labels):
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    ensure_dir(os.path.dirname(save_path))
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[DistByFold] Saved: {save_path}")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _split_by_setting(per_fold_rows: List[Dict]) -> Dict[str, Dict[str, List[float]]]:
    """把 per_fold_rows 整理成：

    out[metric_name][setting] = [values across folds]
    """
    # 找出所有 metric 字段
    if len(per_fold_rows) == 0:
        return {}

    keys = [k for k in per_fold_rows[0].keys() if k not in {"Fold", "Setting"}]
    out: Dict[str, Dict[str, List[float]]] = {k: {} for k in keys}

    for r in per_fold_rows:
        setting = str(r["Setting"])
        for k in keys:
            out[k].setdefault(setting, []).append(float(r[k]))

    return out


def plot_fig3a_distribution(
    per_fold_rows: List[Dict],
    metric_names: List[str],
    save_dir: str,
    kind: str = "violin",
) -> None:
    """Fig3a：跨折分布图。

    Args:
      per_fold_rows: 每行是一折（×seed）聚合后的值，至少包含 Fold/Setting + 指标
      metric_names: 需要画的指标（例如 ["Top1_MAE", "Max_Stress_Rel_Err", "E_max"]）
      kind: "violin" 或 "box"
    """
    ensure_dir(save_dir)

    data = _split_by_setting(per_fold_rows)
    settings = sorted({str(r["Setting"]) for r in per_fold_rows})

    for metric in metric_names:
        if metric not in data:
            print(f"[Fig3a] metric not found: {metric}")
            continue

        values_by_setting = [data[metric].get(s, []) for s in settings]

        plt.figure(figsize=(7, 4.5))
        if kind == "box":
            plt.boxplot(values_by_setting, labels=settings, showmeans=True)
        else:
            parts = plt.violinplot(values_by_setting, showmeans=True, showmedians=True)
            # 不指定颜色，遵循你的风格偏好
            plt.xticks(range(1, len(settings) + 1), settings)

        plt.ylabel(metric)
        plt.title(f"Fig3a Distribution: {metric}")
        plt.grid(True, linestyle="--", alpha=0.3)
        out = os.path.join(save_dir, f"dist_{metric}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"[Fig3a] Saved: {out}")


def plot_fig3b_gain(
    per_fold_rows: List[Dict],
    metric_names: List[str],
    save_dir: str,
    k0_name: str = "k0",
    k5_name: str = "k5",
) -> None:
    """Fig3b：K-shot 增益图（K0 -> K5）。

    增益定义：gain = metric(k0) - metric(k5)
    （多数 error 指标越小越好，因此 gain > 0 表示 k5 更好）
    """
    ensure_dir(save_dir)

    # fold -> {setting -> row}
    fold_map: Dict[int, Dict[str, Dict]] = {}
    for r in per_fold_rows:
        f = int(r["Fold"])
        s = str(r["Setting"])
        fold_map.setdefault(f, {})[s] = r

    folds_sorted = sorted(fold_map.keys())

    for metric in metric_names:
        gains: List[float] = []
        xs: List[int] = []

        for f in folds_sorted:
            row_k0 = fold_map[f].get(k0_name)
            row_k5 = fold_map[f].get(k5_name)
            if row_k0 is None or row_k5 is None:
                continue
            if metric not in row_k0 or metric not in row_k5:
                continue
            gain = float(row_k0[metric]) - float(row_k5[metric])
            xs.append(f)
            gains.append(gain)

        if len(xs) == 0:
            print(f"[Fig3b] No valid folds for metric: {metric}")
            continue

        plt.figure(figsize=(7, 4.5))
        plt.plot(xs, gains, marker="o")
        plt.axhline(0.0, linestyle="--", linewidth=1)
        plt.xlabel("Fold (target_sec_id)")
        plt.ylabel(f"Gain ({k0_name} - {k5_name})")
        plt.title(f"Fig3b Gain: {metric}")
        plt.grid(True, linestyle="--", alpha=0.3)

        out = os.path.join(save_dir, f"gain_{metric}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"[Fig3b] Saved: {out}")
