import numpy as np
import torch
import os
import yaml
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import Subset
from mpl_toolkits.mplot3d import Axes3D


# 复用之前的支配排序逻辑 (省略 calculate_domination_score_standalone 以节省篇幅，保持不变)
# ... (请确保包含 calculate_domination_score_standalone) ...

def save_config(config, save_dir):
    with open(os.path.join(save_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)


def load_config(save_dir):
    with open(os.path.join(save_dir, 'config.yaml'), 'r') as f:
        return yaml.safe_load(f)


# ... (split_exp1_extrapolation 保持不变) ...

class EngineeringMetrics:
    # ... (compute 方法保持不变) ...
    pass


# ================= 新增：绘图工具 =================

def plot_degradation_curve(df, save_dir):
    """
    绘制退化曲线：Danger Score (x) vs Metrics (y)
    """
    # 假设 df 中有 'Danger_Score' 和 'Rel_L2' 列
    plt.figure(figsize=(10, 6))

    # 区分 ID 和 OOD
    id_data = df[df['Split'] == 'test_id']
    ood_data = df[df['Split'] == 'test_ood']

    plt.scatter(id_data['Danger_Score'], id_data['Rel_L2'],
                alpha=0.6, label='Test-ID (Low/Mid)', c='blue', s=30)
    plt.scatter(ood_data['Danger_Score'], ood_data['Rel_L2'],
                alpha=0.6, label='Test-OOD (High)', c='red', s=30)

    plt.xlabel('Danger Score (Load Severity)')
    plt.ylabel('Relative L2 Error')
    plt.title('Performance Degradation Curve')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.savefig(os.path.join(save_dir, 'degradation_curve.png'), dpi=300)
    plt.close()


def visualize_worst_case(nodes, y_true, y_pred, danger_score, metrics, save_path):
    """
    可视化最差样本
    """
    fig = plt.figure(figsize=(18, 5))

    # 统一色标
    vmin = min(y_true.min(), y_pred.min())
    vmax = max(y_true.max(), y_pred.max())

    # 1. GT
    ax1 = fig.add_subplot(131, projection='3d')
    p1 = ax1.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=y_true, cmap='turbo', vmin=vmin, vmax=vmax, s=5)
    ax1.set_title(f"Ground Truth\nMax Stress: {y_true.max():.2f} MPa")
    ax1.axis('off')

    # 2. Pred
    ax2 = fig.add_subplot(132, projection='3d')
    p2 = ax2.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=y_pred, cmap='turbo', vmin=vmin, vmax=vmax, s=5)
    ax2.set_title(f"Prediction\nMax Stress: {y_pred.max():.2f} MPa")
    ax2.axis('off')

    # 3. Error
    err = np.abs(y_true - y_pred)
    ax3 = fig.add_subplot(133, projection='3d')
    p3 = ax3.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=err, cmap='Reds', s=5)
    ax3.set_title(f"Abs Error Map\nRel L2: {metrics['Rel_L2']:.4f}")
    ax3.axis('off')

    plt.suptitle(f"Worst Case Analysis (Danger Score: {danger_score:.2f})", fontsize=14)
    plt.colorbar(p1, ax=ax1, fraction=0.03)
    plt.colorbar(p2, ax=ax2, fraction=0.03)
    plt.colorbar(p3, ax=ax3, fraction=0.03)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()