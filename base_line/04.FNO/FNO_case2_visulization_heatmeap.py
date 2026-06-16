import glob
import os
import torch
import numpy as np

# 导入模型定义（从main.py复制必要的类）
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from scipy.stats import spearmanr, linregress
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial import Delaunay, cKDTree
from matplotlib import cm
from matplotlib.colors import Normalize

from sklearn.cluster import KMeans
from scipy.interpolate import griddata
from scipy.spatial import cKDTree


def visualize_stress_cloud_refined(csv_path, mse_values, save_path, num_points=160, grid_density=600,
                                   distance_threshold=300, vmin=None, vmax=None, cmap='viridis'):
    """
    改进版：有限元风格应力云图，几何内部完整显示 + 平滑连续。
    原理：仅保留离原始点集一定距离内的网格点，避免几何内被错误掩盖。

    新增参数：
    - vmin, vmax: 自定义colorbar范围（如果不指定，则自动计算）。超出范围的值不显示（无箭头指示）。
    - cmap: 自定义colormap（默认'viridis'，适合顶级期刊，感知均匀）。
    """

    # === 读取坐标 ===
    df = pd.read_csv(csv_path)
    if 'x' not in df.columns or 'z' not in df.columns:
        raise ValueError("CSV必须包含 'x' 和 'z' 列。")

    x_all = df['y'].values
    y_all = df['z'].values
    points = np.column_stack((x_all, y_all))

    num_original_points = len(points)
    z_selected = np.array(mse_values)

    if len(z_selected) == num_original_points:
        # 如果mse_values数量与原始点匹配，直接使用原始点（避免聚类引起的微小变形）
        selected_x = x_all
        selected_y = y_all
        print("使用原始点，因为长度匹配。")
    else:
        # 否则，使用KMeans选择代表性点
        if len(z_selected) != num_points:
            raise ValueError(f"mse_values长度必须为 {num_points}（聚类时）或匹配原始点数。")
        kmeans = KMeans(n_clusters=num_points, random_state=42)
        kmeans.fit(points)
        selected_points = kmeans.cluster_centers_
        selected_x = selected_points[:, 0]
        selected_y = selected_points[:, 1]
        z_selected = np.array(mse_values)

    # === 生成规则网格（更高分辨率） ===
    grid_x, grid_y = np.mgrid[
                     np.min(x_all):np.max(x_all):grid_density * 1j,
                     np.min(y_all):np.max(y_all):grid_density * 1j
                     ]

    # === 三次插值 ===
    z_grid = griddata(
        (selected_x, selected_y), z_selected,
        (grid_x, grid_y),
        method='cubic'
    )

    # 修正插值可能产生的负值（假设MSE非负）
    z_grid = np.maximum(z_grid, 0)

    # === 距离掩膜：仅保留接近原几何点的区域 ===
    tree = cKDTree(points)
    grid_points = np.vstack((grid_x.ravel(), grid_y.ravel())).T
    dist, _ = tree.query(grid_points, k=1)
    dist_mask = (dist.reshape(grid_x.shape) < distance_threshold)  # 阈值越大，显示范围越宽

    # 应用掩膜
    z_grid_masked = np.where(dist_mask, z_grid, np.nan)

    # === 处理vmin和vmax ===
    if vmin is None:
        vmin = np.nanmin(z_grid_masked)
    if vmax is None:
        vmax = np.nanmax(z_grid_masked)
    # 强制非负（针对MSE）
    vmin = max(vmin, 0)

    # 裁剪数据到vmin-vmax范围
    z_grid_masked = np.clip(z_grid_masked, vmin, vmax)

    # === 计算RMSE值（MSE开根号） ===
    mse_values = np.array(mse_values)
    # 假设mse_values可能有负值（虽不合理），使用绝对值
    abs_mse = np.sqrt(np.abs(mse_values))
    sqrt_max = np.sqrt(np.max(abs_mse))
    sqrt_avg = np.sqrt(np.mean(mse_values))

    # === 绘图（顶级期刊风格：干净、感知均匀配色、高分辨率平滑） ===
    # 计算范围以动态设置figsize，保持比例
    x_range = np.max(x_all) - np.min(x_all)
    y_range = np.max(y_all) - np.min(y_all)
    fig_width = 10
    fig_height = fig_width * (y_range / x_range) if x_range != 0 else fig_width
    plt.figure(figsize=(fig_width, fig_height))

    # 设置等比例轴以避免变形
    plt.gca().set_aspect('equal')

    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    contour = plt.contourf(
        grid_x, grid_y, z_grid_masked,
        levels=500,  # 增加levels以获得更平滑的渐变
        cmap=cmap,  # 默认'viridis'：现代、感知均匀，避免'jet'的非均匀问题
        norm=norm,
        extend='neither'  # 不显示超出范围的值（无箭头）
    )

    # 改进colorbar：更紧凑、字体更大、科学记号（如果需要），添加shrink以防止超出边界
    cbar = plt.colorbar(contour, fraction=0.03, pad=0.02, aspect=40, shrink=0.8)
    cbar.set_label('MSE Value', fontsize=25, labelpad=10)
    cbar.ax.tick_params(labelsize=20)
    # 如果MSE值范围大，可启用科学记号：cbar.formatter.set_powerlimits((0, 0))

    # 添加RMSE文本（右下角，相对坐标）
    text_str = f"MSE: {np.mean(mse_values):.2f}\nRMSE: {sqrt_avg:.2f}"
    plt.text(0.95, 0.05, text_str, ha='right', va='bottom', transform=plt.gca().transAxes,
             fontsize=20, bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
             multialignment='left')  # 添加多行对齐设置

    # 移除轴线和刻度，保持焦点在云图上
    plt.axis('off')

    # 紧凑布局，确保无多余空白
    plt.tight_layout(pad=0)

    # 保存为高分辨率PNG（适合期刊投稿）
    plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

    print(f"✅ 云图已保存到: {save_path}")


if __name__ == '__main__':
    # 设置路径与参数
    MSE_file_path = r"D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Results\04.FNO_Prediction"
    coord_path = r"D:\第五篇论文代码环境\歼35A+战斗机光滑款\Fuselage_coordinate_xyz.csv"
    save_path = r"D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Results\04.FNO_Prediction/"

    MSE_files = glob.glob(os.path.join(MSE_file_path, "MSE_visulization_*.csv"))  # 拼接所有文件
    MSE_files.sort()  # 按照顺序读取

    num_section = len(MSE_files)  # 截面数量
    MSE_all_section = []

    for i in range(num_section):
        MSE_all_section.append(pd.read_csv(MSE_files[i]))

    MSE_all_section_value = pd.concat(MSE_all_section, ignore_index=True).values.flatten()
    print(f"MSE_all_section_value: {MSE_all_section_value}")

    # 示例调用：自定义colorbar范围（根据你的数据调整vmin/vmax，例如最小MSE到最大MSE）
    # 如果不指定vmin/vmax，则自动范围
    visualize_stress_cloud_refined(
        coord_path,
        MSE_all_section_value,
        save_path + 'FNO_error.png',
        num_points=1600,
        grid_density=2400,  # 增加grid_density以获得更高分辨率和更平滑效果
        distance_threshold=1,
        vmin=0,  # 调整为0以避免负值
        vmax=2000,  # 示例：自定义最大值（根据你的MSE数据调整）
        cmap='plasma'  # 备选：'plasma'或'inferno'也适合期刊，温暖色调表示高值
    )