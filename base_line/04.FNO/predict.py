#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FNO模型预测脚本
使用训练好的模型对新的样本进行预测
"""

import os
import torch
import numpy as np
import scipy.io as sio
from utilities3 import MatReader, LpLoss
from plotting import plotField  # 假设plotting模块可用
from timeit import default_timer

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


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def compl_mul2d(self, a, b):
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1, device=x.device,
                             dtype=torch.cfloat)
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2],
                                                                    self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2],
                                                                     self.weights2)
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


class SimpleBlock2d(nn.Module):
    def __init__(self, modes1, modes2, width):
        super(SimpleBlock2d, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.fc0 = nn.Linear(3, self.width)

        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)

        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

        self.bn0 = nn.BatchNorm2d(self.width)
    def forward(self, x):
        batchsize = x.shape[0]
        size_x, size_y = x.shape[1], x.shape[2]

        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)

        x1 = self.conv0(x)
        x2 = self.w0(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2
        x = self.bn0(x)
        x = F.relu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2
        x = self.bn0(x)
        x = F.relu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2
        x = self.bn0(x)
        x = F.relu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2

        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


class Net2d(nn.Module):
    def __init__(self, modes, width):
        super(Net2d, self).__init__()
        self.conv1 = SimpleBlock2d(modes, modes, width)

    def forward(self, x):
        x = self.conv1(x)
        return x.squeeze()


def load_model(model_path, modes, width, device):
    print(f"正在加载模型: {model_path}")
    model = torch.load(model_path, map_location=device)
    model.eval()
    print("模型加载完成！")
    return model


def compute_stress_feature(stress_data, thresholds=[600, 500, 400, 300, 200, 150, 100, 40],
                           ratios=[0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1], stress_mean=0.0, stress_std=1.0):
    """
    计算应力特征分数
    """
    # 确保输入是1D数组
    stress_data = stress_data.flatten()
    stress_data = stress_data * stress_std + stress_mean  # 反标准化（如果需要）

    num_nodes = stress_data.shape[0]

    # 将阈值和比例转换为张量，与stress_data相同设备
    device = torch.device('cpu')  # 默认cpu
    thresholds_tensor = torch.tensor(thresholds, dtype=torch.float32, device=device)
    ratios_tensor = torch.tensor(ratios, dtype=torch.float32, device=device)

    # 拓展维度以便于广播机制比较
    stress_data = torch.tensor(stress_data, device=device).unsqueeze(1)  # (num_nodes,1)
    thresholds_tensor = thresholds_tensor.unsqueeze(0)  # (1, num_thresholds)

    # 比较每个节点是否超过阈值
    greater_than_threshold = stress_data > thresholds_tensor  # (num_nodes, num_thresholds)
    B = greater_than_threshold.sum(dim=0).float()  # (num_thresholds,)

    # 加权求得分
    stress_score = torch.sum(B * ratios_tensor)

    return stress_score


def compute_danger_ranking(y_pred, case_ids, stress_mean=0.0, stress_std=1.0):
    """
    计算所有样本的危险程度分数并排序
    """
    num_samples = y_pred.shape[0]
    danger_scores = []

    print(f"开始计算 {num_samples} 个样本的危险程度分数...")

    for i in range(num_samples):
        # 计算每个样本的危险分数
        stress_data = y_pred[i]
        score = compute_stress_feature(stress_data, stress_mean=stress_mean, stress_std=stress_std)
        danger_scores.append(score.item())

        if (i + 1) % 50 == 0:  # 每50个样本显示一次进度
            print(f"已处理 {i + 1}/{num_samples} 个样本")

    # 转换为numpy数组
    danger_scores = np.array(danger_scores)

    # 创建排序索引（从高到低，分数越高越危险）
    sorted_indices = np.argsort(danger_scores)[::-1]

    # 构建排序结果
    ranking_results = {
        'danger_scores': danger_scores,
        'sorted_indices': sorted_indices,
        'sorted_scores': danger_scores[sorted_indices],
        'sample_rankings': np.arange(1, num_samples + 1)[sorted_indices],  # 排名（1为最危险）
        'case_ids': case_ids,  # 工况ID数组
        'sorted_case_ids': case_ids[sorted_indices]  # 排序后的工况ID
    }

    print(f"危险程度计算完成！")
    print(f"最高危险分数: {np.max(danger_scores):.4f}")
    print(f"最低危险分数: {np.min(danger_scores):.4f}")
    print(f"平均危险分数: {np.mean(danger_scores):.4f}")

    return ranking_results


def compute_correlation_coefficient(predictions, prior_rank):
    """
    计算相关系数
    注意: predictions 和 ground_truths 已经是反归一化的，所以 stress_std=1, stress_mean=0
    """

    pred_scores = []
    for lc in range(len(predictions)):
        temp_pred_scores = torch.tensor(predictions[lc], dtype=torch.float32)

        temp_pred_scores = compute_stress_feature(temp_pred_scores, stress_std=1, stress_mean=0)

        pred_scores.append(temp_pred_scores)

    pred_scores_tensor = torch.stack(pred_scores)

    # 计算截面级排序损失
    _, pred_sort_indices = torch.sort(pred_scores_tensor, descending=False)
    pred_ranks = torch.argsort(pred_sort_indices) + 1

    corr, _ = spearmanr(pred_ranks.numpy(), prior_rank)
    print(f"相关系数: {corr:.4f}")

    return corr, pred_ranks, prior_rank


def predict(model, data_path, device, save_path, r=4, s=50, batch_size=1):
    """
    使用训练好的模型进行预测

    参数:
        model: 训练好的模型
        data_path: 新数据文件路径
        device: 计算设备
        save_path: 结果保存路径
        r: 降采样率
        s: 网格尺寸
        batch_size: 批次大小
    """
    print("开始加载新数据...")

    # 加载新数据
    reader = MatReader(data_path)
    boundCoeff = reader.read_field('boundCoeff')
    coord_x = reader.read_field('coord_x')
    coord_y = reader.read_field('coord_y')
    sol = reader.read_field('sol')
    range_vals = reader.read_field('range_vals') # 用于反归一化的范围值
    min_val = reader.read_field('min_stress') # 用于反归一化的最小值

    n_samples = boundCoeff.shape[0]
    print(f"数据样本数: {n_samples}")

    # 降采样
    x_new = boundCoeff[:, ::r, ::r][:, :s, :s]
    grid_x_new = coord_x[:, ::r, ::r][:, :s, :s]
    grid_y_new = coord_y[:, ::r, ::r][:, :s, :s]
    y_new = sol[:, ::r, ::r][:, :s, :s] if sol is not None else None

    # 构建输入
    grid_x_new = grid_x_new.reshape(n_samples, s, s, 1)
    grid_y_new = grid_y_new.reshape(n_samples, s, s, 1)
    x_new = x_new.reshape(n_samples, s, s, 1)
    x_input = torch.cat([x_new, grid_x_new, grid_y_new], dim=-1)

    # 创建数据加载器
    if y_new is not None:
        dataset = torch.utils.data.TensorDataset(x_input, y_new)
    else:
        dataset = torch.utils.data.TensorDataset(x_input)
    new_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 预测
    print("开始进行预测...")
    pred = torch.zeros(n_samples, s, s)
    index = 0
    t1 = default_timer()
    myloss = LpLoss(size_average=False)
    test_l2 = 0.0 if y_new is not None else None

    with torch.no_grad():
        for batch in new_loader:
            x = batch[0].to(device)
            out = model(x)
            out_unnorm = out.cpu() * range_vals + min_val  # 反归一化
            pred[index:index + batch_size] = out_unnorm

            if y_new is not None:
                y = batch[1].to(device)
                test_l2 += myloss(out.view(batch_size, -1), y.view(batch_size, -1)).item()

            # 可视化（可选）
            # for i in range(batch_size):
            #     perm_print = x[i, :, :, 0].cpu().numpy()
            #     disp_pred = out[i].cpu().numpy()
            #     if y_new is not None:
            #         disp_true = y[i].cpu().numpy()
            #         plotField(perm_print, disp_pred, disp_true, index + i, save_path, "Prediction")
            #     else:
            #         # 如果无ground truth，只绘制预测
            #         # 调整plotField函数或添加条件
            #         pass

            index += batch_size

    t2 = default_timer()
    prediction_time = t2 - t1

    if test_l2 is not None:
        test_l2 /= n_samples
        print(f"测试L2误差: {test_l2:.4f}")

    # 保存结果
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    results_dict = {
        'x_input': x_input.numpy(),
        'y_pred': pred.numpy(),
        'prediction_time': prediction_time
    }
    if y_new is not None:
        results_dict['y_true'] = y_new.numpy()
        results_dict['test_l2'] = test_l2

    sio.savemat(save_path + 'fno_prediction_results.mat', mdict=results_dict)

    print(f"预测结果已保存到: {save_path}fno_prediction_results.mat")

    return pred.numpy()


def visualize_stress_cloud_refined(csv_path, mse_values, save_path, num_points=160, grid_density=600, distance_threshold=300):
    """
    改进版：有限元风格应力云图，几何内部完整显示 + 平滑连续。
    原理：仅保留离原始点集一定距离内的网格点，避免几何内被错误掩盖。
    """

    # === 读取坐标 ===
    df = pd.read_csv(csv_path)
    if 'x' not in df.columns or 'z' not in df.columns:
        raise ValueError("CSV必须包含 'x' 和 'z' 列。")

    x_all = df['x'].values
    y_all = df['z'].values
    points = np.column_stack((x_all, y_all))

    # === 代表性点 ===
    kmeans = KMeans(n_clusters=num_points, random_state=42)
    kmeans.fit(points)
    selected_points = kmeans.cluster_centers_
    selected_x = selected_points[:, 0]
    selected_y = selected_points[:, 1]
    z_selected = np.array(mse_values)

    if len(z_selected) != num_points:
        raise ValueError(f"mse_values长度必须为 {num_points}")

    # === 生成规则网格 ===
    grid_x, grid_y = np.mgrid[
        np.min(x_all):np.max(x_all):grid_density*1j,
        np.min(y_all):np.max(y_all):grid_density*1j
    ]

    # === 三次插值 ===
    z_grid = griddata(
        (selected_x, selected_y), z_selected,
        (grid_x, grid_y),
        method='cubic'
    )

    # === 距离掩膜：仅保留接近原几何点的区域 ===
    tree = cKDTree(points)
    grid_points = np.vstack((grid_x.ravel(), grid_y.ravel())).T
    dist, _ = tree.query(grid_points, k=1)
    dist_mask = (dist.reshape(grid_x.shape) < distance_threshold)  # 阈值越大，显示范围越宽

    # 应用掩膜
    z_grid_masked = np.where(dist_mask, z_grid, np.nan)

    # === 绘图 ===
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(
        grid_x, grid_y, z_grid_masked,
        levels=200, cmap='jet', antialiased=True
    )

    cbar = plt.colorbar(contour, fraction=0.03, pad=0.02)
    cbar.set_label('MSE Value', fontsize=12)

    plt.axis('off')
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()

    print(f"✅ 云图已保存到: {save_path}")


if __name__ == "__main__":
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 设置路径和参数（需匹配训练时）
    model_path = "../04.FNO/Case_1/model/Darcy"  # 模型权重路径（调整为实际路径）
    data_path = "../Data/04.FNO-data/Darcy_Triangular_FNO_2.mat"  # 新数据路径（调整为实际新数据路径）
    prior_path = r"D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\先验知识框架结果\ZJS_2.csv"  # 先验数据路径（调整为实际先验数据路径）
    coord_path = r"D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 30分辨率\Data\01.GC-FNO\coord_origin\Fuselage_coordinate_xyz.csv"
    save_path = "../Results/04.FNO_Prediction/"  # 预测结果保存路径
    modes = 16
    width = 32
    r = 4
    s = 50
    batch_size = 1

    # 加载先验知识
    prior_data = pd.read_csv(prior_path)
    prior_rank = prior_data['last_rank_ind'].values.astype(int)

    # 加载模型
    model = load_model(model_path, modes, width, device)

    # 进行预测
    predictions = predict(model, data_path, device, save_path, r=r, s=s, batch_size=batch_size)


    # 计算工况排序
    case_ids = np.arange(200, 200 + len(predictions))  # 假设case_ids为样本索引，从0开始
    ranking_results = compute_danger_ranking(predictions, case_ids)


    # 计算与先验知识排序的相似性
    corr, pred_ranks, prior_rank = compute_correlation_coefficient(predictions, prior_rank)
    # 假设 pred_ranks 和 prior_rank 已定义
    mse = np.mean((pred_ranks.numpy() - prior_rank) ** 2)
    print(f"MSE: {mse:.4f}")
    MSE_visulization = (pred_ranks.numpy() - prior_rank) ** 2

    df_mse = pd.DataFrame(MSE_visulization, columns=['MSE'])
    df_mse.to_csv(save_path + 'MSE_visulization_1.csv', index=False)

    # 可视化程序
    visualize_stress_cloud_refined(coord_path, MSE_visulization, save_path+'fig1.png', num_points=160)

    # 保存排序结果（可选）
    ranking_save_path = save_path + 'fno_ranking_results.mat'
    sio.savemat(ranking_save_path, mdict=ranking_results)
    print(f"排序结果已保存到: {ranking_save_path}")

    # 可视化相关性
    # 1. 直线拟合散点图
    plt.figure(figsize=(8, 6))
    plt.scatter(prior_rank, pred_ranks.numpy(), alpha=0.7, label='Data Points')
    slope, intercept, r_value, p_value, std_err = linregress(prior_rank, pred_ranks.numpy())
    plt.plot(prior_rank, slope * prior_rank + intercept, color='red', label=f'Fit: y = {slope:.2f}x + {intercept:.2f}\nR² = {r_value**2:.4f}')
    plt.xlabel('Prior Rank')
    plt.ylabel('Predicted Rank')
    plt.title('Scatter Plot with Linear Fit: Prior vs Predicted Ranks')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path + 'scatter_fit.png')
    plt.close()


    print("\n预测任务完成！")


