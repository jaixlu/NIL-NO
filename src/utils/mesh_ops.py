import pandas as pd
import numpy as np
import torch
import glob
import os

def read_geometry(path):
    """读取几何节点坐标 (N, 3)"""
    df = pd.read_csv(path, header=None) # 假设无表头
    coords = df.values.astype(np.float32)
    return torch.from_numpy(coords)

def read_loads(path):
    """读取宏观力向量 (160, 6)"""
    df = pd.read_csv(path)
    loads = df.values.astype(np.float32)
    return torch.from_numpy(loads)

def read_stress_targets(path, num_nodes, num_cases=160):
    """
    读取应力结果并重塑
    输入csv格式假设: [Case_ID, Stress_Value, x, y, z] (根据你的描述推测)
    返回: (num_cases, num_nodes, 1)
    """
    df = pd.read_csv(path) # 假设有表头
    
    # 这里假设第二列是应力值，第一列是工况号
    # 实际使用时请根据 csv 具体的列索引修改，比如 df.iloc[:, 1]
    stress_values = df.iloc[:, 1].values.astype(np.float32)
    
    # 完整性检查
    if len(stress_values) != num_nodes * num_cases:
        raise ValueError(f"应力数据行数不匹配: 期望 {num_nodes*num_cases}, 实际 {len(stress_values)}")
        
    # 重塑为 (工况, 节点, 1)
    stress_tensor = torch.from_numpy(stress_values).reshape(num_cases, num_nodes, 1)
    return stress_tensor

def normalize_coords(coords):
    """
    几何归一化 (局部): 中心化 + 缩放到单位球
    返回: 归一化后的坐标, 质心, 缩放因子
    """
    centroid = torch.mean(coords, dim=0, keepdim=True)
    coords_centered = coords - centroid
    # 计算最大模长
    max_dist = torch.max(torch.sqrt(torch.sum(coords_centered**2, dim=1)))
    coords_norm = coords_centered / max_dist
    return coords_norm, centroid, max_dist

def compute_lbo_features_placeholder(coords, k=10):
    """
    [难点一] 泛函映射模块的 LBO 接口
    TODO: 在 src/geometry/spectral.py 中实现具体的 Cotangent Laplacian 计算
    """
    num_nodes = coords.shape[0]
    # 这里先返回随机数占位，保持维度正确以便跑通 pipeline
    # 真实情况应返回: eigen_vectors (N, k), eigen_values (k,)
    dummy_evals = torch.rand(k)
    dummy_evecs = torch.rand(num_nodes, k)
    return dummy_evals, dummy_evecs