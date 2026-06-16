import torch
from torch.utils.data import Dataset
import numpy as np
import glob
import os
import sys

# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录
project_root = os.path.abspath(os.path.join(current_dir, "../../"))

# 将项目根目录添加到sys.path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.mesh_ops import (
    read_geometry,
    read_loads,
    read_stress_targets,
    normalize_coords,
    compute_lbo_features_placeholder,
)


def build_dataset(data_root_dir, rank_prior=None):
    """
    数据构建工厂函数：
    1. 读取所有截面数据
    2. 计算全局统计量 (力、应力) -> [新增] 自动保存到 data/processed/global_stats.pt
    3. 执行标准化
    4. 构建 Dataset 对象
    """

    # === 1. 路径配置 ===
    coord_path = os.path.join(data_root_dir, "raw/stress_and_coord/aligned_csv")
    force_path = os.path.join(data_root_dir, "raw/force")
    stress_path = os.path.join(data_root_dir, "raw/stress_and_coord/aligned_csv")

    # 获取文件列表并排序
    coord_files = sorted(glob.glob(os.path.join(coord_path, "JY_*_aligned.csv")))
    force_files = sorted(glob.glob(os.path.join(force_path, "JY_*.csv")))
    stress_files = sorted(glob.glob(os.path.join(stress_path, "JY_*_aligned.csv")))

    if len(coord_files) == 0:
        print(f"[Warning] No data found in {coord_path}")
        return StressDataset([], None, None)

    assert len(coord_files) == len(force_files) == len(stress_files), "文件数量不匹配"

    # === 2. 第一遍循环: 读取数据并收集用于计算全局统计量的列表 ===
    all_forces_list = []
    all_stresses_list = []

    print("正在读取数据并处理局部几何...")
    nodes_per_section = []
    sections_raw_data = {}

    for sec_id, (cf, ff, sf) in enumerate(zip(coord_files, force_files, stress_files)):
        # A. 读取
        nodes = read_geometry(sf)
        forces = read_loads(ff)
        num_load_cases = forces.shape[0]

        sections_dict = {
            'nodes': [],
            'geo_scale': [],
            'stresses': [],
            'forces': [],
            'load_ids': [],
            'lbo_evals': [],
            'lbo_evecs': [],
            'sec_ids': [],
        }

        for lc in range(num_load_cases):
            load_case_id = lc + 1 + 200

            if nodes.shape[0] == 0:
                continue

            coor_lc = nodes[nodes[:, 0] == load_case_id, 2:5]
            stress_lc = nodes[nodes[:, 0] == load_case_id, 1]
            force_lc = forces[forces[:, 0] == load_case_id, 1:7]

            all_forces_list.append(force_lc)
            all_stresses_list.append(stress_lc)

            # B. 几何局部归一化
            nodes_norm, centroid, scale = normalize_coords(coor_lc)
            lbo_evals, lbo_evecs = compute_lbo_features_placeholder(nodes_norm)

            sections_dict['nodes'].append(nodes_norm)
            sections_dict['geo_scale'].append(scale)
            sections_dict['stresses'].append(stress_lc)
            sections_dict['forces'].append(force_lc)
            sections_dict['lbo_evals'].append(lbo_evals)
            sections_dict['lbo_evecs'].append(lbo_evecs)
            sections_dict['load_ids'].append(load_case_id)

        if len(sections_dict['nodes']) > 0:
            nodes_per_section.append(sections_dict['nodes'][0].shape[0])
            sections_raw_data[sec_id] = sections_dict

    # === [修改点 1] 计算全局统计量 (Global Min-Max Stats) ===
    if len(all_forces_list) == 0:
        print("[Error] No valid load cases found.")
        return StressDataset([], None, None)

    global_forces = torch.cat(all_forces_list, dim=0)
    global_stresses = torch.cat([s.view(-1, 1) for s in all_stresses_list], dim=0)

    # 计算 Min 和 Max
    force_min = torch.min(global_forces, dim=0)[0]
    force_max = torch.max(global_forces, dim=0)[0]

    stress_min = torch.min(global_stresses)
    stress_max = torch.max(global_stresses)

    # 防止除零 (Max == Min 的情况)
    force_denom = force_max - force_min
    force_denom[force_denom < 1e-6] = 1.0

    stress_denom = stress_max - stress_min
    if stress_denom < 1e-6:
        stress_denom = torch.tensor(1.0)

    print(f"全局力范围: Min={force_min.numpy()}, Max={force_max.numpy()}")
    print(f"全局应力范围: Min={stress_min.item():.4f}, Max={stress_max.item():.4f}")

    # 保存新的统计量
    stats = {
        'force_min': force_min, 'force_max': force_max,
        'stress_min': stress_min, 'stress_max': stress_max
    }

    # --- [新增] 自动保存逻辑开始 ---
    try:
        # 自动定位到 data/processed 目录
        processed_dir = os.path.join(data_root_dir, "processed")
        if not os.path.exists(processed_dir):
            os.makedirs(processed_dir)

        stats_save_path = os.path.join(processed_dir, "global_stats.pt")
        torch.save(stats, stats_save_path)
        print(f"[System] Global stats auto-saved to: {stats_save_path}")
    except Exception as e:
        print(f"[Warning] Failed to auto-save stats: {e}")
    # --- [新增] 自动保存逻辑结束 ---

    # === [修改点 2] 应用 [-1, 1] 归一化 ===
    sample_list = []
    print("正在构建样本列表 (Min-Max Normalization)...")

    for sec_id, data in sections_raw_data.items():
        lbo_vals = data['lbo_evals']
        lbo_vecs = data['lbo_evecs']
        num_cases = len(data['load_ids'])
        geo_scale = data['geo_scale']

        for i in range(num_cases):
            # 公式: 2 * (x - min) / (max - min) - 1
            norm_forces = 2.0 * (data['forces'][i] - force_min) / force_denom - 1.0
            norm_stresses = 2.0 * (data['stresses'][i] - stress_min) / stress_denom - 1.0
            real_stresses = data['stresses'][i]

            sample = (
                data['nodes'][i],
                real_stresses,
                norm_forces,
                data['load_ids'][i],
                lbo_vals[i],
                lbo_vecs[i],
                sec_id,
                geo_scale[i]
            )
            sample_list.append(sample)

    print(f"数据集构建完成，共 {len(sample_list)} 个样本")
    return StressDataset(sample_list, rank_prior, stats)


# 兼容旧名称
build_wing_dataset = build_dataset


class StressDataset(Dataset):
    """自定义数据集类"""

    def __init__(self, dataset_list, rank_prior=None, stats=None):
        self.dataset = dataset_list
        self.rank_prior = rank_prior
        self.stats = stats

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        nodes, stresses, forces, load_id, lbo_vals, lbo_vecs, sec_id, scale = self.dataset[idx]

        if isinstance(scale, torch.Tensor):
            scale_tensor = scale.clone().detach().float()
        else:
            scale_tensor = torch.tensor(scale, dtype=torch.float32)

        return {
            'nodes': nodes,
            'stresses': stresses,
            'forces': forces.view(-1),
            'load_id': torch.tensor(load_id, dtype=torch.long),
            'lbo_evals': lbo_vals,
            'lbo_evecs': lbo_vecs,
            'sec_id': torch.tensor(sec_id, dtype=torch.long),
            'geo_scale': scale_tensor
        }


if __name__ == "__main__":
    # 只要运行此脚本，就会自动生成 global_stats.pt
    root_dir = "../../data"

    print("Running Dataset Builder (Initialization & Stats Generation)...")
    dataset = build_dataset(root_dir)

    if len(dataset) > 0:
        print("\n=== Dataset Check ===")
        print(f"Total samples: {len(dataset)}")