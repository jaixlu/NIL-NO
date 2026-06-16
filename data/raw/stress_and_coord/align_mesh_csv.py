import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import os
import glob
from tqdm import tqdm


def process_single_file(input_path, output_path):
    """
    处理单个 CSV 文件：
    1. 读取数据
    2. 选取第一个工况作为标准几何
    3. 将所有其他工况的应力映射到标准几何坐标上
    4. 输出格式与输入完全一致的 CSV
    """
    # 1. 读取 CSV (无表头，手动指定列名)
    # 格式: Col 0=CaseID, Col 1=Stress, Col 2=X, Col 3=Y, Col 4=Z
    df = pd.read_csv(input_path, header=None, names=['LoadCase', 'Stress', 'X', 'Y', 'Z'])

    # 获取所有工况 ID
    # 使用 sort_values 确保顺序，通常取最小的 ID (如 201) 作为基准
    unique_cases = sorted(df['LoadCase'].unique())
    ref_case_id = unique_cases[0]

    # 2. 提取标准几何模板 (Reference Geometry)
    df_ref = df[df['LoadCase'] == ref_case_id].copy()
    ref_nodes = df_ref[['X', 'Y', 'Z']].values  # (N_ref, 3)
    N_ref = len(ref_nodes)

    # 准备结果列表
    aligned_blocks = []

    # 3. 遍历所有工况进行对齐
    for case_id in unique_cases:
        # 获取当前工况数据
        df_case = df[df['LoadCase'] == case_id]

        if case_id == ref_case_id:
            # 如果是基准工况，直接使用原始数据
            # 为了保证浮点数精度一致，统一构建新 DataFrame
            block = df_case.copy()
        else:
            # === 核心逻辑：基于坐标的最近邻插值 ===
            case_nodes = df_case[['X', 'Y', 'Z']].values
            case_stress = df_case['Stress'].values

            # 构建 KDTree (当前工况的节点树)
            tree = cKDTree(case_nodes)

            # 查询标准节点在当前工况中最近的点
            # dists: 距离, idxs: 对应 case_nodes 中的索引
            dists, idxs = tree.query(ref_nodes, k=1)

            # 映射应力值
            aligned_stress = case_stress[idxs]

            # 构建该工况的数据块
            # 注意：这里强制使用 ref_nodes 的坐标！从而保证几何完全一致
            block = pd.DataFrame({
                'LoadCase': np.full(N_ref, case_id, dtype=int),
                'Stress': aligned_stress,
                'X': ref_nodes[:, 0],
                'Y': ref_nodes[:, 1],
                'Z': ref_nodes[:, 2]
            })

        aligned_blocks.append(block)

    # 4. 合并并保存
    df_aligned = pd.concat(aligned_blocks, ignore_index=True)

    # 输出 CSV (不带表头 header=False, 不带索引 index=False)
    # 保持与原始输入完全一致的格式
    df_aligned.to_csv(output_path, index=False, header=False, float_format='%.6f')

    return ref_case_id, N_ref


def batch_process_all():
    # --- 配置路径 ---
    input_dir = "./"  # 输入 CSV 所在文件夹 (当前目录)
    output_dir = "./aligned_csv"  # 输出文件夹

    # 查找所有 JY_*_processed.csv 文件
    search_pattern = os.path.join(input_dir, "JY_*_processed.csv")
    files = glob.glob(search_pattern)

    if not files:
        print("未找到匹配的 JY_*_processed.csv 文件，请检查路径。")
        return

    os.makedirs(output_dir, exist_ok=True)
    print(f"找到 {len(files)} 个文件，准备开始处理...")
    print(f"输出目录: {output_dir}\n")

    # 进度条遍历
    for file_path in tqdm(files, desc="Processing Files"):
        file_name = os.path.basename(file_path)
        # 构造输出文件名: JY_1_processed.csv -> JY_1_aligned.csv
        out_name = file_name.replace("_processed.csv", "_aligned.csv")
        output_path = os.path.join(output_dir, out_name)

        try:
            ref_id, n_nodes = process_single_file(file_path, output_path)
            # 可选：打印每个文件的处理摘要
            # tqdm.write(f"  Processed {file_name}: Ref Case {ref_id}, Fixed Nodes={n_nodes}")
        except Exception as e:
            print(f"\n[Error] 处理文件 {file_name} 失败: {e}")

    print("\n所有文件处理完成！")


if __name__ == "__main__":
    batch_process_all()