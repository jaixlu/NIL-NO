import os
import sys
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.insert(0, project_root)

from src.train.dataset import build_dataset
from src.train.data_bridge import DataBridge
from src.model.spectral_backbone import SpectralOperator
from src.exp_1.exp1_utils import load_config, EngineeringMetrics, plot_degradation_curve, visualize_worst_case


def eval_exp1():
    # === 1. 加载配置与路径 ===
    exp_dir = os.path.join(project_root, 'results', 'Exp1_Baseline_Sec6')
    if not os.path.exists(exp_dir):
        print(f"Error: Experiment directory {exp_dir} not found. Run train_exp1.py first.")
        return

    CONFIG = load_config(exp_dir)
    device = CONFIG['device']

    dirs = {k: os.path.join(exp_dir, k) for k in ['Splits', 'Checkpoints', 'Metrics', 'Figures', 'Tables']}
    for d in dirs.values(): os.makedirs(d, exist_ok=True)

    # === 2. 恢复数据划分 (Re-construct Datasets) ===
    print("Loading Datasets and Split Indices...")
    full_dataset = build_dataset(os.path.join(project_root, 'data'))

    # 加载索引
    # 注意：train_exp1.py 保存了 train/val/test_id/test_ood 四个 split 的 indices。
    # 这里我们至少需要 test_id/test_ood 用于评估，并额外需要 train 用于绘制 "训练集最差工况"。
    indices = {
        'train': np.load(os.path.join(dirs['Splits'], 'train_indices.npy')) if os.path.exists(os.path.join(dirs['Splits'], 'train_indices.npy')) else None,
        'test_id': np.load(os.path.join(dirs['Splits'], 'test_id_indices.npy')),
        'test_ood': np.load(os.path.join(dirs['Splits'], 'test_ood_indices.npy'))
    }
    # 加载 Danger Scores (用于绘图)
    danger_scores = torch.load(os.path.join(dirs['Splits'], 'danger_scores.pt'))

    def get_danger_score(global_idx: int) -> float:
        """robust key access for {idx:score} or {str(idx):score} or list"""
        if isinstance(danger_scores, dict):
            if global_idx in danger_scores:
                return float(danger_scores[global_idx])
            if str(global_idx) in danger_scores:
                return float(danger_scores[str(global_idx)])
            return 0.0
        if isinstance(danger_scores, (list, tuple)):
            return float(danger_scores[global_idx]) if global_idx < len(danger_scores) else 0.0
        return 0.0

    # 构建 Loaders
    def collate_wrapper(batch):
        from torch.utils.data.dataloader import default_collate
        return default_collate(batch)

    loaders = {
        'test_id': DataLoader(Subset(full_dataset, indices['test_id']), batch_size=1, shuffle=False,
                              collate_fn=collate_wrapper),
        'test_ood': DataLoader(Subset(full_dataset, indices['test_ood']), batch_size=1, shuffle=False,
                               collate_fn=collate_wrapper)
    }

    # 训练集 loader（只用于寻找最差工况并可视化）
    train_loader = None
    if indices.get('train', None) is not None:
        train_loader = DataLoader(Subset(full_dataset, indices['train']), batch_size=1, shuffle=False,
                                  collate_fn=collate_wrapper)

    # === 3. 加载模型与权重 ===
    print("Loading Model and Weights...")
    bridge = DataBridge(data_root=project_root, device=device)
    model = SpectralOperator(k_can=CONFIG['k_can'], k_geo=CONFIG['k_geo'], num_probes=CONFIG['num_probes'],
                             ctx_dim=CONFIG['ctx_dim'], hidden_dim=256, num_res_blocks=CONFIG['num_res_blocks']).to(
        device)

    # 加载最佳权重
    ckpt_path = os.path.join(dirs['Checkpoints'], 'best_model.pth')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # === 4. 预测与评估循环 ===
    results_list = []

    # 为每个 split 建立单独的可视化输出目录
    fig_all_dirs = {
        'test_id': os.path.join(dirs['Figures'], 'test_id'),
        'test_ood': os.path.join(dirs['Figures'], 'test_ood'),
        'train_worst': os.path.join(dirs['Figures'], 'train_worst')
    }
    for d in fig_all_dirs.values():
        os.makedirs(d, exist_ok=True)

    for split_name in ['test_id', 'test_ood']:
        print(f"Evaluating {split_name}...")

        # 用于寻找 Worst Case
        worst_rel_l2 = -1.0
        worst_sample_info = None

        # 由于 DataLoader 不会返回原始 global index，这里用计数器对齐 indices[split_name]（顺序一致）
        split_global_indices = indices[split_name]
        counter = 0

        for batch in tqdm(loaders[split_name]):
            with torch.no_grad():
                (T_can, P_can), _, info_list = bridge.process_batch(batch)

                # 获取原始 Dataset 索引以查找 Danger Score
                # Subset 的 dataset 是 full_dataset
                # 但 DataLoader 返回的 batch 没有原始 index。
                # 技巧：我们可以通过 (sec_id, load_id) 反查，或者修改 dataset 返回 index。
                # 简单起见：我们在上面保存 indices 时是顺序的，loader 也是顺序的。
                # 这里为了严谨，我们假设 dataset 返回了 index (或者我们自己维护一个计数器)
                # 暂时用 batch 中的 sec_id 和 load_id 只是为了记录，Danger Score 我们用占位符或后续匹配

                # Inference
                sec_id = batch['sec_id'].item() if isinstance(batch, dict) and 'sec_id' in batch else -1
                y_pred_raw, _ = model(T_can, P_can, torch.stack([x['evecs'] for x in info_list]),
                                      torch.stack([x['C'] for x in info_list]))

                y_pred = y_pred_raw[0].cpu().numpy().flatten()
                y_true = info_list[0]['S_true_phys'].cpu().numpy().flatten()
                nodes = bridge.get_section_geo(sec_id)['nodes'].cpu().numpy()

                # 对齐 global index & danger score
                global_idx = int(split_global_indices[counter])
                dscore = get_danger_score(global_idx)

                # 计算 Metrics
                m = EngineeringMetrics.compute(y_pred, y_true, nodes)
                m['Split'] = split_name
                m['Sec_ID'] = sec_id
                m['Global_Idx'] = global_idx
                m['Danger_Score'] = dscore

                results_list.append(m)

                # 保存该 split 的「所有样本」可视化（分文件夹输出）
                # 文件名带上 global_idx 与 Rel_L2，方便定位。
                fig_name = f"case_{global_idx:05d}_RelL2_{m['Rel_L2']:.4f}.png"
                fig_path = os.path.join(fig_all_dirs[split_name], fig_name)
                visualize_worst_case(nodes, y_true, y_pred, dscore, m, fig_path)

                # 记录 Worst Case
                if m['Rel_L2'] > worst_rel_l2:
                    worst_rel_l2 = m['Rel_L2']
                    worst_sample_info = {
                        'nodes': nodes, 'y_true': y_true, 'y_pred': y_pred,
                        'metrics': m, 'split': split_name, 'danger': dscore
                    }

                counter += 1

        # 每个 Split 结束后，画一张该 Split 的 Worst Case
        if worst_sample_info:
            save_name = f"WorstCase_{split_name}_Rel{worst_sample_info['metrics']['Rel_L2']:.3f}.png"
            visualize_worst_case(
                worst_sample_info['nodes'], worst_sample_info['y_true'], worst_sample_info['y_pred'],
                float(worst_sample_info.get('danger', 0.0)), worst_sample_info['metrics'],
                os.path.join(dirs['Figures'], save_name)
            )

    # === 5. 保存 CSV ===
    df = pd.DataFrame(results_list)
    df.to_csv(os.path.join(dirs['Metrics'], 'per_sample_metrics.csv'), index=False)

    # === 6. 生成汇总报表 ===
    summary = df.groupby('Split').mean()[['Rel_L2', 'Top1_MAE', 'Max_Stress_Rel_Err', 'E_max', 'Peak_Loc_Err', "MAE", "RMSE"]]
    id_vals = summary.loc['test_id']
    ood_vals = summary.loc['test_ood']
    deg_ratio = (ood_vals - id_vals) / (id_vals + 1e-8)
    summary.loc['Degradation_Ratio'] = deg_ratio

    summary.to_csv(os.path.join(dirs['Tables'], 'final_summary.csv'))
    print("\n=== Final Evaluation Summary ===")
    print(summary)

    # === 7. 绘制退化曲线 ===
    plot_degradation_curve(df, dirs['Figures'])

    # === 8. 额外：绘制训练集最差工况（Rel_L2 最大） ===
    if train_loader is not None:
        print("Searching worst case on TRAIN split...")
        worst_rel_l2 = -1.0
        worst_pack = None
        train_global_indices = indices['train']
        counter = 0
        for batch in tqdm(train_loader, desc="Train worst", ncols=100):
            with torch.no_grad():
                (T_can, P_can), _, info_list = bridge.process_batch(batch)
                sec_id = batch['sec_id'].item() if isinstance(batch, dict) and 'sec_id' in batch else -1
                y_pred_raw, _ = model(T_can, P_can, torch.stack([x['evecs'] for x in info_list]),
                                      torch.stack([x['C'] for x in info_list]))

                y_pred = y_pred_raw[0].cpu().numpy().flatten()
                y_true = info_list[0]['S_true_phys'].cpu().numpy().flatten()
                # nodes 用于工程指标与可视化；优先从 bridge 按 sec_id 取。
                try:
                    nodes = bridge.get_section_geo(sec_id)['nodes'].cpu().numpy()
                except Exception:
                    # 兜底：某些实现里 info_list 可能直接给出 nodes
                    nodes = info_list[0].get('nodes', bridge.get_section_geo(int(CONFIG.get('target_sec_id', 0)))['nodes']).cpu().numpy()

                global_idx = int(train_global_indices[counter])
                dscore = get_danger_score(global_idx)
                m = EngineeringMetrics.compute(y_pred, y_true, nodes)
                m['Split'] = 'train'
                m['Sec_ID'] = sec_id
                m['Global_Idx'] = global_idx
                m['Danger_Score'] = dscore

                if m['Rel_L2'] > worst_rel_l2:
                    worst_rel_l2 = m['Rel_L2']
                    worst_pack = (nodes, y_true, y_pred, dscore, m)
            counter += 1

        if worst_pack is not None:
            nodes, y_true, y_pred, dscore, m = worst_pack
            save_name = f"WorstCase_train_Rel{m['Rel_L2']:.3f}.png"
            out_path = os.path.join(fig_all_dirs['train_worst'], save_name)
            visualize_worst_case(nodes, y_true, y_pred, float(dscore), m, out_path)
            print(f"Saved TRAIN worst-case figure -> {out_path}")

    print(f"\nEvaluation Done. Results saved to {exp_dir}")


if __name__ == "__main__":
    eval_exp1()