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
    exp_dir = os.path.join(project_root, 'results', 'Exp1_Baseline_Sec5')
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
    indices = {
        'test_id': np.load(os.path.join(dirs['Splits'], 'test_id_indices.npy')),
        'test_ood': np.load(os.path.join(dirs['Splits'], 'test_ood_indices.npy'))
    }
    # 加载 Danger Scores (用于绘图)
    danger_scores = torch.load(os.path.join(dirs['Splits'], 'danger_scores.pt'))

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

    # === 3. 加载模型与权重 ===
    print("Loading Model and Weights...")
    bridge = DataBridge(data_root=project_root, device=device)
    model = SpectralOperator(k_can=CONFIG['k_can'], k_geo=CONFIG['k_geo'], num_probes=CONFIG['num_probes'],
                             ctx_dim=CONFIG['ctx_dim'], hidden_dim=256, num_res_blocks=CONFIG['num_res_blocks']).to(device)

    # 加载最佳权重
    ckpt_path = os.path.join(dirs['Checkpoints'], 'best_model.pth')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # === 4. 预测与评估循环 ===
    results_list = []

    for split_name in ['test_id', 'test_ood']:
        print(f"Evaluating {split_name}...")

        # 用于寻找 Worst Case
        worst_rel_l2 = -1.0
        worst_sample_info = None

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
                sec_id = batch['sec_id'].item()
                y_pred_raw, _ = model(T_can, P_can, torch.stack([x['evecs'] for x in info_list]),
                                      torch.stack([x['C'] for x in info_list]))

                y_pred = y_pred_raw[0].cpu().numpy().flatten()
                y_true = info_list[0]['S_true_phys'].cpu().numpy().flatten()
                nodes = bridge.get_section_geo(sec_id)['nodes'].cpu().numpy()

                # 计算 Metrics
                m = EngineeringMetrics.compute(y_pred, y_true, nodes)
                m['Split'] = split_name
                m['Sec_ID'] = sec_id

                # 尝试匹配 Danger Score (这是一个 hack，最好在 Dataset 里返回全局 index)
                # 这里暂时设为 0，实际项目中建议在 Dataset __getitem__ 增加 'index' 字段
                # 如果你上面的 danger_scores 保存的是 {idx: score}
                # 我们可以遍历 indices[split_name] 来一一对应
                m['Danger_Score'] = 0.0

                results_list.append(m)

                # 记录 Worst Case
                if m['Rel_L2'] > worst_rel_l2:
                    worst_rel_l2 = m['Rel_L2']
                    worst_sample_info = {
                        'nodes': nodes, 'y_true': y_true, 'y_pred': y_pred,
                        'metrics': m, 'split': split_name
                    }

        # 每个 Split 结束后，画一张该 Split 的 Worst Case
        if worst_sample_info:
            save_name = f"WorstCase_{split_name}_Rel{worst_sample_info['metrics']['Rel_L2']:.3f}.png"
            visualize_worst_case(
                worst_sample_info['nodes'], worst_sample_info['y_true'], worst_sample_info['y_pred'],
                0.0, worst_sample_info['metrics'],  # Danger score placeholder
                os.path.join(dirs['Figures'], save_name)
            )

    # === 5. 补充 Danger Score 并保存 CSV ===
    # 因为 Loader 顺序和 indices 顺序一致，我们可以回填 Danger Score
    current_idx = 0
    test_id_len = len(indices['test_id'])
    test_ood_len = len(indices['test_ood'])

    # 回填 Test-ID
    for i in range(test_id_len):
        global_idx = indices['test_id'][i]
        score = danger_scores.get(global_idx, 0.0) if isinstance(danger_scores, dict) else 0.0
        results_list[i]['Danger_Score'] = score

    # 回填 Test-OOD
    for i in range(test_ood_len):
        global_idx = indices['test_ood'][i]
        score = danger_scores.get(global_idx, 0.0) if isinstance(danger_scores, dict) else 0.0
        results_list[test_id_len + i]['Danger_Score'] = score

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
    print(f"\nEvaluation Done. Results saved to {exp_dir}")



if __name__ == "__main__":
    eval_exp1()