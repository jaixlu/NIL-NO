import os
import sys
import torch
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# Path Setup
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.insert(0, project_root)

from src.train.dataset import build_dataset
from src.train.data_bridge import DataBridge
from src.model.spectral_backbone import SpectralOperator
from src.train.losses import WeightedHybridStressLoss
from src.exp_1.exp1_utils import split_exp1_extrapolation, save_config, EngineeringMetrics

# === [配置] 目标截面 ===
TARGET_SEC_ID = 5

def train_exp1():
    # === 1. 配置 ===
    exp_name = f"Exp1_Baseline_Sec{TARGET_SEC_ID}"
    save_dir = os.path.join(project_root, 'results', exp_name)

    CONFIG = {
        'exp_name': exp_name,
        'target_sec_id': TARGET_SEC_ID,
        'seed': 2024,
        'batch_size': 4,  # 稍微调小一点，确保显存安全
        'epochs': 300,  # 单截面收敛很快，100足够
        'lr': 1e-3,
        'k_can': 64, 'k_geo': 128, 'num_probes': 32, 'ctx_dim': 256, 'num_res_blocks': 10,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': save_dir,
    }

    # 创建目录
    dirs = {k: os.path.join(CONFIG['save_dir'], k) for k in ['Splits', 'Checkpoints', 'Logs']}
    for d in dirs.values(): os.makedirs(d, exist_ok=True)
    save_config(CONFIG, CONFIG['save_dir'])

    # === 2. 数据 ===
    print("Building Dataset...")
    full_dataset = build_dataset(os.path.join(project_root, 'data'))

    # Patch section_ids
    if not hasattr(full_dataset, 'section_ids'):
        print("[Info] Patching dataset with section_ids...")
        # 假设 dataset[i] 返回的 dict 包含 'sec_id'，或者 dataset.dataset 是 list
        # 这里为了速度，直接操作 dataset.dataset list
        # 结构: (nodes, stress, force, load_id, vals, vecs, sec_id, scale)
        # sec_id 是 index 6
        full_dataset.section_ids = [int(item[6]) for item in full_dataset.dataset]

    # 执行修正后的划分
    split_res = split_exp1_extrapolation(full_dataset, CONFIG['target_sec_id'], seed=CONFIG['seed'])

    # 保存索引和分数
    for k, indices in split_res['indices'].items():
        np.save(os.path.join(dirs['Splits'], f'{k}_indices.npy'), indices)
    torch.save(split_res['scores'], os.path.join(dirs['Splits'], 'danger_scores.pt'))

    # === 关键：Collate Function ===
    # 由于所有样本都来自同一个截面，nodes数量应该是一样的。
    # 但为了防止 pytorch 默认 collate 对 dict/list 处理的怪异行为，建议使用之前的 custom_collate
    def custom_collate_safe(batch):
        # batch 是一个 list of dict (由 Dataset.__getitem__ 返回)
        # 或者是 list of tuple (如果 Dataset 没有转 dict)
        # 你的 StressDataset.__getitem__ 返回的是 dict

        elem = batch[0]
        batch_dict = {}
        # 这些 key 是 Tensor，需要 Stack
        stack_keys = ['nodes', 'forces', 'sec_id', 'load_id', 'geo_scale', 'stresses']
        # 这些 key 是 List/Array (HKS, Evecs 等可能很大或者变长，视情况而定)
        # 但因为是单截面，Evecs 也是一样的形状，可以 stack

        for key in elem:
            try:
                vals = [d[key] for d in batch]
                if isinstance(vals[0], torch.Tensor):
                    batch_dict[key] = torch.stack(vals)
                elif isinstance(vals[0], (int, float)):
                    batch_dict[key] = torch.tensor(vals)
                else:
                    # 比如 numpy array
                    batch_dict[key] = torch.stack(
                        [torch.from_numpy(v) if isinstance(v, np.ndarray) else v for v in vals])
            except Exception:
                # 兜底：无法 stack 的就保持 list
                batch_dict[key] = [d[key] for d in batch]

        return batch_dict

    train_loader = DataLoader(split_res['train'], batch_size=CONFIG['batch_size'], shuffle=True,
                              collate_fn=custom_collate_safe)
    val_loader = DataLoader(split_res['val'], batch_size=1, shuffle=False, collate_fn=custom_collate_safe)

    # === 3. 模型 ===
    bridge = DataBridge(data_root=project_root, device=CONFIG['device'])
    model = SpectralOperator(
        k_can=CONFIG['k_can'], k_geo=CONFIG['k_geo'], num_probes=CONFIG['num_probes'],
        ctx_dim=CONFIG['ctx_dim'], hidden_dim=256, num_res_blocks=CONFIG['num_res_blocks']
    ).to(CONFIG['device'])

    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
    # 强调相对误差和形状
    criterion = WeightedHybridStressLoss(alpha_mse=1.0, alpha_rel=10.0, alpha_shape=15.0)

    best_val_rel = float('inf')

    # === 4. 训练 ===
    print(f"Starting Training...")
    for epoch in range(CONFIG['epochs']):
        model.train()
        train_loss = 0

        pbar = tqdm(train_loader, desc=f"Ep {epoch + 1}", leave=False)
        for batch in pbar:
            # batch 是 safe dict
            (T_can, P_can), _, info_list = bridge.process_batch(batch)

            # 堆叠辅助信息
            evecs = torch.stack([x['evecs'] for x in info_list])
            C_map = torch.stack([x['C'] for x in info_list])
            y_true = torch.stack([x['S_true_phys'] for x in info_list])

            optimizer.zero_grad()
            y_pred, _ = model(T_can, P_can, evecs, C_map)

            # Loss
            loss, loss_dict = criterion(y_pred, y_true)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})

        # Validation
        model.eval()
        val_rels = []
        with torch.no_grad():
            for batch in val_loader:
                (T_can, P_can), _, info_list = bridge.process_batch(batch)

                evecs = torch.stack([x['evecs'] for x in info_list])
                C_map = torch.stack([x['C'] for x in info_list])

                y_pred, _ = model(T_can, P_can, evecs, C_map)

                y_p = y_pred.cpu().numpy().flatten()
                y_t = info_list[0]['S_true_phys'].cpu().numpy().flatten()

                val_rels.append(EngineeringMetrics.compute(y_p, y_t)['Rel_L2'])

        avg_val_rel = np.mean(val_rels)
        scheduler.step(avg_val_rel)

        print(f"Ep {epoch + 1} | Loss: {train_loss / len(train_loader):.4f} | Val Rel-L2: {avg_val_rel:.4f}")

        if avg_val_rel < best_val_rel:
            best_val_rel = avg_val_rel
            torch.save(model.state_dict(), os.path.join(dirs['Checkpoints'], 'best_model.pth'))
            print(f"  >>> Best saved: {best_val_rel:.4f}")

    print("Done.")


if __name__ == "__main__":
    train_exp1()