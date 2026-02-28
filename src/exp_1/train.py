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
# 引入 exp1_utils
from src.exp_1.exp1_utils import split_exp1_extrapolation, save_config, EngineeringMetrics


def train_exp1():
    # === 1. 配置 ===
    CONFIG = {
        'exp_name': 'Exp1_Baseline_Sec5',
        'target_sec_id': 5,
        'seed': 2024,
        'batch_size': 4,
        'epochs': 300,
        'lr': 1e-3,
        # Model Arch
        'k_can': 64, 'k_geo': 128, 'num_probes': 32, 'ctx_dim': 256, 'num_res_blocks': 10,
        # Paths
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': os.path.join(project_root, 'results', 'Exp1_Baseline_Sec5'),
    }

    # 创建目录
    dirs = {k: os.path.join(CONFIG['save_dir'], k) for k in ['Splits', 'Checkpoints', 'Logs']}
    for d in dirs.values(): os.makedirs(d, exist_ok=True)

    save_config(CONFIG, CONFIG['save_dir'])

    # === 2. 数据准备与固定划分 ===
    print("Building Dataset...")
    full_dataset = build_dataset(os.path.join(project_root, 'data'))

    # 执行划分
    split_res = split_exp1_extrapolation(full_dataset, CONFIG['target_sec_id'], seed=CONFIG['seed'])

    # [关键] 保存划分索引，供 Evaluation 脚本复用！
    # 这样评测脚本不需要重新计算排序，直接加载索引即可，保证 100% 一致。
    for k, indices in split_res['indices'].items():
        np.save(os.path.join(dirs['Splits'], f'{k}_indices.npy'), indices)

    # 保存 Danger Scores 供评测脚本画图使用
    # scores 是一个 dict {idx: score}
    torch.save(split_res['scores'], os.path.join(dirs['Splits'], 'danger_scores.pt'))

    # Loaders
    def collate_wrapper(batch):
        from torch.utils.data.dataloader import default_collate
        return default_collate(batch)

    train_loader = DataLoader(split_res['train'], batch_size=CONFIG['batch_size'], shuffle=True,
                              collate_fn=collate_wrapper)
    val_loader = DataLoader(split_res['val'], batch_size=1, shuffle=False, collate_fn=collate_wrapper)

    # === 3. 模型初始化 ===
    bridge = DataBridge(data_root=project_root, device=CONFIG['device'])
    model = SpectralOperator(k_can=CONFIG['k_can'], k_geo=CONFIG['k_geo'], num_probes=CONFIG['num_probes'],
                             ctx_dim=CONFIG['ctx_dim'], hidden_dim=256, num_res_blocks=CONFIG['num_res_blocks']).to(
        CONFIG['device'])

    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=15, factor=0.5)

    # 实验一专用 Loss: 强调用 Rel-L2 和 Shape
    criterion = WeightedHybridStressLoss(alpha_mse=1.0, alpha_rel=5.0, alpha_shape=10.0)

    best_val_rel = float('inf')

    # === 4. 训练循环 ===
    print(f"Starting Training for {CONFIG['epochs']} epochs...")
    for epoch in range(CONFIG['epochs']):
        # Train
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Ep {epoch + 1}", leave=False):
            (T_can, P_can), _, info_list = bridge.process_batch(batch)
            evecs = torch.stack([x['evecs'] for x in info_list])
            C_map = torch.stack([x['C'] for x in info_list])
            y_true = torch.stack([x['S_true_phys'] for x in info_list])

            optimizer.zero_grad()
            y_pred, _ = model(T_can, P_can, evecs, C_map)
            loss, _ = criterion(y_pred, y_true)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_rels = []
        with torch.no_grad():
            for batch in val_loader:
                (T_can, P_can), _, info_list = bridge.process_batch(batch)
                y_pred, _ = model(T_can, P_can, torch.stack([x['evecs'] for x in info_list]),
                                  torch.stack([x['C'] for x in info_list]))
                # 计算简单 Rel 指标用于 Checkpoint
                y_p = y_pred.cpu().numpy().flatten()
                y_t = info_list[0]['S_true_phys'].cpu().numpy().flatten()
                val_rels.append(EngineeringMetrics.compute(y_p, y_t)['Rel_L2'])

        avg_val_rel = np.mean(val_rels)
        scheduler.step(avg_val_rel)

        print(f"Epoch {epoch + 1} | Train Loss: {train_loss / len(train_loader):.4f} | Val Rel-L2: {avg_val_rel:.4f}")

        # 保存最佳权重
        if avg_val_rel < best_val_rel:
            best_val_rel = avg_val_rel
            torch.save(model.state_dict(), os.path.join(dirs['Checkpoints'], 'best_model.pth'))
            print(f"  >>> Best model saved (Rel: {best_val_rel:.4f})")

    print("Training Completed.")


if __name__ == "__main__":
    train_exp1()