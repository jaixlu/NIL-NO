import matplotlib.pyplot as plt
import torch
import numpy as np
import os


def visualize_all_sections(model, dataloader, epoch, save_dir, device='cuda'):
    """
    Phase 3 核心调试工具: 遍历 DataLoader 中的所有截面并保存可视化结果
    [Updated] 修复 model.solver 调用缺少 area 参数的 Bug
    """
    # 1. 确保目录存在
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    model.eval()
    print(f"\n[Visualizing] Generating plots for Epoch {epoch}...")

    # 遍历所有样本 (解包 6 个变量)
    for batch_idx, (nodes, hks, force, true_stress, area, scale) in enumerate(dataloader):
        # --- 数据移动到 Device ---
        nodes = nodes.to(device)
        hks = hks.to(device)
        force = force.to(device)
        force = force[:, :6]  # 确保取前6个分量
        true_stress = true_stress.to(device)

        # [关键] 处理 area 和 scale
        # area: (B, N) -> (B, N, 1) 以适配 Solver 和 Model 的维度要求
        area = area.to(device).unsqueeze(-1)
        scale = scale.to(device)

        # 获取当前的物理缩放系数
        current_scale = scale.item()

        # 只取第一个样本
        with torch.no_grad():
            # A. 前向传播 (计算最终 Loss 用的输出)
            # p_final 是力 (N) 或 Traction
            p_final, _ = model(nodes, hks, force, area, scale, true_stress)

            # B. 为了可视化中间变量，手动调用子模块

            # 1. [Fix Here] 基础解 (Analytical Solution)
            # 报错原因：solver 定义需要 area，此前漏传
            p_base = model.solver(nodes, force[:, :3], force[:, 3:], area)

            # 2. 刚度场 Gamma
            centroid = torch.mean(nodes, dim=1, keepdim=True)
            rel_nodes = nodes - centroid

            # [Safe Log]
            hks_safe = torch.clamp(hks, min=1e-8)
            hks_log = torch.log(hks_safe)
            geo_input = torch.cat([rel_nodes, hks_log], dim=-1)

            _, ctx_vec = model.decomposer(force)
            K = model.stiffness_net(geo_input, ctx_vec)

            # 复现 forward 中的 Gamma 计算逻辑
            K_mean = torch.mean(K, dim=1, keepdim=True)
            gamma = K / (torch.clamp(K_mean, min=1e-8))
            # 保持与 forward 一致的 clamp
            gamma = torch.clamp(gamma, min=0.1, max=10.0)

        # --- 数据转 Numpy (只取 Batch 中的第一个) ---
        nodes_np = nodes[0].cpu().numpy()  # (N, 3)

        # 提取标量场用于绘图
        # Base (Force)
        val_base = torch.norm(p_base, dim=-1)[0].cpu().numpy()

        # Gamma (Scalar)
        val_gamma = gamma[0, :, 0].cpu().numpy()

        # Final Prediction (转换为 Stress 以便与 GT 对比!)
        # Force * Scale = Stress
        val_final_stress = torch.norm(p_final, dim=-1)[0].cpu().numpy() * current_scale

        # Ground Truth (Stress)
        val_gt = true_stress[0].cpu().numpy()

        # --- 绘图 ---
        fig = plt.figure(figsize=(24, 6))

        # Subplot 1: Learned Stiffness Gamma
        ax1 = fig.add_subplot(1, 4, 1, projection='3d')
        sc1 = ax1.scatter(nodes_np[:, 0], nodes_np[:, 1], nodes_np[:, 2], c=val_gamma, cmap='coolwarm', s=10)
        ax1.set_title(f"1. Stiffness Gamma (Brain)\nRange: [{val_gamma.min():.2f}, {val_gamma.max():.2f}]")
        plt.colorbar(sc1, ax=ax1)

        # Subplot 2: Base Solution (Force)
        ax2 = fig.add_subplot(1, 4, 2, projection='3d')
        sc2 = ax2.scatter(nodes_np[:, 0], nodes_np[:, 1], nodes_np[:, 2], c=val_base, cmap='viridis', s=10)
        ax2.set_title(f"2. Base Solution (Force)\nAnalytical Linear Guess")
        plt.colorbar(sc2, ax=ax2)

        # Subplot 3: Final Prediction (Stress) - Converted!
        ax3 = fig.add_subplot(1, 4, 3, projection='3d')
        sc3 = ax3.scatter(nodes_np[:, 0], nodes_np[:, 1], nodes_np[:, 2], c=val_final_stress, cmap='viridis', s=10)
        ax3.set_title(f"3. Final Pred (Stress)\nForce * Scale({current_scale:.1f})")
        plt.colorbar(sc3, ax=ax3)

        # Subplot 4: Ground Truth (Stress)
        ax4 = fig.add_subplot(1, 4, 4, projection='3d')
        # 强制让 Final 和 GT 使用相同的 Colorbar 范围，方便肉眼对比
        v_min = min(val_final_stress.min(), val_gt.min())
        v_max = max(val_final_stress.max(), val_gt.max())

        sc4 = ax4.scatter(nodes_np[:, 0], nodes_np[:, 1], nodes_np[:, 2], c=val_gt, cmap='viridis', s=10, vmin=v_min,
                          vmax=v_max)
        ax4.set_title(f"4. Ground Truth (Stress)\nTarget")
        plt.colorbar(sc4, ax=ax4)

        # 文件名：包含 Epoch 和 Sample Index
        file_path = os.path.join(save_dir, f"ep{epoch:03d}_sample{batch_idx:03d}.png")

        # 强制删除旧文件（如果有）
        if os.path.exists(file_path):
            os.remove(file_path)

        plt.suptitle(f"Epoch {epoch} | Sample {batch_idx} | Scale: {current_scale:.1f}")
        plt.savefig(file_path, dpi=100)
        plt.close()  # 必须关闭，否则内存泄漏

    model.train()
    print(f"[Visualizing] Done. Saved to {save_dir}")