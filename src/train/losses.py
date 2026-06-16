import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedHybridStressLoss(nn.Module):
    """
    [升级版] 混合损失函数
    新增: Relative MSE (相对误差损失)
    解决: 宽量级数据下，MSE 忽略小数值样本的问题
    """

    def __init__(self, alpha_mse=1.0, alpha_rel=1.0, alpha_shape=1.0, alpha_stats=0.5):
        super().__init__()
        self.alpha_mse = alpha_mse  # 绝对误差 (关注大值)
        self.alpha_rel = alpha_rel  # 相对误差 (关注小值) [NEW]
        self.alpha_shape = alpha_shape  # 形状一致性
        self.alpha_stats = alpha_stats  # 统计量约束

    def forward(self, pred, target, weights=None):
        """
        pred, target: (B, N, 1) - Raw Physical Values
        """
        # 1. MSE (绝对误差)
        loss_mse_raw = F.mse_loss(pred, target, reduction='none').mean(dim=(1, 2))  # (B,)

        # 2. Relative MSE (相对误差) [核心修改]
        # 公式: ((pred - target) / (target + eps))^2
        # eps 取 target max 的 1% 或固定小值，防止除以 0
        eps = 1.0  # 假设应力单位是 Pa，1Pa 以下视为 0
        # 或者是 target.abs().mean() * 0.01

        diff = pred - target
        # 相对误差权重: 1 / (target^2 + eps)
        denom = torch.clamp(target.abs(), min=eps)
        loss_rel_raw = ((diff / denom) ** 2).mean(dim=(1, 2))  # (B,)

        # 3. Shape (Cosine)
        p_flat = pred.view(pred.size(0), -1)
        t_flat = target.view(target.size(0), -1)
        loss_shape_raw = 1.0 - F.cosine_similarity(p_flat, t_flat, dim=1, eps=1e-8)

        # 4. Stats (Mean & Std)
        # 帮助 GlobalScaler 快速找到正确的量级
        p_mean, p_std = p_flat.mean(dim=1), p_flat.std(dim=1)
        t_mean, t_std = t_flat.mean(dim=1), t_flat.std(dim=1)
        # 使用相对误差计算 Stats Loss，否则还是会有量级偏差
        loss_stats_mean = ((p_mean - t_mean) / (t_mean.abs() + eps)) ** 2
        loss_stats_std = ((p_std - t_std) / (t_std + eps)) ** 2
        loss_stats_raw = loss_stats_mean + loss_stats_std

        # --- 组合 Loss ---
        # 注意：Relative Loss 的数值通常很大 (比如 0.1^2 = 0.01, 但如果预测偏离大可能是 10.0)
        # 建议权重: MSE=1.0, Rel=5.0 (强迫关注小值), Shape=1.0

        loss_per_sample = (
                self.alpha_mse * loss_mse_raw +
                self.alpha_rel * loss_rel_raw +
                self.alpha_shape * loss_shape_raw +
                self.alpha_stats * loss_stats_raw
        )

        # 样本加权 (K-Shot)
        if weights is not None:
            loss_per_sample = loss_per_sample * weights

        final_loss = loss_per_sample.mean()

        return final_loss, {
            "mse": loss_mse_raw.mean().item(),
            "rel": loss_rel_raw.mean().item(),
            "shape": loss_shape_raw.mean().item(),
            "stats": loss_stats_raw.mean().item()
        }