import torch
import torch.nn as nn
import torch.nn.functional as F


class StarGraphAttention(nn.Module):
    """
    星型图注意力层 (用于聚合检索到的邻居信息)
    结构: 中心节点(Query) <--- 邻居节点(Memory)
    """

    def __init__(self, feature_dim, hidden_dim=None, num_heads=4, dropout=0.1):
        super().__init__()
        if hidden_dim is None: hidden_dim = feature_dim

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert self.head_dim * num_heads == hidden_dim, "Hidden dim must be divisible by num_heads"

        # 线性变换
        self.W_q = nn.Linear(feature_dim, hidden_dim)  # Query 变换
        self.W_k = nn.Linear(feature_dim, hidden_dim)  # Neighbor 变换
        self.W_v = nn.Linear(feature_dim, hidden_dim)  # Value 变换

        self.attn_fc = nn.Linear(hidden_dim, 1)
        self.out_proj = nn.Linear(hidden_dim, feature_dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, query_feat, neighbor_feats, neighbor_scores=None):
        """
        Args:
            query_feat: (B, D) 当前样本特征
            neighbor_feats: (B, k, D) 检索到的邻居特征
            neighbor_scores: (B, k) 原始检索相似度 (可选，作为 bias)
        Returns:
            context: (B, D) 聚合后的上下文向量
        """
        B, D = query_feat.shape
        k = neighbor_feats.shape[1]

        # 1. 投影
        # q: (B, 1, H)
        q = self.W_q(query_feat).unsqueeze(1)
        # k, v: (B, k, H)
        k_feat = self.W_k(neighbor_feats)
        v_feat = self.W_v(neighbor_feats)

        # 2. 注意力计算 (Scaled Dot-Product Attention)
        # 我们这里把 Query 和每个 Neighbor 算 Attention
        # 拆分多头 (B, 1, heads, head_dim)
        q = q.view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_feat = k_feat.view(B, k, self.num_heads, self.head_dim).permute(0, 2, 3, 1)  # Transpose last 2
        v_feat = v_feat.view(B, k, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Score: (B, heads, 1, k)
        attn_scores = torch.matmul(q, k_feat) / (self.head_dim ** 0.5)

        # (可选) 融入原始的检索相似度 neighbor_scores
        # 这是一种 Prior Bias: 检索分数高的，注意力理应更高
        if neighbor_scores is not None:
            prior = neighbor_scores.view(B, 1, 1, k)
            attn_scores = attn_scores + prior  # 简单的加法融合

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 3. 聚合
        # (B, heads, 1, k) @ (B, heads, k, head_dim) -> (B, heads, 1, head_dim)
        out = torch.matmul(attn_weights, v_feat)

        # 4. 还原形状
        out = out.permute(0, 2, 1, 3).contiguous().view(B, 1, -1)  # (B, 1, H)
        out = out.squeeze(1)  # (B, H)

        # === 新增：自适应门控 (Adaptive Gating) ===
        if neighbor_scores is not None:
            # 1. 计算当前 Query 对检索结果的"置信度"
            # 取 Top-1 或者 Top-k 的平均相似度作为置信度
            confidence = torch.mean(neighbor_scores, dim=1, keepdim=True)  # (B, 1)

            # 2. 门控函数：Sigmoid(confidence * scale - bias)
            # 只有当相似度 > 0.5 (举例) 时，Gate 才接近 1
            # 这里的 5.0 和 2.5 是超参数，可以控制 sigmoid 的陡峭程度和中心
            gate = torch.sigmoid((confidence * 10.0) - 5.0)

            # 3. 软性融合
            # 如果 Gate 接近 0，则 context 退化为 query_feat 自身 (ResNet)
            # 如果 Gate 接近 1，则融入 KG 信息
            context = self.norm(query_feat + self.out_proj(out) * gate)
        else:
            context = self.norm(query_feat + self.out_proj(out))

        # 5. 残差连接 + Norm
        # context = self.norm(query_feat + self.out_proj(out))

        return context