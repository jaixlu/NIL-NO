import torch
import torch.nn as nn
from .memory import DynamicMemoryBank
from .gnn import StarGraphAttention


class KGManager(nn.Module):
    """
    知识图谱管理器 (Knowledge Graph Manager)
    集成: Feature Encoder -> Memory Query -> GNN Aggregation
    """

    def __init__(self,
                 k_can,
                 num_probes,
                 load_dim=3,
                 emb_dim=256,
                 memory_size=2048,
                 top_k=16):
        super().__init__()

        self.top_k = top_k
        self.emb_dim = emb_dim

        # --- 1. 联合特征编码器 (Joint Encoder) ---
        # 将几何 (k_can, S) 和 载荷 (k_can, 3) 压缩成一个向量 (emb_dim)
        input_dim = k_can * num_probes + k_can * load_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim)
        )

        # --- 2. 记忆库 ---
        self.memory = DynamicMemoryBank(capacity=memory_size, feature_dim=emb_dim)

        # --- 3. 图聚合器 ---
        self.gnn = StarGraphAttention(feature_dim=emb_dim, num_heads=4)

        # [New] Dropout
        self.dropout = nn.Dropout(0.1)

    def forward(self, geo_coeffs, load_coeffs, is_training=True):
        """
        Args:
            geo_coeffs: (B, k_can, S)
            load_coeffs: (B, k_can, 3)
            is_training: bool, 是否更新记忆库
        Returns:
            ctx_vector: (B, emb_dim) 用于 FiLM 调制的上下文向量
        """
        B = geo_coeffs.shape[0]

        # 1. 编码当前样本 (Flatten -> Encode)
        flat_geo = geo_coeffs.view(B, -1)
        flat_load = load_coeffs.view(B, -1)
        joint_input = torch.cat([flat_geo, flat_load], dim=1)

        # query_feat: 当前样本的特征表示
        query_feat = self.encoder(joint_input)  # (B, emb_dim)

        # 2. 从记忆库检索邻居
        # neighbors: (B, k, emb_dim), scores: (B, k)
        # 注意：这里我们使用 .detach() 的 query 去检索，避免梯度回传到记忆库选择过程
        with torch.no_grad():
            neighbors, scores = self.memory.query(query_feat.detach(), k=self.top_k)

        # [New] 在训练时，随机 Mask 掉一些检索到的邻居，强制 GNN 利用剩余邻居的信息
        # 这样模型就不会过度依赖某一个特定的 K-shot 样本
        if is_training:
            neighbors = self.dropout(neighbors)

        # 3. 图注意力聚合
        # 利用邻居的信息增强当前 query
        ctx_vector = self.gnn(query_feat, neighbors, scores)

        # 4. 更新记忆库 (仅在训练模式下)
        if is_training:
            # 我们将"编码后的特征"作为Key，"聚合后的上下文(或者就是特征本身)"作为Value
            # 这里选择存 query_feat 本身作为 Value，代表该样本的"固有属性"
            self.memory.update(query_feat, query_feat)

        return ctx_vector