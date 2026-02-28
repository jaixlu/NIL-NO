import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicMemoryBank(nn.Module):
    """
    动态记忆库 (Memory Bank)
    维护一个固定大小的队列，存储历史样本的特征。
    Key: 几何+载荷的联合编码 (用于检索相似度)
    Value: 样本的高维物理特征 (用于聚合上下文)
    """

    def __init__(self, capacity=2048, feature_dim=256, device='cuda'):
        super().__init__()
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.device = device

        # 注册为 buffer，不参与梯度更新，但随模型保存
        self.register_buffer("memory_keys", torch.zeros(capacity, feature_dim))
        self.register_buffer("memory_values", torch.zeros(capacity, feature_dim))

        # 写指针 (1维张量)
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

        # [修复点] 标记记忆库是否已满 (初始化为1维张量)
        self.register_buffer("is_full", torch.zeros(1, dtype=torch.long))

    def update(self, keys, values):
        """
        写入新的样本到记忆库 (FIFO 队列更新)
        """
        batch_size = keys.shape[0]
        ptr = int(self.ptr)  # 读取标量值

        keys = F.normalize(keys, dim=1)

        if ptr + batch_size > self.capacity:
            batch_size_end = self.capacity - ptr
            # 分两段写入
            self.memory_keys[ptr:] = keys[:batch_size_end].detach()
            self.memory_values[ptr:] = values[:batch_size_end].detach()

            # 回滚到头部继续写
            remain = batch_size - batch_size_end
            if remain > 0:
                self.memory_keys[:remain] = keys[batch_size_end:].detach()
                self.memory_values[:remain] = values[batch_size_end:].detach()
        else:
            self.memory_keys[ptr:ptr + batch_size] = keys.detach()
            self.memory_values[ptr:ptr + batch_size] = values.detach()

        # 更新指针
        new_ptr = (ptr + batch_size) % self.capacity
        self.ptr[0] = new_ptr

        # 如果发生回滚或已经满过，标记为满
        if new_ptr < ptr or (ptr + batch_size > self.capacity):
            self.is_full[0] = 1

    def query(self, query_keys, k=16):
        """
        检索 Top-K 邻居
        """
        B = query_keys.shape[0]
        query_keys = F.normalize(query_keys, dim=1)

        # 只有当记忆库有数据时才检索
        is_full_val = int(self.is_full.item())  # 安全获取数值
        current_size = self.capacity if is_full_val else int(self.ptr.item())

        if current_size < k:
            return torch.zeros(B, k, self.feature_dim, device=self.device), None

        valid_keys = self.memory_keys[:current_size]
        valid_values = self.memory_values[:current_size]

        sim_matrix = torch.matmul(query_keys, valid_keys.T)
        topk_scores, topk_indices = torch.topk(sim_matrix, k, dim=1)

        flat_indices = topk_indices.view(-1)
        flat_values = torch.index_select(valid_values, 0, flat_indices)
        neighbor_values = flat_values.view(B, k, self.feature_dim)

        return neighbor_values, topk_scores