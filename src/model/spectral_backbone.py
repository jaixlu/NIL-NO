import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入模块
from src.knowledge_graph.manager import KGManager
from src.model.neural_decoder import NeuralBasisDecoder


class FiLMBlock(nn.Module):
    """
    FiLM Block: Feature-wise Linear Modulation
    公式: Out = (Scale * In) + Shift
    """

    def __init__(self, in_dim, ctx_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None: hidden_dim = in_dim

        self.conv1 = nn.Linear(in_dim, hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, in_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.activation = nn.SiLU()

        # FiLM Generator: 从 Context 生成 gamma (scale) 和 beta (shift)
        self.ctx_dim = ctx_dim
        if ctx_dim > 0:
            self.film_gen = nn.Linear(ctx_dim, 2 * in_dim)

    def forward(self, x, ctx):
        # x: (B, hidden)
        # ctx: (B, ctx_dim)
        residual = x
        out = self.conv1(x)
        out = self.activation(out)

        # FiLM Modulation
        if self.ctx_dim > 0 and ctx is not None:
            params = self.film_gen(ctx)
            gammas, betas = torch.split(params, out.shape[-1], dim=-1)

            # [关键] 这种调制让 Context (载荷+几何) 能够控制特征的幅度
            out = out * (1 + gammas) + betas

        out = self.conv2(out)
        out = self.norm(out + residual)
        return out


class LoadScaler(nn.Module):
    """
    [新增模块] 载荷缩放器
    专门用于从纯载荷特征中提取全局的物理统计量 (Mean, Std)
    用于解决模型对载荷大小不敏感、预测范围锁死的问题。
    """

    def __init__(self, load_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(load_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2)  # 输出 [Scale, Shift]
        )

        # 初始化为恒等变换 (Scale=1, Shift=0) 防止训练初期梯度爆炸
        # 最后一层偏置设为 [1.0, 0.0] 对应的激活前数值
        # 但由于我们直接输出，所以需要在 forward 里处理

    def forward(self, load_emb):
        # load_emb: (B, load_dim)
        out = self.net(load_emb)

        # 拆分 Scale 和 Shift
        # Scale 必须为正，且初始化接近 1.0
        # 使用 Softplus + 0.5 保证初始值非零且恒正
        scale_raw = out[:, 0].view(-1, 1, 1)  # (B, 1, 1)
        shift_raw = out[:, 1].view(-1, 1, 1)  # (B, 1, 1)

        scale = F.softplus(scale_raw) + 0.1  # 保证最小有 0.1 的缩放
        shift = shift_raw

        return scale, shift


class LoadModulatedResBlock(nn.Module):
    """
    载荷调制残差块 (Load-Modulated Residual Block)
    作用: 让载荷条件(Load Embedding)深度干预谱系数的生成过程
    结构: Pre-Activation ResBlock + FiLM
    """

    def __init__(self, channels, load_emb_dim, expansion=2):
        super().__init__()
        self.channels = channels
        hidden_dim = channels * expansion

        # 1. 特征混合层
        self.fc1 = nn.Linear(channels, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, channels)

        # 2. 调制生成器 (Hyper-Network for Scaling/Shifting)
        # 输入: load_emb, 输出: hidden_dim * 2 (gamma, beta)
        # 我们在中间层进行调制，效果通常最好
        self.film_gen = nn.Sequential(
            nn.Linear(load_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2)
        )

        # 初始化技巧: 让初始调制接近恒等变换 (gamma=0, beta=0) -> scale=1
        nn.init.constant_(self.film_gen[-1].weight, 0)
        nn.init.constant_(self.film_gen[-1].bias, 0)

        # 3. 归一化 (可选，防止深层梯度爆炸)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x, load_emb):
        """
        x: (B, k_can) 谱系数
        load_emb: (B, load_dim) 载荷特征
        """
        residual = x

        # Norm first (Pre-Norm 结构，训练更稳)
        x = self.norm(x)

        # --- Linear Projection 1 ---
        x = self.fc1(x)  # (B, hidden)

        # --- FiLM Modulation (核心) ---
        # 生成调制参数
        params = self.film_gen(load_emb)  # (B, 2 * hidden)
        gamma, beta = torch.split(params, x.shape[-1], dim=-1)

        # 执行调制: Out = In * (1 + gamma) + beta
        # 这种方式允许载荷"选择性增强"某些特征通道
        x = x * (1 + gamma) + beta

        # --- Activation & Projection 2 ---
        x = self.act(x)
        x = self.fc2(x)  # (B, k_can)

        # --- Residual Connection ---
        return residual + x


class SpectralOperator(nn.Module):
    """
    [最终修正版] 物理感知谱神经算子
    集成 Explicit Load Scaling (显式载荷缩放) 机制
    """

    def __init__(self, k_can, k_geo, num_probes, load_dim=3, ctx_dim=256, hidden_dim=256, num_res_blocks=4):
        super().__init__()
        self.k_can = k_can
        self.k_geo = k_geo

        # --- 1. 知识图谱模块 ---
        self.kg_module = KGManager(
            k_can=k_can,
            num_probes=num_probes,
            load_dim=load_dim,
            emb_dim=ctx_dim,
            memory_size=2048,
            top_k=16
        )

        # --- 2. 输入编码器 ---
        self.geo_dim = k_can * num_probes
        self.load_feat_dim = k_can * load_dim

        self.geo_encoder = nn.Linear(self.geo_dim, hidden_dim)
        self.load_encoder = nn.Linear(self.load_feat_dim, hidden_dim)

        # 融合层 (用于 Backbone)
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 3. [核心组件] 载荷缩放器 (Load Scaler) ---
        # 这是一个独立的通路，不经过复杂的 Backbone，直接控制输出幅度
        # 输入是 load_encoder 编码后的特征 (hidden_dim)
        self.global_scaler = LoadScaler(hidden_dim, hidden_dim // 2)

        # --- 4. 谱空间主干 (Spectral Backbone) ---
        self.res_blocks = nn.ModuleList([
            FiLMBlock(hidden_dim, ctx_dim, hidden_dim) for _ in range(num_res_blocks)
        ])

        # Backbone Output Projector
        self.backbone_head = nn.Linear(hidden_dim, k_can)

        # ================= [核心修改] =================
        # 移除简单的 LoadScaler
        # 新增: 深度调制模块 (Deep Modulation Head)
        # 使用 4 层调制块，让谱系数根据载荷进行"微调"和"重组"
        self.modulation_blocks = nn.ModuleList([
            LoadModulatedResBlock(channels=k_can, load_emb_dim=hidden_dim, expansion=2),
            LoadModulatedResBlock(channels=k_can, load_emb_dim=hidden_dim, expansion=2)
        ])

        # --- 5. 神经解码器 ---
        # 注意: load_dim 参数必须匹配 load_encoder 的输出维度 (hidden_dim)
        self.decoder = NeuralBasisDecoder(
            k_geo=k_geo,
            # load_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=1
        )

    def robust_inverse(self, C, epsilon=1e-3):
        """ Tikhonov 正则化求逆 """
        B, k_can, k_geo = C.shape
        device = C.device
        C_t = C.transpose(1, 2)
        Gram = torch.matmul(C, C_t)
        I = torch.eye(k_can, device=device).unsqueeze(0)
        damped_Gram = Gram + epsilon * I
        inv_Gram = torch.linalg.solve(damped_Gram, I)
        C_inv = torch.matmul(C_t, inv_Gram)
        return C_inv

    def forward(self, geo_coeffs, load_coeffs, evecs, C_map):
        """
        Args:
            geo_coeffs: (B, k_can, S)
            load_coeffs: (B, k_can, 3)
            evecs: (B, N, k_geo)
            C_map: (B, k_can, k_geo)
        """
        B = geo_coeffs.shape[0]

        # === Step 1: Input Encoding ===
        g_flat = geo_coeffs.view(B, -1)
        l_flat = load_coeffs.view(B, -1)

        x_g = self.geo_encoder(g_flat)
        x_l = self.load_encoder(l_flat)  # (B, hidden) - 纯载荷特征

        # 融合特征用于 Backbone (决定形状)
        x0 = self.fusion(torch.cat([x_g, x_l], dim=1))

        # === Step 2: Knowledge Retrieval ===
        ctx = self.kg_module(geo_coeffs, load_coeffs, is_training=self.training)

        # === Step 3: Spectral Backbone (Shape Prediction) ===
        x = x0
        for block in self.res_blocks:
            x = block(x, ctx)

        # 得到初步的谱系数 Z_can (B, k_can)
        Z_can = self.backbone_head(x)

        # ================= [核心修改] =================
        # 4. Deep Modulation (深度载荷调制)
        # Z_can 在这里根据 x_l (纯载荷特征) 进行演化
        # 这样模型不仅能学会"变大"，还能学会"变形"
        for mod_block in self.modulation_blocks:
            Z_can = mod_block(Z_can, x_l)

        # 将 Z_can 扩展维度以适配矩阵乘法
        Z_can_out = Z_can.unsqueeze(-1)  # (B, k_can, 1)
        # =============================================

        # 5. Inverse Mapping
        C_inv = self.robust_inverse(C_map, epsilon=1e-3)
        Z_local = torch.matmul(C_inv, Z_can_out)

        # # === Step 6: [关键] Explicit Load Scaling ===
        # # 使用独立的 LoadScaler 从纯载荷特征中预测全局缩放和平移
        # # 强制模型根据载荷调整输出范围
        # scale, shift = self.global_scaler(x_l)
        #
        # Z_can = self.backbone_head(x).unsqueeze(-1)
        # Z_can = Z_can * scale + shift
        #
        # # === Step 4: Inverse Mapping ===
        # C_inv = self.robust_inverse(C_map, epsilon=1e-3)
        # Z_local = torch.matmul(C_inv, Z_can)

        # === Step 5: Spatial Decoding (Normalized Shape) ===
        # 这里预测的是一个"归一化"的应力分布，可能范围在 [-1, 1] 左右
        # 它主要负责刻画应力集中在哪里，而不是数值有多大
        # 我们把 x_l (纯载荷) 也传进去辅助 Condition
        S_shape = self.decoder(Z_local, evecs)  # (B, N, 1)

        # 公式: Final = Shape * Scale + Shift
        # 这样，当载荷很大时，Scale 也会很大，从而拉伸 S_shape
        S_pred_phys = S_shape

        return S_pred_phys, Z_can