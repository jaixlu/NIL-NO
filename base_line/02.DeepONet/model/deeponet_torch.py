"""deeponet_torch.py

实验二 baseline：DeepONet（PyTorch 纯实现）。

说明：
- 你们 exp1 的 train_deeponet_exp1.py 里已经有一份 DeepONetCartesian 的实现；
  这里抽出来做成独立文件，便于实验二复用。
- 不依赖 deepxde，避免环境差异。

输入输出：
- branch_in: (B, d_branch)
- trunk_in : (N, 3)
- 输出     : (B, N)
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """简单多层感知机（最后一层不加激活）。"""

    def __init__(self, layer_sizes: list[int], act: str = "relu"):
        super().__init__()
        assert len(layer_sizes) >= 2

        layers: list[nn.Module] = []
        for i in range(len(layer_sizes) - 2):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if act == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif act == "tanh":
                layers.append(nn.Tanh())
            elif act == "gelu":
                layers.append(nn.GELU())
            else:
                raise ValueError(f"Unsupported act: {act}")

        layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepONetCartesian(nn.Module):
    """标准 DeepONet（Cartesian Product）实现。

    branch: (B, d_branch) -> (B, p)
    trunk : (N, d_trunk)  -> (N, p)   # 在 batch 内共享
    output: (B, N)

    注意：
    - 该结构允许 N 可变（不同截面的节点数不同），只要每次 forward 传入对应的 trunk_in。
    """

    def __init__(self, branch_layers: list[int], trunk_layers: list[int], act: str = "relu"):
        super().__init__()
        self.branch = MLP(branch_layers, act=act)
        self.trunk = MLP(trunk_layers, act=act)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_in: torch.Tensor, trunk_in: torch.Tensor) -> torch.Tensor:
        # b: (B, p)
        b = self.branch(branch_in)
        # t: (N, p)
        t = self.trunk(trunk_in)
        # y: (B, N)
        y = torch.einsum("bp,np->bn", b, t)
        return y + self.bias
