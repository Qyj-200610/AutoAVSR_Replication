"""模态投影与 AV 融合。

官方结构：每个前端输出 512 → ``proj_encoder`` Linear(512→768) → Conformer；
AV 模型把两个 Conformer 输出 concat(1536) → ``MLPHead``(1536→8192→768, BatchNorm)。
"""
import torch
import torch.nn as nn

from ...registry import MODELS


@MODELS.register_module()
class LinearProjector(nn.Module):
    def __init__(self, in_features: int = 512, out_features: int = 768,
                 dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(x))


@MODELS.register_module()
class MLPFusion(nn.Module):
    """``[B, T, in_features]`` → ``[B, T, out_features]``。

    BatchNorm 作用在**特征维**（把 ``[B, T, H]`` 摊平成 ``[B*T, H]``），
    与"每个时间步独立归一化"的直觉一致。
    """

    def __init__(self, in_features: int = 1536, hidden_features: int = 8192,
                 out_features: int = 768, norm: str = 'bn', dropout: float = 0.0):
        super().__init__()
        assert norm in ('bn', 'ln', 'none')
        self.linear1 = nn.Linear(in_features, hidden_features)
        if norm == 'bn':
            self.norm = nn.BatchNorm1d(hidden_features)
        elif norm == 'ln':
            self.norm = nn.LayerNorm(hidden_features)
        else:
            self.norm = None
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_batch, n_frames, _ = x.shape
        h = self.linear1(x)
        if self.norm is not None:
            h = self.norm(h.reshape(n_batch * n_frames, -1))
            h = h.view(n_batch, n_frames, -1)
        h = self.dropout(self.act(h))
        return self.linear2(h)
