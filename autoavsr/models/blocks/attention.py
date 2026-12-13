"""注意力与位置编码（结构对齐 espnet Conformer 实现，Apache-2.0）。

约定：``mask`` 是 bool，``True = 有效位置``；内部转成 ``-inf`` 填充。
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.LayerNorm):
    """espnet LayerNorm：eps=1e-12（nn.LayerNorm 默认 1e-5）。"""

    def __init__(self, normalized_shape, eps: float = 1e-12, **kwargs):
        super().__init__(normalized_shape, eps=eps, **kwargs)


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class PositionalEncoding(nn.Module):
    """绝对位置编码（espnet ``PositionalEncoding``，xscale=sqrt(d)）。"""

    def __init__(self, d_model: int, dropout_rate: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.xscale = math.sqrt(d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.xscale
        return self.dropout(x + self.pe[:, :x.size(1)])


class RelPositionalEncoding(PositionalEncoding):
    """相对位置编码：返回 ``(x, pos_emb)``，pos_emb 长度 2T-1。"""

    def __init__(self, d_model: int, dropout_rate: float = 0.1, max_len: int = 5000):
        super().__init__(d_model, dropout_rate, max_len)
        # pe 的坐标从 -(max_len-1) 到 (max_len-1)
        position = torch.arange(-(max_len - 1), max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model))
        pe = torch.zeros(2 * max_len - 1, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('rel_pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x * self.xscale
        center = self.rel_pe.size(1) // 2
        pos_emb = self.rel_pe[:, center - x.size(1) + 1:center + x.size(1)]
        # 官方 espnet 对 pos_emb 也做 dropout（之前漏了）
        return self.dropout(x), self.dropout(pos_emb)


class MultiHeadedAttention(nn.Module):
    """标准多头注意力（decoder 用，因果 mask 由外部给）。"""

    def __init__(self, n_head: int, n_feat: int, dropout_rate: float, bias: bool = True):
        super().__init__()
        assert n_feat % n_head == 0
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat, bias=bias)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=bias)
        self.linear_v = nn.Linear(n_feat, n_feat, bias=bias)
        self.linear_out = nn.Linear(n_feat, n_feat, bias=bias)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, query, key, value, mask: Optional[torch.Tensor] = None):
        n_batch = query.size(0)
        q = self.linear_q(query).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(key).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
        return self.linear_out(out), attn


class RelPositionMultiHeadedAttention(MultiHeadedAttention):
    """Conformer 的相对位置注意力（Transformer-XL 式 ``pos_bias_u/v``）。"""

    def __init__(self, n_head: int, n_feat: int, dropout_rate: float, bias: bool = True):
        super().__init__(n_head, n_feat, dropout_rate, bias)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        # 官方用 xavier 初始化 pos_bias（之前用 0 初始化，是差异点）
        self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))
        nn.init.xavier_uniform_(self.pos_bias_u)
        nn.init.xavier_uniform_(self.pos_bias_v)

    def _relative_shift(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, H, Tq, 2T-1]`` → ``[B, H, Tq, Tq]``。

        用 gather 实现，比 ``pad/reshape`` 的写法更直观、也不会踩形状坑。
        """
        n_batch, n_head, t_q, _ = x.shape
        arange = torch.arange(t_q, device=x.device)
        index = (arange[None, :] - arange[:, None]) + (t_q - 1)  # [i, j] -> j-i+T-1
        index = index.clamp(0, x.size(-1) - 1)
        index = index.view(1, 1, t_q, t_q).expand(n_batch, n_head, t_q, t_q)
        return x.gather(-1, index)

    def forward(self, query, key, value, mask=None, pos_emb=None):
        n_batch = query.size(0)
        q = self.linear_q(query).view(n_batch, -1, self.h, self.d_k)
        k = self.linear_k(key).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
        assert pos_emb is not None, 'RelPositionMultiHeadedAttention 需要 pos_emb'

        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k).transpose(1, 2)
        q_u = (q + self.pos_bias_u).transpose(1, 2)
        q_v = (q + self.pos_bias_v).transpose(1, 2)

        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        matrix_bd = torch.matmul(q_v, p.transpose(-2, -1))
        matrix_bd = self._relative_shift(matrix_bd)

        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
        return self.linear_out(out), attn


class PositionwiseFeedForward(nn.Module):
    """FFN（espnet 顺序：Linear → activation → dropout → Linear → dropout）。"""

    def __init__(self, idim: int, hidden: int, dropout_rate: float,
                 activation: Optional[nn.Module] = None):
        super().__init__()
        # 官方 positionwise_feed_forward.py 用的是 torch.relu，不是 Swish
        activation = nn.ReLU() if activation is None else activation
        self.w_1 = nn.Linear(idim, hidden)
        self.w_2 = nn.Linear(hidden, idim)
        self.activation = activation
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.activation(self.w_1(x))))


def make_pad_mask(lengths: torch.Tensor, max_len: Optional[int] = None,
                  device=None) -> torch.Tensor:
    """``lengths`` → bool mask ``[B, T]``，True = 有效。"""
    if lengths.dim() == 0:
        lengths = lengths.unsqueeze(0)
    lengths = lengths.to(torch.long)
    if max_len is None:
        max_len = int(lengths.max().item())
    positions = torch.arange(max_len, device=device or lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)
