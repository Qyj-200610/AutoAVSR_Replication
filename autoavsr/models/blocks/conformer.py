"""Conformer encoder（论文 §2.3 / 代码 12 层, d=768, FFN=3072, heads=12, conv k=31）。"""
from typing import Optional

import torch
import torch.nn as nn

from ...registry import MODELS
from .attention import (
    LayerNorm,
    RelPositionMultiHeadedAttention,
    RelPositionalEncoding,
    PositionwiseFeedForward,
    Swish,
)


class ConformerConvModule(nn.Module):
    """Conformer 卷积模块：pointwise → GLU → depthwise → BN/LN → swish → pointwise。"""

    def __init__(self, channels: int, kernel_size: int, dropout_rate: float,
                 norm: str = 'batch_norm'):
        # 官方 ConvolutionModule 用 BatchNorm1d（espnet），之前默认 layer_norm 是差异点
        super().__init__()
        assert norm in ('layer_norm', 'batch_norm')
        self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            channels, channels, kernel_size,
            groups=channels, padding=(kernel_size - 1) // 2)
        self.norm_type = norm
        self.norm = (LayerNorm(channels) if norm == 'layer_norm'
                     else nn.BatchNorm1d(channels))
        self.pointwise_conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.activation = Swish()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        x = x.transpose(1, 2)                     # [B, C, T]
        x = self.pointwise_conv1(x)               # [B, 2C, T]
        x = nn.functional.glu(x, dim=1)           # [B, C, T]
        x = self.depthwise_conv(x)                # [B, C, T]
        if self.norm_type == 'batch_norm':
            x = self.norm(x)                      # BatchNorm1d 作用在 [B, C, T]
        else:
            x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class ConformerLayer(nn.Module):
    """Macaron 结构 + pre-norm（espnet ``ConformerEncoderLayer``）。"""

    def __init__(self, attention_dim: int, attention_heads: int,
                 linear_units: int, dropout_rate: float, cnn_kernel: int,
                 macaron: bool = True):
        super().__init__()
        self.self_attn = RelPositionMultiHeadedAttention(
            attention_heads, attention_dim, dropout_rate)
        self.feed_forward = PositionwiseFeedForward(
            attention_dim, linear_units, dropout_rate)
        self.macaron = macaron
        self.norm_ff = LayerNorm(attention_dim)
        self.norm_mha = LayerNorm(attention_dim)
        self.norm_ff_macaron = LayerNorm(attention_dim)
        self.feed_forward_macaron = PositionwiseFeedForward(
            attention_dim, linear_units, dropout_rate)
        self.conv_module = ConformerConvModule(attention_dim, cnn_kernel, dropout_rate)
        self.norm_conv = LayerNorm(attention_dim)
        self.norm_final = LayerNorm(attention_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor],
                pos_emb: torch.Tensor) -> torch.Tensor:
        if self.macaron:
            residual = x
            x = self.norm_ff_macaron(x)
            x = residual + 0.5 * self.dropout(self.feed_forward_macaron(x))

        residual = x
        x = self.norm_mha(x)
        x, _ = self.self_attn(x, x, x, mask=mask, pos_emb=pos_emb)
        x = residual + self.dropout(x)

        residual = x
        x = self.norm_conv(x)
        x = self.conv_module(x)
        x = residual + self.dropout(x)

        residual = x
        x = self.norm_ff(x)
        x = residual + 0.5 * self.dropout(self.feed_forward(x))
        return self.norm_final(x)


@MODELS.register_module()
class ConformerEncoder(nn.Module):
    """``[B, T, d]`` → ``[B, T, d]``，帧率不变（25 fps）。"""

    def __init__(self,
                 attention_dim: int = 768,
                 attention_heads: int = 12,
                 linear_units: int = 3072,
                 num_blocks: int = 12,
                 cnn_module_kernel: int = 31,
                 dropout_rate: float = 0.1,
                 positional_dropout_rate: float = 0.1,
                 attention_dropout_rate: float = 0.1,
                 macaron: bool = True):
        super().__init__()
        self.pos_enc = RelPositionalEncoding(attention_dim, positional_dropout_rate)
        self.encoders = nn.ModuleList([
            ConformerLayer(
                attention_dim=attention_dim,
                attention_heads=attention_heads,
                linear_units=linear_units,
                dropout_rate=attention_dropout_rate,
                cnn_kernel=cnn_module_kernel,
                macaron=macaron)
            for _ in range(num_blocks)
        ])
        self.after_norm = LayerNorm(attention_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Args:
            x: [B, T, d]
            mask: bool [B, T]，True = 有效
        """
        if mask is not None:
            # 注意力内部用 [B, 1, 1, T]
            mask = mask[:, None, None, :]
        x, pos_emb = self.pos_enc(x)
        for layer in self.encoders:
            x = layer(x, mask, pos_emb)
        return self.after_norm(x)
