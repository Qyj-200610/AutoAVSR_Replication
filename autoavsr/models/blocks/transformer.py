"""Transformer decoder（论文：6 层, d=768, FFN=3072, heads=12）+ 位置编码。"""
from typing import Optional

import torch
import torch.nn as nn

from ...registry import MODELS
from .attention import (LayerNorm, MultiHeadedAttention, PositionalEncoding,
                        PositionwiseFeedForward)


class TransformerDecoderLayer(nn.Module):
    """espnet 风格 **pre-norm** decoder layer（self-attn → src-attn → FFN）。

    注意：官方用的是 espnet ``TransformerDecoderLayer``，它是 pre-norm
    （先 LayerNorm 再进子层，残差在外面加）。之前写成 post-norm 时，
    6 层 decoder 在 23 h 数据上训不动——过拟合 4 条样本都学不会，
    解码几乎全空。改回 pre-norm 后与官方一致。
    """

    def __init__(self, attention_dim: int, attention_heads: int,
                 linear_units: int, dropout_rate: float):
        super().__init__()
        self.self_attn = MultiHeadedAttention(attention_heads, attention_dim,
                                              dropout_rate)
        self.src_attn = MultiHeadedAttention(attention_heads, attention_dim,
                                             dropout_rate)
        self.feed_forward = PositionwiseFeedForward(attention_dim, linear_units,
                                                    dropout_rate)
        self.norm1 = LayerNorm(attention_dim)
        self.norm2 = LayerNorm(attention_dim)
        self.norm3 = LayerNorm(attention_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                tgt_mask: torch.Tensor,
                memory_mask: Optional[torch.Tensor]) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, mask=tgt_mask)
        x = residual + self.dropout(x)

        residual = x
        x = self.norm2(x)
        x, _ = self.src_attn(x, memory, memory, mask=memory_mask)
        x = residual + self.dropout(x)

        residual = x
        x = self.norm3(x)
        x = self.feed_forward(x)
        return residual + self.dropout(x)


@MODELS.register_module()
class TransformerDecoder(nn.Module):
    """``yseq`` → logits，可整段（训练）或逐 step（beam search）调用。"""

    def __init__(self,
                 vocab_size: int,
                 attention_dim: int = 768,
                 attention_heads: int = 12,
                 linear_units: int = 3072,
                 num_layers: int = 6,
                 dropout_rate: float = 0.1,
                 ignore_id: int = -1):
        super().__init__()
        self.vocab_size = vocab_size
        self.ignore_id = ignore_id
        self.embed = nn.Sequential(
            nn.Embedding(vocab_size, attention_dim),
            PositionalEncoding(attention_dim, dropout_rate),
        )
        self.decoders = nn.ModuleList([
            TransformerDecoderLayer(attention_dim, attention_heads,
                                    linear_units, dropout_rate)
            for _ in range(num_layers)
        ])
        # 官方 pre-norm decoder 在最后一层后还有 after_norm
        self.after_norm = LayerNorm(attention_dim)
        self.output_layer = nn.Linear(attention_dim, vocab_size)
        self.dropout = nn.Dropout(dropout_rate)

    @staticmethod
    def _causal_mask(length: int, device) -> torch.Tensor:
        """bool [1, 1, L, L]，True = 可见（含自身）。"""
        mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))
        return mask.view(1, 1, length, length)

    def forward(self, yseq: torch.Tensor, memory: torch.Tensor,
                memory_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Args:
            yseq: [B, L] 目标 token id（含 sos）
            memory: [B, T, d] encoder 输出
            memory_mask: bool [B, T]，True = 有效
        Returns:
            logits [B, L, vocab]
        """
        x = self.embed(yseq.masked_fill(yseq < 0, 0))
        tgt_mask = self._causal_mask(yseq.size(1), yseq.device)
        if memory_mask is not None:
            memory_mask = memory_mask[:, None, None, :]
        for layer in self.decoders:
            x = layer(x, memory, tgt_mask, memory_mask)
        return self.output_layer(self.after_norm(x))
