"""CTC + attention 联合头（论文 §2.3：loss = 0.9*att + 0.1*ctc）。"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...registry import MODELS


class LabelSmoothingLoss(nn.Module):
    """与 espnet ``LabelSmoothingLoss`` 对齐（KL + ignore padding）。

    ``normalize_length=False`` 时按 batch 归一化（官方默认），
    与官方 ``LabelSmoothingLoss(odim, ignore_id, 0.1, False)`` 一致。
    """

    def __init__(self, size: int, padding_idx: int = -1, smoothing: float = 0.1,
                 normalize_length: bool = False):
        super().__init__()
        assert 0.0 <= smoothing < 1.0
        self.size = int(size)
        self.padding_idx = int(padding_idx)
        self.smoothing = float(smoothing)
        self.confidence = 1.0 - smoothing
        self.normalize_length = bool(normalize_length)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Args:
            logits: [B, L, V]
            target: [B, L]，padding 位置为 ``padding_idx``
        """
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            ignore = target == self.padding_idx
            target_safe = target.masked_fill(ignore, 0)
            true_dist = torch.zeros_like(log_probs).fill_(
                self.smoothing / (self.size - 1))
            true_dist.scatter_(2, target_safe.unsqueeze(-1), self.confidence)
            true_dist.masked_fill_(ignore.unsqueeze(-1), 0.0)

        kl = -(true_dist * log_probs).sum(dim=-1)          # [B, L]
        kl = kl.masked_fill(ignore, 0.0)
        denom = (kl.size(0) if not self.normalize_length
                 else ignore.logical_not().sum().clamp_min(1))
        return kl.sum() / denom


@MODELS.register_module()
class CTCAttentionHead(nn.Module):
    """一个 CTC 线性层 + 一个 label-smoothing 交叉熵。"""

    def __init__(self,
                 vocab_size: int = 5002,
                 encoder_dim: int = 768,
                 ctc_weight: float = 0.1,
                 label_smoothing: float = 0.1,
                 ignore_id: int = -1,
                 blank_id: int = 0,
                 ctc_dropout_rate: float = 0.1,
                 normalize_length: bool = False):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.ctc_weight = float(ctc_weight)
        self.ignore_id = int(ignore_id)
        self.blank_id = int(blank_id)
        self.ctc_linear = nn.Linear(encoder_dim, self.vocab_size, bias=True)
        # 官方 CTC 模块在 ctc_lo 前有一个 dropout（只在算 loss 时用）
        self.ctc_dropout = nn.Dropout(ctc_dropout_rate)
        self.att_criterion = LabelSmoothingLoss(
            self.vocab_size, self.ignore_id, label_smoothing, normalize_length)

    def ctc_logits(self, feats: torch.Tensor) -> torch.Tensor:
        return self.ctc_linear(feats)

    def forward(self, feats: torch.Tensor, input_lengths: torch.Tensor,
                targets: torch.Tensor, decoder_outputs: torch.Tensor,
                target_lengths: torch.Tensor,
                att_targets: Optional[torch.Tensor] = None) -> dict:
        """Returns dict(loss, loss_ctc, loss_att, acc)。

        Args:
            targets: CTC 目标（不含 eos、-1 padding）
            att_targets: attention 目标（``targets + eos``，-1 padding）；
                为 None 时退化为 ``targets``（不建议）。
        """
        att_targets = targets if att_targets is None else att_targets
        # ---- CTC
        # 官方 ctc.py：CTCLoss(reduction='sum') 之后除以 **batch size**
        # （= 每个 utterance 的 CTC loss 求和再平均），不是除以 token 总数。
        # 我们之前除以 token 数，导致 CTC 梯度比官方弱约 10 倍，encoder 被饿死。
        log_probs = self.ctc_logits(self.ctc_dropout(feats)).log_softmax(
            dim=-1).transpose(0, 1)
        ctc_targets = targets.masked_fill(targets < 0, self.blank_id)
        ctc_sum = F.ctc_loss(
            log_probs, ctc_targets, input_lengths, target_lengths,
            blank=self.blank_id, reduction='sum', zero_infinity=True)
        loss_ctc = ctc_sum / max(1, int(feats.size(0)))

        # ---- attention（目标含 eos，与官方 add_sos_eos 一致）
        loss_att = self.att_criterion(decoder_outputs, att_targets)

        loss = self.ctc_weight * loss_ctc + (1.0 - self.ctc_weight) * loss_att

        # ---- token accuracy（教师强制，忽略 padding）
        with torch.no_grad():
            pred = decoder_outputs.argmax(dim=-1)
            mask = att_targets != self.ignore_id
            correct = ((pred == att_targets) & mask).sum()
            acc = (correct.float() / mask.sum().clamp_min(1)).detach()
        return dict(loss=loss, loss_ctc=loss_ctc, loss_att=loss_att, acc=acc)
