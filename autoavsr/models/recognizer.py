"""Auto-AVSR 识别模型（mmengine ``BaseModel``）。

三种模态共用一套代码：
- ``video``        : visual_backbone → projector → encoder → decoder/ctc
- ``audio``        : audio_backbone  → projector → encoder → decoder/ctc
- ``audiovisual``  : 视觉/音频各一套 encoder（与官方 ``lightning_av.py`` 一致），
                     concat 后过 MLP 融合

注：官方 AV 模型的视觉/音频 Conformer 是**两套独立参数**（``encoder`` /
``aux_encoder``），这里同样如此；单模态时只建一条链。
"""
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from mmengine.model import BaseModel

from ..evaluation.beam_search import greedy_ctc_decode, joint_beam_search
from ..registry import MODELS
from ..structures import RecogSample
from ..tokenizer import build_tokenizer
from .blocks.attention import make_pad_mask


@MODELS.register_module()
class AutoAVSR(BaseModel):
    """端到端 CTC/attention 音视频语音识别模型。"""

    def __init__(self,
                 modality: str = 'video',
                 vocab_size: int = 5002,
                 visual_backbone: Optional[dict] = None,
                 visual_projector: Optional[dict] = None,
                 visual_encoder: Optional[dict] = None,
                 audio_backbone: Optional[dict] = None,
                 audio_projector: Optional[dict] = None,
                 audio_encoder: Optional[dict] = None,
                 fusion: Optional[dict] = None,
                 decoder: Optional[dict] = None,
                 head: Optional[dict] = None,
                 decode: Optional[dict] = None,
                 tokenizer: Optional[dict] = None,
                 feat_var_weight: float = 0.0,
                 data_preprocessor: Optional[dict] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        assert modality in ('video', 'audio', 'audiovisual'), modality
        self.modality = modality
        self.vocab_size = int(vocab_size)
        self.sos = self.vocab_size - 1
        self.eos = self.vocab_size - 1
        self.ignore_id = -1
        # 防 encoder 塌缩：惩罚 batch 内 pool 后特征 std 过小
        self.feat_var_weight = float(feat_var_weight)

        need_visual = modality in ('video', 'audiovisual')
        need_audio = modality in ('audio', 'audiovisual')

        self.visual_backbone = MODELS.build(visual_backbone) if need_visual else None
        self.visual_projector = MODELS.build(visual_projector) if need_visual else None
        self.visual_encoder = MODELS.build(visual_encoder) if need_visual else None

        self.audio_backbone = MODELS.build(audio_backbone) if need_audio else None
        self.audio_projector = MODELS.build(audio_projector) if need_audio else None
        self.audio_encoder = MODELS.build(audio_encoder) if need_audio else None

        self.fusion = MODELS.build(fusion) if (modality == 'audiovisual' and fusion) else None
        self.decoder = MODELS.build(decoder)
        self.head = MODELS.build(head)
        self.tokenizer = build_tokenizer(tokenizer)

        self.decode_cfg = dict(
            beam_size=40,
            ctc_weight=0.1,
            max_len_ratio=1.0,
            length_bonus=0.0,
            ctc_candidate_size=40,
            min_len=0,
        )
        if decode:
            self.decode_cfg.update({k: v for k, v in decode.items() if k != 'type'})
        self._decode_device_counter = 0

    # ------------------------------------------------------------------
    def init_weights(self) -> None:
        if self.init_cfg is not None:
            super().init_weights()
            return
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.xavier_uniform_(module.weight)
                if getattr(module, 'bias', None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                                     nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):  # pragma: no cover
                continue

    # ------------------------------------------------------------------
    def _encode(self, backbone, projector, encoder, x, lengths):
        feats = projector(backbone(x))
        lengths = lengths.clamp(min=1, max=feats.size(1))
        mask = make_pad_mask(lengths, feats.size(1), feats.device)
        return encoder(feats, mask), mask, lengths

    def extract_feat(self, inputs: Optional[torch.Tensor] = None,
                     input_lengths: Optional[torch.Tensor] = None,
                     audios: Optional[torch.Tensor] = None,
                     audio_lengths: Optional[torch.Tensor] = None
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 ``(feat [B,T,D], mask [B,T] bool, ilens [B])``。"""
        visual_out = None
        audio_out = None
        if self.modality in ('video', 'audiovisual'):
            assert inputs is not None, 'video/audiovisual 需要 inputs'
            if input_lengths is None:
                input_lengths = torch.full((inputs.size(0),), inputs.size(1),
                                           dtype=torch.long, device=inputs.device)
            visual_out = self._encode(self.visual_backbone, self.visual_projector,
                                      self.visual_encoder, inputs, input_lengths)
        if self.modality in ('audio', 'audiovisual'):
            assert audios is not None, 'audio/audiovisual 需要 audios'
            if audio_lengths is None:
                audio_lengths = torch.full((audios.size(0),), audios.size(1),
                                           dtype=torch.long, device=audios.device)
            audio_frames = torch.div(audio_lengths, 640, rounding_mode='trunc').clamp(min=1)
            audio_out = self._encode(self.audio_backbone, self.audio_projector,
                                     self.audio_encoder, audios, audio_frames)

        if self.modality == 'audiovisual':
            v_feat, v_mask, v_lens = visual_out
            a_feat, _, _ = audio_out
            n_frames = min(v_feat.size(1), a_feat.size(1))
            v_feat, a_feat = v_feat[:, :n_frames], a_feat[:, :n_frames]
            v_mask = v_mask[:, :n_frames]
            v_lens = v_lens.clamp(max=n_frames)
            feat = self.fusion(torch.cat([v_feat, a_feat], dim=-1))
            return feat, v_mask, v_lens
        return visual_out if self.modality == 'video' else audio_out

    # ------------------------------------------------------------------
    def _add_sos_eos(self, targets: torch.Tensor):
        """``targets`` → ``(ys_in, ys_out)``，与官方 ``add_sos_eos`` 一致。

        ``ys_in = [sos] + tokens``，``ys_out = tokens + [eos]``，
        去掉 -1 padding 后用 eos/ignore 重新 padding。
        """
        rows_in, rows_out = [], []
        for i in range(targets.size(0)):
            tokens = targets[i][targets[i] != self.ignore_id]
            sos = torch.tensor([self.sos], dtype=torch.long, device=targets.device)
            eos = torch.tensor([self.eos], dtype=torch.long, device=targets.device)
            rows_in.append(torch.cat([sos, tokens]))
            rows_out.append(torch.cat([tokens, eos]))
        max_len = max(row.size(0) for row in rows_in)
        ys_in = torch.full((len(rows_in), max_len), self.eos,
                           dtype=torch.long, device=targets.device)
        ys_out = torch.full((len(rows_out), max_len), self.ignore_id,
                            dtype=torch.long, device=targets.device)
        for i, (row_in, row_out) in enumerate(zip(rows_in, rows_out)):
            ys_in[i, :row_in.size(0)] = row_in
            ys_out[i, :row_out.size(0)] = row_out
        return ys_in, ys_out

    def _forward_loss(self, feat: torch.Tensor, mask: torch.Tensor,
                      ilens: torch.Tensor, targets: torch.Tensor) -> dict:
        # token id 必须在词表内，否则 CUDA 会抛 "device-side assert triggered"
        # （embedding/CTC 的 index_select 越界，报错点还常常错位到别的算子）
        if targets.numel() > 0:
            max_id = int(targets.max().item())
            if max_id >= self.vocab_size:
                raise ValueError(
                    f'label 里有 token id {max_id} >= vocab_size {self.vocab_size}；'
                    'label csv 与 spm 词表不匹配（或 config 的 vocab_size 写小了）')
        ys_in, ys_out = self._add_sos_eos(targets)
        decoder_out = self.decoder(ys_in, feat, mask)
        target_lengths = (targets != self.ignore_id).sum(dim=1)
        head_out = self.head(feat, ilens, targets, decoder_out, target_lengths,
                             att_targets=ys_out)
        # 防塌缩正则：batch 内按时间 pool 后，各特征维的 std 不应接近 0。
        # 训练中 encoder 若把所有输入映射成同一个常数，这一项会把它拉回来。
        if self.feat_var_weight > 0 and feat.size(0) > 1:
            lengths = ilens.clamp(min=1).to(feat.dtype).unsqueeze(-1)
            pooled = (feat * mask.unsqueeze(-1)).sum(1) / lengths
            std = pooled.std(dim=0, unbiased=False).clamp_min(1e-6)
            loss_var = torch.relu(1.0 - std).mean()
        else:
            loss_var = feat.new_zeros(())
        return dict(
            loss=head_out['loss'] + self.feat_var_weight * loss_var,
            loss_ctc=head_out['loss_ctc'],
            loss_att=head_out['loss_att'],
            loss_var=loss_var,
            decoder_acc=head_out['acc'],
        )

    # ------------------------------------------------------------------
    def _decode_one(self, feat: torch.Tensor, mask: torch.Tensor,
                    n_frames: int) -> List[int]:
        feat = feat[:n_frames]
        mask_ = mask[:n_frames]
        ctc_logp = self.head.ctc_logits(feat).log_softmax(dim=-1)

        def step_fn(yseq: torch.Tensor) -> torch.Tensor:
            memory = feat.unsqueeze(0).expand(yseq.size(0), -1, -1)
            memory_mask = mask_.unsqueeze(0).expand(yseq.size(0), -1)
            return self.decoder(yseq, memory, memory_mask)

        if self.decode_cfg['ctc_weight'] >= 1.0:
            return greedy_ctc_decode(ctc_logp, blank=0)
        return joint_beam_search(
            step_fn, ctc_logp,
            sos=self.sos, eos=self.eos,
            beam_size=self.decode_cfg['beam_size'],
            ctc_weight=self.decode_cfg['ctc_weight'],
            max_len_ratio=self.decode_cfg['max_len_ratio'],
            length_bonus=self.decode_cfg['length_bonus'],
            ctc_candidate_size=self.decode_cfg['ctc_candidate_size'],
            min_len=self.decode_cfg.get('min_len', 0),
            device=feat.device)

    def _forward_predict(self, feat: torch.Tensor, mask: torch.Tensor,
                         ilens: torch.Tensor, targets: Optional[torch.Tensor],
                         keys: Optional[Sequence[str]],
                         gt_texts: Optional[Sequence[str]]) -> dict:
        out = dict(
            pred_tokens=[],
            pred_texts=[],
            keys=list(keys) if keys is not None else [],
            gt_texts=list(gt_texts) if gt_texts is not None else [],
        )
        if targets is not None:
            with torch.no_grad():
                loss_dict = self._forward_loss(feat, mask, ilens, targets)
            for key, value in loss_dict.items():
                out[key] = float(value.detach().mean().item())
        for i in range(feat.size(0)):
            n_frames = int(ilens[i].item())
            tokens = self._decode_one(feat[i], mask[i], max(1, min(n_frames, feat.size(1))))
            out['pred_tokens'].append(tokens)
            out['pred_texts'].append(
                self.tokenizer.decode(tokens) if self.tokenizer is not None else '')
        return out

    # ------------------------------------------------------------------
    def _batch_size(self, data: dict) -> int:
        for key in ('inputs', 'audios'):
            if key in data and torch.is_tensor(data[key]):
                return int(data[key].size(0))
        return 1

    def val_step(self, data, *args, **kwargs):
        """验证集只算 teacher-forced loss（等价官方 ``loss_val``）。

        不做 beam search：官方 val 也只监控 loss；解码放在 test 里。
        """
        data = self.data_preprocessor(data, False)
        loss_dict = self._run_forward(data, mode='val_loss')
        n_samples = self._batch_size(data)
        values = {k: float(v.detach().mean().item()) for k, v in loss_dict.items()}
        return [RecogSample(**values) for _ in range(n_samples)]

    def test_step(self, data, *args, **kwargs):
        data = self.data_preprocessor(data, False)
        output = self._run_forward(data, mode='predict')
        samples = []
        for i, pred in enumerate(output['pred_texts']):
            gt_texts = output.get('gt_texts') or []
            keys = output.get('keys') or []
            samples.append(
                RecogSample(
                    pred_text=pred,
                    gt_text=gt_texts[i] if i < len(gt_texts) else '',
                    key=keys[i] if i < len(keys) else '',
                    loss=float(output.get('loss', 0.0))))
        return samples

    def forward(self,
                inputs: Optional[torch.Tensor] = None,
                input_lengths: Optional[torch.Tensor] = None,
                audios: Optional[torch.Tensor] = None,
                audio_lengths: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None,
                keys: Optional[Sequence[str]] = None,
                gt_texts: Optional[Sequence[str]] = None,
                mode: str = 'loss',
                **kwargs):
        feat, mask, ilens = self.extract_feat(inputs, input_lengths,
                                              audios, audio_lengths)
        if mode == 'tensor':
            return feat
        if mode == 'loss':
            assert targets is not None, 'loss 模式需要 targets'
            return self._forward_loss(feat, mask, ilens, targets)
        if mode == 'val_loss':
            assert targets is not None, 'val_loss 模式需要 targets'
            with torch.no_grad():
                return self._forward_loss(feat, mask, ilens, targets)
        if mode == 'predict':
            return self._forward_predict(feat, mask, ilens, targets, keys, gt_texts)
        raise ValueError(f'未知 mode: {mode}')
