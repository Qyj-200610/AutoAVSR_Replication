"""变长序列的 padding + 打包。

mmengine 默认的 ``pseudo_collate`` 不做 padding，这里按官方
``datamodule/data_module.py::collate_pad`` 重写：时间维用 0 padding，
target 用 -1（对应 ``ignore_id``）。
"""
from typing import List

import torch

from ..registry import FUNCTIONS


def _pad_stack(seqs: List[torch.Tensor], pad_value: float) -> torch.Tensor:
    lengths = [s.size(0) for s in seqs]
    max_len = max(lengths)
    shape = list(seqs[0].shape[1:])
    out = seqs[0].new_full([len(seqs), max_len] + shape, pad_value)
    for i, seq in enumerate(seqs):
        out[i, :seq.size(0)] = seq
    return out


@FUNCTIONS.register_module()
def pad_collate(batch: List[dict]) -> dict:
    """把 ``AVSRDataset`` 的样本列表打包成模型输入。

    Returns:
        dict:
            inputs        [B, T, 1, H, W] 视觉输入（有视频时）
            input_lengths [B]              视频帧数
            audios        [B, N, 1]        音频输入（有音频时）
            audio_lengths [B]              音频采样点数
            targets       [B, L]           目标 token（-1 padding）
            keys          list[str]        样本名，便于 dump 逐句结果
            gt_texts      list[str] | None 参考文本
    """
    out = {}
    if 'video' in batch[0]:
        out['inputs'] = _pad_stack([b['video'] for b in batch], 0.0)
        out['input_lengths'] = torch.tensor(
            [int(b['video'].size(0)) for b in batch], dtype=torch.long)
    if 'audio' in batch[0]:
        out['audios'] = _pad_stack([b['audio'] for b in batch], 0.0)
        out['audio_lengths'] = torch.tensor(
            [int(b['audio'].size(0)) for b in batch], dtype=torch.long)
    if 'target' in batch[0]:
        out['targets'] = _pad_stack([b['target'] for b in batch], -1)
    out['keys'] = [b.get('key', '') for b in batch]
    if batch[0].get('gt_text') is not None:
        out['gt_texts'] = [b.get('gt_text', '') for b in batch]
    return out
