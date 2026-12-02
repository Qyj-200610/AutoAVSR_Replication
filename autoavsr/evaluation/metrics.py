"""指标：WER（词级编辑距离）与验证集 loss。"""
import os
from typing import List, Sequence

import torch
from mmengine.evaluator import BaseMetric

from ..registry import METRICS


def word_edit_distance(reference: str, hypothesis: str) -> int:
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def _as_sample_list(data_samples):
    if data_samples is None:
        return []
    if isinstance(data_samples, dict):
        return [data_samples]
    return list(data_samples)


def _get(sample, key, default=None):
    if isinstance(sample, dict):
        return sample.get(key, default)
    return getattr(sample, key, default)


@METRICS.register_module()
class WERMetric(BaseMetric):
    """词错误率 = 总编辑距离 / 总参考词数（官方口径：只 lower + split）。

    Args:
        dump_file: 可选，逐句写出 ``key\\tref\\thyp`` 便于人工检查。
    """

    def __init__(self, collect_device: str = 'cpu', prefix: str = 'test',
                 dump_file: str = None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.dump_file = dump_file

    def process(self, data_batch: dict, data_samples) -> None:
        for sample in _as_sample_list(data_samples):
            pred = _get(sample, 'pred_text')
            if pred is None:
                continue
            self.results.append(dict(
                key=_get(sample, 'key', ''),
                pred=pred,
                gt=_get(sample, 'gt_text', '')))

    def compute_metrics(self, results: List[dict]) -> dict:
        if not results:
            return dict(wer=0.0, num_utts=0)
        total_distance = 0
        total_words = 0
        for item in results:
            total_distance += word_edit_distance(item['gt'], item['pred'])
            total_words += len(item['gt'].lower().split())
        wer = 100.0 * total_distance / max(1, total_words)
        if self.dump_file:
            os.makedirs(os.path.dirname(os.path.abspath(self.dump_file)), exist_ok=True)
            with open(self.dump_file, 'w', encoding='utf8') as handle:
                for item in results:
                    handle.write(f"{item['key']}\t{item['gt']}\t{item['pred']}\n")
        return dict(wer=wer, num_utts=len(results))


@METRICS.register_module()
class LossMetric(BaseMetric):
    """验证集只看 teacher-forced loss / token acc（便宜，等价官方 loss_val）。"""

    def __init__(self, keys: Sequence[str] = ('loss', 'loss_ctc', 'loss_att',
                                              'decoder_acc'),
                 collect_device: str = 'cpu', prefix: str = 'val'):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.keys = tuple(keys)

    def process(self, data_batch: dict, data_samples) -> None:
        samples = _as_sample_list(data_samples)
        if not samples:
            return
        item = dict(num_samples=len(samples))
        for key in self.keys:
            value = _get(samples[-1], key)
            if value is None:
                continue
            item[key] = float(value)
        self.results.append(item)

    def compute_metrics(self, results: List[dict]) -> dict:
        if not results:
            return {}
        out = {}
        total = sum(r.get('num_samples', 1) for r in results)
        for key in self.keys:
            weighted = 0.0
            for r in results:
                if key in r:
                    weighted += r[key] * r.get('num_samples', 1)
            if any(key in r for r in results):
                out[key] = weighted / max(1, total)
        out['num_samples'] = total
        return out
