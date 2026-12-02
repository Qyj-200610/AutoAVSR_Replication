"""学习率调度与 steps-per-epoch 计算。

论文/官方是**按 iteration** 的 warmup(5 epoch) + cosine(to 75 epoch)。
配置里以 epoch 为单位书写（``_scale='epoch'``），训练前由
:func:`resolve_epoch_schedule` 用 ``steps_per_epoch`` 换算成 iteration。
"""
from typing import Optional

from mmengine.config import Config
from mmengine.registry import DATASETS

from ..datasets.samplers import ByFrameCountBatchSampler


def compute_steps_per_epoch(cfg: Config) -> int:
    """用训练集 + batch_sampler 估算一个 epoch 的 iteration 数。

    动态 batching 下每个 epoch 的 batch 数会因 shuffle 略有浮动，
    这里用 ``shuffle=False`` 的确定性结果（官方也是用一次估算值）。
    """
    dataloader_cfg = cfg['train_dataloader']
    dataset_cfg = dict(dataloader_cfg['dataset'])
    dataset = DATASETS.build(dataset_cfg)
    if hasattr(dataset, 'full_init'):
        dataset.full_init()

    batch_cfg = dict(dataloader_cfg.get('batch_sampler') or {})
    batch_cfg.pop('type', None)
    batch_cfg.pop('seed', None)
    batch_cfg['shuffle'] = False
    sampler = ByFrameCountBatchSampler(dataset=dataset, **batch_cfg)
    steps = len(sampler)
    if steps <= 0:
        raise RuntimeError('steps_per_epoch 计算为 0，检查 label csv 与 batch_sampler 配置')
    return steps


def resolve_epoch_schedule(cfg: Config, steps_per_epoch: int,
                           verbose: bool = True) -> Config:
    """把以 epoch 标度的 ``begin``/``end`` 换算成 iteration 标度。"""
    scheduler = cfg.get('param_scheduler')
    if scheduler is None:
        return cfg
    entries = scheduler if isinstance(scheduler, (list, tuple)) else [scheduler]
    resolved = []
    for entry in entries:
        entry = dict(entry)
        if entry.pop('_scale', None) == 'epoch':
            for key in ('begin', 'end'):
                value = entry.get(key)
                if isinstance(value, (int, float)):
                    entry[key] = int(round(float(value) * steps_per_epoch))
            entry.setdefault('by_epoch', False)
        resolved.append(entry)
    cfg.param_scheduler = resolved
    if verbose:
        total = max((e.get('end', 0) for e in resolved
                     if isinstance(e.get('end'), (int, float))), default=0)
        print(f'[schedule] steps_per_epoch={steps_per_epoch}, '
              f'total_iters≈{total} ({total / max(1, steps_per_epoch):.1f} epochs)')
    return cfg


def build_tokenizer_from_cfg(cfg: Config):
    from ..tokenizer import build_tokenizer
    return build_tokenizer(cfg.get('tokenizer'))
