"""训练期 hook：checkpoint 平均、batch_sampler 逐 epoch 换种子。"""
import glob
import os
import re
from typing import Dict, List

import torch
from mmengine.hooks import Hook
from mmengine.registry import HOOKS


def _epoch_of(path: str) -> int:
    match = re.search(r'epoch_(\d+)', os.path.basename(path))
    return int(match.group(1)) if match else -1


def average_state_dicts(paths: List[str]) -> Dict[str, torch.Tensor]:
    """对多个 ``.pth`` 的 ``state_dict`` 求平均（float 平均、int 取第一个）。

    逐个加载累加，避免把 10 个 250 M 模型的 state_dict 同时留在内存里。
    """
    averaged: Dict[str, torch.Tensor] = {}
    count = 0
    for path in paths:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = checkpoint.get('state_dict', checkpoint)
        if not averaged:
            for key, value in state.items():
                averaged[key] = (value.clone().float() if torch.is_tensor(value)
                                 and value.is_floating_point() else value)
        else:
            for key, value in state.items():
                if key not in averaged:
                    continue
                if torch.is_tensor(value) and value.is_floating_point():
                    averaged[key] += value.float()
        count += 1
        del state, checkpoint
    if count == 0:
        raise ValueError('没有可平均的 checkpoint')
    for key, value in averaged.items():
        if torch.is_tensor(value) and value.is_floating_point():
            averaged[key] = value / count
    return averaged


@HOOKS.register_module()
class AverageCheckpointsHook(Hook):
    """训练结束后对最后 ``top_k`` 个 epoch checkpoint 求平均。

    对应官方 ``train.py`` 末尾的 ``ensemble()``（top-10 平均 → ``model_avg_10.pth``），
    但这里放在 hook 里：``--max-epochs`` 小于 ``top_k`` 也不会崩，只是少平均几个。
    """

    def __init__(self, top_k: int = 10, filename: str = None):
        self.top_k = int(top_k)
        self.filename = filename or f'model_avg_{self.top_k}.pth'

    def after_train(self, runner) -> None:
        work_dir = runner.work_dir
        candidates = glob.glob(os.path.join(work_dir, 'epoch_*.pth'))
        if not candidates:
            runner.logger.warning(
                f'[AverageCheckpointsHook] {work_dir} 下没有 epoch_*.pth，跳过平均')
            return
        candidates.sort(key=_epoch_of)
        selected = candidates[-self.top_k:]
        averaged = average_state_dicts(selected)
        out_path = os.path.join(work_dir, self.filename)
        torch.save(
            dict(
                state_dict=averaged,
                meta=dict(
                    averaged=True,
                    num_checkpoints=len(selected),
                    epochs=[_epoch_of(p) for p in selected],
                )),
            out_path)
        runner.logger.info(
            f'[AverageCheckpointsHook] 已平均 {len(selected)} 个 ckpt '
            f'(epoch {_epoch_of(selected[0])}..{_epoch_of(selected[-1])}) -> {out_path}')


@HOOKS.register_module()
class BatchSamplerEpochHook(Hook):
    """让 ``ByFrameCountBatchSampler`` 每个 epoch 用不同种子打乱 batch 顺序。"""

    def before_train_epoch(self, runner) -> None:
        dataloader = runner.train_dataloader
        batch_sampler = getattr(dataloader, 'batch_sampler', None)
        if batch_sampler is not None and hasattr(batch_sampler, 'set_epoch'):
            batch_sampler.set_epoch(runner.epoch)


@HOOKS.register_module()
class TestScalarHook(Hook):
    """把 test 指标写进 visualizer（TensorBoard）。

    mmengine 0.10 的 ``LoggerHook.after_test_epoch`` 只 dump json、
    不调用 ``visualizer.add_scalars``（val 会调用），导致 ``test/wer``
    进不了 TensorBoard。这里补上。

    Args:
        step: 写点用的 step。默认 0；想让 test 曲线落在训练末尾，
            传 ``train_cfg.max_epochs`` 即可（``tools/test.py`` 会自动这么做）。
        prefix: tag 前缀，默认 ``test/``。
    """

    priority = 'LOW'  # 在 LoggerHook 之后跑

    def __init__(self, step: int = 0, prefix: str = 'test/'):
        self.step = int(step)
        self.prefix = prefix

    def after_test_epoch(self, runner, metrics=None) -> None:
        if not metrics:
            return
        scalars = {}
        for key, value in metrics.items():
            if torch.is_tensor(value) and value.numel() == 1:
                value = float(value.item())
            elif isinstance(value, (int, float)):
                value = float(value)
            else:
                continue
            # evaluator 产出的 key 通常已经带 'test/' 前缀，避免重复加
            name = key if '/' in key else f'{self.prefix}{key}'
            scalars[name] = value
        if scalars:
            runner.visualizer.add_scalars(scalars, step=self.step)
