"""按帧数动态组 batch（对齐官方 ``CustomBucketDataset`` + ``batch_by_size``）。

单卡 4090 上 ``max_frames`` 是显存的主要控制量：每个 batch 的
``sum(帧数) <= max_frames``，因此 batch size 是变化的（与官方一致）。
"""
from typing import Iterator, List, Optional

import torch
from mmengine.registry import DATA_SAMPLERS
from torch.utils.data import Sampler


@DATA_SAMPLERS.register_module()
class ByFrameCountBatchSampler(Sampler):
    """按帧数打包 index 的 batch_sampler。

    Args:
        sampler: mmengine ``DefaultSampler``（用它拿 ``dataset``）。
        batch_size: mmengine ``build_dataloader`` 会把这个参数传进来；
            这里只作为 batch 内样本数上限（默认不限制）。
        max_frames: 一个 batch 的总帧数上限（对齐官方 ``--max-frames``）。
        shuffle: 是否打乱 batch 顺序（同一个 epoch 内样本都只出现一次）。
        seed: 打乱用的种子，配合 ``set_epoch`` 逐 epoch 变化。
    """

    def __init__(self,
                 sampler=None,
                 dataset=None,
                 batch_size: Optional[int] = None,
                 max_frames: int = 1200,
                 max_batch_size: Optional[int] = None,
                 shuffle: bool = True,
                 seed: int = 0,
                 drop_last: bool = False):
        # 注意：``batch_size`` 是 mmengine build_dataloader 硬塞进来的参数
        # （它从 dataloader cfg 里 pop 出来传给 batch_sampler），这里**不使用**；
        # 想限制 batch 内样本数请用 ``max_batch_size``。
        del batch_size
        if dataset is None:
            if sampler is None:
                raise ValueError('ByFrameCountBatchSampler 需要 dataset 或 sampler')
            dataset = getattr(sampler, 'dataset', None)
        if dataset is None:
            raise ValueError('sampler 上找不到 dataset')
        self.sampler = sampler
        self.dataset = dataset
        self.batch_size = max_batch_size
        self.max_frames = int(max_frames)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._lengths = self._get_lengths()
        self._batches = self._build_batches()

    # ------------------------------------------------------------------
    def _get_lengths(self) -> List[int]:
        lengths = getattr(self.dataset, 'frame_lengths', None)
        if lengths is None:
            raise AttributeError(
                'dataset 需要提供 frame_lengths（AVSRDataset 已提供）')
        return [int(x) for x in lengths]

    def _build_batches(self) -> List[List[int]]:
        lengths = self._lengths
        # 长片段先放，padding 最少；batch 顺序随后（可选）打乱
        order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
        batches: List[List[int]] = []
        current: List[int] = []
        current_frames = 0
        for idx in order:
            n_frames = max(1, lengths[idx])
            too_many = (self.batch_size is not None
                        and len(current) >= int(self.batch_size))
            if current and (current_frames + n_frames > self.max_frames or too_many):
                batches.append(current)
                current, current_frames = [], 0
            current.append(idx)
            current_frames += n_frames
        if current:
            if self.drop_last and len(current) < 2:
                pass
            else:
                batches.append(current)
        return batches

    # ------------------------------------------------------------------
    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        batches = list(self._batches)
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            order = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[i] for i in order]
        return iter(batches)

    def __len__(self) -> int:
        return len(self._batches)

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(max_frames={self.max_frames}, '
                f'num_batches={len(self._batches)}, shuffle={self.shuffle})')
