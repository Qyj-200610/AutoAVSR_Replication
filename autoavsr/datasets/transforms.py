"""数据增广 / 预处理，逐条对齐官方 ``datamodule/transforms.py``。

官方（main 与 v1.0.0 完全一致）：
- 视觉 train: /255 -> RandomCrop(88) -> Grayscale -> AdaptiveTimeMask(10, 25)
              -> Normalize(0.421, 0.165)
- 视觉 test : /255 -> CenterCrop(88) -> Grayscale -> Normalize(...)
- 音频 train: AdaptiveTimeMask(6400, 16000) -> AddNoise(babble) -> layer_norm
- 音频 test : AddNoise(snr_target) -> layer_norm

注意：这里没有实现水平翻转（released 代码里本来就没有，见指南 §5.1）。
"""
import math
import os
import random

import numpy as np
import torch

from ..registry import READERS, TRANSFORMS
from .base import BaseTransform


@TRANSFORMS.register_module()
class LoadVideo(BaseTransform):
    """读视频 → ``results['video']``: uint8 ``[T, H, W, C]``。"""

    def __init__(self, reader=dict(type='MP4Reader')):
        self.reader = READERS.build(dict(reader, _scope_='autoavsr'))

    def transform(self, results: dict) -> dict:
        results['video'] = self.reader(results['video_path'])
        return results


@TRANSFORMS.register_module()
class LoadAudio(BaseTransform):
    """读音频 → ``results['audio']``: float32 ``[N, 1]``。"""

    def __init__(self, reader=dict(type='WavReader')):
        self.reader = READERS.build(dict(reader, _scope_='autoavsr'))

    def transform(self, results: dict) -> dict:
        audio = self.reader(results['audio_path'])
        results['audio'] = torch.from_numpy(np.ascontiguousarray(audio))
        return results


@TRANSFORMS.register_module()
class VideoToTensor(BaseTransform):
    """uint8 ``[T, H, W, C]`` → float ``[T, C, H, W]`` / 255。"""

    def transform(self, results: dict) -> dict:
        video = results['video']
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(np.ascontiguousarray(video))
        assert video.dim() == 4, f'expect THWC, got {tuple(video.shape)}'
        video = video.permute(0, 3, 1, 2).float() / 255.0
        results['video'] = video
        if 'input_length' not in results:
            results['input_length'] = int(video.size(0))
        return results


def _crop_frames(video: torch.Tensor, top: int, left: int, size: int) -> torch.Tensor:
    return video[:, :, top:top + size, left:left + size]


@TRANSFORMS.register_module()
class RandomCrop(BaseTransform):
    """训练随机裁剪（官方 ``torchvision.transforms.RandomCrop(88)``）。"""

    def __init__(self, size: int = 88, padding: int = 0):
        self.size = int(size)
        self.padding = int(padding)

    def transform(self, results: dict) -> dict:
        video = results['video']
        if self.padding > 0:
            pad = self.padding
            video = torch.nn.functional.pad(
                video, (pad, pad, pad, pad), mode='reflect')
        _, _, height, width = video.shape
        if height < self.size or width < self.size:
            pad_h = max(0, self.size - height)
            pad_w = max(0, self.size - width)
            video = torch.nn.functional.pad(
                video, (0, pad_w, 0, pad_h), mode='reflect')
            height, width = video.shape[-2:]
        top = random.randint(0, height - self.size)
        left = random.randint(0, width - self.size)
        results['video'] = _crop_frames(video, top, left, self.size)
        return results


@TRANSFORMS.register_module()
class CenterCrop(BaseTransform):
    """测试中心裁剪（官方 ``torchvision.transforms.CenterCrop(88)``）。"""

    def __init__(self, size: int = 88):
        self.size = int(size)

    def transform(self, results: dict) -> dict:
        video = results['video']
        _, _, height, width = video.shape
        if height < self.size or width < self.size:
            pad_h = max(0, self.size - height)
            pad_w = max(0, self.size - width)
            video = torch.nn.functional.pad(
                video, (0, pad_w, 0, pad_h), mode='reflect')
            height, width = video.shape[-2:]
        top = (height - self.size) // 2
        left = (width - self.size) // 2
        results['video'] = _crop_frames(video, top, left, self.size)
        return results


@TRANSFORMS.register_module()
class Grayscale(BaseTransform):
    """RGB → 单通道（权重与 torchvision 一致）。"""

    _WEIGHTS = (0.2989, 0.5870, 0.1140)

    def transform(self, results: dict) -> dict:
        video = results['video']
        if video.size(1) == 1:
            return results
        assert video.size(1) == 3, f'expect 3 channels, got {video.size(1)}'
        weights = torch.tensor(self._WEIGHTS, dtype=video.dtype,
                               device=video.device).view(1, 3, 1, 1)
        results['video'] = (video * weights).sum(dim=1, keepdim=True)
        return results


@TRANSFORMS.register_module()
class Normalize(BaseTransform):
    """``(x - mean) / std``（官方 0.421 / 0.165）。"""

    def __init__(self, mean: float = 0.421, std: float = 0.165):
        self.mean = float(mean)
        self.std = float(std)

    def transform(self, results: dict) -> dict:
        results['video'] = (results['video'] - self.mean) / self.std
        return results


@TRANSFORMS.register_module()
class AdaptiveTimeMask(BaseTransform):
    """官方 ``AdaptiveTimeMask``：每 ``stride`` 个时间步放一个 mask。

    mask 长度在 ``[0, window)`` 内均匀采样；起点在剩余长度内均匀采样。
    视觉用 ``(10, 25)``（10 帧 = 0.4 s），音频用 ``(6400, 16000)``
    （6400 采样点 = 0.4 s）。
    """

    def __init__(self, window: int, stride: int, key: str = 'video'):
        self.window = int(window)
        self.stride = int(stride)
        self.key = key

    def transform(self, results: dict) -> dict:
        data = results[self.key]
        cloned = data.clone()
        length = cloned.size(0)
        n_mask = int((length + self.stride - 0.1) // self.stride)
        if n_mask <= 0 or length <= 1:
            results[self.key] = cloned
            return results
        for _ in range(n_mask):
            t = random.randrange(0, self.window)
            if length - t <= 0:
                continue
            start = random.randrange(0, length - t)
            if t == 0:  # 官方实现里 t==0 等价于 continue
                continue
            cloned[start:start + t] = 0
        results[self.key] = cloned
        return results


@TRANSFORMS.register_module()
class AddNoise(BaseTransform):
    """加性噪声（官方 ``AddNoise``，默认 babble）。

    ``snr_target`` 给定时只用一个 SNR；否则从 ``snr_levels`` 里均匀抽一个。
    噪声文件不存在时**跳过加噪**并给出一次警告——这样没有
    ``babble_noise.wav`` 也能跑通流程（但表 5 的数字必须要有它）。
    """

    def __init__(self,
                 noise_path=None,
                 snr_levels=(-5, 0, 5, 10, 15, 20, 999999),
                 snr_target=None,
                 sample_rate: int = 16000,
                 key: str = 'audio'):
        self.noise_path = noise_path
        self.snr_levels = list(snr_levels)
        self.snr_target = snr_target
        self.sample_rate = int(sample_rate)
        self.key = key
        self._noise = None
        self._warned = False

    def _load_noise(self):
        if self._noise is not None:
            return self._noise
        if not self.noise_path or not os.path.isfile(self.noise_path):
            if not self._warned:
                print(
                    '[AddNoise] 未提供 noise_path 或文件不存在，跳过加噪。'
                    '复现表 5 请从官方仓库拷 datamodule/babble_noise.wav。')
                self._warned = True
            self._noise = False
            return None
        reader = READERS.build(dict(type='WavReader', sample_rate=self.sample_rate,
                                    _scope_='autoavsr'))
        self._noise = torch.from_numpy(reader(self.noise_path)).squeeze(-1)
        return self._noise

    def transform(self, results: dict) -> dict:
        audio = results[self.key]  # [N, 1]
        snr = self.snr_target if self.snr_target is not None else random.choice(self.snr_levels)
        if snr is None or float(snr) >= 999:  # 干净条件，不需要噪声文件
            return results
        noise = self._load_noise()
        if noise is None:
            return results
        signal = audio.squeeze(-1)
        n_samples = signal.numel()
        if n_samples == 0:
            return results
        if noise.numel() < n_samples:
            reps = int(math.ceil(n_samples / max(1, noise.numel())))
            noise = noise.repeat(reps)
        start = random.randint(0, noise.numel() - n_samples)
        segment = noise[start:start + n_samples]
        p_signal = signal.pow(2).mean().clamp_min(1e-12)
        p_noise = segment.pow(2).mean().clamp_min(1e-12)
        scale = torch.sqrt(p_signal / (p_noise * (10.0 ** (float(snr) / 10.0))))
        results[self.key] = (signal + segment * scale).unsqueeze(-1)
        return results


@TRANSFORMS.register_module()
class LayerNorm(BaseTransform):
    """逐语句 z-norm（官方 ``torch.nn.functional.layer_norm``）。"""

    def __init__(self, eps: float = 1e-8, key: str = 'audio'):
        self.eps = eps
        self.key = key

    def transform(self, results: dict) -> dict:
        audio = results[self.key]
        results[self.key] = torch.nn.functional.layer_norm(
            audio, audio.shape, eps=self.eps)
        return results


@TRANSFORMS.register_module()
class CutOrPadAudio(BaseTransform):
    """AV 模式把音频对齐到 ``len(video) * 640``（官方 ``cut_or_pad``）。"""

    def __init__(self, rate_ratio: int = 640, key: str = 'audio'):
        self.rate_ratio = int(rate_ratio)
        self.key = key

    def transform(self, results: dict) -> dict:
        audio = results[self.key]
        video = results['video']
        n_frames = int(video.size(0)) if torch.is_tensor(video) else int(len(video))
        size = n_frames * self.rate_ratio
        if audio.size(0) > size:
            audio = audio[:size]
        elif audio.size(0) < size:
            pad = audio.new_zeros(size - audio.size(0), audio.size(1))
            audio = torch.cat([audio, pad], dim=0)
        results[self.key] = audio
        return results


@TRANSFORMS.register_module()
class PackInputs(BaseTransform):
    """把 CSV 元信息打包成训练/评测需要的张量与文本。"""

    def __init__(self, tokenizer=None, with_text: bool = False,
                 modality: str = 'video'):
        from ..tokenizer import build_tokenizer

        self.tokenizer = build_tokenizer(tokenizer)
        self.with_text = bool(with_text)
        self.modality = modality

    def transform(self, results: dict) -> dict:
        token_id = results['token_id']
        if not torch.is_tensor(token_id):
            token_id = torch.tensor(token_id, dtype=torch.long)
        results['target'] = token_id

        # 帧数：优先用 pipeline 里算出来的，其次用 CSV 的 frame_length，
        # 最后从张量形状推（音频按 640 采样点/帧）
        length = results.get('input_length') or results.get('frame_length') or 0
        if not length:
            if 'video' in results and torch.is_tensor(results['video']):
                length = int(results['video'].size(0))
            elif 'audio' in results and torch.is_tensor(results['audio']):
                length = max(1, int(results['audio'].size(0)) // 640)
        results['input_length'] = int(length)
        results['key'] = results.get('key', results.get('rel_path', ''))
        if self.with_text and self.tokenizer is not None:
            results['gt_text'] = self.tokenizer.decode(token_id.tolist())
        results.pop('token_id', None)
        return results
