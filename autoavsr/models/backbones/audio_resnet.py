"""音频前端：1D-ResNet18（论文 §2.3 / 官方 ``resnet1d.py``）。

总下采样 640 = Conv1d(stride 4) × ResNet(stride 8) × AvgPool(20)，
因此 16 kHz 波形 → 25 fps 特征，和视觉严格对齐。
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...registry import MODELS


def _activation(relu_type: str) -> nn.Module:
    if relu_type == 'relu':
        return nn.ReLU(inplace=True)
    if relu_type == 'prelu':
        return nn.PReLU()
    if relu_type == 'swish':
        return nn.SiLU(inplace=True)
    raise NotImplementedError(relu_type)


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None, relu_type: str = 'swish'):
        super().__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample
        self.act = _activation(relu_type)
        self.act2 = _activation(relu_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        return self.act2(out + residual)


@MODELS.register_module()
class AudioResNet18(nn.Module):
    """``[B, N, 1]`` 波形 → ``[B, N/640, 512]``。"""

    def __init__(self, relu_type: str = 'swish', a_upsample_ratio: int = 1,
                 rate_ratio: int = 640):
        super().__init__()
        self.rate_ratio = int(rate_ratio)
        self.a_upsample_ratio = int(a_upsample_ratio)
        self.conv1 = nn.Conv1d(1, 64, kernel_size=80, stride=4, padding=38, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.act = _activation(relu_type)

        layers = (2, 2, 2, 2)
        self.inplanes = 64
        self.layer1 = self._make_layer(64, layers[0], 1, relu_type)
        self.layer2 = self._make_layer(128, layers[1], 2, relu_type)
        self.layer3 = self._make_layer(256, layers[2], 2, relu_type)
        self.layer4 = self._make_layer(512, layers[3], 2, relu_type)
        pool = max(1, 20 // self.a_upsample_ratio)
        self.avgpool = nn.AvgPool1d(kernel_size=pool, stride=pool)
        self.out_channels = 512

    def _make_layer(self, planes: int, blocks: int, stride: int,
                    relu_type: str) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm1d(planes))
        layers = [BasicBlock1D(self.inplanes, planes, stride, downsample, relu_type)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock1D(self.inplanes, planes, 1, None, relu_type))
        return nn.Sequential(*layers)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Args:
            audio: [B, N, 1] float
        Returns:
            [B, N // 640, 512]
        """
        if audio.dim() != 3 or audio.size(-1) != 1:
            raise ValueError(f'audio input 应为 [B, N, 1]，拿到 {tuple(audio.shape)}')
        n_samples = audio.size(1)
        usable = (n_samples // self.rate_ratio) * self.rate_ratio
        if usable == 0:  # 太短的片段补零到一帧
            pad = self.rate_ratio - n_samples
            audio = F.pad(audio, (0, 0, 0, pad))
            n_samples, usable = self.rate_ratio, self.rate_ratio
        x = audio[:, :usable, :].transpose(1, 2)          # [B, 1, N]
        x = self.act(self.bn1(self.conv1(x)))             # [B, 64, N/4]
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x)                               # [B, 512, N/640]
        return x.transpose(1, 2)
