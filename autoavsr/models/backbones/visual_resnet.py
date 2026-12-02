"""视觉前端：3D-Conv + 2D ResNet18（论文 §2.3 / 官方 ``resnet.py``）。

时间维 stride 恒为 1，因此输出帧率保持 25 fps；空间维 96→48→24→…→22 由
``Conv3d(stride=2)`` + ``MaxPool3d(stride=2)`` 各降一半（88 输入 → 22）。
"""
from typing import Optional

import torch
import torch.nn as nn

from ...registry import MODELS


def _activation(relu_type: str) -> nn.Module:
    if relu_type == 'relu':
        return nn.ReLU(inplace=True)
    if relu_type == 'prelu':
        return nn.PReLU()
    if relu_type == 'swish':
        return nn.SiLU(inplace=True)
    raise NotImplementedError(relu_type)


class BasicBlock2D(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None, relu_type: str = 'swish'):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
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


class ResNet2D(nn.Module):
    """ResNet18 trunk（[2,2,2,2]，输出 512 维）。"""

    def __init__(self, layers=(2, 2, 2, 2), relu_type: str = 'swish'):
        super().__init__()
        self.inplanes = 64
        self.layer1 = self._make_layer(64, layers[0], 1, relu_type)
        self.layer2 = self._make_layer(128, layers[1], 2, relu_type)
        self.layer3 = self._make_layer(256, layers[2], 2, relu_type)
        self.layer4 = self._make_layer(512, layers[3], 2, relu_type)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def _make_layer(self, planes: int, blocks: int, stride: int,
                    relu_type: str) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))
        layers = [BasicBlock2D(self.inplanes, planes, stride, downsample, relu_type)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock2D(self.inplanes, planes, 1, None, relu_type))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.avgpool(x).flatten(1)


@MODELS.register_module()
class VisualResNet18(nn.Module):
    """``[B, T, 1, H, W]`` → ``[B, T, 512]``。"""

    def __init__(self, relu_type: str = 'swish', out_channels: int = 512):
        super().__init__()
        self.frontend_nout = 64
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, self.frontend_nout, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(self.frontend_nout),
            _activation(relu_type),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.trunk = ResNet2D(relu_type=relu_type)
        self.out_channels = out_channels

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.dim() == 5 and video.size(2) == 1:
            pass
        else:
            raise ValueError(f'visual input 应为 [B, T, 1, H, W]，拿到 {tuple(video.shape)}')
        n_batch, n_frames = video.size(0), video.size(1)
        x = video.permute(0, 2, 1, 3, 4)          # [B, 1, T, H, W]
        x = self.frontend3D(x)                     # [B, 64, T, H', W']
        _, channels, _, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(n_batch * n_frames, channels, height, width)
        x = self.trunk(x)                          # [B*T, 512]
        return x.view(n_batch, n_frames, -1)
