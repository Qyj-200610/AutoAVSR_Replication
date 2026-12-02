"""视频/音频读取后端。

真实数据是预处理产物：``xxx.mp4``（96x96 RGB, 25 fps）+ 同名 ``xxx.wav``
（16 kHz 单声道），见复现指南 §3.3。这里把"读"抽象成可替换的 reader，
便于在没有 ffmpeg 的机器上（例如本地 Windows 开发机）用 ``NpyReader``
跑通全流程做 smoke test。
"""
import os
import wave

import numpy as np

from ..registry import READERS


@READERS.register_module()
class MP4Reader:
    """用 torchvision 读 mp4，返回 uint8 ``[T, H, W, 3]``。

    ``torchvision.io.read_video`` 对后端敏感：新版本需要 torchcodec，
    旧版本用 PyAV（``pip install av``）。失败时给出可执行的提示。
    """

    def __init__(self, output_format: str = 'THWC'):
        assert output_format == 'THWC'
        self.output_format = output_format

    def __call__(self, path: str) -> np.ndarray:
        import torchvision

        try:
            frames, _, _ = torchvision.io.read_video(
                path, pts_unit='sec', output_format=self.output_format)
        except Exception as exc:  # noqa: BLE001 - 需要把真实原因带出来
            raise RuntimeError(
                f'读取视频失败: {path}\n'
                '常见原因与处理：\n'
                '  1) 缺少视频后端：pip install av（torchvision 老版本），'
                '或 pip install torchcodec + 系统 ffmpeg（torchvision>=0.19）；\n'
                '  2) ffmpeg 版本与 torch 不匹配：官方 v1.0.0 要求 ffmpeg<5；\n'
                '  3) 文件不是 h264/yuv420p：先用 ffmpeg 转一遍。\n'
                f'原始错误: {type(exc).__name__}: {exc}') from exc
        return frames.numpy()


@READERS.register_module()
class NpyReader:
    """读 ``.npy`` 帧序列（uint8 ``[T, H, W, 3]``），仅用于 smoke test。"""

    def __call__(self, path: str) -> np.ndarray:
        return np.load(path)


@READERS.register_module()
class WavReader:
    """用标准库 ``wave`` 读 16 kHz 单声道 PCM，返回 float32 ``[N, 1]``。

    不依赖 torchaudio/soundfile，规避后端迁移问题（复现指南 §9 第 13 条）。
    """

    def __init__(self, sample_rate: int = 16000, normalize: bool = True):
        self.sample_rate = int(sample_rate)
        self.normalize = normalize

    def __call__(self, path: str) -> np.ndarray:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'找不到音频: {path}')
        try:
            with wave.open(path, 'rb') as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
        except wave.Error as exc:
            raise wave.Error(
                f'{path} 不是 PCM wav（wave 模块不支持 float wav/压缩格式）。'
                f'请用 ffmpeg 转成 16 kHz 单声道 PCM16。原始错误: {exc}') from exc

        if sr != self.sample_rate:
            raise ValueError(
                f'采样率 {sr} != {self.sample_rate}: 预处理产物必须是 16 kHz，'
                f'否则特征帧率不是 25 fps，CTC 长度会错。文件: {path}')

        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sampwidth)
        if dtype is None:
            raise ValueError(f'不支持的采样位宽: {sampwidth} bytes ({path})')
        audio = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if sampwidth == 1:  # 8-bit wav 是无符号
            audio = (audio - 128.0) / 128.0
        elif self.normalize:
            audio = audio / float(2 ** (8 * sampwidth - 1))
        if n_channels > 1:
            audio = audio.reshape(-1, n_channels).mean(axis=1)
        return audio.reshape(-1, 1)
