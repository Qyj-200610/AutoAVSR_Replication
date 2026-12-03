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


def ensure_pyav_compat(av_module=None):
    """兼容 PyAV 19 与老版本 torchvision 的 ``av.open`` 参数冲突。

    - PyAV **19.0.0（2026-09-29）删除了** ``av.open(metadata_errors=...)``；
    - torchvision（<=0.21 左右）的 ``read_video`` 仍会传
      ``av.open(filename, metadata_errors="ignore")``；
    - 于是 ``TypeError: open() got an unexpected keyword argument 'metadata_errors'``。

    这里给 ``av.open`` 套一层：主版本 >= 19 时直接丢掉该参数（PyAV 19 里 metadata
    固定按 UTF-8/surrogateescape 读，行为等价），< 19 则原样保留；版本号解析不出来
    时用"先试带参数、TypeError 再重试"的兜底。

    Args:
        av_module: 仅测试用，默认 ``import av``。
    """
    if av_module is None:
        import av as av_module
    original_open = av_module.open
    if getattr(original_open, '_autoavsr_compat', False):
        return original_open

    try:
        major = int(str(getattr(av_module, '__version__', '0')).split('.')[0])
    except (TypeError, ValueError):
        major = 0
    state = {'drop': major >= 19}

    def open_compat(*args, **kwargs):
        if state['drop']:
            kwargs.pop('metadata_errors', None)
            return original_open(*args, **kwargs)
        if 'metadata_errors' in kwargs:
            try:
                return original_open(*args, **kwargs)
            except TypeError as exc:
                if 'metadata_errors' not in str(exc):
                    raise
                state['drop'] = True
                kwargs.pop('metadata_errors', None)
        return original_open(*args, **kwargs)

    open_compat._autoavsr_compat = True
    av_module.open = open_compat
    return open_compat


try:  # 模块导入时就 patch，train/test/demo 全部受益
    ensure_pyav_compat()
except ImportError:  # 没装 av（例如只用 NpyReader 的本地 smoke）也不影响
    pass


def _read_with_torchvision(path: str):
    import torchvision

    frames, _, _ = torchvision.io.read_video(
        path, pts_unit='sec', output_format='THWC')
    return frames.numpy()


def _read_with_pyav(path: str) -> np.ndarray:
    """直接用 PyAV 解码（torchvision 后端不可用时的兜底）。"""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        frames = [frame.to_ndarray(format='rgb24') for frame in container.decode(stream)]
    if not frames:
        raise RuntimeError('PyAV 没有解出任何帧')
    return np.stack(frames)


@READERS.register_module()
class MP4Reader:
    """读 mp4，返回 uint8 ``[T, H, W, 3]``。

    默认 ``backend='auto'``：先试 ``torchvision.io.read_video``，失败再退回
    直接 PyAV 解码。两条路都失败才抛错，并带上两边的原因。
    """

    def __init__(self, output_format: str = 'THWC', backend: str = 'auto'):
        assert output_format == 'THWC'
        assert backend in ('auto', 'torchvision', 'pyav'), backend
        self.output_format = output_format
        self.backend = backend

    def __call__(self, path: str) -> np.ndarray:
        errors = []

        if self.backend in ('auto', 'torchvision'):
            try:
                return _read_with_torchvision(path)
            except Exception as exc:  # noqa: BLE001 - 需要把真实原因带出来
                errors.append(f'torchvision: {type(exc).__name__}: {exc}')

        if self.backend in ('auto', 'pyav'):
            try:
                return _read_with_pyav(path)
            except Exception as exc:  # noqa: BLE001
                errors.append(f'pyav: {type(exc).__name__}: {exc}')

        detail = '\n'.join(f'  - {e}' for e in errors)
        raise RuntimeError(
            f'读取视频失败: {path}\n'
            '尝试过的后端：\n'
            f'{detail}\n'
            '常见原因与处理：\n'
            '  1) PyAV 19 与 torchvision 不兼容（metadata_errors）：本仓库已自动兼容；'
            '若仍失败，pip install "av<19" 或升级 torchvision；\n'
            '  2) 缺少解码器：pip install av（老 torchvision）或 torchcodec + 系统 ffmpeg；\n'
            '  3) 文件不是 h264/yuv420p：先用 ffmpeg 转一遍。')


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
