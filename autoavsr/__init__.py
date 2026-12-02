"""Auto-AVSR 单卡复现代码（mmengine / mmpretrain 风格）。

导入本包即完成所有组件的注册（``MODELS`` / ``DATASETS`` / ``TRANSFORMS`` /
``METRICS`` / ``FUNCTIONS`` / ``HOOKS`` / ``DATA_SAMPLERS``）。
"""
# 注册 mmengine 自带的可视化后端（TensorboardVisBackend / LocalVisBackend 等）。
# mmengine 的 registry 是懒加载的，不 import 这个子包时配置里的
# type='TensorboardVisBackend' 会报 "is not in the vis_backend registry"。
import mmengine.visualization  # noqa: F401

from . import datasets, engine, evaluation, models  # noqa: F401
from .tokenizer import DummyTokenizer, SentencePieceTokenizer, build_tokenizer

__version__ = '0.1.0'

__all__ = [
    'datasets',
    'models',
    'evaluation',
    'engine',
    'build_tokenizer',
    'SentencePieceTokenizer',
    'DummyTokenizer',
]
