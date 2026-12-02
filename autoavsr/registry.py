"""Registry 约定。

本仓库把组件注册到 mmengine 的全局 registry（``MODELS`` / ``DATASETS`` /
``TRANSFORMS`` / ``METRICS`` / ``FUNCTIONS``），这与 mmpretrain 的做法一致：
mmpretrain 的 ``MODELS`` 就是 mmengine ``MODELS`` 的子 registry，因此装了
mmpretrain 之后可以直接在配置里写 ``type='mmpretrain.ResNet'`` 混用它的组件。

``TOKENIZERS`` / ``READERS`` 是本仓库私有 registry。
"""
from mmengine.registry import (
    DATASETS,
    FUNCTIONS,
    METRICS,
    MODELS,
    TRANSFORMS,
    Registry,
)

# 文本编码器（SentencePiece / Dummy）
TOKENIZERS = Registry('tokenizer', scope='autoavsr')
# 视频/音频读取后端（MP4 / NPY / WAV）
READERS = Registry('reader', scope='autoavsr')

__all__ = [
    'DATASETS',
    'FUNCTIONS',
    'METRICS',
    'MODELS',
    'TRANSFORMS',
    'TOKENIZERS',
    'READERS',
]
