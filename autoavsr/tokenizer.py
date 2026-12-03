"""文本侧 token 映射。

复现指南 §3.3：``token_id`` 是 SentencePiece(unigram 5000) 编码，词表
5002 = ``<blank>`` + 5000 个 subword + ``<eos>``（``<eos>`` 兼作 sos），
与官方 ``datamodule/transforms.py::TextTransform`` 完全一致。
"""
import os
from typing import Dict, List

from .registry import TOKENIZERS


class BaseTokenizer:
    """最小接口：id 空间固定为 ``[blank] + pieces + [eos]``。"""

    token_list: List[str]

    @property
    def vocab_size(self) -> int:
        return len(self.token_list)

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def eos_id(self) -> int:
        return len(self.token_list) - 1

    @property
    def unk_id(self):
        """未知 token 的 id（没有则返回 None）。"""
        return None

    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: List[int]) -> str:
        raise NotImplementedError


@TOKENIZERS.register_module(name='SentencePiece')
class SentencePieceTokenizer(BaseTokenizer):
    """与官方 ``TextTransform`` 等价（Apache-2.0, Imperial College London）。"""

    def __init__(self, model_path: str, units_path: str, unk_piece: str = '<unk>'):
        try:
            import sentencepiece as spm
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                '需要 sentencepiece 才能用真实 LRS3 标签：pip install sentencepiece，'
                '并把官方仓库的 spm/unigram/ 目录拷到本仓库。') from exc
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f'找不到 SentencePiece 模型: {model_path}')
        self.spm = spm.SentencePieceProcessor(model_file=model_path)
        if not os.path.isfile(units_path):
            raise FileNotFoundError(f'找不到 units 词表: {units_path}')

        units = open(units_path, encoding='utf8').read().splitlines()
        self.hashmap: Dict[str, str] = {
            unit.split()[0]: unit.split()[-1] for unit in units if unit.strip()
        }
        self.token_list = ['<blank>'] + list(self.hashmap.keys()) + ['<eos>']
        self.unk_piece = unk_piece
        if unk_piece not in self.hashmap:
            raise KeyError(f'units 词表里没有 {unk_piece}')

    def encode(self, text: str) -> List[int]:
        pieces = self.spm.EncodeAsPieces(text)
        return [int(self.hashmap.get(p, self.hashmap[self.unk_piece])) for p in pieces]

    @property
    def unk_id(self):
        return int(self.hashmap[self.unk_piece])

    def decode(self, ids: List[int]) -> str:
        text = ''.join(
            self.token_list[int(i)] for i in ids
            if int(i) >= 0 and int(i) != self.eos_id
        )
        return text.replace('\u2581', ' ').strip()


@TOKENIZERS.register_module(name='Dummy')
class DummyTokenizer(BaseTokenizer):
    """无词表时的占位编码器，只用于 smoke test / 单元测试。

    id 1..vocab_size-2 循环使用，decode 输出 ``w<id>``，因此 WER 仍然有意义。
    """

    def __init__(self, vocab_size: int = 64, **kwargs):
        # **kwargs：配置深合并时可能带进来 model_path/units_path 等键，忽略
        assert vocab_size >= 3
        self._vocab_size = int(vocab_size)
        self.token_list = ['<blank>'] + [f'w{i}' for i in range(1, vocab_size - 1)] + ['<eos>']

    def encode(self, text: str) -> List[int]:
        n = self._vocab_size - 2
        return [1 + (ord(c) % n) for c in text]

    def decode(self, ids: List[int]) -> str:
        return ' '.join(self.token_list[int(i)] for i in ids if int(i) > 0)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size


def build_tokenizer(cfg) -> BaseTokenizer:
    """从配置构建 tokenizer（``cfg`` 可以是 dict 或 None）。"""
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        cfg = dict(cfg)
        cfg.setdefault('_scope_', 'autoavsr')
    return TOKENIZERS.build(cfg)
