"""LRS3 预处理产物数据集（复现指南 §3.3）。

CSV 每行 4 段、无表头::

    lrs3,lrs3_video_seg16s/abc.mp4,312,45 216 887 12 ...

第 3 段是视频帧数，第 4 段是 SentencePiece token id。视频与同名 ``.wav``
在同一目录。

说明：只重写 ``load_data_list``；样本访问交给 mmengine ``BaseDataset``
（它内部做了序列化/深拷贝，避免每个 worker 复制 15 万条标注）。
"""
import os.path as osp
from typing import List

from mmengine.dataset import BaseDataset

from ..registry import DATASETS
from ..tokenizer import build_tokenizer
from . import transforms as _transforms  # noqa: F401  注册 TRANSFORMS
from .collate import pad_collate  # noqa: F401  注册 FUNCTIONS


@DATASETS.register_module()
class AVSRDataset(BaseDataset):
    """按 CSV 读取预处理后的音视频片段。

    Args:
        ann_file: 相对 ``data_root`` 或绝对路径的 label csv。
        data_root: 预处理根目录（其下有 ``lrs3/`` 与 ``labels/``）。
        pipeline: 变换链（见 ``configs/_base_/datasets``）。
        modality: ``video`` / ``audio`` / ``audiovisual``。
        tokenizer: tokenizer 配置，用于把 token id 还原成文本（WER 用）。
        with_text: 是否在样本里附带 ``gt_text``（评测/验证开，训练关）。
    """

    def __init__(self,
                 ann_file: str = '',
                 data_root: str = '',
                 pipeline=None,
                 modality: str = 'video',
                 tokenizer=None,
                 with_text: bool = False,
                 test_mode: bool = False,
                 lazy_init: bool = False):
        self.modality = modality
        self.tokenizer_cfg = tokenizer
        self.with_text = with_text
        self._frame_lengths: List[int] = []
        # 早失败：label 里的 token id 必须 < 词表大小，否则会在 GPU 上炸成
        # "device-side assert triggered"（embedding/CTC index 越界，报错位置还很偏）
        self._tokenizer = build_tokenizer(tokenizer) if tokenizer else None
        assert modality in ('video', 'audio', 'audiovisual'), modality
        super().__init__(
            ann_file=ann_file,
            data_root=data_root,
            pipeline=pipeline,
            test_mode=test_mode,
            lazy_init=lazy_init)

    # ------------------------------------------------------------------
    def load_data_list(self) -> List[dict]:
        if not osp.isfile(self.ann_file):
            raise FileNotFoundError(
                f'找不到 label 文件: {self.ann_file}\n'
                '如果数据集 label 的词表与 spm 不匹配（token id 越界），先用 '
                'tools/build_labels_from_text.py 重建到 data/labels（README §4.2.1）；\n'
                '否则先按复现指南 §3.2 做预处理，或用 tools/make_dummy_data.py 造测试数据。')

        data_list = []
        frame_lengths = []
        with open(self.ann_file, 'r', encoding='utf8') as handle:
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) != 4:
                    raise ValueError(
                        f'{self.ann_file}:{lineno} 不是 4 段（逗号分隔、无表头）：{line[:80]}')
                dataset_name, rel_path, input_length, token_id = parts
                video_path = osp.join(self.data_root, dataset_name, rel_path)
                audio_path = video_path[:-4] + '.wav'
                if not osp.isfile(video_path):
                    raise FileNotFoundError(
                        f'{self.ann_file}:{lineno} 指向的视频不存在: {video_path}')
                frame_lengths.append(int(input_length))
                token_ids = [int(t) for t in token_id.split()]
                if self._tokenizer is not None and token_ids:
                    vocab_size = self._tokenizer.vocab_size
                    bad = [t for t in token_ids if t < 0 or t >= vocab_size]
                    if bad:
                        raise ValueError(
                            f'{self.ann_file}:{lineno} 的 token id 越界: {bad[:5]}，'
                            f'词表大小={vocab_size}。\n'
                            '说明这份 label 不是用当前 spm/unigram 词表生成的；'
                            '用官方 preparation/ 重新生成 label，或改 config 的 spm 路径。')
                data_list.append(
                    dict(
                        dataset_name=dataset_name,
                        rel_path=rel_path,
                        frame_length=int(input_length),
                        token_id=token_ids,
                        video_path=video_path,
                        audio_path=audio_path,
                        key=rel_path))
        if not data_list:
            raise RuntimeError(f'{self.ann_file} 是空的，检查预处理是否真的产出了片段。')
        self._frame_lengths = frame_lengths
        return data_list

    # ------------------------------------------------------------------
    @property
    def frame_lengths(self) -> List[int]:
        if not self._frame_lengths:
            self._frame_lengths = [int(d['frame_length']) for d in self.data_list]
        return self._frame_lengths

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(modality={self.modality}, '
                f'num_samples={len(self)}, ann_file={self.ann_file})')
