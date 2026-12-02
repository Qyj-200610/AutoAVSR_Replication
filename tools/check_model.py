#!/usr/bin/env python
"""打印模型结构与参数量，和论文 §3.3 对一下（验收用）。

    python tools/check_model.py configs/_base_/models/vsr_conformer.py
    python tools/check_model.py configs/_base_/models/asr_conformer.py
    python tools/check_model.py configs/_base_/models/avsr_conformer.py

论文：ASR 前端 3.9 M、VSR 前端 11.2 M、Conformer 170.9 M、
Transformer decoder 64.5 M、CTC 投影 3.9 M；audio-only 243.1 M / visual-only 250.4 M。
"""
import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch
import autoavsr  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import MODELS  # noqa: E402

PAPER = {
    'video': dict(total=250.4, frontend=11.2, encoder=170.9, decoder=64.5),
    'audio': dict(total=243.1, frontend=3.9, encoder=170.9, decoder=64.5),
}


def count(module) -> float:
    if module is None:
        return 0.0
    return sum(p.numel() for p in module.parameters()) / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--no-tokenizer', action='store_true',
                        help='没有 sentencepiece/spm 时跳过 tokenizer 构建')
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    if args.no_tokenizer:
        cfg.model.tokenizer = None
    model = MODELS.build(cfg.model)

    modality = model.modality
    frontend = model.visual_backbone if model.visual_backbone is not None else model.audio_backbone
    rows = [
        ('frontend', count(frontend)),
        ('encoder', count(model.visual_encoder) + count(model.audio_encoder)),
        ('decoder', count(model.decoder)),
        ('head(ctc)', count(model.head)),
        ('fusion', count(model.fusion)),
        ('TOTAL', count(model)),
    ]
    print(f'config   : {args.config}')
    print(f'modality : {modality}')
    for name, value in rows:
        print(f'  {name:<10}: {value:8.1f} M')

    ref = PAPER.get(modality)
    if ref:
        print('论文（单模态）：frontend %.1f / encoder %.1f / decoder %.1f / total %.1f'
              % (ref['frontend'], ref['encoder'], ref['decoder'], ref['total']))
        delta = count(model) - ref['total']
        print(f'与论文总量差: {delta:+.1f} M')


if __name__ == '__main__':
    sys.exit(main())
