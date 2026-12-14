#!/usr/bin/env python
"""把官方 auto_avsr 的 state_dict 转成本仓库的 key，便于用 test.py 评测或微调。

官方 key：``frontend.*`` / ``proj_encoder.*`` / ``encoder.*`` / ``decoder.*`` / ``ctc.ctc_lo.*``
本仓库 key：``visual_backbone.*`` / ``visual_projector.*`` / ``visual_encoder.*`` /
``decoder.*`` / ``head.ctc_linear.*``

另外官方卷积模块的 key 拼写是 ``pointwise_cov1/2``，本仓库是 ``pointwise_conv1/2``。

用法：
    python tools/convert_official_ckpt.py \
        --src vsr_trlrs3_23h_base.pth \
        --dst data/labels/../vsr_23h_official_converted.pth
"""
import argparse
import os.path as osp
import sys

import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

REPLACEMENTS = [
    ('frontend.', 'visual_backbone.'),
    ('proj_encoder.', 'visual_projector.proj.'),
    ('encoder.', 'visual_encoder.'),
    ('ctc.ctc_lo.', 'head.ctc_linear.'),
    ('pointwise_cov1', 'pointwise_conv1'),
    ('pointwise_cov2', 'pointwise_conv2'),
]


def convert_state_dict(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        new_key = key
        for old, new in REPLACEMENTS:
            new_key = new_key.replace(old, new)
        out[new_key] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='官方 .pth')
    parser.add_argument('--dst', required=True, help='输出 .pth（本仓库格式）')
    args = parser.parse_args()

    ckpt = torch.load(args.src, map_location='cpu', weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    # 兼容 Lightning ckpt（key 带 model. 前缀）
    state = {k.replace('model.', '', 1): v for k, v in state.items()}

    converted = convert_state_dict(state)
    torch.save(dict(state_dict=converted,
                    meta=dict(source=args.src, converted_from='official_auto_avsr')),
               args.dst)
    print(f'converted {len(converted)} tensors -> {args.dst}')
    print('sample keys:', list(converted.keys())[:5])


if __name__ == '__main__':
    sys.exit(main())
