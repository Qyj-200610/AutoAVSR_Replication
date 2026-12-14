#!/usr/bin/env python
"""把官方 auto_avsr **v1.0.0 AVSR**（``lightning_av.py`` / ``e2e_asr_conformer_av.py``）
的 state_dict 转成本仓库 AVSR 模型的 key。

官方 key：
    encoder.frontend.* / encoder.embed.0.* / encoder.encoders.* / encoder.after_norm.*
    aux_encoder.frontend.* / aux_encoder.embed.0.* / aux_encoder.encoders.* / ...
    fusion.fc1.* / fusion.bn1.* / fusion.fc2.*
    decoder.*  ctc.ctc_lo.*
本仓库 key：
    visual_backbone.* / visual_projector.proj.* / visual_encoder.*
    audio_backbone.* / audio_projector.proj.* / audio_encoder.*
    fusion.linear1.* / fusion.norm.* / fusion.linear2.*
    decoder.*  head.ctc_linear.*

用法：
    python tools/convert_official_avsr_ckpt.py \\
        --src /public2/yijun-qian/official_weights/avsr_trlrwlrs2lrs3vox2avsp_base.pth \\
        --dst /public2/yijun-qian/official_weights/avsr_official_ours.pth

之后可用本仓库评测（AVSR 配置）：
    python tools/test.py configs/avsr/avsr_lrs3_23h.py \\
        --checkpoint /public2/yijun-qian/official_weights/avsr_official_ours.pth \\
        --dump-file /public2/yijun-qian/official_weights/pred_avsr_official.tsv
"""
import argparse
import os.path as osp
import sys

import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

# 前缀匹配（aux_ 必须在 encoder 之前，否则 'aux_encoder.frontend.' 里的
# 'encoder.frontend.' 会被子串替换成 'aux_visual_backbone.'）。
PREFIX_RULES = [
    # 音频前端的 Conv1dResNet 把 ResNet1D 放在 .trunk 下；我们的 AudioResNet18 是扁平的
    ('aux_encoder.frontend.trunk.', 'audio_backbone.'),
    ('aux_encoder.frontend.', 'audio_backbone.'),
    ('aux_encoder.embed.0.', 'audio_projector.proj.'),
    ('aux_encoder.', 'audio_encoder.'),
    ('encoder.frontend.', 'visual_backbone.'),
    ('encoder.embed.0.', 'visual_projector.proj.'),
    ('encoder.', 'visual_encoder.'),
    ('fusion.fc1.', 'fusion.linear1.'),
    ('fusion.bn1.', 'fusion.norm.'),
    ('fusion.fc2.', 'fusion.linear2.'),
    ('ctc.ctc_lo.', 'head.ctc_linear.'),
]

# 官方卷积模块的 key 拼写是 pointwise_cov1/2，本仓库是 pointwise_conv1/2
SUBSTRING_RULES = [
    ('pointwise_cov1', 'pointwise_conv1'),
    ('pointwise_cov2', 'pointwise_conv2'),
]


def convert_key(key: str) -> str:
    new_key = key
    for old, new in PREFIX_RULES:
        if new_key.startswith(old):
            new_key = new + new_key[len(old):]
            break
    for old, new in SUBSTRING_RULES:
        new_key = new_key.replace(old, new)
    return new_key


def convert_state_dict(state: dict) -> dict:
    return {convert_key(k): v for k, v in state.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='官方 AVSR .pth')
    parser.add_argument('--dst', required=True, help='输出 .pth（本仓库格式）')
    args = parser.parse_args()

    ckpt = torch.load(args.src, map_location='cpu', weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    # 兼容 Lightning ckpt（key 带 model. 前缀）
    state = {k.replace('model.', '', 1): v for k, v in state.items()}

    converted = convert_state_dict(state)
    torch.save(dict(state_dict=converted,
                    meta=dict(source=args.src, converted_from='official_auto_avsr_v1')),
               args.dst)
    print(f'converted {len(converted)} tensors -> {args.dst}')
    print('sample keys:', list(converted.keys())[:5])


if __name__ == '__main__':
    sys.exit(main())
