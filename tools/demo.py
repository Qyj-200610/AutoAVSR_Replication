#!/usr/bin/env python
"""单条片段推理（替代官方 v1.0.0 的 ``demo.py``）。

输入是**已预处理**的 96x96 嘴部片段（``.mp4`` + 同名 ``.wav``）——本仓库不做
人脸检测/对齐（那部分用官方 ``preparation/``，见复现指南 §3.2）。原始视频请先
裁嘴，或直接传官方预处理产物里的任意一条。

    python tools/demo.py configs/vsr/vsr_lrs3_23h.py \
        --checkpoint work_dirs/vsr_23h/model_avg_10.pth \
        --video /data/prep/lrs3/lrs3_video_seg16s/xxx/yyy.mp4
"""
import argparse
import os.path as osp

import torch
import os.path as _osp
import sys as _sys
_sys.path.insert(0, _osp.dirname(_osp.dirname(_osp.abspath(__file__))))

import autoavsr  # noqa: F401,E402  注册所有组件
from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.registry import MODELS

from autoavsr.utils.checkpoint import load_model_weights


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--video', default=None, help='预处理后的嘴部视频（视频/AV 模态）')
    parser.add_argument('--audio', default=None,
                        help='16 kHz wav，默认取 video 同名 .wav')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--pipeline', default='test', choices=['test', 'val'])
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    device = torch.device(args.device)

    model = MODELS.build(cfg.model)
    load_model_weights(model, args.checkpoint)
    model.to(device).eval()

    pipeline_cfg = cfg[f'{args.pipeline}_dataloader']['dataset']['pipeline']
    pipeline = Compose(pipeline_cfg)

    if args.video is None and args.audio is None:
        raise SystemExit('至少给 --video 或 --audio')
    audio_path = args.audio
    if audio_path is None and args.video is not None:
        audio_path = args.video[:-4] + '.wav'

    results = dict(
        video_path=args.video,
        audio_path=audio_path,
        token_id=[],
        input_length=0,
        key=osp.basename(args.video or args.audio))
    results = pipeline(results)

    batch = {}
    if 'video' in results:
        batch['inputs'] = results['video'].unsqueeze(0)
        batch['input_lengths'] = torch.tensor([results['video'].size(0)])
    if 'audio' in results:
        batch['audios'] = results['audio'].unsqueeze(0)
        batch['audio_lengths'] = torch.tensor([results['audio'].size(0)])
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

    with torch.no_grad():
        output = model(**batch, mode='predict', targets=None)
    print(output['pred_texts'][0])


if __name__ == '__main__':
    main()
