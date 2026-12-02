#!/usr/bin/env python
"""label csv 体检（复现指南 §7「数据完整性 / 标签正确性」）。"""
import argparse
import os
import os.path as osp
from collections import Counter

import os.path as _osp
import sys as _sys
_sys.path.insert(0, _osp.dirname(_osp.dirname(_osp.abspath(__file__))))

import autoavsr  # noqa: F401,E402  注册所有组件
from autoavsr.tokenizer import build_tokenizer

FPS = 25.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--data-root', default='')
    parser.add_argument('--check-files', action='store_true',
                        help='逐条检查视频/音频文件是否存在（慢）')
    parser.add_argument('--tokenizer', default=None,
                        help='tokenizer 配置的 JSON，例如 \'{"type":"SentencePiece",'
                             '"model_path":"spm/unigram/unigram5000.model",'
                             '"units_path":"spm/unigram/unigram5000_units.txt"}\'')
    parser.add_argument('--sample-texts', type=int, default=0,
                        help='还原并打印前 N 条文本（需要 --tokenizer）')
    parser.add_argument('--max-token-id', type=int, default=5001)
    args = parser.parse_args()

    ann_file = args.ann_file
    if not osp.isabs(ann_file) and not osp.isfile(ann_file) and args.data_root:
        ann_file = osp.join(args.data_root, ann_file)
    tokenizer = None
    if args.tokenizer:
        import json
        raw = args.tokenizer
        if raw.lstrip().startswith('{'):
            tokenizer_cfg = json.loads(raw)
        else:  # 也接受一个 json 文件路径
            with open(raw, 'r', encoding='utf8') as handle:
                tokenizer_cfg = json.load(handle)
        tokenizer = build_tokenizer(tokenizer_cfg)

    n_segments = 0
    total_frames = 0
    max_frames = 0
    dataset_names = Counter()
    missing = 0
    bad_tokens = 0

    with open(ann_file, 'r', encoding='utf8') as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) != 4:
                raise SystemExit(f'{lineno}: 期望 4 段，实际 {len(parts)} 段')
            dataset_name, rel_path, frames, tokens = parts
            frames = int(frames)
            token_ids = [int(t) for t in tokens.split()]
            if any(t < 0 or t > args.max_token_id for t in token_ids):
                bad_tokens += 1
            if not token_ids:
                raise SystemExit(f'{lineno}: token 为空')
            dataset_names[dataset_name] += 1
            n_segments += 1
            total_frames += frames
            max_frames = max(max_frames, frames)

            if args.check_files:
                video = osp.join(args.data_root, dataset_name, rel_path)
                audio = video[:-4] + '.wav'
                if not (osp.isfile(video) and osp.isfile(audio)):
                    missing += 1
                    if missing <= 5:
                        print(f'[缺文件] {video}')

            if tokenizer is not None and args.sample_texts > 0 and lineno <= args.sample_texts:
                print(f'  {rel_path}: {tokenizer.decode(token_ids)}')

    hours = total_frames / FPS / 3600.0
    print('---------------- 统计 ----------------')
    print(f'文件: {ann_file}')
    print(f'片段数: {n_segments}')
    print(f'总时长: {hours:.2f} h（按 {FPS:g} fps、{total_frames} 帧计）')
    print(f'最长片段: {max_frames} 帧（{max_frames / FPS:.2f} s）')
    print(f'数据集: {dict(dataset_names)}')
    if args.check_files:
        print(f'缺失文件: {missing}')
    print(f'token id 越界行数: {bad_tokens}')

    if n_segments == 0:
        raise SystemExit('空 csv：预处理大概率没有真正产出片段（检查 .txt 格式）')
    if args.check_files and missing:
        raise SystemExit(f'有 {missing} 条缺文件')
    if bad_tokens:
        raise SystemExit(f'有 {bad_tokens} 行 token id 越界，检查 vocab_size 与分词')


if __name__ == '__main__':
    main()
