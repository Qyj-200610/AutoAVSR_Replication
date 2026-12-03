#!/usr/bin/env python
"""按帧数过滤 label，做 23 h 子集（对应官方 ``preparation/limit_length.py``）。

官方脚本在**当前目录**下找 ``{dataset}_train_transcript_lengths_seg{seg}s.csv``，
这里加了 ``--labels-dir``，行为一致：
``--max-length 100`` = 4 s @25 fps = 官方 23 h 子集的"≤4 秒语句"。
"""
import argparse
import os
import os.path as osp

FPS = 25.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels-dir', default='.', help='label csv 所在目录')
    parser.add_argument('--dataset', default='lrs3')
    parser.add_argument('--subset', default='train')
    parser.add_argument('--seg-duration', type=int, default=16)
    parser.add_argument('--max-length', type=int, default=100,
                        help='最大帧数，100 帧 = 4 s @25 fps')
    parser.add_argument('--out-csv', default=None,
                        help='输出文件（默认写到 labels-dir 下；数据集只读时指定可写目录）')
    args = parser.parse_args()

    src = osp.join(args.labels_dir,
                   f'{args.dataset}_{args.subset}_transcript_lengths_seg{args.seg_duration}s.csv')
    dst = args.out_csv or osp.join(
        args.labels_dir,
        f'{args.dataset}_{args.subset}_transcript_lengths_seg{args.seg_duration}s'
        f'_0to{args.max_length}.csv')
    os.makedirs(osp.dirname(osp.abspath(dst)), exist_ok=True)
    if not osp.isfile(src):
        raise SystemExit(f'找不到 {src}')

    kept, dropped, kept_frames = 0, 0, 0
    with open(src, 'r', encoding='utf8') as fin, open(dst, 'w', encoding='utf8') as fout:
        for line in fin:
            line = line.rstrip('\n')
            if not line:
                continue
            frames = int(line.split(',')[2])
            if frames <= args.max_length:
                fout.write(line + '\n')
                kept += 1
                kept_frames += frames
            else:
                dropped += 1
    print(f'{src} -> {dst}')
    print(f'保留 {kept} 段 / {kept_frames / FPS / 3600.0:.2f} h，丢弃 {dropped} 段')


if __name__ == '__main__':
    main()
