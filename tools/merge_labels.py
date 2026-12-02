#!/usr/bin/env python
"""合并分片 label（对应官方 ``preparation/merge.py``）。

官方脚本有 ``assert groups > 1``：``--groups 1`` 时预处理已经直接写出最终
csv，不需要也不应该再 merge（复现指南 §3.2 坑 2）。
"""
import argparse
import os
import os.path as osp

FPS = 25.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root-dir', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--subset', required=True)
    parser.add_argument('--seg-duration', type=int, default=16)
    parser.add_argument('--groups', type=int, required=True)
    parser.add_argument('--label-dir', default='labels')
    args = parser.parse_args()

    if args.groups <= 1:
        raise SystemExit(
            '--groups 1 时不需要 merge：预处理已经写出了最终 csv。'
            '（官方 merge.py 里也是 assert groups > 1）')

    label_dir = osp.join(args.root_dir, args.label_dir)
    template = osp.join(
        label_dir,
        f'{args.dataset}_{args.subset}_transcript_lengths_seg{args.seg_duration}s'
        f'.{args.groups}')
    lines = []
    for job_index in range(args.groups):
        shard = f'{template}.{job_index}.csv'
        if not osp.isfile(shard):
            raise SystemExit(f'缺少分片: {shard}')
        with open(shard, 'r', encoding='utf8') as handle:
            lines.extend(handle.read().splitlines())

    dst = osp.join(
        label_dir,
        f'{args.dataset}_{args.subset}_transcript_lengths_seg{args.seg_duration}s.csv')
    with open(dst, 'w', encoding='utf8') as handle:
        handle.write('\n'.join(lines))

    total_frames = sum(int(line.split(',')[2]) for line in lines)
    print(f'{dst}: {len(lines)} 段, {total_frames / FPS / 3600.0:.2f} h')

    for job_index in range(args.groups):
        shard = f'{template}.{job_index}.csv'
        if osp.isfile(shard):
            os.remove(shard)
    print('已删除分片文件')


if __name__ == '__main__':
    main()
