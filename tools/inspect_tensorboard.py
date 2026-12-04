#!/usr/bin/env python
"""不启动 TensorBoard，直接检查 events 文件里有哪些曲线（服务器上排查用）。

    python tools/inspect_tensorboard.py work_dirs/vsr_23h
    python tools/inspect_tensorboard.py work_dirs --tag loss
    python tools/inspect_tensorboard.py work_dirs --csv-out scalars.csv

输出每个 run 目录下的 tag、点数、最后一个值；`--tag` 只看匹配的曲线；
`--csv-out` 把 (run, tag, step, value) 全部导出成 CSV，便于写报告/画图。
"""
import argparse
import csv
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', help='events 所在目录（可递归，如 work_dirs）')
    parser.add_argument('--tag', default=None, help='只显示包含该子串的 tag')
    parser.add_argument('--max-tags', type=int, default=40)
    parser.add_argument('--csv-out', default=None,
                        help='把 (run, tag, step, value) 导出成 CSV')
    args = parser.parse_args()

    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator)
    except ImportError:
        raise SystemExit('需要 tensorboard：pip install tensorboard')

    dirs = set()
    for dirpath, _, filenames in os.walk(args.root):
        if any(name.startswith('events.out.tfevents') for name in filenames):
            dirs.add(dirpath)
    if not dirs:
        raise SystemExit(f'{args.root} 下没有 events 文件（确认训练配置里有 TensorboardVisBackend）')

    csv_rows = []
    for run_dir in sorted(dirs):
        accumulator = EventAccumulator(run_dir, size_guidance={'scalars': 0})
        accumulator.Reload()
        tags = sorted(accumulator.Tags().get('scalars', []))
        if args.tag:
            tags = [t for t in tags if args.tag in t]
        print(f'\n=== {run_dir} ===')
        print(f'{len(tags)} 条曲线')
        for tag in tags[:args.max_tags]:
            events = accumulator.Scalars(tag)
            if not events:
                continue
            last = events[-1]
            print(f'  {tag:<28} points={len(events):<6} '
                  f'last={last.value:.6g} (step={last.step})')
        if args.csv_out:
            run_name = os.path.relpath(run_dir, args.root)
            for tag in tags:
                for event in accumulator.Scalars(tag):
                    csv_rows.append((run_name, tag, event.step, event.value))

    if args.csv_out:
        with open(args.csv_out, 'w', newline='', encoding='utf8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['run', 'tag', 'step', 'value'])
            writer.writerows(csv_rows)
        print(f'\n已导出 {len(csv_rows)} 行 → {args.csv_out}')


if __name__ == '__main__':
    sys.exit(main())
