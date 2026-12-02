#!/usr/bin/env python
"""按原始视频时长筛片段并做硬链接镜像（复现指南 §3.4）。

只预处理 ≤4 s 的片段就能得到官方 23 h 子集，不必先预处理 438 h。

    python tools/filter_by_duration.py \
        --src /data/raw/LRS3 --dst /data/raw23 \
        --max-sec 4.0 --max-hours 23 --workers 16

之后用 ``--data-dir /data/raw23`` 跑预处理即可（目录名 pretrain/trainval 保留）。
"""
import argparse
import concurrent.futures as futures
import os
import os.path as osp
import shutil
import subprocess
import sys


def ffprobe_duration(path: str) -> float:
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
           '-of', 'csv=p=0', path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return -1.0
    try:
        return float(result.stdout.strip())
    except ValueError:
        return -1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='原始 LRS3 根目录')
    parser.add_argument('--dst', required=True, help='镜像输出根目录')
    parser.add_argument('--subsets', nargs='+', default=['pretrain', 'trainval'])
    parser.add_argument('--max-sec', type=float, default=4.0)
    parser.add_argument('--max-hours', type=float, default=None,
                        help='达到该小时数就停（例如 23）')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--copy', action='store_true',
                        help='跨文件系统/不允许硬链接时改为复制')
    args = parser.parse_args()

    if shutil.which('ffprobe') is None:
        raise SystemExit('找不到 ffprobe：请先安装 ffmpeg（或从镜像里已预处理的数据）')

    files = []
    for subset in args.subsets:
        root = osp.join(args.src, subset)
        if not osp.isdir(root):
            print(f'[跳过] 不存在: {root}')
            continue
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                if name.endswith('.mp4'):
                    files.append(osp.join(dirpath, name))
    print(f'扫描到 {len(files)} 个 mp4，开始 ffprobe ...')

    selected = []
    total_seconds = 0.0
    stop = False

    def handle(path: str):
        return path, ffprobe_duration(path)

    with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path, duration in pool.map(handle, files):
            if stop:
                break
            if duration < 0 or duration > args.max_sec:
                continue
            rel = osp.relpath(path, args.src)
            dst_video = osp.join(args.dst, rel)
            dst_text = dst_video[:-4] + '.txt'
            os.makedirs(osp.dirname(dst_video), exist_ok=True)
            try:
                if args.copy:
                    raise OSError
                os.link(path, dst_video)
            except OSError:
                shutil.copy2(path, dst_video)
            if osp.isfile(path[:-4] + '.txt') and not osp.isfile(dst_text):
                try:
                    if args.copy:
                        raise OSError
                    os.link(path[:-4] + '.txt', dst_text)
                except OSError:
                    shutil.copy2(path[:-4] + '.txt', dst_text)
            selected.append(path)
            total_seconds += duration
            if args.max_hours is not None and total_seconds / 3600.0 >= args.max_hours:
                stop = True
            if len(selected) % 1000 == 0:
                print(f'  已选 {len(selected)} 段, {total_seconds / 3600.0:.2f} h',
                      flush=True)

    print('---------------- 结果 ----------------')
    print(f'选中 {len(selected)} 段（≤{args.max_sec} s），合计 {total_seconds / 3600.0:.2f} h')
    print(f'镜像目录: {args.dst}')
    print('下一步（用 v1.0.0 的预处理脚本，见复现指南 §3.2）：')
    print(f'  python preprocess_lrs2lrs3.py --data-dir {args.dst} '
          f'--landmarks-dir <landmarks> --detector retinaface '
          f'--root-dir <prep> --dataset lrs3 --subset train '
          f'--seg-duration 16 --groups 4 --job-index 0..3')
    if stop:
        print(f'注意：因 --max-hours={args.max_hours} 提前停止，未遍历的片段没计入。',
              file=sys.stderr)


if __name__ == '__main__':
    main()
