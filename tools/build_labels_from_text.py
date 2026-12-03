#!/usr/bin/env python
"""用 text 文件和指定 SentencePiece 词表重建 label csv（只换 token id，不动帧数）。

用途：拿到的预处理数据里 label 是用**另一套 SPM** 生成的（token id 超出模型词表，
训练时报 `token id >= vocab_size` / `device-side assert`），但 `lrs3_text_seg16s/`
里的转写文本在 —— 用本仓库的 `spm/unigram` 重新编码即可。

数据集只读也没关系：输出写到可写目录（默认 `<repo>/data/labels`），
训练时把 `ann_file` 指成绝对路径（视频仍从 `--data-root` 读）。

例（只读数据集 + 写到仓库，并筛出 23 h 子集）：

    python tools/build_labels_from_text.py \
        --data-root /public/dataset/LRS3_preprocessed \
        --src-csv /public/dataset/LRS3_preprocessed/labels/lrs3_train_transcript_lengths_seg16s.csv \
        --max-frames 100 --out-dir /public2/yijun-qian/AutoAVSR_Replication/data/labels

    # 测试集（WER 参考文本也要同一套词表）
    python tools/build_labels_from_text.py \
        --data-root /public/dataset/LRS3_preprocessed \
        --src-csv /public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv \
        --out-dir /public2/yijun-qian/AutoAVSR_Replication/data/labels
"""
import argparse
import json
import os.path as osp
import sys

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from autoavsr.tokenizer import build_tokenizer  # noqa: E402

FPS = 25.0
DEFAULT_SPM_DIR = osp.join(REPO_ROOT, 'spm', 'unigram')


def output_name(src_csv: str, out_dir: str, max_frames: int) -> str:
    name = osp.basename(src_csv)
    if max_frames and f'_0to{max_frames}' not in name:
        name = name[:-4] + f'_0to{max_frames}' + '.csv'
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src-csv', required=True)
    parser.add_argument('--data-root', required=True,
                        help='预处理根目录（其下有 lrs3/lrs3_video_seg16s 与 lrs3/lrs3_text_seg16s）')
    parser.add_argument('--text-subdir', default='lrs3/lrs3_text_seg16s')
    parser.add_argument('--tokenizer', default=None,
                        help='tokenizer 配置 JSON；默认用 <repo>/spm/unigram')
    parser.add_argument('--out-dir', default=osp.join(REPO_ROOT, 'data', 'labels'),
                        help='输出目录（数据集只读时写这里）')
    parser.add_argument('--out-csv', default=None, help='直接指定输出文件（优先于 --out-dir）')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='只保留帧数 <= N 的片段（4 s = 100 帧，用于 23 h 子集）')
    parser.add_argument('--limit', type=int, default=0, help='只处理前 N 行（调试）')
    args = parser.parse_args()

    tokenizer_cfg = args.tokenizer
    if tokenizer_cfg is None:
        tokenizer_cfg = dict(
            type='SentencePiece',
            model_path=osp.join(DEFAULT_SPM_DIR, 'unigram5000.model'),
            units_path=osp.join(DEFAULT_SPM_DIR, 'unigram5000_units.txt'))
    elif isinstance(tokenizer_cfg, str):
        tokenizer_cfg = json.loads(tokenizer_cfg)
    tokenizer = build_tokenizer(tokenizer_cfg)

    out_csv = args.out_csv or osp.join(
        args.out_dir, output_name(args.src_csv, args.out_dir, args.max_frames))
    out_dir = osp.dirname(osp.abspath(out_csv))
    import os
    os.makedirs(out_dir, exist_ok=True)

    print(f'src      : {args.src_csv}')
    print(f'data_root: {args.data_root}')
    print(f'out      : {out_csv}')
    print(f'vocab    : {tokenizer.vocab_size}')
    if args.max_frames:
        print(f'过滤     : 只保留 <= {args.max_frames} 帧')

    kept = skipped_frames = missing_text = empty_text = 0
    total_frames = 0
    max_id = -1
    with open(args.src_csv, 'r', encoding='utf8') as fin, \
            open(out_csv, 'w', encoding='utf8') as fout:
        for lineno, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) != 4:
                raise SystemExit(f'{args.src_csv}:{lineno} 不是 4 段')
            dataset, rel_path, frames, _ = parts
            frames_int = int(frames)
            if args.max_frames and frames_int > args.max_frames:
                skipped_frames += 1
                continue
            # lrs3_video_seg16s/pretrain/x/00002_00.mp4
            #   → <data_root>/lrs3/lrs3_text_seg16s/pretrain/x/00002_00.txt
            text_rel = rel_path.replace('lrs3_video_seg16s', args.text_subdir)
            text_path = osp.join(args.data_root, text_rel[:-4] + '.txt')
            if not osp.isfile(text_path):
                missing_text += 1
                continue
            with open(text_path, 'r', encoding='utf8') as handle:
                content = handle.read().strip()
            if not content:
                empty_text += 1
                continue
            token_ids = tokenizer.encode(content)
            if not token_ids:
                empty_text += 1
                continue
            max_id = max(max_id, max(token_ids))
            fout.write(f'{dataset},{rel_path},{frames},' +
                       ' '.join(str(t) for t in token_ids) + '\n')
            kept += 1
            total_frames += frames_int
            if args.limit and kept >= args.limit:
                break
            if kept % 10000 == 0:
                print(f'  已处理 {kept} 条...', flush=True)

    print('---------------- 结果 ----------------')
    print(f'写入 {kept} 条 → {out_csv}')
    print(f'总时长 {total_frames / FPS / 3600.0:.2f} h')
    if args.max_frames:
        print(f'按帧数过滤掉: {skipped_frames} 条')
    print(f'缺 text 文件: {missing_text}；空 text/编码为空: {empty_text}')
    print(f'token id 最大值: {max_id}（vocab_size={tokenizer.vocab_size}）')
    if max_id >= tokenizer.vocab_size:
        print('⚠️ 仍有越界 id，检查 tokenizer 的 units 文件')
    if missing_text:
        print('⚠️ 有缺 text 的片段：它们的 video 还在但不会进训练，先确认 text 目录结构')

    test_csv = osp.join(out_dir, 'lrs3_test_transcript_lengths_seg16s.csv')
    print('\n训练时把 ann_file 指到绝对路径（数据集只读也不影响）：')
    print(f'  python tools/train.py configs/vsr/vsr_lrs3_23h.py \\\n'
          f'      --cfg-options train_dataloader.dataset.ann_file={osp.abspath(out_csv)}'
          + (f' \\\n                    val_dataloader.dataset.ann_file={test_csv}'
             f' \\\n                    test_dataloader.dataset.ann_file={test_csv}'
             if osp.isfile(test_csv) else ''))


if __name__ == '__main__':
    sys.exit(main())
