#!/usr/bin/env python
"""把「5 列」label（带转写文本）转成本仓库的 4 列格式：token id 用官方 spm 重新编码。

输入格式（逗号分隔，最后一列是文本，文本里可能有逗号，所以按 maxsplit=4 切）::

    lrs3,lrs3_video_seg16s/pretrain/x/00001_00.mp4,249,2743 2401 ...,one day a young boy ...

常见来源：`*_LLM_lowercase*.csv`（ids 是另一套 5048 词表，不能用）。

输出：`<repo>/data/labels/<name>_spm5000.csv`，4 列（id 全部落在官方 5002 词表内）。

例：
    # 训练集：顺带筛 23 h（<=100 帧）
    python tools/convert_text_labels.py \
        --src data/labels/lrs3_train_transcript_lengths_seg16s_LLM_lowercase_25.csv \
        --max-frames 100

    # 测试集：seg24 的路径改写成 seg16（test 片段本身不切分，内容一致）
    python tools/convert_text_labels.py \
        --src data/labels/lrs3_test_transcript_lengths_seg24s_LLM_lowercase.csv \
        --force-seg16s
"""
import argparse
import os
import os.path as osp
import re
import sys

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from autoavsr.tokenizer import build_tokenizer  # noqa: E402

FPS = 25.0


def output_path(src: str, out_dir: str, out_csv: str, max_frames: int,
                force_seg16s: bool, keep_ids: bool = False) -> str:
    if out_csv:
        return out_csv
    stem = osp.basename(src)[:-4]
    stem = re.sub(r'_LLM_lowercase.*$', '', stem)   # 去掉来源标记
    if force_seg16s:
        stem = stem.replace('seg24s', 'seg16s')
    if max_frames and f'_0to{max_frames}' not in stem:
        stem += f'_0to{max_frames}'
    suffix = '' if keep_ids else '_spm5000'
    return osp.join(out_dir, f'{stem}{suffix}.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='5 列 label 文件')
    parser.add_argument('--out-dir', default=osp.join(REPO_ROOT, 'data', 'labels'))
    parser.add_argument('--out-csv', default=None)
    parser.add_argument('--tokenizer', default=None,
                        help='tokenizer 配置 JSON；默认 <repo>/spm/unigram')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='只保留帧数 <= N（100 帧 = 4 s，用于 23 h 子集）')
    parser.add_argument('--force-seg16s', action='store_true',
                        help='把 rel_path 里的 lrs3_video_seg24s 改成 lrs3_video_seg16s')
    parser.add_argument('--no-uppercase', action='store_true',
                        help='默认把文本转大写（LRS3 转写/官方 spm 是大写）')
    parser.add_argument('--limit', type=int, default=0, help='只处理前 N 条（调试）')
    parser.add_argument('--keep-ids', action='store_true',
                        help='不重新编码，直接保留第 4 列 id（当 id 已经与 spm 兼容时用）')
    args = parser.parse_args()

    tokenizer = None
    if not args.keep_ids:
        tokenizer_cfg = args.tokenizer
        if tokenizer_cfg is None:
            spm_dir = osp.join(REPO_ROOT, 'spm', 'unigram')
            tokenizer_cfg = dict(
                type='SentencePiece',
                model_path=osp.join(spm_dir, 'unigram5000.model'),
                units_path=osp.join(spm_dir, 'unigram5000_units.txt'))
        import json
        tokenizer = build_tokenizer(json.loads(tokenizer_cfg) if isinstance(
            tokenizer_cfg, str) else tokenizer_cfg)

    out_csv = output_path(args.src, args.out_dir, args.out_csv,
                          args.max_frames, args.force_seg16s, args.keep_ids)
    os.makedirs(osp.dirname(osp.abspath(out_csv)), exist_ok=True)

    print(f'src  : {args.src}')
    print(f'out  : {out_csv}')
    if tokenizer is not None:
        print(f'vocab: {tokenizer.vocab_size}')
    if args.max_frames:
        print(f'过滤 : 只保留 <= {args.max_frames} 帧')

    kept = skipped_frames = bad_line = 0
    total_frames = 0
    max_id = -1
    unk = 0
    total_tokens = 0
    with open(args.src, encoding='utf8') as fin, \
            open(out_csv, 'w', encoding='utf8') as fout:
        for lineno, line in enumerate(fin, 1):
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split(',', 4)
            if len(parts) < 5:
                bad_line += 1
                continue
            dataset, rel_path, frames, _old_ids, text = parts
            frames_int = int(frames)
            if args.max_frames and frames_int > args.max_frames:
                skipped_frames += 1
                continue
            if args.force_seg16s:
                rel_path = rel_path.replace('lrs3_video_seg24s', 'lrs3_video_seg16s')
            if args.keep_ids:
                token_ids = [int(x) for x in _old_ids.split()]
            else:
                if not args.no_uppercase:
                    text = text.upper()
                token_ids = tokenizer.encode(text)
            if not token_ids:
                bad_line += 1
                continue
            max_id = max(max_id, max(token_ids))
            total_tokens += len(token_ids)
            if tokenizer is not None and tokenizer.unk_id is not None:
                unk += sum(1 for t in token_ids if t == tokenizer.unk_id)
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
        print(f'按帧数过滤掉 {skipped_frames} 条；坏行 {bad_line}')
    print(f'token id 最大值: {max_id}'
          + (f'（vocab_size={tokenizer.vocab_size}）' if tokenizer is not None else '（keep-ids 模式）'))
    if unk and total_tokens:
        print(f'<unk> 占比: {100.0 * unk / total_tokens:.2f}%'
              + ('  ⚠️ 偏高：检查大小写/文本是否与 spm 训练语料一致' if unk / total_tokens > 0.02 else ''))
    if tokenizer is not None and max_id >= tokenizer.vocab_size:
        print('⚠️ 仍有越界 id，检查 spm 词表')


if __name__ == '__main__':
    sys.exit(main())
