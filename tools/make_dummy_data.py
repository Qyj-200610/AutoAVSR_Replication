#!/usr/bin/env python
"""生成一个"无数据集也能跑通"的假数据目录（smoke test 用）。

产物结构与复现指南 §3.3 完全一致，只是视频用 ``.npy`` 存（不需要 ffmpeg）：
    dummy_data/
    ├── lrs3/lrs3_video_seg16s/clip_0001.npy  (uint8 [T,96,96,3])
    ├── lrs3/lrs3_video_seg16s/clip_0001.wav  (16 kHz mono PCM16, T*640 采样)
    └── labels/lrs3_{train,test}_transcript_lengths_seg16s.csv

音频是"每个 token 一个单音"的合成信号，方便小模型过拟合验证。
"""
import argparse
import os
import wave

import numpy as np

import os.path as _osp
import sys as _sys
_sys.path.insert(0, _osp.dirname(_osp.dirname(_osp.abspath(__file__))))

import autoavsr  # noqa: F401,E402  注册所有组件
from autoavsr.tokenizer import DummyTokenizer  # noqa: E402

SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 640
VIDEO_SIZE = 96


def write_wav(path: str, samples: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(path, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def synth_audio(token_ids, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    audio = np.zeros(n_samples, dtype=np.float32)
    if not token_ids:
        return audio
    # 每个 token 分配等长的一段，用不同频率的单音表示
    seg = max(1, n_samples // len(token_ids))
    t = np.arange(seg, dtype=np.float32) / SAMPLE_RATE
    for i, token in enumerate(token_ids):
        freq = 200.0 + 25.0 * (token % 40)
        start = i * seg
        end = min(n_samples, start + seg)
        tone = 0.3 * np.sin(2 * np.pi * freq * t[:end - start])
        audio[start:end] = tone
    audio += rng.normal(0, 0.01, size=n_samples).astype(np.float32)
    return audio


def make_split(out_dir: str, split: str, num: int, min_frames: int,
               max_frames: int, vocab_size: int, seed: int) -> int:
    rng = np.random.default_rng(seed)
    tokenizer = DummyTokenizer(vocab_size=vocab_size)
    vid_dir = os.path.join(out_dir, 'lrs3', 'lrs3_video_seg16s')
    os.makedirs(vid_dir, exist_ok=True)
    lines = []
    for idx in range(num):
        n_frames = int(rng.integers(min_frames, max_frames + 1))
        name = f'{split}_{idx:04d}'
        video = rng.integers(0, 256, size=(n_frames, VIDEO_SIZE, VIDEO_SIZE, 3),
                             dtype=np.uint8)
        np.save(os.path.join(vid_dir, f'{name}.npy'), video)
        n_tokens = int(rng.integers(3, 8))
        token_ids = [int(t) for t in rng.integers(1, vocab_size - 1, size=n_tokens)]
        audio = synth_audio(token_ids, n_frames * SAMPLES_PER_FRAME, rng)
        write_wav(os.path.join(vid_dir, f'{name}.wav'), audio)
        token_str = ' '.join(str(t) for t in token_ids)
        lines.append(f'lrs3,lrs3_video_seg16s/{name}.npy,{n_frames},{token_str}')
    label_path = os.path.join(
        out_dir, 'labels', f'lrs3_{"train" if split == "train" else "test"}'
                           '_transcript_lengths_seg16s.csv')
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w', encoding='utf8') as handle:
        handle.write('\n'.join(lines) + '\n')
    print(f'[{split}] {num} 条 → {label_path}')
    return num


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='dummy_data')
    parser.add_argument('--num-train', type=int, default=12)
    parser.add_argument('--num-test', type=int, default=4)
    parser.add_argument('--min-frames', type=int, default=20)
    parser.add_argument('--max-frames', type=int, default=60)
    parser.add_argument('--vocab-size', type=int, default=64,
                        help='要与 smoke 配置里的 vocab_size 一致')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    make_split(args.out_dir, 'train', args.num_train, args.min_frames,
               args.max_frames, args.vocab_size, args.seed)
    make_split(args.out_dir, 'test', args.num_test, args.min_frames,
               args.max_frames, args.vocab_size, args.seed + 1)
    print('完成。训练：')
    print('  python tools/train.py configs/_smoke_/vsr_dummy.py')


if __name__ == '__main__':
    main()
