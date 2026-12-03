#!/usr/bin/env python
"""训练前自检：读一批真实数据 → 前向 + 反向 → 打印 loss / 显存 / 速度。

不会开始训练，几十秒就能确认「路径、label、解码、模型、显存」是否都正常。

    cd /public2/yijun-qian/AutoAVSR_Replication
    python tools/check_train.py configs/vsr/vsr_lrs3_23h.py
    python tools/check_train.py configs/vsr/vsr_lrs3_23h.py --num-batches 3 --device cuda
"""
import argparse
import functools
import os.path as osp
import sys
import time

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch  # noqa: E402
import autoavsr  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import DATASETS, FUNCTIONS, MODELS  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from autoavsr.datasets.samplers import ByFrameCountBatchSampler  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--num-batches', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available()
                        else 'cpu')
    parser.add_argument('--cfg-options', nargs='+', default=None)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        overrides = {}
        for item in args.cfg_options:
            key, value = item.split('=', 1)
            overrides[key] = value
        cfg.merge_from_dict(overrides)

    print(f'[1/5] 配置: {args.config}')
    print(f'      data_root = {cfg.train_dataloader.dataset.data_root}')
    print(f'      ann_file  = {cfg.train_dataloader.dataset.ann_file}')

    print('[2/5] 构建 dataset（会读 label csv + tokenizer）...')
    dataset = DATASETS.build(cfg.train_dataloader.dataset)
    dataset.full_init()
    print(f'      {dataset}')

    batch_cfg = dict(cfg.train_dataloader.batch_sampler)
    batch_cfg.pop('type', None)
    batch_cfg['shuffle'] = False
    sampler = ByFrameCountBatchSampler(dataset=dataset, **batch_cfg)
    collate_cfg = dict(cfg.train_dataloader.collate_fn)
    collate_fn = functools.partial(FUNCTIONS.get(collate_cfg.pop('type')), **collate_cfg)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn,
                        num_workers=args.workers)
    print(f'      每个 epoch {len(sampler)} 个 batch，max_frames={batch_cfg.get("max_frames")}')

    print('[3/5] 构建模型 ...')
    model = MODELS.build(cfg.model)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    print(f'      {n_params:.1f} M 参数，device={args.device}，vocab_size={model.vocab_size}')

    print('[4/5] 读一批真实数据 + 前向反向 ...')
    iterator = iter(loader)
    for i in range(args.num_batches):
        start = time.time()
        batch = next(iterator)
        batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                 for k, v in batch.items()}
        if i == 0:
            print('      batch keys:', sorted(batch.keys()))
            if 'inputs' in batch:
                print('      inputs:', tuple(batch['inputs'].shape))
            if 'audios' in batch:
                print('      audios:', tuple(batch['audios'].shape))
            valid = batch['targets'][batch['targets'] >= 0]
            print('      targets:', tuple(batch['targets'].shape),
                  '长度:', batch['targets'].ne(-1).sum(dim=1).tolist()[:8])
            if valid.numel():
                lo, hi = int(valid.min()), int(valid.max())
                print(f'      token id 范围: [{lo}, {hi}]，vocab_size={model.vocab_size}')
                if hi >= model.vocab_size:
                    raise SystemExit(
                        f'❌ token id {hi} >= vocab_size {model.vocab_size}：'
                        'label csv 与 spm 词表不匹配（会用错词表重新生成 label，或改 config 的 vocab_size/spm）')
        output = model(**batch, mode='loss')
        output['loss'].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize() if args.device.startswith('cuda') else None
        cost = time.time() - start
        msg = (f'      batch {i + 1}/{args.num_batches}: '
               f'loss={output["loss"].item():.4f} '
               f'ctc={output["loss_ctc"].item():.4f} '
               f'att={output["loss_att"].item():.4f} '
               f'acc={output["decoder_acc"].item():.3f} '
               f'grad_norm={grad_norm:.2f} {cost:.2f}s')
        print(msg)

    print('[5/5] 结果')
    if args.device.startswith('cuda'):
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f'      峰值显存: {peak:.1f} GB / '
              f'{torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB')
        if peak > 22:
            print('      ⚠️ 接近 24 GB 上限，建议降低 train_dataloader.batch_sampler.max_frames')
    print('      ✅ 数据 / 模型 / loss / 显存 都正常，可以开始训练')


if __name__ == '__main__':
    sys.exit(main())
