#!/usr/bin/env python
"""检查模型是否真的"用上了视频/音频"：对比正常输入 vs 打乱 vs 全零。

在验证集上跑同样一批样本，只改模型输入：
- normal   : 原始视频
- shuffled : 把 batch 内的视频随机打乱（标签不变）
- zeros    : 视频全置 0

如果 shuffled / zeros 的 acc 与 normal 几乎一样 → 模型基本没用视频，
测出来的是"语言模型"水平；如果 normal 明显更高 → 视频是有效的。

    python tools/check_memory.py configs/vsr/vsr_lrs3_23h.py \
        --checkpoint work_dirs/vsr_lrs3_23h_fix/best_val_loss_epoch_11.pth \
        --num-batches 8
"""
import argparse
import functools
import os.path as osp
import time
import sys
import tempfile

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch  # noqa: E402
import autoavsr  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import DATASETS, FUNCTIONS, MODELS  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from autoavsr.datasets.samplers import ByFrameCountBatchSampler  # noqa: E402
from autoavsr.utils.checkpoint import (  # noqa: E402
    enable_legacy_torch_load, load_model_weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--num-batches', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0,
                        help='只取 label 前 N 行（数据集大时避免几万次 isfile 检查）')
    parser.add_argument('--from-train', action='store_true',
                        help='用训练集样本（eval pipeline）而不是测试集')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available()
                        else 'cpu')
    args = parser.parse_args()

    enable_legacy_torch_load()
    cfg = Config.fromfile(args.config)

    if args.from_train:
        ds_cfg = dict(cfg.train_dataloader.dataset)
        ds_cfg['pipeline'] = cfg.test_dataloader.dataset.pipeline
    else:
        ds_cfg = dict(cfg.test_dataloader.dataset)

    # 数据集大时：AVSRDataset.load_data_list 会对每行做 os.path.isfile，
    # 4 万行就是 4 万次 stat（网络盘上极慢）。--limit 只保留前 N 行。
    if args.limit:
        ann = ds_cfg['ann_file']
        if not osp.isabs(ann):
            ann = osp.join(ds_cfg['data_root'], ann)
        prefix = []
        with open(ann, encoding='utf8') as handle:
            for line in handle:
                if line.strip():
                    prefix.append(line if line.endswith('\n') else line + '\n')
                if len(prefix) >= args.limit:
                    break
        limited = osp.join(tempfile.gettempdir(),
                           f'autoavsr_limit_{args.limit}.csv')
        with open(limited, 'w', encoding='utf8') as handle:
            handle.writelines(prefix)
        ds_cfg['ann_file'] = limited
        print(f'[limit] 只用前 {len(prefix)} 行: {limited}')

    print('[1/3] 构建 dataset（读 label + 检查文件）...', flush=True)
    t0 = time.time()
    dataset = DATASETS.build(ds_cfg)
    dataset.full_init()
    print(f'[1/3] dataset ready: {len(dataset)} 条，用时 {time.time() - t0:.1f}s', flush=True)
    first = dataset[0]
    video = first.get('video')
    if torch.is_tensor(video):
        print(f"[data] video_path = {first.get('video_path')}")
        print(f"[data] video shape={tuple(video.shape)} dtype={video.dtype} "
              f"min={video.min().item():+.3f} max={video.max().item():+.3f} "
              f"mean={video.mean().item():+.3f} std={video.std().item():.4f}")
    sampler_cfg = dict(cfg.test_dataloader.get('batch_sampler')
                       or dict(max_frames=2000, shuffle=False))
    sampler_cfg.pop('type', None)
    sampler_cfg.setdefault('shuffle', False)
    sampler = ByFrameCountBatchSampler(dataset=dataset, **sampler_cfg)
    collate_cfg = cfg.test_dataloader.get('collate_fn') or 'pad_collate'
    if isinstance(collate_cfg, str):
        collate_fn = FUNCTIONS.get(collate_cfg)
    else:
        collate_cfg = dict(collate_cfg)
        collate_fn = functools.partial(
            FUNCTIONS.get(collate_cfg.pop('type')), **collate_cfg)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn,
                        num_workers=args.workers)

    model = MODELS.build(cfg.model).to(args.device).eval()
    if args.checkpoint:
        missing, unexpected = load_model_weights(model, args.checkpoint)
        print(f'[ckpt] {args.checkpoint}  missing={len(missing)} unexpected={len(unexpected)}')
    else:
        print('[warn] 没给 --checkpoint，用的是随机初始化权重（只验证脚本能跑）')

    # 探针：前端到底有没有输出（与输入无关的常数 = 前端死了）
    if model.modality in ('video', 'audiovisual'):
        try:
            with torch.no_grad():
                xb = torch.randn(2, 8, 1, 88, 88, device=args.device)
                back = model.visual_backbone(xb)
                proj = model.visual_projector(back)
                mask_b = torch.ones(2, 8, dtype=torch.bool, device=args.device)
                enc = model.visual_encoder(proj, mask_b)
            frontend = model.visual_backbone.frontend3D
            conv, bn = frontend[0], frontend[1]
            print(f'[probe] backbone out: mean={back.mean().item():+.5f} '
                  f'std={back.std().item():.6f}')
            print(f'[probe] projector out std={proj.std().item():.6f}  '
                  f'encoder out std={enc.std().item():.6f}')
            print(f'[probe] conv3d |w|mean={conv.weight.abs().mean().item():.3e}  '
                  f'bn3d weight mean={bn.weight.mean().item():.4f} '
                  f'running_var mean={bn.running_var.mean().item():.3e}')
            first_bn = model.visual_backbone.trunk.layer1[0].bn1
            print(f'[probe] resnet bn1 running_var mean='
                  f'{first_bn.running_var.mean().item():.3e} '
                  f'weight mean={first_bn.weight.mean().item():.4f}')
        except Exception as exc:
            print(f'[probe] 失败: {exc}')

    key = 'inputs' if model.modality in ('video', 'audiovisual') else 'audios'
    totals = {'normal': [0.0, 0.0, 0], 'shuffled': [0.0, 0.0, 0],
              'zeros': [0.0, 0.0, 0], 'random': [0.0, 0.0, 0]}

    print(f"[eval] {'train' if args.from_train else 'test'} 集，"
          f'{args.num_batches} 个 batch，输入 key = {key}')
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.num_batches:
                break
            batch = {k: (v.to(args.device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            n = int(batch[key].size(0))
            if i == 0:
                x0 = batch[key]
                per_sample_std = x0.flatten(1).std(dim=1)
                print(f'  [debug] inputs shape={tuple(x0.shape)} '
                      f'min={x0.min().item():+.3f} max={x0.max().item():+.3f} '
                      f'mean={x0.mean().item():+.3f} std={x0.std().item():.4f}')
                print(f'  [debug] 每个样本内部 std（前 4 个）: '
                      f'{[round(v, 4) for v in per_sample_std[:4].tolist()]}')

            def run(x):
                out = model(**{**batch, key: x}, mode='val_loss')
                feat, _, _ = model.extract_feat(x, batch['input_lengths'])
                return (float(out['decoder_acc'].item()), float(out['loss'].item()),
                        feat)

            normal = run(batch[key])
            perm = torch.randperm(n, device=batch[key].device)
            shuffled = run(batch[key][perm])
            zeros = run(torch.zeros_like(batch[key]))
            random = run(torch.randn_like(batch[key]))

            for name, res in [('normal', normal), ('shuffled', shuffled),
                              ('zeros', zeros), ('random', random)]:
                totals[name][0] += res[0] * n
                totals[name][1] += res[1] * n
                totals[name][2] += n
            rel = ((normal[2] - zeros[2]).norm() / normal[2].norm().clamp_min(1e-8)).item()
            print(f'  batch {i + 1}: normal loss={normal[1]:.6f} acc={normal[0]:.5f} | '
                  f'shuffled loss={shuffled[1]:.6f} acc={shuffled[0]:.5f} | '
                  f'zeros loss={zeros[1]:.6f} acc={zeros[0]:.5f} | '
                  f'random loss={random[1]:.6f} acc={random[0]:.5f}')
            print(f'            feat(normal) vs feat(zeros) 相对差 = {rel:.4%}')
            if i == 0:
                # 逐级对比：backbone → projector → encoder
                with torch.no_grad():
                    x_n = batch[key]
                    x_z = torch.zeros_like(x_n)
                    b_n = model.visual_backbone(x_n)
                    b_z = model.visual_backbone(x_z)
                    p_n = model.visual_projector(b_n)
                    p_z = model.visual_projector(b_z)
                    ilens = batch['input_lengths']
                    enc_n, mask_n, lens_n = model._encode(
                        model.visual_backbone, model.visual_projector,
                        model.visual_encoder, x_n, ilens)
                    enc_z, _, _ = model._encode(
                        model.visual_backbone, model.visual_projector,
                        model.visual_encoder, x_z, ilens)
                def rdiff(a, b):
                    return ((a - b).norm() / a.norm().clamp_min(1e-8)).item()
                print(f'  [stage] backbone  std={b_n.std().item():.6f} '
                      f'rel_diff(normal vs zeros)={rdiff(b_n, b_z):.6%}')
                print(f'  [stage] projector std={p_n.std().item():.6f} '
                      f'rel_diff={rdiff(p_n, p_z):.6%}')
                print(f'  [stage] encoder   std={enc_n.std().item():.6f} '
                      f'rel_diff={rdiff(enc_n, enc_z):.6%}')
                print(f'  [stage] mask 每样本有效帧数={mask_n.sum(dim=1)[:8].tolist()} '
                      f'ilens={lens_n[:8].tolist()}')

                # 逐层：从 projector 输出开始，每层之后对比 normal / zeros
                with torch.no_grad():
                    pos_enc = model.visual_encoder.pos_enc
                    xn, pos = pos_enc(p_n)
                    xz, _ = pos_enc(p_z)
                    print(f'  [layer] after pos_enc rel_diff={rdiff(xn, xz):.6%} '
                          f'std={xn.std().item():.6f}')
                    mm = mask_n[:, None, None, :]
                    n_layers = len(model.visual_encoder.encoders)
                    for li, layer in enumerate(model.visual_encoder.encoders):
                        xn = layer(xn, mm, pos)
                        xz = layer(xz, mm, pos)
                        att = layer.self_attn
                        print(f'  [layer] L{li:02d} rel_diff={rdiff(xn, xz):9.4%} '
                              f'std={xn.std().item():.4f} '
                              f'|bias_u|={att.pos_bias_u.abs().mean().item():.4f} '
                              f'|bias_v|={att.pos_bias_v.abs().mean().item():.4f} '
                              f'|q_w|={att.linear_q.weight.abs().mean().item():.4f} '
                              f'|k_w|={att.linear_k.weight.abs().mean().item():.4f} '
                              f'|v_w|={att.linear_v.weight.abs().mean().item():.4f}')
                    print(f'  [layer] after_norm rel_diff='
                          f'{rdiff(model.visual_encoder.after_norm(xn), model.visual_encoder.after_norm(xz)):.6%}')

                # 1-D 参数（LayerNorm/BN 的 weight/bias）均值，看有没有被衰减没
                one_d = [(n, round(p.abs().mean().item(), 6))
                         for n, p in model.visual_encoder.named_parameters()
                         if p.dim() == 1 and n.endswith('weight')]
                print(f'  [layer] encoder 1-D weights (前 8): {one_d[:8]}')
                print(f'  [layer] encoder after_norm.weight mean='
                      f'{model.visual_encoder.after_norm.weight.abs().mean().item():.6f}')

    print('\n=== 汇总 ===')
    for name in ('normal', 'shuffled', 'zeros', 'random'):
        acc_sum, loss_sum, count = totals[name]
        print(f'  {name:<9} acc={acc_sum / max(1, count):.5f}  '
              f'loss={loss_sum / max(1, count):.4f}')
    normal_loss = totals['normal'][1] / max(1, totals['normal'][2])
    zeros_loss = totals['zeros'][1] / max(1, totals['zeros'][2])
    normal_acc = totals['normal'][0] / max(1, totals['normal'][2])
    zeros_acc = totals['zeros'][0] / max(1, totals['zeros'][2])
    print(f'\n  normal - zeros: acc {normal_acc - zeros_acc:+.5f}, '
          f'loss {normal_loss - zeros_loss:+.5f}')
    if normal_acc - zeros_acc < 0.02:
        print('  ⚠️ 输入几乎没用上：模型在当语言模型跑，需要查前端/特征/训练数据量')
    else:
        print('  ✅ 输入有明显贡献（视频/音频有效）')


if __name__ == '__main__':
    sys.exit(main())
