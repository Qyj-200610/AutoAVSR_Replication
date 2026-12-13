#!/usr/bin/env python
"""过拟合小批量自检：验证"数据 → 模型 → loss → 解码"整条链路。

用**评测 pipeline**（确定性）取 N 条训练样本，**分批**原地训练若干步，
然后分别用 attention beam / CTC 贪心解码：

- loss 迅速下降、`decoder_acc` 接近 1、解码能还原 gt → 链路正常，
  测试集 WER 高是数据量/泛化问题；
- loss 降不下去，或过拟合后解码仍是乱码/空串 → 特征/对齐/模型有 bug。

    python tools/overfit_batch.py configs/vsr/vsr_lrs3_23h.py \
        --num-samples 50 --batch-size 8 --steps 800 --lr 2e-4
"""
import argparse
import copy
import functools
import os.path as osp
import sys
import time

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch  # noqa: E402
import autoavsr  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import DATASETS, FUNCTIONS, MODELS  # noqa: E402

from autoavsr.evaluation.beam_search import greedy_ctc_decode  # noqa: E402


def build_collate(collate_cfg):
    if isinstance(collate_cfg, str):
        return FUNCTIONS.get(collate_cfg)
    cfg = dict(collate_cfg)
    fn = FUNCTIONS.get(cfg.pop('type'))
    if cfg:
        return functools.partial(fn, **cfg)
    return fn


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def topk_first_step(model, feat, mask, tokenizer, k=5):
    sos = torch.full((1, 1), model.sos, dtype=torch.long, device=feat.device)
    with torch.no_grad():
        logits = model.decoder(sos, feat[:1], mask[:1])
        probs = logits[0, -1].float().softmax(-1)
    values, indices = probs.topk(k)
    out = []
    for value, index in zip(values.tolist(), indices.tolist()):
        piece = tokenizer.token_list[index] if tokenizer is not None else str(index)
        out.append((index, piece, value))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--num-samples', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=8,
                        help='每批样本数（默认 8；50 条别再拼成一个 batch）')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--log-every', type=int, default=25)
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

    # 训练集 label + 评测 pipeline（确定性，才能直接比较解码结果）
    ds_cfg = copy.deepcopy(cfg.train_dataloader.dataset)
    ds_cfg['pipeline'] = copy.deepcopy(cfg.test_dataloader.dataset.pipeline)

    # 先检查 spm 是否在（同步代码时很容易被 rsync --delete 误删）
    tok_cfg = ds_cfg.get('tokenizer')
    if isinstance(tok_cfg, dict) and tok_cfg.get('model_path'):
        model_path = tok_cfg['model_path']
        if not osp.isfile(model_path):
            raise SystemExit(
                f'找不到 SentencePiece 模型: {model_path}\n\n'
                '服务器上的 spm/ 可能被同步工具删了，恢复：\n'
                '  mkdir -p /public2/yijun-qian/AutoAVSR_Replication/spm\n'
                '  cp -r /public2/yijun-qian/auto_avsr_official/spm/. '
                '/public2/yijun-qian/AutoAVSR_Replication/spm/\n'
                '（官方仓库不在时先 clone：cd /public2/yijun-qian && '
                'git clone --depth 1 https://github.com/mpc001/auto_avsr.git auto_avsr_official）\n'
                '以后同步代码不要用 rsync --delete，或排除 spm/ work_dirs/ data/ logs/。')

    dataset = DATASETS.build(ds_cfg)
    dataset.full_init()
    n = min(args.num_samples, len(dataset))
    samples = [dataset[i] for i in range(n)]
    collate_fn = build_collate(cfg.train_dataloader.get('collate_fn', 'pad_collate'))

    bs = max(1, args.batch_size)
    batches = [collate_fn(samples[i:i + bs]) for i in range(0, n, bs)]
    device = torch.device(args.device)

    print(f'[1/4] 样本 {n} 条 → {len(batches)} 个 batch（每批 ≤{bs}）')
    print(f'      ann_file={dataset.ann_file}')
    print(f'      targets 长度: '
          f'{[int(b["targets"].ne(-1).sum(1).max()) for b in batches]}（每批最大长度）')

    model = MODELS.build(cfg.model).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    print(f'[2/4] 过拟合 {args.steps} 步（lr={args.lr}）...')
    start = time.time()
    for step in range(1, args.steps + 1):
        batch = to_device(batches[(step - 1) % len(batches)], device)
        output = model(**batch, mode='loss')
        loss = output['loss']
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % args.log_every == 0 or step == 1:
            print(f'      step {step:>4}/{args.steps}: '
                  f'loss={output["loss"].item():8.3f} '
                  f'ctc={output["loss_ctc"].item():7.3f} '
                  f'att={output["loss_att"].item():8.3f} '
                  f'acc={output["decoder_acc"].item():.3f}', flush=True)
    print(f'      用时 {time.time() - start:.1f}s')

    print('[3/4] 解码 ...')
    model.eval()
    gts, beams, ctcs, first = [], [], [], None
    total_acc, total_n, total_loss = 0.0, 0, 0.0
    with torch.no_grad():
        for bi, batch_cpu in enumerate(batches):
            batch = to_device(batch_cpu, device)
            loss_dict = model(**batch, mode='val_loss')
            pred = model(**batch, mode='predict')
            feat, mask, ilens = model.extract_feat(batch['inputs'], batch['input_lengths'])
            ctc_logp = model.head.ctc_logits(feat).log_softmax(dim=-1)
            nb = feat.size(0)
            total_acc += float(loss_dict['decoder_acc']) * nb
            total_n += nb
            total_loss += float(loss_dict['loss']) * nb
            for i in range(nb):
                tokens = greedy_ctc_decode(
                    ctc_logp[i, :int(ilens[i].item())], blank=0)
                gts.append(pred['gt_texts'][i])
                beams.append(pred['pred_texts'][i])
                ctcs.append(model.tokenizer.decode(tokens)
                            if model.tokenizer is not None else str(tokens))
            if first is None:
                first = topk_first_step(model, feat, mask, model.tokenizer)

    print(f'      过拟合后 loss={total_loss / max(1, total_n):.3f} '
          f'acc={total_acc / max(1, total_n):.3f}')
    print('[4/4] 结果（前 10 条）')
    for i in range(min(10, n)):
        print(f'  [{i}] gt   : {gts[i]!r}')
        print(f'      beam : {beams[i]!r}')
        print(f'      ctc  : {ctcs[i]!r}')
    exact = sum(1 for g, b in zip(gts, beams) if g.strip().lower() == b.strip().lower())
    print(f'  beam == gt 完全一致: {exact}/{n}')
    print('  首步 top-5（batch0 样本 0）: ' +
          ', '.join(f'{pid}:{piece!r}({prob:.3f})' for pid, piece, prob in first))


if __name__ == '__main__':
    sys.exit(main())
