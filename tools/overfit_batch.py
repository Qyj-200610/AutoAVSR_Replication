#!/usr/bin/env python
"""过拟合小批量自检：验证"数据 → 模型 → loss → 解码"整条链路。

用**评测 pipeline**（确定性，不做随机裁剪/加噪）取 N 条训练样本，
原地训练若干步，然后分别用 attention beam / CTC 贪心解码：

- loss 迅速下降、`decoder_acc` 接近 1、解码能还原 gt → 链路正常，
  测试集 WER 高是数据量/泛化问题（该上 438 h 或早停）；
- loss 降不下去，或过拟合后解码仍是乱码/空串 → 特征/对齐/模型有 bug。

    cd /public2/yijun-qian/AutoAVSR_Replication
    python tools/overfit_batch.py configs/vsr/vsr_lrs3_23h.py \
        --num-samples 4 --steps 300 --lr 1e-3
"""
import argparse
import copy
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
        import functools
        return functools.partial(fn, **cfg)
    return fn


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
    batch = collate_fn(samples)
    device = torch.device(args.device)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

    print(f'[1/4] 样本 {n} 条，ann_file={dataset.ann_file}')
    print(f'      targets 长度: {batch["targets"].ne(-1).sum(dim=1).tolist()}')

    model = MODELS.build(cfg.model).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f'[2/4] 过拟合 {args.steps} 步（lr={args.lr}）...')
    start = time.time()
    for step in range(1, args.steps + 1):
        output = model(**batch, mode='loss')
        loss = output['loss']
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % args.log_every == 0 or step == 1:
            print(f'      step {step:>4}/{args.steps}: '
                  f'loss={output["loss"].item():8.3f} '
                  f'ctc={output["loss_ctc"].item():6.3f} '
                  f'att={output["loss_att"].item():8.3f} '
                  f'acc={output["decoder_acc"].item():.3f}')
    print(f'      用时 {time.time() - start:.1f}s')

    print('[3/4] 解码 ...')
    model.eval()
    with torch.no_grad():
        loss_dict = model(**batch, mode='val_loss')
        pred = model(**batch, mode='predict')
        feat, mask, ilens = model.extract_feat(batch['inputs'], batch['input_lengths'])
        ctc_logp = model.head.ctc_logits(feat).log_softmax(dim=-1)
        ctc_texts = []
        for i in range(feat.size(0)):
            tokens = greedy_ctc_decode(ctc_logp[i, :int(ilens[i].item())], blank=0)
            ctc_texts.append(model.tokenizer.decode(tokens)
                             if model.tokenizer is not None else str(tokens))
        first = topk_first_step(model, feat, mask, model.tokenizer)

    print(f'      过拟合后 loss={loss_dict["loss"].item():.3f} '
          f'acc={loss_dict["decoder_acc"].item():.3f}')
    print('[4/4] 结果')
    for i in range(n):
        print(f'  [{i}] gt   : {pred["gt_texts"][i]!r}')
        print(f'      beam : {pred["pred_texts"][i]!r}')
        print(f'      ctc  : {ctc_texts[i]!r}')
        first_i = topk_first_step(model, feat[i:i + 1], mask[i:i + 1],
                                  model.tokenizer)
        print('      首步 top-5: ' +
              ', '.join(f'{pid}:{piece!r}({prob:.3f})'
                        for pid, piece, prob in first_i))
    print('  首步 top-5（样本 0，sos → ?）: ' +
          ', '.join(f'{pid}:{piece!r}({prob:.3f})' for pid, piece, prob in first))


if __name__ == '__main__':
    sys.exit(main())
