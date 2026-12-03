#!/usr/bin/env python
"""训练入口（mmengine Runner）。

例：
    python tools/train.py configs/vsr/vsr_lrs3_23h.py --work-dir work_dirs/vsr_23h

断点续训（服务器长时间任务被中断后）：
    python tools/train.py configs/vsr/vsr_lrs3_23h.py --resume
    python tools/train.py configs/vsr/vsr_lrs3_23h.py --resume work_dirs/vsr_23h/epoch_30.pth
"""
import argparse
import os
import os.path as osp
import sys

import os.path as _osp
import sys as _sys
_sys.path.insert(0, _osp.dirname(_osp.dirname(_osp.abspath(__file__))))

import autoavsr  # noqa: F401,E402  注册所有组件
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from autoavsr.engine.schedules import compute_steps_per_epoch, resolve_epoch_schedule
from autoavsr.utils.checkpoint import enable_legacy_torch_load

# torch>=2.6 的 weights_only=True 会让 Runner.resume() 无法加载 mmengine ckpt
enable_legacy_torch_load()


def parse_args():
    parser = argparse.ArgumentParser(description='Train Auto-AVSR')
    parser.add_argument('config', help='配置文件路径')
    parser.add_argument('--work-dir', help='覆盖配置里的 work_dir')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument(
        '--resume', nargs='?', const=True, default=None,
        help='断点续训：不带值 = 从 <work_dir>/last_checkpoint 恢复；'
             '也可给一个 .pth 路径。恢复 optimizer / epoch / 随机状态。')
    parser.add_argument('--load-from', default=None,
                        help='只加载模型权重（不恢复 optimizer/epoch），用于微调')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='覆盖配置项，如 --cfg-options train_cfg.max_epochs=10')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    if cfg.get('work_dir') is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])
    os.makedirs(cfg.work_dir, exist_ok=True)

    if args.seed is not None:
        cfg.randomness['seed'] = args.seed

    # ---- 断点续训 / 只加载权重
    if args.load_from is not None:
        cfg.load_from = args.load_from
        cfg.resume = False
        print(f'[load-from] 只加载权重: {args.load_from}')
    if args.resume is not None:
        cfg.resume = args.resume if isinstance(args.resume, str) else True
        if cfg.resume is True:
            last_marker = osp.join(cfg.work_dir, 'last_checkpoint')
            if not osp.isfile(last_marker):
                raise SystemExit(
                    f'[resume] 找不到 {last_marker}。\n'
                    f'请确认 --work-dir 指向上次训练目录（当前是 {cfg.work_dir}），'
                    '或用 --resume <某个 epoch_*.pth> 显式指定。')
            with open(last_marker, 'r', encoding='utf8') as handle:
                target = handle.read().strip()
            print(f'[resume] 从 last_checkpoint 继续: {target}')
        else:
            print(f'[resume] 从指定 ckpt 继续: {cfg.resume}')
        print('[resume] 会新开一个 timestamp 日志目录（TensorBoard 里是新 run，'
              'epoch 从上次继续）；max_epochs 保持与上次一致，否则 LR 曲线会重算。')

    # 把 epoch 标度的 lr schedule 换算成 iteration 标度
    if cfg.get('auto_iter_schedule', True):
        steps = compute_steps_per_epoch(cfg)
        resolve_epoch_schedule(cfg, steps)

    # 打印实际使用的数据/label 路径，避免"以为换了其实没换"
    for split in ('train', 'val', 'test'):
        dataset_cfg = (cfg.get(f'{split}_dataloader') or {}).get('dataset')
        if not dataset_cfg:
            continue
        print(f'[{split}] data_root={dataset_cfg.get("data_root")} '
              f'ann_file={dataset_cfg.get("ann_file")}')

    runner = Runner.from_cfg(cfg)
    try:
        print(f'[TensorBoard] 事件目录: {osp.join(runner.log_dir, "vis_data")}')
        print(f'[TensorBoard] 查看: tensorboard --logdir {cfg.work_dir} --port 6006 --bind_all')
    except Exception:  # pragma: no cover - log_dir 不存在时不影响训练
        pass
    runner.train()


if __name__ == '__main__':
    sys.exit(main())
