#!/usr/bin/env python
"""训练入口（mmengine Runner）。

例：
    python tools/train.py configs/vsr/vsr_lrs3_23h.py --work-dir work_dirs/vsr_23h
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


def parse_args():
    parser = argparse.ArgumentParser(description='Train Auto-AVSR')
    parser.add_argument('config', help='配置文件路径')
    parser.add_argument('--work-dir', help='覆盖配置里的 work_dir')
    parser.add_argument('--seed', type=int, default=None)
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

    # 把 epoch 标度的 lr schedule 换算成 iteration 标度
    if cfg.get('auto_iter_schedule', True):
        steps = compute_steps_per_epoch(cfg)
        resolve_epoch_schedule(cfg, steps)

    runner = Runner.from_cfg(cfg)
    try:
        print(f'[TensorBoard] 事件目录: {osp.join(runner.log_dir, "vis_data")}')
        print(f'[TensorBoard] 查看: tensorboard --logdir {cfg.work_dir} --port 6006 --bind_all')
    except Exception:  # pragma: no cover - log_dir 不存在时不影响训练
        pass
    runner.train()


if __name__ == '__main__':
    sys.exit(main())
