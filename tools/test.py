#!/usr/bin/env python
"""评测入口：在 LRS3 test 上算 WER。

例：
    python tools/test.py configs/vsr/vsr_lrs3_23h.py \
        --checkpoint work_dirs/vsr_23h/model_avg_10.pth \
        --dump-file work_dirs/vsr_23h/pred_test.tsv
"""
import argparse
import os
import os.path as osp

import os.path as _osp
import sys as _sys
_sys.path.insert(0, _osp.dirname(_osp.dirname(_osp.abspath(__file__))))

import autoavsr  # noqa: F401,E402  注册所有组件
from mmengine.config import Config, DictAction
from mmengine.runner import Runner


from autoavsr.utils.checkpoint import load_model_weights


def parse_args():
    parser = argparse.ArgumentParser(description='Test Auto-AVSR')
    parser.add_argument('config', help='配置文件路径')
    parser.add_argument('--checkpoint', required=True,
                        help='模型权重（本仓库训练产物；官方 ckpt 不兼容，见 README）')
    parser.add_argument('--work-dir', default=None)
    parser.add_argument('--dump-file', default=None,
                        help='逐句输出 key/ref/hyp 的 tsv 路径')
    parser.add_argument('--tensorboard-dir', default=None,
                        help='把 test 曲线写进已有的 vis_data 目录（训练那次 run），'
                             '例如 work_dirs/vsr_23h/20261202_124307/vis_data')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    cfg.load_from = None
    cfg.resume = False
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    if cfg.get('work_dir') is None:
        cfg.work_dir = osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])
    os.makedirs(cfg.work_dir, exist_ok=True)

    if args.dump_file is not None:
        cfg.test_evaluator['dump_file'] = args.dump_file

    tb_dir = args.tensorboard_dir
    if tb_dir is not None:
        for backend in cfg.visualizer.get('vis_backends', []):
            if isinstance(backend, dict) and backend.get('type') == 'TensorboardVisBackend':
                backend['save_dir'] = tb_dir

    # mmengine 的 LoggerHook 不会把 test 指标写进 visualizer，这里补一个 hook；
    # step 用 max_epochs，让 test/wer 落在训练曲线末尾而不是原点。
    train_cfg = cfg.get('train_cfg') or {}
    max_epochs = int(train_cfg.get('max_epochs', 0) or 0)
    cfg.custom_hooks = list(cfg.get('custom_hooks') or []) + [
        dict(type='TestScalarHook', step=max_epochs)]

    runner = Runner.from_cfg(cfg)
    missing, unexpected = load_model_weights(runner.model, args.checkpoint)
    if missing or unexpected:
        print(f'[warn] missing={len(missing)} unexpected={len(unexpected)}')
    try:
        tb_path = tb_dir or osp.join(runner.log_dir, 'vis_data')
        print(f'[TensorBoard] test 曲线写入: {tb_path}')
        print(f'[TensorBoard] 查看: tensorboard --logdir {cfg.work_dir} --port 6006 --bind_all')
    except Exception:  # pragma: no cover
        pass
    runner.test()


if __name__ == '__main__':
    main()
