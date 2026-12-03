#!/usr/bin/env python
"""打印配置里各路径解析后的绝对位置，并标注是否存在（换机器/换挂载点先跑这个）。

    python tools/check_paths.py configs/vsr/vsr_lrs3_23h.py
    python tools/check_paths.py configs/asr/asr_lrs3_23h.py --strict   # 缺文件时返回 1

只读配置，不加载模型、不读数据，秒级返回。
"""
import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import autoavsr  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402


def _resolve(root: str, path: str) -> str:
    if not path:
        return path
    return path if osp.isabs(path) else osp.join(root, path)


def collect_paths(cfg: Config):
    """返回 [(用途, 路径)]，按配置里出现的顺序去重。"""
    items = []

    for split in ('train', 'val', 'test'):
        dataloader = cfg.get(f'{split}_dataloader')
        if not dataloader:
            continue
        dataset = dataloader.get('dataset') or {}
        if not dataset:
            continue
        data_root = dataset.get('data_root', '')
        items.append((f'{split}.data_root', data_root))
        items.append((f'{split}.ann_file',
                      _resolve(data_root, dataset.get('ann_file', ''))))
        for transform in dataset.get('pipeline') or []:
            if not isinstance(transform, dict):
                continue
            if transform.get('type') == 'AddNoise' and transform.get('noise_path'):
                items.append((f'{split}.noise', transform['noise_path']))
            tokenizer = transform.get('tokenizer')
            if transform.get('type') == 'PackInputs' and isinstance(tokenizer, dict):
                for key in ('model_path', 'units_path'):
                    if tokenizer.get(key):
                        items.append((f'{split}.tokenizer.{key}', tokenizer[key]))

    model = cfg.get('model') or {}
    model_tokenizer = model.get('tokenizer')
    if isinstance(model_tokenizer, dict):
        for key in ('model_path', 'units_path'):
            if model_tokenizer.get(key):
                items.append((f'model.tokenizer.{key}', model_tokenizer[key]))

    if cfg.get('work_dir'):
        items.append(('work_dir', cfg['work_dir']))

    seen = set()
    unique = []
    for name, path in items:
        if not path or path in seen:
            continue
        seen.add(path)
        unique.append((name, path))
    return unique


def classify(name: str, path: str):
    """返回 ``(状态, 说明)``；状态 ∈ OK / MISSING / AUTO / TODO。

    AUTO  = 运行时才创建，不存在不用管
    TODO  = 现在不存在，但按流程还差一步（spm 没拷、23h 子集没生成）
    """
    exists = osp.exists(path)
    if name == 'work_dir':
        return 'AUTO', '训练时自动创建，不用管'
    if exists:
        return 'OK', ''
    if path.endswith('_0to100.csv'):
        return 'TODO', '先跑 build_labels_from_text.py --max-frames 100 生成 23 h 子集'
    if '/data/labels/' in path.replace('\\', '/'):
        return 'TODO', '先跑 tools/build_labels_from_text.py 重建 label（见 README §4.2.1）'
    if '/spm/' in path:
        return 'TODO', '从官方仓库拷 spm/unigram/ 到仓库根目录'
    if 'noise' in name:
        return 'TODO', '从官方仓库拷 datamodule/babble_noise.wav（不拷也能训，表 5 需要）'
    if name.endswith('.ann_file'):
        return 'MISSING', 'label csv 不在预期位置：ls 一下 labels/，或改 config 的 ann_file/label_dir'
    if name.endswith('.data_root'):
        return 'MISSING', '数据没挂载/路径不对，检查 /public/dataset 的挂载和权限'
    return 'MISSING', ''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--strict', action='store_true',
                        help='有 MISSING 时返回码 1（AUTO/TODO 不算）')
    parser.add_argument('--cfg-options', nargs='+', default=None)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        overrides = {}
        for item in args.cfg_options:
            key, value = item.split('=', 1)
            overrides[key] = value
        cfg.merge_from_dict(overrides)

    print(f'config: {args.config}')
    print(f'{"状态":<9}{"用途":<30}说明')
    print('-' * 110)
    counts = {'OK': 0, 'MISSING': 0, 'TODO': 0, 'AUTO': 0}
    for name, path in collect_paths(cfg):
        status, note = classify(name, path)
        counts[status] += 1
        display = path.replace(osp.sep, '/') if osp.sep != '/' else path
        print(f'{status:<9}{name:<30}{note}')
        print(f'{"":9}{display}')
    print('-' * 110)
    print(f'OK={counts["OK"]}  TODO={counts["TODO"]}  MISSING={counts["MISSING"]}  '
          f'AUTO={counts["AUTO"]}（AUTO 是 work_dir，训练时自动创建，不算问题）')
    if counts['MISSING']:
        print('有 MISSING：先处理这几条，否则训练会直接报错。')
    elif counts['TODO']:
        print('没有硬错误；TODO 是流程上还差一步（拷 spm / 生成 23 h 子集 / 拷噪声）。')
    else:
        print('全部就绪。')
    if args.strict and counts['MISSING']:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
