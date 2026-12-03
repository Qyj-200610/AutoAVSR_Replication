"""checkpoint 读写工具（绕开 torch>=2.6 的 ``weights_only`` 默认值）。

mmengine 的 ``.pth`` 里带 ``HistoryBuffer`` 等自定义对象，torch 2.6+ 默认
``weights_only=True`` 会直接拒绝加载，所以这里显式传 ``weights_only=False``
（只加载我们自己训练/平均出来的文件）。
"""
from typing import Tuple

import torch

_PATCHED = False


def enable_legacy_torch_load() -> None:
    """把 ``torch.load`` 的默认值降级成 ``weights_only=False``。

    ``Runner.resume()`` / ``load_checkpoint()`` 内部调用 ``torch.load`` 时没有传
    ``weights_only``，在 torch>=2.6 上会因 ``HistoryBuffer`` 抛
    ``UnpicklingError``。训练入口调用本函数一次即可。

    ⚠️ 副作用是全局的：之后 ``torch.load`` 可以反序列化 pickle。只对**自己训练
    出来的 ckpt** 启用；不要用它加载来源不明的权重。
    """
    global _PATCHED
    if _PATCHED:
        return
    original_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return original_load(*args, **kwargs)

    torch.load = _load
    _PATCHED = True


def load_state_dict(path: str) -> dict:
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state = checkpoint['state_dict']
    else:
        state = checkpoint
    return {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}


def load_model_weights(model, path: str, strict: bool = True) -> Tuple[list, list]:
    """把权重灌进 model，返回 ``(missing_keys, unexpected_keys)``。"""
    state = load_state_dict(path)
    incompatible = model.load_state_dict(state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f'权重与模型不匹配：missing={missing[:5]}... unexpected={unexpected[:5]}...\n'
            '常见原因：配置里的模型结构与训练时不一致（层数/维度/vocab_size），'
            '或误用了官方 auto_avsr 的 ckpt（key 命名不同，不兼容）。')
    return missing, unexpected


def save_state_dict(state: dict, path: str, meta: dict = None) -> None:
    torch.save(dict(state_dict=state, meta=meta or {}), path)
