"""临时自检：真实 VSR 模型能否记住 2 条随机样本（不依赖数据）。"""
import sys
sys.path.insert(0, '.')
import torch
import autoavsr  # noqa: F401
from mmengine.config import Config
from mmengine.registry import MODELS

torch.manual_seed(0)
cfg = Config.fromfile('configs/vsr/vsr_lrs3_23h.py')
cfg.model.tokenizer = dict(type='Dummy', vocab_size=5049)
model = MODELS.build(cfg.model).cpu()
model.init_weights()
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print('params', round(n_params, 1), 'M  vocab', model.vocab_size)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
B, T, L = 2, 10, 6
inputs = torch.rand(B, T, 1, 88, 88)
lens = torch.tensor([T, T])
targets = torch.randint(1, model.vocab_size - 1, (B, L))
print('targets:', targets.tolist())

model.train()
for step in range(1, 41):
    out = model(inputs=inputs, input_lengths=lens, targets=targets, mode='loss')
    opt.zero_grad(set_to_none=True)
    out['loss'].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    if step % 5 == 0:
        print(f'step {step:>2}: loss={out["loss"].item():8.2f} '
              f'ctc={out["loss_ctc"].item():6.2f} '
              f'att={out["loss_att"].item():8.2f} acc={out["decoder_acc"].item():.3f}',
              flush=True)
