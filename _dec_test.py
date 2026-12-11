"""临时：单独测试 TransformerDecoder 能否记住 2 条随机序列。"""
import sys
sys.path.insert(0, '.')
import torch
import autoavsr  # noqa: F401
from autoavsr.models.blocks.transformer import TransformerDecoder

vocab, L, B = 5049, 6, 2
targets = torch.randint(1, vocab - 1, (B, L))
sos = eos = vocab - 1
print('targets', targets.tolist())


def run(layers, dim=768, lr=1e-3, steps=100):
    torch.manual_seed(0)
    dec = TransformerDecoder(vocab_size=vocab, attention_dim=dim,
                             attention_heads=12 if dim % 12 == 0 else 4,
                             linear_units=dim * 4, num_layers=layers)
    opt = torch.optim.AdamW(dec.parameters(), lr=lr)
    memory = torch.randn(B, 10, dim)
    mask = torch.ones(B, 10, dtype=torch.bool)
    ys_in = torch.cat([torch.full((B, 1), sos), targets], dim=1)
    ys_out = torch.cat([targets, torch.full((B, 1), eos)], dim=1)
    for step in range(1, steps + 1):
        logits = dec(ys_in, memory, mask)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, vocab), ys_out.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            acc = (logits.argmax(-1) == ys_out).float().mean().item()
            print(f'  layers={layers} step {step:>3}: loss={loss.item():7.3f} acc={acc:.3f}',
                  flush=True)
    pred = logits.argmax(-1)
    print('  pred[0]:', pred[0].tolist(), ' gt[0]:', ys_out[0].tolist())


print('== 12 层 ==')
run(12)
print('== 2 层 ==')
run(2)
