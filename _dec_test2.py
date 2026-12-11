"""临时：6 层 decoder（真实配置）+ 自定义 init，能否记住 2 条序列。"""
import sys
sys.path.insert(0, '.')
import torch
import torch.nn as nn
import autoavsr  # noqa: F401
from autoavsr.models.blocks.transformer import TransformerDecoder

vocab, L, B = 5049, 6, 2
targets = torch.randint(1, vocab - 1, (B, L))
sos = eos = vocab - 1
print('targets', targets.tolist())


def init_like_train(model):
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


def run(layers, lr, steps=150, dropout=0.1):
    torch.manual_seed(0)
    dec = TransformerDecoder(vocab_size=vocab, attention_dim=768,
                             attention_heads=12, linear_units=3072,
                             num_layers=layers, dropout_rate=dropout)
    init_like_train(dec)
    opt = torch.optim.AdamW(dec.parameters(), lr=lr)
    memory = torch.randn(B, 10, 768)
    mask = torch.ones(B, 10, dtype=torch.bool)
    ys_in = torch.cat([torch.full((B, 1), sos), targets], dim=1)
    ys_out = torch.cat([targets, torch.full((B, 1), eos)], dim=1)
    for step in range(1, steps + 1):
        dec.train()
        logits = dec(ys_in, memory, mask)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, vocab), ys_out.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 30 == 0 or step == 1:
            dec.eval()
            with torch.no_grad():
                pred = dec(ys_in, memory, mask).argmax(-1)
            acc = (pred == ys_out).float().mean().item()
            print(f'  layers={layers} lr={lr} drop={dropout} step {step:>3}: '
                  f'loss={loss.item():7.3f} acc={acc:.3f}', flush=True)
    print('  pred[0]:', pred[0].tolist())
    print('  gt  [0]:', ys_out[0].tolist())


print('== 6 层, lr=1e-3 ==')
run(6, 1e-3)
print('== 6 层, lr=2e-4 ==')
run(6, 2e-4)
print('== 6 层, lr=1e-3, dropout=0 ==')
run(6, 1e-3, dropout=0.0)
