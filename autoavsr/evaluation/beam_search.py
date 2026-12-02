"""解码：attention beam search + CTC 前缀概率重打分。

⚠️ 与官方的差异（README「已知差异」有说明）：官方 ``BatchBeamSearch`` 是
CTC/attention **逐步联合**搜索（``ctc_weight=0.1`` 参与每一步剪枝）；
这里用 attention beam search 生成候选，再用 CTC 前缀概率做**末尾重打分**，
``score = (1-w)*att + w*ctc``。beam/权重/无 LM/无 length_bonus 与官方一致。
"""
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def ctc_prefix_logprobs(log_probs: torch.Tensor,
                        prefixes: Sequence[Sequence[int]],
                        blank: int = 0) -> torch.Tensor:
    """一次 ``ctc_loss`` 算出所有候选前缀的 log P(prefix | x)。

    Args:
        log_probs: [T, V] 已 log_softmax 的 CTC 输出
        prefixes: 候选 token 序列列表
    Returns:
        [C] tensor（与 ``prefixes`` 同设备）
    """
    device = log_probs.device
    if len(prefixes) == 0:
        return torch.empty(0, device=device)
    n_frames = log_probs.size(0)
    input_lengths = torch.tensor([n_frames], dtype=torch.long, device=device)
    scores = []
    # 逐个候选算（候选数 ≤ beam，单次 ctc_loss 很快；批量 expand 会炸显存）
    for prefix in prefixes:
        if prefix:
            targets = torch.tensor([list(prefix)], dtype=torch.long, device=device)
        else:
            targets = torch.zeros(1, 0, dtype=torch.long, device=device)
        target_lengths = torch.tensor([len(prefix)], dtype=torch.long, device=device)
        loss = F.ctc_loss(
            log_probs.unsqueeze(1), targets, input_lengths, target_lengths,
            blank=blank, reduction='none', zero_infinity=True)
        scores.append(float(-loss.item()))
    return torch.tensor(scores, device=device)


def greedy_ctc_decode(log_probs: torch.Tensor, blank: int = 0) -> List[int]:
    """CTC 贪心（只在 ctc_weight=1 或排查问题时用）。"""
    best = log_probs.argmax(dim=-1).tolist()
    collapsed: List[int] = []
    prev = None
    for token in best:
        if token != prev and token != blank:
            collapsed.append(int(token))
        prev = token
    return collapsed


def attention_beam_search(step_fn: Callable[[torch.Tensor], torch.Tensor],
                          sos: int,
                          eos: int,
                          beam_size: int = 40,
                          max_len: int = 200,
                          min_len: int = 0,
                          device=None) -> List[Tuple[List[int], float]]:
    """注意力分支的 beam search（按 ``att_logp`` 降序返回）。"""
    hyps = torch.tensor([[sos]], dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)
    finished: List[Tuple[List[int], float]] = []

    for _ in range(max_len):
        logits = step_fn(hyps)                                   # [B, L, V]
        step_logp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
        flat = step_logp + scores.unsqueeze(1)                    # [B, V]
        vocab_size = flat.size(1)
        k = min(beam_size, flat.numel())
        top_scores, top_idx = flat.view(-1).topk(k)
        batch_idx = torch.div(top_idx, vocab_size, rounding_mode='floor')
        tokens = top_idx % vocab_size

        new_hyps: List[torch.Tensor] = []
        new_scores: List[float] = []
        for score, b, tok in zip(top_scores.tolist(), batch_idx.tolist(), tokens.tolist()):
            prefix = hyps[b][1:].tolist()
            if tok == eos:
                if len(prefix) >= min_len:
                    finished.append((prefix, score))
            else:
                new_hyps.append(torch.cat(
                    [hyps[b], torch.tensor([tok], dtype=torch.long, device=device)]))
                new_scores.append(score)
        if new_hyps:
            hyps = torch.stack(new_hyps, dim=0)
            scores = torch.tensor(new_scores, device=device)
        else:
            break

    if not finished:
        finished = [(hyps[i][1:].tolist(), float(scores[i])) for i in range(hyps.size(0))]
    finished.sort(key=lambda item: item[1], reverse=True)
    return finished


def joint_beam_search(step_fn: Callable[[torch.Tensor], torch.Tensor],
                      ctc_log_probs: torch.Tensor,
                      sos: int,
                      eos: int,
                      beam_size: int = 40,
                      ctc_weight: float = 0.1,
                      max_len_ratio: float = 1.0,
                      length_bonus: float = 0.0,
                      ctc_candidate_size: int = 40,
                      min_len: int = 0,
                      device: Optional[torch.device] = None) -> List[int]:
    """attention beam → CTC 前缀重打分 → 最优序列。

    ``min_len``：最短输出长度（官方为 0；未训练好的模型容易在第一步就吐
    eos 得到空串，smoke test 里可以设 >0）。
    """
    n_frames = int(ctc_log_probs.size(0))
    max_len = max(8, int(round(max_len_ratio * n_frames)))
    device = ctc_log_probs.device if device is None else device
    candidates = attention_beam_search(
        step_fn, sos, eos, beam_size=beam_size, max_len=max_len,
        min_len=min_len, device=device)
    if not candidates:
        return []
    if ctc_weight <= 0.0:
        return list(candidates[0][0])

    head = candidates[:ctc_candidate_size]
    prefixes = [tokens for tokens, _ in head]
    att_scores = torch.tensor([score for _, score in head], dtype=torch.float32,
                              device=device)
    ctc_scores = ctc_prefix_logprobs(ctc_log_probs, prefixes, blank=0)
    lengths = torch.tensor([len(p) for p in prefixes], dtype=torch.float32,
                           device=device)
    fused = (1.0 - ctc_weight) * att_scores + ctc_weight * ctc_scores
    fused = fused + length_bonus * lengths
    return list(prefixes[int(fused.argmax().item())])
