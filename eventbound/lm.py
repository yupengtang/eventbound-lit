"""Label-free transition scores from a causal LM (needs torch and transformers).

For the gap before sentence t, the context is the passage text up to the end of sentence t-1 (last 12,000
characters, then the last 512 tokens). Signals:

  unit_surprisal          mean token surprisal of sentence t given the context
  prefix16_surprisal      the same over the first 16 tokens of sentence t (the whole sentence if shorter)
  context_entropy         entropy of the next-token distribution at the end of the context
  top100_kl_update        KL(P_after || P_before) between the next-token distributions before and after reading the
                          16-token prefix, both renormalized on the union of their top-100 tokens
  mean_pool_cosine_delta  per layer, cosine distance between mean-pooled hidden states of the context and of
                          context plus prefix
"""
from __future__ import annotations

import math

import pandas as pd


def _torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("LM scoring needs torch and transformers: pip install -r requirements-lm.txt") from exc
    return torch, F


def kl_on_union(before_logits, after_logits, k: int = 100) -> float:
    torch, _ = _torch()
    before_logits, after_logits = before_logits.float(), after_logits.float()
    union = torch.unique(torch.cat([before_logits.topk(k).indices, after_logits.topk(k).indices]))
    lp_before = before_logits[union].log_softmax(-1)
    lp_after = after_logits[union].log_softmax(-1)
    return float((lp_after.exp() * (lp_after - lp_before)).sum().cpu())


def _surprisal(model, input_ids, context_len: int, end: int) -> float:
    torch, F = _torch()
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[:, :-1].float()
    losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1), reduction="none")
    sel = losses[max(0, context_len - 1):max(0, end - 1)]
    return float(sel.mean().cpu()) if sel.numel() else math.nan


def score_gap(model, tokenizer, context: str, sentence: str, *, max_context_tokens: int | None = 512,
              prefix_tokens: int = 16, top_k: int = 100, device: str = "cpu") -> list[dict]:
    """All signals for one gap, as rows of (signal_family, signal_name, layer, score)."""
    torch, F = _torch()
    ctx = tokenizer(context, add_special_tokens=False).input_ids
    cur = tokenizer(sentence, add_special_tokens=False).input_ids
    if not cur:
        return []
    if max_context_tokens is not None:
        ctx = ctx[-max_context_tokens:]
    n_pre = min(prefix_tokens, len(cur))
    full = torch.tensor([ctx + cur], device=device)
    rows = [("surprisal", "unit_surprisal", -1, _surprisal(model, full, len(ctx), full.shape[1])),
            ("surprisal", f"prefix{prefix_tokens}_surprisal", -1, _surprisal(model, full, len(ctx), len(ctx) + n_pre))]
    ctx_ids = torch.tensor([ctx], device=device) if ctx else \
        torch.tensor([[tokenizer.bos_token_id or tokenizer.eos_token_id]], device=device)
    pre_ids = torch.tensor([ctx + cur[:n_pre]], device=device)
    with torch.no_grad():
        before = model(input_ids=ctx_ids, attention_mask=torch.ones_like(ctx_ids), output_hidden_states=True)
        after = model(input_ids=pre_ids, attention_mask=torch.ones_like(pre_ids), output_hidden_states=True)
    b, a = before.logits[0, -1], after.logits[0, -1]
    if torch.isnan(b.float()).all() or torch.isnan(a.float()).all():
        rows += [("predictive_distribution", "context_entropy", -1, math.nan),
                 ("predictive_distribution", f"top{top_k}_kl_update", -1, math.nan)]
    else:
        p = b.float().softmax(-1)
        rows += [("predictive_distribution", "context_entropy", -1, float(-(p * p.clamp_min(1e-12).log()).sum().cpu())),
                 ("predictive_distribution", f"top{top_k}_kl_update", -1, kl_on_union(b, a, top_k))]
    for layer, (hb, ha) in enumerate(zip(before.hidden_states, after.hidden_states)):
        rows.append(("representation_delta", "mean_pool_cosine_delta", layer,
                     float((1 - F.cosine_similarity(hb.mean(1), ha.mean(1), dim=-1)).cpu())))
    return [dict(zip(["signal_family", "signal_name", "layer", "score"], r)) for r in rows]


def score_benchmark(model, tokenizer, sentences: pd.DataFrame, passages: dict[str, str], *, model_name: str,
                    model_type: str = "base", max_context_tokens: int | None = 512, max_context_chars: int = 12000,
                    device: str = "cpu", limit: int | None = None, progress: bool = True) -> pd.DataFrame:
    """Score every gap; returns rows in the released per-gap score format."""
    gaps = sentences[sentences.is_first_unit.eq(False)].sort_values(["passage_id", "unit_index"])
    if limit is not None:
        gaps = gaps.head(limit)
    ctx_name = "full_prefix" if max_context_tokens is None else f"local_{max_context_tokens}"
    out = []
    for n, g in enumerate(gaps.itertuples(), 1):
        end = int(g.prev_context_char_end)
        context = passages[g.passage_id][max(0, end - max_context_chars):end]
        for r in score_gap(model, tokenizer, context, str(g.text), max_context_tokens=max_context_tokens, device=device):
            out.append({"passage_id": g.passage_id, "unit_id": g.unit_id, "model_name": model_name,
                        "model_type": model_type, "context_condition": ctx_name, **r, "prompt_id": None})
        if progress and n % 100 == 0:
            print(f"scored {n}/{len(gaps)} gaps", flush=True)
    return pd.DataFrame(out)
