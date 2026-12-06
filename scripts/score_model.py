"""Score a Hugging Face causal LM on every EventBound-Lit gap, then evaluate it.

    python scripts/score_model.py --model Qwen/Qwen3-0.6B-Base --out my_scores.csv.gz
    python scripts/score_model.py --model gpt2 --limit 20 --device cpu      # quick check

A 7-8B model takes about 20 minutes on one recent GPU. The paper used float16 on GPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventbound import data  # noqa: E402
from eventbound.lm import score_benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-type", default="base", choices=["base", "instruct"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--full-prefix", action="store_true", help="use the whole preceding passage instead of 512 tokens")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N gaps")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(
        args.dtype, torch.float16 if device.startswith("cuda") else torch.float32)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    scores = score_benchmark(model, tok, data.load_sentences(), data.load_passage_texts(), model_name=args.model,
                             model_type=args.model_type, max_context_tokens=None if args.full_prefix else 512,
                             device=device, limit=args.limit)
    out = args.out or ROOT / "results" / f"scores_{args.model.split('/')[-1]}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out, index=False)
    print(f"wrote {len(scores)} rows to {out}")
    if args.limit is None:
        from evaluate import evaluate
        res = evaluate(scores[scores.signal_name != "mean_pool_cosine_delta"])
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
