"""Full hidden-state probes (Table 5, last two probe rows).

Step 1: mean-pooled layer-7 states before and after the 16-token prefix. Only the first nine decoder blocks are
run. The paper's states were extracted in float32 on CPU (about 40 minutes with 24 cores and 80 GB of memory);
on a GPU the script uses float16.
    python scripts/fullstate_probe.py extract --device cpu --out hidden_states_mistral7b_layer07.npz
Step 2 (CPU): passage-grouped logistic probes trained on development gaps, scored on test gaps, with the paired
passage-cluster bootstrap against the fixed Mistral-7B KL score.
    python scripts/fullstate_probe.py probe --states hidden_states_mistral7b_layer07.npz

For the gap before sentence t, h_pre pools the hidden states of the passage up to the start of sentence t
(BOS plus the last 512 tokens) and h_post pools the same context followed by the first 16 tokens of sentence t.
The diff probe uses h_post - h_pre (4,096 dimensions); the concat probe uses [h_pre, h_post] reduced to 128
principal components fitted on development gaps.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventbound import data  # noqa: E402
from eventbound.data import KEY  # noqa: E402
from eventbound.metrics import paired_test  # noqa: E402

MODEL = "mistralai/Mistral-7B-v0.3"


def extract(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, low_cpu_mem_usage=True)
    # hidden_states[layer + 1] is the output of block `layer` and does not depend on later blocks; keeping
    # layer + 2 blocks also keeps the final norm away from it.
    model.model.layers = model.model.layers[: args.layer + 2]
    model.config.num_hidden_layers = args.layer + 2
    model = model.to(device).eval()
    texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted((data.DATA / "passages").glob("*.txt"))}
    gaps = data.load_labels()[KEY].merge(data.load_sentences(), on=KEY).sort_values(["passage_id", "unit_index"])

    @torch.inference_mode()
    def pooled(ids):
        ids = torch.tensor([ids], device=device)
        h = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True).hidden_states
        return h[args.layer + 1][0].float().mean(0).cpu().numpy()

    uids, pre, post = [], [], []
    for g in gaps.itertuples():
        text = texts[g.passage_id]
        assert text[g.char_start:g.char_end] == g.text
        ctx = tok.encode(text[:g.char_start], add_special_tokens=True)
        cur = tok.encode(text[g.char_start:g.char_end], add_special_tokens=False)[:16]
        h0 = pooled(ctx[-512:])
        if cur:
            ctx2 = ctx[-(512 - len(cur)):] if len(ctx) + len(cur) > 512 else ctx
            h1 = pooled(ctx2 + cur)
        else:
            h1 = h0.copy()
        uids.append(g.unit_id)
        pre.append(h0)
        post.append(h1)
    pre, post = np.stack(pre).astype(np.float32), np.stack(post).astype(np.float32)
    np.savez_compressed(args.out, unit_ids=np.array(uids), h_pre=pre, h_post=post, diff=post - pre)
    print(f"saved {len(uids)} gaps to {args.out}")


def fit_predict(x_tr, y_tr, g_tr, x_te, use_pca):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("scale", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=min(128, x_tr.shape[0] - 1, x_tr.shape[1]), svd_solver="full")))
    steps.append(("logistic", LogisticRegression(max_iter=5000, solver="liblinear", class_weight="balanced",
                                                 random_state=42)))
    clf = GridSearchCV(Pipeline(steps), {"logistic__C": [0.0001, 0.001, 0.01, 0.1, 1.0]},
                       cv=GroupKFold(n_splits=5), scoring="average_precision", refit=True)
    clf.fit(x_tr, y_tr, groups=g_tr)
    return clf.predict_proba(x_te)[:, 1]


def probe(args):
    d = np.load(args.states)
    index = {u: i for i, u in enumerate(d["unit_ids"].tolist())}
    feats = {"Hidden-state diff": d["diff"], "Hidden-state concat (PCA-128)": np.concatenate([d["h_pre"], d["h_post"]], 1)}
    lab = data.load_labels()
    lab["row"] = lab.unit_id.map(index)
    dev, test = lab[lab.split == "dev"], lab[lab.split == "test"]
    kl = data.signal(data.load_scores("direct", models=[MODEL]), MODEL, "top100_kl_update")
    kl = test[KEY].merge(kl, on=KEY).score.to_numpy()
    rows = []
    for t in ("expert_transition", "event_onset"):
        for name, h in feats.items():
            p = fit_predict(h[dev.row], dev[t].astype(int), dev.passage_id, h[test.row], "PCA" in name)
            r = paired_test(test[t], p, kl, test.passage_id)
            rows.append({"target": t, "probe": name, "nauprc": r["a"], "fixed_kl": r["b"], "minus_kl": r["delta"],
                         "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"]})
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv(ROOT / "results/table5_fullstate_probes.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--layer", type=int, default=7)
    e.add_argument("--out", type=Path, default=ROOT / "hidden_states_mistral7b_layer07.npz")
    e.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda if available")
    p = sub.add_parser("probe")
    p.add_argument("--states", type=Path, default=ROOT / "hidden_states_mistral7b_layer07.npz")
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else probe(args)


if __name__ == "__main__":
    main()
