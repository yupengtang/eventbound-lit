"""Evaluate any per-gap score file on EventBound-Lit.

    python scripts/evaluate.py my_scores.csv                 # columns: passage_id, unit_id, score
    python scripts/evaluate.py scores/direct/gpt2.csv.gz     # released format: one row per signal (and layer)

For each signal in the file, reports test nAUPRC, AUPRC and LocF1@1 on all five targets next to the
development-trained surface classifier, plus the paired passage-cluster bootstrap of surface minus signal.
Scores must cover all 1,047 test gaps; higher means "more likely a transition".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventbound import data  # noqa: E402
from eventbound.data import KEY, TARGET_NAMES, TARGETS  # noqa: E402
from eventbound.metrics import auprc, localization_f1, nauprc, paired_test  # noqa: E402
from eventbound.surface import feature_table, surface_classifier  # noqa: E402


def evaluate(scores: pd.DataFrame, paired: bool = True) -> pd.DataFrame:
    frame = data.load_gaps().merge(feature_table(data.load_sentences()), on=KEY).sort_values(KEY).reset_index(drop=True)
    test = frame[frame.split == "test"].reset_index(drop=True)
    surface = {t: surface_classifier(frame, t) for t in TARGETS}
    group = [c for c in ("model_name", "context_condition", "signal_name", "layer", "prompt_id") if c in scores]
    groups = scores.groupby(group, dropna=False) if group else [("score", scores)]
    rows = []
    for key, g in groups:
        j = test[KEY].merge(g[[*KEY, "score"]], on=KEY, how="left", validate="one_to_one")
        if j.score.isna().any():
            print(f"skipping {key}: {int(j.score.isna().sum())} test gaps without a finite score")
            continue
        s = j.score.to_numpy(float)
        for t in TARGETS:
            y = test[t].to_numpy(int)
            row = {"signal": key if isinstance(key, str) else " | ".join(map(str, key)), "target": TARGET_NAMES[t],
                   "nauprc": nauprc(y, s), "auprc": auprc(y, s),
                   "locf1_1": localization_f1(y, s, test.passage_id), "surface_nauprc": nauprc(y, surface[t])}
            if paired:
                p = paired_test(y, surface[t], s, test.passage_id)
                row.update(surface_minus_signal=p["delta"], ci_low=p["ci_low"], ci_high=p["ci_high"])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()
    s = pd.read_csv(args.scores, low_memory=False)
    res = evaluate(s, paired=not args.no_bootstrap)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    if args.out:
        res.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
