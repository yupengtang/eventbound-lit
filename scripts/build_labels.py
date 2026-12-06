"""Rebuild the typed gap labels from a raw LitBank checkout and compare them with data/labels.csv.

    git clone https://github.com/dbamman/litbank.git external/litbank
    git -C external/litbank checkout 3e50db0ffc033d7ccbb94f4d88f6b99210328ed8
    python scripts/build_labels.py --litbank external/litbank

Exits non-zero if any of the 6,505 label values (1,301 gaps x 5 targets) differs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventbound import data  # noqa: E402
from eventbound.labels import SHIFT_THRESHOLD, build_from_litbank  # noqa: E402

LITBANK_COMMIT = "3e50db0ffc033d7ccbb94f4d88f6b99210328ed8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--litbank", type=Path, default=ROOT / "external/litbank")
    ap.add_argument("--threshold", type=float, default=SHIFT_THRESHOLD)
    ap.add_argument("--out", type=Path, default=None, help="optional path for the rebuilt labels")
    args = ap.parse_args()
    if not (args.litbank / "events/brat").is_dir():
        sys.exit(f"LitBank not found at {args.litbank}; clone it at commit {LITBANK_COMMIT}")

    sentences, passages = data.load_sentences(), data.load_passages()
    aligned, _, labels = build_from_litbank(sentences.drop(columns=["source_start", "source_end"]), passages,
                                            args.litbank, args.threshold)
    if args.out:
        labels.to_csv(args.out, index=False)

    off = aligned[["unit_id", "source_start", "source_end"]].merge(
        sentences[["unit_id", "source_start", "source_end"]], on="unit_id", suffixes=("", "_released"))
    n_off = int(((off.source_start != off.source_start_released) | (off.source_end != off.source_end_released)).sum())
    print(f"sentences aligned: {len(aligned)}; offsets differing from the release: {n_off}")
    if args.threshold != SHIFT_THRESHOLD:
        print("non-default threshold: skipping the comparison with data/labels.csv")
        return

    released = data.load_labels()
    j = released.merge(labels, on=["passage_id", "unit_id"], suffixes=("_released", "_rebuilt"), validate="one_to_one")
    assert len(j) == len(released) == len(labels) == 1301
    diff = {t: int((j[f"{t}_released"].astype(bool) != j[f"{t}_rebuilt"].astype(bool)).sum()) for t in data.TARGETS}
    total = len(j) * len(data.TARGETS)
    print(f"label values identical: {total - sum(diff.values())}/{total}")
    for t in data.TARGETS:
        print(f"  {t:18s} positives {int(j[f'{t}_rebuilt'].sum()):4d}  differing {diff[t]}")
    if sum(diff.values()) or n_off:
        sys.exit(1)


if __name__ == "__main__":
    main()
