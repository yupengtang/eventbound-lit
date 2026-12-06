"""Build the Hugging Face dataset folder (Parquet, one config per table, dev/test splits as in the paper).

    python scripts/build_hf_dataset.py --out ../eventbound-lit-hf     # needs pyarrow
    python scripts/check_hf_dataset.py ../eventbound-lit-hf            # needs datasets

The dataset card (README.md) is kept in hf/README.md and copied into the output folder.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventbound import data  # noqa: E402
from eventbound.data import KEY, TARGETS  # noqa: E402

SPLITS = ("dev", "test")


def write(frame: pd.DataFrame, out: Path, config: str, split: str) -> int:
    d = out / config
    d.mkdir(parents=True, exist_ok=True)
    frame.reset_index(drop=True).to_parquet(d / f"{split}-00000-of-00001.parquet", index=False)
    return len(frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parent / "eventbound-lit-hf")
    args = ap.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    passages = data.load_passages()
    split_of = passages.set_index("passage_id").split
    texts = data.load_passage_texts()
    counts = {}

    gaps = data.load_gaps().merge(passages[["passage_id", "title"]], on="passage_id")
    gaps = gaps[["passage_id", "title", "unit_id", "prev_unit_id", "split", "prev_text", "text", *TARGETS,
                 "prev_event_count", "cur_event_count", "character_shift_score", "location_shift_score",
                 "entity_shift_score"]]
    for t in TARGETS:
        gaps[t] = gaps[t].astype(bool)
    feats = pd.read_csv(data.DATA / "surface_features.csv").merge(gaps[[*KEY, "split"]], on=KEY)
    sent = data.load_sentences()
    sent["split"] = sent.passage_id.map(split_of)
    pas = passages.assign(text=passages.passage_id.map(texts))[["passage_id", "title", "litbank_id", "split", "text"]]
    ann = pd.read_csv(data.DATA / "litbank_annotations.csv")
    ann["split"] = ann.passage_id.map(split_of)
    scores = pd.concat([data.load_scores(k) for k in ("direct", "prompt", "surface")], ignore_index=True)
    scores["split"] = scores.passage_id.map(split_of)
    scores["prompt_id"] = scores.prompt_id.astype("string")

    for name, frame in [("gaps", gaps), ("surface_features", feats), ("sentences", sent), ("passages", pas),
                        ("litbank_annotations", ann), ("model_scores", scores)]:
        for s in SPLITS:
            counts[(name, s)] = write(frame[frame.split == s].drop(columns="split"), out, name, s)

    audit = pd.read_csv(data.DATA / "reader_audit.csv")
    assert set(audit.passage_id.map(split_of)) == {"test"}
    counts[("reader_audit", "test")] = write(audit, out, "reader_audit", "test")
    counts[("prompt_templates", "train")] = write(pd.read_csv(data.DATA / "prompt_templates.csv"), out,
                                                "prompt_templates", "train")

    shutil.copyfile(ROOT / "hf/README.md", out / "README.md")
    shutil.copyfile(data.DATA / "LICENSE", out / "LICENSE")
    for (c, s), n in counts.items():
        print(f"{c:20s} {s:5s} {n:>9,d}")


if __name__ == "__main__":
    main()
