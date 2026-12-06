"""Loaders for the released EventBound-Lit files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCORES = ROOT / "scores"

TARGETS = ["expert_transition", "event_onset", "character_shift", "location_shift", "entity_shift"]
TARGET_NAMES = {
    "expert_transition": "Broad union",
    "event_onset": "Event onset",
    "character_shift": "Character shift",
    "location_shift": "Location shift",
    "entity_shift": "Entity shift",
}
KEY = ["passage_id", "unit_id"]


def load_passages(data_dir: Path = DATA) -> pd.DataFrame:
    """One row per passage: id, title, split and LitBank source file."""
    return pd.read_csv(data_dir / "passages.csv")


def load_passage_texts(data_dir: Path = DATA) -> dict[str, str]:
    """Passage id -> passage text. Sentence offsets in sentences.csv index into these strings."""
    return {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted((data_dir / "passages").glob("*.txt"))}


def load_sentences(data_dir: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(data_dir / "sentences.csv")


def load_labels(data_dir: Path = DATA) -> pd.DataFrame:
    """One row per sentence gap (1,301 rows): the five typed targets and the split."""
    return pd.read_csv(data_dir / "labels.csv")


def load_gaps(data_dir: Path = DATA) -> pd.DataFrame:
    """Labels joined with the text on both sides of each gap."""
    sent = load_sentences(data_dir).set_index("unit_id").text
    gaps = load_labels(data_dir)
    gaps.insert(3, "prev_text", gaps.prev_unit_id.map(sent))
    gaps.insert(4, "text", gaps.unit_id.map(sent))
    return gaps


def load_scores(kind: str = "direct", scores_dir: Path = SCORES, models: list[str] | None = None) -> pd.DataFrame:
    """Released per-gap scores. kind is "direct" (LM signals), "prompt" (yes/no margins) or "surface" (single cues)."""
    if kind == "surface":
        paths = [scores_dir / "surface_cues.csv.gz"]
    else:
        paths = sorted((scores_dir / kind).glob("*.csv.gz"))
    frames = [pd.read_csv(p, low_memory=False) for p in paths]
    out = pd.concat(frames, ignore_index=True)
    if models is not None:
        out = out[out.model_name.isin(models)]
    out["layer"] = out["layer"].fillna(-1).astype(int)
    return out


def signal(scores: pd.DataFrame, model: str, name: str, layer: int = -1, context: str = "local_512") -> pd.DataFrame:
    """passage_id, unit_id, score for one model signal."""
    f = scores[(scores.model_name == model) & (scores.signal_name == name) & (scores.layer == layer)
               & (scores.context_condition == context)]
    if f.duplicated(KEY).any():
        raise ValueError(f"duplicate gaps for {model} {name} {layer}")
    return f[[*KEY, "score"]].reset_index(drop=True)
