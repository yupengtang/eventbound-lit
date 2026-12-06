"""Typed transition labels from LitBank's expert event and entity layers.

Each sentence is located in LitBank's BRAT text by whitespace-free string match. An annotation belongs to every
sentence whose character range it overlaps; a discontinuous span is treated as its outer extent. Mention sets hold
lowercased mention strings. For the gap before sentence t:

  event_onset      sentence t has an event mention and sentence t-1 has none
  character_shift  Jaccard distance of PER sets >= 0.75 and the PER set of t is nonempty
  location_shift   same rule on LOC, GPE and FAC mentions
  entity_shift     same rule on all entity mentions
  expert_transition (broad union) = onset or character shift or location shift
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

LOCATION_TYPES = {"LOC", "GPE", "FAC"}
SHIFT_THRESHOLD = 0.75


def _compact(text: str) -> str:
    return "".join(c for c in text if not c.isspace())


def align_sentences(sentences: pd.DataFrame, brat_text: str) -> pd.DataFrame:
    """Add source_start/source_end (offsets into the BRAT text) to the sentences of one passage."""
    nonspace = [i for i, c in enumerate(brat_text) if not c.isspace()]
    canonical = "".join(brat_text[i] for i in nonspace)
    cursor, starts, ends = 0, [], []
    for text in sentences.sort_values("unit_index").text:
        needle = _compact(text)
        k = canonical.find(needle, cursor)
        if k < 0:
            raise ValueError(f"sentence not found in BRAT text: {text[:60]!r}")
        starts.append(nonspace[k])
        ends.append(nonspace[k + len(needle) - 1] + 1)
        cursor = k + len(needle)
    out = sentences.sort_values("unit_index").copy()
    out["source_start"], out["source_end"] = starts, ends
    return out


def read_brat(ann_path: Path, layer: str) -> pd.DataFrame:
    """Text-bound annotations (T lines) of one BRAT .ann file."""
    rows = []
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if not re.match(r"T\d+\t", line):
            continue
        ann_id, span_info, text = line.split("\t", 2)
        kind, spans = span_info.split(" ", 1)
        bounds = [list(map(int, part.split())) for part in spans.split(";")]
        rows.append({"layer": layer, "annotation_id": ann_id, "annotation_type": kind,
                     "source_start": min(b[0] for b in bounds), "source_end": max(b[1] for b in bounds),
                     "text": text})
    return pd.DataFrame(rows)


def mention_sets(sentences: pd.DataFrame, annotations: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    """Per sentence: lowercased event, entity, person and location mention strings that overlap it."""
    out = {}
    by_passage = {pid: g for pid, g in annotations.groupby("passage_id")}
    for s in sentences.itertuples():
        a = by_passage[s.passage_id]
        a = a[(a.source_start < s.source_end) & (a.source_end > s.source_start)]
        norm = lambda col: {str(x).strip().lower() for x in col}  # noqa: E731
        out[s.unit_id] = {
            "events": norm(a.text[a.annotation_type == "EVENT"]),
            "entities": norm(a.text[a.layer == "entities"]),
            "persons": norm(a.text[a.annotation_type == "PER"]),
            "locations": norm(a.text[a.annotation_type.isin(LOCATION_TYPES)]),
        }
    return out


def _jaccard_distance(a: set, b: set) -> float:
    return 0.0 if not a and not b else 1.0 - len(a & b) / len(a | b)


def derive_labels(sentences: pd.DataFrame, sets: dict, threshold: float = SHIFT_THRESHOLD) -> pd.DataFrame:
    rows = []
    for _, sent in sentences.sort_values(["passage_id", "unit_index"]).groupby("passage_id", sort=False):
        sent = sent.reset_index(drop=True)
        for i in range(1, len(sent)):
            prev, cur = sets[sent.unit_id[i - 1]], sets[sent.unit_id[i]]
            scores = {k: _jaccard_distance(prev[s], cur[s])
                      for k, s in [("character", "persons"), ("location", "locations"), ("entity", "entities")]}
            onset = bool(cur["events"]) and not prev["events"]
            char = scores["character"] >= threshold and bool(cur["persons"])
            loc = scores["location"] >= threshold and bool(cur["locations"])
            ent = scores["entity"] >= threshold and bool(cur["entities"])
            rows.append({"passage_id": sent.passage_id[i], "unit_id": sent.unit_id[i],
                         "prev_unit_id": sent.unit_id[i - 1], "event_onset": onset, "character_shift": char,
                         "location_shift": loc, "entity_shift": ent, "expert_transition": onset or char or loc,
                         "prev_event_count": len(prev["events"]), "cur_event_count": len(cur["events"]),
                         "character_shift_score": scores["character"], "location_shift_score": scores["location"],
                         "entity_shift_score": scores["entity"]})
    return pd.DataFrame(rows)


def build_from_litbank(sentences: pd.DataFrame, passages: pd.DataFrame, litbank_dir: Path,
                       threshold: float = SHIFT_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rebuild aligned sentences, annotations and labels from a LitBank checkout."""
    aligned, anns = [], []
    for p in passages.itertuples():
        brat = (litbank_dir / "events/brat" / f"{p.litbank_id}_brat.txt").read_text(encoding="utf-8")
        aligned.append(align_sentences(sentences[sentences.passage_id == p.passage_id], brat))
        for layer in ("events", "entities"):
            a = read_brat(litbank_dir / layer / "brat" / f"{p.litbank_id}_brat.ann", layer)
            a.insert(0, "passage_id", p.passage_id)
            anns.append(a)
    aligned = pd.concat(aligned, ignore_index=True)
    anns = pd.concat(anns, ignore_index=True)
    labels = derive_labels(aligned, mention_sets(aligned, anns), threshold)
    return aligned, anns, labels
