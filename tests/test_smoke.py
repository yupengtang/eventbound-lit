"""CPU smoke test (under a minute): data integrity, label rules, metrics and the headline surface number."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eventbound import data  # noqa: E402
from eventbound.labels import derive_labels, mention_sets  # noqa: E402
from eventbound.metrics import localization_f1, nauprc, paired_test  # noqa: E402
from eventbound.surface import FEATURES, feature_table, surface_classifier  # noqa: E402


def test_counts():
    gaps = data.load_gaps()
    assert len(gaps) == 1301 and gaps.unit_id.is_unique
    assert gaps.groupby("split").size().to_dict() == {"dev": 254, "test": 1047}
    test = gaps[gaps.split == "test"]
    assert test[data.TARGETS].sum().to_dict() == {"expert_transition": 776, "event_onset": 166, "character_shift": 551,
                                                  "location_shift": 371, "entity_shift": 734}
    assert (gaps.expert_transition == (gaps.event_onset | gaps.character_shift | gaps.location_shift)).all()


def test_labels_from_released_annotations():
    sent = data.load_sentences()
    ann = pd.read_csv(data.DATA / "litbank_annotations.csv")
    rebuilt = derive_labels(sent, mention_sets(sent, ann))
    released = data.load_labels()
    j = released.merge(rebuilt, on=["passage_id", "unit_id"], suffixes=("", "_new"))
    assert len(j) == 1301
    for t in data.TARGETS:
        assert (j[t] == j[f"{t}_new"]).all(), t


def test_features_match_release():
    f = feature_table(data.load_sentences())
    released = pd.read_csv(data.DATA / "surface_features.csv")
    assert list(f.columns[2:]) == FEATURES and len(FEATURES) == 19
    np.testing.assert_allclose(f[FEATURES].to_numpy(), released[FEATURES].to_numpy(), rtol=1e-9)


def test_metrics():
    y = np.array([1, 0, 1, 0, 0, 1])
    assert nauprc(y, y) == 1.0
    assert abs(nauprc(y, np.zeros(6))) < 1e-12
    assert localization_f1(y, y, np.zeros(6)) == 1.0
    assert localization_f1(np.array([0, 1, 0, 0]), np.array([1.0, 0, 0, 0]), np.zeros(4), tolerance=1) == 1.0
    assert localization_f1(np.array([0, 1, 0, 0]), np.array([1.0, 0, 0, 0]), np.array([0, 1, 1, 1]), tolerance=1) == 0.0


def test_headline_surface_classifier():
    frame = data.load_gaps().merge(feature_table(data.load_sentences()), on=data.KEY).sort_values(data.KEY)
    frame = frame.reset_index(drop=True)
    test = frame[frame.split == "test"]
    s = surface_classifier(frame, "expert_transition")
    assert round(nauprc(test.expert_transition, s), 3) == 0.441
    kl = data.signal(data.load_scores("direct", models=["Qwen/Qwen3-0.6B-Base"]), "Qwen/Qwen3-0.6B-Base",
                     "top100_kl_update")
    kl = test[data.KEY].merge(kl, on=data.KEY)
    assert round(nauprc(test.expert_transition, kl.score), 3) == 0.193
    p = paired_test(test.expert_transition, s, kl.score.to_numpy(), test.passage_id, n_boot=200)
    assert p["ci_low"] > 0
