"""Load every config of a local (or Hub) copy of the dataset with `datasets` and check it against the paper.

    python scripts/check_hf_dataset.py ../eventbound-lit-hf
    python scripts/check_hf_dataset.py yupengtang/eventbound-lit       # after upload
"""
from __future__ import annotations

import sys

from datasets import get_dataset_config_names, load_dataset

EXPECTED_ROWS = {
    "gaps": {"dev": 254, "test": 1047},
    "surface_features": {"dev": 254, "test": 1047},
    "sentences": {"dev": 266, "test": 1095},
    "passages": {"dev": 12, "test": 48},
    "reader_audit": {"test": 260},
    "prompt_templates": {"train": 8},
}
TEST_POSITIVES = {"expert_transition": 776, "event_onset": 166, "character_shift": 551, "location_shift": 371,
                  "entity_shift": 734}


def main(path: str) -> None:
    configs = get_dataset_config_names(path)
    print("configs:", configs)
    assert set(EXPECTED_ROWS) | {"litbank_annotations", "model_scores"} == set(configs), configs
    for config in configs:
        ds = load_dataset(path, config)
        print(f"{config:20s}", {s: ds[s].num_rows for s in ds})
        for split, n in EXPECTED_ROWS.get(config, {}).items():
            assert ds[split].num_rows == n, (config, split, ds[split].num_rows, n)

    gaps = load_dataset(path)  # default config
    test = gaps["test"].to_pandas()
    for t, n in TEST_POSITIVES.items():
        assert int(test[t].sum()) == n, (t, int(test[t].sum()), n)
    feats = load_dataset(path, "surface_features")["test"]
    assert len(feats.column_names) == 21, feats.column_names
    scores = load_dataset(path, "model_scores")
    models = set(scores["test"].unique("model_name"))
    print(f"model_scores: {len(models)} model or cue names")
    print("all checks passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../eventbound-lit-hf")
