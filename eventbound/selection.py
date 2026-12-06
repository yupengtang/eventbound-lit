"""Development-split model selection over the released label-free LM scores.

A candidate is one (model, context, signal, layer) configuration with a finite score on all 1,301 gaps. For each
target, the candidate (or the candidate within one signal) with the highest development nAUPRC is fixed and then
evaluated once on test. Ties go to the earlier candidate in the fixed enumeration order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import KEY, TARGETS
from .metrics import nauprc

CONFIG = ["model_name", "model_type", "context_condition", "signal_family", "signal_name", "layer"]


def candidate_matrix(gaps: pd.DataFrame, scores: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (candidate descriptors, score matrix aligned to gaps). Incomplete configurations are dropped."""
    index = pd.MultiIndex.from_frame(gaps[KEY])
    desc, mats = [], []
    for key, g in scores.sort_values(CONFIG).groupby(CONFIG, sort=False):
        v = g.set_index(KEY).score.reindex(index).to_numpy(float)
        if np.isfinite(v).all():
            desc.append(dict(zip(CONFIG, key)))
            mats.append(v)
    d = pd.DataFrame(desc)
    d.insert(0, "candidate_id", range(len(d)))
    return d, np.asarray(mats)


def candidate_metrics(gaps: pd.DataFrame, desc: pd.DataFrame, mat: np.ndarray, targets=TARGETS) -> pd.DataFrame:
    is_dev = gaps.split.eq("dev").to_numpy()
    rows = []
    for t in targets:
        y = gaps[t].to_numpy(bool)
        for i, row in desc.iterrows():
            rows.append({**row.to_dict(), "target": t, "dev_nauprc": nauprc(y[is_dev], mat[i, is_dev]),
                         "test_nauprc": nauprc(y[~is_dev], mat[i, ~is_dev])})
    return pd.DataFrame(rows)


def select(metrics: pd.DataFrame, target: str, signal_name: str | None = None) -> pd.Series:
    m = metrics[metrics.target == target]
    if signal_name is not None:
        m = m[m.signal_name == signal_name]
    return m.sort_values(["dev_nauprc", "candidate_id"], ascending=[False, True]).iloc[0]
