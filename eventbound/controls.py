"""Surface controls for a label-free score: residualization and feature matching.

Both are associational diagnostics. Residualization regresses the score on the 19 test-split surface features
(no labels involved) and keeps the residual. Matching pairs every member of the smaller class with a distinct
member of the larger class by minimum total Euclidean distance on test-standardized features (Hungarian
assignment, no caliper) and re-scores the matched subset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def residualize(score: np.ndarray, x: np.ndarray) -> np.ndarray:
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd == 0, 1, sd)
    design = np.column_stack([np.ones(len(x)), z])
    beta = np.linalg.lstsq(design, score, rcond=None)[0]
    return score - design @ beta


def matched_pairs(test: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    """Rows of test (index reset) in the matched subset, with pair_id and match_distance."""
    test = test.reset_index(drop=True)
    x = test[features].to_numpy(float)
    sd = x.std(0)
    x = (x - x.mean(0)) / np.where(sd == 0, 1.0, sd)
    y = test[target].to_numpy(bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if len(pos) <= len(neg):
        r, c = linear_sum_assignment(cdist(x[pos], x[neg]))
        mp, mn = pos[r], neg[c]
    else:
        r, c = linear_sum_assignment(cdist(x[neg], x[pos]))
        mn, mp = neg[r], pos[c]
    dist = np.linalg.norm(x[mp] - x[mn], axis=1)
    out = test.loc[np.concatenate([mp, mn])].copy()
    out["pair_id"] = np.tile(np.arange(len(mp)), 2)
    out["match_distance"] = np.tile(dist, 2)
    return out


def balance(test: pd.DataFrame, matched: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    """Standardized mean differences before and after matching (both use the full-test pooled SD)."""
    rows = []
    for f in features:
        pos, neg = test.loc[test[target].astype(bool), f], test.loc[~test[target].astype(bool), f]
        sd = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
        mp, mn = matched.loc[matched[target].astype(bool), f], matched.loc[~matched[target].astype(bool), f]
        rows.append({"feature": f, "before_smd": (pos.mean() - neg.mean()) / sd if sd else 0.0,
                     "after_smd": (mp.mean() - mn.mean()) / sd if sd else 0.0})
    return pd.DataFrame(rows)
