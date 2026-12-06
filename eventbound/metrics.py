"""nAUPRC, count-matched localization F1 and the passage-cluster bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

SEED = 20261025
N_BOOT = 1000


def nauprc(y, s) -> float:
    """(AUPRC - prevalence) / (1 - prevalence). AUPRC is scikit-learn's AP, which groups tied scores."""
    y = np.asarray(y, dtype=bool)
    p = y.mean()
    if not 0 < p < 1:
        return float("nan")
    return float((average_precision_score(y, np.asarray(s, dtype=float)) - p) / (1 - p))


def auprc(y, s) -> float:
    return float(average_precision_score(np.asarray(y, dtype=bool), np.asarray(s, dtype=float)))


def localization_f1(y, s, passage_ids, tolerance: int = 1) -> float:
    """Count-matched LocF1@k.

    The top-n gaps are predicted, n being the number of true transitions. Taken in text order, each prediction
    claims the nearest unclaimed true transition within `tolerance` gaps in the same passage.
    """
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    pid = np.asarray(passage_ids)
    gold = set(np.flatnonzero(y).tolist())
    n = len(gold)
    if n == 0:
        return 0.0
    pred = np.sort(np.argsort(-s, kind="mergesort")[:n])
    tp = 0
    for p in pred:
        near = [g for g in range(max(0, p - tolerance), min(len(y), p + tolerance + 1)) if g in gold and pid[g] == pid[p]]
        if near:
            gold.remove(min(near, key=lambda g: (abs(p - g), g)))
            tp += 1
    return tp / n


def passage_draws(passage_ids, n_boot: int = N_BOOT, rng=None):
    """Multinomial passage weights for a passage-cluster bootstrap. Returns (draws, passage index of each row)."""
    rng = np.random.default_rng(SEED) if rng is None else rng
    pids, index = np.unique(np.asarray(passage_ids), return_inverse=True)
    draws = rng.multinomial(len(pids), np.full(len(pids), 1 / len(pids)), size=n_boot)
    return draws, index


def bootstrap_nauprc(y, s, passage_index, draws) -> np.ndarray:
    """nAUPRC on every bootstrap replicate at once (passage weights, tied scores grouped)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ss, yy = s[order], y[order].astype(float)
    w = draws[:, passage_index[order]].astype(float)
    cum_pos, cum_all = np.cumsum(w * yy, axis=1), np.cumsum(w, axis=1)
    ends = np.r_[ss[1:] != ss[:-1], True]
    tp, pred = cum_pos[:, ends], cum_all[:, ends]
    inc = np.diff(np.c_[np.zeros(len(draws)), tp], axis=1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    pos, tot = tp[:, -1], cum_all[:, -1]
    ap = np.divide((inc * prec).sum(1), pos, out=np.full(len(draws), np.nan), where=pos > 0)
    pi = np.divide(pos, tot, out=np.full(len(draws), np.nan), where=tot > 0)
    return np.divide(ap - pi, 1.0 - pi, out=np.full(len(draws), np.nan), where=pi < 1.0)


def paired_test(y, a, b, passage_ids, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired passage-cluster bootstrap of nAUPRC(a) - nAUPRC(b).

    Returns the observed difference, a 95% percentile interval and the one-sided plus-one tail fraction
    p = (#{replicates with difference <= 0} + 1) / (n + 1).
    """
    y = np.asarray(y, dtype=int)
    draws, index = passage_draws(passage_ids, n_boot, np.random.default_rng(seed))
    d = bootstrap_nauprc(y, a, index, draws) - bootstrap_nauprc(y, b, index, draws)
    d = d[np.isfinite(d)]
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"delta": nauprc(y, a) - nauprc(y, b), "ci_low": float(lo), "ci_high": float(hi),
            "p": (np.count_nonzero(d <= 0) + 1) / (len(d) + 1), "a": nauprc(y, a), "b": nauprc(y, b)}
