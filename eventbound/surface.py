"""The 19 local surface features and the development-trained surface classifier.

The features see only the two sentences around a gap and the sentence position. They never see LitBank
annotations. The classifier is an unweighted logistic regression with an L2 penalty of 1 on the non-intercept
weights, fitted on standardized development features.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CAP_RE = re.compile(r"\b[A-Z][a-z]+\b")
QUOTE_CHARS = set("\"'“”‘’")
DISCOURSE_CUES = {"after", "afterward", "afterwards", "before", "but", "eventually", "finally", "however", "later",
                  "meanwhile", "next", "now", "once", "soon", "suddenly", "then", "when", "while"}
SINGLE_CUES = ["punctuation_strength", "discourse_cue", "lexical_shift_jaccard", "fixed_interval_5",
               "fixed_interval_10"]
FEATURES = SINGLE_CUES + [
    "cur_word_count", "prev_word_count", "word_count_delta_abs", "cur_cap_count", "prev_cap_count",
    "cap_count_delta_abs", "cur_cap_ratio", "prev_cap_ratio", "quote_marker", "quote_status_change",
    "prev_terminal_question_or_exclaim", "prev_terminal_colon_semicolon", "starts_with_discourse_cue",
    "unit_index_log",
]


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def punctuation_strength(prev_text: str, cur_text: str) -> float:
    score = 0.0
    prev, cur = prev_text.rstrip(), cur_text.lstrip()
    if prev.endswith(("?", "!")):
        score += 1.0
    elif prev.endswith((".", ";", ":")):
        score += 0.7
    if prev.endswith(('"', "'", "”", "’")) or cur.startswith(('"', "'", "“", "‘")):
        score += 0.5
    return min(score, 1.0)


def discourse_cue(text: str) -> float:
    return float(any(w in DISCOURSE_CUES for w in tokenize(text)[:3]))


def lexical_shift(prev_text: str, cur_text: str) -> float:
    a, b = set(tokenize(prev_text)), set(tokenize(cur_text))
    return 0.0 if not a and not b else 1.0 - len(a & b) / len(a | b)


def fixed_interval(unit_index: int, interval: int) -> float:
    """Peaks at every interval-th sentence and decays as exp(-distance)."""
    if unit_index <= 0:
        return 0.0
    phase = unit_index % interval
    return math.exp(-min(phase, interval - phase))


def gap_features(prev_text: str, cur_text: str, unit_index: int) -> dict[str, float]:
    pw, cw = tokenize(prev_text), tokenize(cur_text)
    pc, cc = CAP_RE.findall(prev_text), CAP_RE.findall(cur_text)
    has_quote = lambda t: any(ch in QUOTE_CHARS for ch in t)  # noqa: E731
    return {
        "punctuation_strength": punctuation_strength(prev_text, cur_text),
        "discourse_cue": discourse_cue(cur_text),
        "lexical_shift_jaccard": lexical_shift(prev_text, cur_text),
        "fixed_interval_5": fixed_interval(unit_index, 5),
        "fixed_interval_10": fixed_interval(unit_index, 10),
        "cur_word_count": float(len(cw)),
        "prev_word_count": float(len(pw)),
        "word_count_delta_abs": float(abs(len(cw) - len(pw))),
        "cur_cap_count": float(len(cc)),
        "prev_cap_count": float(len(pc)),
        "cap_count_delta_abs": float(abs(len(cc) - len(pc))),
        "cur_cap_ratio": len(cc) / len(cw) if cw else 0.0,
        "prev_cap_ratio": len(pc) / len(pw) if pw else 0.0,
        "quote_marker": float(has_quote(cur_text)),
        "quote_status_change": float(has_quote(cur_text) != has_quote(prev_text)),
        "prev_terminal_question_or_exclaim": float(prev_text.rstrip().endswith(("?", "!"))),
        "prev_terminal_colon_semicolon": float(prev_text.rstrip().endswith((":", ";"))),
        "starts_with_discourse_cue": float(bool(cw) and cw[0] in DISCOURSE_CUES),
        "unit_index_log": math.log1p(max(unit_index, 0)),
    }


def feature_table(sentences: pd.DataFrame) -> pd.DataFrame:
    """passage_id, unit_id and the 19 features for every gap (every sentence except the first of a passage)."""
    rows = []
    for _, s in sentences.sort_values(["passage_id", "unit_index"]).groupby("passage_id", sort=False):
        s = s.reset_index(drop=True)
        for i in range(1, len(s)):
            rows.append({"passage_id": s.passage_id[i], "unit_id": s.unit_id[i],
                         **gap_features(str(s.text[i - 1]), str(s.text[i]), int(s.unit_index[i]))})
    return pd.DataFrame(rows)


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Scale with training mean and SD (zero SD -> 1) and prepend an intercept column."""
    mean, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1.0
    return [np.column_stack([np.ones(len(x)), (x - mean) / sd]) for x in (train, *others)]


def fit_logistic_l2(x: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """L-BFGS logistic regression; the first column of x is the unpenalized intercept."""
    y = y.astype(float)

    def objective(beta):
        z = x @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        grad = x.T @ (p - y)
        grad[1:] += l2 * beta[1:]
        return float(np.logaddexp(0.0, z).sum() - (y * z).sum() + 0.5 * l2 * np.square(beta[1:]).sum()), grad

    res = minimize(lambda b: objective(b)[0], np.zeros(x.shape[1]), jac=lambda b: objective(b)[1], method="L-BFGS-B")
    return res.x


def surface_classifier(frame: pd.DataFrame, target: str, features: list[str] = FEATURES) -> np.ndarray:
    """Train on the dev rows of frame and return logits for its test rows (in frame order)."""
    dev, test = frame[frame.split == "dev"], frame[frame.split == "test"]
    x_dev, x_test = standardize(dev[features].to_numpy(float), test[features].to_numpy(float))
    beta = fit_logistic_l2(x_dev, dev[target].to_numpy(int))
    return x_test @ beta
