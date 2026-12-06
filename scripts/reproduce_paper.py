"""Reproduce the main-paper tables from the released labels and per-gap scores (CPU, about two minutes).

    python scripts/reproduce_paper.py            # writes results/*.csv and checks against results/expected.json

Every reported number is recomputed; nothing is read from a cached result file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventbound import data, metrics, selection  # noqa: E402
from eventbound.controls import balance, matched_pairs, residualize  # noqa: E402
from eventbound.data import KEY, TARGETS  # noqa: E402
from eventbound.metrics import auprc, bootstrap_nauprc, localization_f1, nauprc, paired_test, passage_draws  # noqa: E402
from eventbound.surface import FEATURES, SINGLE_CUES, feature_table, surface_classifier  # noqa: E402

KL, ENT, REPR, PRE, UNIT = "top100_kl_update", "context_entropy", "mean_pool_cosine_delta", "prefix16_surprisal", "unit_surprisal"
FAMILIES = [("KL update", KL), ("Context entropy", ENT), ("Representation change", REPR),
            ("Prefix surprisal", PRE), ("Unit surprisal", UNIT)]
PROMPT_CASE = "Qwen/Qwen2.5-0.5B-Instruct"
MISTRAL_INST, MISTRAL_BASE = "mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-v0.3"


def load():
    gaps = data.load_gaps()
    feats = feature_table(data.load_sentences())
    frame = gaps.merge(feats, on=KEY, validate="one_to_one").sort_values(KEY).reset_index(drop=True)
    assert len(frame) == 1301
    return frame


def table1(frame, sentences, passages):
    s = sentences.merge(passages[["passage_id", "split"]], on="passage_id")
    rows = []
    for split in ("dev", "test"):
        f, ss = frame[frame.split == split], s[s.split == split]
        row = {"split": split, "passages": ss.passage_id.nunique(), "words": int(ss.text.str.split().str.len().sum()),
               "sentences": len(ss), "gaps": len(f)}
        for t in TARGETS:
            row[t] = int(f[t].sum())
            row[f"{t}_prevalence"] = f[t].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def lm_series(frame, desc, mat, row):
    return mat[int(row.candidate_id)][(frame.split == "test").to_numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    frame = load()
    test = frame[frame.split == "test"].reset_index(drop=True)
    y = {t: test[t].to_numpy(int) for t in TARGETS}
    pid = test.passage_id.to_numpy()
    got = {}

    # Table 1
    t1 = table1(frame, data.load_sentences(), data.load_passages())
    t1.to_csv(args.out / "table1_benchmark.csv", index=False)
    for r in t1.itertuples():
        got[f"table1.{r.split}.gaps"] = r.gaps
        got[f"table1.{r.split}.words"] = r.words
        for t in TARGETS:
            got[f"table1.{r.split}.{t}"] = getattr(r, t)

    # candidates and development selection
    direct = data.load_scores("direct")
    desc, mat = selection.candidate_matrix(frame, direct)
    cm = selection.candidate_metrics(frame, desc, mat)
    cm.to_csv(args.out / "candidate_metrics.csv", index=False)
    got["n_complete_candidates"] = len(desc)
    surface = {t: surface_classifier(frame, t) for t in TARGETS}
    for t in TARGETS:
        got[f"surface.{t}"] = nauprc(y[t], surface[t])

    # Table 2: family rows on broad and onset
    rows = []
    for t in ("expert_transition", "event_onset"):
        rows.append({"target": t, "family": "Surface classifier", "model": "19-feature logit",
                     "nauprc": nauprc(y[t], surface[t]), "auprc": auprc(y[t], surface[t]),
                     "locf1_1": localization_f1(y[t], surface[t], pid)})
        for fam, sig in FAMILIES:
            r = selection.select(cm, t, sig)
            s = lm_series(frame, desc, mat, r)
            rows.append({"target": t, "family": fam, "model": r.model_name, "layer": r.layer,
                         "nauprc": nauprc(y[t], s), "auprc": auprc(y[t], s), "locf1_1": localization_f1(y[t], s, pid)})
        prompt = data.load_scores("prompt", models=[PROMPT_CASE])
        pooled = test[[*KEY, t]].merge(prompt, on=KEY)
        rows.append({"target": t, "family": "Prompted margin (pooled)", "model": PROMPT_CASE,
                     "nauprc": nauprc(pooled[t], pooled.score), "auprc": auprc(pooled[t], pooled.score)})
        dev = frame[frame.split == "dev"]
        best = max(SINGLE_CUES, key=lambda c: (nauprc(dev[t], dev[c]), -SINGLE_CUES.index(c)))
        rows.append({"target": t, "family": "Best single surface cue", "model": best,
                     "nauprc": nauprc(y[t], test[best]), "auprc": auprc(y[t], test[best])})
    t2 = pd.DataFrame(rows)
    t2.to_csv(args.out / "table2_families.csv", index=False)
    for r in t2.itertuples():
        got[f"table2.{r.target}.{r.family}"] = r.nauprc
        got[f"table2.{r.target}.{r.family}.auprc"] = r.auprc

    # Table 3: paired passage-cluster bootstrap tests
    def best_test(t, sig=None):
        m = cm[cm.target == t]
        m = m if sig is None else m[m.signal_name == sig]
        return m.sort_values("test_nauprc", ascending=False).iloc[0]

    def s_of(row):
        return lm_series(frame, desc, mat, row)

    cue_star = max(SINGLE_CUES, key=lambda c: nauprc(y["expert_transition"], test[c]))
    mistral = {m: s_of(cm[(cm.target == "expert_transition") & (cm.model_name == m) & (cm.signal_name == KL)].iloc[0])
               for m in (MISTRAL_BASE, MISTRAL_INST)}
    comps = [
        ("Broad: surface-selected LM", "expert_transition", surface["expert_transition"],
         s_of(selection.select(cm, "expert_transition"))),
        ("Broad: surface-best LM*", "expert_transition", surface["expert_transition"], s_of(best_test("expert_transition"))),
        ("Broad: best KL-single cue*", "expert_transition", s_of(best_test("expert_transition", KL)),
         test[cue_star].to_numpy(float)),
        ("Broad: Mistral base-instr.", "expert_transition", mistral[MISTRAL_BASE], mistral[MISTRAL_INST]),
        ("Onset: surface-selected LM", "event_onset", surface["event_onset"], s_of(selection.select(cm, "event_onset"))),
        ("Onset: surface-selected KL", "event_onset", surface["event_onset"], s_of(selection.select(cm, "event_onset", KL))),
        ("Onset: surface-best KL*", "event_onset", surface["event_onset"], s_of(best_test("event_onset", KL))),
    ]
    t3 = pd.DataFrame([{"comparison": n, **paired_test(y[t], a, b, pid)} for n, t, a, b in comps])
    t3.to_csv(args.out / "table3_paired_tests.csv", index=False)
    for r in t3.itertuples():
        for k in ("delta", "ci_low", "ci_high", "p"):
            got[f"table3.{r.comparison}.{k}"] = getattr(r, k)

    # Table 4 and surface controls (shared bootstrap draws, as in the paper)
    draws, pindex = passage_draws(pid)
    boot_rows = [np.repeat(np.arange(len(test)), d[pindex]) for d in draws]
    rng = np.random.default_rng(metrics.SEED)
    rng.multinomial(len(np.unique(pid)), np.full(len(np.unique(pid)), 1 / len(np.unique(pid))), size=metrics.N_BOOT)
    x = test[FEATURES].to_numpy(float)
    rows, bal = [], []
    for t in TARGETS:
        r = selection.select(cm, t)
        lm = s_of(r)
        res = residualize(lm, x)
        bs, bl = bootstrap_nauprc(y[t], surface[t], pindex, draws), bootstrap_nauprc(y[t], lm, pindex, draws)
        br = np.array([nauprc(y[t][ix], residualize(lm[ix], x[ix])) for ix in boot_rows])
        tt = test.assign(surface_score=surface[t], lm_score=lm)
        m = matched_pairs(tt, t, FEATURES)
        b = balance(test, m, t, FEATURES)
        bal.append(b.assign(target=t))
        mp, mi = np.unique(m.passage_id.to_numpy(), return_inverse=True)
        md = rng.multinomial(len(mp), np.full(len(mp), 1 / len(mp)), size=metrics.N_BOOT)
        mbl = bootstrap_nauprc(m[t].to_numpy(int), m.lm_score.to_numpy(), mi, md)
        rows.append({"target": t, "lm_model": r.model_name, "lm_signal": r.signal_name, "lm_layer": r.layer,
                     "lm": nauprc(y[t], lm), "surface": nauprc(y[t], surface[t]),
                     "diff_ci_low": np.nanquantile(bs - bl, 0.025), "diff_ci_high": np.nanquantile(bs - bl, 0.975),
                     "residualized": nauprc(y[t], res), "drop_ci_low": np.nanquantile(bl - br, 0.025),
                     "drop_ci_high": np.nanquantile(bl - br, 0.975), "matched_n": len(m),
                     "matched_surface": nauprc(m[t], m.surface_score), "matched_lm": nauprc(m[t], m.lm_score),
                     "matched_lm_ci_low": np.nanquantile(mbl, 0.025), "matched_lm_ci_high": np.nanquantile(mbl, 0.975),
                     "abs_smd_before": b.before_smd.abs().mean(), "abs_smd_after": b.after_smd.abs().mean()})
    t4 = pd.DataFrame(rows)
    t4.to_csv(args.out / "table4_types_and_controls.csv", index=False)
    pd.concat(bal).to_csv(args.out / "matching_balance.csv", index=False)
    for r in t4.itertuples():
        for k in ("lm", "surface", "diff_ci_low", "residualized", "drop_ci_low", "drop_ci_high", "matched_n",
                  "matched_surface", "matched_lm", "abs_smd_before", "abs_smd_after"):
            got[f"table4.{r.target}.{k}"] = getattr(r, k)

    # Table 5: scalar-feature probes on Mistral-7B-Instruct scores and the fixed KL references
    mi = direct[direct.model_name == MISTRAL_INST]
    rep = mi[mi.signal_name == REPR].assign(f=lambda d: d.layer.map(lambda v: f"repr_L{v:02d}"))
    rep = rep.pivot_table(index="unit_id", columns="f", values="score", aggfunc="first").reset_index()
    kl = mi[mi.signal_name == KL][["unit_id", "score"]].rename(columns={"score": "kl_update"})
    pf = frame.rename(columns={c: f"surface_{c}" for c in FEATURES}).merge(rep, on="unit_id", how="left") \
        .merge(kl, on="unit_id", how="left")
    surf_cols = sorted(c for c in pf.columns if c.startswith("surface_"))
    lm_cols = sorted(c for c in pf.columns if c.startswith("repr_L")) + ["kl_update"]
    rows = []
    for t in ("expert_transition", "event_onset"):
        tr, te = pf[pf.split == "dev"], pf[pf.split == "test"]
        for name, cols in [("KL score only", ["kl_update"]), ("Layerwise deltas + KL", lm_cols),
                           ("Surface + LM", surf_cols + lm_cols)]:
            pipe = Pipeline([("scale", StandardScaler()),
                             ("logistic", LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced"))])
            clf = GridSearchCV(pipe, {"logistic__C": [0.001, 0.01, 0.1, 1.0, 10.0]}, cv=GroupKFold(n_splits=5),
                               scoring="average_precision", refit=True)
            clf.fit(tr[cols].fillna(0).to_numpy(), tr[t].astype(int).to_numpy(), groups=tr.passage_id.to_numpy())
            p = clf.predict_proba(te[cols].fillna(0).to_numpy())[:, 1]
            rows.append({"target": t, "probe": name, "n_features": len(cols), "nauprc": nauprc(te[t], p)})
        for m in (MISTRAL_INST, MISTRAL_BASE):
            r = cm[(cm.target == t) & (cm.model_name == m) & (cm.signal_name == KL)].iloc[0]
            rows.append({"target": t, "probe": f"Fixed KL, {m.split('/')[1]}", "n_features": 0, "nauprc": r.test_nauprc})
    t5 = pd.DataFrame(rows)
    t5.to_csv(args.out / "table5_scalar_probes.csv", index=False)
    for r in t5.itertuples():
        got[f"table5.{r.target}.{r.probe}"] = r.nauprc

    # Reader audit (Table S1)
    from sklearn.metrics import cohen_kappa_score
    audit = pd.read_csv(data.DATA / "reader_audit.csv").merge(frame[[*KEY, "event_onset", "cur_event_count"]], on=KEY)
    wide = audit.pivot(index="case_id", columns="reader")
    for q in ("boundary_vote", "participant_change", "location_change"):
        got[f"audit.{q}.agree"] = int((wide[q].A == wide[q].B).sum())
        got[f"audit.{q}.kappa"] = cohen_kappa_score(wide[q].A, wide[q].B)
    for r in ("A", "B"):
        a = audit[audit.reader == r]
        yes = a.boundary_vote.eq("yes")
        got[f"audit.{r}.boundaries"] = int(yes.sum())
        got[f"audit.{r}.onset_gaps"] = f"{int(yes[a.event_onset].sum())}/{int(a.event_onset.sum())}"
        no_event = a.cur_event_count.eq(0)
        got[f"audit.{r}.no_event_gaps"] = f"{int(yes[no_event].sum())}/{int(no_event.sum())}"

    # KL update by model (supplement table and scaling figure)
    klm = cm[(cm.signal_name == KL) & (cm.context_condition == "local_512")]
    klm.pivot_table(index="model_name", columns="target", values="test_nauprc").to_csv(args.out / "kl_by_model.csv")

    check(got, args.out)


def check(got, out):
    expected = json.loads((ROOT / "results/expected.json").read_text())
    rows, bad = [], 0
    for k, v in expected.items():
        g = got.get(k)
        ok = g is not None and (round(float(g), 3) == round(float(v), 3) if isinstance(v, float) else g == v)
        if k.endswith(".p") and g is not None and v < 0.001:
            ok = g < 0.001
        bad += not ok
        rows.append({"key": k, "paper": v, "reproduced": g, "match": ok})
    pd.DataFrame(rows).to_csv(out / "check_against_paper.csv", index=False)
    print(f"{len(rows) - bad}/{len(rows)} paper numbers reproduced")
    if bad:
        print(pd.DataFrame(rows).query("~match").to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
