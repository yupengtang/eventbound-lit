<h1 align="center">EventBound-Lit:<br>What Do Narrative Transition Scores Measure?</h1>

<p align="center">
  <b>Yupeng Tang</b><br>
  Georgia Institute of Technology<br>
  AAAI 2027
</p>

<p align="center">
  <a href="docs/assets/eventbound-lit_extended.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-b31b1b"></a>
  <a href="https://yupengtang.github.io/eventbound-lit/"><img alt="Project page" src="https://img.shields.io/badge/Project-page-2b6cb0"></a>
  <a href="https://huggingface.co/datasets/yupengtang/eventbound-lit"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-eventbound--lit-ffcc4d"></a>
  <a href="LICENSE"><img alt="Code license" src="https://img.shields.io/badge/code-MIT-555555"></a>
  <a href="data/LICENSE"><img alt="Data license" src="https://img.shields.io/badge/data-CC%20BY%204.0-555555"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.9%2B-555555">
</p>

<p align="center"><img src="docs/assets/overview.png" width="92%" alt="EventBound-Lit overview"></p>

**TL;DR.** Language-model surprise and update scores line up with narrative transitions, but on literary text a
classifier that sees only local surface form ranks those transitions more than twice as well, and regressing the
best LM score on surface features roughly halves it. EventBound-Lit gives typed transition targets with surface
controls so that a score's alignment can be separated from how transitions are worded.

## What is in this repository

| Path | Contents |
|---|---|
| `data/` | 60 public-domain LitBank passages, 1,361 sentences, labels for 1,301 sentence gaps, the 19 surface features, LitBank annotations, the reader audit, prompt templates. See the [data card](data/README.md). |
| `scores/` | Per-gap scores for every model and signal in the paper: 33 open-weight LMs (surprisal, entropy, KL update, per-layer hidden-state change), four prompted models, five single surface cues. |
| `eventbound/` | Small Python package: loaders, label construction, metrics, surface classifier, controls, model selection, LM scoring. |
| `scripts/` | Rebuild labels from raw LitBank, reproduce the paper tables, draw the figures, score a new model, run the full-state probes. |
| `results/expected.json` | Every number the reproduction script checks against the paper. |
| `docs/` | Project page (GitHub Pages). |
| `hf/` | Dataset card for the Hugging Face release. |

## Installation

```bash
git clone https://github.com/yupengtang/eventbound-lit.git
cd eventbound-lit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # pinned CPU analysis environment
pip install -e .                     # optional: import eventbound from anywhere
```

Scoring new models also needs `torch` and `transformers` (`pip install -e ".[lm]"`).

## Load the data

```python
from datasets import load_dataset
gaps = load_dataset("yupengtang/eventbound-lit")    # Hugging Face: dev (254) and test (1,047) gaps

import eventbound as eb
gaps = eb.load_gaps()                                # the same 1,301 gaps from this repository, as a DataFrame
```

The [Hugging Face dataset](https://huggingface.co/datasets/yupengtang/eventbound-lit) also has the configs
`surface_features`, `sentences`, `passages`, `litbank_annotations`, `reader_audit`, `model_scores` and
`prompt_templates`; `scripts/build_hf_dataset.py` builds it from `data/` and `scores/`.

Each row is the gap between two consecutive sentences of a passage. The five binary targets are `event_onset`,
`character_shift`, `location_shift`, `entity_shift` and the broad union `expert_transition` (onset, character or
location shift). Passages are split into 12 development and 48 test passages; models and thresholds are chosen on
development gaps only.

## Reproduce the paper

```bash
python -m pytest -q tests                         # smoke test, under a minute on a laptop
python scripts/reproduce_paper.py                 # Tables 1-6 (scalar rows), controls, audit; about 2 minutes
python scripts/make_figures.py                    # Figure 2 and Figure S1
```

`reproduce_paper.py` recomputes every number from the released labels and per-gap scores and compares it with
`results/expected.json`. It prints `115/115 paper numbers reproduced` and writes the tables to `results/`.

To rebuild the labels from the original annotations instead of trusting `data/labels.csv`:

```bash
git clone https://github.com/dbamman/litbank.git external/litbank
git -C external/litbank checkout 3e50db0ffc033d7ccbb94f4d88f6b99210328ed8
python scripts/build_labels.py --litbank external/litbank
# label values identical: 6505/6505
```

The full-state probes in Table 6 read layer-7 hidden states of Mistral-7B. Extraction runs the first nine decoder
blocks; the paper used float32 on CPU (about 40 minutes with 24 cores and 80 GB of memory):

```bash
python scripts/fullstate_probe.py extract --device cpu
python scripts/fullstate_probe.py probe
```

## Score your own model

```bash
python scripts/score_model.py --model Qwen/Qwen3-0.6B-Base       # all label-free signals, then evaluation
python scripts/evaluate.py my_scores.csv                          # any file with passage_id, unit_id, score
```

`evaluate.py` reports test nAUPRC, AUPRC and LocF1@1 on all five targets next to the development-trained surface
classifier, with a paired passage-cluster bootstrap interval for the difference. A score should cover all 1,047
test gaps, with higher values meaning a transition is more likely. If you select among several signals or layers,
select on the development split.

## Main results

Test nAUPRC (0 is the prevalence baseline, 1 is a perfect ranking). Each LM row is the model and layer chosen on
development data for that signal family and target.

| Signal | Broad union | Event onset |
|---|---:|---:|
| Surface classifier (19 features, dev-trained) | **0.441** | **0.096** |
| KL update | 0.193 | 0.009 |
| Context entropy | 0.114 | 0.031 |
| Representation change | 0.059 | 0.014 |
| Prefix surprisal | 0.052 | -0.003 |
| Prompted yes/no margin (Qwen2.5-0.5B-Instruct, pooled) | 0.013 | 0.006 |
| Unit surprisal | -0.013 | 0.008 |
| Best single surface cue | -0.006 | -0.005 |

The surface classifier leads the selected LM score by 0.249 on the broad union (95% CI [0.128, 0.372]) and by
0.083 on event onset (95% CI [0.022, 0.150]). Regressing the selected broad KL score on the 19 surface features,
without labels, lowers it from 0.193 to 0.093; on 542 feature-matched gaps it falls to 0.106.

| Target | Selected label-free LM signal | LM | Surface classifier |
|---|---|---:|---:|
| Broad union | Qwen3-0.6B-Base KL | 0.193 | 0.441 |
| Entity shift | Qwen3-0.6B-Base KL | 0.171 | 0.454 |
| Character shift | Llama-3.1-8B-Instruct entropy | 0.043 | 0.317 |
| Location shift | Qwen3-0.6B-Instruct entropy | 0.049 | 0.283 |
| Event onset | Llama-3.1-8B-Instruct representation change, layer 9 | 0.014 | 0.096 |

Probes trained on development gaps (Table 6) read model states directly. A logistic probe on the 4,096-dimensional
layer-7 state difference of Mistral-7B reaches 0.058 on event onset (95% CI [0.028, 0.104]) against 0.009 for fixed
KL from the same model, a paired difference of 0.048 (95% CI [-0.005, 0.097]); on the broad union it reaches 0.298
against 0.247. The concatenated states reduced to 128 principal components stay near zero (-0.016 and 0.007).
`scripts/fullstate_probe.py` reproduces these rows.

## Citation

```bibtex
@inproceedings{tang2027eventboundlit,
  title     = {{EventBound-Lit}: What Do Narrative Transition Scores Measure?},
  author    = {Tang, Yupeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Please also cite LitBank, whose annotations the labels are built from:

```bibtex
@inproceedings{sims2019literary,
  title     = {Literary Event Detection},
  author    = {Sims, Matthew and Park, Jong Ho and Bamman, David},
  booktitle = {Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  pages     = {3623--3634},
  year      = {2019}
}
@inproceedings{bamman2019annotated,
  title     = {An Annotated Dataset of Literary Entities},
  author    = {Bamman, David and Popat, Sejal and Shen, Sheng},
  booktitle = {Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics},
  pages     = {2138--2144},
  year      = {2019}
}
```

## License

Code is released under the [MIT License](LICENSE). The data in `data/` and `scores/` is released under
[CC BY 4.0](data/LICENSE). Passage texts are public-domain works taken from LitBank, and the event and entity
annotations are LitBank's (CC BY 4.0, Bamman et al.); the derived labels, features, reader judgments and scores are
ours under the same license.

## Acknowledgments

We thank the two readers who completed the audit. Experiments used the PACE cluster at the Georgia Institute of
Technology.
