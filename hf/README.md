---
pretty_name: EventBound-Lit
language:
- en
license: cc-by-4.0
size_categories:
- 1K<n<10K
task_categories:
- text-classification
task_ids:
- multi-label-classification
tags:
- narrative
- event-segmentation
- discourse
- literature
- language-model-evaluation
- interpretability
source_datasets:
- extended|litbank
annotations_creators:
- expert-generated
language_creators:
- found
multilinguality:
- monolingual
configs:
- config_name: gaps
  default: true
  data_files:
  - split: dev
    path: gaps/dev-*.parquet
  - split: test
    path: gaps/test-*.parquet
- config_name: surface_features
  data_files:
  - split: dev
    path: surface_features/dev-*.parquet
  - split: test
    path: surface_features/test-*.parquet
- config_name: sentences
  data_files:
  - split: dev
    path: sentences/dev-*.parquet
  - split: test
    path: sentences/test-*.parquet
- config_name: passages
  data_files:
  - split: dev
    path: passages/dev-*.parquet
  - split: test
    path: passages/test-*.parquet
- config_name: litbank_annotations
  data_files:
  - split: dev
    path: litbank_annotations/dev-*.parquet
  - split: test
    path: litbank_annotations/test-*.parquet
- config_name: reader_audit
  data_files:
  - split: test
    path: reader_audit/test-*.parquet
- config_name: model_scores
  data_files:
  - split: dev
    path: model_scores/dev-*.parquet
  - split: test
    path: model_scores/test-*.parquet
- config_name: prompt_templates
  data_files:
  - split: train
    path: prompt_templates/train-*.parquet
---

# EventBound-Lit

EventBound-Lit is the benchmark of the AAAI-27 paper *EventBound-Lit: What Do Narrative Transition Scores
Measure?* It labels every sentence gap in 60 public-domain literary passages with five typed transition targets
derived from LitBank's expert event and entity annotations, and ships the local surface features and per-gap
language-model scores needed to test what a narrative transition score responds to.

- **Paper:** [EventBound-Lit: What Do Narrative Transition Scores Measure?](https://yupengtang.github.io/eventbound-lit/assets/eventbound-lit_extended.pdf) (AAAI 2027, with supplement)
- **Code:** https://github.com/yupengtang/eventbound-lit
- **Project page:** https://yupengtang.github.io/eventbound-lit/
- **Author:** Yupeng Tang, Georgia Institute of Technology

```python
from datasets import load_dataset

gaps = load_dataset("yupengtang/eventbound-lit")            # default config: dev (254) and test (1,047) gaps
feats = load_dataset("yupengtang/eventbound-lit", "surface_features")
```

## Task

Each example is the gap between two consecutive sentences of a passage. A transition score (for example an LM's
surprisal or the KL divergence between its next-token distributions before and after reading a sentence) should
rank gaps that carry a transition above gaps that do not. Scores are evaluated with prevalence-normalized AUPRC,
nAUPRC = (AUPRC - pi) / (1 - pi), on the test split, after every choice (model, layer, threshold, prompt) has been
made on the dev split. Splits are by passage. The companion code provides the metric, the passage-cluster bootstrap
and the 19-feature surface classifier used as a control.

## Configs and splits

| Config | Dev | Test | One row per |
|---|---:|---:|---|
| `gaps` (default) | 254 | 1,047 | sentence gap, with both sentences and the five targets |
| `surface_features` | 254 | 1,047 | sentence gap, with the 19 local surface features |
| `sentences` | 266 | 1,095 | sentence, with passage and LitBank offsets |
| `passages` | 12 | 48 | passage, with full text and LitBank source |
| `litbank_annotations` | 2,595 | 10,356 | LitBank event or entity mention in the 60 source files |
| `reader_audit` | | 260 | reader judgment (two readers, 130 test gaps) |
| `model_scores` | 326,136 | 1,344,348 | (gap, model, signal, layer) score for 33 LMs, four prompted models and five single cues |
| `prompt_templates` | | | prompt template (8, single split `train`) |

### Label statistics

| Target | Dev | Test |
|---|---:|---:|
| `event_onset` | 48 (0.19) | 166 (0.16) |
| `character_shift` | 137 (0.54) | 551 (0.53) |
| `location_shift` | 72 (0.28) | 371 (0.35) |
| `entity_shift` | 170 (0.67) | 734 (0.70) |
| `expert_transition` (broad union) | 184 (0.72) | 776 (0.74) |

Parentheses give prevalence. The passages contain 6,285 (dev) and 24,766 (test) words.

## Fields

`gaps`:

| Field | Type | Meaning |
|---|---|---|
| `passage_id`, `title` | string | passage and source work |
| `unit_id`, `prev_unit_id` | string | the gap lies between sentence `prev_unit_id` and sentence `unit_id` |
| `prev_text`, `text` | string | the two sentences |
| `event_onset` | bool | the current sentence has a LitBank event mention and the previous sentence has none |
| `character_shift` | bool | Jaccard distance between the two sentences' PER mention sets is at least 0.75, and the current set is nonempty |
| `location_shift` | bool | the same rule on LOC, GPE and FAC mentions |
| `entity_shift` | bool | the same rule on all entity mentions |
| `expert_transition` | bool | broad union: onset, character shift or location shift |
| `prev_event_count`, `cur_event_count` | int | distinct event mention strings in each sentence |
| `character_shift_score`, `location_shift_score`, `entity_shift_score` | float | the Jaccard distances behind the shift labels |

`surface_features`: `passage_id`, `unit_id` and 19 features computed from the two sentences and the sentence
position only: punctuation strength, a discourse-cue indicator, lexical overlap, two fixed-interval priors, word and
capitalized-word counts and their differences, capitalization ratios, quotation markers, terminal punctuation of the
previous sentence, a leading discourse cue, and log position.

`sentences`: `unit_id`, `passage_id`, `unit_index`, `is_first_unit`, `text`, `char_start`/`char_end` (offsets in
the passage text), `prev_context_char_end` (end of the context an LM reads before the sentence), and
`source_start`/`source_end` (offsets in LitBank's BRAT text, from which the labels are computed).

`litbank_annotations`: `passage_id`, `litbank_id`, `layer` (`events` or `entities`), `annotation_id`,
`annotation_type` (EVENT, PER, LOC, GPE, FAC, VEH, ORG), `source_start`, `source_end`, `text`. Discontinuous spans
are stored as their outer extent.

`reader_audit`: `case_id`, `passage_id`, `unit_id`, `reader` (`A` or `B`), `boundary_vote`, `participant_change`,
`location_change` (`yes`/`no`), and `previous_sentence_content`.

`model_scores`: `passage_id`, `unit_id`, `model_name`, `model_type` (`base`, `instruct`, `baseline`),
`context_condition` (`local_512`, `full_prefix`, `local_prompt_2500chars`, `sentence_gap`), `signal_family`,
`signal_name` (`unit_surprisal`, `prefix16_surprisal`, `context_entropy`, `top100_kl_update`,
`mean_pool_cosine_delta`, `prompt_logprob_margin`, or a surface cue), `layer` (-1 when not layer-specific),
`prompt_id`, `score`. Higher scores mean "more likely a transition" for every signal used in the paper.

## Construction

Passages are excerpts of the 60 public-domain novels and stories annotated in LitBank, split into sentences. Each
sentence is located in LitBank's BRAT text by whitespace-free string match, and every event or entity span is
assigned to each sentence whose character range it overlaps. Mention sets hold lowercased mention strings with no
alias merging; the entity layer of the 60 files contains a single pronoun among its 8,199 mentions. The labels in
this release use this corrected BRAT alignment; an independent implementation reproduces all 6,505 label values,
and the companion repository rebuilds them from a LitBank checkout at commit `3e50db0`.

## Reader audit

Two independent readers who are not authors of the paper judged 130 gaps from seven randomly drawn test passages.
They saw the full preceding context and the current sentence, but no labels, scores or model outputs. They agreed
on 125 of 130 boundary judgments (Cohen's kappa 0.716). Boundary rates were 3/14 for both readers at onset gaps,
against 2/95 and 3/95 at gaps whose current sentence has no annotated event. Readers appear only as `A` and `B`;
free-text notes and response times are not released.

## Intended use

The benchmark is meant for evaluating and diagnosing label-free transition scores from language models, with the
surface features as a control for how transitions are worded. The targets are derived from expert annotations; event
onset is an event proxy that is enriched for reader-marked boundaries. The passages are English-language fiction
from the late 18th to the early 20th century. With 48 test passages, report passage-cluster bootstrap intervals.

## License and attribution

Released under CC BY 4.0. Passage texts are public-domain works distributed with
[LitBank](https://github.com/dbamman/litbank). The event and entity annotations are LitBank's (Bamman, Popat and
Shen, 2019; Sims, Park and Bamman, 2019), licensed CC BY 4.0; changes: sentence alignment, typed transition labels,
surface features. The derived labels, features, reader judgments and model scores are by the EventBound-Lit
author.

## Citation

```bibtex
@inproceedings{tang2027eventboundlit,
  title     = {{EventBound-Lit}: What Do Narrative Transition Scores Measure?},
  author    = {Tang, Yupeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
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
