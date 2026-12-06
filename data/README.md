# EventBound-Lit data card

EventBound-Lit labels every sentence gap in 60 public-domain literary passages with five typed transition targets
derived from LitBank's expert event and entity annotations. It is meant for testing what a narrative transition
score responds to: each target comes with the same local surface features, so a score can be compared with, and
controlled for, how transitions are worded.

```python
import eventbound as eb
gaps = eb.load_gaps()                     # or: pandas.read_csv("data/labels.csv")
```

## Statistics

| | Dev | Test |
|---|---:|---:|
| Passages | 12 | 48 |
| Words | 6,285 | 24,766 |
| Sentences | 266 | 1,095 |
| Sentence gaps | 254 | 1,047 |
| Event onset | 48 (0.19) | 166 (0.16) |
| Character shift | 137 (0.54) | 551 (0.53) |
| Location shift | 72 (0.28) | 371 (0.35) |
| Entity shift | 170 (0.67) | 734 (0.70) |
| Broad union | 184 (0.72) | 776 (0.74) |

Parentheses give prevalence. Splits are by passage, so no passage contributes gaps to both splits. Use the
development split for every choice (model, layer, threshold, prompt, hyperparameter) and evaluate once on test.

## Files

`labels.csv`, one row per gap (1,301 rows):

| Field | Meaning |
|---|---|
| `passage_id`, `unit_id`, `prev_unit_id` | the gap lies between sentence `prev_unit_id` and sentence `unit_id` |
| `split` | `dev` or `test` |
| `event_onset` | the current sentence has a LitBank event mention and the previous sentence has none |
| `character_shift` | Jaccard distance between the PER mention sets of the two sentences is at least 0.75, and the current set is nonempty |
| `location_shift` | the same rule on LOC, GPE and FAC mentions |
| `entity_shift` | the same rule on all entity mentions |
| `expert_transition` | broad union: onset, character shift or location shift |
| `prev_event_count`, `cur_event_count` | number of distinct event mention strings in each sentence |
| `*_shift_score` | the Jaccard distances behind the three shift labels |

`sentences.csv`, one row per sentence (1,361 rows): `text`, its position `unit_index`, `is_first_unit`,
character offsets `char_start`/`char_end` into `passages/<passage_id>.txt`, `prev_context_char_end` (end of the
context an LM reads before this sentence), and `source_start`/`source_end`, the offsets of the sentence in
LitBank's BRAT text that the labels are computed from.

`passages.csv`: `passage_id`, `title`, `split`, and `litbank_id`, the LitBank file the passage comes from.
`passages/`: the passage texts.

`surface_features.csv`: the 19 local surface features of each gap (punctuation strength, a discourse-cue
indicator, lexical overlap, two fixed-interval priors, word and capitalized-word counts and their differences,
quotation markers, terminal punctuation of the previous sentence, a leading discourse cue, and log position). They
see only the two sentences and the sentence position, never the annotations. `eventbound.surface` computes them.

`litbank_annotations.csv`: LitBank event and entity mentions of the 60 source files (4,752 events, 8,199 entity
mentions) with BRAT offsets. A discontinuous span is stored as its outer extent.

`reader_audit.csv`: judgments of two independent readers on 130 test gaps from seven randomly drawn test passages
(260 rows). Readers saw the full preceding context and the current sentence but no labels or scores. Fields:
`boundary_vote` (does a new event begin with the current sentence), `participant_change`, `location_change`, and
`previous_sentence_content`, one of `ongoing_state_or_description`, `general_habit_or_commentary`,
`nonactual_or_hypothetical`, `heading_or_fragment`, `specific_action_or_change`, `mixed_or_unsure`. Readers appear
only as `A` and `B`; free-text notes and response times are not released. The readers agree on 125 of 130 boundary
judgments (Cohen's kappa 0.716).

`prompt_templates.csv`: the eight yes/no templates used for prompted judgments.

## How the labels are built

Sentences come from the passage texts. Each sentence is located in LitBank's BRAT text by whitespace-free string
match, and every event or entity span is assigned to each sentence whose character range it overlaps. Mention sets
hold lowercased mention strings, with no alias merging; the entity layer of the 60 files contains a single pronoun
among its 8,199 mentions. `scripts/build_labels.py` rebuilds all 6,505 label values (1,301 gaps by five targets)
from a LitBank checkout at commit `3e50db0` and checks that they match this release exactly.

## Intended use and limits

The targets are derived from expert annotations, not from readers marking event boundaries. Event onset is an
event proxy: in the reader audit, readers marked boundaries at 21% of onset gaps and at 2 to 3% of gaps whose
current sentence has no annotated event. The passages are English-language fiction from the late 18th to the early 20th century, so results
need not carry over to other genres, periods or languages. The test split is small (48 passages); report
passage-cluster bootstrap intervals, as `eventbound.metrics.paired_test` does.

## License and attribution

Passage texts are public-domain works distributed with LitBank. The event and entity annotations are from LitBank
(Bamman, Popat and Shen, NAACL 2019; Sims, Park and Bamman, ACL 2019), released under CC BY 4.0 at
https://github.com/dbamman/litbank. Changes: sentence-level alignment, label derivation, surface features. The
derived labels, features, reader judgments and per-gap scores are released under
[CC BY 4.0](LICENSE).
