# Evaluation (tasks T21 / T24)

Scores diagnosis predictions against the gold labels. CPU only, no API calls. Outputs go to
`data/processed/eval/<run_name>/` (not committed).

## Input formats

`predictions.jsonl`: one line per case and config:

```json
{"case_id": "PMC..._01", "config": "rag", "top5": ["Dengue", "Malaria", "..."], "explanation": "...",
 "raw_output": "...", "n_retries": 0, "seconds": 3.2}
```

- `top5` is ordered best first. Each entry must be one of the 20 labels in `top_groups.csv`. Matching
  ignores case, extra spaces, leading numbering such as "1." and trailing punctuation. There are no
  synonyms: "TB" does not count as Tuberculosis.
- `top5` can be `null` or empty when the output could not be parsed.
- Several configs can share one file, or each config can have its own file.

Gold labels: `test_cases.jsonl` (`case_id`, `label`). Until the test file exists, the default is
`data/processed/dev_only/fake_test_cases.jsonl`, and results.md is then marked DEV ONLY.

`retrieval_results.jsonl` (optional): one line per case, `{"case_id": ..., "hits": [{"label": ...}, ...]}`.
This is the `retrieve.py` hit format; `"labels": [...]` also works. Add `"config"` only when
the RAG configs retrieved different cases.

## Run

```
python scripts/eval/evaluate.py --run_name test_v1 \
    --pred data/processed/predictions/no_rag.jsonl data/processed/predictions/rag.jsonl \
    --gold data/processed/test/test_cases.jsonl \
    --retrieval data/processed/predictions/retrieval_results.jsonl \
    --compare no_rag:rag
```

`--compare A:B` can be repeated. Without it, every pair of configs is compared, in input order.

## Output (`data/processed/eval/<run_name>/`)

| file | content |
|---|---|
| `results.md` | report tables: accuracy with Wilson 95% CI, macro, output quality, per label, top-10 confusions, paired comparison (fixed / broken, McNemar), RAG split |
| `results.csv` | one row per config: every number in sections 1-2 |
| `per_case.csv` | one row per config x case: gold, top-1, top-5, status, correct flags, retries, seconds, RAG labels |
| `per_label.csv`, `paired.csv`, `paired_cases.csv`, `rag_split.csv`, `confusion_<config>.csv` | the remaining tables |
| `confusion_<config>.png`, `per_label_<config>.png` | figures |

## Scoring rules

- **invalid** means one of three things:
  - the case has no prediction line (missing);
  - `top5` is not a usable list (unparsable);
  - the first entry is not one of the 20 labels (out_of_set).

  Invalid cases stay in the denominator and count as wrong.
- **top-5 correct:** the gold label is among the first 5 distinct valid labels.
- **macro:** the mean of the per-label accuracies over the labels that have test cases.
- **McNemar:** an exact two-sided binomial test on the cases that changed. The chi-square version is
  shown for reference. With few changed cases, use the exact p.

## Self-test

```
python scripts/eval/make_fake_predictions.py     # perfect + random predictions for the 25 dev cases
python scripts/checks/eval_selftest.py           # 24 checks; the perfect file must give 100%
```
