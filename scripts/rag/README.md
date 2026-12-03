# RAG retrieval module (tasks T17-T19)

Retrieves similar **cases** (raw case-report text) for one structured case. CPU only, no API
calls, no API key needed. Code is in `scripts/rag/`; every output goes to `data/processed/rag/`
(not committed: it contains case text).

## Setup (once)

Windows 11 / Python 3.12 (also works elsewhere):

```
python -m pip install -r requirements.txt
```

This installs `torch` (CPU), `transformers`, `sentence-transformers` and `faiss-cpu` among others.
The embedding models download on first use into the Hugging Face cache (`~/.cache/huggingface`):
`BAAI/bge-small-en-v1.5` (about 130 MB) and `NeuML/pubmedbert-base-embeddings` (about 440 MB).

Input file (from the owner, not in git): `data/processed/rag/rag_pool.parquet`.

## Commands (run from the repository root)

```
python scripts/rag/build_corpus.py                       # 1. corpus.parquet (cap 150 / label)
python scripts/rag/build_index.py --model bge-small --mode chunk   # 2. one index (recommended)
python scripts/rag/build_index.py --all                  #    or all 4: 2 models x {chunk, head}
python scripts/rag/retrieve.py --dev_case_id PMC10752045_01        # 3. try one case
python scripts/rag/retrieve.py --case_json my_case.json --method rrf --k 5
python scripts/rag/eval_retrieval.py                     # 4. evaluation of all built indexes
```

`my_case.json` holds `{"case_id": ..., "article_id": ..., "structured_fields": {...}}` or only the
`structured_fields` object. If `case_id` / `article_id` are given, that case and every case of the
same article are never returned.

Use it from Python (e.g. the diagnosis step):

```python
import sys; sys.path.insert(0, "scripts/rag")
from retrieve import Retriever
r = Retriever.load("bge-small", "chunk")              # loads index + model once
hits = r.search(case["structured_fields"], k=5, method="simple",
                query_case_id=case["case_id"], query_article_id=case["article_id"])
for h in hits:
    print(h["rank"], h["case_id"], h["label"], round(h["score"], 3), h["snippet"][:120])
```

Each hit has `rank, case_id, article_id, label, disease_specific, score, snippet, chunk_id`
(rrf hits also have `view_ranks` and `best_chunk_cosine`). With `simple`, `score` is the cosine
similarity of the best chunk; with `rrf` it is the fused RRF score (not a cosine).

## What each step does

| step | file | output (`data/processed/rag/`) |
|---|---|---|
| corpus | `build_corpus.py` | `corpus.parquet`, `corpus_manifest.json`: at most 150 cases per label, rag_only cases first, then structuring candidates (seed 42) |
| index | `build_index.py` | `index/<model>__<mode>/index.faiss`, `chunks.parquet`, `meta.json` (build time, size) |
| retrieve | `retrieve.py` | top-k cases for one structured case |
| evaluation | `eval_retrieval.py` | `eval/retrieval_eval.md` + csv / parquet |

- **Modes**: `chunk` = windows of 400 model tokens with 50 tokens of overlap, so a case has several
  vectors. `head` = one vector per case from its first 510 tokens (where the presentation usually is).
- **Methods**: `simple` joins all 8 fields into one query. `rrf` makes 3 queries: (chief complaint +
  HPI), (exam + labs + imaging) and (demographics + past history + exposures). Each query takes its
  top-20 chunks, which are mapped to cases, and the 3 rankings are combined with Reciprocal Rank
  Fusion (k = 60).
- The query case and every case from the same article are always excluded.

## Removing the test cases (Dec 7)

The test cases, and every case sharing an article with them, must never be retrieved.

1. Write the test case ids, one per line, to `data/processed/rag/exclude_case_ids.txt`. Optionally,
   write extra article ids to `data/processed/rag/exclude_article_ids.txt`.
2. **Safety net, no rebuild needed:** `retrieve.py` reads both files automatically if they exist.
   From Python, pass them explicitly:
   `Retriever.load(..., exclude_case_ids=ids)` or `r.add_exclusions(case_ids=ids)`.
   Articles of the excluded cases are excluded too.
3. **Clean corpus (recommended):** rebuild the corpus without them, so the cap of 150 per label is
   refilled from other cases, then rebuild the index (a few minutes on CPU):
   ```
   python scripts/rag/build_corpus.py --exclude_case_ids data/processed/rag/exclude_case_ids.txt
   python scripts/rag/build_index.py --model bge-small --mode chunk
   ```
   `corpus_manifest.json` records how many cases were removed.

Note: Leishmaniasis, Brucellosis and Dengue have no rag_only cases. Their corpus cases are all
structuring candidates, so excluding the test cases shrinks these three labels the most.
