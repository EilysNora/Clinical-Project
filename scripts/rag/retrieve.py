"""
RAG step 3 (T19) - retrieve similar CASES for one structured case. CPU only, no API calls.

Input: one case's structured_fields (agreed format: demographics, chief_complaint,
history_of_present_illness (string or list of sentences, joined), past_medical_history,
exposures_risk_factors, physical_exam_findings, lab_findings, imaging_findings).
Output: the top-k corpus cases (default 5), each {rank, case_id, article_id, label,
disease_specific, score, snippet, chunk_id}.

Methods:
  simple  all 8 fields joined into one query; chunks ranked by cosine; a case scores with its
          best chunk.
  rrf     three queries (common.QUERY_VIEWS): chief complaint + HPI; exam + labs + imaging;
          demographics + past history + exposures (an empty view is skipped). Each query takes
          its top-20 chunks; chunks -> cases (a case's best chunk gives its rank in that query);
          Reciprocal Rank Fusion over the three case rankings, score = sum 1/(60 + rank).
          snippet = the case's best-ranked chunk.
Always excluded: the query case itself and every case with the same article_id; plus the
exclusion lists (constructor / --exclude_*; by default data/processed/rag/exclude_case_ids.txt and
exclude_article_ids.txt if they exist) and every case sharing an article with an excluded case.

  python scripts/rag/retrieve.py --dev_case_id PMC10752045_01
  python scripts/rag/retrieve.py --case_json my_case.json --method rrf --k 5
  (my_case.json: {"case_id": ..., "article_id": ..., "structured_fields": {...}} or the fields alone)

From Python:
  from retrieve import Retriever
  r = Retriever.load("bge-small", "chunk")
  hits = r.search(fields, k=5, method="rrf", query_case_id=cid, query_article_id=aid)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RRF_K = 60
TOP_CHUNKS_PER_QUERY = 20
SNIPPET_CHARS = 400


class Retriever:
    def __init__(self, index_path, model=None, exclude_case_ids=(), exclude_article_ids=()):
        import faiss
        self.dir = Path(index_path)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(self.dir / "index.faiss"))
        self.chunks = pd.read_parquet(self.dir / "chunks.parquet")
        if len(self.chunks) != self.index.ntotal:
            sys.exit(f"{self.dir}: chunks.parquet and index.faiss do not match")
        self.model = model or C.load_model(self.meta["model"])
        self._case = self.chunks["case_id"].to_numpy()
        self._art = self.chunks["article_id"].to_numpy()
        self.case_article = dict(zip(self.chunks["case_id"], self.chunks["article_id"]))
        self.excl_cases, self.excl_articles = set(), set()
        self.add_exclusions(exclude_case_ids, exclude_article_ids)

    @classmethod
    def load(cls, model="bge-small", mode="chunk", **kw):
        return cls(C.index_dir(model, mode), **kw)

    def add_exclusions(self, case_ids=(), article_ids=()):
        """Exclude cases and articles for every later search (e.g. the test cases on Dec 7)."""
        self.excl_cases |= set(case_ids)
        self.excl_articles |= set(article_ids) | {self.case_article[c] for c in case_ids if c in self.case_article}

    # ------------------------------------------------------------------ core
    def _ranked_chunks(self, text: str, n: int, excl_c: set, excl_a: set) -> list:
        """[(row, score)] best-first, at most n valid chunks."""
        vec = C.encode(self.model, [text])
        k = self.index.ntotal                        # exact search over everything (small corpus)
        scores, idx = self.index.search(vec, k)
        out = []
        for i, s in zip(idx[0], scores[0]):
            if i < 0 or self._case[i] in excl_c or self._art[i] in excl_a:
                continue
            out.append((int(i), float(s)))
            if len(out) >= n:
                break
        return out

    def _hit(self, rank, row, score, extra=None) -> dict:
        c = self.chunks.iloc[row]
        h = {"rank": rank, "case_id": c.case_id, "article_id": c.article_id, "label": c.label,
             "disease_specific": c.disease_specific, "score": round(score, 6),
             "snippet": c.text[:SNIPPET_CHARS] + ("..." if len(c.text) > SNIPPET_CHARS else ""),
             "chunk_id": c.chunk_id}
        if extra:
            h.update(extra)
        return h

    def search(self, fields: dict, k=5, method="simple", query_case_id=None, query_article_id=None,
               exclude_case_ids=(), exclude_article_ids=(), query_text=None) -> list:
        """Top-k cases. `query_text` (simple only) replaces the joined fields."""
        excl_c = self.excl_cases | set(exclude_case_ids) | ({query_case_id} if query_case_id else set())
        excl_a = (self.excl_articles | set(exclude_article_ids) | ({query_article_id} if query_article_id else set())
                  | {self.case_article[c] for c in exclude_case_ids if c in self.case_article})
        if query_case_id in self.case_article:                  # same-article rule even without article_id
            excl_a.add(self.case_article[query_case_id])
        if method == "simple":
            text = query_text if query_text is not None else C.fields_text(fields, C.FIELDS)
            best = {}
            for row, s in self._ranked_chunks(text, self.index.ntotal, excl_c, excl_a):
                c = self._case[row]
                if c not in best:
                    best[c] = (row, s)
                    if len(best) >= k:
                        break
            return [self._hit(i + 1, row, s) for i, (row, s) in enumerate(best.values())]
        if method != "rrf":
            raise ValueError(f"unknown method {method}")
        fused, best_row, views = {}, {}, {}
        for view, names in C.QUERY_VIEWS.items():
            text = C.fields_text(fields, names)
            if not text:
                continue
            seen = []
            for row, s in self._ranked_chunks(text, TOP_CHUNKS_PER_QUERY, excl_c, excl_a):
                c = self._case[row]
                if c in seen:
                    continue
                seen.append(c)
                r = len(seen)
                fused[c] = fused.get(c, 0.0) + 1.0 / (RRF_K + r)
                views.setdefault(c, {})[view] = r
                if c not in best_row or (r, -s) < best_row[c][2:]:
                    best_row[c] = (row, s, r, -s)
        order = sorted(fused, key=lambda c: (-fused[c], -best_row[c][1]))[:k]
        return [self._hit(i + 1, best_row[c][0], fused[c], {"view_ranks": views[c], "best_chunk_cosine":
                                                              round(best_row[c][1], 6)})
                for i, c in enumerate(order)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--mode", default="chunk", choices=C.MODES)
    ap.add_argument("--method", default="simple", choices=["simple", "rrf"])
    ap.add_argument("--k", type=int, default=5)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--case_json", help="JSON file: one case {case_id, article_id, structured_fields} or the fields")
    src.add_argument("--dev_case_id", help="a case of data/processed/dev_only/fake_test_cases.jsonl")
    ap.add_argument("--exclude_case_ids", default=None,
                    help=f"file, one id per line (default {C.DEFAULT_EXCLUDE_CASES} if it exists)")
    ap.add_argument("--exclude_article_ids", default=None,
                    help=f"file, one id per line (default {C.DEFAULT_EXCLUDE_ARTICLES} if it exists)")
    args = ap.parse_args()

    if args.dev_case_id:
        cases = [json.loads(x) for x in open("data/processed/dev_only/fake_test_cases.jsonl", encoding="utf-8")]
        case = next((c for c in cases if c["case_id"] == args.dev_case_id), None)
        if case is None:
            sys.exit(f"{args.dev_case_id} is not in fake_test_cases.jsonl")
    else:
        case = json.loads(Path(args.case_json).read_text(encoding="utf-8"))
        if "structured_fields" not in case:
            case = {"structured_fields": case}
    ex_c = args.exclude_case_ids or (C.DEFAULT_EXCLUDE_CASES if C.DEFAULT_EXCLUDE_CASES.exists() else None)
    ex_a = args.exclude_article_ids or (C.DEFAULT_EXCLUDE_ARTICLES if C.DEFAULT_EXCLUDE_ARTICLES.exists() else None)
    r = Retriever.load(args.model, args.mode, exclude_case_ids=C.read_ids(ex_c), exclude_article_ids=C.read_ids(ex_a))
    hits = r.search(case["structured_fields"], k=args.k, method=args.method,
                    query_case_id=case.get("case_id"), query_article_id=case.get("article_id"))
    print(json.dumps({"query_case_id": case.get("case_id"), "index": str(r.dir), "method": args.method,
                      "excluded": {"case_ids": len(r.excl_cases), "article_ids": len(r.excl_articles)},
                      "hits": hits}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
