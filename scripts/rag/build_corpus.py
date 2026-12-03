"""
RAG step 1 (T17) - build the retrieval corpus from the RAG pool. No API calls.

Input: data/processed/rag/rag_pool.parquet (eligible cases of the 20 selected groups, RAW text;
pool = candidate / rag_only).
Per label at most --cap (150) cases: rag_only cases first, then structuring candidates, each in a
seeded random order (seed 42). Exclusions (--exclude_case_ids / --exclude_article_ids, one id per
line) are removed BEFORE the cap, together with every case that shares an article with an
excluded case, so the cap is refilled from the remaining cases. Use this on Dec 7 for the test
cases; retrieve.py also applies the same lists at query time (no rebuild needed for safety).

Outputs: data/processed/rag/corpus.parquet (case_id, article_id, label, disease_specific, pool,
case_text) and corpus_manifest.json (counts, seed, cap, exclusions, case-id sha256).

  python scripts/rag/build_corpus.py
  python scripts/rag/build_corpus.py --exclude_case_ids data/processed/rag/exclude_case_ids.txt
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def build(pool: pd.DataFrame, cap: int, seed: int, excl_cases: set, excl_articles: set):
    """(corpus, removed) - removed = cases dropped by the exclusions (incl. same-article cases)."""
    unknown = excl_cases - set(pool["case_id"])
    arts = set(excl_articles) | set(pool.loc[pool["case_id"].isin(excl_cases), "article_id"])
    drop = pool["case_id"].isin(excl_cases) | pool["article_id"].isin(arts)
    removed, rest = pool[drop], pool[~drop]
    parts = []
    for label, g in rest.groupby("label", sort=True):
        order = pd.concat([g[g["pool"] == "rag_only"].sample(frac=1, random_state=seed),
                           g[g["pool"] != "rag_only"].sample(frac=1, random_state=seed)])
        parts.append(order.head(cap))
    corpus = pd.concat(parts, ignore_index=True)
    return corpus, removed, unknown


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=str(C.POOL_PATH))
    ap.add_argument("--out", default=str(C.CORPUS_PATH))
    ap.add_argument("--cap", type=int, default=150, help="max cases per label")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude_case_ids", default=None, help="file, one case_id per line")
    ap.add_argument("--exclude_article_ids", default=None, help="file, one article_id per line")
    args = ap.parse_args()

    pool = pd.read_parquet(args.pool)
    excl_c, excl_a = C.read_ids(args.exclude_case_ids), C.read_ids(args.exclude_article_ids)
    corpus, removed, unknown = build(pool, args.cap, args.seed, excl_c, excl_a)
    corpus = corpus[["case_id", "article_id", "label", "disease_specific", "pool", "case_text"]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(out, index=False)

    t = corpus.groupby(["label", "pool"]).size().unstack(fill_value=0).reindex(columns=["rag_only", "candidate"],
                                                                                 fill_value=0)
    t["corpus"] = t.sum(axis=1)
    t["pool_total"] = pool.groupby("label").size().reindex(t.index)
    t = t.sort_values(["corpus", "pool_total"], ascending=False)
    manifest = {"created_at": dt.datetime.now().isoformat(timespec="seconds"), "pool": args.pool,
                "cap": args.cap, "seed": args.seed, "order": "rag_only first, then candidate (seeded shuffle)",
                "n_cases": len(corpus), "n_articles": int(corpus["article_id"].nunique()),
                "case_ids_sha256": C.ids_sha256(corpus["case_id"]),
                "exclude_case_ids_file": args.exclude_case_ids, "exclude_article_ids_file": args.exclude_article_ids,
                "n_excluded_ids": len(excl_c), "n_excluded_articles_given": len(excl_a),
                "n_removed_from_pool": len(removed), "unknown_excluded_case_ids": sorted(unknown),
                "per_label": {k: {c: int(v) for c, v in r.items()} for k, r in t.iterrows()}}
    C.write_json(C.CORPUS_MANIFEST if args.out == str(C.CORPUS_PATH) else out.with_suffix(".manifest.json"),
                 manifest)

    print(f"# RAG corpus: {len(corpus)} cases, {corpus['article_id'].nunique()} articles, cap {args.cap}, "
          f"seed {args.seed} -> {out}\n")
    if excl_c or excl_a:
        print(f"- exclusions: {len(excl_c)} case ids + {len(excl_a)} article ids -> {len(removed)} pool cases "
              f"removed (same-article cases included)" + (f"; {len(unknown)} ids not in the pool" if unknown else ""))
    print("| label | rag_only | candidate | corpus | pool |\n|---|---|---|---|---|")
    for k, r in t.iterrows():
        print(f"| {k} | {r.rag_only} | {r.candidate} | {r.corpus} | {r.pool_total} |")
    print(f"| **total** | {int(t.rag_only.sum())} | {int(t.candidate.sum())} | {int(t.corpus.sum())} | "
          f"{int(t.pool_total.sum())} |")


if __name__ == "__main__":
    main()
