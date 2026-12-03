"""
RAG step 4 - retrieval evaluation. CPU only, no API calls.

Sets
  dev    the 25 structured cases of data/processed/dev_only/fake_test_cases.jsonl (DEV ONLY:
         pilot cases, earlier prompt; 5 labels x 5).
  proxy  APPROXIMATE: --n_proxy (200) rag_only cases of the pool, spread evenly over the labels that
         have rag_only cases (seed 42). Query = the first ~1,500 characters of the RAW text, with the
         case's disease / pathogen terms masked ("[MASKED]") by the step-3 leakage checker term list
         (scripts/step3_structure_cases.leak_terms) PLUS EXTRA_MASK below: the checker's synonym list
         covers only the 6 pilot groups, and with it alone 76 of 200 queries still named their own
         disease (CMV, HBsAg, hydatid, ...). Treatment-drug terms are NOT masked. For the rrf
         method the three views are built from the masked text by routing sentences with keyword
         rules (exam / lab / imaging words -> view 2, history / exposure / demographic words ->
         view 3, the rest -> view 1). Raw text queried against raw text is easier than a structured
         case: proxy numbers are for COMPARING configurations, not absolute quality.
Grid: {simple, rrf} x {chunk, head} x {bge-small, pubmedbert} (indexes from build_index.py).
Metrics per query: hit@1 (top case has the query's label), hit@5 (any of the top 5), p@5 (share of
the top 5 with the label); per configuration also the share of retrieved slots that are COVID-19 or
Tuberculosis vs their share of the corpus (do big labels dominate?), and ms per query.
Chance level: hit@5 if 5 cases were drawn at random from the corpus = 1 - (1 - n_label / N)^5.

Outputs (data/processed/rag/eval/): retrieval_eval.md (tables), retrieval_eval.csv (one row per
set x configuration), per_query.parquet (every retrieved list), proxy_queries.parquet (masked
queries, for audit), label_distribution.csv (retrieved labels per configuration, dev set).

  python scripts/rag/eval_retrieval.py
  python scripts/rag/eval_retrieval.py --models bge-small --modes chunk   # one configuration
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
from retrieve import Retriever  # noqa: E402

DEV_PATH = Path("data/processed/dev_only/fake_test_cases.jsonl")
GROUPS = Path("data/processed/step2/v2/full/case_groups.parquet")
LOOKUP = Path("data/processed/step2/v2/full/group_lookup.csv")
BIG = ["COVID-19", "Tuberculosis"]
PROXY_CHARS = 1500
MASK = "[MASKED]"
# disease / pathogen names and abbreviations of the 14 selected groups that the step-3 checker's
# LEAK_SYNONYMS (6 pilot groups) does not cover; case-insensitive unless (?-i:...). Drugs excluded.
EXTRA_MASK = {
    "COVID-19": [r"COVID(?:-?19)?", r"SARS[- ]?CoV[- ]?2", r"coronavirus"],
    "Tuberculosis": [r"tubercul\w*", r"(?-i:TB|MTB|AFB)", r"acid[- ]fast", r"mycobacteri\w*"],
    "Aspergillosis": [r"aspergill\w*", r"fumigatus", r"(?-i:ABPA)"],
    "Candidiasis": [r"candid(?:a|ae|iasis|emia|aemia|al|ia)", r"albicans", r"auris", r"glabrata", r"thrush"],
    "Mucormycosis": [r"mucor\w*", r"rhizop\w*", r"rhizomucor\w*", r"zygomyc\w*", r"lichtheimia", r"cunninghamella", r"apophysomyces"],
    "HIV infection": [r"(?-i:HIV(?:-[12])?|AIDS)", r"human immunodeficiency virus", r"acquired immunodeficiency"],
    "Nontuberculous mycobacterial infection": [r"mycobacteri\w*", r"(?-i:NTM|MAC|AFB)", r"acid[- ]fast", r"avium",
                                               r"intracellulare", r"abscessus", r"chelonae", r"fortuitum", r"marinum",
                                               r"kansasii", r"haemophilum", r"xenopi"],
    "Epstein-Barr virus infection": [r"(?-i:EBV)", r"Epstein[- ]Barr", r"mononucleosis", r"Paul[- ]Bunnell",
                                     r"heterophile"],
    "Cytomegalovirus infection": [r"(?-i:CMV|HCMV)", r"cytomegalo\w*", r"owl'?s[- ]eye"],
    "Varicella-zoster virus infection": [r"(?-i:VZV|HZO)", r"varicella\w*", r"zoster\w*", r"chicken ?pox", r"shingles"],
    "Echinococcosis": [r"echinococc\w*", r"hydatid\w*", r"granulosus", r"multilocularis"],
    "Syphilis": [r"syphili\w*", r"treponem\w*", r"pallidum", r"(?-i:VDRL|RPR|TPHA|TPPA|FTA-ABS)", r"luetic", r"chancre"],
    "Cryptococcosis": [r"cryptococc\w*", r"neoformans", r"gattii"],
    "Herpes simplex virus infection": [r"(?-i:HSV(?:-?[12])?)", r"herpes simplex", r"herpetic\w*"],
    "Hepatitis B": [r"(?-i:HBV|HBsAg|HBeAg|HBcAg|anti-HBc|anti-HBs|HBV DNA)", r"hepatitis B"],
    "Influenza": [r"influenza\w*", r"(?-i:H1N1|H3N2|H5N1)", r"flu"],
    "Nocardiosis": [r"nocardi\w*", r"farcinica", r"asteroides", r"brasiliensis"],
    "Leishmaniasis": [], "Brucellosis": [], "Dengue": [],     # pilot groups: covered by the checker
}
BACKGROUND_RE = re.compile(r"\bhistory\b|\bpast\b|\bknown\b|\bprevious(?:ly)?\b|\bdiabet\w*|\bhypertens\w*|\bsmok\w*|"
                           r"\balcohol\w*|\btravel\w*|\bcontact\b|\boccupation\w*|\bfarmer\b|\bworker\b|\bresid\w*|"
                           r"\bimmigra\w*|\bvaccin\w*|\btransplant\w*|\bimmunosuppress\w*|\bpregnan\w*|"
                           r"\byears?[- ]old\b|\bborn\b|\bnative of\b|\blives? in\b|\bliving in\b|\banimal\w*|"
                           r"\bcattle\b|\bgoats?\b|\bdogs?\b|\bmosquito\w*", re.IGNORECASE)


# ------------------------------------------------------------------ data
def load_dev():
    out = []
    for line in open(DEV_PATH, encoding="utf-8"):
        c = json.loads(line)
        out.append({"case_id": c["case_id"], "article_id": c["article_id"], "label": c["label"],
                    "fields": c["structured_fields"], "query_text": None})
    return out


def allocate(avail: pd.Series, n: int) -> dict:
    """Even split of n over labels, never more than available; leftovers go to labels with room."""
    alloc = {k: 0 for k in avail.index}
    left = n
    while left > 0:
        room = [k for k in avail.index if alloc[k] < avail[k]]
        if not room:
            break
        share = max(1, left // len(room))
        for k in sorted(room, key=lambda x: (avail[x] - alloc[x])):
            add = min(share, avail[k] - alloc[k], left)
            alloc[k] += add
            left -= add
            if left == 0:
                break
    return alloc


def cut(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    t = text[:n]
    return t[:t.rfind(" ")] if " " in t[n // 2:] else t


def pseudo_fields(text: str) -> dict:
    """Proxy only: route the sentences of a raw text into the three retrieval views."""
    import step3_structure_cases as s3
    from step3a_candidates_rag_pool import EXAM_RE, IMAGING_RE, LAB_RE, LAB_VALUE_RE
    v = {"history_of_present_illness": [], "physical_exam_findings": [], "past_medical_history": []}
    for s in (x.strip() for x in s3.SENTENCE_SPLIT.split(text)):
        if not s:
            continue
        if EXAM_RE.search(s) or LAB_RE.search(s) or IMAGING_RE.search(s) or LAB_VALUE_RE.search(s):
            v["physical_exam_findings"].append(s)
        elif BACKGROUND_RE.search(s):
            v["past_medical_history"].append(s)
        else:
            v["history_of_present_illness"].append(s)
    return v


def load_proxy(n: int, seed: int):
    import step3_structure_cases as s3
    pool = pd.read_parquet(C.POOL_PATH)
    ro = pool[pool["pool"] == "rag_only"]
    alloc = allocate(ro.groupby("label").size(), n)
    sample = pd.concat([ro[ro["label"] == k].sample(v, random_state=seed) for k, v in alloc.items() if v],
                       ignore_index=True)
    g = pd.read_parquet(GROUPS, columns=["case_id", "canonical_group", "disease_specific", "pathogen"])
    sample = sample.drop(columns=["disease_specific"]).merge(g, on="case_id", how="left")
    lookup = pd.read_csv(LOOKUP)
    out, audit = [], []
    for r in sample.to_dict("records"):
        pats = [(lab, rx) for lab, rx in s3.leak_terms(r, lookup) if not lab.startswith(s3.TREAT_PREFIX)]
        pats += [(rx, re.compile(r"(?<!\w)" + rx + r"(?!\w)", re.IGNORECASE)) for rx in EXTRA_MASK.get(r["label"], [])]
        q = cut(r["case_text"], PROXY_CHARS)
        n_masked = 0
        for _, rx in sorted(pats, key=lambda p: -len(p[0])):          # longer terms first
            q, k = rx.subn(MASK, q)
            n_masked += k
        left = sum(len(rx.findall(q)) for _, rx in pats)
        out.append({"case_id": r["case_id"], "article_id": r["article_id"], "label": r["label"],
                    "fields": pseudo_fields(q), "query_text": q})
        audit.append({"case_id": r["case_id"], "label": r["label"], "n_masked": n_masked, "terms_left": left,
                      "query_text": q})
    return out, pd.DataFrame(audit), alloc


# ------------------------------------------------------------------ evaluation
def run(retr: Retriever, queries: list, method: str, k: int = 5) -> list:
    rows = []
    for q in queries:
        t = time.time()
        if method == "simple":
            hits = retr.search(q["fields"], k=k, method="simple", query_case_id=q["case_id"],
                               query_article_id=q["article_id"], query_text=q["query_text"])
        else:
            hits = retr.search(q["fields"], k=k, method="rrf", query_case_id=q["case_id"],
                               query_article_id=q["article_id"])
        ms = (time.time() - t) * 1000
        labels = [h["label"] for h in hits]
        assert all(h["case_id"] != q["case_id"] and h["article_id"] != q["article_id"] for h in hits)
        rows.append({"case_id": q["case_id"], "label": q["label"], "retrieved_ids": [h["case_id"] for h in hits],
                     "retrieved_labels": labels, "hit1": bool(labels[:1] == [q["label"]]),
                     "hit5": q["label"] in labels[:5], "p5": sum(x == q["label"] for x in labels[:5]) / 5, "ms": ms})
    return rows


def summarise(rows: list, corpus_share_big: float) -> dict:
    df = pd.DataFrame(rows)
    flat = [x for ls in df["retrieved_labels"] for x in ls]
    big = sum(x in BIG for x in flat) / max(1, len(flat))
    top = pd.Series(flat).value_counts(normalize=True).head(3)
    return {"n": len(df), "hit@1": df["hit1"].mean(), "hit@5": df["hit5"].mean(), "p@5": df["p5"].mean(),
            "big_share": big, "big_share_corpus": corpus_share_big,
            "top_labels": ", ".join(f"{k} {v:.0%}" for k, v in top.items()), "ms_per_query": df["ms"].mean()}


def chance_hit5(labels: list, corpus: pd.DataFrame) -> float:
    n = corpus.groupby("label").size()
    N = len(corpus)
    return float(np.mean([1 - (1 - n.get(lab, 0) / N) ** 5 for lab in labels]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(C.MODELS))
    ap.add_argument("--modes", nargs="+", default=list(C.MODES))
    ap.add_argument("--methods", nargs="+", default=["simple", "rrf"])
    ap.add_argument("--n_proxy", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_parquet(C.CORPUS_PATH)
    share_big = corpus["label"].isin(BIG).mean()
    dev = load_dev()
    proxy, audit, alloc = load_proxy(args.n_proxy, args.seed)
    audit.to_parquet(C.EVAL_DIR / "proxy_queries.parquet", index=False)
    sets = {"dev": dev, "proxy": proxy}
    chance = {s: chance_hit5([q["label"] for q in qs], corpus) for s, qs in sets.items()}

    results, per_query = [], []
    for m in args.models:
        model = C.load_model(m)
        for mode in args.modes:
            d = C.index_dir(m, mode)
            if not (d / "index.faiss").exists():
                sys.exit(f"{d} missing: python scripts/rag/build_index.py --model {m} --mode {mode}")
            retr = Retriever(d, model=model)
            for method in args.methods:
                for s, qs in sets.items():
                    rows = run(retr, qs, method)
                    per_query += [{**r, "set": s, "model": m, "mode": mode, "method": method} for r in rows]
                    results.append({"set": s, "model": m, "mode": mode, "method": method,
                                    **summarise(rows, share_big)})
                    r = results[-1]
                    print(f"{s:5} {m:10} {mode:5} {method:6} hit@1 {r['hit@1']:.2f} hit@5 {r['hit@5']:.2f} "
                          f"p@5 {r['p@5']:.2f} big {r['big_share']:.0%} {r['ms_per_query']:.0f} ms", flush=True)
    res = pd.DataFrame(results)
    res.to_csv(C.EVAL_DIR / "retrieval_eval.csv", index=False)
    pq = pd.DataFrame(per_query)
    pq.to_parquet(C.EVAL_DIR / "per_query.parquet", index=False)
    dist = (pq[pq["set"] == "dev"].explode("retrieved_labels")
            .groupby(["model", "mode", "method", "retrieved_labels"]).size().rename("n").reset_index())
    dist.to_csv(C.EVAL_DIR / "label_distribution.csv", index=False)

    # ---- markdown report
    L = ["# RAG retrieval evaluation", "",
         f"- Corpus: {len(corpus)} cases (cap 150 / label), COVID-19 + Tuberculosis = {share_big:.1%} of the cases",
         f"- dev: {len(dev)} structured pilot cases (DEV ONLY) | proxy: {len(proxy)} rag_only cases, raw text "
         f"(first {PROXY_CHARS} chars, disease / pathogen terms masked) - **PROXY ONLY**",
         f"- proxy labels: {', '.join(f'{k} {v}' for k, v in alloc.items() if v)}; labels without rag_only cases "
         f"(not in proxy): {', '.join(k for k, v in alloc.items() if not v) or 'none'}" if alloc else "",
         f"- proxy masking: {int(audit['n_masked'].sum())} terms masked, {int((audit['n_masked'] == 0).sum())} queries "
         f"without any masked term, {int(audit['terms_left'].sum())} terms left after masking",
         f"- chance hit@5 (5 random corpus cases): dev {chance['dev']:.2f}, proxy {chance['proxy']:.2f}", "",
         "| set | model | mode | method | hit@1 | hit@5 | p@5 | COVID+TB share of retrieved | top retrieved labels | ms/query |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.sort_values(["set", "hit@5", "hit@1"], ascending=[True, False, False]).iterrows():
        L.append(f"| {r['set']}{' (proxy)' if r['set'] == 'proxy' else ''} | {r['model']} | {r['mode']} | "
                 f"{r['method']} | {r['hit@1']:.2f} | {r['hit@5']:.2f} | {r['p@5']:.2f} | {r['big_share']:.0%} "
                 f"(corpus {r['big_share_corpus']:.0%}) | {r['top_labels']} | {r['ms_per_query']:.0f} |")
    # per-label hit@5, proxy, every configuration
    pl = (pq[pq["set"] == "proxy"].assign(cfg=lambda x: x["model"] + "/" + x["mode"] + "/" + x["method"])
          .pivot_table(index="label", columns="cfg", values="hit5", aggfunc="mean"))
    L += ["", "## Proxy hit@5 per label (approximate)", "", "| label | " + " | ".join(pl.columns) + " |",
          "|---|" + "---|" * len(pl.columns)]
    L += [f"| {k} | " + " | ".join(f"{v:.2f}" for v in r.values) + " |" for k, r in pl.iterrows()]
    # dev: label distribution of retrieved cases
    dv = (dist.assign(cfg=lambda x: x["model"] + "/" + x["mode"] + "/" + x["method"])
          .pivot_table(index="retrieved_labels", columns="cfg", values="n", fill_value=0, aggfunc="sum"))
    dv = dv.loc[dv.sum(axis=1).sort_values(ascending=False).index]
    L += ["", "## Dev set: labels of the retrieved cases (25 queries x 5)", "",
          "| retrieved label | " + " | ".join(dv.columns) + " |", "|---|" + "---|" * len(dv.columns)]
    L += [f"| {k} | " + " | ".join(str(int(v)) for v in r.values) + " |" for k, r in dv.iterrows()]
    (C.EVAL_DIR / "retrieval_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
