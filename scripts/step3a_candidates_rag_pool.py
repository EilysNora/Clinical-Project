"""
STEP 3A (tasks T09 + RAG pool) - structuring candidates and the RAG pool. No API calls.

Input: the frozen group selection (data/processed/step2/selection/top_groups.csv, checked
against selection.sha256), step 2c's case_groups.parquet (full corpus) and the raw case texts.

1. Structuring candidates (T09) for every selected + reserve group:
   - eligible <= CAP (115): all eligible cases;
   - else: a completeness proxy from the RAW text only (code, no LLM):
       has_exam      physical examination / vital-sign wording present            (0/1)
       has_lab       laboratory analyte names present (Hb, WBC, CRP, creatinine...) (0/1)
       has_imaging   imaging modality present (CT, MRI, X-ray, ultrasound, ...)    (0/1)
       n_lab_values  numbers with a laboratory unit (g/dL, mmol/L, x10^9/L, %...)   min(n, 20) / 20
       n_words       text length                                                  min(n, 1500) / 1500
     completeness = sum of the five (0-5); then CAP cases are taken ROUND-ROBIN across
     disease_specific: every subtype with >= MIN_BUCKET eligible cases of the group is its
     own bucket, the rarer subtypes share one bucket "(other subtypes)"; buckets in order of
     size, each round takes the most complete remaining case of each bucket (ties: case_id).
   -> data/processed/step3/structure_candidates.csv
2. RAG pool (RAW TEXT, no structuring): all eligible cases of the SELECTED groups (not the
   reserves) with case_id, article_id, label (= canonical_group), disease_specific, case_text,
   pool ("candidate" if in structure_candidates.csv, else "rag_only") and
   same_article_as_candidate (True if ANOTHER case of the same article is a structuring
   candidate of any selected / reserve group: retrieval leakage risk for that test case).
   -> data/processed/rag/rag_pool.parquet

  python scripts/step3a_candidates_rag_pool.py
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

CAP = 115
MIN_BUCKET = 10
OTHER_BUCKET = "(other subtypes)"

EXAM_RE = re.compile(r"\b(?:physical|clinical|general|systemic|neurologic\w*|abdominal|chest|cardiac|skin|ocular|"
                     r"ophthalmologic\w*|dermatologic\w*)\s+exam\w*|\bon\s+(?:physical\s+)?exam\w*|"
                     r"\bexamination\s+(?:revealed|showed|was|demonstrated|disclosed|found)|\bvital signs?\b|"
                     r"\bblood pressure\b|\bheart rate\b|\bpulse(?: rate)?\b|\brespiratory rate\b|"
                     r"\b(?:body )?temperature (?:of|was)\b|\bauscultat\w*|\bpalpa\w*|\bGlasgow\b|\bGCS\b",
                     re.IGNORECASE)
LAB_RE = re.compile(r"\bh(?:a)?emoglobin\b|\bHb\b|\bwhite (?:blood )?cells?\b|\bWBCs?\b|\bleu[ck]ocyt\w*|"
                    r"\bplatelets?\b|\bC-reactive\b|\bCRP\b|\bcreatinine\b|\bALT\b|\bAST\b|\bbilirubin\b|"
                    r"\bsodium\b|\bpotassium\b|\bESR\b|\berythrocyte sedimentation\b|\blactate\b|\balbumin\b|"
                    r"\bprocalcitonin\b|\bferritin\b|\bLDH\b|\burea\b|\bneutrophil\w*|\blymphocyt\w*")
IMAGING_RE = re.compile(r"\bCT\b|\bcomputed tomograph\w*|\bMRI\b|\bmagnetic resonance\b|\bX-?rays?\b|"
                        r"\bradiograph\w*|\bultraso\w*|\bsonograph\w*|\bechocardiogra\w*|\bPET\b|\bimaging\b",
                        re.IGNORECASE)
LAB_VALUE_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:[x×]\s*10\s*\^?\s*[0-9⁰-⁹]+|g/dL|g/dl|g/L|mg/dL|mg/dl|mg/L|"
                          r"mmol/L|mmol/l|[µμu]mol/L|[µμu]mol/l|U/L|U/l|IU/L|IU/mL|/mm3|/mm³|/[µμu]L|cells/|"
                          r"copies/mL|mEq/L|ng/mL|ng/ml|pg/mL|mm/h|mm/hr|%)")


def completeness(text: str) -> dict:
    t = text or ""
    n_vals = len(LAB_VALUE_RE.findall(t))
    n_words = len(t.split())
    f = {"has_exam": int(bool(EXAM_RE.search(t))), "has_lab": int(bool(LAB_RE.search(t))),
         "has_imaging": int(bool(IMAGING_RE.search(t))), "n_lab_values": n_vals, "n_words": n_words}
    f["completeness"] = round(f["has_exam"] + f["has_lab"] + f["has_imaging"] + min(n_vals, 20) / 20
                              + min(n_words, 1500) / 1500, 4)
    return f


def round_robin(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """k most complete cases, round-robin across disease_specific buckets."""
    sizes = df["disease_specific"].value_counts()
    df = df.assign(bucket=[s if sizes[s] >= MIN_BUCKET else OTHER_BUCKET for s in df["disease_specific"]])
    order = df["bucket"].value_counts().index.tolist()            # largest bucket first
    queues = {b: df[df["bucket"] == b].sort_values(["completeness", "case_id"], ascending=[False, True])
              for b in order}
    picks, pos = [], {b: 0 for b in order}
    while len(picks) < k:
        took = False
        for b in order:
            if len(picks) >= k:
                break
            if pos[b] < len(queues[b]):
                picks.append(queues[b].iloc[pos[b]])
                pos[b] += 1
                took = True
        if not took:
            break
    out = pd.DataFrame(picks)
    out["pick_order"] = range(1, len(out) + 1)
    return out


def check_selection(sel_dir: Path):
    sha = sel_dir / "selection.sha256"
    if not sha.exists():
        sys.exit(f"{sha} missing: run scripts/step2d_select_groups.py first")
    for line in sha.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        if name.endswith(".csv") and hashlib.sha256((sel_dir / name).read_bytes()).hexdigest() != h:
            sys.exit(f"{sel_dir / name} differs from the frozen {sha}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", default="data/processed/step2/selection")
    ap.add_argument("--groups", default="data/processed/step2/v2/full/case_groups.parquet")
    ap.add_argument("--cases", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--candidates_out", default="data/processed/step3/structure_candidates.csv")
    ap.add_argument("--rag_out", default="data/processed/rag/rag_pool.parquet")
    args = ap.parse_args()
    sel_dir = Path(args.selection)
    check_selection(sel_dir)
    top = pd.read_csv(sel_dir / "top_groups.csv")
    status = dict(zip(top["group"], top["status"]))
    chosen = [g for g in top["group"] if status[g] in ("selected", "reserve")]
    selected = [g for g in top["group"] if status[g] == "selected"]

    d = pd.read_parquet(args.groups)
    cases = pd.read_parquet(args.cases, columns=["case_id", "article_id", "case_text"])
    e = d[d["eligible"].astype(bool) & d["canonical_group"].isin(chosen)][
        ["case_id", "canonical_group", "disease_specific"]].merge(cases, on="case_id", how="left")
    if e["case_text"].isna().any():
        sys.exit("eligible cases without text")
    feats = pd.DataFrame([completeness(t) for t in e["case_text"]], index=e.index)
    e = pd.concat([e, feats], axis=1)

    # ---- 1. structuring candidates
    parts = []
    for g in chosen:
        x = e[e["canonical_group"] == g]
        if len(x) <= CAP:
            y = x.sort_values(["completeness", "case_id"], ascending=[False, True]).assign(
                bucket=x["disease_specific"], pick_order=range(1, len(x) + 1), selection_rule="all_eligible")
        else:
            y = round_robin(x, CAP).assign(selection_rule=f"top{CAP}_round_robin")
        parts.append(y.assign(group_status=status[g], group_eligible=len(x)))
    cand = pd.concat(parts, ignore_index=True)
    cols = ["case_id", "article_id", "canonical_group", "group_status", "group_eligible", "disease_specific",
            "bucket", "selection_rule", "pick_order", "completeness", "has_exam", "has_lab", "has_imaging",
            "n_lab_values", "n_words"]
    cand = cand[cols]
    Path(args.candidates_out).parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(args.candidates_out, index=False, encoding="utf-8", lineterminator="\n")

    # ---- 2. RAG pool (selected groups only, raw text)
    cand_ids = set(cand["case_id"])
    cand_by_article = cand.groupby("article_id")["case_id"].apply(set)
    pool = e[e["canonical_group"].isin(selected)].copy()
    pool["label"] = pool["canonical_group"]
    pool["pool"] = ["candidate" if c in cand_ids else "rag_only" for c in pool["case_id"]]
    pool["same_article_as_candidate"] = [bool(cand_by_article.get(a, set()) - {c})
                                         for c, a in zip(pool["case_id"], pool["article_id"])]
    pool = pool[["case_id", "article_id", "label", "disease_specific", "case_text", "pool",
                 "same_article_as_candidate"]].sort_values(["label", "case_id"]).reset_index(drop=True)
    Path(args.rag_out).parent.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(args.rag_out, index=False)

    # ---- report
    print(f"# Structuring candidates ({args.candidates_out}) and RAG pool ({args.rag_out})\n")
    print("| group | status | eligible | candidates | rule | mean completeness (cand / all) | "
          "subtypes in candidates | rag_only | rag_only same article as a candidate |")
    print("|---|---|---|---|---|---|---|---|---|")
    for g in chosen:
        c = cand[cand["canonical_group"] == g]
        a = e[e["canonical_group"] == g]
        p = pool[pool["label"] == g]
        ro = p[p["pool"] == "rag_only"]
        subs = ", ".join(f"{k} {v}" for k, v in c["bucket"].value_counts().items())
        print(f"| {g} | {status[g]} | {len(a)} | {len(c)} | {c['selection_rule'].iloc[0]} | "
              f"{c['completeness'].mean():.2f} / {a['completeness'].mean():.2f} | {subs} | "
              + (f"{len(ro)} | {int(ro['same_article_as_candidate'].sum())} |" if status[g] == "selected" else "- | - |"))
    sel_c = cand[cand["group_status"] == "selected"]
    print(f"\n- candidates: {len(cand)} ({len(sel_c)} selected + {len(cand) - len(sel_c)} reserve) in "
          f"{cand['article_id'].nunique()} articles")
    print(f"- RAG pool: {len(pool)} cases of {len(selected)} selected groups = {int((pool['pool'] == 'candidate').sum())} "
          f"candidate + {int((pool['pool'] == 'rag_only').sum())} rag_only; same_article_as_candidate True: "
          f"{int(pool['same_article_as_candidate'].sum())} ({int(((pool['pool'] == 'rag_only') & pool['same_article_as_candidate']).sum())} rag_only)")


if __name__ == "__main__":
    main()
