"""
STEP 2C (v2) - Evaluate the LLM label extraction (step2b --pilot) against the
manual labels in data/processed/review/*.csv, and compare with the v1 pilot.

Manual label semantics (from the step-1 reviews):
  yes     -> the case really is `disease`  => LLM disease_group must be that disease
  no      -> the case is NOT `disease`     => the case must be EXCLUDED by the filter
  partial -> ambiguous (co-infection, incidental, history ...) => listed only

Exclusion filter (v2) - a case is excluded from the target class if
  is_human_patient == false  OR  is_single_patient_case == false
  OR primary_infection_specific is null  OR  disease_group is not the target disease.

"Same disease" = synonym / subtype regex per target disease (SAME_DISEASE)
applied to disease_group (v2) or disease_normalized (v1).
"amoebic liver abscess" (old class name) is evaluated as amoebiasis.

Outputs (in --pilot_dir): pilot_report.md, pilot_comparison.csv
"""

import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd

REVIEW_GLOB = "data/processed/review/*.csv"
# later review rounds override earlier ones when a case was reviewed twice
REVIEW_ORDER = ["review_sample_labeled.csv", "review_sample_v2_labeled.csv",
                "review_sample_v3_labeled.csv"]
TARGET_ALIASES = {"amoebic liver abscess": "amoebiasis"}

# Decision 2026-11-26: v2 accepted for the full run with these two known errors.
# A "compatible with / suggestive of = suspected" prompt rule was rejected,
# because in this corpus such phrases are often the histopathological
# confirmation (e.g. PMC7350976 Strongyloides, PMC10730249 Schistosoma eggs).
KNOWN_ERRORS = {
    "PMC5994559_01": "TB suspected in chronic granulomatous disease; LLM: Tuberculosis, lab_confirmed "
                     "(quote: 'granulomas compatible with tuberculosis'). Accepted as known error.",
    "PMC10267364_01": "Glioblastoma regression with ambiguous flavivirus serology; LLM: Zika virus infection, "
                      "role incidental, clinical. Accepted as known error.",
}

_NOT_FREE_LIVING = r"^(?!.*(?:meningoencephalitis|naegleria|acanthamoeba|balamuthia|\bPAM\b|\bGAE\b))"
SAME_DISEASE = {
    "dengue": r"dengue|\bDENV\b|breakbone",
    "malaria": r"malaria|plasmodium|falciparum|vivax|knowlesi",
    "leptospirosis": r"leptospir|weil",
    "scrub typhus": r"scrub typhus|tsutsugamushi|orientia",
    "typhoid fever": r"typhoid|paratyphoid|enteric fever|\btyphi\b",
    "melioidosis": r"melioid|pseudomallei",
    "brucellosis": r"brucell|malta fever|undulant",
    "tuberculosis": r"tubercul|\bpott|scrofula|\bTB\b",
    "chikungunya": r"chikungunya|\bCHIKV\b",
    "zika": r"zika",
    "japanese encephalitis": r"japanese encephalitis",
    "rabies": r"rabies|lyssavirus|hydrophobia",
    "leishmaniasis": r"leishmani|kala.?azar",
    "schistosomiasis": r"schistosom|bilharz",
    "strongyloidiasis": r"strongyloid",
    "amoebiasis": _NOT_FREE_LIVING + r".*(?:amoeb|ameb|histolytica)",
    "cryptococcosis": r"cryptococc",
    "talaromycosis": r"talaromyc|marneffei|penicilliosis",
}


def same(target: str, value) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    target = TARGET_ALIASES.get(target, target)
    return re.search(SAME_DISEASE[target], value, re.IGNORECASE) is not None


def md(s, n=None) -> str:
    if isinstance(s, list):
        s = "; ".join(map(str, s))
    s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    s = s.replace("|", "/").replace("\n", " ").strip()
    return s[:n] + "…" if n and len(s) > n else s


def read_jsonl(path: Path) -> list:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.exists() else []


def load_reviews():
    files = sorted(glob.glob(REVIEW_GLOB),
                   key=lambda f: REVIEW_ORDER.index(Path(f).name) if Path(f).name in REVIEW_ORDER else 99)
    allr = pd.concat([pd.read_csv(f, usecols=["disease", "case_id", "label_correct", "notes"])
                      .assign(review_file=Path(f).name) for f in files], ignore_index=True)
    allr["label_correct"] = allr["label_correct"].astype(str).str.strip().str.lower()
    conflicts = allr.groupby("case_id")["label_correct"].nunique()
    n_conf = int((conflicts > 1).sum())
    return allr.drop_duplicates("case_id", keep="last").reset_index(drop=True), len(allr), n_conf, len(files)


def run_stats(req: pd.DataFrame, n_cases: int) -> list:
    if req.empty:
        return ["- (no request log)"]
    t = pd.to_datetime(req["time"])
    attempts = req["attempts"].sum() if "attempts" in req else len(req) + req.get("retries", pd.Series([0])).sum()
    return [
        f"- Requests: {len(req)} batches, {int(attempts)} API attempts "
        f"({int(attempts - len(req))} retries after 429/5xx); status: "
        + ", ".join(f"{k} {v}" for k, v in req["status"].value_counts().items()),
        f"- Time: {req['seconds'].sum() / 60:.1f} min in API calls, "
        f"{(t.max() - t.min()).total_seconds() / 60:.1f} min wall clock",
        f"- Tokens: {int(req['prompt_tokens'].sum()):,} input, {int(req['output_tokens'].sum()):,} output "
        f"(≈ {req['prompt_tokens'].sum() / max(1, n_cases):.0f} input tokens per case)",
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot_dir", default="data/processed/step2/v2/pilot")
    ap.add_argument("--v1_dir", default="data/processed/step2/pilot")
    args = ap.parse_args()
    pdir, v1dir = Path(args.pilot_dir), Path(args.v1_dir)

    rev, n_rows, n_conf, n_files = load_reviews()
    v2 = pd.DataFrame(read_jsonl(pdir / "labels_raw.jsonl")).drop_duplicates("case_id", keep="last")
    v1 = pd.DataFrame(read_jsonl(v1dir / "labels_raw.jsonl")).drop_duplicates("case_id", keep="last")
    v1 = v1[["case_id", "disease_normalized", "final_diagnosis"]].rename(
        columns={"disease_normalized": "v1_disease_normalized", "final_diagnosis": "v1_final_diagnosis"})
    req = pd.DataFrame(read_jsonl(pdir / "requests_log.jsonl"))

    df = rev.merge(v2, on="case_id", how="left").merge(v1, on="case_id", how="left")
    df["labelled"] = df["diagnosis_confirmed"].notna()
    df["v2_same"] = [same(t, v) for t, v in zip(df["disease"], df["disease_group"])]
    df["v1_same"] = [same(t, v) for t, v in zip(df["disease"], df["v1_disease_normalized"])]
    # exclusion filter for the target class (see docstring)
    df["excl_not_human"] = df["is_human_patient"].eq(False)
    df["excl_not_single"] = df["is_single_patient_case"].eq(False)
    df["excl_no_infection"] = df["primary_infection_specific"].isna()
    df["excl_other_disease"] = ~df["v2_same"]
    df["excluded"] = df[["excl_not_human", "excl_not_single", "excl_no_infection", "excl_other_disease"]].any(axis=1)
    df.drop(columns=["evidence_n_words"], errors="ignore").to_csv(
        pdir / "pilot_comparison.csv", index=False, encoding="utf-8-sig")

    lab = df[df["labelled"]]
    yes, no, part = (lab[lab["label_correct"] == k] for k in ("yes", "no", "partial"))
    yes_kept = yes[~yes["excluded"]]

    L = [
        "# Step 2 pilot v2: LLM label extraction vs. manual review",
        "",
        f"- Model: `{v2['model'].iloc[0]}`, prompt `{v2['prompt_version'].iloc[0]}` (temperature 0, JSON schema)",
        "- Input: full case_text up to 12,000 chars (longer: first 3,000 + last 9,000); "
        f"{int(v2['batch_size'].iloc[0]) if 'batch_size' in v2 else 5} cases per request",
        f"- Reviewed cases: {len(rev)} unique case_ids ({n_rows} rows in {n_files} review files; "
        f"label conflicts between rounds: {n_conf})",
        f"- Labelled by the LLM: {len(lab)} / {len(rev)}",
        *run_stats(req, len(lab)),
        "",
        "## Headline numbers (v1 -> v2)",
        "",
        "| Manual label | n | Metric | v1 | v2 |",
        "|---|---|---|---|---|",
        f"| yes | {len(yes)} | LLM names the same disease (v1 `disease_normalized`, v2 `disease_group`) | "
        f"{yes['v1_same'].sum()}/{len(yes)} = {yes['v1_same'].mean():.1%} | "
        f"**{yes['v2_same'].sum()}/{len(yes)} = {yes['v2_same'].mean():.1%}** |",
        f"| yes | {len(yes)} | … and kept by the full exclusion filter | – | "
        f"{len(yes_kept)}/{len(yes)} = {len(yes_kept) / max(1, len(yes)):.1%} |",
        f"| no | {len(no)} | correctly rejected (v1: disease not named; v2: exclusion filter) | "
        f"{(~no['v1_same']).sum()}/{len(no)} = {(~no['v1_same']).mean():.1%} | "
        f"**{no['excluded'].sum()}/{len(no)} = {no['excluded'].mean():.1%}** |",
        f"| partial | {len(part)} | kept by the filter as that disease (listed below) | – | "
        f"{(~part['excluded']).sum()}/{len(part)} |",
        "",
        "Why `no` cases were excluded (a case can meet several criteria): "
        + ", ".join(f"{c.replace('excl_', '')} {int(no[c].sum())}"
                    for c in ["excl_not_human", "excl_not_single", "excl_no_infection", "excl_other_disease"]),
        "",
        "Why `yes` cases were excluded: "
        + ", ".join(f"{c.replace('excl_', '')} {int(yes[c].sum())}"
                    for c in ["excl_not_human", "excl_not_single", "excl_no_infection", "excl_other_disease"]),
        "",
        "Other quality checks (v2):",
        "",
        f"- Evidence quote found verbatim in title/text: {lab['evidence_in_text'].mean():.1%}; "
        f"quotes longer than 25 words: {(lab['evidence_n_words'] > 25).sum()}",
        f"- primary_infection_specific = null: {lab['primary_infection_specific'].isna().sum()}; "
        f"is_human_patient = false: {int(lab['is_human_patient'].eq(False).sum())}; "
        f"is_single_patient_case = false: {int(lab['is_single_patient_case'].eq(False).sum())}; "
        f"multi_patient = true: {int(lab['multi_patient'].eq(True).sum())}",
        "- infection_role: " + ", ".join(f"{k} {v}" for k, v in lab["infection_role"].value_counts(dropna=False).items()),
        "- diagnosis_confirmed: " + ", ".join(f"{k} {v}" for k, v in lab["diagnosis_confirmed"].value_counts().items()),
        "",
        "## Agreement on `yes` by disease",
        "",
        "| Disease | yes cases | v1 same | v2 same (disease_group) | v2 kept by filter |",
        "|---|---|---|---|---|",
    ]
    for d, g in yes.groupby("disease"):
        L.append(f"| {d} | {len(g)} | {g['v1_same'].sum()} | {g['v2_same'].sum()} | {(~g['excluded']).sum()} |")

    cols = ("| case_id | my label | my note | v1 disease_normalized | v2 final_diagnosis | "
            "v2 primary_infection_specific | v2 disease_group | role | human / single | evidence |")

    def table(frame, title, note=""):
        out = ["", f"## {title}", ""] + ([note, ""] if note else []) + [cols, "|" + "---|" * 10]
        for r in frame.itertuples():
            hs = f"{'H' if r.is_human_patient is not False else 'animal'} / {'single' if r.is_single_patient_case is not False else 'multi'}"
            out.append(f"| {r.case_id} | {r.disease} ({r.label_correct}) | {md(r.notes, 110)} | "
                       f"{md(r.v1_disease_normalized, 50)} | {md(r.final_diagnosis, 70)} | "
                       f"{md(r.primary_infection_specific, 60)} | {md(r.disease_group, 40)} | {md(r.infection_role)} | "
                       f"{hs} | {md(r.evidence, 150)} |")
        if frame.empty:
            out.append("| – |" + " |" * 9)
        return out

    L += table(yes[~yes["v2_same"]], "Disagreements: `yes` cases where v2 disease_group is another disease")
    L += table(yes[yes["v2_same"] & yes["excluded"]], "`yes` cases with the right disease_group but excluded by another filter criterion")
    L += table(no[~no["excluded"]], "Disagreements: `no` cases NOT excluded by the v2 filter")
    L += ["", "### Known pilot errors (accepted, decision 2026-11-26)", "",
          "v2 was accepted for the full run (option 1). No 'compatible with / suggestive of = suspected' "
          "rule was added: in this corpus these phrases often ARE the histopathological confirmation "
          "(e.g. PMC7350976 Strongyloides, PMC10730249 Schistosoma eggs). No filtering at labelling time; "
          "filtering happens in the top-30 / split step.", ""]
    L += [f"- **{cid}**: {txt}" for cid, txt in KNOWN_ERRORS.items()]
    fixed = lab[(lab["label_correct"] == "yes") & ~lab["v1_same"] & lab["v2_same"]]
    L += table(fixed, "v1 `yes` disagreements fixed in v2")
    L += table(no[no["excluded"]], "`no` cases correctly excluded (for reference)")
    L += table(part, "`partial` cases: LLM output next to my notes")

    L += ["", "## Distinct `disease_group` strings (all 219 pilot cases)", "", "| disease_group | n |", "|---|---|"]
    for g, n in lab["disease_group"].fillna("(null)").value_counts().items():
        L.append(f"| {md(g)} | {n} |")
    missing = df[~df["labelled"]]
    if len(missing):
        L += ["", f"## Not labelled ({len(missing)})", "", ", ".join(missing["case_id"])]

    (pdir / "pilot_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:34]))


if __name__ == "__main__":
    main()
