"""
Task T16 - DEV-ONLY data for the LLM / evaluation code: fake_test_cases.jsonl. No API calls.

NOT the test set: these are the step-3 PILOT cases (structured by an earlier prompt), kept only
where the case's group is SELECTED (data/processed/step2/selection/top_groups.csv). They exist
so that teammates can build and debug the diagnosis / evaluation code before the real
structured test cases exist. Never report results on them.

Source: data/processed/step3/pilot/structured_v2_1.jsonl (structure_v1 + the deterministic v2.1
cut; under checker v4 it leaks in 1 of the 25 kept cases, structure_v2's pilot in 11).
Format per line (the agreed format): case_id, article_id, structured_fields, label
(= canonical_group). structured_fields uses the structure_v3 FINAL layout: demographics and
chief_complaint strings, history_of_present_illness a LIST of sentences, the other six fields
lists of strings. Malaria is a reserve group, so its 5 pilot cases are not included.

Output: data/processed/dev_only/fake_test_cases.jsonl + README_DEV_ONLY.md (with the case list
and any remaining leakage hits under the current checker).

  python scripts/make_dev_fake_test_cases.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3_structure_cases as s3  # noqa: E402  (checker, sentence split)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="data/processed/step3/pilot/structured_v2_1.jsonl")
    ap.add_argument("--sample", default="data/processed/step3/pilot/sample.csv")
    ap.add_argument("--selection", default="data/processed/step2/selection/top_groups.csv")
    ap.add_argument("--cases", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--lookup", default="data/processed/step2/v2/full/group_lookup.csv")
    ap.add_argument("--out_dir", default="data/processed/dev_only")
    args = ap.parse_args()

    top = pd.read_csv(args.selection)
    selected = set(top.loc[top["status"] == "selected", "group"])
    sample = pd.read_csv(args.sample)
    arts = pd.read_parquet(args.cases, columns=["case_id", "article_id"]).set_index("case_id")["article_id"]
    lookup = pd.read_csv(args.lookup)
    recs = {r["case_id"]: r for r in (json.loads(l) for l in open(args.source, encoding="utf-8") if l.strip())}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, dropped, leaks = [], [], []
    for s in sample.to_dict("records"):
        cid, grp = s["case_id"], s["canonical_group"]
        if grp not in selected:
            dropped.append(f"{cid} ({grp}: not a selected group)")
            continue
        sf = recs[cid]["structured_fields"]
        hpi = sf.get("history_of_present_illness") or ""
        fields = {"demographics": sf.get("demographics") or "", "chief_complaint": sf.get("chief_complaint") or "",
                  "history_of_present_illness": hpi if isinstance(hpi, list) else
                  [x.strip() for x in s3.SENTENCE_SPLIT.split(hpi) if x.strip()]}
        for f in s3.LIST_FIELDS[1:]:
            fields[f] = list(sf.get(f) or [])
        rows.append({"case_id": cid, "article_id": arts[cid], "structured_fields": fields, "label": grp})
        pats = s3.leak_terms(s, lookup)
        leaks += [(cid, h["field"], h["matched"], h["item"]) for h in s3.leakage_hits(cid, fields, pats)
                  if h["hit_class"] == "leakage"]

    path = out_dir / "fake_test_cases.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = pd.Series([r["label"] for r in rows]).value_counts()
    readme = [
        "# DEV ONLY - fake_test_cases.jsonl", "",
        "**Not the test set. Do not report any result on these cases.** They are the step-3 pilot cases, "
        "structured by an earlier prompt, given to teammates only to build and debug the diagnosis / "
        "evaluation code until the real structured test cases exist (structure_v3).", "",
        f"- Source: `{args.source}` (structure_v1 + deterministic v2.1 cut), groups filtered by `{args.selection}`",
        f"- {len(rows)} cases: " + ", ".join(f"{k} {v}" for k, v in counts.items()),
        "- Format per line: `case_id`, `article_id`, `structured_fields`, `label` (= canonical_group)",
        "- `structured_fields`: demographics and chief_complaint are strings; history_of_present_illness is a "
        "LIST of sentences (structure_v3 layout); past_medical_history, exposures_risk_factors, "
        "physical_exam_findings, lab_findings, imaging_findings are lists of strings",
        f"- Not included: {', '.join(dropped) if dropped else 'none'}",
        f"- Remaining disease-name leakage (checker {s3.CHECKER_VERSION}): {len(leaks)} hit(s)"
        + (" in " + ", ".join(sorted({c for c, *_ in leaks})) if leaks else ""), ""]
    readme += [f"  - {c} ({fld}) '{m}': {it[:200]}" for c, fld, m, it in leaks]
    (out_dir / "README_DEV_ONLY.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print("\n".join(readme))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
