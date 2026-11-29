"""
STEP 3 (pilot) - side-by-side comparison of two judged structuring runs (no API).

Default: structure_v1 pilot as judged (pilot/judge_claude.jsonl, file structured_v2_1.jsonl)
vs. structure_v2 (pilot_v2/judge_claude.jsonl, file structured_final.jsonl). Both judge
files come from scripts/step3_judge_report.py (Claude Code as judge). Rule-checker hits are
recomputed for both structured files with the CURRENT checker, so the leakage rows compare
like with like (the v1 numbers therefore differ from the checker-v2 numbers of its run).

Targets (user, 2026-11-28) for the new run: leakage after rerun 0 or every leaking case
flagged leak_unresolved; treatment_outcome <= 3 items; non-confirmatory
diagnostic_confirmation entries <= 5; supported >= 97 % (item level).

Output: <b_dir>/v1_vs_v2.md and section <!-- v1_vs_v2 --> of <b_dir>/run_summary.md

  python scripts/step3_compare_versions.py
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3_structure_cases as s3  # noqa: E402

DX_TYPES = ["negative_test", "other_disease", "diagnosis_statement", "treatment_response", "follow_up",
            "no_result", "distorted"]


def load_jsonl(p: Path) -> list:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def metrics(d: Path, lookup: pd.DataFrame) -> dict:
    rows = load_jsonl(d / "judge_claude.jsonl")
    src = d / rows[0]["structured_file"]
    recs = {r["case_id"]: r for r in load_jsonl(src)}
    sample = pd.read_csv(d / "sample.csv")
    pats = {r["case_id"]: s3.leak_terms(r, lookup) for r in sample.to_dict("records")}
    hits = [h for c, r in recs.items() for h in s3.leakage_hits(c, r.get("structured_fields", {}), pats[c])]
    items = [x for r in rows for x in r["items"]]
    flags = Counter(x["flag"] for x in items if x["flag"])
    dx = [x for r in rows for x in r["diagnostic_confirmation"]]
    dx_issue = Counter(x["issue"] for x in dx if x["issue"])
    course = [x for r in rows for x in r.get("course_after_diagnosis", [])]
    leak_cases = {h["case_id"] for h in hits if h["hit_class"] == "leakage"}
    unresolved = {r["case_id"] for r in rows if r["leak_unresolved"]}
    m = {"label": f"{rows[0].get('prompt_version') or '?'} ({src.name})", "n_cases": len(rows),
         "n_items": len(items), "supported": sum(x["verdict"] == "supported" for x in items),
         "distorted": sum(x["verdict"] == "distorted" for x in items),
         "unsupported": sum(x["verdict"] == "unsupported" for x in items),
         "treatment_outcome": flags["treatment_outcome"], "masked_vague": flags["masked_vague"],
         "semantic_leak": flags["semantic_leak"],
         "dx_total": len(dx), "dx_nonconf": sum(dx_issue.values()), "dx_issue": dx_issue,
         "course_total": len(course), "course_issues": sum(1 for x in course if x["issue"]),
         "dropped": sum(r["n_dropped"] for r in rows), "dropped_cases": sum(r["n_dropped"] > 0 for r in rows),
         "leak_hits": sum(h["hit_class"] == "leakage" for h in hits), "leak_cases": len(leak_cases),
         "leak_unresolved": len(unresolved), "leak_unflagged": len(leak_cases - unresolved),
         "treatment_term": sum(h["hit_class"] == "treatment_term" for h in hits),
         "content_ok": sum(r["content_ok"] for r in rows), "prior_same_disease": sum(r["prior_same_disease"] for r in rows)}
    m["supported_rate"] = m["supported"] / max(1, m["n_items"])
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a_dir", default="data/processed/step3/pilot")
    ap.add_argument("--b_dir", default="data/processed/step3/pilot_v2")
    ap.add_argument("--lookup", default="data/processed/step2/v2/preview_3303_v6/group_lookup.csv")
    args = ap.parse_args()
    lookup = pd.read_csv(args.lookup)
    a, b = metrics(Path(args.a_dir), lookup), metrics(Path(args.b_dir), lookup)

    def tgt(ok):
        return "met" if ok else "**NOT met**"

    rows = [
        ("cases judged", a["n_cases"], b["n_cases"], ""),
        ("items in the 8 fields", a["n_items"], b["n_items"], ""),
        ("**supported (item level)**", f"{a['supported_rate']:.1%}", f"{b['supported_rate']:.1%}",
         f">= 97 %: {tgt(b['supported_rate'] >= 0.97)}"),
        ("distorted / unsupported", f"{a['distorted']} / {a['unsupported']}", f"{b['distorted']} / {b['unsupported']}", ""),
        ("**treatment_outcome items**", a["treatment_outcome"], b["treatment_outcome"],
         f"<= 3: {tgt(b['treatment_outcome'] <= 3)}"),
        ("diagnostic_confirmation entries", a["dx_total"], b["dx_total"], ""),
        ("**non-confirmatory dx entries**", a["dx_nonconf"], b["dx_nonconf"], f"<= 5: {tgt(b['dx_nonconf'] <= 5)}"),
    ]
    rows += [(f"  dx: {k}", a["dx_issue"].get(k, 0), b["dx_issue"].get(k, 0), "") for k in DX_TYPES]
    rows += [
        ("course_after_diagnosis entries / with issue", "-", f"{b['course_total']} / {b['course_issues']}", ""),
        ("masked_vague", a["masked_vague"], b["masked_vague"], ""),
        ("semantic_leak (judge)", a["semantic_leak"], b["semantic_leak"], ""),
        ("dropped facts (cases)", f"{a['dropped']} ({a['dropped_cases']})", f"{b['dropped']} ({b['dropped_cases']})", ""),
        (f"**leakage hits, checker {s3.CHECKER_VERSION} (cases)**", f"{a['leak_hits']} ({a['leak_cases']})",
         f"{b['leak_hits']} ({b['leak_cases']})",
         f"0 or all flagged: {tgt(b['leak_hits'] == 0 or b['leak_unflagged'] == 0)}"),
        ("leak_unresolved cases", a["leak_unresolved"], b["leak_unresolved"], ""),
        ("treatment_term hits (reported only)", a["treatment_term"], b["treatment_term"], ""),
        ("content_ok", f"{a['content_ok']}/{a['n_cases']}", f"{b['content_ok']}/{b['n_cases']}", ""),
        ("prior_same_disease", a["prior_same_disease"], b["prior_same_disease"], ""),
    ]
    L = ["## structure_v1 vs structure_v2 (same 30 cases, Claude as judge)", "",
         f"| metric | A: {a['label']} | B: {b['label']} | target (B) |", "|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows]
    L += ["", "A's flags are computed with the current checker (its file predates them); A = v2.1 includes the "
              "deterministic cut that structure_v2 no longer uses."]
    text = "\n".join(L)
    b_dir = Path(args.b_dir)
    (b_dir / "v1_vs_v2.md").write_text(text + "\n", encoding="utf-8")
    s3.replace_section(b_dir / "run_summary.md", "v1_vs_v2", L)
    print(text)


if __name__ == "__main__":
    main()
