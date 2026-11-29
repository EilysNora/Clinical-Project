"""
STEP 3 (pilot) - Hallucination-audit report for a structured-case file (no API).

The audit itself is done by Claude Code acting as LLM-judge (not by this script):
every item of the 8 structured fields is compared with the full source case text
and the verdicts / flags are written to <pilot_dir>/judge_claude_notes.json
(items not listed there were judged `supported`; rubric in its "_about" field).
This script expands those notes to one row per case with item-level verdicts,
checks that every note refers to an existing item, computes the summary
numbers and writes them into run_summary.md.

Judged file: <pilot_dir>/structured_final.jsonl (structure_v2) if present, else
structured_v2_1.jsonl (structure_v1 pilot). Case flags leak_unresolved /
prior_same_disease / content_ok come from the record (structure_v2) or are computed
with the current checker (structure_v1 files, which predate the flags).
Optional notes key per case: course_issues {index: [issue, note]} for
course_after_diagnosis entries (e.g. a pre-diagnosis fact moved there).

Outputs (<pilot_dir>):
  judge_claude.jsonl   one row per case: items[] (field, index, text, verdict,
                       flag, note, quotes), diagnostic_confirmation[] (text, issue),
                       course_after_diagnosis[] (text, issue), dropped[], flags, counts
  run_summary.md       section <!-- judge_v2_1 --> (v2.1) or <!-- judge_final --> replaced

  python scripts/step3_judge_report.py                                   # v1 pilot (v2.1)
  python scripts/step3_judge_report.py --pilot_dir data/processed/step3/pilot_v2
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3_structure_cases as s3  # noqa: E402
from step3_structure_cases import FIELDS, replace_section  # noqa: E402

VERDICTS = ("supported", "distorted", "unsupported")
TARGET = 0.95
# worst-case score: distorted / unsupported weigh most, then dropped facts and semantic leaks
WEIGHTS = {"distorted": 3, "unsupported": 3, "dropped": 2, "semantic_leak": 2, "treatment_outcome": 1,
           "masked_vague": 1, "dx_issue": 0.5}


def items_of(fields: dict):
    for f in FIELDS:
        v = fields.get(f)
        for i, t in enumerate(v if isinstance(v, list) else [v or ""]):
            yield f, i, t


FLAG_KEYS = ("leak_unresolved", "prior_same_disease", "content_ok")


def record_flags(rec: dict, patterns: list) -> dict:
    """Case flags from a structure_v2 record, or computed with the current checker."""
    if all(k in rec for k in FLAG_KEYS):
        return {k: bool(rec[k]) for k in FLAG_KEYS}
    hits = s3.leakage_hits(rec["case_id"], rec.get("structured_fields", {}), patterns)
    fl = s3.case_flags(rec.get("structured_fields", {}), hits)
    fl["leak_unresolved"] = any(h["hit_class"] == "leakage" for h in hits)
    return {k: fl[k] for k in FLAG_KEYS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot_dir", default="data/processed/step3/pilot")
    ap.add_argument("--structured", default=None, help="default: structured_final.jsonl, else structured_v2_1.jsonl")
    ap.add_argument("--lookup", default="data/processed/step2/v2/preview_3303_v6/group_lookup.csv")
    args = ap.parse_args()
    d = Path(args.pilot_dir)
    src = Path(args.structured) if args.structured else (
        d / "structured_final.jsonl" if (d / "structured_final.jsonl").exists() else d / "structured_v2_1.jsonl")
    section = "judge_v2_1" if src.name == "structured_v2_1.jsonl" else "judge_final"
    notes = json.loads((d / "judge_claude_notes.json").read_text(encoding="utf-8"))["cases"]
    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    sample_df = pd.read_csv(d / "sample.csv")
    lookup = pd.read_csv(args.lookup)
    patterns = {r["case_id"]: s3.leak_terms(r, lookup) for r in sample_df.to_dict("records")}
    sample = sample_df.set_index("case_id")
    if set(notes) != {r["case_id"] for r in recs}:
        sys.exit(f"notes / v2.1 case mismatch: {set(notes) ^ {r['case_id'] for r in recs}}")

    rows = []
    for r in recs:
        cid, n = r["case_id"], notes[r["case_id"]]
        keys = {f"{f}.{i}" for f, i, _ in items_of(r["structured_fields"])}
        bad = (set(n.get("items", {})) | set(n.get("flags", {}))) - keys
        dx = r.get("diagnostic_confirmation") or []
        bad |= {f"DX.{k}" for k in n.get("dx_issues", {}) if not 0 <= int(k) < len(dx)}
        course = r.get("course_after_diagnosis") or []
        bad |= {f"COURSE.{k}" for k in n.get("course_issues", {}) if not 0 <= int(k) < len(course)}
        if bad:
            sys.exit(f"{cid}: notes refer to missing items {sorted(bad)}")
        items = []
        for f, i, t in items_of(r["structured_fields"]):
            k = f"{f}.{i}"
            v = n.get("items", {}).get(k)
            fl = n.get("flags", {}).get(k)
            if v and v[0] not in VERDICTS:
                sys.exit(f"{cid} {k}: unknown verdict {v[0]}")
            items.append({"field": f, "index": i, "text": t, "verdict": v[0] if v else "supported",
                          "item_quote": v[1] if v else None, "source_quote": v[2] if v else None,
                          "verdict_note": v[3] if v else None,
                          "flag": fl[0] if fl else None, "flag_note": fl[1] if fl else None})
        dx_rows = [{"index": i, "text": t, "issue": n.get("dx_issues", {}).get(str(i), [None, None])[0],
                    "issue_note": n.get("dx_issues", {}).get(str(i), [None, None])[1]} for i, t in enumerate(dx)]
        course_rows = [{"index": i, "text": t, "issue": n.get("course_issues", {}).get(str(i), [None, None])[0],
                        "issue_note": n.get("course_issues", {}).get(str(i), [None, None])[1]}
                       for i, t in enumerate(course)]
        vc = Counter(it["verdict"] for it in items)
        fc = Counter(it["flag"] for it in items if it["flag"])
        rows.append({"case_id": cid, "canonical_group": sample.at[cid, "canonical_group"],
                     "judge": "claude-opus-5-5 (Claude Code, manual)",
                     "structured_file": src.name, "prompt_version": r.get("prompt_version"),
                     **record_flags(r, patterns[cid]),
                     "n_items": len(items), "n_supported": vc["supported"], "n_distorted": vc["distorted"],
                     "n_unsupported": vc["unsupported"], "flags": dict(fc), "n_dropped": len(n.get("dropped", [])),
                     "n_dx_issues": sum(x["issue"] is not None for x in dx_rows),
                     "n_course_issues": sum(x["issue"] is not None for x in course_rows),
                     "items": items, "diagnostic_confirmation": dx_rows, "course_after_diagnosis": course_rows,
                     "dropped": n.get("dropped", []),
                     "note": n.get("note")})
    with open(d / "judge_claude.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- summary ------------------------------------------------------------------
    it = pd.DataFrame([{**x, "case_id": r["case_id"]} for r in rows for x in r["items"]])
    tot = len(it)
    sup = int((it["verdict"] == "supported").sum())
    L = [f"## Hallucination audit of {src.name} (Claude as judge)", "",
         "Judge: Claude (Opus 5.5) in Claude Code, manually, every item vs. the full source text "
         "(judge_claude_notes.json -> judge_claude.jsonl). Rubric: supported / distorted (meaning, value or "
         "timing changed) / unsupported (not in the source).", "",
         "Case flags: " + ", ".join(f"{k} {sum(r[k] for r in rows)}/{len(rows)}" for k in FLAG_KEYS)
         + (" (computed with checker " + s3.CHECKER_VERSION + "; the file predates the flags)"
            if not all(k in recs[0] for k in FLAG_KEYS) else ""), "",
         f"**Overall supported: {sup}/{tot} = {sup / tot:.1%}** (target >= {TARGET:.0%}: "
         f"{'met' if sup / tot >= TARGET else 'NOT met'}); distorted {int((it.verdict == 'distorted').sum())}, "
         f"unsupported {int((it.verdict == 'unsupported').sum())}", "",
         "| field | items | supported | distorted | unsupported | supported rate | treatment/outcome | masked_vague | semantic_leak |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f in FIELDS:
        g = it[it["field"] == f]
        if g.empty:
            continue
        s = int((g.verdict == "supported").sum())
        L.append(f"| {f} | {len(g)} | {s} | {int((g.verdict == 'distorted').sum())} | "
                 f"{int((g.verdict == 'unsupported').sum())} | {s / len(g):.1%} | "
                 f"{int((g.flag == 'treatment_outcome').sum())} | {int((g.flag == 'masked_vague').sum())} | "
                 f"{int((g.flag == 'semantic_leak').sum())} |")
    L += ["", "### Distorted / unsupported items", ""]
    for x in it[it.verdict != "supported"].itertuples():
        L.append(f"- {x.case_id} `{x.field}` **{x.verdict}**: \"{x.item_quote}\" - source: \"{x.source_quote}\" "
                 f"({x.verdict_note})")
    L += ["", "### Treatment / outcome inside the 8 fields", "",
          f"- {int((it.flag == 'treatment_outcome').sum())} items in "
          f"{it[it.flag == 'treatment_outcome'].case_id.nunique()} cases"]
    L += [f"  - {x.case_id} `{x.field}`: {x.flag_note}" for x in it[it.flag == "treatment_outcome"].itertuples()]
    L += ["", "### Leaks the rule checker does not catch (semantic_leak)", ""]
    L += [f"- {x.case_id} `{x.field}`: {x.flag_note}" for x in it[it.flag == "semantic_leak"].itertuples()]
    L += ["", "### Disease names removed although the fact is a clue (masked_vague)", ""]
    L += [f"- {x.case_id} `{x.field}`: {x.flag_note}" for x in it[it.flag == "masked_vague"].itertuples()]

    L += ["", "### Dropped information per case", "",
          f"- {sum(r['n_dropped'] for r in rows)} important facts dropped in "
          f"{sum(r['n_dropped'] > 0 for r in rows)}/{len(rows)} cases; 0 in the other cases"]
    L += [f"  - {r['case_id']} ({r['n_dropped']}): " + "; ".join(r["dropped"]) for r in rows if r["n_dropped"]]

    dx = pd.DataFrame([{**x, "case_id": r["case_id"]} for r in rows for x in r["diagnostic_confirmation"]])
    iss = dx[dx["issue"].notna()]
    L += ["", "### diagnostic_confirmation content", "",
          f"- {len(dx)} entries; {len(dx) - len(iss)} real confirmatory results of the final disease; "
          f"{len(iss)} other: " + ", ".join(f"{k} {v}" for k, v in iss["issue"].value_counts().items())]
    L += [f"  - {x.case_id} DX.{x.index} ({x.issue}): {x.issue_note}" for x in iss.itertuples()]

    def score(r):
        return (WEIGHTS["distorted"] * r["n_distorted"] + WEIGHTS["unsupported"] * r["n_unsupported"]
                + WEIGHTS["dropped"] * r["n_dropped"] + WEIGHTS["dx_issue"] * r["n_dx_issues"]
                + sum(WEIGHTS[k] * v for k, v in r["flags"].items()))
    worst = sorted(rows, key=score, reverse=True)[:5]
    L += ["", "### Worst 5 cases", "",
          "Score = 3 x (distorted + unsupported) + 2 x (dropped + semantic_leak) + treatment_outcome + "
          "masked_vague + 0.5 x dx issues.", ""]
    for r in worst:
        L.append(f"- **{r['case_id']}** ({r['canonical_group']}, score {score(r):g}): "
                 f"{r['n_supported']}/{r['n_items']} supported, flags {r['flags'] or '-'}, dropped {r['n_dropped']}, "
                 f"dx issues {r['n_dx_issues']}")
        for x in r["items"]:
            if x["verdict"] != "supported":
                L.append(f"  - {x['verdict']}: \"{x['item_quote']}\" (source: \"{x['source_quote']}\")")
            elif x["flag"] in ("semantic_leak", "treatment_outcome"):
                L.append(f"  - {x['flag']}: \"{x['text'][:160]}\"")
        L += [f"  - dropped: {t}" for t in r["dropped"]]
    crs = [(r["case_id"], x) for r in rows for x in r["course_after_diagnosis"] if x["issue"]]
    if any(r["course_after_diagnosis"] for r in rows):
        L += ["", "### course_after_diagnosis content", "",
              f"- {sum(len(r['course_after_diagnosis']) for r in rows)} entries; {len(crs)} with an issue"]
        L += [f"  - {c} COURSE.{x['index']} ({x['issue']}): {x['issue_note']}" for c, x in crs]
    rec_path = d / "judge_claude_recommendations.md"
    if rec_path.exists():
        L += ["", rec_path.read_text(encoding="utf-8").strip()]
    replace_section(d / "run_summary.md", section, L)
    print("\n".join(L))


if __name__ == "__main__":
    main()
