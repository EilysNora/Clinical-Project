"""
Batch-size check for step 2b (read-only on labels, no API calls).

Compares pilot runs of prompt v2 on the 219 manually reviewed cases:
  base  = batch 5, run 1   (data/processed/step2/v2/pilot)
  noise = batch 5, run 2   (data/processed/step2/v2/pilot_b5_run2)  -> noise floor
  test  = batch 15         (data/processed/step2/v2/pilot_b15)

Each run's labels_raw.jsonl is passed through the real step2c_normalize_groups.py
(current RULES_VERSION) in a temporary directory, so `eligible` and
`canonical_group` are exactly what the main pipeline would compute. The
tropical table is a temporary copy; nothing in data/processed/step2/ other than
the outputs below is written. The per-run case_groups are kept as
<out_dir>/batch_check_groups_<run>.parquet.

Metrics per pair (base vs. other), on the cases labelled in both runs:
  - field agreement: is_infectious, canonical_group, infection_role,
    is_single_patient_case, all four together
  - selection agreement: (eligible, canonical_group) identical; also eligible
    alone and "selected group" (canonical_group if eligible else none)
  - infection_role flips, split into flips that change role eligibility
    (main/cause_of_complication/coinfection <-> incidental or null) and flips
    inside the eligible roles
Against the manual labels (step2c_pilot_eval.load_reviews):
  yes kept     = eligible and canonical_group is the reviewed disease
  no rejected  = not (eligible and canonical_group is the reviewed disease)

Decision rule (user, 2026-11-28): switch to batch 15 if
  (a) its (eligible, canonical_group) agreement with batch 5 is within 2 pp of
      the batch5-run1 vs batch5-run2 agreement, and
  (b) vs the manual labels it loses at most 2 more "yes" cases than batch 5
      and rejects the same "no" cases.

Usage:
  python scripts/checks/b15_compare.py
Output: <out_dir>/batch_size_check.md, <out_dir>/batch_size_check_cases.csv
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from step2c_normalize_groups import ELIGIBLE_ROLES, RULES_VERSION, TROPICAL_CSV  # noqa: E402
from step2c_pilot_eval import load_reviews, same  # noqa: E402

FIELDS = ["is_infectious", "canonical_group", "infection_role", "is_single_patient_case"]
PP_TOLERANCE = 0.02
MAX_EXTRA_YES_LOST = 2


def nz(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else v


def run_groups(name: str, run_dir: Path, out_dir: Path) -> pd.DataFrame:
    """case_groups for one run, computed by step2c_normalize_groups.py itself."""
    with tempfile.TemporaryDirectory() as tmp:
        trop = Path(tmp) / "tropical_groups.csv"
        if Path(TROPICAL_CSV).exists():
            shutil.copy(TROPICAL_CSV, trop)
        cmd = [sys.executable, str(SCRIPTS / "step2c_normalize_groups.py"),
               "--labels", str(run_dir / "labels_raw.jsonl"), "--out_dir", tmp, "--tropical_csv", str(trop)]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if res.returncode != 0:
            sys.exit(f"step2c_normalize_groups failed for {run_dir}:\n{res.stdout}\n{res.stderr}")
        g = pd.read_parquet(Path(tmp) / "case_groups.parquet")
    raw = pd.read_json(run_dir / "labels_raw.jsonl", lines=True).drop_duplicates("case_id", keep="last")
    g = g.merge(raw[["case_id", "is_infectious"]], on="case_id", how="left")
    g.to_parquet(out_dir / f"batch_check_groups_{name}.parquet", index=False)
    return g.set_index("case_id")


def role_class(role) -> str:
    role = nz(role)
    return "null" if role is None else ("eligible_role" if role in ELIGIBLE_ROLES else role)


def kept(row, target) -> bool:
    return bool(row["eligible"]) and same(target, nz(row["canonical_group"]))


def compare(a: pd.DataFrame, b: pd.DataFrame, rev: pd.DataFrame) -> dict:
    common = a.index.intersection(b.index).intersection(rev.index)
    a, b = a.loc[common], b.loc[common]
    eq = pd.DataFrame({f: [nz(x) == nz(y) for x, y in zip(a[f], b[f])] for f in FIELDS}, index=common)
    sel_a = [(bool(e), nz(g)) for e, g in zip(a["eligible"], a["canonical_group"])]
    sel_b = [(bool(e), nz(g)) for e, g in zip(b["eligible"], b["canonical_group"])]
    eq["eligible"] = a["eligible"].astype(bool).values == b["eligible"].astype(bool).values
    eq["eligible_group"] = [x == y for x, y in zip(sel_a, sel_b)]
    eq["selected_group"] = [(x[1] if x[0] else None) == (y[1] if y[0] else None) for x, y in zip(sel_a, sel_b)]

    flips = [(c, nz(ra), nz(rb)) for c, ra, rb in zip(common, a["infection_role"], b["infection_role"])
             if nz(ra) != nz(rb)]
    changes_elig = [f for f in flips if (role_class(f[1]) == "eligible_role") != (role_class(f[2]) == "eligible_role")]
    within = [f for f in flips if role_class(f[1]) == role_class(f[2]) == "eligible_role"]
    other = [f for f in flips if f not in changes_elig and f not in within]   # incidental <-> null

    manual = {}
    for lab in ("yes", "no", "partial"):
        ids = [c for c in common if rev.at[c, "label_correct"] == lab]
        manual[lab] = {"n": len(ids),
                       "kept_a": {c for c in ids if kept(a.loc[c], rev.at[c, "disease"])},
                       "kept_b": {c for c in ids if kept(b.loc[c], rev.at[c, "disease"])}}
    return dict(n=len(common), eq=eq, flips=flips, changes_elig=changes_elig, within=within,
                other_flips=other, manual=manual, a=a, b=b)


def pct(k, n):
    return f"{k}/{n} = {k / n:.1%}" if n else "–"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="data/processed/step2/v2/pilot")
    ap.add_argument("--noise", default="data/processed/step2/v2/pilot_b5_run2")
    ap.add_argument("--test", default="data/processed/step2/v2/pilot_b15")
    ap.add_argument("--out_dir", default="data/processed/step2/checks")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rev, _, _, _ = load_reviews()
    rev = rev.set_index("case_id")
    runs = {"b5_run1": Path(args.base), "b15": Path(args.test)}
    if (Path(args.noise) / "labels_raw.jsonl").exists():
        runs["b5_run2"] = Path(args.noise)
    g = {k: run_groups(k, d, out) for k, d in runs.items()}
    for k in g:
        print(f"{k}: {len(g[k])} labelled cases ({runs[k]})")

    pairs = {"b5_run1 vs b15": compare(g["b5_run1"], g["b15"], rev)}
    if "b5_run2" in g:
        pairs["b5_run1 vs b5_run2"] = compare(g["b5_run1"], g["b5_run2"], rev)
    names = list(pairs)

    L = ["# Batch-size check: batch 5 vs batch 15, with batch-5 re-run as noise floor", "",
         f"Prompt v2, gemini-3.5-flash-lite, temperature 0.0, normalize rules {RULES_VERSION}. "
         "Read-only on labels; generated by scripts/checks/b15_compare.py.", ""]
    L += ["Runs: " + "; ".join(f"`{k}` {len(g[k])} cases ({runs[k].as_posix()})" for k in g), ""]
    if "b5_run2" not in g:
        L += ["**Noise-floor run (b5_run2) not available yet: decision rule (a) cannot be evaluated.**", ""]

    L += ["## Agreement with b5_run1", "", "| Metric | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names)]
    L.append("| cases compared | " + " | ".join(str(pairs[p]["n"]) for p in names) + " |")
    rows = [("**(eligible, canonical_group)**", "eligible_group"), ("eligible", "eligible"),
            ("selected group (group if eligible)", "selected_group")] + [(f, f) for f in FIELDS]
    for label, col in rows:
        L.append(f"| {label} | " + " | ".join(pct(int(pairs[p]["eq"][col].sum()), pairs[p]["n"]) for p in names) + " |")
    L.append("| all four fields | " + " | ".join(
        pct(int(pairs[p]["eq"][FIELDS].all(axis=1).sum()), pairs[p]["n"]) for p in names) + " |")
    L.append("| infection_role flips, total | " + " | ".join(str(len(pairs[p]["flips"])) for p in names) + " |")
    L.append("| … changing eligibility (eligible role <-> incidental/null) | "
             + " | ".join(str(len(pairs[p]["changes_elig"])) for p in names) + " |")
    L.append("| … within eligible roles (main/cause_of_complication/coinfection) | "
             + " | ".join(str(len(pairs[p]["within"])) for p in names) + " |")
    L.append("| … other (incidental <-> null) | " + " | ".join(str(len(pairs[p]["other_flips"])) for p in names) + " |")
    L.append("")

    L += ["## Against the manual labels", "", "| | b5_run1 | " + " | ".join(n.split(" vs ")[1] for n in names) + " |",
          "|---|---|" + "---|" * len(names)]
    m0 = pairs[names[0]]["manual"]
    for lab, what in (("yes", "kept"), ("no", "rejected"), ("partial", "kept")):
        def val(s, n):
            k = len(s) if what == "kept" else n - len(s)
            return pct(k, n)
        L.append(f"| {lab} {what} | {val(m0[lab]['kept_a'], m0[lab]['n'])} | "
                 + " | ".join(val(pairs[p]["manual"][lab]["kept_b"], pairs[p]["manual"][lab]["n"]) for p in names) + " |")
    L.append("")
    for p in names:
        m = pairs[p]["manual"]
        o = p.split(" vs ")[1]
        L.append(f"- {o}: yes lost vs b5_run1 {sorted(m['yes']['kept_a'] - m['yes']['kept_b'])}, "
                 f"yes gained {sorted(m['yes']['kept_b'] - m['yes']['kept_a'])}; "
                 f"no kept by {o} {sorted(m['no']['kept_b'])} (b5_run1: {sorted(m['no']['kept_a'])})")
    L.append("")

    # decision rule
    t = pairs["b5_run1 vs b15"]
    agree_t = t["eq"]["eligible_group"].mean()
    mt = t["manual"]
    extra_lost = len(mt["yes"]["kept_a"]) - len(mt["yes"]["kept_b"])
    rule_b = extra_lost <= MAX_EXTRA_YES_LOST and mt["no"]["kept_a"] == mt["no"]["kept_b"]
    L += ["## Decision rule", ""]
    if "b5_run1 vs b5_run2" in pairs:
        agree_n = pairs["b5_run1 vs b5_run2"]["eq"]["eligible_group"].mean()
        rule_a = bool(agree_n - agree_t <= PP_TOLERANCE + 1e-9)
        L.append(f"- (a) (eligible, group) agreement: b15 {agree_t:.1%} vs noise floor {agree_n:.1%} "
                 f"-> gap {100 * (agree_n - agree_t):+.1f} pp (limit 2 pp): **{'met' if rule_a else 'NOT met'}**")
    else:
        rule_a = None
        L.append(f"- (a) b15 agreement {agree_t:.1%}; noise floor not available -> not evaluated")
    L.append(f"- (b) yes kept b5 {len(mt['yes']['kept_a'])} vs b15 {len(mt['yes']['kept_b'])} "
             f"({extra_lost} more lost, limit {MAX_EXTRA_YES_LOST}); same no cases rejected: "
             f"{mt['no']['kept_a'] == mt['no']['kept_b']} -> **{'met' if rule_b else 'NOT met'}**")
    verdict = "switch to batch 15" if rule_a and rule_b else (
        "stay at batch 5" if rule_a is False or not rule_b else "pending noise-floor run")
    L += ["", f"**Decision: {verdict}**", ""]

    # differing cases
    L += ["## Cases where (eligible, canonical_group) differs", ""]
    case_rows = []
    for p in names:
        d = pairs[p]
        for c in d["eq"].index:
            ra, rb = d["a"].loc[c], d["b"].loc[c]
            case_rows.append({"pair": p, "case_id": c, "manual": rev.at[c, "label_correct"],
                              "manual_disease": rev.at[c, "disease"],
                              **{f"same_{k}": bool(d["eq"].at[c, k]) for k in ["eligible_group"] + FIELDS},
                              "eligible_a": ra["eligible"], "eligible_b": rb["eligible"],
                              "group_a": nz(ra["canonical_group"]), "group_b": nz(rb["canonical_group"]),
                              "reason_a": ra["exclusion_reason"], "reason_b": rb["exclusion_reason"],
                              "role_a": nz(ra["infection_role"]), "role_b": nz(rb["infection_role"])})
        diff = [r for r in case_rows if r["pair"] == p and not r["same_eligible_group"]]
        L += [f"### {p} ({len(diff)})", "", "| case_id | manual | eligible a -> b | group a -> b | reason a -> b |",
              "|---|---|---|---|---|"]
        L += [f"| {r['case_id']} | {r['manual']} ({r['manual_disease']}) | {r['eligible_a']} -> {r['eligible_b']} | "
              f"{r['group_a']} -> {r['group_b']} | {r['reason_a'] or '-'} -> {r['reason_b'] or '-'} |" for r in diff]
        L.append("")

    (out / "batch_size_check.md").write_text("\n".join(L), encoding="utf-8")
    pd.DataFrame(case_rows).to_csv(out / "batch_size_check_cases.csv", index=False, encoding="utf-8-sig")
    print("\n".join(L[:60]))
    print(f"\nwritten: {out / 'batch_size_check.md'}, {out / 'batch_size_check_cases.csv'}")


if __name__ == "__main__":
    main()
