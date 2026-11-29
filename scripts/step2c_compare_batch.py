"""
STEP 2C - Compare two pilot runs of the same prompt that used different batch
sizes (default: batch 5 in data/processed/step2/v2/pilot vs. batch 15 in
data/processed/step2/v2/pilot_b15).

Fields compared per case (both runs must have labelled the case):
  - canonical disease group (step2c_normalize_groups.map_case; None = no infection)
  - is_human_patient, is_single_patient_case, infection_role
A case "agrees" if all four fields are identical.

The 23 manual "no" cases: the exclusion decision of step2c_pilot_eval
(pilot_comparison.csv, column `excluded`) is compared between the runs; a "no"
case that batch 5 rejected but the new run keeps counts as lost.
Run step2c_pilot_eval.py --pilot_dir <new run> first.

Decision rule (user, 2026-11-26): agreement >= 97 % and no "no" case lost ->
continue the full run with the new batch size.

Output: <new>/batch_comparison.md and batch_comparison.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step2c_normalize_groups import map_case  # noqa: E402

FIELDS = ["canonical_group", "is_human_patient", "is_single_patient_case", "infection_role"]
THRESHOLD = 0.97


def load(run_dir: Path) -> pd.DataFrame:
    recs = [json.loads(l) for l in open(run_dir / "labels_raw.jsonl", encoding="utf-8") if l.strip()]
    df = pd.DataFrame(recs).drop_duplicates("case_id", keep="last")
    df["canonical_group"] = [map_case(r)[0] for r in df.to_dict("records")]
    return df.set_index("case_id")


def norm(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="data/processed/step2/v2/pilot")
    ap.add_argument("--new", default="data/processed/step2/v2/pilot_b15")
    args = ap.parse_args()
    base_dir, new_dir = Path(args.base), Path(args.new)
    a, b = load(base_dir), load(new_dir)
    bs_a = int(a["batch_size"].iloc[0]) if "batch_size" in a else 5
    bs_b = int(b["batch_size"].iloc[0]) if "batch_size" in b else None
    common = a.index.intersection(b.index)

    rows = []
    for cid in common:
        row = {"case_id": cid}
        for f in FIELDS:
            va, vb = norm(a.at[cid, f]), norm(b.at[cid, f])
            row[f"{f}_b{bs_a}"], row[f"{f}_b{bs_b}"], row[f"{f}_same"] = va, vb, va == vb
        for f in ("disease_group", "primary_infection_specific"):
            row[f"{f}_b{bs_a}"], row[f"{f}_b{bs_b}"] = norm(a.at[cid, f]), norm(b.at[cid, f])
        row["agree"] = all(row[f"{f}_same"] for f in FIELDS)
        rows.append(row)
    cmp = pd.DataFrame(rows)

    # manual labels + exclusion decisions from step2c_pilot_eval
    ea = pd.read_csv(base_dir / "pilot_comparison.csv")[["case_id", "disease", "label_correct", "notes", "excluded"]]
    eb = pd.read_csv(new_dir / "pilot_comparison.csv")[["case_id", "excluded"]]
    ev = ea.merge(eb, on="case_id", suffixes=(f"_b{bs_a}", f"_b{bs_b}"))
    cmp = cmp.merge(ev, on="case_id", how="left")
    cmp.to_csv(new_dir / "batch_comparison.csv", index=False, encoding="utf-8-sig")

    no = cmp[cmp["label_correct"] == "no"]
    yes = cmp[cmp["label_correct"] == "yes"]
    lost = no[no[f"excluded_b{bs_a}"].astype(bool) & ~no[f"excluded_b{bs_b}"].astype(bool)]
    gained = no[~no[f"excluded_b{bs_a}"].astype(bool) & no[f"excluded_b{bs_b}"].astype(bool)]
    agree = cmp["agree"].mean()
    ok = agree >= THRESHOLD and lost.empty

    L = [f"# Batch-size check: batch {bs_a} vs. batch {bs_b} (same prompt v2, same model)", "",
         f"- Cases labelled: batch {bs_a} {len(a)}, batch {bs_b} {len(b)}, both {len(common)}",
         f"- **Agreement on all four fields: {cmp['agree'].sum()}/{len(cmp)} = {agree:.1%}** "
         f"(threshold {THRESHOLD:.0%})"]
    for f in FIELDS:
        L.append(f"  - {f}: {cmp[f + '_same'].sum()}/{len(cmp)} = {cmp[f + '_same'].mean():.1%}")
    L += [f"- Manual `no` cases rejected: batch {bs_a} {int(no[f'excluded_b{bs_a}'].sum())}/{len(no)}, "
          f"batch {bs_b} {int(no[f'excluded_b{bs_b}'].sum())}/{len(no)}; "
          f"**lost (rejected at {bs_a}, kept at {bs_b}): {len(lost)}**; newly rejected: {len(gained)}",
          f"- Manual `yes` cases kept by the filter: batch {bs_a} {int((~yes[f'excluded_b{bs_a}'].astype(bool)).sum())}"
          f"/{len(yes)}, batch {bs_b} {int((~yes[f'excluded_b{bs_b}'].astype(bool)).sum())}/{len(yes)}",
          "", f"**Decision rule met: {'YES' if ok else 'NO'}**", "",
          "## Cases that differ", "",
          f"| case_id | manual | fields that differ | group b{bs_a} -> b{bs_b} | specific b{bs_a} -> b{bs_b} | "
          f"human/single/role b{bs_a} -> b{bs_b} |",
          "|---|---|---|---|---|---|"]
    for r in cmp[~cmp["agree"]].itertuples(index=False):
        d = r._asdict()
        diff = ", ".join(f for f in FIELDS if not d[f + "_same"])
        hsr = lambda s: f"{d['is_human_patient_' + s]}/{d['is_single_patient_case_' + s]}/{d['infection_role_' + s]}"  # noqa: E731
        L.append(f"| {r.case_id} | {d['label_correct']} ({d['disease']}) | {diff} | "
                 f"{d[f'canonical_group_b{bs_a}']} -> {d[f'canonical_group_b{bs_b}']} | "
                 f"{d[f'primary_infection_specific_b{bs_a}']} -> {d[f'primary_infection_specific_b{bs_b}']} | "
                 f"{hsr(f'b{bs_a}')} -> {hsr(f'b{bs_b}')} |")
    if len(lost):
        L += ["", "## `no` cases lost", ""] + [f"- {r.case_id} ({r.disease}): {r.notes}" for r in lost.itertuples()]
    (new_dir / "batch_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
