"""
Spot-check of the LLM-extracted "other infections" (read-only, no API calls).

Samples cases flagged with another infection from a step2c output
(case_groups.parquet), prioritising cases with >= 3 other infections, and
prints for each: case_id, primary canonical_group, the other infection groups,
the raw other_diagnoses field from labels_raw.jsonl and a <= 200-character
snippet of the case text around the first mention of each other infection.

The original check (2026-11-26) used the rules-v2 preview:
  python scripts/checks/coinf_spotcheck.py \
      --groups data/processed/step2/v2/preview_3303_v4/case_groups.parquet
Sample: 12 random cases with >= 3 other infections + 13 random others, seed 7.
Manual verdicts per other infection are in
data/processed/step2/checks/coinf_spotcheck_rules_v2_verdicts.csv
(46/61 genuine current infections = 75%, Wilson 95% CI 63-85%).

Works with rules v2 column names (coinfection / secondary_groups) and v3
names (has_other_infection / other_infections_llm).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step2c_normalize_groups as ng  # noqa: E402  (only the rule regexes are used)


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", default="data/processed/step2/v2/preview_3303_v4/case_groups.parquet")
    ap.add_argument("--labels", default="data/processed/step2/v2/labels_raw.jsonl")
    ap.add_argument("--cases", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--out", default="data/processed/step2/checks/coinf_spotcheck_rules_v2.txt")
    ap.add_argument("--verdicts", default="data/processed/step2/checks/coinf_spotcheck_rules_v2_verdicts.csv")
    ap.add_argument("--n_many", type=int, default=12, help="cases with >= 3 other infections")
    ap.add_argument("--n_total", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rules = dict(ng._RULES)
    cg = pd.read_parquet(args.groups)
    flag = "has_other_infection" if "has_other_infection" in cg else "coinfection"
    other = "other_infections_llm" if "other_infections_llm" in cg else "secondary_groups"
    raw = {}
    for line in open(args.labels, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            raw[r["case_id"]] = r
    texts = pd.read_parquet(args.cases, columns=["case_id", "title", "case_text"]).set_index("case_id")

    co = cg[cg[flag]].copy()
    co["n_other"] = co[other].str.split("; ").str.len()
    many = co[co["n_other"] >= 3]
    n_many = min(len(many), args.n_many)
    rest = co[co["n_other"] < 3].sample(max(0, args.n_total - n_many), random_state=args.seed)
    sample = pd.concat([many.sample(n_many, random_state=args.seed), rest])

    out = [f"source: {args.groups}",
           f"flagged: {len(co)}; with >=3 other infections: {len(many)}; sample: {len(sample)} "
           f"({n_many} with >=3, {len(rest)} random others, seed {args.seed})", ""]
    for i, r in enumerate(sample.itertuples(), 1):
        t = texts.loc[r.case_id]
        full = f"{t.title}\n{t.case_text}"
        out.append(f"=== {i}. {r.case_id} | primary: {r.canonical_group} | other: {getattr(r, other)}")
        out.append(f"    other_diagnoses: {raw[r.case_id].get('other_diagnoses')}")
        for g in getattr(r, other).split("; "):
            ms = list(rules[g].finditer(full)) if g in rules else []
            if not ms:
                out.append(f"    [{g}] no mention in text")
                continue
            m = ms[0]
            snip = re.sub(r"\s+", " ", full[max(0, m.start() - 90):m.end() + 90])
            out.append(f"    [{g}] ({len(ms)} mentions) ...{snip}...")
        out.append("")

    vpath = Path(args.verdicts)
    if vpath.exists():
        v = pd.read_csv(vpath)
        k, n = int((v["verdict"] == "genuine").sum()), len(v)
        lo, hi = wilson(k, n)
        out.append(f"Manual verdicts ({vpath}): genuine {k}/{n} = {k / n:.0%} (Wilson 95% CI {lo:.0%}-{hi:.0%}); "
                   + ", ".join(f"{a} {b}" for a, b in v["verdict"].value_counts().items()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:2] + out[-1:]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
