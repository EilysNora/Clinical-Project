"""
STEP 2D (task T06) - Select the disease groups (decision "option C", 2026-12-03):
the top 20 SPECIFIC diseases by eligible case count; generic organism groups are excluded.
No API calls.

Input: data/processed/step2/v2/full/ (step 2c, rules v5 = v4 content, full 36,345-case corpus):
case_groups.parquet (+ article_id from keyword_filtered.parquet) and tropical_groups.csv.

Excluded from the ranking (excluded_groups.csv, one reason per group):
  generic_organism  the groups listed in GENERIC_ORGANISM_GROUPS (decided by the owner);
  genus_or_unmapped every "<X> infection" group that no normalisation rule produces, i.e. built
                    from the pathogen genus (mapping_source pathogen_genus) or the LLM name
                    kept as is (unmapped);
  syndrome_only     "Unspecified infection (syndrome only)" (never eligible anyway).
Every other group with >= 1 eligible case is ranked by eligible count; ties: more distinct
articles first, then the name. Ranks 1-20 = selected, 21-23 = reserve, the rest = later.
Groups that are kept but look generic are FLAGGED (BORDERLINE, and any group without a
normalisation rule) in the rationale column and in the printed report, not excluded.

Outputs (data/processed/step2/selection/):
  top_groups.csv       rank, group, eligible, distinct_articles, tropical, status, rationale
                       (ranks 1-35)
  excluded_groups.csv  group, eligible, distinct_articles, mapping_sources, reason, detail
  selection.sha256     sha256sum format: the two CSVs + the case_groups.parquet they were
                       made from. Written on the first run; a later run that would produce
                       different files is refused (use --refreeze after a new decision).

  python scripts/step2d_select_groups.py
  sha256sum -c selection.sha256     (inside data/processed/step2/selection/)
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2c_normalize_groups as s2c  # noqa: E402  (rule names, syndrome regex)

N_SELECTED, N_RESERVE, N_LISTED = 20, 3, 35
GENERIC_ORGANISM_GROUPS = [
    "Staphylococcus aureus infection", "Streptococcal infection", "Escherichia coli infection",
    "Klebsiella infection", "Pseudomonas infection", "Staphylococcal infection (non-aureus or unspecified)",
    "Enterococcal infection", "Acinetobacter infection", "Clostridial infection (non-difficile)",
    "Fusobacterium infection"]
# kept in the ranking, flagged for the owner's decision
BORDERLINE = {
    "Nontuberculous mycobacterial infection": "organism-complex level: many species (M. abscessus, MAC, "
                                              "M. chelonae, ...) and sites (lung, skin, disseminated)",
    "Mycoplasma infection": "genus level: M. pneumoniae (respiratory) mixed with M. hominis / Ureaplasma "
                            "(genitourinary, wound)",
    "Haemophilus infection": "genus level: H. influenzae, H. parainfluenzae, ...; many syndromes",
    "Polyomavirus infection": "two different diseases: JC virus (PML) and BK virus (nephropathy)",
    "Human papillomavirus infection": "virus level: warts, condyloma and other HPV lesions mixed",
    "Enterovirus infection": "virus-genus level, varied syndromes",
    "Adenovirus infection": "virus level, varied syndromes",
    "Other herpesvirus infection": "catch-all group",
    "Stenotrophomonas infection": "genus level opportunistic bacterium (like the excluded list)",
    "Rhodococcus infection": "genus level opportunistic bacterium (like the excluded list)",
    "Myroides infection": "genus level opportunistic bacterium (like the excluded list)",
    "Plesiomonas infection": "genus level bacterium (like the excluded list)",
}
RULE_GROUPS = {name for name, _ in s2c.CANONICAL_RULES} | {s2c.STAPH_AUREUS, s2c.STAPH_OTHER,
                                                           s2c.BURKHOLDERIA_OTHER}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", default="data/processed/step2/v2/full/case_groups.parquet")
    ap.add_argument("--cases", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--tropical_csv", default=str(s2c.TROPICAL_CSV))
    ap.add_argument("--out_dir", default="data/processed/step2/selection")
    ap.add_argument("--refreeze", action="store_true", help="overwrite a frozen selection (new decision)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_parquet(args.groups)
    rules = set(d["rules_version"].astype(str))
    d = d.merge(pd.read_parquet(args.cases, columns=["case_id", "article_id"]), on="case_id", how="left")
    if d["article_id"].isna().any():
        sys.exit("case_groups.parquet has case_ids that are not in the case file")
    trop = pd.read_csv(args.tropical_csv, encoding="utf-8-sig").set_index("canonical_group")
    e = d[d["eligible"].astype(bool)]
    g = e.groupby("canonical_group").agg(
        eligible=("case_id", "size"), distinct_articles=("article_id", "nunique"),
        mapping_sources=("mapping_source", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())))
    g["tropical"] = [trop["tropical_or_neglected"].get(x, "") for x in g.index]
    g["tropical_basis"] = [trop["basis"].get(x, "") for x in g.index]

    # ---- exclusions
    reasons = {}
    for grp in g.index:
        if grp in GENERIC_ORGANISM_GROUPS:
            reasons[grp] = ("generic_organism", "listed by the owner (option C)")
        elif grp == s2c.SYNDROME_GROUP:
            reasons[grp] = ("syndrome_only", "no organism and only a syndrome name")
        elif grp not in RULE_GROUPS and grp.endswith(" infection"):
            reasons[grp] = ("genus_or_unmapped", "no normalisation rule: '<X> infection' built from the pathogen "
                                                 "genus or the LLM name kept")
    missing = [x for x in GENERIC_ORGANISM_GROUPS if x not in g.index]
    if missing:
        sys.exit(f"listed generic groups not found among eligible groups: {missing}")
    if s2c.SYNDROME_GROUP not in reasons:      # 0 eligible cases -> list it anyway
        n_all = int((d["canonical_group"] == s2c.SYNDROME_GROUP).sum())
        reasons[s2c.SYNDROME_GROUP] = ("syndrome_only", f"never eligible ({n_all} cases, 0 eligible)")
    ex = pd.DataFrame([{"group": k, "eligible": int(g["eligible"].get(k, 0)),
                        "distinct_articles": int(g["distinct_articles"].get(k, 0)),
                        "mapping_sources": g["mapping_sources"].get(k, ""), "reason": r, "detail": det}
                       for k, (r, det) in reasons.items()])
    ex = ex.sort_values(["reason", "eligible", "group"], ascending=[True, False, True]).reset_index(drop=True)

    # ---- ranking
    r = g.drop(index=[x for x in reasons if x in g.index]).reset_index().rename(columns={"canonical_group": "group"})
    r = r.sort_values(["eligible", "distinct_articles", "group"], ascending=[False, False, True]).reset_index(drop=True)
    r.insert(0, "rank", range(1, len(r) + 1))
    r["status"] = ["selected" if k <= N_SELECTED else "reserve" if k <= N_SELECTED + N_RESERVE else "later"
                   for k in r["rank"]]

    def rationale(row):
        parts = {"selected": f"rank {row['rank']} of the specific-disease ranking (top {N_SELECTED})",
                 "reserve": f"reserve {row['rank'] - N_SELECTED} of {N_RESERVE}: replaces a selected group "
                            "that drops out",
                 "later": "below the reserve"}[row["status"]].split("|")
        if row["group"] in BORDERLINE:
            parts.append("BORDERLINE: " + BORDERLINE[row["group"]])
        if row["group"] not in RULE_GROUPS:
            parts.append("FLAG: no normalisation rule, LLM name kept"
                         + (" (syndrome name)" if s2c.is_syndrome(row["group"]) else ""))
        if str(row["tropical_basis"]).startswith("prefill"):
            parts.append(f"tropical={row['tropical']} is a prefill, not reviewed")
        return "; ".join(parts)

    r["rationale"] = r.apply(rationale, axis=1)
    top = r.head(N_LISTED)[["rank", "group", "eligible", "distinct_articles", "tropical", "status", "rationale"]]

    # ---- write + freeze
    files = {"top_groups.csv": top, "excluded_groups.csv": ex}
    tmp = {}
    for name, df in files.items():
        tmp[name] = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    shas = {name: hashlib.sha256(b).hexdigest() for name, b in tmp.items()}
    src = Path(args.groups)
    sha_lines = [f"{shas['top_groups.csv']}  top_groups.csv", f"{shas['excluded_groups.csv']}  excluded_groups.csv",
                 f"{sha256_file(src)}  {Path('..') / src.relative_to(out.parent) if src.is_relative_to(out.parent) else src}"
                 .replace("\\", "/")]
    sha_path = out / "selection.sha256"
    if sha_path.exists() and not args.refreeze:
        old = sha_path.read_text(encoding="utf-8").splitlines()
        if old != sha_lines:
            sys.exit(f"{sha_path} is frozen and this run would change the selection:\n  frozen: {old}\n  now:    "
                     f"{sha_lines}\nRun with --refreeze only after a new decision.")
    for name, b in tmp.items():
        (out / name).write_bytes(b)
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")

    # ---- report
    print(f"# Group selection (option C) from {args.groups} (rules {', '.join(sorted(rules))})\n")
    print(f"- eligible cases {len(e)} in {len(g)} groups; excluded {len(ex)} groups "
          f"({', '.join(f'{k} {v}' for k, v in ex['reason'].value_counts().items())}) with "
          f"{int(ex['eligible'].sum())} eligible cases; ranked {len(r)} groups\n")
    print("| rank | group | eligible | articles | tropical | status |\n|---|---|---|---|---|---|")
    for row in top.itertuples():
        print(f"| {row.rank} | {row.group} | {row.eligible} | {row.distinct_articles} | {row.tropical} | {row.status} |")
    print("\nFlags in ranks 1-35:")
    for row in top.itertuples():
        flags = [p for p in row.rationale.split("; ") if p.startswith(("BORDERLINE", "FLAG"))]
        if flags:
            print(f"- {row.rank} {row.group}: {'; '.join(flags)}")
    later_flags = [x for x in r["group"][N_LISTED:] if x in BORDERLINE]
    print(f"- borderline groups below rank {N_LISTED}: {', '.join(later_flags) or 'none'}")
    print(f"\nwrote {out / 'top_groups.csv'}, {out / 'excluded_groups.csv'}, {sha_path}")


if __name__ == "__main__":
    main()
