"""
Merge the step-3 bulk structuring shards (task T10) and build the final structured cases.

Inputs (data/processed/step3/bulk/): structured_pass1_shard<i>.jsonl of every shard (0 = owner),
helpers' sub-shard files structured_pass1_shard<i>_sub<j>.jsonl (see shards/shard<i>_subs.json),
shards/shard_config.json (frozen candidates, N, prompt). Shard files are never modified, so the
merge can be re-run at any time: records already merged are recognised and skipped.

Checks per record (reason code in merge_rejected.csv), as in scripts/merge_shards.py:
  invalid_json      line is not valid JSON
  schema            fails the response schema of the frozen prompt version
  prompt            prompt_version / prompt_sha256 differ from shard_config.json
  model             provider / model differ from shard_config.json
  shard_meta        shard_index / num_shards / candidates_sha256 differ from the file's shard / config
  not_in_candidates case_id is not in the frozen candidate list
  wrong_shard       sha1(case_id) % N is not this file's shard
  sub_meta          (sub-shard files) sub_index / num_subs / subs_sha256 differ from shard<i>_subs.json;
                    or a sub-shard record in a plain shard file
  wrong_sub         (sub-shard files) case_id is not in this sub-shard's frozen list
  duplicate         case_id appears more than once in the shard files (first kept)
  conflict          case_id already merged with a different record (identical = already_merged)

Then (no API, rebuilt in full on every merge, so a newer checker / more LEAK_SYNONYMS apply to every
case without new calls): routing of every merged answer with the frozen prompt's routing
(structure_v3: route_v3; structure_v2: route_v2_checker) + leakage check + case flags
(leak_unresolved, prior_same_disease, content_ok) -> structured_final.jsonl, leakage_final.csv.
Leak patterns per case need canonical_group / disease_specific (candidate list), the pathogen
(step 2b labels_raw.jsonl) and group_lookup.csv (owner's files).

Outputs (data/processed/step3/bulk/): structured_pass1.jsonl (merged answers),
structured_final.jsonl, leakage_final.csv, shards/merge_report.md, shards/merge_rejected.csv,
shards/backup/structured_pass1_<time>.jsonl (copy before appending).
A shard file written less than 2 minutes ago is refused (its run may still be going).

  python scripts/merge_structured_shards.py --dry_run     # checks and report only, nothing written but the report
  python scripts/merge_structured_shards.py
"""

import argparse
import datetime as dt
import glob
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2b_llm_labels as s2b  # noqa: E402
import step3_structure_cases as s3  # noqa: E402

MIN_IDLE_SECONDS = 120


def check(rec: dict, i: int, cfg: dict, cand_ids: set, j=None, subs=None):
    """(reason, detail) if the record is rejected, else None. j / subs: sub-shard file."""
    schema = s3.PROMPTS[cfg["prompt_version"]]["schema"]
    try:
        schema.model_validate({k: rec[k] for k in schema.model_fields if k in rec})
    except ValidationError as e:
        return "schema", str(e).splitlines()[0][:200]
    if rec.get("prompt_version") != cfg["prompt_version"] or rec.get("prompt_sha256") != cfg["prompt_sha256"][:16]:
        return "prompt", f"{rec.get('prompt_version')} {rec.get('prompt_sha256')}"
    if rec.get("provider") != cfg["provider"] or rec.get("model") != cfg["model"]:
        return "model", f"{rec.get('provider')} {rec.get('model')}"
    if (rec.get("shard_index"), rec.get("num_shards"), rec.get("candidates_sha256")) != (
            i, cfg["num_shards"], cfg["candidates_sha256"][:16]):
        return "shard_meta", f"{rec.get('shard_index')} {rec.get('num_shards')} {rec.get('candidates_sha256')}"
    cid = rec["case_id"]
    if cid not in cand_ids:
        return "not_in_candidates", ""
    if s2b.shard_of(cid, cfg["num_shards"]) != i:
        return "wrong_shard", f"belongs to shard {s2b.shard_of(cid, cfg['num_shards'])}"
    if subs is not None:
        if (rec.get("sub_index"), rec.get("num_subs"), rec.get("subs_sha256")) != (
                j, subs["num_subs"], subs["cases_sha256"][:16]):
            return "sub_meta", f"{rec.get('sub_index')} {rec.get('num_subs')} {rec.get('subs_sha256')}"
        if cid not in subs["case_set"][j]:
            return "wrong_sub", f"sub {s2b.sub_of(cid, subs['num_subs'])} by hash, not in sub {j}'s list"
    elif "sub_index" in rec:
        return "sub_meta", "sub-shard record in a plain shard file"
    return None


def build_final(merged: dict, cand: pd.DataFrame, cfg: dict, lookup_path: str, labels_raw_path: str, out: Path) -> list:
    """Routing + checker + flags for every merged answer; writes structured_final.jsonl and leakage_final.csv."""
    version = cfg["prompt_version"]
    lookup = pd.read_csv(lookup_path)
    pathogen = {r["case_id"]: r.get("pathogen") for r in s2b.read_jsonl(Path(labels_raw_path))}
    info = cand.set_index("case_id")
    order = [c for c in s3.bulk_order(cand) if c in merged]
    hits_all, rows = [], []
    with open(out / "structured_final.jsonl", "w", encoding="utf-8") as f:
        for cid in order:
            row = {"case_id": cid, "canonical_group": info.at[cid, "canonical_group"],
                   "disease_specific": info.at[cid, "disease_specific"], "pathogen": pathogen.get(cid)}
            pats = s3.leak_terms(row, lookup)
            fin, _ = s3.route_bulk(merged[cid], pats, version)
            hits = s3.leakage_hits(cid, fin["structured_fields"], pats)
            fl = s3.case_flags(fin["structured_fields"], hits)
            fl["leak_unresolved"] = any(h["hit_class"] == "leakage" for h in hits)
            rec = {**fin, "version": "final", "routing_mode": cfg["routing"], "checker_version": s3.CHECKER_VERSION,
                   "canonical_group": row["canonical_group"], "group_status": info.at[cid, "group_status"], **fl}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            hits_all += hits
            rows.append({"case_id": cid, "group": row["canonical_group"], "status": rec["group_status"],
                         "moved": rec["n_moved_by_checker"], **fl})
    pd.DataFrame(hits_all, columns=s3.HIT_COLS).to_csv(out / "leakage_final.csv", index=False, encoding="utf-8-sig")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bulk_dir", default=str(s3.BULK_DIR))
    ap.add_argument("--candidates", default=s3.BULK_CANDIDATES)
    ap.add_argument("--files", nargs="*", default=None, help="default: <bulk_dir>/structured_pass1_shard*.jsonl")
    ap.add_argument("--lookup", default="data/processed/step2/v2/full/group_lookup.csv")
    ap.add_argument("--labels_raw", default="data/processed/step2/v2/labels_raw.jsonl", help="pathogen per case")
    ap.add_argument("--dry_run", action="store_true", help="checks and report only")
    args = ap.parse_args(argv)

    bulk = Path(args.bulk_dir)
    cfg = s3.load_bulk_config()
    n = cfg["num_shards"]
    cand = s3.read_candidates(args.candidates)
    if s2b.ids_sha256(cand["case_id"]) != cfg["candidates_sha256"]:
        sys.exit(f"{args.candidates} is not the frozen candidate list of shard_config.json")
    cand_ids = set(cand["case_id"])
    files = sorted(args.files if args.files is not None else glob.glob(str(bulk / "structured_pass1_shard*.jsonl")))
    if not files:
        sys.exit(f"no shard files found ({bulk / 'structured_pass1_shard*.jsonl'})")
    subs_of = {}
    for fpath in files:
        m = re.search(r"structured_pass1_shard(\d+)(?:_sub(\d+))?\.jsonl$", fpath)
        if not m or not 0 <= int(m.group(1)) < n:
            sys.exit(f"{fpath}: file name must be structured_pass1_shard<i>.jsonl or "
                     f"structured_pass1_shard<i>_sub<j>.jsonl with 0 <= i < {n}")
        if m.group(2) is not None:
            i, j = int(m.group(1)), int(m.group(2))
            if i not in subs_of:
                subs_of[i] = s3.load_bulk_subs(i, cfg)
                if subs_of[i] is None:
                    sys.exit(f"{fpath}: sub-shard file but {s3.bulk_subs_path(i)} is missing")
                subs_of[i]["case_set"] = {int(k): set(v) for k, v in subs_of[i]["cases"].items()}
            if not 0 <= j < subs_of[i]["num_subs"]:
                sys.exit(f"{fpath}: sub index {j} outside 0..{subs_of[i]['num_subs'] - 1} of {s3.bulk_subs_path(i)}")
        if not args.dry_run and time.time() - Path(fpath).stat().st_mtime < MIN_IDLE_SECONDS:
            sys.exit(f"{fpath} was written less than {MIN_IDLE_SECONDS} s ago; is its run still going? "
                     "Stop it (or wait) and merge again.")
    merged_path = bulk / "structured_pass1.jsonl"
    existing = {r["case_id"]: r for r in s2b.read_jsonl(merged_path)}

    accepted, rejected, seen, stats, file_stats = [], [], {}, {}, {}
    for fpath in files:
        m = re.search(r"shard(\d+)(?:_sub(\d+))?\.jsonl$", fpath)
        i, j = int(m.group(1)), (None if m.group(2) is None else int(m.group(2)))
        subs = subs_of.get(i) if j is not None else None
        label = f"{i}" + ("" if j is None else f" sub{j}")
        st = stats.setdefault(i, Counter())
        fst = file_stats.setdefault(label, Counter())
        for ln, line in enumerate(open(fpath, encoding="utf-8"), 1):
            if not line.strip():
                continue
            st["lines"] += 1
            fst["lines"] += 1
            try:
                rec = json.loads(line)
                cid = rec["case_id"]
            except (json.JSONDecodeError, KeyError, TypeError):
                rejected.append({"shard": label, "line": ln, "case_id": None, "reason": "invalid_json",
                                 "detail": line[:100]})
                st["rejected"] += 1
                fst["rejected"] += 1
                continue
            res = check(rec, i, cfg, cand_ids, j, subs)
            if res is None and cid in seen:
                res = ("duplicate", f"first in shard {seen[cid]}")
            if res is None and cid in existing:
                if existing[cid] == rec:
                    st["already_merged"] += 1
                    fst["already_merged"] += 1
                    seen[cid] = label
                    continue
                res = ("conflict", "already in structured_pass1.jsonl with a different record")
            if res:
                rejected.append({"shard": label, "line": ln, "case_id": cid, "reason": res[0], "detail": res[1]})
                st["rejected"] += 1
                fst["rejected"] += 1
                continue
            seen[cid] = label
            accepted.append(rec)
            st["accepted"] += 1
            fst["accepted"] += 1

    shard_dir = s3.BULK_SHARD_DIR
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if accepted and not args.dry_run:
        if merged_path.exists():
            backup = shard_dir / "backup" / f"structured_pass1_{stamp}.jsonl"
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(merged_path, backup)
        with open(merged_path, "a", encoding="utf-8") as out:
            for rec in accepted:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    structured = set(existing) | {r["case_id"] for r in accepted}
    assigned = Counter(s2b.shard_of(c, n) for c in cand_ids)
    done_per = Counter(s2b.shard_of(c, n) for c in structured)
    L = [f"# Step-3 bulk merge {'(dry run) ' if args.dry_run else ''}{dt.datetime.now().isoformat(timespec='seconds')}",
         "", f"- shard_config: N={n}, {cfg['candidates_n']} candidates (sha {cfg['candidates_sha256'][:16]}), prompt "
         f"{cfg['prompt_version']} {cfg['prompt_sha256'][:16]}, {cfg['provider']} {cfg['model']}; routing: {cfg['routing']}",
         f"- files: {', '.join(Path(f).name for f in files)}",
         f"- appended to structured_pass1.jsonl: {0 if args.dry_run else len(accepted)}"
         + (f" (would append {len(accepted)})" if args.dry_run else ""), "",
         "| shard | lines read | accepted | already merged | rejected | structured / assigned |", "|---|---|---|---|---|---|"]
    for i in range(n):
        st = stats.get(i, Counter())
        L.append(f"| {i}{'' if i in stats else ' (no file)'} | {st['lines']} | {st['accepted']} | {st['already_merged']} | "
                 f"{st['rejected']} | {done_per[i]:,} / {assigned[i]:,} ({done_per[i] / max(1, assigned[i]):.1%}) |")
    for i, subs in sorted(subs_of.items()):
        L += ["", f"Shard {i} sub-shards ({s3.bulk_subs_path(i).as_posix()}, frozen {subs['created_at']}, "
              f"{subs['already_structured']} already structured before):", "",
              "| sub | file lines | accepted | already merged | rejected | structured / assigned |",
              "|---|---|---|---|---|---|"]
        for j in range(subs["num_subs"]):
            fst = file_stats.get(f"{i} sub{j}", Counter())
            sset = subs["case_set"][j]
            k = len(sset & structured)
            L.append(f"| {i} sub{j}{'' if f'{i} sub{j}' in file_stats else ' (no file)'} | {fst['lines']} | "
                     f"{fst['accepted']} | {fst['already_merged']} | {fst['rejected']} | {k:,} / {len(sset):,} "
                     f"({k / max(1, len(sset)):.1%}) |")
    L += ["", f"- all candidates structured: {len(structured):,} / {len(cand_ids):,} ({len(structured) / len(cand_ids):.1%})"]
    if rejected:
        reasons = Counter(r["reason"] for r in rejected)
        L += ["", "## Rejected", ""] + [f"- {k}: {v}" for k, v in reasons.most_common()]
        L += [f"  - shard {r['shard']} line {r['line']} {r['case_id']}: {r['reason']} {r['detail']}" for r in rejected[:30]]
        if len(rejected) > 30:
            L.append(f"  - ... {len(rejected) - 30} more in merge_rejected.csv")

    if not args.dry_run and structured:
        merged = {r["case_id"]: r for r in s2b.read_jsonl(merged_path)}
        rows = pd.DataFrame(build_final(merged, cand, cfg, args.lookup, args.labels_raw, bulk))
        g = rows.groupby("group").agg(n=("case_id", "size"), leak_unresolved=("leak_unresolved", "sum"),
                                      content_ok=("content_ok", "sum"), prior_same=("prior_same_disease", "sum"),
                                      moved=("moved", "sum"))
        order = [x for x in dict.fromkeys(cand.loc[cand["case_id"].isin(rows["case_id"]), "canonical_group"])]
        L += ["", f"## Final ({s3.CHECKER_VERSION} checker; structured_final.jsonl, leakage_final.csv)", "",
              f"- cases {len(rows)}: leak_unresolved {int(rows['leak_unresolved'].sum())}, content_ok "
              f"{int(rows['content_ok'].sum())}, prior_same_disease {int(rows['prior_same_disease'].sum())}, items moved "
              f"by the checker {int(rows['moved'].sum())} (in {int((rows['moved'] > 0).sum())} cases)", "",
              "| group | structured | leak_unresolved | content_ok | prior_same_disease | items moved |",
              "|---|---|---|---|---|---|"]
        L += [f"| {grp} | {r.n} | {r.leak_unresolved} | {r.content_ok} | {r.prior_same} | {r.moved} |"
              for grp, r in g.reindex(order).iterrows()]
    shard_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rejected, columns=["shard", "line", "case_id", "reason", "detail"]).to_csv(
        shard_dir / "merge_rejected.csv", index=False, encoding="utf-8-sig")
    (shard_dir / "merge_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
