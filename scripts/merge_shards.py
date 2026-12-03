"""
Merge teammates' step-2b shard files (labels_raw_shard<i>.jsonl) and helpers' sub-shard
files (labels_raw_shard<i>_sub<j>.jsonl, see shards/shard<i>_subs.json) into labels_raw.jsonl.

Every record is checked; only records that pass are appended to labels_raw.jsonl
(after a backup copy). The shard files are never modified or deleted, so the merge can
be re-run at any time: records already merged are recognised and skipped.

Checks per record (reason code in merge_rejected.csv):
  invalid_json         line is not valid JSON
  schema               fails the CaseLabel schema of step2b_llm_labels.py
  prompt / model / batch_size / shard_meta
                       prompt_version + prompt_sha256, model, batch_size, or shard_index /
                       num_shards / shard_snapshot_sha256 differ from shard_config.json
  not_in_input         case_id is not in keyword_filtered.parquet
  in_snapshot          case_id was already done before sharding (done_snapshot.txt)
  wrong_shard          sha1(case_id) % N is not this file's shard
  sub_meta             (sub-shard files) sub_index / num_subs / subs_sha256 differ from
                       shard<i>_subs.json
  wrong_sub            (sub-shard files) case_id is not in this sub-shard's frozen list
  duplicate            case_id appears more than once in the shard files (first kept)
  conflict             case_id already in labels_raw.jsonl with a different record
                       (identical records = already_merged, not an error)

Outputs (data/processed/step2/v2/shards/): merge_report.md (latest run),
merge_rejected.csv, backup/labels_raw_<time>.jsonl (copy before appending).
Do not run while step 2b (shard 0) is writing labels_raw.jsonl.

  python scripts/merge_shards.py --dry_run     # checks and report only
  python scripts/merge_shards.py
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

LABEL_KEYS = list(s2b.CaseLabel.model_fields)
MIN_IDLE_SECONDS = 120


def check(rec: dict, i: int, cfg: dict, input_ids: set, snapshot: set, j=None, subs=None):
    """Reason code if the record is rejected, else None. j / subs: sub-shard file."""
    try:
        s2b.CaseLabel.model_validate({k: rec[k] for k in LABEL_KEYS if k in rec})
    except ValidationError as e:
        return "schema", str(e).splitlines()[0][:200]
    if rec.get("prompt_version") != cfg["prompt_version"] or rec.get("prompt_sha256") != cfg["prompt_sha256"][:16]:
        return "prompt", f"{rec.get('prompt_version')} {rec.get('prompt_sha256')}"
    if rec.get("model") != cfg["model"]:
        return "model", str(rec.get("model"))
    if rec.get("batch_size") != cfg["batch_size"]:
        return "batch_size", str(rec.get("batch_size"))
    if (rec.get("shard_index"), rec.get("num_shards"), rec.get("shard_snapshot_sha256")) != (
            i, cfg["num_shards"], cfg["snapshot_sha256"][:16]):
        return "shard_meta", f"{rec.get('shard_index')} {rec.get('num_shards')} {rec.get('shard_snapshot_sha256')}"
    cid = rec["case_id"]
    if cid not in input_ids:
        return "not_in_input", ""
    if cid in snapshot:
        return "in_snapshot", ""
    if s2b.shard_of(cid, cfg["num_shards"]) != i:
        return "wrong_shard", f"belongs to shard {s2b.shard_of(cid, cfg['num_shards'])}"
    if j is not None:
        if (rec.get("sub_index"), rec.get("num_subs"), rec.get("subs_sha256")) != (
                j, subs["num_subs"], subs["cases_sha256"][:16]):
            return "sub_meta", f"{rec.get('sub_index')} {rec.get('num_subs')} {rec.get('subs_sha256')}"
        if cid not in subs["case_set"][j]:
            return "wrong_sub", f"sub {s2b.sub_of(cid, subs['num_subs'])} by hash, not in sub {j}'s list"
    elif "sub_index" in rec:
        return "sub_meta", "sub-shard record in a plain shard file"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2_dir", default="data/processed/step2/v2")
    ap.add_argument("--input", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--files", nargs="*", default=None, help="default: <v2_dir>/labels_raw_shard*.jsonl")
    ap.add_argument("--dry_run", action="store_true", help="check and report only; labels_raw.jsonl unchanged")
    args = ap.parse_args()

    v2 = Path(args.v2_dir)
    raw_path = v2 / "labels_raw.jsonl"
    cfg, snapshot = s2b.load_shard_config()
    n = cfg["num_shards"]
    if not args.dry_run and raw_path.exists() and time.time() - raw_path.stat().st_mtime < MIN_IDLE_SECONDS:
        sys.exit(f"{raw_path} was written less than {MIN_IDLE_SECONDS} s ago; is step 2b still running? "
                 "Stop it (or wait) and merge again.")
    input_ids = set(pd.read_parquet(args.input, columns=["case_id"])["case_id"])
    if s2b.ids_sha256(input_ids) != cfg["input_case_ids_sha256"]:
        sys.exit(f"{args.input} is not the input file of the shard configuration")
    existing = {r["case_id"]: r for r in s2b.read_jsonl(raw_path)}
    files = sorted(args.files if args.files is not None else glob.glob(str(v2 / "labels_raw_shard*.jsonl")))
    if not files:
        sys.exit(f"no shard files found ({v2 / 'labels_raw_shard*.jsonl'})")

    accepted, rejected, seen = [], [], {}
    stats, file_stats, subs_of = {}, {}, {}
    for f in files:
        m = re.search(r"labels_raw_shard(\d+)(?:_sub(\d+))?\.jsonl$", f)
        if not m or not 1 <= int(m.group(1)) < n:
            sys.exit(f"{f}: file name must be labels_raw_shard<i>.jsonl or labels_raw_shard<i>_sub<j>.jsonl "
                     f"with 1 <= i < {n}")
        i = int(m.group(1))
        j = None if m.group(2) is None else int(m.group(2))
        subs = None
        if j is not None:
            if i not in subs_of:
                subs_of[i] = s2b.load_subs(i, cfg)
                if subs_of[i] is None:
                    sys.exit(f"{f}: sub-shard file but {s2b.subs_path(i)} is missing")
                subs_of[i]["case_set"] = {int(k): set(v) for k, v in subs_of[i]["cases"].items()}
            subs = subs_of[i]
            if not 0 <= j < subs["num_subs"]:
                sys.exit(f"{f}: sub index {j} outside 0..{subs['num_subs'] - 1} of {s2b.subs_path(i)}")
        label = f"{i}" + ("" if j is None else f" sub{j}")
        st = stats.setdefault(i, Counter())
        fst = file_stats.setdefault(label, Counter())
        for ln, line in enumerate(open(f, encoding="utf-8"), 1):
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
            res = check(rec, i, cfg, input_ids, snapshot, j, subs)
            if res is None and cid in seen:
                res = ("duplicate", f"first in {seen[cid]}")
            if res is None and cid in existing:
                if existing[cid] == rec:
                    st["already_merged"] += 1
                    fst["already_merged"] += 1
                    seen[cid] = f"shard {label}"
                    continue
                res = ("conflict", "already in labels_raw.jsonl with a different record")
            if res:
                rejected.append({"shard": label, "line": ln, "case_id": cid, "reason": res[0], "detail": res[1]})
                st["rejected"] += 1
                fst["rejected"] += 1
                st["rej_" + res[0]] += 1
                continue
            seen[cid] = f"shard {label}"
            accepted.append(rec)
            st["accepted"] += 1
            fst["accepted"] += 1

    shard_dir = s2b.SHARD_DIR
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if accepted and not args.dry_run:
        backup = shard_dir / "backup" / f"labels_raw_{stamp}.jsonl"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_path, backup)
        with open(raw_path, "a", encoding="utf-8") as out:
            for rec in accepted:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # coverage per shard after the merge (labels_raw.jsonl + what was appended now)
    labelled = set(existing) | {r["case_id"] for r in accepted}
    todo = [c for c in input_ids if c not in snapshot]
    assigned = Counter(s2b.shard_of(c, n) for c in todo)
    done_per = Counter(s2b.shard_of(c, n) for c in todo if c in labelled)
    L = [f"# Shard merge {'(dry run) ' if args.dry_run else ''}{dt.datetime.now().isoformat(timespec='seconds')}", "",
         f"- shard_config: N={n}, snapshot {cfg['snapshot_n']} done cases (sha {cfg['snapshot_sha256'][:16]}), "
         f"prompt {cfg['prompt_version']} {cfg['prompt_sha256'][:16]}, model {cfg['model']}, batch {cfg['batch_size']}",
         f"- files: {', '.join(Path(f).name for f in files)}",
         f"- appended to labels_raw.jsonl: {0 if args.dry_run else len(accepted)}"
         + (f" (would append {len(accepted)})" if args.dry_run else "")
         + (f"; backup {shard_dir.as_posix()}/backup/labels_raw_{stamp}.jsonl" if accepted and not args.dry_run else ""),
         "", "| shard | lines read | accepted | already merged | rejected | labelled / assigned |",
         "|---|---|---|---|---|---|"]
    for i in range(n):
        st = stats.get(i, Counter())
        src = "labels_raw.jsonl (owner)" if i == 0 else ("-" if i not in stats else "")
        L.append(f"| {i} {src} | {st['lines'] if i else '-'} | {st['accepted'] if i else '-'} | "
                 f"{st['already_merged'] if i else '-'} | {st['rejected'] if i else '-'} | "
                 f"{done_per[i]:,} / {assigned[i]:,} ({done_per[i] / max(1, assigned[i]):.1%}) |")
    for i, subs in sorted(subs_of.items()):
        L += ["", f"Shard {i} sub-shards ({s2b.subs_path(i).as_posix()}, frozen {subs['created_at']}):", "",
              "| sub | file lines | accepted | already merged | rejected | labelled / assigned |",
              "|---|---|---|---|---|---|"]
        for j in range(subs["num_subs"]):
            fst = file_stats.get(f"{i} sub{j}", Counter())
            sset = subs["case_set"][j]
            d = len(sset & labelled)
            L.append(f"| {i} sub{j} | {fst['lines']} | {fst['accepted']} | {fst['already_merged']} | "
                     f"{fst['rejected']} | {d:,} / {len(sset):,} ({d / max(1, len(sset)):.1%}) |")
    total_done = len(snapshot) + sum(done_per.values())
    L += ["", f"- all cases labelled: {total_done:,} / {len(input_ids):,} ({total_done / len(input_ids):.1%})"]
    reasons = Counter(r["reason"] for r in rejected)
    if rejected:
        L += ["", "## Rejected", ""] + [f"- {k}: {v}" for k, v in reasons.most_common()]
        L += [f"  - shard {r['shard']} line {r['line']} {r['case_id']}: {r['reason']} {r['detail']}"
              for r in rejected[:30]]
        if len(rejected) > 30:
            L.append(f"  - ... {len(rejected) - 30} more in merge_rejected.csv")
    shard_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rejected, columns=["shard", "line", "case_id", "reason", "detail"]).to_csv(
        shard_dir / "merge_rejected.csv", index=False, encoding="utf-8-sig")
    (shard_dir / "merge_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
