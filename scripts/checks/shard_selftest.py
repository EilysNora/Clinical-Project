"""
Offline self-test of step-2b sharding and scripts/merge_shards.py (no API call).

Works in a temporary directory with copies of prompt_v2.txt, the shard files and
labels_raw.jsonl (the real files are only read); the Gemini client is replaced by a
fake that returns schema-valid records. Checks: refusals (unsharded run once the
snapshot exists, batch size, N, edited prompt), shard i>0 output files and metadata,
case assignment, resumability, merge (accept, idempotent re-run, rejections).

  python scripts/checks/shard_selftest.py
"""

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import step2b_llm_labels as s2b  # noqa: E402
import merge_shards  # noqa: E402

INPUT = str(ROOT / "data/processed/step2/keyword_filtered.parquet")


class FakeModels:
    calls = 0

    def generate_content(self, model, contents, config):
        FakeModels.calls += 1
        ids = re.findall(r"### case_id: (\S+)", contents)
        recs = [{"case_id": c, "is_human_patient": True, "is_single_patient_case": True, "multi_patient": False,
                 "final_diagnosis": "Test", "primary_infection_specific": None, "disease_group": None,
                 "infection_role": None, "pathogen": None, "is_infectious": False,
                 "is_tropical_or_neglected": False, "diagnosis_confirmed": "clinical", "other_diagnoses": [],
                 "evidence": "test"} for c in ids]
        return SimpleNamespace(text=json.dumps(recs), usage_metadata=None)


class FakeClient:
    def __init__(self, api_key=None):
        self.models = FakeModels()


def run_main(argv, module=s2b):
    sys.argv = ["x"] + argv
    try:
        module.main()
        return None
    except SystemExit as e:
        return str(e.code)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return bool(cond)


def main():
    ok = True
    tmp = Path(tempfile.mkdtemp(prefix="shard_test_"))
    for rel in ["data/processed/step2/v2/prompt_v2.txt", "data/processed/step2/v2/shards/done_snapshot.txt",
                "data/processed/step2/v2/shards/shard_config.json", "data/processed/step2/v2/labels_raw.jsonl"]:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp / rel)
    cwd = os.getcwd()
    os.chdir(tmp)
    os.environ["GEMINI_API_KEY"] = "fake-key-for-test"
    s2b.genai.Client = FakeClient
    try:
        v2 = Path("data/processed/step2/v2")
        cfg, snap = s2b.load_shard_config()
        # the copy of labels_raw.jsonl back to the frozen snapshot (the real file grows with merges)
        keep = [r for r in s2b.read_jsonl(v2 / "labels_raw.jsonl") if r["case_id"] in snap]
        (v2 / "labels_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
        # refusals
        ok &= check("unsharded full run refused", "sharding is active" in (run_main(["--input", INPUT]) or ""))
        ok &= check("batch size 15 refused", "batch size" in (run_main(
            ["--input", INPUT, "--shard-index", "2", "--num-shards", "5", "--batch-size", "15"]) or ""))
        ok &= check("wrong N refused", "--num-shards must be" in (run_main(
            ["--input", INPUT, "--shard-index", "2", "--num-shards", "4"]) or ""))
        # shard 2, 12 cases, then resume with 8 more
        r = run_main(["--input", INPUT, "--shard-index", "2", "--num-shards", "5", "--limit", "12", "--sleep", "0"])
        raw2 = s2b.read_jsonl(v2 / "labels_raw_shard2.jsonl")
        ok &= check("shard 2 run ok, 12 records in labels_raw_shard2.jsonl", r is None and len(raw2) == 12)
        ok &= check("own files: requests_log_shard2.jsonl, run_shard2.log; labels_raw.jsonl untouched",
                    (v2 / "requests_log_shard2.jsonl").exists() and (v2 / "run_shard2.log").exists()
                    and not (v2 / "requests_log.jsonl").exists()
                    and len(s2b.read_jsonl(v2 / "labels_raw.jsonl")) == cfg["snapshot_n"])
        ok &= check("all records: shard 2, not in snapshot, metadata",
                    all(s2b.shard_of(x["case_id"], 5) == 2 and x["case_id"] not in snap and x["shard_index"] == 2
                        and x["batch_size"] == 5 and x["prompt_sha256"] == cfg["prompt_sha256"][:16] for x in raw2))
        run_main(["--input", INPUT, "--shard-index", "2", "--num-shards", "5", "--limit", "8", "--sleep", "0"])
        raw2 = s2b.read_jsonl(v2 / "labels_raw_shard2.jsonl")
        ok &= check("resume: 20 distinct records after second run",
                    len(raw2) == 20 and len({x["case_id"] for x in raw2}) == 20)
        # merge: dry run, real, idempotent
        merge_shards.MIN_IDLE_SECONDS = 0
        run_main(["--input", INPUT, "--dry_run"], merge_shards)
        ok &= check("merge dry run leaves labels_raw.jsonl unchanged",
                    len(s2b.read_jsonl(v2 / "labels_raw.jsonl")) == cfg["snapshot_n"])
        run_main(["--input", INPUT], merge_shards)
        ok &= check("merge appends 20 records + backup",
                    len(s2b.read_jsonl(v2 / "labels_raw.jsonl")) == cfg["snapshot_n"] + 20
                    and any((v2 / "shards/backup").iterdir()))
        run_main(["--input", INPUT], merge_shards)
        ok &= check("re-run merge: nothing appended (already merged)",
                    len(s2b.read_jsonl(v2 / "labels_raw.jsonl")) == cfg["snapshot_n"] + 20)
        # bad records in another shard file
        good = dict(raw2[0])
        bad = []
        other = next(c for c in snap)                                   # in snapshot
        wrong = next(x["case_id"] for x in raw2)                        # shard-2 case placed in shard 3
        bad.append({**good, "case_id": other, "shard_index": 3})
        bad.append({**good, "case_id": wrong, "shard_index": 3})
        bad.append({**good, "shard_index": 3, "batch_size": 15})
        bad.append({**good, "shard_index": 3, "prompt_sha256": "0000000000000000"})
        bad.append({**good, "shard_index": 3, "diagnosis_confirmed": "maybe"})
        with open(v2 / "labels_raw_shard3.jsonl", "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(b) for b in bad) + "\n{not json\n")
        run_main(["--input", INPUT], merge_shards)
        import pandas as pd
        rej = pd.read_csv(v2 / "shards/merge_rejected.csv")
        ok &= check("rejections: in_snapshot, wrong_shard, batch_size, prompt, schema, invalid_json",
                    set(rej["reason"]) == {"in_snapshot", "wrong_shard", "batch_size", "prompt", "schema",
                                           "invalid_json"}
                    and len(s2b.read_jsonl(v2 / "labels_raw.jsonl")) == cfg["snapshot_n"] + 20)
        # owner = shard 0: appends to labels_raw.jsonl, logs to requests_log.jsonl (counted by QUOTA_LOG_GLOB)
        n_before = len(s2b.read_jsonl(v2 / "labels_raw.jsonl"))
        run_main(["--input", INPUT, "--shard-index", "0", "--num-shards", "5", "--limit", "5", "--sleep", "0"])
        new = s2b.read_jsonl(v2 / "labels_raw.jsonl")[n_before:]
        ok &= check("shard 0: 5 records appended to labels_raw.jsonl, all shard 0, own requests_log.jsonl",
                    len(new) == 5 and all(s2b.shard_of(x["case_id"], 5) == 0 and x["shard_index"] == 0 for x in new)
                    and (v2 / "requests_log.jsonl").exists()
                    and len(s2b.all_request_rows()) == len(s2b.read_jsonl(v2 / "requests_log.jsonl")))
        # edited prompt file
        p = Path("data/processed/step2/v2/prompt_v2.txt")
        p.write_text(p.read_text(encoding="utf-8") + "x", encoding="utf-8")
        ok &= check("edited prompt_v2.txt refused", "differs" in (run_main(
            ["--input", INPUT, "--shard-index", "2", "--num-shards", "5", "--limit", "5"]) or ""))
    finally:
        os.chdir(cwd)
        import logging
        for h in list(logging.getLogger().handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                logging.getLogger().removeHandler(h)
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
