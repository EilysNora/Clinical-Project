"""
Offline self-test of the shared Gemini quota on one machine (no API call).

Rule (2026-12-03): every Gemini run on this machine - step 2b owner / shard / sub-shard and
step 3 - counts ALL of today's request logs (s2b.PROJECT_LOG_GLOBS) against the project-wide
ceiling rpd - 20 (480); the per-job --daily-budget still counts only the job's own log.
Background: a sub-shard run on the owner's key spent 346 attempts in
requests_log_shard3_sub0.jsonl and the next shard-0 run reported "0 attempts today".

Works in a temporary directory with seeded request logs and a fake Gemini client:
  1. unit: which logs count (step 2 owner / pilot / shard / sub-shard, step 3; not Mistral,
     not yesterday), no double counting of a file matched by two globs;
  2. unit: the limiter stops at the ceiling although the job's own count is far below it;
  3. end to end, step 2b main(): a shard-0 run and a sub-shard run each stop at the ceiling.
(The step-3 wiring is tested end to end in scripts/checks/step3_v3_selftest.py.)

  python scripts/checks/quota_limiter_selftest.py
"""

import datetime as dt
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "checks"))
import step2b_llm_labels as s2b  # noqa: E402
from shard_selftest import FakeClient, FakeModels, run_main, check  # noqa: E402

INPUT = str(ROOT / "data/processed/step2/keyword_filtered.parquet")
V2 = Path("data/processed/step2/v2")


def rows(n, days_ago=0):
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)
    return [{"time_utc": t.isoformat(), "attempts": 1, "status": "ok"} for _ in range(n)]


def write_log(rel, recs):
    p = Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def seed():
    """475 attempts today on this machine, spread over every kind of log, plus noise."""
    write_log(V2 / "requests_log.jsonl", rows(100) + rows(400, days_ago=2))   # owner (shard 0)
    write_log(V2 / "requests_log_shard3_sub0.jsonl", rows(300))               # sub-shard on owner's key
    write_log(V2 / "pilot_b5/requests_log.jsonl", rows(20))                   # step 2b pilot
    write_log(V2 / "requests_log_shard2.jsonl", rows(40))                     # shard log
    write_log("data/processed/step3/pilot_v3/requests_log.jsonl", rows(15))   # step 3 (Gemini)
    write_log("data/processed/step3/pilot_mistral/mistral_requests_log.jsonl", rows(999))  # not Gemini
    return 100 + 300 + 20 + 40 + 15


def main():
    ok = True
    tmp = Path(tempfile.mkdtemp(prefix="quota_test_"))
    for rel in ["data/processed/step2/v2/prompt_v2.txt", "data/processed/step2/v2/shards/done_snapshot.txt",
                "data/processed/step2/v2/shards/shard_config.json", "data/processed/step2/v2/labels_raw.jsonl",
                "data/processed/step2/v2/shards/shard3_subs.json"]:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp / rel)
    cwd = os.getcwd()
    os.chdir(tmp)
    os.environ["GEMINI_API_KEY"] = "fake-key-for-test"
    s2b.genai.Client = FakeClient
    try:
        (V2 / "rate_limits.json").write_text(json.dumps({"rpm": 1000, "rpd": 500}))
        today_total = seed()
        # labels_raw.jsonl back to the frozen snapshot, so shard 0 has cases to do again
        snap = set((V2 / "shards/done_snapshot.txt").read_text().split())
        keep = [r for r in s2b.read_jsonl(V2 / "labels_raw.jsonl") if r["case_id"] in snap]
        (V2 / "labels_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
        # ---- 1. which logs count
        proj = s2b.today_rows(s2b.all_request_rows(s2b.PROJECT_LOG_GLOBS))
        ok &= check(f"project rows today = {today_total} (owner, pilot, shard, sub-shard, step 3; "
                    f"no Mistral, no yesterday)", sum(r["attempts"] for r in proj) == today_total)
        dup = s2b.all_request_rows(s2b.PROJECT_LOG_GLOBS + [str(V2 / "requests_log*.jsonl")])
        ok &= check("a file matched by two globs is read once",
                    len(dup) == len(s2b.all_request_rows(s2b.PROJECT_LOG_GLOBS)))
        ok &= check("owner labelling budget still counts the labelling logs only (100 + 20 today)",
                    len(s2b.today_rows(s2b.all_request_rows())) == 120)
        # ---- 2. limiter: own count 0, ceiling 480 - 475 = 5 attempts left
        lim = s2b.make_limiter(1000, 500, own_rows=[], budget=480)
        ok &= check("make_limiter: project_today 475, own count 0, ceiling 480",
                    lim.project_today == today_total and lim.count_today == 0 and lim.project_ceiling() == 480)
        n = 0
        try:
            for _ in range(10):
                lim.wait()
                n += 1
        except s2b.DailyQuotaExceeded as e:
            msg = str(e)
        ok &= check("limiter allows exactly 5 more attempts, then 'project-wide ceiling'",
                    n == 5 and "project-wide ceiling" in msg)
        # ---- 3a. step 2b shard-0 run: 5 batches of 5 then stop (the old code allowed 380)
        FakeModels.calls = 0
        n0 = len(s2b.read_jsonl(V2 / "labels_raw.jsonl"))
        run_main(["--input", INPUT, "--shard-index", "0", "--num-shards", "5", "--limit", "60", "--sleep", "0"])
        ok &= check("step 2b shard 0: stops after 5 requests (25 cases) at the project-wide ceiling",
                    FakeModels.calls == 5 and len(s2b.read_jsonl(V2 / "labels_raw.jsonl")) - n0 == 25)
        # ---- 3b. sub-shard run (own log empty) on the same machine: no attempt left at all
        FakeModels.calls = 0
        run_main(["--input", INPUT, "--shard-index", "3", "--num-shards", "5", "--sub-index", "1",
                  "--num-subs", "3", "--limit", "20", "--sleep", "0"])
        ok &= check("step 2b sub-shard run: 0 requests (ceiling already reached by the other logs)",
                    FakeModels.calls == 0 and not s2b.read_jsonl(V2 / "labels_raw_shard3_sub1.jsonl"))
        # ---- 3c. a new quota day: yesterday's 480 do not block (rows moved 2 days back)
        for p in Path("data/processed").rglob("requests_log*.jsonl"):
            rs = s2b.read_jsonl(p)
            for r in rs:
                r["time_utc"] = (dt.datetime.fromisoformat(r["time_utc"]) - dt.timedelta(days=2)).isoformat()
            p.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        FakeModels.calls = 0
        run_main(["--input", INPUT, "--shard-index", "3", "--num-shards", "5", "--sub-index", "1",
                  "--num-subs", "3", "--limit", "10", "--sleep", "0"])
        ok &= check("next quota day: sub-shard run labels 10 cases in 2 requests",
                    FakeModels.calls == 2 and len(s2b.read_jsonl(V2 / "labels_raw_shard3_sub1.jsonl")) == 10)
    finally:
        os.chdir(cwd)
        for h in list(logging.getLogger().handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                logging.getLogger().removeHandler(h)
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
