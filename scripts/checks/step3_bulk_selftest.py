"""
Offline self-test of the step-3 bulk structuring (task T10): step3_structure_cases.py
--freeze-bulk / --set-bulk-prompt / --shard-index and scripts/merge_structured_shards.py.
No API call (fake Gemini client), works in a temporary directory with the real candidate list
(structure_candidates.csv), case texts, frozen prompts, group lookup and labels.

  A. unit: bulk_order (selected first, round robin), route_v2_checker (HPI split, moves, model lists kept)
  B. freeze N=4: every candidate in exactly one shard; a second freeze and a run before the prompt
     is chosen are refused
  C. --set-bulk-prompt structure_v3: sha256 = the repository's frozen prompt; a second set is refused
  D. guards: wrong N / index / prompt / provider / --out_dir, changed candidate list, changed case
     text, changed prompt file -> refused; --dry_run needs no API key
  E. runs: --limit, resume without duplicates, a bad answer is logged and retried, --daily-budget,
     the shared ceiling (478 attempts today in a step-2b log -> 2 calls)
  F. merge: dry run writes nothing; rejects invalid_json / schema / prompt / duplicate / wrong shard
     / not_in_candidates; final records routed (checker moves); re-merge = already_merged; conflict;
     a file written < 2 min ago is refused
  G. fallback structure_v2: freeze, set, run, merge -> HPI list, leaking items moved, model lists kept
  H. sub-shards of shard 2: freeze refused before a partial shard file is merged; --freeze-subs 4
     (unstructured cases only, sha1("sub:" + id) % 4, bulk order); guards; sub runs + resume + shared
     ceiling; merge accepts sub files, rejects wrong_sub / sub_meta, reports per sub-shard

  python scripts/checks/step3_bulk_selftest.py
"""

import datetime as dt
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import step2b_llm_labels as s2b  # noqa: E402
import step3_structure_cases as s3  # noqa: E402
import merge_structured_shards as msh  # noqa: E402

CASES = str(ROOT / "data/processed/step2/keyword_filtered.parquet")
LOOKUP = str(ROOT / "data/processed/step2/v2/full/group_lookup.csv")
LABELS_RAW = str(ROOT / "data/processed/step2/v2/labels_raw.jsonl")
CANDIDATES = ROOT / "data/processed/step3/structure_candidates.csv"
RESULTS = {"pass": 0, "fail": 0}


def check(name, cond, detail=""):
    RESULTS["pass" if cond else "fail"] += 1
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    return bool(cond)


# ------------------------------------------------------------------ fake Gemini
class FakeModels:
    calls = 0
    mode = "v3"
    bad = set()          # case_ids answered with broken JSON (once)
    group = {}

    def generate_content(self, model, contents, config):
        FakeModels.calls += 1
        cid = re.search(r"### case_id: (\S+)", contents).group(1)
        if cid in FakeModels.bad:
            FakeModels.bad.discard(cid)
            text = '{"case_id": "' + cid + '", "structured_fields": {'
        else:
            text = json.dumps(answer(cid, FakeModels.group[cid], FakeModels.mode))
        return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
            prompt_token_count=1500, candidates_token_count=600, total_token_count=2100))


class FakeClient:
    def __init__(self, api_key=None):
        self.models = FakeModels()


def answer(cid, group, mode):
    """A synthetic answer: one presentation sentence names the disease (must be moved by the checker)."""
    if mode == "v3":
        it = lambda t, p="presentation": {"text": t, "phase": p}  # noqa: E731
        return {"case_id": cid, "structured_fields": {
            "demographics": "45-year-old man", "chief_complaint": "fever for two weeks",
            "history_of_present_illness": [it("He had fever for two weeks."), it(f"Findings suggested {group}."),
                                           it("He was treated and recovered.", "after_dx")],
            "past_medical_history": [], "exposures_risk_factors": [it("farmer")],
            "physical_exam_findings": [it("temperature 39.2 C")],
            "lab_findings": [it("WBC 12,000/uL"), it(f"PCR positive for {group}", "confirms_final_dx")],
            "imaging_findings": [it("chest X-ray normal")]}}
    return {"case_id": cid, "structured_fields": {
        "demographics": "45-year-old man", "chief_complaint": "fever for two weeks",
        "history_of_present_illness": f"He had fever for two weeks. Findings suggested {group}.",
        "past_medical_history": [], "exposures_risk_factors": ["farmer"],
        "physical_exam_findings": ["temperature 39.2 C"], "lab_findings": ["WBC 12,000/uL", f"{group} serology positive"],
        "imaging_findings": ["chest X-ray normal"]},
        "diagnostic_confirmation": ["PCR positive"], "course_after_diagnosis": ["treated, recovered"]}


def run(argv):
    """step3 main(); returns None or the exit message; stdout captured in run.out."""
    sys.argv = ["step3"] + argv + ["--cases", CASES, "--sleep", "0"]
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            s3.main()
        r = None
    except SystemExit as e:
        r = str(e.code)
    run.out = buf.getvalue()
    return r


def merge(argv):
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            msh.main(argv + ["--lookup", LOOKUP, "--labels_raw", LABELS_RAW])
        r = None
    except SystemExit as e:
        r = str(e.code)
    merge.out = buf.getvalue()
    return r


def age(paths, seconds=600):
    t = time.time() - seconds
    for p in paths:
        os.utime(p, (t, t))


def log_rows(n):
    t = dt.datetime.now(dt.timezone.utc).isoformat()
    return "".join(json.dumps({"time_utc": t, "attempts": 1, "status": "ok"}) + "\n" for _ in range(n))


def setup_tmp(prefix):
    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    for rel in ["data/processed/step3/structure_candidates.csv"] + [
            f"data/processed/step3/prompt_structure_{v}.{e}" for v in ("v2", "v3") for e in ("txt", "sha256")]:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp / rel)
    os.chdir(tmp)
    Path("data/processed/step2/v2").mkdir(parents=True, exist_ok=True)
    Path("data/processed/step2/v2/rate_limits.json").write_text(json.dumps({"rpm": 10000, "rpd": 500}))
    return tmp


def read(p):
    return s2b.read_jsonl(Path(p))


# ------------------------------------------------------------------ A. unit
def part_a(cand):
    print("== A. unit")
    order = s3.bulk_order(cand)
    st = cand.set_index("case_id")["group_status"]
    n_sel = int((cand["group_status"] == "selected").sum())
    check("bulk_order: all selected cases before every reserve case",
          all(st[c] == "selected" for c in order[:n_sel]) and len(order) == len(cand) == len(set(order)))
    first = cand.set_index("case_id").loc[order[:20], "canonical_group"]
    check("bulk_order: the first 20 cases are 20 different selected groups (round robin)", first.nunique() == 20)
    pats = s3.leak_terms({"case_id": "X", "canonical_group": "Dengue", "disease_specific": "Dengue fever",
                          "pathogen": "dengue virus"}, pd.read_csv(LOOKUP))
    rec = {"case_id": "X", "structured_fields": {
        "demographics": "30-year-old woman", "chief_complaint": "fever and rash",
        "history_of_present_illness": "Fever for 3 days. NS1 antigen was positive. She was admitted.",
        "past_medical_history": ["hypertension"], "exposures_risk_factors": ["travel to Bali"],
        "physical_exam_findings": ["petechiae"], "lab_findings": ["platelets 40,000", "dengue IgM positive"],
        "imaging_findings": []}, "diagnostic_confirmation": ["RT-PCR DENV-2"], "course_after_diagnosis": ["discharged"]}
    fin, before = s3.route_v2_checker(rec, pats)
    sf = fin["structured_fields"]
    check("route_v2_checker: HPI split into sentences, the leaking one moved",
          sf["history_of_present_illness"] == ["Fever for 3 days.", "She was admitted."]
          and before["history_of_present_illness"] == ["Fever for 3 days.", "NS1 antigen was positive.", "She was admitted."],
          str(sf["history_of_present_illness"]))
    check("route_v2_checker: leaking lab item moved; model dx / course kept first",
          sf["lab_findings"] == ["platelets 40,000"] and fin["diagnostic_confirmation"] ==
          ["RT-PCR DENV-2", "NS1 antigen was positive.", "dengue IgM positive"]
          and fin["course_after_diagnosis"] == ["discharged"] and fin["n_moved_by_checker"] == 2, str(fin))
    check("route_v2_checker: nothing lost (every item routed once)",
          len(fin["routing"]) == 2 + 3 + 1 + 1 + 1 + 2)


# ------------------------------------------------------------------ B-F. structure_v3
def part_bf(cand):
    print("\n== B-F. structure_v3 bulk (temporary directory)")
    cwd = os.getcwd()
    try:
        setup_tmp("bulk_v3_")
        cfg_path = s3.BULK_CONFIG_PATH
        # B. freeze
        r = run(["--freeze-bulk", "4"])
        cfg = json.loads(cfg_path.read_text())
        sizes = {int(k): v for k, v in cfg["shard_sizes"].items()}
        check("B freeze N=4: 4 shards, sizes add up to the candidates, prompt not set",
              r is None and sorted(sizes) == [0, 1, 2, 3] and sum(sizes.values()) == len(cand) == cfg["candidates_n"]
              and cfg["prompt_version"] is None, str(sizes))
        check("B every candidate in exactly one shard (sha1 % 4)",
              all(sum(s2b.shard_of(c, 4) == i for i in range(4)) == 1 for c in cand["case_id"]))
        check("B second freeze refused", "frozen once" in str(run(["--freeze-bulk", "4"])))
        check("B run before the prompt is chosen refused",
              "not chosen" in str(run(["--shard-index", "1", "--num-shards", "4", "--dry_run"])))
        # C. set prompt
        r = run(["--set-bulk-prompt", "structure_v3"])
        cfg = json.loads(cfg_path.read_text())
        repo_sha = (ROOT / "data/processed/step3/prompt_structure_v3.sha256").read_text().strip()
        check("C set prompt structure_v3: sha256 = repository's frozen prompt, routing recorded",
              r is None and cfg["prompt_version"] == "structure_v3" and cfg["prompt_sha256"] == repo_sha
              and cfg["routing"].startswith("route_v3"))
        check("C second set refused", "already set" in str(run(["--set-bulk-prompt", "structure_v2"])))
        # D. guards and dry run
        os.environ.pop("GEMINI_API_KEY", None)
        r = run(["--shard-index", "1", "--num-shards", "4", "--dry_run"])
        check("D dry run: no API key needed, shard size reported",
              r is None and f"assigned {sizes[1]}, done 0" in run.out, run.out + str(r))
        base = ["--shard-index", "1", "--num-shards", "4", "--dry_run"]
        for name, argv, msg in [
                ("wrong --num-shards", ["--shard-index", "1", "--num-shards", "5"], "--num-shards must be 4"),
                ("--shard-index out of range", ["--shard-index", "4", "--num-shards", "4"], "--num-shards must be 4"),
                ("other prompt version", base + ["--prompt_version", "structure_v2"], "refused"),
                ("provider mistral", base + ["--provider", "mistral"], "refused"),
                ("--out_dir", base + ["--out_dir", "x"], "cannot be combined")]:
            check(f"D refused: {name}", msg in str(run(argv)), str(run(argv)))
        cp = Path("data/processed/step3/structure_candidates.csv")
        keep = cp.read_bytes()
        pd.read_csv(cp).iloc[:-1].to_csv(cp, index=False)
        check("D refused: changed candidate list", "not the frozen candidate list" in str(run(base)))
        cp.write_bytes(keep)
        pp = Path("data/processed/step3/prompt_structure_v3.txt")
        keep_p = pp.read_bytes()
        pp.write_bytes(keep_p + b" ")
        check("D refused: changed prompt file", "differs" in str(run(base)))
        pp.write_bytes(keep_p)
        alt = Path("cases_alt.parquet")
        t = pd.read_parquet(CASES, columns=["case_id", "case_text"])
        t.loc[t["case_id"] == cand["case_id"].iloc[0], "case_text"] += " changed"
        t.to_parquet(alt)
        sys_argv_cases = CASES
        sys.argv = []
        r = None
        try:
            sys.argv = ["step3"] + base + ["--cases", str(alt), "--sleep", "0"]
            with redirect_stdout(io.StringIO()):
                s3.main()
        except SystemExit as e:
            r = str(e.code)
        check("D refused: changed case text", "differ from the frozen ones" in str(r), str(r))
        alt.unlink()
        assert sys_argv_cases == CASES

        # E. runs with the fake client
        os.environ["GEMINI_API_KEY"] = "fake-key-for-test"
        s2b.genai.Client = FakeClient
        FakeModels.group = dict(zip(cand["case_id"], cand["canonical_group"]))
        files1 = s3.bulk_shard_files(1)
        mine1 = [c for c in s3.bulk_order(cand) if s2b.shard_of(c, 4) == 1]
        FakeModels.calls, FakeModels.bad = 0, {mine1[1]}
        r = run(["--shard-index", "1", "--num-shards", "4", "--limit", "5"])
        p1 = read(files1["pass1"])
        check("E --limit 5: 5 calls, 4 answers saved, the broken answer in errors_shard1.jsonl",
              r is None and FakeModels.calls == 5 and len(p1) == 4 and len(read(files1["errors"])) == 1,
              f"{r} calls {FakeModels.calls} saved {len(p1)}")
        check("E records: shard-1 cases in bulk order, tags (prompt sha, shard, candidates sha, model)",
              [x["case_id"] for x in p1] == [mine1[0]] + mine1[2:5]
              and all(x["prompt_version"] == "structure_v3" and x["prompt_sha256"] == repo_sha[:16]
                      and x["shard_index"] == 1 and x["num_shards"] == 4
                      and x["candidates_sha256"] == cfg["candidates_sha256"][:16] and x["model"] == s3.MODEL
                      and x["provider"] == "gemini" for x in p1))
        FakeModels.calls = 0
        run(["--shard-index", "1", "--num-shards", "4", "--limit", "3"])
        p1 = read(files1["pass1"])
        check("E resume --limit 3: the failed case retried first, no duplicates, 7 saved",
              FakeModels.calls == 3 and len(p1) == 7 == len({x["case_id"] for x in p1}) and p1[4]["case_id"] == mine1[1],
              f"calls {FakeModels.calls}")
        reqs = read(files1["requests"])
        check("E request log: 8 rows, 8 attempts, tokens, shard tags", len(reqs) == 8
              and sum(x["attempts"] for x in reqs) == 8 and all(x.get("total_tokens") == 2100 and x["shard_index"] == 1
                                                                 for x in reqs))
        FakeModels.calls = 0
        run(["--shard-index", "1", "--num-shards", "4", "--daily-budget", "10"])
        check("E --daily-budget 10 with 8 used today: exactly 2 calls", FakeModels.calls == 2, f"{FakeModels.calls}")
        FakeModels.calls = 0
        run(["--shard-index", "0", "--num-shards", "4", "--limit", "4"])
        run(["--shard-index", "3", "--num-shards", "4", "--limit", "3"])
        now = sum(x.get("attempts", 1) for x in s2b.today_rows(s2b.all_request_rows(s2b.PROJECT_LOG_GLOBS)))
        ceil_log = Path("data/processed/step2/v2/requests_log_shard2.jsonl")
        ceil_log.write_text(log_rows(478 - now))
        FakeModels.calls = 0
        run(["--shard-index", "2", "--num-shards", "4"])
        check("E shared ceiling: other logs at 478 today -> exactly 2 calls, then stop",
              FakeModels.calls == 2, f"calls {FakeModels.calls}")
        ceil_log.unlink()

        # F. merge
        bulk = s3.BULK_DIR
        f3 = bulk / "structured_pass1_shard3.jsonl"
        r3 = read(f3)
        shard_files = sorted(bulk.glob("structured_pass1_shard*.jsonl"))
        n_good = sum(len(read(p)) for p in shard_files)          # before the bad lines are added
        other = [c for c in cand["case_id"] if s2b.shard_of(c, 4) == 1][-1]
        bad_lines = [json.dumps(r3[0]),                                           # duplicate
                     "this is not json",                                          # invalid_json
                     json.dumps({**r3[1], "case_id": r3[1]["case_id"] + "x", "prompt_sha256": "0" * 16}),   # prompt
                     json.dumps({**r3[2], "structured_fields": {"demographics": 1}}),                       # schema
                     json.dumps({**r3[2], "case_id": other}),                                               # wrong shard
                     json.dumps({**r3[2], "case_id": "PMC0000000_01"})]                                     # not in list
        with open(f3, "a", encoding="utf-8") as f:
            f.write("\n".join(bad_lines) + "\n")
        r = merge(["--dry_run"])
        check("F dry run: report only, nothing merged",
              r is None and not (bulk / "structured_pass1.jsonl").exists() and "would append" in merge.out
              and not (bulk / "structured_final.jsonl").exists(), str(r))
        r = merge([])
        check("F file written < 2 min ago refused", "less than 120 s" in str(r), str(r))
        age(shard_files)
        r = merge([])
        merged = read(bulk / "structured_pass1.jsonl")
        rej = pd.read_csv(s3.BULK_SHARD_DIR / "merge_rejected.csv")
        check(f"F merge: {n_good} good records appended", r is None and len(merged) == n_good == len({x['case_id'] for x in merged}),
              f"{r} merged {len(merged)} expected {n_good}")
        check("F rejected: duplicate, invalid_json, prompt, schema, wrong_shard, not_in_candidates",
              sorted(rej["reason"]) == sorted(["duplicate", "invalid_json", "prompt", "schema", "wrong_shard",
                                                "not_in_candidates"]), str(sorted(rej["reason"])))
        fin = read(bulk / "structured_final.jsonl")
        check("F final: one routed record per merged case, leaking HPI sentence moved, confirms -> dx, after -> course",
              len(fin) == n_good and all(
                  x["n_moved_by_checker"] >= 1 and len(x["structured_fields"]["history_of_present_illness"]) == 1
                  and any(t.startswith("PCR positive for") for t in x["diagnostic_confirmation"])
                  and x["course_after_diagnosis"] == ["He was treated and recovered."]
                  and x["checker_version"] == s3.CHECKER_VERSION and "leak_unresolved" in x for x in fin))
        rep = (s3.BULK_SHARD_DIR / "merge_report.md").read_text(encoding="utf-8")
        check("F report: shard table, final section", "| 1 |" in rep and "## Final" in rep and "items moved" in rep)
        r = merge([])
        check("F re-merge: nothing appended, all already merged",
              r is None and len(read(bulk / "structured_pass1.jsonl")) == n_good and "appended to structured_pass1.jsonl: 0" in merge.out)
        f1 = bulk / "structured_pass1_shard1.jsonl"
        lines = f1.read_text(encoding="utf-8").splitlines()
        lines[0] = json.dumps({**json.loads(lines[0]), "created_at": "changed"})
        f1.write_text("\n".join(lines) + "\n", encoding="utf-8")
        age([f1])
        merge([])
        rej = pd.read_csv(s3.BULK_SHARD_DIR / "merge_rejected.csv")
        check("F changed record of a merged case -> conflict", "conflict" in set(rej["reason"]))
        f1.write_text("\n".join([json.dumps({**json.loads(lines[0]), "created_at": p1[0]["created_at"]})]
                                + lines[1:]) + "\n", encoding="utf-8")
        part_h(cand, cfg)
    finally:
        os.chdir(cwd)


# ------------------------------------------------------------------ H. sub-shards of shard 2
def part_h(cand, cfg):
    """Continues in part B-F's directory: shard 2 has 2 merged cases (part E ceiling run)."""
    print("\n== H. sub-shards of shard 2 (same temporary directory)")
    bulk, sd = s3.BULK_DIR, s3.BULK_SHARD_DIR
    base = ["--shard-index", "2", "--num-shards", "4"]
    mine2 = [c for c in s3.bulk_order(cand) if s2b.shard_of(c, 4) == 2]
    f2 = bulk / "structured_pass1_shard2.jsonl"
    FakeModels.calls = 0
    run(base + ["--limit", "2"])
    check("H freeze refused while structured_pass1_shard2.jsonl has unmerged cases",
          "not merged yet" in str(run(base + ["--freeze-subs", "4"])) and not s3.bulk_subs_path(2).exists())
    age(sorted(bulk.glob("structured_pass1_shard*.jsonl")))
    merge([])
    merged = {x["case_id"] for x in read(bulk / "structured_pass1.jsonl")}
    done2 = [c for c in mine2 if c in merged]
    r = run(base + ["--freeze-subs", "4"])
    subs = json.loads(s3.bulk_subs_path(2).read_text(encoding="utf-8"))
    lists = [subs["cases"][str(j)] for j in range(4)]
    allc = [c for x in lists for c in x]
    check("H freeze M=4: the shard's unstructured cases only, each in exactly one sub (sha1('sub:' + id) % 4)",
          r is None and len(done2) == 4 and sorted(allc) == sorted(set(mine2) - merged)
          and all(s2b.sub_of(c, 4) == j for j, x in enumerate(lists) for c in x)
          and subs["already_structured"] == 4 and subs["shard_assigned"] == len(mine2)
          and sum(subs["sub_sizes"].values()) == len(mine2) - 4, f"{r} {subs['sub_sizes']}")
    check("H sub lists keep the bulk processing order", all(x == [c for c in mine2 if c in set(x)] for x in lists))
    check("H second freeze refused", "frozen once" in str(run(base + ["--freeze-subs", "4"])))
    check("H freeze of shard 0 refused", "--shard-index >= 1" in str(run(["--shard-index", "0", "--num-shards", "4",
                                                                          "--freeze-subs", "3"])))
    for name, argv, msg in [
            ("shard 2 without --sub-index", base + ["--dry_run"], "split into sub-shards"),
            ("wrong --num-subs", base + ["--sub-index", "0", "--num-subs", "3", "--dry_run"], "--num-subs must be 4"),
            ("--sub-index out of range", base + ["--sub-index", "4", "--num-subs", "4", "--dry_run"], "--num-subs must be 4"),
            ("--sub-index without --num-subs", base + ["--sub-index", "0", "--dry_run"], "give both"),
            ("--sub-index without --shard-index", ["--sub-index", "0", "--num-subs", "4"], "only together with"),
            ("--freeze-subs with --sub-index", base + ["--sub-index", "0", "--num-subs", "4", "--freeze-subs", "4"],
             "cannot be combined"),
            ("sub-shard of an unsplit shard", ["--shard-index", "1", "--num-shards", "4", "--sub-index", "0",
                                               "--num-subs", "4", "--dry_run"], "missing")]:
        check(f"H refused: {name}", msg in str(run(argv)), str(run(argv)))
    r = run(base + ["--sub-index", "1", "--num-subs", "4", "--dry_run"])
    check("H dry run sub 1: its frozen size", r is None and f"sub 1/4: assigned {len(lists[1])}, done 0" in run.out,
          run.out + str(r))
    sp = s3.bulk_subs_path(2)
    keep = sp.read_text(encoding="utf-8")
    bad = json.loads(keep)
    bad["cases"]["0"].append(bad["cases"]["1"].pop())
    sp.write_text(json.dumps(bad), encoding="utf-8")
    check("H corrupted shard2_subs.json refused", "corrupted" in str(run(base + ["--sub-index", "0", "--num-subs", "4",
                                                                               "--dry_run"])))
    sp.write_text(keep, encoding="utf-8")

    FakeModels.calls = 0
    run(base + ["--sub-index", "0", "--num-subs", "4", "--limit", "3"])
    run(base + ["--sub-index", "1", "--num-subs", "4", "--limit", "2"])
    s0, s1 = read(s3.bulk_shard_files(2, 0)["pass1"]), read(s3.bulk_shard_files(2, 1)["pass1"])
    check("H runs: structured_pass1_shard2_sub0/1.jsonl, first cases of each frozen list, sub tags, same prompt/model",
          FakeModels.calls == 5 and [x["case_id"] for x in s0] == lists[0][:3] and [x["case_id"] for x in s1] == lists[1][:2]
          and all(x["sub_index"] == j and x["num_subs"] == 4 and x["subs_sha256"] == subs["cases_sha256"][:16]
                  and x["shard_index"] == 2 and x["prompt_sha256"] == cfg["prompt_sha256"][:16] and x["model"] == s3.MODEL
                  for j, xs in ((0, s0), (1, s1)) for x in xs), f"calls {FakeModels.calls}")
    FakeModels.calls = 0
    run(base + ["--sub-index", "0", "--num-subs", "4", "--limit", "2"])
    s0 = read(s3.bulk_shard_files(2, 0)["pass1"])
    check("H resume sub 0: next 2 cases, no duplicates", FakeModels.calls == 2 and [x["case_id"] for x in s0] == lists[0][:5])
    check("H sub-shard request logs exist and count for the shared ceiling",
          s3.bulk_shard_files(2, 0)["requests"].exists() and any(
              "shard2_sub0" in str(p) for g in s2b.PROJECT_LOG_GLOBS for p in Path(".").glob(g)))
    now = sum(x.get("attempts", 1) for x in s2b.today_rows(s2b.all_request_rows(s2b.PROJECT_LOG_GLOBS)))
    ceil_log = Path("data/processed/step2/v2/requests_log_shard4.jsonl")
    ceil_log.write_text(log_rows(478 - now))
    FakeModels.calls = 0
    run(base + ["--sub-index", "2", "--num-subs", "4"])
    check("H shared ceiling: other logs at 478 today -> sub 2 makes exactly 2 calls", FakeModels.calls == 2,
          f"calls {FakeModels.calls}")
    ceil_log.unlink()

    # merge with sub-shard files
    f0 = s3.bulk_shard_files(2, 0)["pass1"]
    tmpl = s0[0]
    bad_lines = [json.dumps({**tmpl, "case_id": lists[1][-1]}),                                   # wrong_sub
                 json.dumps({**tmpl, "case_id": lists[0][-1], "subs_sha256": "0" * 16}),          # sub_meta
                 json.dumps({**tmpl, "case_id": lists[3][-1], "sub_index": 3})]                   # sub_meta (file sub0)
    with open(f0, "a", encoding="utf-8") as f:
        f.write("\n".join(bad_lines) + "\n")
    with open(f2, "a", encoding="utf-8") as f:                                                     # sub record, plain file
        f.write(json.dumps({**tmpl, "case_id": lists[3][-2]}) + "\n")
    n_sub = len(s0) + len(s1) + len(read(s3.bulk_shard_files(2, 2)["pass1"]))
    age(sorted(bulk.glob("structured_pass1_shard*.jsonl")))
    before = len(read(bulk / "structured_pass1.jsonl"))
    r = merge([])
    after = read(bulk / "structured_pass1.jsonl")
    rej = pd.read_csv(sd / "merge_rejected.csv")
    rej = rej[rej["shard"].astype(str).str.startswith("2")]          # part F's bad lines stay in shard 3's file
    check(f"H merge: the {n_sub} good sub-shard records appended, no duplicates",
          r is None and len(after) == before + n_sub == len({x['case_id'] for x in after}), f"{r} {len(after)} {before} {n_sub}")
    check("H rejected: wrong_sub, sub_meta x3 (wrong subs hash, wrong sub index, sub record in the plain file)",
          sorted(rej["reason"]) == ["sub_meta", "sub_meta", "sub_meta", "wrong_sub"], str(sorted(rej["reason"])))
    rep = (sd / "merge_report.md").read_text(encoding="utf-8")
    check("H report: sub-shard table for shard 2", "Shard 2 sub-shards" in rep and "| 2 sub0 |" in rep
          and "| 2 sub3 (no file) |" in rep, rep[:400])
    fin = {x["case_id"] for x in read(bulk / "structured_final.jsonl")}
    check("H final records include the sub-shard cases", {x["case_id"] for x in s0 + s1} <= fin)
    r = merge([])
    check("H re-merge: nothing appended", r is None and "appended to structured_pass1.jsonl: 0" in merge.out)
    Path("odd").mkdir(exist_ok=True)
    shutil.copy2(f0, "odd/structured_pass1_shard2_sub7.jsonl")
    age(["odd/structured_pass1_shard2_sub7.jsonl"])
    check("H merge refuses a sub index outside shard2_subs.json",
          "outside" in str(merge(["--files", "odd/structured_pass1_shard2_sub7.jsonl"])))
    shutil.copy2(f0, "odd/structured_pass1_shard1_sub0.jsonl")
    age(["odd/structured_pass1_shard1_sub0.jsonl"])
    check("H merge refuses a sub-shard file of an unsplit shard",
          "missing" in str(merge(["--files", "odd/structured_pass1_shard1_sub0.jsonl"])))


# ------------------------------------------------------------------ G. structure_v2 fallback
def part_g(cand):
    print("\n== G. fallback structure_v2 (temporary directory)")
    cwd = os.getcwd()
    try:
        setup_tmp("bulk_v2_")
        os.environ["GEMINI_API_KEY"] = "fake-key-for-test"
        FakeModels.mode, FakeModels.bad, FakeModels.calls = "v2", set(), 0
        run(["--freeze-bulk", "4"])
        r = run(["--set-bulk-prompt", "structure_v2"])
        cfg = json.loads(s3.BULK_CONFIG_PATH.read_text())
        check("G set prompt structure_v2: repository sha, routing route_v2_checker",
              r is None and cfg["prompt_sha256"] == (ROOT / "data/processed/step3/prompt_structure_v2.sha256").read_text().strip()
              and cfg["routing"].startswith("route_v2_checker"))
        run(["--shard-index", "0", "--num-shards", "4", "--limit", "3"])
        p0 = read(s3.bulk_shard_files(0)["pass1"])
        check("G 3 v2 answers saved (schema StructuredCaseV2)", FakeModels.calls == 3 and len(p0) == 3
              and all(isinstance(x["structured_fields"]["history_of_present_illness"], str) for x in p0))
        age(s3.BULK_DIR.glob("structured_pass1_shard*.jsonl"))
        r = merge([])
        fin = read(s3.BULK_DIR / "structured_final.jsonl")
        check("G final: HPI list without the leaking sentence; serology moved; model dx / course kept",
              r is None and len(fin) == 3 and all(
                  x["structured_fields"]["history_of_present_illness"] == ["He had fever for two weeks."]
                  and x["structured_fields"]["lab_findings"] == ["WBC 12,000/uL"]
                  and x["diagnostic_confirmation"][0] == "PCR positive" and len(x["diagnostic_confirmation"]) == 3
                  and x["course_after_diagnosis"] == ["treated, recovered"] and x["n_moved_by_checker"] == 2
                  for x in fin), str(r) + json.dumps(fin[:1])[:400])
    finally:
        os.chdir(cwd)


def main():
    logging.basicConfig(level=logging.WARNING)
    cand = pd.read_csv(CANDIDATES)
    part_a(cand)
    part_bf(cand)
    part_g(cand)
    print(f"\n{RESULTS['pass']} passed, {RESULTS['fail']} failed")
    print("ALL PASS" if not RESULTS["fail"] else "FAILURES")
    sys.exit(1 if RESULTS["fail"] else 0)


if __name__ == "__main__":
    main()
