"""
Offline self-test of structure_v3 and checker v4 (scripts/step3_structure_cases.py); no API call.

  A. checker v4 on fixed strings: the pilot-v2 false positives are no longer `leakage`
     (negated findings, vaccine / prophylaxis names, prior episodes in any field, bare disease
     name in past_medical_history) and true leaks still are;
  B. pilot v2 final records re-checked: checker v3 (leakage_final.csv) vs v4, same lookup;
  C. route_v3 on a hand-made answer (phases, checker move, string-field leak, invalid phase);
  D. the v3 response schema converts to a Gemini schema (enum phase) offline;
  E. end to end with a fake Gemini client on the 30 pilot cases (answers built from the
     pilot-v2 records, every structured item tagged "presentation", diagnostic_confirmation
     tagged confirms_final_dx, course after_dx): 30 calls, no rerun, nothing lost, checker
     moves counted, frozen prompt = data/processed/step3/prompt_structure_v3.txt;
     budget 40 (35 used earlier -> 5 calls) and the project-wide ceiling (478 attempts
     today in a step-2b log -> 2 calls);
  F. checker v5 (2026-12-05) re-routes the pilot_v3 answers: exactly the 4 items found by the
     pilot-v3 judge change (3 prior-episode clues back to structured_fields, 1 open differential
     "cannot be ruled out" to diagnostic_confirmation); no unresolved leakage.
  Part A also holds the v5 strings (month-year / "previous ... infections" / "N years ago"
  prior episodes; open differentials stay leakage).

  python scripts/checks/step3_v3_selftest.py
"""

import datetime as dt
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import step2b_llm_labels as s2b  # noqa: E402
import step3_structure_cases as s3  # noqa: E402

CASES = str(ROOT / "data/processed/step2/keyword_filtered.parquet")
LOOKUP_FULL = ROOT / "data/processed/step2/v2/full/group_lookup.csv"
LOOKUP_V2 = ROOT / "data/processed/step2/v2/preview_3303_v6/group_lookup.csv"
SAMPLE = ROOT / "data/processed/step3/pilot/sample.csv"
PILOT_V2 = ROOT / "data/processed/step3/pilot_v2"
PILOT_V3 = ROOT / "data/processed/step3/pilot_v3"
RESULTS = {"pass": 0, "fail": 0}


def check(name, cond, detail=""):
    RESULTS["pass" if cond else "fail"] += 1
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    return bool(cond)


def classes(text, field, pats):
    return [(h["hit_class"], h["clue"], h["matched"]) for h in s3.leakage_hits("x", {field: [text]}, pats)]


# ------------------------------------------------------------------ A. checker v4 strings
NOT_LEAK = [  # (group, field, text, expected class or None = any non-leakage)
    ("Tuberculosis", "lab_findings", "ultrasound scan of the abdomen was negative for any features suggestive of "
                                     "gastrointestinal TB", "negative_test"),
    ("Tuberculosis", "imaging_findings", "no typical imaging findings of tuberculosis", "negative_test"),
    ("COVID-19", "lab_findings", "serological testing after 4 weeks of Pfizer-BioNTech COVID-19 vaccinations "
                                 "confirmed that she did not have serological immunity", "vaccination_context"),
    ("Malaria", "exposures_risk_factors", "taken a prescription medication for malaria prevention (unverified)", None),
    ("Malaria", "past_medical_history", "malaria chemoprophylaxis with doxycycline during the trip", None),
    ("Dengue", "past_medical_history", "dengue fever six years back", "allowed_clue"),
    ("Brucellosis", "past_medical_history", "brucellosis", "allowed_clue"),
    ("Tuberculosis", "history_of_present_illness", "He had been treated for pulmonary tuberculosis 6 years ago.",
     "allowed_clue"),
    ("Tuberculosis", "history_of_present_illness", "She had a history of tuberculosis in 2015 and completed "
                                                   "treatment.", "allowed_clue"),
    ("Malaria", "physical_exam_findings", "no evidence of malaria stigmata", "negative_test"),
    # checker v5 (pilot-v3 judge): prior episodes the v4 checker moved
    ("Tuberculosis", "history_of_present_illness", "The patient received 2 months of TB pleurisy treatment 30 years "
                                                   "ago and then stopped taking tuberculosis medication.",
     "allowed_clue"),
    ("Malaria", "past_medical_history", "reported to have previous uncomplicated malarial infections that were "
                                        "successfully treated with oral medication", "allowed_clue"),
    ("Malaria", "history_of_present_illness", "The patient had her first episode of malaria in August of 2010 "
                                              "during which she was treated with oral quinine.", "allowed_clue"),
    ("Brucellosis", "history_of_present_illness", "She was first diagnosed with brucellosis in February 2020.",
     "allowed_clue"),
    ("Tuberculosis", "lab_findings", "spinal tuberculosis was excluded by a negative culture", "negative_test"),
]
LEAK = [  # (group, field, text, the term that must be `leakage`)
    ("Leishmaniasis", "lab_findings", "indirect immunofluorescence (IIF) positive for anti-Leishmania IgG antibodies, "
                                      "reaching a titer of 80", "Leishmania"),
    ("Dengue", "lab_findings", "immunoglobulin M enzyme-linked immunosorbent assay serology positive for the Dengue "
                               "virus", "Dengue"),
    ("Dengue", "lab_findings", "dengue IgM antibody done by chromatographic immunoassay was positive on the 6th day of "
                               "the illness", "dengue"),
    ("Brucellosis", "lab_findings", "seroconversion from negative to positive IgG antibody to brucellosis", "brucellosis"),
    ("COVID-19", "lab_findings", "RT-PCR for SARS-CoV-2 was positive two weeks after her second COVID-19 vaccine dose",
     "SARS-CoV-2"),
    ("Malaria", "lab_findings", "thin blood smear showed Plasmodium falciparum ring forms", "falciparum"),
    ("Malaria", "history_of_present_illness", "She was diagnosed with malaria 3 days ago at a local clinic.", "malaria"),
    ("Tuberculosis", "lab_findings", "sputum smear negative for AFB but Xpert MTB/RIF detected Mycobacterium "
                                     "tuberculosis", "tuberculosis"),
    ("Tuberculosis", "past_medical_history", "pulmonary tuberculosis confirmed by a positive sputum culture on "
                                             "admission", "tuberculosis"),
    ("COVID-19", "history_of_present_illness", "Symptoms were not subsiding and a test for COVID-19 was requested.",
     "COVID-19"),
    ("Leishmaniasis", "imaging_findings", "splenomegaly consistent with visceral leishmaniasis", "leishmaniasis"),
    ("Dengue", "past_medical_history", "DF 22 days before the presentation", "DF"),            # current episode
    ("Dengue", "history_of_present_illness", "He had a history of DF 22 days before the presentation.", "DF"),
    ("Tuberculosis", "history_of_present_illness", "He received HRZE anti-TB therapy.", "TB"),
    # checker v5: an open differential is a leak, not a negative test
    ("Brucellosis", "history_of_present_illness", "Preliminary diagnosis is suppurative spondylitis, although "
                                                  "brucellosis spondylitis cannot be ruled out.", "brucellosis"),
    ("Tuberculosis", "imaging_findings", "spinal tuberculosis could not be excluded", "tuberculosis"),
    # checker v5: a month-year date does not beat a recent span (current illness)
    ("Malaria", "history_of_present_illness", "She was diagnosed with malaria in March 2024, 3 days before "
                                              "admission.", "malaria"),
]


def part_a(pats_by_group):
    print("\n== A. checker v4 on fixed strings")
    ok = True
    for g, f, text, want in NOT_LEAK:
        cl = classes(text, f, pats_by_group[g])
        good = cl and not any(c == "leakage" for c, _, _ in cl) and (want is None or any(c == want for c, _, _ in cl))
        ok &= check(f"not a leak ({g}, {f}): {text[:70]}", good, str(cl))
    for g, f, text, term in LEAK:
        cl = classes(text, f, pats_by_group[g])
        ok &= check(f"leak ({g}, {f}): {text[:70]}",
                    any(c == "leakage" and term.lower() in m.lower() for c, _, m in cl), str(cl))
    return ok


# ------------------------------------------------------------------ B. pilot v2 re-check
def part_b(sample):
    print("\n== B. pilot v2 final records: checker v3 (leakage_final.csv) vs v4, same lookup")
    lookup = pd.read_csv(LOOKUP_V2)
    pats = {r["case_id"]: s3.leak_terms(r, lookup) for r in sample.to_dict("records")}
    recs = {r["case_id"]: r for r in s2b.read_jsonl(PILOT_V2 / "structured_final.jsonl")}
    old = pd.read_csv(PILOT_V2 / "leakage_final.csv")
    old_l = old[old["hit_class"] == "leakage"]
    new = pd.DataFrame([h for c, r in recs.items() for h in s3.leakage_hits(c, r["structured_fields"], pats[c])])
    new_l = new[new["hit_class"] == "leakage"]
    print(f"   leakage: v3 {len(old_l)} hits in {old_l['case_id'].nunique()} cases -> v4 {len(new_l)} hits in "
          f"{new_l['case_id'].nunique()} cases")
    key = ["case_id", "field", "matched", "item"]
    gone = old_l.merge(new[key + ["hit_class", "clue"]], on=key, how="left")
    gone = gone[gone["hit_class_y"] != "leakage"].drop_duplicates(["case_id", "field", "item"])
    for r in gone.itertuples():
        print(f"   no longer leakage: {r.case_id} {r.field} '{r.matched}' -> {r.hit_class_y}"
              f"{'/' + r.clue if isinstance(r.clue, str) and r.clue else ''}: {r.item[:110]}")
    fp_items = {("PMC10753637_01", "lab_findings"), ("PMC11165128_01", "imaging_findings"),
                ("PMC10043414_02", "lab_findings"), ("PMC6180980_01", "exposures_risk_factors"),
                ("PMC10876100_02", "past_medical_history"), ("PMC8266458_01", "past_medical_history")}
    ok = check("the 6 judged false-positive items of pilot v2 are no longer leakage",
               fp_items <= set(zip(gone["case_id"], gone["field"])),
               str(fp_items - set(zip(gone["case_id"], gone["field"]))))
    flags = {c: s3.case_flags(r["structured_fields"], [h for h in new.to_dict("records") if h["case_id"] == c])
             for c, r in recs.items()}
    ok &= check("prior_same_disease now set for PMC10876100_02 ('dengue fever six years back') and "
                "PMC8266458_01 (bare 'brucellosis')",
                flags["PMC10876100_02"]["prior_same_disease"] and flags["PMC8266458_01"]["prior_same_disease"])
    still = new_l.drop_duplicates(["case_id", "field", "item"])
    ok &= check("true confirmatory leaks in lab_findings stay leakage (>= 10 cases)",
                still[still["field"] == "lab_findings"]["case_id"].nunique() >= 10)
    return ok


# ------------------------------------------------------------------ C. route_v3
def part_c(pats_by_group):
    print("\n== C. route_v3 on a hand-made answer (malaria)")
    rec = {"case_id": "T1", "structured_fields": {
        "demographics": "34-year-old man", "chief_complaint": "fever for 5 days",
        "history_of_present_illness": [
            {"text": "Fever and chills started 5 days after returning from Ghana.", "phase": "presentation"},
            {"text": "Oral amoxicillin for 3 days did not help.", "phase": "presentation"},
            {"text": "Artesunate was started.", "phase": "after_dx"},
            {"text": "The smear confirmed Plasmodium falciparum malaria.", "phase": "presentation"},   # mis-tagged
            {"text": "He recovered.", "phase": "bogus"}],                                          # invalid phase
        "past_medical_history": [{"text": "No history of diabetes mellitus, hypertension, or tuberculosis.",
                                  "phase": "presentation"}],
        "exposures_risk_factors": [{"text": "travel to a malaria-endemic area of Ghana", "phase": "presentation"}],
        "physical_exam_findings": [{"text": "splenomegaly", "phase": "presentation"}],
        "lab_findings": [{"text": "platelets 62,000/uL", "phase": "presentation"},
                         {"text": "thick smear: P. falciparum 4% parasitemia", "phase": "confirms_final_dx"},
                         {"text": "malaria rapid diagnostic test negative", "phase": "presentation"},
                         {"text": "parasitemia cleared after 48 hours", "phase": "after_dx"}],
        "imaging_findings": []}}
    fin, before = s3.route_v3(rec, pats_by_group["Malaria"])
    sf = fin["structured_fields"]
    ok = check("HPI: presentation sentences kept as a list of strings; mis-tagged confirmation moved by the checker",
               sf["history_of_present_illness"] == ["Fever and chills started 5 days after returning from Ghana.",
                                                    "Oral amoxicillin for 3 days did not help.", "He recovered."],
               str(sf["history_of_present_illness"]))
    ok &= check("diagnostic_confirmation = tagged confirmation + checker move",
                fin["diagnostic_confirmation"] == ["The smear confirmed Plasmodium falciparum malaria.",
                                                   "thick smear: P. falciparum 4% parasitemia"],
                str(fin["diagnostic_confirmation"]))
    ok &= check("course_after_diagnosis = after_dx items",
                fin["course_after_diagnosis"] == ["Artesunate was started.", "parasitemia cleared after 48 hours"])
    ok &= check("n_moved_by_checker = 1; invalid phase recorded and treated as presentation",
                fin["n_moved_by_checker"] == 1 and any(r["phase"] == "invalid:bogus" for r in fin["routing"]))
    ok &= check("negated list kept as one item; negative RDT and exposure clue stay in structured_fields",
                sf["past_medical_history"] == ["No history of diabetes mellitus, hypertension, or tuberculosis."]
                and "malaria rapid diagnostic test negative" in sf["lab_findings"]
                and sf["exposures_risk_factors"] == ["travel to a malaria-endemic area of Ghana"])
    ok &= check("no leakage left in the final structured_fields",
                not [h for h in s3.leakage_hits("T1", sf, pats_by_group["Malaria"]) if h["hit_class"] == "leakage"])
    n_in = sum(len(v) for k, v in rec["structured_fields"].items() if isinstance(v, list))
    ok &= check("every item routed exactly once", len(fin["routing"]) == n_in and
                sum(len(sf[f]) for f in s3.LIST_FIELDS) + len(fin["diagnostic_confirmation"])
                + len(fin["course_after_diagnosis"]) == n_in)
    rec2 = json.loads(json.dumps(rec))
    rec2["structured_fields"]["chief_complaint"] = "fever, later diagnosed as malaria"
    fin2, _ = s3.route_v3(rec2, pats_by_group["Malaria"])
    ok &= check("leak in chief_complaint (a string) is not moved and is detected",
                any(h["hit_class"] == "leakage" and h["field"] == "chief_complaint"
                    for h in s3.leakage_hits("T1", fin2["structured_fields"], pats_by_group["Malaria"])))
    return ok


# ------------------------------------------------------------------ D. schema
def part_d():
    print("\n== D. response schema -> Gemini schema (offline)")
    from google import genai
    from google.genai import _transformers as t
    d = t.t_schema(genai.Client(api_key="fake-offline")._api_client, s3.StructuredCaseV3).model_dump(exclude_none=True)
    sf = d["properties"]["structured_fields"]["properties"]
    ok = all(sf[f]["items"]["properties"]["phase"]["enum"] == s3.PHASES for f in s3.LIST_FIELDS)
    ok &= sf["demographics"]["type"] == "STRING" and "diagnostic_confirmation" not in d["properties"]
    return check("6 list fields of {text, phase enum}; demographics a string; no model-side "
                 "diagnostic_confirmation", ok)


# ------------------------------------------------------------------ E. end to end
def v3_answer(rec):
    """A structure_v3 answer from a pilot-v2 final record: structured items = presentation (so the
    v2 leaks must be moved by the checker), diagnostic_confirmation = confirms_final_dx, course = after_dx."""
    sf = rec["structured_fields"]
    hpi = [x for x in s3.SENTENCE_SPLIT.split(sf.get("history_of_present_illness") or "") if x.strip()]
    item = lambda t, p: {"text": t, "phase": p}  # noqa: E731
    out = {"demographics": sf["demographics"], "chief_complaint": sf["chief_complaint"],
           "history_of_present_illness": [item(x, "presentation") for x in hpi]
           + [item(x, "after_dx") for x in rec.get("course_after_diagnosis") or []]}
    for f in s3.LIST_FIELDS[1:]:
        out[f] = [item(x, "presentation") for x in sf.get(f) or []]
    out["lab_findings"] += [item(x, "confirms_final_dx") for x in rec.get("diagnostic_confirmation") or []]
    return {"case_id": rec["case_id"], "structured_fields": out}


class FakeModels:
    calls = 0
    answers = {}

    def generate_content(self, model, contents, config):
        FakeModels.calls += 1
        cid = re.search(r"### case_id: (\S+)", contents).group(1)
        assert "IMPORTANT (second attempt)" not in contents
        return SimpleNamespace(text=json.dumps(FakeModels.answers[cid]), usage_metadata=SimpleNamespace(
            prompt_token_count=1500, candidates_token_count=700, total_token_count=2200))


class FakeClient:
    def __init__(self, api_key=None):
        self.models = FakeModels()


def run_main(argv):
    sys.argv = ["x"] + argv
    try:
        s3.main()
        return None
    except SystemExit as e:
        return str(e.code)


def log_rows(n, days_ago=0):
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)
    return "".join(json.dumps({"time_utc": t.isoformat(), "attempts": 1, "status": "ok"}) + "\n" for _ in range(n))


def part_e(sample):
    print("\n== E. end to end, fake Gemini client")
    recs = {r["case_id"]: r for r in s2b.read_jsonl(PILOT_V2 / "structured_final.jsonl")}
    FakeModels.answers = {c: v3_answer(r) for c, r in recs.items()}
    n_items_in = {c: sum(len(v) for v in a["structured_fields"].values() if isinstance(v, list))
                  for c, a in FakeModels.answers.items()}
    tmp = Path(tempfile.mkdtemp(prefix="v3_test_"))
    cwd = os.getcwd()
    ok = True
    try:
        for rel in ["data/processed/step3/pilot/sample.csv"]:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, tmp / rel)
        os.chdir(tmp)
        Path("data/processed/step2/v2").mkdir(parents=True, exist_ok=True)
        Path("data/processed/step2/v2/rate_limits.json").write_text(json.dumps({"rpm": 1000, "rpd": 500}))
        os.environ["GEMINI_API_KEY"] = "fake-key-for-test"
        s2b.genai.Client = FakeClient
        base = ["--prompt_version", "structure_v3", "--provider", "gemini", "--cases", CASES,
                "--lookup", str(LOOKUP_FULL), "--sleep", "0"]
        # dry run: freeze + same text as the repository's frozen prompt
        r = run_main(base + ["--dry_run"])
        frozen_repo = ROOT / "data/processed/step3/prompt_structure_v3.txt"
        ok &= check("dry run ok; frozen prompt identical to the repository's prompt_structure_v3.txt (+ sha256)",
                    r is None and frozen_repo.exists() and Path("data/processed/step3/prompt_structure_v3.txt")
                    .read_text(encoding="utf-8") == frozen_repo.read_text(encoding="utf-8")
                    and Path("data/processed/step3/prompt_structure_v3.sha256").read_text() ==
                    (ROOT / "data/processed/step3/prompt_structure_v3.sha256").read_text())
        # full fake run
        FakeModels.calls = 0
        r = run_main(base)
        out = Path("data/processed/step3/pilot_v3")
        fin = {x["case_id"]: x for x in s2b.read_jsonl(out / "structured_final.jsonl")}
        reqs = s2b.read_jsonl(out / "requests_log.jsonl")
        ok &= check("30 calls, 30 attempts logged (with tokens), no rerun file", r is None and FakeModels.calls == 30
                    and sum(x["attempts"] for x in reqs) == 30 and all(x.get("total_tokens") == 2200 for x in reqs)
                    and not (out / "structured_rerun.jsonl").exists(), f"calls {FakeModels.calls}")
        ok &= check("30 final records with routing, flags and prompt sha",
                    len(fin) == 30 and all("routing" in x and "leak_unresolved" in x and "n_moved_by_checker" in x
                                           and x["prompt_version"] == "structure_v3" for x in fin.values()))
        ok &= check("nothing lost: every answered item routed exactly once",
                    all(len(x["routing"]) == n_items_in[c] for c, x in fin.items()))
        lookup = pd.read_csv(LOOKUP_FULL)
        pats = {r["case_id"]: s3.leak_terms(r, lookup) for r in sample.to_dict("records")}
        leftover = [(c, h["field"]) for c, x in fin.items()
                    for h in s3.leakage_hits(c, x["structured_fields"], pats[c]) if h["hit_class"] == "leakage"]
        ok &= check("leakage left only in demographics / chief_complaint (strings), and those cases are "
                    "leak_unresolved", all(f in ("demographics", "chief_complaint") for _, f in leftover)
                    and {c for c, _ in leftover} == {c for c, x in fin.items() if x["leak_unresolved"]},
                    str(leftover))
        moved = sum(x["n_moved_by_checker"] for x in fin.values())
        ok &= check("checker moves counted (pilot-v2 leaks tagged presentation must be moved)", moved > 0)
        summ = (out / "run_summary.md").read_text(encoding="utf-8")
        ok &= check("run_summary.md reports moved_by_checker and phase tags",
                    "moved_by_checker" in summ and "Phase tags" in summ)
        print("   " + "\n   ".join(l for l in summ.splitlines() if l.startswith(("- Phase", "- Routing", "- **moved",
                                                                                "- Empty", "- Case flags",
                                                                                "- Leakage"))))
        # budget 40 across days: 35 attempts used yesterday -> 5 calls
        FakeModels.calls = 0
        b = Path("data/processed/step3/pilot_v3_budget")
        b.mkdir(parents=True)
        (b / "requests_log.jsonl").write_text(log_rows(35, days_ago=1))
        run_main(base + ["--out_dir", str(b)])
        ok &= check("budget 40 with 35 used earlier: exactly 5 calls, then stop", FakeModels.calls == 5,
                    f"calls {FakeModels.calls}")
        # project-wide ceiling: 478 attempts today in a step-2b sub-shard log -> 2 calls
        FakeModels.calls = 0
        now = sum(x.get("attempts", 1) for x in s2b.today_rows(s2b.all_request_rows(s2b.PROJECT_LOG_GLOBS)))
        Path("data/processed/step2/v2/requests_log_shard3_sub0.jsonl").write_text(log_rows(478 - now))
        run_main(base + ["--out_dir", "data/processed/step3/pilot_v3_ceiling"])
        ok &= check("project-wide ceiling: other logs at 478 today -> 2 calls, then stop", FakeModels.calls == 2,
                    f"calls {FakeModels.calls}")
    finally:
        os.chdir(cwd)
        for h in list(logging.getLogger().handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                logging.getLogger().removeHandler(h)
        shutil.rmtree(tmp, ignore_errors=True)
    return ok


# ------------------------------------------------------------------ F. checker v5 on pilot_v3
V5_EXPECTED = {("PMC10294669_01", 13): "structured_fields",        # TB pleurisy 30 years ago
               ("PMC7490107_01", 13): "structured_fields",         # previous uncomplicated malarial infections
               ("PMC3965942_01", 0): "structured_fields",          # malaria in August of 2010
               ("PMC9651031_01", 5): "diagnostic_confirmation"}    # brucellosis cannot be ruled out


def part_f():
    print("\n== F. checker v5 re-routes pilot_v3 (stored final = checker v4): exactly the 4 judged items change")
    if not (PILOT_V3 / "structured_final.jsonl").exists():
        return check("pilot_v3 files present", False, str(PILOT_V3))
    lookup = pd.read_csv(LOOKUP_FULL)
    sample = pd.read_csv(PILOT_V3 / "sample.csv")
    pats = {r["case_id"]: s3.leak_terms(r, lookup) for r in sample.to_dict("records")}
    old = {r["case_id"]: r for r in s2b.read_jsonl(PILOT_V3 / "structured_final.jsonl")}
    changed, unresolved = {}, 0
    for r in s2b.read_jsonl(PILOT_V3 / "structured_pass1.jsonl"):
        c = r["case_id"]
        fin, _ = s3.route_v3(r, pats[c])
        unresolved += any(h["hit_class"] == "leakage" for h in s3.leakage_hits(c, fin["structured_fields"], pats[c]))
        for i, (a, b) in enumerate(zip(old[c]["routing"], fin["routing"])):
            if a["routed_to"] != b["routed_to"]:
                changed[(c, i)] = b["routed_to"]
    ok = check("exactly 4 items re-routed, as simulated", changed == V5_EXPECTED, str(changed))
    ok &= check("no unresolved leakage in the 30 final records", unresolved == 0, str(unresolved))
    return ok


def main():
    logging.basicConfig(level=logging.WARNING)
    sample = pd.read_csv(SAMPLE)
    lookup = pd.read_csv(LOOKUP_FULL)
    first = sample.drop_duplicates("canonical_group")
    pats_by_group = {r["canonical_group"]: s3.leak_terms(r, lookup) for r in first.to_dict("records")}
    part_a(pats_by_group)
    part_b(sample)
    part_c(pats_by_group)
    part_d()
    part_e(sample)
    part_f()
    print(f"\n{RESULTS['pass']} passed, {RESULTS['fail']} failed")
    print("ALL PASS" if not RESULTS["fail"] else "SOME FAILED")
    sys.exit(0 if not RESULTS["fail"] else 1)


if __name__ == "__main__":
    main()
