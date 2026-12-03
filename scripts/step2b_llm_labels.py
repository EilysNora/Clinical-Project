"""
STEP 2B (v2) - Case label extraction & normalisation with an LLM (course
pipeline, box 3: "case label extraction & normalization (LLM)").

For every case, Gemini returns a strict JSON record (schema: CaseLabel below).

v2 changes (after the v1 pilot: yes 92.1 %, no-rejection 91.3 %):
  - input window: the FULL case_text up to 12,000 characters; longer texts are
    sent as first 3,000 + last 9,000 characters (v1 sent 500 + 1,500 and
    missed 5 diagnoses stated in the middle of the text);
  - 5 cases per request (longer inputs);
  - schema: + is_human_patient, + primary_infection_specific, + disease_group,
    + infection_role; - icd10 (codes were unreliable, not used for grouping);
    - disease_normalized (superseded by primary_infection_specific /
    disease_group);
  - client-side rate limiter (requests per minute / per day), limits learnt
    from 429 responses and stored in <out_dir>/rate_limits.json;
  - progress line every 100 requests with an estimate of the days left.
v1 outputs are kept in data/processed/step2/pilot/ (v1 code: git history).

Run settings added on 2026-11-26 (prompt text unchanged, still prompt_v2.txt):
  - --batch-size N (default 5); batch_size is written to every output line;
  - 5xx errors: wait 60 s, then 120 s, at most 3 retries per batch, then the
    batch goes to labels_errors.jsonl and is retried on the next run;
  - every attempt (failures included) counts toward the daily budget, which is
    rpd - 20 (= 480 for rpd 500), counted over all runs that share the key;
    rpm / rpd are read from rate_limits.json unless --rpm / --rpd are given;
  - remaining cases are ordered by the number of tropical pathogen / disease
    keywords (TROPICAL_TERMS), highest first;
  - a daily summary is printed at the end of each run.
  - --daily-budget N caps the labelling attempts per quota day (default
    rpd - 20); a project-wide ceiling of rpd - 20 attempts/day also counts the
    step-3 logs (data/processed/step3/**/requests_log.jsonl), so labelling +
    step 3 together never exceed it (e.g. --daily-budget 420 + step 3's 60).

Resumability:
  - every parsed record is appended to <out_dir>/labels_raw.jsonl immediately;
  - on restart, case_ids already in labels_raw.jsonl are skipped (failed cases
    are therefore retried automatically by re-running);
  - failures (API errors, invalid JSON, case_ids missing from the answer) are
    appended to <out_dir>/labels_errors.jsonl;
  - one line per request batch (attempts, latency, tokens, status) goes to
    <out_dir>/requests_log.jsonl; it is also used to count today's requests.
  - when the daily quota is reached the script saves progress and exits
    cleanly; re-run it the next day (quota resets at midnight Pacific time).

Sharding (2026-11-29; teammates label with their OWN Google account / API key):
  - the cases already in labels_raw.jsonl were frozen once (--freeze-shards 5) into
    data/processed/step2/v2/shards/done_snapshot.txt + shard_config.json; shards are
    computed only over the cases NOT in that snapshot: shard = sha1(case_id) % N, so
    every machine with the same snapshot gets the same, stable assignment;
  - shard 0 (owner) writes labels_raw.jsonl / requests_log.jsonl as before; shard i > 0
    writes labels_raw_shard{i}.jsonl, labels_errors_shard{i}.jsonl,
    requests_log_shard{i}.jsonl and run_shard{i}.log (the shard logs do not match
    QUOTA_LOG_GLOB, so they never count against the owner's per-job labelling budget;
    since 2026-12-03 they DO count against the project-wide ceiling on the machine where
    they are, see "Quota on one machine" below);
  - enforced: prompt v2 sha256 (EXPECTED_PROMPT_SHA256), model, batch size 5, N and the
    input case list from shard_config.json; default daily budget 480 attempts per person;
  - once the snapshot exists, a full run without --shard-index / --num-shards is refused
    (it would label the teammates' cases too);
  - scripts/merge_shards.py checks the shard files and appends them to labels_raw.jsonl.

Sub-shards (2026-12-03; a shard whose owner cannot run it is split among helpers):
  - merge the shard's partial file first (merge_shards.py), then freeze once (no API):
      python scripts/step2b_llm_labels.py --shard-index 3 --num-shards 5 --freeze-subs 3
    -> shards/shard3_subs.json: the shard's cases NOT yet labelled (not in labels_raw.jsonl
    nor in labels_raw_shard3.jsonl), split by sub = sha1("sub:" + case_id) % M;
  - helper j runs --shard-index 3 --num-shards 5 --sub-index j --num-subs 3 and writes
    labels_raw_shard3_sub{j}.jsonl, labels_errors_shard3_sub{j}.jsonl,
    requests_log_shard3_sub{j}.jsonl, run_shard3_sub{j}.log; same prompt / model / batch
    enforcement, 480 attempts/day on the helper's own key;
  - once shard{i}_subs.json exists, --shard-index i without --sub-index is refused.

Quota on one machine (2026-12-03): every Gemini run (step 2b any shard / sub-shard, step 3)
counts ALL of today's request logs on this machine, data/processed/step2/**/requests_log*.jsonl
and data/processed/step3/**/requests_log*.jsonl (PROJECT_LOG_GLOBS), against the shared
ceiling rpd - 20 (480). Reason: on 2026-12-03 a sub-shard run on the owner's key spent 346
attempts in requests_log_shard3_sub0.jsonl, and a later shard-0 run saw "0 attempts today".
A log copied from another person's key is therefore counted too (conservative). The per-job
budget (--daily-budget) still counts only the job's own log(s).

Modes:
  full run : python scripts/step2b_llm_labels.py --shard-index 0 --num-shards 5   -> data/processed/step2/v2/
  teammate : python scripts/step2b_llm_labels.py --shard-index <i> --num-shards 5 -> labels_raw_shard<i>.jsonl
  helper   : python scripts/step2b_llm_labels.py --shard-index 3 --num-shards 5 --sub-index <j> --num-subs 3
             -> labels_raw_shard3_sub<j>.jsonl (needs shards/shard3_subs.json)
  pilot    : python scripts/step2b_llm_labels.py --pilot    -> data/processed/step2/v2/pilot/
  freeze   : python scripts/step2b_llm_labels.py --freeze-shards 5   (once, no API)

The API key is read from .env (GEMINI_API_KEY) and is never printed or logged.
"""

import argparse
import datetime as dt
import glob
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

# =============================================================================
# CONFIG  (edit here)
# =============================================================================
# Free-tier model. Checked on 2026-11-26 with client.models.list() and the
# Gemini API pricing page: gemini-3.5-flash-lite is "Free of charge" and not
# deprecated (gemini-2.5-flash is deprecated and is being re-routed).
MODEL_LABEL = "gemini-3.5-flash-lite"
PROMPT_VERSION = "v2"
TEMPERATURE = 0.0              # deterministic extraction
BATCH_SIZE = 5                 # cases per request
SLEEP_BETWEEN_REQUESTS = 2.0   # seconds, in addition to the rate limiter

# Free-tier limits. The API does not report limits on successful calls; they
# are visible in AI Studio (Settings -> Rate limits) and in 429 error details.
# Defaults are conservative; values parsed from a 429 response are saved in
# <out_dir>/rate_limits.json and override these on the next start.
# --rpm / --rpd on the command line override both.
DEFAULT_RPM = 10
DEFAULT_RPD = None             # None = unknown until the API reports it (429)
SAFETY_MARGIN = 0.9            # per-minute: use at most 90 % of the known limit
DAILY_RESERVE = 20             # per-day: project-wide ceiling rpd - 20 attempts (500 -> 480)
DAILY_BUDGET = None            # labelling attempts per day; None = rpd - DAILY_RESERVE.
                               # --daily-budget overrides (e.g. 420 on days when step 3 runs)
QUOTA_TZ = ZoneInfo("America/Los_Angeles")   # daily quota resets at midnight PT
# All runs on this machine are assumed to use the same API key. The owner's labelling
# budget counts the labelling logs (full run + pilots, QUOTA_LOG_GLOB); the project-wide
# ceiling (rpd - reserve) counts EVERY Gemini request log on this machine (PROJECT_LOG_GLOBS:
# step 2b owner / shard / sub-shard logs and step 3 logs; Mistral's mistral_requests_log.jsonl
# does not match). The learnt limits are shared in one file.
QUOTA_LOG_GLOB = "data/processed/step2/v2/**/requests_log.jsonl"
PROJECT_LOG_GLOBS = ["data/processed/step2/**/requests_log*.jsonl",
                     "data/processed/step3/**/requests_log*.jsonl"]
SHARED_LIMITS_PATH = Path("data/processed/step2/v2/rate_limits.json")

# 5xx (e.g. 503 "high demand"): wait 60 s, then 120 s; at most 3 retries per
# batch, then the batch is logged to labels_errors.jsonl and skipped (it is
# retried automatically on the next run).
SERVER_BACKOFF = [60.0, 120.0, 120.0]
RATE_RETRIES = 6               # per-minute 429: retries with the server-suggested delay
BACKOFF_BASE = 5.0             # seconds; per-minute 429 without a suggested delay
BACKOFF_MAX = 300.0
MAX_CHARS = 12000              # texts up to this length are sent in full
HEAD_CHARS = 3000              # longer texts: first 3,000 ...
TAIL_CHARS = 9000              # ... + last 9,000 characters
EVIDENCE_MAX_WORDS = 25
PROGRESS_EVERY = 100           # requests

REVIEW_GLOB = "data/processed/review/*.csv"

# Run order: cases with more tropical pathogen / disease keywords are labelled
# first (priority = number of matches in title + case_text; ties keep the
# input order). This only changes the ORDER, not which cases are labelled.
TROPICAL_TERMS = [
    r"plasmodi\w*", r"malaria\w*", r"dengue", r"chikungunya", r"zika", r"leishmania\w*",
    r"trypanosom\w*", r"schistosom\w*", r"strongyloid\w*", r"entamoeba", r"burkholderia",
    r"melioidosis", r"leptospir\w*", r"orientia", r"scrub typhus", r"rickettsi\w*",
    r"talaromyc\w*", r"brucell\w*", r"salmonella (?:enterica )?(?:serovar )?typhi",
    r"typhoid", r"mycobacterium tuberculosis", r"leprosy", r"filaria\w*", r"wuchereria",
    r"onchocerc\w*", r"echinococc\w*", r"taenia\w*", r"cysticerc\w*", r"toxocar\w*",
    r"rabies", r"japanese encephalitis", r"yellow fever", r"chagas", r"histoplasm\w*",
    r"paracoccidioid\w*", r"sporotrich\w*", r"mycetoma", r"chromoblastomycosis", r"buruli",
    r"yaws", r"trachoma", r"cholera\w*", r"vibrio", r"shigell\w*", r"hepatitis e",
    r"lassa", r"ebola", r"crimean-congo", r"hantavir\w*",
]
TROPICAL_RE = re.compile(r"(?<!\w)(?:" + "|".join(TROPICAL_TERMS) + r")(?!\w)", re.IGNORECASE)
FROZEN_PROMPT_PATH = Path(f"data/processed/step2/{PROMPT_VERSION}/prompt_{PROMPT_VERSION}.txt")
# sha256 of the frozen prompt v2 text (records carry its first 16 hex digits)
EXPECTED_PROMPT_SHA256 = "814c69cf8dda5df4621c71bcfeb312446aa5a921d90c5f8bcd96cd247131a441"
SHARD_DIR = Path("data/processed/step2/v2/shards")
SNAPSHOT_PATH = SHARD_DIR / "done_snapshot.txt"
SHARD_CONFIG_PATH = SHARD_DIR / "shard_config.json"
SHARD_DAILY_BUDGET = 480       # default attempts per quota day for every shard / sub-shard (each person's own key)

log = logging.getLogger("step2b")


# =============================================================================
# OUTPUT SCHEMA (sent to Gemini as response_schema -> strict JSON)
# =============================================================================
class CaseLabel(BaseModel):
    case_id: str
    is_human_patient: bool = Field(description="False for animal / veterinary cases.")
    is_single_patient_case: bool = Field(description="True if the text reports one individual patient.")
    multi_patient: bool = Field(description="True if the text describes several patients (case series, aggregate data).")
    final_diagnosis: Optional[str] = Field(
        description="Main diagnosis as stated by the authors (may be a complication or a non-infectious disease); null if not stated.")
    primary_infection_specific: Optional[str] = Field(
        description="Infectious disease confirmed or clinically diagnosed in THIS patient that causes or contributes to the presentation, "
                    "as a disease name (not an organ manifestation). Null if none, or only history / prophylaxis / vaccination / differential / ruled out.")
    disease_group: Optional[str] = Field(
        description="Parent disease of primary_infection_specific, organism level, one singular title-case name per disease (e.g. 'Leishmaniasis').")
    infection_role: Optional[Literal["main", "cause_of_complication", "coinfection", "incidental"]] = Field(
        description="Role of primary_infection_specific in the case; null if primary_infection_specific is null.")
    pathogen: Optional[str] = Field(description="Causative organism if stated, else null.")
    is_infectious: bool = Field(description="True if primary_infection_specific is not null.")
    is_tropical_or_neglected: bool = Field(description="True if the infection is a tropical or neglected tropical disease.")
    diagnosis_confirmed: Literal["lab_confirmed", "clinical", "suspected", "ruled_out"]
    other_diagnoses: List[str] = Field(description="Co-infections and other relevant diagnoses (e.g. the main non-infectious diagnosis).")
    evidence: str = Field(description="One short quote (<= 25 words) copied verbatim from the text.")


SYSTEM_PROMPT = f"""You are a clinical information extraction assistant.
You receive several clinical case reports, each with a case_id. For EACH case
return one JSON object following the schema; return a JSON list with exactly
one object per case_id, using the case_id given.

General rules
1. Answer ONLY from the text provided. Do not use outside knowledge to invent a diagnosis.
2. A disease mentioned only as past history, prophylaxis, vaccination, exposure,
   differential diagnosis, a negative test, or something that was ruled out is
   NOT a diagnosis of this patient.
3. is_human_patient = false for animal / veterinary cases.
   is_single_patient_case = true only if the text reports one individual patient;
   multi_patient = true if it describes several patients or aggregate data.

Diagnosis fields
4. final_diagnosis: the main diagnosis as stated by the authors. It may be a
   complication (e.g. "Guillain-Barre syndrome") or a non-infectious disease
   (e.g. "Pancreatic leiomyosarcoma"). null if the text states no diagnosis.
5. primary_infection_specific: the infectious disease that is confirmed or
   clinically diagnosed in THIS patient and causes or contributes to the
   presentation. Give a DISEASE name, not an organ manifestation or syndrome:
     "Neuro-chikungunya"                              -> "Chikungunya"
     "Reverse takotsubo with severe dengue"           -> "Severe dengue"
     "Suppurative parotitis due to B. pseudomallei"   -> "Melioidosis"
     "Septic arthritis due to S. Typhi"               -> "Typhoid fever (focal Salmonella Typhi infection)"
     "GBS with ZIKV RNA in urine"                     -> "Zika virus infection"
   null if no infection is diagnosed, or the infection is only history,
   prophylaxis/vaccination, differential or ruled out.
6. disease_group: the parent disease of primary_infection_specific, at the
   organism level, ONE singular title-case name per disease, always the same
   string for the same disease:
     "Visceral leishmaniasis"              -> "Leishmaniasis"
     "Cryptococcal meningitis"             -> "Cryptococcosis"
     "Tuberculous meningitis"              -> "Tuberculosis"
     "Amoebic liver abscess"               -> "Amoebiasis"
     "Primary amoebic meningoencephalitis" -> "Naegleria infection (PAM)"
     "Dengue hemorrhagic fever"            -> "Dengue"
   null if primary_infection_specific is null.
7. infection_role (null if primary_infection_specific is null):
     main                  - the infection is the main reason the case was reported;
     cause_of_complication - the infection causes the reported complication/syndrome;
     coinfection           - two or more infections are reported together;
     incidental            - the infection is real but unrelated to why the case was
                             reported (e.g. dead schistosome eggs found in a pancreatic sarcoma).
8. other_diagnoses: co-infections and other relevant diagnoses (e.g. the main
   non-infectious diagnosis when the infection is incidental).
9. diagnosis_confirmed (for primary_infection_specific, or for final_diagnosis
   if there is no infection): lab_confirmed (culture/PCR/serology/histology/smear),
   clinical (diagnosed clinically without lab confirmation), suspected
   (probable, not confirmed), ruled_out (the main suspected disease was excluded).
10. evidence: ONE short verbatim quote (at most {EVIDENCE_MAX_WORDS} words) copied
    exactly from the text that supports the diagnosis.
11. Very long reports are shortened: beginning and end separated by "[...]".
"""


# -----------------------------------------------------------------------------
# Input preparation
# -----------------------------------------------------------------------------
def excerpt(text: str) -> str:
    """Whole text up to MAX_CHARS, else first HEAD_CHARS + last TAIL_CHARS."""
    if len(text) <= MAX_CHARS:
        return text
    return text[:HEAD_CHARS] + "\n[...]\n" + text[-TAIL_CHARS:]


def build_prompt(batch: pd.DataFrame) -> str:
    parts = []
    for r in batch.itertuples(index=False):
        parts.append(f"### case_id: {r.case_id}\nTitle: {r.title}\nText:\n{excerpt(r.case_text)}")
    return "\n\n".join(parts)


def load_pilot_cases(data_dir: Path) -> pd.DataFrame:
    """Manually reviewed cases (deduplicated by case_id) with their full text."""
    files = sorted(glob.glob(REVIEW_GLOB))
    ids = pd.concat([pd.read_csv(f, usecols=["case_id"]) for f in files])["case_id"].unique()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import step1_filter_multicare_v3_1 as step1  # same case loader as step 1
    cases = step1.load_cases(data_dir)
    cases = cases[cases["case_id"].isin(ids)]
    log.info("Pilot: %d unique reviewed case_ids from %d files, %d found in data",
             len(ids), len(files), len(cases))
    return cases[["case_id", "article_id", "title", "case_text"]]


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, record: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -----------------------------------------------------------------------------
# Rate limiting
# -----------------------------------------------------------------------------
class DailyQuotaExceeded(Exception):
    pass


def quota_day(ts: dt.datetime) -> str:
    return ts.astimezone(QUOTA_TZ).strftime("%Y-%m-%d")


def all_request_rows(globs=(QUOTA_LOG_GLOB,)) -> list:
    """Request-log rows of the labelling runs (default) or of every job that
    shares the API key (globs=PROJECT_LOG_GLOBS). A file matched by several globs is
    read once."""
    paths = sorted({Path(p).resolve() for g in globs for p in glob.glob(g, recursive=True)})
    return [r for p in paths for r in read_jsonl(p)]


def make_limiter(rpm, rpd, own_rows, budget=None) -> "RateLimiter":
    """The limiter every Gemini job uses: `own_rows` (the job's own log) count against
    `budget`; ALL request logs on this machine (PROJECT_LOG_GLOBS) count against the
    project-wide ceiling rpd - DAILY_RESERVE."""
    return RateLimiter(rpm, rpd, own_rows, SHARED_LIMITS_PATH, budget=budget,
                       project_rows=all_request_rows(PROJECT_LOG_GLOBS))


def today_rows(rows: list) -> list:
    today = quota_day(dt.datetime.now(dt.timezone.utc))
    return [r for r in rows if "time_utc" in r
            and quota_day(dt.datetime.fromisoformat(r["time_utc"])) == today]


def failed_attempts(r: dict) -> int:
    """Attempts of a request-log row that did not return an answer."""
    a = r.get("attempts", 1)
    return a - 1 if r.get("status") == "ok" else a


class RateLimiter:
    """Keeps requests under RPM and RPD. Every API attempt (including retries)
    counts, because the API counts attempts. Today's count is restored from
    requests_log.jsonl so that restarts on the same day are accounted for."""

    def __init__(self, rpm, rpd, req_log_rows, limits_path: Path, budget=None, project_rows=None):
        """req_log_rows: this job's own logs (counted against `budget` per day);
        project_rows: all jobs on the key (counted against rpd - DAILY_RESERVE)."""
        self.limits_path = limits_path
        self.rpm, self.rpd = rpm, rpd
        self.budget_override = budget
        self.recent = deque()                         # timestamps of the last minute
        self.today = quota_day(dt.datetime.now(dt.timezone.utc))
        self.count_today = sum(r.get("attempts", 1) for r in today_rows(req_log_rows))
        self.project_today = sum(r.get("attempts", 1) for r in today_rows(
            req_log_rows if project_rows is None else project_rows))

    def project_ceiling(self):
        """Attempts per quota day for all jobs on the key (rpd - DAILY_RESERVE)."""
        return None if self.rpd is None else max(1, int(self.rpd) - DAILY_RESERVE)

    def daily_budget(self):
        """This job's attempts per quota day: --daily-budget, else the project ceiling."""
        ceiling = self.project_ceiling()
        if self.budget_override is None:
            return ceiling
        return self.budget_override if ceiling is None else min(self.budget_override, ceiling)

    def wait(self):
        now_utc = dt.datetime.now(dt.timezone.utc)
        if quota_day(now_utc) != self.today:          # new quota day (midnight PT)
            self.today, self.count_today, self.project_today = quota_day(now_utc), 0, 0
        budget, ceiling = self.daily_budget(), self.project_ceiling()
        if budget is not None and self.count_today >= budget:
            raise DailyQuotaExceeded(f"client-side budget reached: {self.count_today}/{budget} attempts today")
        if ceiling is not None and self.project_today >= ceiling:
            raise DailyQuotaExceeded(f"project-wide ceiling reached: {self.project_today}/{ceiling} attempts today "
                                     f"(all jobs; rpd {self.rpd} - reserve {DAILY_RESERVE})")
        rpm = None if self.rpm is None else max(1, int(self.rpm * SAFETY_MARGIN))
        while rpm is not None:
            t = time.time()
            while self.recent and t - self.recent[0] > 60:
                self.recent.popleft()
            if len(self.recent) < rpm:
                break
            time.sleep(60 - (t - self.recent[0]) + 0.5)
        self.recent.append(time.time())
        self.count_today += 1
        self.project_today += 1

    def learn_from_error(self, err: Exception):
        """Parse quota id / value from a 429 error and remember the limit."""
        text = json.dumps(getattr(err, "details", None) or {}, default=str) + " " + str(err)
        changed = False
        for qid, val in re.findall(r'quotaId"?\s*[:=]\s*"?([\w-]+)"?.{0,200}?quotaValue"?\s*[:=]\s*"?(\d+)', text, re.S):
            if "PerDay" in qid:
                self.rpd, changed = int(val), True
            elif "PerMinute" in qid and "Token" not in qid:
                self.rpm, changed = int(val), True
        if changed:
            self.limits_path.write_text(json.dumps({"model": MODEL_LABEL, "rpm": self.rpm, "rpd": self.rpd,
                                                    "learnt_at": dt.datetime.now().isoformat()}, indent=2))
            log.info("Rate limits from API: rpm=%s rpd=%s (saved to %s)", self.rpm, self.rpd, self.limits_path)


def _retry_delay(err: Exception, attempt: int) -> float:
    """Server-suggested delay (RetryInfo) if present, else exponential backoff."""
    text = json.dumps(getattr(err, "details", None) or {}, default=str) + " " + str(err)
    m = re.search(r"retryDelay\"?\s*[:=]\s*\"?(\d+(?:\.\d+)?)s", text) or \
        re.search(r"retry in (\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 1.0
    return min(BACKOFF_MAX, BACKOFF_BASE * 2 ** attempt) + random.uniform(0, 1)


def load_frozen_prompt(path: Path) -> str:
    """The prompt used for labelling is frozen in a text file. First call: the
    file is written from SYSTEM_PROMPT. Later calls: the file is read, and the
    run is refused if the code's prompt has been edited since (so that every
    case of the full run is labelled with exactly the same prompt)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SYSTEM_PROMPT, encoding="utf-8")
        log.info("Froze prompt %s in %s", PROMPT_VERSION, path)
    frozen = path.read_text(encoding="utf-8")
    if frozen != SYSTEM_PROMPT:
        sys.exit(f"SYSTEM_PROMPT in the code differs from the frozen {path}. "
                 f"Create a new PROMPT_VERSION instead of editing {PROMPT_VERSION}.")
    return frozen


def call_model(client, limiter: RateLimiter, prompt: str, system_prompt: str, response_schema=None):
    """Returns (response, attempts). Every attempt passes limiter.wait() and so
    counts toward the daily budget. On failure the raised exception carries
    .attempts. Raises DailyQuotaExceeded on a per-day 429 or when the client-side
    budget is used up."""
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=TEMPERATURE,
        response_mime_type="application/json",
        response_schema=response_schema or list[CaseLabel],   # step 3 passes its own schema
    )
    attempts = n_5xx = n_429 = 0
    while True:
        try:
            limiter.wait()
        except DailyQuotaExceeded as e:
            e.attempts = attempts
            raise
        attempts += 1
        try:
            return client.models.generate_content(model=MODEL_LABEL, contents=prompt, config=config), attempts
        except genai_errors.APIError as e:
            e.attempts = attempts
            code = getattr(e, "code", None)
            if code == 429:
                limiter.learn_from_error(e)
                text = json.dumps(getattr(e, "details", None) or {}, default=str) + str(e)
                if re.search(r"PerDay|per day|daily", text, re.IGNORECASE):
                    q = DailyQuotaExceeded(f"API per-day quota (rpd={limiter.rpd})")
                    q.attempts = attempts
                    raise q
                if n_429 < RATE_RETRIES:
                    delay = _retry_delay(e, n_429)
                    n_429 += 1
                    log.debug("API 429 (attempt %d), sleeping %.0fs", attempts, delay)
                    time.sleep(delay)
                    continue
            elif code in (500, 502, 503, 504) and n_5xx < len(SERVER_BACKOFF):
                delay = SERVER_BACKOFF[n_5xx]
                n_5xx += 1
                # debug level: retries are counted in the progress line instead
                log.debug("API error %s (attempt %d), sleeping %.0fs", code, attempts, delay)
                time.sleep(delay)
                continue
            raise


# -----------------------------------------------------------------------------
# Post-processing of one record
# -----------------------------------------------------------------------------
def normalise_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


PROMPT_SHA = None   # set in main() from the frozen prompt file


def finalise(rec: dict, source_text: str, batch_size: int, priority: int) -> dict:
    ev = rec.get("evidence") or ""
    rec["evidence_n_words"] = len(ev.split())
    # quote check: is the evidence really copied from the title / text?
    rec["evidence_in_text"] = bool(ev) and normalise_ws(ev).strip(' ."\'') in normalise_ws(source_text)
    rec["tropical_priority"] = priority
    rec["model"] = MODEL_LABEL
    rec["prompt_version"] = PROMPT_VERSION
    rec["prompt_sha256"] = PROMPT_SHA
    rec["batch_size"] = batch_size
    rec["labelled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return rec


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Sharding
# -----------------------------------------------------------------------------
def shard_of(case_id: str, num_shards: int) -> int:
    return int(hashlib.sha1(case_id.encode("utf-8")).hexdigest(), 16) % num_shards


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def load_shard_config() -> tuple:
    """(config dict, snapshot set). Exits if the files are missing or do not match."""
    if not SNAPSHOT_PATH.exists() or not SHARD_CONFIG_PATH.exists():
        sys.exit(f"sharding files missing: {SNAPSHOT_PATH} and {SHARD_CONFIG_PATH} "
                 "(the owner sends them; see TEAMMATE_SETUP.md)")
    cfg = json.loads(SHARD_CONFIG_PATH.read_text(encoding="utf-8"))
    snap = {l.strip() for l in SNAPSHOT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()}
    if ids_sha256(snap) != cfg["snapshot_sha256"]:
        sys.exit(f"{SNAPSHOT_PATH} does not match shard_config.json (snapshot_sha256); ask the owner for both files")
    return cfg, snap


def sub_of(case_id: str, num_subs: int) -> int:
    """Second stable hash, independent of shard_of."""
    return int(hashlib.sha1(("sub:" + case_id).encode("utf-8")).hexdigest(), 16) % num_subs


def subs_path(shard_index: int) -> Path:
    return SHARD_DIR / f"shard{shard_index}_subs.json"


def load_subs(shard_index: int, cfg: dict):
    """Sub-shard file of a shard, or None. Exits if it does not match shard_config / itself."""
    p = subs_path(shard_index)
    if not p.exists():
        return None
    subs = json.loads(p.read_text(encoding="utf-8"))
    if (subs.get("shard_index"), subs.get("num_shards"), subs.get("shard_snapshot_sha256")) != (
            shard_index, cfg["num_shards"], cfg["snapshot_sha256"][:16]):
        sys.exit(f"{p} does not belong to shard {shard_index} of this shard_config.json; ask the owner")
    m = subs["num_subs"]
    ids = [c for j in range(m) for c in subs["cases"][str(j)]]
    if ids_sha256(ids) != subs["cases_sha256"] or len(ids) != len(set(ids)) or any(
            sub_of(c, m) != j for j in range(m) for c in subs["cases"][str(j)]):
        sys.exit(f"{p} is corrupted (case list / hash / sub assignment); ask the owner for the file")
    return subs


def freeze_subs(shard_index: int, num_subs: int, cfg: dict, snapshot: set, out_dir: Path, input_path: str):
    """Once per shard, no API: freeze the shard's still-unlabelled cases into sub-shards."""
    p = subs_path(shard_index)
    if p.exists():
        sys.exit(f"{p} already exists; sub-shards are frozen once and never changed")
    if shard_index < 1 or num_subs < 2:
        sys.exit("--freeze-subs needs --shard-index >= 1 and M >= 2")
    cases = pd.read_parquet(input_path, columns=["case_id"])["case_id"]
    if ids_sha256(cases) != cfg["input_case_ids_sha256"]:
        sys.exit(f"{input_path} is not the input file of the shard configuration")
    assigned = {c for c in cases if c not in snapshot and shard_of(c, cfg["num_shards"]) == shard_index}
    merged = {r["case_id"] for r in read_jsonl(out_dir / "labels_raw.jsonl")}
    partial = {r["case_id"] for r in read_jsonl(out_dir / f"labels_raw_shard{shard_index}.jsonl")}
    if partial - merged:
        sys.exit(f"labels_raw_shard{shard_index}.jsonl has {len(partial - merged)} cases not merged yet; "
                 "run scripts/merge_shards.py first")
    todo = sorted(assigned - merged)
    groups = {str(j): [c for c in todo if sub_of(c, num_subs) == j] for j in range(num_subs)}
    subs = {"shard_index": shard_index, "num_shards": cfg["num_shards"],
            "shard_snapshot_sha256": cfg["snapshot_sha256"][:16], "num_subs": num_subs,
            "assignment": "sha1('sub:' + case_id) % num_subs over the shard's cases not in labels_raw.jsonl",
            "shard_assigned": len(assigned), "already_labelled": len(assigned & merged),
            "cases_sha256": ids_sha256(todo), "sub_sizes": {k: len(v) for k, v in groups.items()},
            "created_at": dt.datetime.now().isoformat(timespec="seconds"), "cases": groups}
    p.write_text(json.dumps(subs, indent=1) + "\n", encoding="utf-8")
    log.info("Froze shard %d: %d assigned, %d already labelled, %d left -> %d sub-shards %s (%s)",
             shard_index, len(assigned), len(assigned & merged), len(todo), num_subs, subs["sub_sizes"], p)


def freeze_shards(num_shards: int, raw_path: Path, input_path: str):
    """Once: freeze the done list and the shard configuration (no API call)."""
    if SNAPSHOT_PATH.exists() or SHARD_CONFIG_PATH.exists():
        sys.exit(f"{SNAPSHOT_PATH} already exists; the snapshot is frozen once and never changed")
    done = sorted({r["case_id"] for r in read_jsonl(raw_path)})
    cases = pd.read_parquet(input_path, columns=["case_id"])["case_id"]
    todo = sorted(set(cases) - set(done))
    per = pd.Series([shard_of(c, num_shards) for c in todo]).value_counts().sort_index()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text("\n".join(done) + "\n", encoding="utf-8", newline="\n")
    cfg = {"num_shards": num_shards, "assignment": "sha1(case_id) % num_shards over cases not in done_snapshot.txt",
           "snapshot_n": len(done), "snapshot_sha256": ids_sha256(done),
           "input_n": int(len(cases)), "input_case_ids_sha256": ids_sha256(cases),
           "prompt_version": PROMPT_VERSION, "prompt_sha256": EXPECTED_PROMPT_SHA256, "model": MODEL_LABEL,
           "batch_size": BATCH_SIZE, "shard_sizes": {str(k): int(v) for k, v in per.items()},
           "created_at": dt.datetime.now().isoformat(timespec="seconds")}
    SHARD_CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log.info("Froze %d done cases in %s; %d cases left, per shard %s", len(done), SNAPSHOT_PATH, len(todo),
             cfg["shard_sizes"])


def daily_summary(limiter: RateLimiter, n_total: int, n_done: int, batch_size: int, rows=None):
    """End-of-run summary for the current quota day (all runs sharing the key)."""
    rows = today_rows(all_request_rows() if rows is None else rows)
    attempts = sum(r.get("attempts", 1) for r in rows)
    failed = sum(failed_attempts(r) for r in rows)
    ok_cases = sum(r.get("n_cases", 0) for r in rows if r.get("status") == "ok")
    budget = limiter.daily_budget()
    remaining = n_total - n_done
    if budget and attempts and ok_cases:
        per_day = budget * ok_cases / attempts          # observed cases per attempt today
        basis = f"{ok_cases / attempts:.2f} cases/attempt observed today"
    elif budget:
        per_day = budget * batch_size
        basis = f"{batch_size} cases/attempt (no successful request today yet)"
    else:
        per_day, basis = None, "rpd unknown"
    days = f"{remaining / per_day:.1f}" if per_day else "unknown"
    log.info("=" * 78)
    log.info("DAILY SUMMARY (quota day %s, Pacific time)", limiter.today)
    log.info("  cases done      : %d / %d (%.1f%%), %d remaining",
             n_done, n_total, 100 * n_done / n_total, remaining)
    log.info("  requests today  : %d batches, %d attempts (budget %s), failed attempts %d",
             len(rows), attempts, budget, failed)
    log.info("  est. days left  : %s (budget %s attempts/day x %s)", days, budget, basis)
    log.info("=" * 78)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--input", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--out_dir", default=None,
                    help="default: data/processed/step2/v2 (full) or data/processed/step2/v2/pilot (--pilot)")
    ap.add_argument("--pilot", action="store_true", help="label only the manually reviewed cases")
    ap.add_argument("--limit", type=int, default=None, help="label at most N new cases (testing)")
    ap.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=BATCH_SIZE,
                    help=f"cases per request (default {BATCH_SIZE})")
    ap.add_argument("--sleep", type=float, default=SLEEP_BETWEEN_REQUESTS)
    ap.add_argument("--rpm", type=int, default=None, help="requests per minute limit (default: rate_limits.json)")
    ap.add_argument("--rpd", type=int, default=None, help="requests per day limit (default: rate_limits.json)")
    ap.add_argument("--daily-budget", "--daily_budget", dest="daily_budget", type=int, default=DAILY_BUDGET,
                    help="labelling attempts per quota day (default: rpd - %d); all jobs together never "
                         "exceed rpd - %d" % (DAILY_RESERVE, DAILY_RESERVE))
    ap.add_argument("--shard-index", "--shard_index", dest="shard_index", type=int, default=None,
                    help="this person's shard (0 = owner, writes labels_raw.jsonl)")
    ap.add_argument("--num-shards", "--num_shards", dest="num_shards", type=int, default=None,
                    help="number of shards (must equal shard_config.json)")
    ap.add_argument("--freeze-shards", "--freeze_shards", dest="freeze_shards", type=int, default=None,
                    help="once, no API: freeze labels_raw.jsonl's case_ids as the done snapshot for N shards")
    ap.add_argument("--sub-index", "--sub_index", dest="sub_index", type=int, default=None,
                    help="helper's sub-shard of --shard-index (needs shards/shard<i>_subs.json)")
    ap.add_argument("--num-subs", "--num_subs", dest="num_subs", type=int, default=None,
                    help="number of sub-shards (must equal shard<i>_subs.json)")
    ap.add_argument("--freeze-subs", "--freeze_subs", dest="freeze_subs", type=int, default=None,
                    help="once, no API, with --shard-index/--num-shards: split the shard's unlabelled cases into M")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # no per-request HTTP lines from the SDK / HTTP clients (only progress lines)
    for name in ("httpx", "httpx2", "google_genai", "urllib3", "aiohttp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    out_dir = Path(args.out_dir or ("data/processed/step2/v2/pilot" if args.pilot else "data/processed/step2/v2"))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path, err_path = out_dir / "labels_raw.jsonl", out_dir / "labels_errors.jsonl"
    req_path = out_dir / "requests_log.jsonl"
    if args.freeze_shards:
        freeze_shards(args.freeze_shards, raw_path, args.input)
        return

    # ---- sharding: enforced settings and per-shard files ------------------------------
    sharded = args.shard_index is not None or args.num_shards is not None
    shard_cfg, snapshot, own_logs_only, subs = None, None, False, None
    use_sub = args.sub_index is not None or args.num_subs is not None
    if (use_sub or args.freeze_subs) and not sharded:
        sys.exit("--sub-index / --num-subs / --freeze-subs are valid only together with --shard-index / --num-shards")
    if use_sub and (args.sub_index is None or args.num_subs is None):
        sys.exit("give both --sub-index and --num-subs")
    if use_sub and args.freeze_subs:
        sys.exit("--freeze-subs cannot be combined with --sub-index / --num-subs")
    if sharded:
        if args.shard_index is None or args.num_shards is None:
            sys.exit("give both --shard-index and --num-shards")
        if args.pilot or args.out_dir:
            sys.exit("--shard-index cannot be combined with --pilot / --out_dir")
        shard_cfg, snapshot = load_shard_config()
        if args.num_shards != shard_cfg["num_shards"] or not 0 <= args.shard_index < args.num_shards:
            sys.exit(f"--num-shards must be {shard_cfg['num_shards']} and 0 <= --shard-index < it")
        if args.batch_size != shard_cfg["batch_size"] or MODEL_LABEL != shard_cfg["model"] \
                or PROMPT_VERSION != shard_cfg["prompt_version"]:
            sys.exit(f"sharded runs use batch size {shard_cfg['batch_size']}, model {shard_cfg['model']}, "
                     f"prompt {shard_cfg['prompt_version']} only")
        if args.freeze_subs:
            freeze_subs(args.shard_index, args.freeze_subs, shard_cfg, snapshot, out_dir, args.input)
            return
        subs = load_subs(args.shard_index, shard_cfg)
        if use_sub:
            if subs is None:
                sys.exit(f"{subs_path(args.shard_index)} missing: sub-shards of shard {args.shard_index} are not "
                         "frozen (the owner sends this file)")
            if args.num_subs != subs["num_subs"] or not 0 <= args.sub_index < args.num_subs:
                sys.exit(f"--num-subs must be {subs['num_subs']} and 0 <= --sub-index < it")
        elif subs is not None:
            sys.exit(f"shard {args.shard_index} is split into sub-shards ({subs_path(args.shard_index)}): "
                     f"run with --sub-index j --num-subs {subs['num_subs']}")
        if args.shard_index > 0:
            i = args.shard_index
            stem = f"shard{i}" + (f"_sub{args.sub_index}" if use_sub else "")
            raw_path, err_path = out_dir / f"labels_raw_{stem}.jsonl", out_dir / f"labels_errors_{stem}.jsonl"
            req_path = out_dir / f"requests_log_{stem}.jsonl"
            own_logs_only = True          # per-job budget: this shard's attempts only
            fh = logging.FileHandler(out_dir / f"run_{stem}.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
            logging.getLogger().addHandler(fh)
        if args.daily_budget is None:
            args.daily_budget = SHARD_DAILY_BUDGET
    elif SNAPSHOT_PATH.exists() and not args.pilot and not args.out_dir:
        sys.exit(f"sharding is active ({SNAPSHOT_PATH}): run with --shard-index 0 --num-shards N "
                 "(an unsharded run would also label the teammates' cases)")

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not found in environment / .env")
    client = genai.Client(api_key=api_key)

    # the full run uses exactly the frozen prompt (data/processed/step2/v2/prompt_v2.txt)
    global PROMPT_SHA
    system_prompt = load_frozen_prompt(FROZEN_PROMPT_PATH)
    full_sha = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    PROMPT_SHA = full_sha[:16]
    if sharded and full_sha != shard_cfg["prompt_sha256"]:
        sys.exit(f"prompt file hash {full_sha[:16]} differs from the expected {shard_cfg['prompt_sha256'][:16]}; "
                 f"get prompt_v2.txt from the repository / the owner")
    tag = {"prompt_version": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA, "batch_size": args.batch_size}
    if sharded:
        tag.update(shard_index=args.shard_index, num_shards=args.num_shards,
                   shard_snapshot_sha256=shard_cfg["snapshot_sha256"][:16])
    if use_sub:
        tag.update(sub_index=args.sub_index, num_subs=args.num_subs, subs_sha256=subs["cases_sha256"][:16])
    shard_tag = {k: tag[k] for k in ("shard_index", "num_shards", "shard_snapshot_sha256",
                                     "sub_index", "num_subs", "subs_sha256") if k in tag}

    # limits: CLI > learnt from the API (shared rate_limits.json) > defaults
    learnt = json.loads(SHARED_LIMITS_PATH.read_text()) if SHARED_LIMITS_PATH.exists() else {}
    rpm = args.rpm or learnt.get("rpm") or DEFAULT_RPM
    rpd = args.rpd or learnt.get("rpd") or DEFAULT_RPD
    limits_src = "command line" if (args.rpm or args.rpd) else (
        str(SHARED_LIMITS_PATH) if learnt else "defaults")
    own_rows = read_jsonl(req_path) if own_logs_only else all_request_rows()
    limiter = make_limiter(rpm, rpd, own_rows, budget=args.daily_budget)   # ceiling: all logs here

    cases = load_pilot_cases(Path(args.data_dir)) if args.pilot else pd.read_parquet(
        args.input, columns=["case_id", "article_id", "title", "case_text"])
    if sharded:
        if ids_sha256(cases["case_id"]) != shard_cfg["input_case_ids_sha256"]:
            sys.exit(f"{args.input} is not the input file of the shard configuration "
                     f"({len(cases)} cases, expected {shard_cfg['input_n']}); ask the owner for the data file")
        mine = [c for c in cases["case_id"] if c not in snapshot and shard_of(c, args.num_shards) == args.shard_index]
        if use_sub:
            frozen = set(subs["cases"][str(args.sub_index)])
            if not frozen <= set(mine):
                sys.exit(f"{subs_path(args.shard_index)} lists cases outside shard {args.shard_index}; ask the owner")
            mine = [c for c in mine if c in frozen]
        cases = cases[cases["case_id"].isin(set(mine))].reset_index(drop=True)
        log.info("Shard %d of %d%s: %d cases assigned (snapshot %d done cases)", args.shard_index, args.num_shards,
                 f", sub-shard {args.sub_index} of {args.num_subs}" if use_sub else "", len(cases), len(snapshot))
    done = {r["case_id"] for r in read_jsonl(raw_path)}
    todo = cases[~cases["case_id"].isin(done)].reset_index(drop=True)
    # likely tropical / neglected cases first; ties keep the input order (stable sort)
    todo["priority"] = [len(TROPICAL_RE.findall(t + " \n " + x)) for t, x in zip(todo["title"], todo["case_text"])]
    todo = todo.sort_values("priority", ascending=False, kind="stable").reset_index(drop=True)
    if args.limit:
        todo = todo.head(args.limit)
    n_total, n_done_before = len(cases), len(done & set(cases["case_id"]))
    log.info("Prompt %s frozen in %s (sha256 %s)", PROMPT_VERSION, FROZEN_PROMPT_PATH, PROMPT_SHA)
    log.info("Model %s (%s) | cases %d | already done %d | to do %d (priority>0: %d) | batch %d",
             MODEL_LABEL, PROMPT_VERSION, n_total, n_done_before, len(todo),
             int((todo["priority"] > 0).sum()), args.batch_size)
    log.info("Limits: rpm %s, rpd %s (from %s) -> labelling budget %s attempts/day (project-wide ceiling %s) | "
             "attempts today: labelling %d, all jobs %d", rpm, rpd, limits_src, limiter.daily_budget(),
             limiter.project_ceiling(), limiter.count_today, limiter.project_today)

    texts = dict(zip(todo["case_id"], todo["title"] + " \n " + todo["case_text"]))
    prio = dict(zip(todo["case_id"], todo["priority"]))
    n_req = n_ok = n_retries = 0
    t_start = time.time()
    n_batches = -(-len(todo) // args.batch_size)
    for b, start in enumerate(range(0, len(todo), args.batch_size), 1):
        batch = todo.iloc[start:start + args.batch_size]
        ids = batch["case_id"].tolist()
        t0 = time.time()
        status, usage, attempts = "ok", {}, 0
        try:
            resp, attempts = call_model(client, limiter, build_prompt(batch), system_prompt)
            n_req += 1
            n_retries += attempts - 1
            if resp.usage_metadata:
                usage = {"prompt_tokens": resp.usage_metadata.prompt_token_count,
                         "output_tokens": resp.usage_metadata.candidates_token_count}
            records = json.loads(resp.text)
            by_id = {r.get("case_id"): r for r in records if isinstance(r, dict)}
            for cid in ids:
                if cid in by_id:
                    rec = finalise(by_id[cid], texts[cid], args.batch_size, int(prio[cid]))
                    if sharded:
                        rec.update(shard_tag)
                    append_jsonl(raw_path, rec)
                    n_ok += 1
                else:
                    append_jsonl(err_path, {"case_id": cid, "error": "missing_in_response", **tag,
                                            "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
        except DailyQuotaExceeded as e:
            status = "daily_quota"
            attempts = getattr(e, "attempts", 0)
            log.error("Daily quota reached (%s). Progress saved; re-run after midnight Pacific time.", e)
        except (genai_errors.APIError, json.JSONDecodeError, ValueError) as e:
            n_req += 1
            attempts = getattr(e, "attempts", None) or attempts or 1
            n_retries += attempts - 1
            status = f"error: {type(e).__name__}"
            for cid in ids:
                append_jsonl(err_path, {"case_id": cid, "error": f"{type(e).__name__}: {str(e)[:300]}", **tag,
                                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            log.warning("Batch failed after %d attempts (%s): %s -> logged, will be retried on the next run",
                        attempts, type(e).__name__, str(e)[:200])
        append_jsonl(req_path, {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "model": MODEL_LABEL, **tag, "n_cases": len(ids), "status": status,
                                "attempts": attempts, "seconds": round(time.time() - t0, 2), **usage})
        if status == "daily_quota":
            break

        if n_req and n_req % PROGRESS_EVERY == 0 or b == n_batches:
            done_now = n_done_before + n_ok
            remaining_req = -(-(n_total - done_now) // args.batch_size)
            last_min = sum(1 for t in limiter.recent if time.time() - t <= 60)
            budget = limiter.daily_budget()
            days = f"{remaining_req / budget:.1f}" if budget else "unknown (rpd not known yet)"
            log.info("PROGRESS %d/%d cases (%.1f%%) | requests: this run %d (retries %d), today %d attempts, "
                     "last minute %d | remaining requests %d | est. days left %s", done_now, n_total,
                     100 * done_now / n_total, n_req, n_retries, limiter.count_today, last_min, remaining_req, days)
        time.sleep(args.sleep)

    log.info("Stopped: %d requests this run (retries %d), %d cases labelled, %.1f min",
             n_req, n_retries, n_ok, (time.time() - t_start) / 60)
    daily_summary(limiter, n_total, n_done_before + n_ok, args.batch_size,
                  rows=read_jsonl(req_path) if own_logs_only else None)


if __name__ == "__main__":
    main()
