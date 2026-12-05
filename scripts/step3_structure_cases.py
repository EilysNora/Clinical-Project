"""
STEP 3 (pilot) - Case structuring (Lecture 3 pipeline):
  case text -> LLM -> structured case -> disease-name leakage check (rules)
  -> rerun the leakage cases once -> final structured case
  -> LLM-as-judge hallucination audit (done manually by Claude Code, not here).

Prompt versions (--prompt_version; each frozen in data/processed/step3/prompt_<version>.txt
with its sha256 in prompt_<version>.sha256 and in every record):
  structure_v1  first pilot (2026-11-27), out_dir data/processed/step3/pilot, budget 60.
                Files: structured_v1.jsonl (first pass), structured_rerun.jsonl,
                structured_v2.jsonl (final), leakage_v1.csv / leakage_v2.csv. Kept for
                reproducibility; --make_v2_1 (deterministic cut, v1 only) built v2.1.
  structure_v2  (default, 2026-11-28) after the v2.1 audit: time boundary (treatment of the
                final disease, response, toxicity, follow-up and outcome go to a new
                course_after_diagnosis list outside structured_fields); diagnostic_confirmation
                only positive results naming / confirming the final disease; negative tests
                and other diseases stay in lab_findings with their names; never mask other
                diseases; a prior episode of the same disease may be named in
                past_medical_history; timing / counts / values preserved. The frozen file
                holds system prompt + rerun instruction + response schema.
                out_dir data/processed/step3/pilot_v2, same 30 cases (pilot/sample.csv),
                budget 50. Files: structured_pass1.jsonl, structured_rerun.jsonl,
                structured_final.jsonl, leakage_pass1.csv / leakage_final.csv. No
                deterministic cut: a case that still leaks after its one rerun gets
                leak_unresolved=True (to be excluded from test selection).
  structure_v3  (2026-12-03, prepared, pilot not run yet) the model no longer decides where an item goes:
                every item of history_of_present_illness (now a LIST of sentences),
                past_medical_history, exposures_risk_factors, physical_exam_findings, lab_findings
                and imaging_findings is {text, phase}, phase in presentation / confirms_final_dx /
                after_dx (two worked examples in the prompt: malaria smear, TB treatment line;
                negated lists stay one item). Code routes (route_v3): presentation ->
                structured_fields (plain strings), confirms_final_dx -> diagnostic_confirmation,
                after_dx -> course_after_diagnosis; then the checker moves every presentation item
                with a `leakage` hit verbatim to diagnostic_confirmation (moved_by_checker=True,
                counted). NO rerun: one call per case. A leak in demographics / chief_complaint
                cannot be moved -> leak_unresolved. out_dir data/processed/step3/pilot_v3, same 30
                cases, budget 40, lookup = the full corpus' group_lookup.csv. Files:
                structured_pass1.jsonl (tagged answers), structured_final.jsonl (routed, with
                `routing` per item and n_moved_by_checker), leakage_routed.csv (before the checker
                moves), leakage_final.csv.
  Checker v4 (2026-12-03, all versions): fixes the pilot-v2 false positives - negated findings
  ("no typical imaging findings of tuberculosis"), a term that names a vaccine / prophylaxis
  ("COVID-19 vaccinations", "malaria prevention"), prior episodes of the same disease in ANY
  field ("six years back", "history of", a calendar year; allowed_clue with clue=prior_episode)
  and a bare disease name in past_medical_history unless it is a current positive test.
  Checker v5 (2026-12-05, after the pilot-v3 judge): "N years ago / back" makes a clause a prior
  episode even with a short span in it ("30 years ago ... 2 months of treatment"); prior-episode
  cues also match "in <Month> (of) <year>" and "previous <0-2 words> infections / episodes /
  attacks"; "cannot / could not / not be ruled out / excluded" is an open differential, not a
  negative test (stays leakage). On pilot_v3 it changes exactly 4 items.
  Case flags in every final record (structure_v2): leak_unresolved, prior_same_disease
  (past_medical_history names a prior episode of the final disease), content_ok
  (chief_complaint non-empty and >= 2 of physical_exam / lab / imaging non-empty).

Pilot sample: 30 eligible cases (normalize rules v4 output), 5 each from
Tuberculosis, COVID-19, Leishmaniasis, Dengue, Brucellosis, Malaria, seed 42,
with at least one has_other_infection=True case per group where available
(>= 5 of 30 in total).

Output per case (strict JSON, schema StructuredCase below):
  structured_fields: demographics, chief_complaint, history_of_present_illness,
                     past_medical_history[], exposures_risk_factors[],
                     physical_exam_findings[], lab_findings[], imaging_findings[]
  diagnostic_confirmation[]  (kept OUTSIDE structured_fields: tests that name
                              or confirm the final disease / its pathogen)
The model sees only the case text (not the article title, which usually names
the disease), shortened like step 2b (first 3,000 + last 9,000 characters if
longer than 12,000).

Quota: the Gemini free tier (500 requests/day) is shared with the step-2b
labelling job. Step 3 has a HARD budget of 60 attempts in total for the pilot
(first run + reruns, failed attempts included, counted from
<out_dir>/requests_log.jsonl over all days), and all jobs together never exceed
rpd - 20 attempts per day (step 2b's project-wide ceiling). Retry / 503 handling
and the resumable jsonl pattern are reused from step2b_llm_labels.py.

Leakage check (rule-based, no API): the 8 structured fields (not
diagnostic_confirmation) are searched, word-boundary and case-insensitive, for
the case's canonical_group, disease_specific, pathogen genus / species
(+ "G. species"), the raw strings mapped to the group in group_lookup.csv, and
LEAK_SYNONYMS below. Each hit is classified:
  leakage       the disease / pathogen is named (any field; in exposures_risk_factors
                also a bare name such as "tuberculosis");
  allowed_clue  (a) exposures_risk_factors: the term sits inside an exposure or
                epidemiology phrase ("contact with a TB patient", "travel to a
                malaria-endemic area", "COVID-19 vaccination (2 doses)", "rabies PEP");
                (b) past_medical_history: the item has a history marker (history,
                previous, prior, ago, a year, childhood, treated ...) = prior episode of
                the same disease -> case flag prior_same_disease (checker v3);
  negative_test the term is the target of a negative test in its clause (any field);
  vaccination_context  vaccine / vaccine-response clause without a diagnostic cue;
  treatment_term       a drug of the per-group treatment list (TREATMENT_TERMS) - reported
                only, not a leak (checker v3).
Only `leakage` triggers the one rerun (leaked terms listed in an added instruction;
the frozen system prompt is unchanged).

Common outputs (<out_dir>): sample.csv (or --sample), structured_rerun.jsonl,
  history_items_rerun.csv (same-disease past-history items of rerun cases: kept /
  rephrased / removed), requests_log.jsonl, errors.jsonl, run_summary.md;
  leakage CSVs have one row per hit (case, field, hit_class, term, matched, snippet, item).

Provider (--provider, 2026-11-29): mistral (default; scripts/step3_mistral.py, model
  mistral-medium-2604 (Large is not in this key's tier), structured output via response_format json_schema, temperature 0,
  1 request/s and 250k tokens/min, log <out_dir>/mistral_requests_log.jsonl which does NOT
  count against the Gemini ceiling; default out_dir = the version's out_dir + "_mistral")
  or gemini (step 2b client and quota, log <out_dir>/requests_log.jsonl). provider / model
  are recorded in every record and log row; the frozen prompt (and its sha256) is the
  same for both providers. Key: MISTRAL_API_KEY / GEMINI_API_KEY in .env.

Bulk structuring (task T10, 2026-12-05; section BULK STRUCTURING): the frozen candidate list
  (structure_candidates.csv, 2,573 cases) is split into N shards by sha1(case_id) % N; everyone runs
  their shard on Gemini with their own key (480 attempts/day, shared ceiling on one machine); the prompt
  is chosen once after the pilot (structure_v3, or the fallback structure_v2 + checker routing; no
  rerun in either) and enforced with its sha256; routing + checker run at merge time
  (scripts/merge_structured_shards.py), so they need no API calls.
  owner, once : python scripts/step3_structure_cases.py --freeze-bulk 4
  owner, after the pilot: python scripts/step3_structure_cases.py --set-bulk-prompt structure_v3   (or structure_v2)
  everyone    : python scripts/step3_structure_cases.py --shard-index <i> --num-shards 4 [--limit 5] [--dry_run]
                -> data/processed/step3/bulk/structured_pass1_shard<i>.jsonl
  sub-shards (2026-12-05), a shard whose owner cannot run it; owner, once (merge a partial shard file first):
                python scripts/step3_structure_cases.py --shard-index 2 --num-shards 4 --freeze-subs 4
                -> bulk/shards/shard2_subs.json (still-unstructured cases, sha1("sub:" + case_id) % M)
  helper j    : python scripts/step3_structure_cases.py --shard-index 2 --num-shards 4 --sub-index <j> --num-subs 4
                -> data/processed/step3/bulk/structured_pass1_shard2_sub<j>.jsonl

  python scripts/step3_structure_cases.py --dry_run   # prompt freeze + sample + checks, no API
  python scripts/step3_structure_cases.py             # structure_v2 run, Mistral (resumable)
  python scripts/step3_structure_cases.py --provider gemini   # structure_v2 run on Gemini
  python scripts/step3_structure_cases.py --prompt_version structure_v1 ...   # v1 files
"""

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import re
import sys
import time
from enum import Enum
from pathlib import Path
from typing import List

import pandas as pd
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2b_llm_labels as s2b  # noqa: E402  (rate limiter, retries, jsonl helpers)
import step3_mistral as mis  # noqa: E402  (Mistral client + limiter)

# =============================================================================
# CONFIG
# =============================================================================
MODEL = s2b.MODEL_LABEL                    # gemini-3.5-flash-lite (same key / quota as step 2b)
DEFAULT_PROVIDER = "mistral"
DEFAULT_MODELS = {"gemini": MODEL, "mistral": mis.DEFAULT_MODEL}
REQUEST_LOG = {"gemini": "requests_log.jsonl",              # matched by s2b.PROJECT_LOG_GLOBS
               "mistral": "mistral_requests_log.jsonl"}     # not matched: separate quota
DEFAULT_PROMPT_VERSION = "structure_v2"
CHECKER_VERSION = "v5"                   # v2: negative_test / vaccination_context; v3: PMH prior
                                           # episode = allowed_clue, DF / parasit*, treatment_term;
                                           # v4 (2026-12-03): pilot-v2 false positives fixed (negated
                                           # findings, vaccine / prophylaxis names, prior episodes in
                                           # any field, bare disease name in PMH), clue column;
                                           # v5 (2026-12-05): pilot-v3 judge fixes ("N years ago" beats
                                           # a short span, month-year / "previous ... infections" prior
                                           # episodes, "cannot be ruled out" is not a negative test)
PROMPT_DIR = Path("data/processed/step3")
PILOT_GROUPS = ["Tuberculosis", "COVID-19", "Leishmaniasis", "Dengue", "Brucellosis", "Malaria"]
PER_GROUP = 5
MIN_OTHER_INFECTION = 5
SEED = 42
SLEEP_BETWEEN_REQUESTS = 2.0
FIELDS = ["demographics", "chief_complaint", "history_of_present_illness", "past_medical_history",
          "exposures_risk_factors", "physical_exam_findings", "lab_findings", "imaging_findings"]

# curated leakage terms per group (regex, matched case-insensitively at word boundaries;
# short abbreviations are wrapped in (?-i:...) = case-sensitive, so "Cl" (chloride) != "CL")
LEAK_SYNONYMS = {
    "Tuberculosis": [r"tubercul\w*", r"(?-i:TB|MTB|AFB)", r"acid[- ]fast", r"mycobacteri\w*", r"Koch'?s?",
                     r"Xpert\w*", r"GeneXpert", r"Ziehl[- ]Neelsen", r"caseating", r"caseous", r"Pott'?s?"],
    "COVID-19": [r"COVID(?:-?19)?", r"SARS[- ]?CoV[- ]?2", r"coronavirus", r"nCoV", r"2019-nCoV"],
    "Leishmaniasis": [r"leishmani\w*", r"kala[- ]?azar", r"Leishman[- ]Donovan", r"LD bodies", r"amastigotes?",
                      r"(?-i:PKDL|CL|VL|MCL|TL|ATL)", r"donovani", r"infantum", r"rK39", r"Montenegro"],
    "Dengue": [r"dengue", r"DENV(?:-?\d)?", r"(?-i:NS1|DHF|DSS|DF)"],
    "Brucellosis": [r"brucell\w*", r"Malta fever", r"undulant fever", r"Rose Bengal", r"melitensis", r"abortus"],
    "Malaria": [r"malaria\w*", r"plasmodi\w*", r"falciparum", r"vivax", r"ovale", r"malariae", r"knowlesi",
                r"ring forms?", r"gametocytes?", r"schizonts?", r"(?:hemo|haemo)?parasit\w*"],
}

# drugs that identify the disease class when they appear in structured_fields (checker v3).
# Class `treatment_term`: reported only, not a leak, no rerun. Matched case-insensitively at
# word boundaries. Brucellosis: doxycycline / rifampicin only as a combination in one item.
TREATMENT_TERMS = {
    "Tuberculosis": [r"isoniazid", r"rifampi\w*", r"rifapentine", r"pyrazinamide", r"ethambutol",
                     r"(?-i:HRZE|RIPE)", r"bedaquiline", r"delamanid", r"pretomanid", r"anti-?TB"],
    "COVID-19": [r"nirmatrelvir", r"nematvir", r"paxlovid", r"remdesivir", r"molnupiravir", r"favipiravir",
                 r"ensitrelvir"],
    "Leishmaniasis": [r"meglumine antimoniate", r"glucantime", r"(?:sodium )?stibogluconate", r"pentostam",
                      r"antimon\w*", r"amphotericin(?: B)?", r"ambisome", r"(?-i:L-AmB)", r"miltefosine",
                      r"paromomycin", r"pentamidine"],
    "Dengue": [],
    "Brucellosis": [r"doxycycline[^.;]{0,80}?rifamp\w*", r"rifamp\w*[^.;]{0,80}?doxycycline",
                    r"doxycycline[^.;]{0,80}?streptomycin", r"streptomycin[^.;]{0,80}?doxycycline"],
    "Malaria": [r"artesunate", r"artemether", r"lumefantrine", r"artemisinin\w*", r"dihydroartemisinin",
                r"(?<!hydroxy)chloroquine", r"primaquine", r"tafenoquine", r"quinine", r"quinidine",
                r"mefloquine", r"atovaquone", r"proguanil", r"piperaquine", r"amodiaquine",
                r"sulfadoxine", r"pyrimethamine", r"anti-?malarial\w*"],
}

log = logging.getLogger("step3")


# =============================================================================
# OUTPUT SCHEMA
# =============================================================================
class StructuredFields(BaseModel):
    demographics: str = Field(description="Age, sex and, if stated, origin / residence / occupation.")
    chief_complaint: str = Field(description="Main presenting symptom(s) and their duration.")
    history_of_present_illness: str = Field(description="Course of the current illness up to presentation, without the diagnosis.")
    past_medical_history: List[str] = Field(description="Prior conditions, medications, surgeries.")
    exposures_risk_factors: List[str] = Field(description="Travel, residence, animal / insect / food / water exposure, contacts, occupation, immunosuppression.")
    physical_exam_findings: List[str] = Field(description="One examination finding per item, values as stated.")
    lab_findings: List[str] = Field(description="Non-specific laboratory results, values as stated.")
    imaging_findings: List[str] = Field(description="Imaging results described without a disease name.")


class StructuredCase(BaseModel):
    case_id: str
    structured_fields: StructuredFields
    diagnostic_confirmation: List[str] = Field(description="Tests that named or confirmed the final disease or its pathogen, with results.")


class StructuredFieldsV2(BaseModel):
    demographics: str = Field(description="Age, sex and, if stated, origin / residence / occupation.")
    chief_complaint: str = Field(description="Main presenting symptom(s) with duration or time point exactly as stated.")
    history_of_present_illness: str = Field(description="Course of the current illness up to the diagnosis point, "
                                                        "including treatments that failed before it.")
    past_medical_history: List[str] = Field(description="Prior conditions with their names (other diseases are never "
                                                        "masked; a prior episode of the same disease as written), "
                                                        "medications, surgeries.")
    exposures_risk_factors: List[str] = Field(description="Travel, residence, animal / insect / food / water exposure, "
                                                          "contacts, occupation, immunosuppression.")
    physical_exam_findings: List[str] = Field(description="One examination finding per item, values as stated, up to "
                                                          "the diagnosis point.")
    lab_findings: List[str] = Field(description="Laboratory results up to the diagnosis point, values as stated, "
                                                "including negative tests and results for other diseases with their names.")
    imaging_findings: List[str] = Field(description="Imaging results up to the diagnosis point, without naming the "
                                                    "final disease.")


class StructuredCaseV2(BaseModel):
    case_id: str
    structured_fields: StructuredFieldsV2
    diagnostic_confirmation: List[str] = Field(description="ONLY positive results that name or confirm the final "
                                                           "disease or its pathogen, with the result as stated.")
    course_after_diagnosis: List[str] = Field(description="Treatment of the final disease, response, drug toxicity, "
                                                          "follow-up, later results and outcome.")


# ---- structure_v3: the model tags every item with its phase; code routes (route_v3)
class Phase(str, Enum):
    presentation = "presentation"
    confirms_final_dx = "confirms_final_dx"
    after_dx = "after_dx"


PHASES = [p.value for p in Phase]


class ItemV3(BaseModel):
    text: str = Field(description="One fact, wording close to the text, names / values / units as written.")
    phase: Phase = Field(description="presentation, confirms_final_dx or after_dx (definitions in the instructions).")


class StructuredFieldsV3(BaseModel):
    demographics: str = Field(description="Age, sex and, if stated, origin / residence / occupation.")
    chief_complaint: str = Field(description="Main presenting symptom(s) with duration or time point exactly as stated.")
    history_of_present_illness: List[ItemV3] = Field(description="The course of the illness as a list of sentences "
                                                                 "in time order, each with its phase.")
    past_medical_history: List[ItemV3] = Field(description="Prior conditions with their names, medications, "
                                                           "surgeries.")
    exposures_risk_factors: List[ItemV3] = Field(description="Travel, residence, animal / insect / food / water "
                                                             "exposure, contacts, occupation, immunosuppression.")
    physical_exam_findings: List[ItemV3] = Field(description="One examination finding per item, values as stated.")
    lab_findings: List[ItemV3] = Field(description="One laboratory / microbiology / pathology result per item, "
                                                   "values as stated.")
    imaging_findings: List[ItemV3] = Field(description="One imaging result per item, as stated.")


class StructuredCaseV3(BaseModel):
    case_id: str
    structured_fields: StructuredFieldsV3


SYSTEM_PROMPT_V1 = """You convert ONE clinical case report into a structured case for a diagnostic
reasoning exercise. A reader must be able to reason toward the diagnosis from the
presentation, so the final diagnosis must not be revealed in structured_fields.
Return one JSON object following the schema, using the case_id given.

Rules
1. Use only information stated in the text. Do not infer, interpret or add
   knowledge. If there is no information for a field, return an empty string
   or an empty list.
2. Describe the patient at presentation, before the final diagnosis was made.
   Exclude the final diagnosis, the treatment, the response to treatment and
   the outcome.
3. Any test result that names or confirms the final disease or its causative
   pathogen (culture, PCR, serology, smear, biopsy or antigen test naming the
   organism; histology stating the disease) goes ONLY into
   diagnostic_confirmation, never into structured_fields.
4. Non-specific results stay in lab_findings or imaging_findings: blood counts,
   liver and kidney tests, CRP, CSF cell counts and chemistry, and imaging
   descriptions that do not name a disease.
5. Other infections or conditions the patient already had (for example known
   HIV infection) may be listed in past_medical_history, because they are
   legitimate clues, unless they are the final diagnosis itself.
6. Fields:
   demographics               age, sex and, if stated, origin / residence / occupation (one short string)
   chief_complaint            main presenting symptom(s) and duration
   history_of_present_illness course of the current illness up to presentation, a few sentences
   past_medical_history       prior conditions, medications, surgeries (list)
   exposures_risk_factors     travel, residence, animal / insect / food / water exposure, sick
                              contacts, occupation, immunosuppression (list)
   physical_exam_findings     one finding per item, values as stated (list)
   lab_findings               non-specific laboratory results with values as stated (list)
   imaging_findings           imaging results without a disease name (list)
   diagnostic_confirmation    tests that named or confirmed the diagnosis or pathogen, with results (list)
7. Keep the wording close to the text and copy values and units as written.
   One finding per list item.
"""

RERUN_INSTRUCTION_V1 = """
IMPORTANT (second attempt): a previous answer for this case revealed the final
diagnosis or its pathogen in structured_fields. None of these terms, nor any
abbreviation or spelling variant of them, may appear in structured_fields:
{terms}
Put test results that name them into diagnostic_confirmation, and describe all
other findings without naming the disease or the pathogen. Do not add anything
that is not stated in the text.
"""

SYSTEM_PROMPT_V2 = """You convert ONE clinical case report into a structured case for a diagnostic
reasoning exercise. A reader must be able to reason toward the final diagnosis from the
presentation, so the final disease and its pathogen must not be revealed in
structured_fields. Return one JSON object following the schema, using the case_id given.

Definitions
- Final disease: the disease this case report finally diagnoses, together with its
  causative pathogen. Only these two are sensitive; nothing else is masked.
- Diagnosis point: the first result in the text that names or confirms the final
  disease or its pathogen.

Rules
1. Use only information stated in the text. Do not infer, interpret or add knowledge.
   If there is no information for a field, return an empty string or an empty list.
2. Time boundary. structured_fields describe the patient up to the diagnosis point.
   Treatments that were given and failed BEFORE the diagnosis point (for example
   antibiotics without improvement) stay in history_of_present_illness: they are clues.
   Complications that appear before the diagnosis point also stay.
   Treatment of the final disease, the response to it, drug toxicity, follow-up, later
   test results and the outcome go ONLY into course_after_diagnosis.
3. diagnostic_confirmation contains ONLY positive results that name or confirm the final
   disease or its pathogen (culture, PCR, serology, smear, antigen test, biopsy or
   histology), each with its result as stated. Do not put negative tests, results for
   other diseases or co-infections, or diagnosis statements ("the patient was diagnosed
   with ...") there. Diagnosis statements are dropped.
4. Negative tests (including negative tests for the final disease, e.g. "sputum smear
   negative") and results for other diseases or co-infections stay in lab_findings or
   imaging_findings with their names; they are not leaks. Never copy a confirmatory test
   into lab_findings with the disease, antigen or organism removed.
5. Never mask other diseases, comorbidities or co-infections: keep their names exactly as
   written (for example pemphigus vulgaris, acute myeloid leukemia, HIV infection).
6. A prior episode of the SAME disease before the current illness is a legitimate clue:
   state it in past_medical_history as written (for example "dengue fever six years ago").
   Do not replace it with a vaguer term. This is the only place where the final disease
   may be named.
7. Preserve timing, counts and values exactly: keep time points as time points and
   durations as durations ("12 days after returning" is not "for 12 days"), keep the number
   of episodes, do not move a time stated for one symptom to other symptoms, and copy values
   and units as written.
8. Fields:
   demographics               age, sex and, if stated, origin / residence / occupation (one short string)
   chief_complaint            main presenting symptom(s) with duration or time point as stated
   history_of_present_illness course of the current illness up to the diagnosis point, a few sentences
   past_medical_history       prior conditions with their names, medications, surgeries (list)
   exposures_risk_factors     travel, residence, animal / insect / food / water exposure, sick
                              contacts, occupation, immunosuppression (list)
   physical_exam_findings     one finding per item, values as stated (list)
   lab_findings               laboratory results with values as stated, including negative tests and
                              results for other diseases (list)
   imaging_findings           imaging results without naming the final disease (list)
   diagnostic_confirmation    positive results that name or confirm the final disease or its pathogen (list)
   course_after_diagnosis     treatment of the final disease, response, toxicity, follow-up, outcome (list)
9. Keep the wording close to the text. One finding per list item.
"""

RERUN_INSTRUCTION_V2 = """
IMPORTANT (second attempt): a previous answer for this case revealed the final disease
or its pathogen in structured_fields. None of these terms, nor any abbreviation or
spelling variant of them, may appear in structured_fields, except in a
past_medical_history item about a prior episode before the current illness:
{terms}
Put positive results that name them into diagnostic_confirmation and treatment,
response, follow-up and outcome into course_after_diagnosis. Keep negative tests, other
diseases and all other findings in structured_fields with their names and values
unchanged. Do not add anything that is not stated in the text.
"""

SYSTEM_PROMPT_V3 = """You convert ONE clinical case report into a structured case for a diagnostic
reasoning exercise. Return one JSON object following the schema, using the case_id given.

You do not hide or remove anything. You list every fact of the case once, in its field,
and tag each list item with its PHASE. Program code later decides what a reader sees.

Definitions
- Final disease: the disease this case report finally diagnoses, together with its
  causative pathogen.
- Diagnosis point: the first result in the text that names or confirms the final disease
  or its pathogen.

Phases (exactly one per item)
- presentation: known before the diagnosis point. Symptoms, history, exposures, examination
  findings, and test results that do not name or confirm the final disease: non-specific
  laboratory values, imaging descriptions, NEGATIVE tests (also negative tests for the final
  disease), and results for other diseases or co-infections with their names. Treatments
  that were given and failed before the diagnosis point (for example antibiotics without
  improvement) are presentation. A prior episode of the same disease before the current
  illness is presentation.
- confirms_final_dx: a POSITIVE result that names or confirms the final disease or its
  pathogen (culture, PCR, serology, smear, antigen test, biopsy or histology), with the
  result as stated; also a sentence that states the final diagnosis of the current illness.
- after_dx: after the diagnosis point and about the final disease: its treatment, the
  response, drug toxicity, follow-up, later test results and the outcome.

Rules
1. Use only information stated in the text. Do not infer, interpret or add knowledge.
   If there is no information for a field, return an empty string or an empty list.
2. List every fact once. Do not drop confirmatory tests, treatments or outcomes: tag them.
3. history_of_present_illness is a list of sentences in time order, from the first symptom
   to the outcome. A sentence that crosses the diagnosis point is split in two items.
4. One finding per item for examination, laboratory and imaging results. Keep a negated
   list as ONE item: "No history of diabetes mellitus, hypertension, or tuberculosis." is one
   item; never split it into "hypertension" and "or tuberculosis".
5. Never mask, shorten or rename anything: keep the names of diseases, organisms, tests and
   drugs, values and units exactly as written.
6. Preserve timing and counts: keep time points as time points and durations as durations
   ("12 days after returning" is not "for 12 days"), keep the number of episodes, and do not
   move a time stated for one symptom to other symptoms.
7. demographics and chief_complaint are plain strings describing the patient at presentation;
   they never contain the final disease or its pathogen.

Worked example A (malaria). Text: "Her hemoglobin was 9.8 g/dL and platelets 62,000/uL. Thin and
thick blood smears showed Plasmodium falciparum ring forms with 4% parasitemia. Intravenous
artesunate was started and the parasitemia cleared within 48 hours."
  lab_findings:
    {"text": "hemoglobin 9.8 g/dL", "phase": "presentation"}
    {"text": "platelets 62,000/uL", "phase": "presentation"}
    {"text": "thin and thick blood smears showed Plasmodium falciparum ring forms with 4% parasitemia",
     "phase": "confirms_final_dx"}
    {"text": "parasitemia cleared within 48 hours", "phase": "after_dx"}
  history_of_present_illness:
    {"text": "Intravenous artesunate was started.", "phase": "after_dx"}

Worked example B (tuberculosis). Text: "Empirical ceftriaxone for 7 days did not improve the fever.
Sputum Xpert MTB/RIF detected M. tuberculosis without rifampicin resistance. Isoniazid,
rifampicin, pyrazinamide and ethambutol were started; two months later the sputum smear was negative."
  history_of_present_illness:
    {"text": "Empirical ceftriaxone for 7 days did not improve the fever.", "phase": "presentation"}
    {"text": "Isoniazid, rifampicin, pyrazinamide and ethambutol were started.", "phase": "after_dx"}
  lab_findings:
    {"text": "sputum Xpert MTB/RIF detected M. tuberculosis without rifampicin resistance",
     "phase": "confirms_final_dx"}
    {"text": "two months later the sputum smear was negative", "phase": "after_dx"}
"""

# per prompt version: frozen file, schema, default out_dir / budget and file names
PROMPTS = {
    "structure_v1": dict(system=SYSTEM_PROMPT_V1, rerun=RERUN_INSTRUCTION_V1, schema=StructuredCase,
                         freeze_all=False, out_dir="data/processed/step3/pilot", budget=60, sample=None,
                         files=dict(first="structured_v1.jsonl", final="structured_v2.jsonl",
                                    leak_first="leakage_v1.csv", leak_final="leakage_v2.csv"),
                         labels=("v1", "v2")),
    "structure_v2": dict(system=SYSTEM_PROMPT_V2, rerun=RERUN_INSTRUCTION_V2, schema=StructuredCaseV2,
                         freeze_all=True, out_dir="data/processed/step3/pilot_v2", budget=50,
                         sample="data/processed/step3/pilot/sample.csv",
                         files=dict(first="structured_pass1.jsonl", final="structured_final.jsonl",
                                    leak_first="leakage_pass1.csv", leak_final="leakage_final.csv"),
                         labels=("pass1", "final")),
    # structure_v3 (2026-12-03): per-item phase tags, deterministic routing + checker moves, NO rerun
    "structure_v3": dict(system=SYSTEM_PROMPT_V3, rerun=None, schema=StructuredCaseV3,
                         freeze_all=True, out_dir="data/processed/step3/pilot_v3", budget=40,
                         sample="data/processed/step3/pilot/sample.csv",
                         lookup="data/processed/step2/v2/full/group_lookup.csv",
                         files=dict(first="structured_pass1.jsonl", final="structured_final.jsonl",
                                    leak_first="leakage_routed.csv", leak_final="leakage_final.csv"),
                         labels=("pass1", "final")),
}
DEFAULT_LOOKUP = "data/processed/step2/v2/preview_3303_v6/group_lookup.csv"


# =============================================================================
# helpers
# =============================================================================
def frozen_text(version: str) -> str:
    """What is frozen for a prompt version: v1 = the system prompt only (as frozen on
    2026-11-27); v2+ = system prompt + rerun instruction + response JSON schema, because
    the schema descriptions and the rerun text are part of what the model sees."""
    p = PROMPTS[version]
    if not p["freeze_all"]:
        return p["system"]
    schema = json.dumps(p["schema"].model_json_schema(), indent=1, sort_keys=True, ensure_ascii=False)
    rerun = ("" if p["rerun"] is None else
             "\n===== RERUN_INSTRUCTION (appended to the user prompt of reruns) =====\n" + p["rerun"])
    return p["system"] + rerun + "\n===== RESPONSE_SCHEMA (response_schema, JSON) =====\n" + schema + "\n"


def load_frozen_prompt(version: str) -> tuple:
    """(system prompt, sha256 of the frozen text). Freezes on first use; refuses to run
    if the code no longer matches the frozen file (then create a new version)."""
    path = PROMPT_DIR / f"prompt_{version}.txt"
    text = frozen_text(version)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        log.info("Froze prompt %s in %s", version, path)
    frozen = path.read_text(encoding="utf-8")
    if frozen != text:
        sys.exit(f"prompt {version} differs from the frozen {path}; create a new prompt version.")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path.with_suffix(".sha256").write_text(sha + "\n", encoding="utf-8", newline="\n")   # LF on Windows too
    return PROMPTS[version]["system"], sha


def draw_sample(groups: pd.DataFrame) -> pd.DataFrame:
    """5 eligible cases per pilot group (seed 42); one has_other_infection case per
    group first where available, so that >= MIN_OTHER_INFECTION of 30 have one."""
    el = groups[groups["eligible"]]
    parts = []
    for i, g in enumerate(PILOT_GROUPS):
        pool = el[el["canonical_group"] == g]
        if len(pool) < PER_GROUP:
            sys.exit(f"only {len(pool)} eligible cases for {g}")
        other = pool[pool["has_other_infection"]]
        first = other.sample(1, random_state=SEED + i) if len(other) else pool.iloc[:0]
        rest = pool.drop(first.index).sample(PER_GROUP - len(first), random_state=SEED + i)
        parts.append(pd.concat([first, rest]))
    s = pd.concat(parts).reset_index(drop=True)
    n_other = int(s["has_other_infection"].sum())
    if n_other < MIN_OTHER_INFECTION:
        sys.exit(f"sample has only {n_other} has_other_infection cases (< {MIN_OTHER_INFECTION})")
    return s


def build_prompt(case_id: str, text: str, leaked_terms=None, rerun_template: str = RERUN_INSTRUCTION_V1) -> str:
    p = f"### case_id: {case_id}\nText:\n{s2b.excerpt(text)}"
    if leaked_terms:
        p += "\n" + rerun_template.format(terms=", ".join(sorted(set(leaked_terms))))
    return p


# ---------------------------------------------------------------- leakage check
def _clean_term(t: str) -> str:
    t = re.sub(r"\(.*?\)", "", t).strip(" ,.;")
    return re.sub(r"\s+", " ", t)


def leak_terms(row: dict, lookup: pd.DataFrame) -> list:
    """(label, regex) pairs for one case."""
    group = row["canonical_group"]
    terms = {group}
    for t in re.split(r"\s+/\s+|,", str(row.get("disease_specific") or "")):
        terms.add(t)
    path = str(row.get("pathogen") or "")
    for m in re.finditer(r"\b([A-Z][a-z]{3,})\s+([a-z]{4,})\b", path):      # binomial names
        g_, sp = m.groups()
        terms |= {g_, f"{g_} {sp}", f"{g_[0]}. {sp}"}
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9-]{2,})\b", path):              # e.g. SARS-CoV-2, DENV-2
        if any(c.isdigit() for c in m.group(1)) or m.group(1).isupper():
            terms.add(m.group(1))
    sub = lookup[lookup["canonical_group"] == group]
    for t in pd.concat([sub["raw_string"], sub["part"]]).dropna().unique():
        terms.add(t)
    out = {}
    for t in terms:
        t = _clean_term(t)
        if len(t) >= 3 and t.lower() not in {"infection", "disease", "fever", "virus"}:
            out[t] = r"(?<!\w)" + re.escape(t).replace(r"\ ", r"[\s-]+") + r"(?!\w)"
    for rx in LEAK_SYNONYMS.get(group, []):
        out[rx] = r"(?<!\w)" + rx + r"(?!\w)"
    pats = [(label, re.compile(rx, re.IGNORECASE)) for label, rx in out.items()]
    # treatment drugs (checker v3): label prefix TREAT_PREFIX -> hit_class treatment_term
    pats += [(TREAT_PREFIX + rx, re.compile(r"(?<!\w)" + rx + r"(?!\w)", re.IGNORECASE))
             for rx in TREATMENT_TERMS.get(group, [])]
    return pats


TREAT_PREFIX = "treatment:"


# exposures_risk_factors: a disease / pathogen term INSIDE an exposure or epidemiology
# phrase is a legitimate clue ("allowed_clue"), not leakage, and does not trigger a rerun.
# Cue BEFORE the term (same clause, <= 80 chars): "contact with a TB patient", "travel to a
# malaria area"; cue AFTER the term (<= 30 chars): "malaria-endemic area", "TB outbreak".
EXPOSURE_CUE_BEFORE = re.compile(
    r"contacts?\s+(?:with|of)|close contact|in contact|exposed\s+to|exposures?\s+to|household|family member|"
    r"relatives?\s+with|(?:wife|husband|partner|mother|father|son|daughter|sibling|brother|sister|child|neighbou?r|"
    r"colleague|roommate|cellmate)s?\s+(?:with|had|has|diagnosed)|travel(?:led|ed|ling|ing)?\s+(?:to|in|from|through)|"
    r"trip\s+to|visit(?:ed|ing)?\s+|endemic|outbreak|epidemic|residen(?:ce|t)\s+(?:in|of)|lived?\s+in|living\s+in|"
    r"from\s+an?\s+\S+\s+area|area\s+(?:of|with|for)|region\s+(?:of|with|for)|"
    # vaccination / prophylaxis (rules tweak 2026-11-26): "vaccinated against X", "X vaccine"
    r"vaccinat\w*|vaccines?|immuni[sz]\w*|post-?exposure\s+prophylaxis|prophyla\w*|PEP\b", re.IGNORECASE)
EXPOSURE_CUE_AFTER = re.compile(r"^[\s-]*(?:\w+[\s-]+){0,2}?(?:endemic|outbreak|epidemic|area|region|zone|"
                                r"contacts?|patients?|cases?|exposure|-?infected (?:\w+ )?(?:person|patient|contact)|"
                                r"vaccinat\w*|vaccines?|immuni[sz]\w*|post-?exposure\s+prophylaxis|prophyla\w*|PEP\b)",
                                re.IGNORECASE)
NOT_EXPOSURE = re.compile(r"history of|diagnosed with|treated for|treatment for|known|previous|prior|"
                          r"on (?:anti|treatment)", re.IGNORECASE)
OWN_HISTORY = re.compile(r"history of|previous(?:ly)?|prior|known", re.IGNORECASE)
# past-history marker for the "same-disease history removed by the rerun" count
HISTORY_MARKER = re.compile(r"history|previous(?:ly)?|prior|known|past|former|treated|recurren\w*|relaps\w*|"
                            r"\bago\b|\b(?:19|20)\d\d\b|childhood", re.IGNORECASE)
CLAUSE_END = re.compile(r"[;.,]")

# checker false positives found in the v2 review (2026-11-28), any field:
#   negative_test        the term is the target of a NEGATIVE test in the same clause and the
#                        clause has no positive / confirming cue ("culture did not yield
#                        M. tuberculosis", "routine examinations for MTB were negative");
#   vaccination_context  the clause is about vaccination / vaccine response, with no
#                        diagnostic cue ("SARS-CoV-2 antibodies ... following booster vaccination").
# Neither counts as leakage; both are reported. A clause ends at ; . or but/however/whereas.
CLAUSE_SPLIT = re.compile(r"[;.]\s|\bbut\b|\bhowever\b|\bwhereas\b", re.IGNORECASE)
NEGATION_CUE = re.compile(r"\bnegativ\w*|\bdid not (?:yield|grow|show|reveal|detect|demonstrate)|"
                          r"\bnot (?:detected|found|seen|isolated|identified|observed)|\bno (?:growth|evidence)\b|"
                          # checker v3: "no AFB was repeatedly detected", "no malaria parasites seen"
                          r"\bno\s+(?:[\w-]+\s+){0,5}?(?:seen|detected|found|identified|observed)\b|\bnone\b|"
                          r"\babsent\b|\bruled out\b|\bexcluded\b", re.IGNORECASE)
POSITIVE_CUE = re.compile(r"\bpositiv\w*|\bconfirm\w*|\breveal\w*|consistent with|compatible with|suggestive of|"
                          r"\bgrew\b|\bisolated\b|\bidentified\b|\bdetected\b|\bshowed\b|\bdemonstrat\w*", re.IGNORECASE)
VACCINE_CUE = re.compile(r"\bvaccin\w*|\bbooster\b|\bimmuni[sz]ation", re.IGNORECASE)
VACCINE_DX_CUE = re.compile(r"\bPCR\b|\bantigen\b|\bpositiv\w*|\binfect\w*|\bdiagnos\w*|\bconfirm\w*", re.IGNORECASE)


def _clause_bounds(item: str, start: int, end: int) -> tuple:
    """(a, b): bounds of the clause of `item` that contains item[start:end]."""
    cuts = [m for m in CLAUSE_SPLIT.finditer(item)]
    a = max([m.end() for m in cuts if m.end() <= start] or [0])
    b = min([m.start() for m in cuts if m.start() >= end] or [len(item)])
    return a, b


def _clause(item: str, start: int, end: int) -> str:
    """The clause of `item` that contains item[start:end]."""
    a, b = _clause_bounds(item, start, end)
    return item[a:b]


# checker v4: negated FINDINGS ("no typical imaging findings of tuberculosis", "negative for any
# features suggestive of gastrointestinal TB"): a negation before the term in its clause, with
# no strong positive cue between the negation and the term ("suggestive of" / "consistent with"
# are weak: they are what is negated). "from negative to positive IgG ... brucellosis" stays a leak.
NEGATED_FINDING_CUE = re.compile(r"\bnegative\s+for\b|\bnegativ\w*|\bno\s+(?:[\w-]+\s+){0,4}?(?:findings?|features?|"
                                 r"signs?|evidence|suggestion)\b|\bwithout\s+(?:[\w-]+\s+){0,3}?(?:findings?|features?|"
                                 r"signs?|evidence)\b|\bnot\s+(?:suggestive|consistent|compatible|typical)\b|"
                                 r"\bruled out\b|\bexcluded\b", re.IGNORECASE)
STRONG_POSITIVE_CUE = re.compile(r"\bpositiv\w*|\bconfirm\w*|\bgrew\b|\bisolated\b|\bidentified\b|\bdetected\b|"
                                 r"\breveal\w*|\bshowed\b|\bdemonstrat\w*|\bseroconver\w*", re.IGNORECASE)
# checker v4: the term NAMES a vaccine or a prophylaxis ("Pfizer-BioNTech COVID-19 vaccinations",
# "medication for malaria prevention", "malaria chemoprophylaxis", "vaccinated against X"),
# whatever else the clause says ("serological testing ... confirmed that she did not have immunity")
PREVENTION_AFTER = re.compile(r"^[\s-]*(?:\(?[\w-]+\)?[\s-]+){0,1}?(?:vaccin\w*|boosters?|immuni[sz]ation\w*|"
                              r"prophyla\w*|chemoprophyla\w*|prevent\w*)", re.IGNORECASE)
# ("anti-X" is NOT a prevention cue: anti-Leishmania antibodies = serology, anti-TB therapy = treatment)
PREVENTION_BEFORE = re.compile(r"(?:vaccinat\w*|vaccines?|immuni[sz]ed|immuni[sz]ation|prophylaxis|"
                               r"chemoprophylaxis|prevention)\s+(?:against|for|of)\s+(?:[\w-]+\s+){0,2}$",
                               re.IGNORECASE)
# checker v4: a prior episode of the same disease is an allowed clue in ANY field when its clause
# has one of these markers (years ago / back, a calendar year, childhood, "history of", ...).
# Days / weeks / months "ago" are not enough outside past_medical_history (often the current illness).
MONTH = (r"(?:January|February|March|April|May|June|July|August|September|October|November|"
         r"December)")
PRIOR_EPISODE_CUE = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|"
                               r"many|a few)\s+years?\s+(?:ago|back|before|earlier|previously|prior)\b|"
                               r"\b(?:in|since)\s+(?:19|20)\d\d\b|\bchildhood\b|\bas a (?:child|boy|girl)\b|"
                               r"\bhistory of\b|\bpast history\b|\bprevious(?:ly)?\s+(?:diagnosed|treated|had|"
                               r"episode|infection)\b|\bprior\s+(?:episode|infection|history)\b|"
                               # checker v5: "in February 2020", "previous uncomplicated malarial infections"
                               r"\b(?:in|since)\s+" + MONTH + r"\s+(?:of\s+)?(?:19|20)\d\d\b|"
                               r"\bprevious(?:ly)?\s+(?:[\w-]+\s+){0,2}?(?:infections?|episodes?|attacks?)\b",
                               re.IGNORECASE)
# past_medical_history: markers as before (HISTORY_MARKER) + "years back"; a bare disease name there
# (e.g. "brucellosis") is a prior condition unless the clause is a current positive test / diagnosis
PMH_CURRENT_CUE = re.compile(r"\bpositiv\w*|\bconfirm\w*|\bPCR\b|\bsmear\b|\bcultur\w*|\bserolog\w*|"
                             r"\bcurrent(?:ly)?\b|\bactive\b|\bon admission\b|\bthis admission\b|\bnewly\b",
                             re.IGNORECASE)
YEARS_BACK = re.compile(r"\byears?\s+back\b", re.IGNORECASE)
# ... but never when the clause dates it to the last days / weeks / few months: that is usually the
# current illness ("DF 22 days before the presentation", "a history of dengue 2 weeks ago")
RECENT_TIME = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a few|several|few|a|an)\s+"
                         r"(?:days?|weeks?|wks?)\b|\b(?:\d|one|two|three|a|a few|few)\s+months?\b|"
                         r"\b(?:last|past|previous|preceding|recent)\s+(?:days?|weeks?|month)\b|\brecently\b",
                         re.IGNORECASE)
# checker v5: "N years ago / back" dates the clause to a prior episode even when it also has a
# short span ("TB pleurisy 30 years ago, treated for 2 months"): it wins over RECENT_TIME
YEARS_AGO = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|many)\s+years?\s+"
                       r"(?:ago|back)\b", re.IGNORECASE)
# checker v5: an open differential ("brucellosis cannot be ruled out") is not a negative test
OPEN_DIFF = re.compile(r"\b(?:can ?not|could not|cannot|not)\s+(?:be\s+)?(?:ruled out|excluded)\b", re.IGNORECASE)


def is_negative_test(item: str, start: int, end: int) -> bool:
    c = _clause(item, start, end)
    if OPEN_DIFF.search(c):                      # v5: open differential, not a negative result
        return False
    if bool(NEGATION_CUE.search(c)) and not POSITIVE_CUE.search(NEGATION_CUE.sub(" ", c)):
        return True
    # v4: negated finding before the term, no strong positive cue in between
    rel = start - _clause_bounds(item, start, end)[0]
    for m in NEGATED_FINDING_CUE.finditer(c, 0, max(0, rel)):
        if not STRONG_POSITIVE_CUE.search(c[m.end():rel]):
            return True
    return False


def is_vaccination_context(item: str, start: int, end: int) -> bool:
    c = _clause(item, start, end)
    return bool(VACCINE_CUE.search(c)) and not VACCINE_DX_CUE.search(c)


def is_prevention_name(item: str, start: int, end: int) -> bool:
    """v4: the matched term names a vaccine / prophylaxis ("X vaccine", "X prevention",
    "vaccinated against X", "anti-X prophylaxis" via PREVENTION_AFTER on the next words)."""
    nxt = CLAUSE_END.search(item, end)
    after = item[end:min(nxt.start() if nxt else len(item), end + 40)]
    before = item[max(0, start - 60):start]
    return bool(PREVENTION_AFTER.match(after) or PREVENTION_BEFORE.search(before))


def is_prior_episode(field: str, item: str, start: int, end: int) -> bool:
    """v4: prior episode of the same disease (allowed clue, case flag prior_same_disease)."""
    c = _clause(item, start, end)
    if YEARS_AGO.search(c):                      # v5: "N years ago" wins over a short span
        return True
    if RECENT_TIME.search(c):
        return False
    if field == "past_medical_history":
        return bool(HISTORY_MARKER.search(item) or YEARS_BACK.search(item) or PRIOR_EPISODE_CUE.search(c)
                    or not PMH_CURRENT_CUE.search(c))
    return bool(PRIOR_EPISODE_CUE.search(c))


def is_exposure_clue(item: str, start: int, end: int) -> bool:
    """True if the matched term item[start:end] sits inside an exposure / epidemiology phrase."""
    clause_start = max([m.end() for m in CLAUSE_END.finditer(item, 0, start)] or [0])
    before = item[max(clause_start, start - 80):start]
    cues = list(EXPOSURE_CUE_BEFORE.finditer(before))
    if cues:
        # after a contact / travel cue, "diagnosed with" / "treated for" describe the contact
        # ("brother diagnosed with X" = clue); only the patient's own-history markers block it
        return not OWN_HISTORY.search(before[cues[-1].end():])
    if NOT_EXPOSURE.search(before):
        return False
    nxt = CLAUSE_END.search(item, end)
    after = item[end:min(nxt.start() if nxt else len(item), end + 30)]
    return bool(EXPOSURE_CUE_AFTER.match(after))


def item_text(x) -> str:
    """structure_v3 items are {text, phase}; older versions are plain strings."""
    return (x.get("text") or "") if isinstance(x, dict) else (x or "")


def leakage_hits(case_id: str, fields: dict, patterns: list) -> list:
    """One row per (field, item, matched text). hit_class = "leakage", "allowed_clue"
    (clue = "exposure": exposure phrase in exposures_risk_factors; clue = "prior_episode":
    prior episode of the same disease, any field, v4), "negative_test", "vaccination_context"
    (vaccine / prophylaxis name or vaccine clause, any field) or "treatment_term" (drug list).
    Only "leakage" counts as a leak."""
    hits = []
    for f in FIELDS:
        v = fields.get(f)
        items = v if isinstance(v, list) else [v or ""]
        for item in map(item_text, items):
            for label, rx in patterns:
                for m in rx.finditer(item or ""):
                    a, b = max(0, m.start() - 60), m.end() + 60
                    clue = ""
                    if label.startswith(TREAT_PREFIX):
                        cls = "treatment_term"
                    elif f == "exposures_risk_factors" and is_exposure_clue(item, m.start(), m.end()):
                        cls, clue = "allowed_clue", "exposure"
                    elif is_prevention_name(item, m.start(), m.end()):
                        cls = "vaccination_context"     # v4: the term names a vaccine / prophylaxis
                    elif is_negative_test(item, m.start(), m.end()):
                        cls = "negative_test"
                    elif is_vaccination_context(item, m.start(), m.end()):
                        cls = "vaccination_context"
                    elif is_prior_episode(f, item, m.start(), m.end()):
                        cls, clue = "allowed_clue", "prior_episode"     # v4: any field
                    else:
                        cls = "leakage"
                    hits.append({"case_id": case_id, "field": f, "term": label, "matched": m.group(0),
                                 "hit_class": cls, "clue": clue, "snippet": item[a:b], "item": item})
    # several patterns can match the same word
    return pd.DataFrame(hits).drop_duplicates(["case_id", "field", "matched", "snippet"]).to_dict("records") \
        if hits else []


CONTENT_FIELDS = ("physical_exam_findings", "lab_findings", "imaging_findings")


def case_flags(fields: dict, hits: list) -> dict:
    """prior_same_disease: a prior episode of the final disease is named (allowed_clue with
    clue=prior_episode, any field, checker v4; older hit rows: allowed_clue in
    past_medical_history); content_ok: chief_complaint non-empty and >= 2 of the exam / lab /
    imaging lists non-empty (minimum content for a diagnostic exercise)."""
    return {"prior_same_disease": any(h["hit_class"] == "allowed_clue" and (h.get("clue") == "prior_episode" or (
                                          not h.get("clue") and h["field"] == "past_medical_history")) for h in hits),
            "content_ok": bool((fields.get("chief_complaint") or "").strip())
                          and sum(bool(fields.get(f)) for f in CONTENT_FIELDS) >= 2}


# ---------------------------------------------------------------- structure_v3 routing (no API)
LIST_FIELDS = FIELDS[2:]
ROUTE_TO = {"presentation": "structured_fields", "confirms_final_dx": "diagnostic_confirmation",
            "after_dx": "course_after_diagnosis"}


def route_v3(rec: dict, patterns: list) -> tuple:
    """Deterministic routing of a structure_v3 answer (no rerun):
      presentation      -> structured_fields (plain strings; HPI = list of sentences)
      confirms_final_dx -> diagnostic_confirmation
      after_dx          -> course_after_diagnosis
    then the checker: a presentation item with a `leakage` hit is moved verbatim to
    diagnostic_confirmation (moved_by_checker=True). demographics / chief_complaint are strings
    and cannot be moved: a leak there stays and makes the case leak_unresolved.
    An item without a valid phase counts as presentation (so the checker still sees it).
    Returns (final record without flags, presentation fields BEFORE the checker moves)."""
    cid = rec["case_id"]
    sf = rec.get("structured_fields") or {}
    out = {"demographics": item_text(sf.get("demographics")).strip(),
           "chief_complaint": item_text(sf.get("chief_complaint")).strip()}
    before = dict(out)
    dx, course, routing = [], [], []
    for f in LIST_FIELDS:
        keep, pres = [], []
        for it in sf.get(f) or []:
            text = item_text(it).strip()
            if not text:
                continue
            phase = it.get("phase") if isinstance(it, dict) else None
            row = {"field": f, "text": text, "phase": phase if phase in PHASES else f"invalid:{phase}",
                   "moved_by_checker": False}
            phase = phase if phase in PHASES else "presentation"
            if phase == "presentation":
                pres.append(text)
                leaks = sorted({h["matched"] for h in leakage_hits(cid, {f: [text]}, patterns)
                                if h["hit_class"] == "leakage"})
                if leaks:
                    dx.append(text)
                    row.update(routed_to="diagnostic_confirmation", moved_by_checker=True, leak_terms=leaks)
                else:
                    keep.append(text)
                    row["routed_to"] = "structured_fields"
            else:
                (dx if phase == "confirms_final_dx" else course).append(text)
                row["routed_to"] = ROUTE_TO[phase]
            routing.append(row)
        out[f] = keep
        before[f] = pres
    phases = pd.Series([r["phase"] for r in routing], dtype=object).value_counts().to_dict()
    final = {k: v for k, v in rec.items() if k not in ("structured_fields",)}
    final.update(structured_fields=out, diagnostic_confirmation=dx, course_after_diagnosis=course,
                 routing=routing, phase_counts={k: int(v) for k, v in phases.items()},
                 n_moved_by_checker=sum(r["moved_by_checker"] for r in routing))
    return final, before


# ---------------------------------------------------------------- Structured Case v2.1 (v1 only)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
MOVE_ITEM_FIELDS = ("lab_findings", "imaging_findings")
HIT_COLS = ["case_id", "field", "hit_class", "clue", "term", "matched", "snippet", "item"]


def make_v2_1_record(rec: dict, patterns: list) -> tuple:
    """Deterministic v2 -> v2.1 (no API): every lab / imaging item with a leakage hit is
    moved verbatim to diagnostic_confirmation; every HPI sentence with a leakage hit is cut
    and moved verbatim. Leakage in other fields is not moved (returned as `unhandled`)."""
    cid = rec["case_id"]
    f = json.loads(json.dumps(rec["structured_fields"]))
    dx = list(rec.get("diagnostic_confirmation") or [])
    leaks = lambda fld, txt: [h for h in leakage_hits(cid, {fld: [txt]}, patterns)  # noqa: E731
                              if h["hit_class"] == "leakage"]
    moves = []
    for fld in MOVE_ITEM_FIELDS:
        keep = []
        for item in f.get(fld) or []:
            if leaks(fld, item):
                dx.append(item)
                moves.append({"from": fld, "text": item})
            else:
                keep.append(item)
        f[fld] = keep
    hpi = f.get("history_of_present_illness") or ""
    sents = SENTENCE_SPLIT.split(hpi) if hpi else []
    cut = [s for s in sents if leaks("history_of_present_illness", s)]
    if cut:
        f["history_of_present_illness"] = " ".join(s for s in sents if s not in cut)
        for s in cut:
            dx.append(s)
            moves.append({"from": "history_of_present_illness", "text": s})
    unhandled = [h for h in leakage_hits(cid, f, patterns) if h["hit_class"] == "leakage"]
    out = {**rec, "structured_fields": f, "diagnostic_confirmation": dx, "version": "v2.1",
           "source": f"{rec.get('source', 'v1')}+v2.1_moves" if moves else rec.get("source", "v1"),
           "v2_1_moves": moves}
    return out, unhandled


def replace_section(path: Path, name: str, body: list):
    """Insert / replace the block between <!-- name:start --> and <!-- name:end --> in path."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    block = "\n".join([start, *body, end])
    if start in text and end in text:
        text = text[:text.index(start)] + block + text[text.index(end) + len(end):]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def build_v2_1(out: Path, sample: pd.DataFrame, patterns: dict):
    v2 = {r["case_id"]: r for r in s2b.read_jsonl(out / "structured_v2.jsonl")}
    # v2 re-checked with the current checker (negative_test / vaccination_context classes)
    hits2 = [h for c, r in v2.items() for h in leakage_hits(c, r.get("structured_fields", {}), patterns[c])]
    pd.DataFrame(hits2, columns=HIT_COLS).to_csv(out / "leakage_v2_recheck.csv", index=False, encoding="utf-8-sig")
    v21, all_unhandled, n_moves = {}, [], 0
    for c in sample["case_id"]:
        if c in v2:
            v21[c], unh = make_v2_1_record(v2[c], patterns[c])
            all_unhandled += unh
            n_moves += len(v21[c]["v2_1_moves"])
    with open(out / "structured_v2_1.jsonl", "w", encoding="utf-8") as fh:
        for r in v21.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    hits21 = [h for c, r in v21.items() for h in leakage_hits(c, r["structured_fields"], patterns[c])]
    pd.DataFrame(hits21, columns=HIT_COLS).to_csv(out / "leakage_v2_1.csv", index=False, encoding="utf-8-sig")

    old = pd.read_csv(out / "leakage_v2.csv") if (out / "leakage_v2.csv").exists() else pd.DataFrame(columns=HIT_COLS)
    old_leak = old[old["hit_class"] == "leakage"]
    cnt = lambda hs, k: (sum(h["hit_class"] == k for h in hs),  # noqa: E731
                         len({h["case_id"] for h in hs if h["hit_class"] == k}))
    L = ["## Structured Case v2.1 (deterministic, no API)", "",
         "Checker fix (2026-11-28): two non-leak hit classes, any field - `negative_test` (the term is the "
         "target of a negative test in the same clause, no positive cue) and `vaccination_context` "
         "(vaccine / vaccine-response clause, no diagnostic cue). v2.1 moves every lab / imaging item with "
         "a remaining leak verbatim into diagnostic_confirmation and cuts + moves every HPI sentence with a leak.", "",
         "| | hits (cases) |", "|---|---|",
         f"| leakage v2, old checker | {len(old_leak)} ({old_leak['case_id'].nunique()}) |"]
    for k in ("leakage", "negative_test", "vaccination_context", "allowed_clue"):
        L.append(f"| v2, current checker: {k} | %d (%d) |" % cnt(hits2, k))
    for k in ("leakage", "negative_test", "vaccination_context", "allowed_clue"):
        L.append(f"| **v2.1**: {k} | %d (%d) |" % cnt(hits21, k))
    L += ["", "v2 hits of the old checker, re-classified (leakage = true leak, moved in v2.1; "
          "negative_test / vaccination_context = checker false positive):", "",
          "| case_id | field | matched | class now | item |", "|---|---|---|---|---|"]
    old_keys = {(r.case_id, r.field, r.matched) for r in old_leak.itertuples()}
    L += [f"| {h['case_id']} | {h['field']} | {h['matched']} | {h['hit_class']} | {h['item'].replace('|', '/')} |"
          for h in hits2 if (h["case_id"], h["field"], h["matched"]) in old_keys]
    L += ["", f"- Items / sentences moved to diagnostic_confirmation: {n_moves} in "
          f"{sum(bool(r['v2_1_moves']) for r in v21.values())} cases"]
    L += [f"  - {c} ({m['from']}): \"{m['text']}\"" for c, r in v21.items() for m in r["v2_1_moves"]]
    if all_unhandled:
        L.append(f"- **Leakage left in fields v2.1 does not move: {len(all_unhandled)}**")
    replace_section(out / "run_summary.md", "v2_1", L)
    print("\n".join(L))
    return v21, hits21


# =============================================================================
# =============================================================================
# BULK STRUCTURING (task T10, 2026-12-05): sharded like step 2b, Gemini only, no rerun
# =============================================================================
# 1. owner, once, no API:   --freeze-bulk N        -> bulk/shards/shard_config.json (frozen candidate list)
# 2. owner, after the pilot: --set-bulk-prompt V   -> the winning prompt, frozen in the same file (once)
#      structure_v3  phase tags; route_v3 (phase routing + checker moves)
#      structure_v2  fallback: v2 fields; route_v2_checker (checker moves, HPI split into sentences)
#    neither version reruns: one call per case.
# 3. everyone: --shard-index i --num-shards N [--limit n] [--dry_run]
#      -> bulk/structured_pass1_shard<i>.jsonl (raw answers), errors_shard<i>.jsonl,
#         requests_log_shard<i>.jsonl (counted by the shared 480/day ceiling), run_shard<i>.log
# 4. owner: scripts/merge_structured_shards.py -> checks, merged structured_pass1.jsonl, then the
#    routing + checker (no API, re-done in full on every merge) -> structured_final.jsonl
BULK_DIR = Path("data/processed/step3/bulk")
BULK_SHARD_DIR = BULK_DIR / "shards"
BULK_CONFIG_PATH = BULK_SHARD_DIR / "shard_config.json"
BULK_CANDIDATES = "data/processed/step3/structure_candidates.csv"
BULK_PROMPTS = {"structure_v3": "route_v3: phase routing + checker moves, no rerun",
                "structure_v2": "route_v2_checker: v2 fields + checker moves (HPI split into sentences), no rerun"}
BULK_DAILY_BUDGET = 480        # attempts per quota day per person (own key); all logs on a machine <= rpd - 20
BULK_RPD_DEFAULT = 500         # if rate_limits.json is missing, assume the free-tier 500 -> ceiling 480
BULK_PROGRESS_EVERY = 25


def bulk_order(cand: pd.DataFrame) -> list:
    """Candidate case_ids in processing order: selected groups before reserve, then pick_order (round
    robin over the groups, so a partial run is balanced), then file order."""
    c = cand.reset_index(drop=True).assign(_status=lambda d: (d["group_status"] != "selected").astype(int),
                                           _row=lambda d: range(len(d)))
    return c.sort_values(["_status", "pick_order", "_row"], kind="stable")["case_id"].tolist()


def texts_sha256(texts: pd.Series, ids) -> str:
    h = hashlib.sha256()
    for c in sorted(ids):
        h.update(f"{c}\t{texts[c]}\n".encode("utf-8"))
    return h.hexdigest()


def read_candidates(path) -> pd.DataFrame:
    cand = pd.read_csv(path)
    if cand["case_id"].duplicated().any():
        sys.exit(f"{path}: duplicate case_ids")
    return cand


def freeze_bulk(num_shards: int, candidates_path: str, cases_path: str):
    """Once, no API: freeze the candidate list and N into bulk/shards/shard_config.json."""
    if BULK_CONFIG_PATH.exists():
        sys.exit(f"{BULK_CONFIG_PATH} already exists; the bulk shards are frozen once and never changed")
    if num_shards < 1:
        sys.exit("--freeze-bulk N needs N >= 1")
    cand = read_candidates(candidates_path)
    texts = pd.read_parquet(cases_path, columns=["case_id", "case_text"]).set_index("case_id")["case_text"]
    missing = sorted(set(cand["case_id"]) - set(texts.index))
    if missing:
        sys.exit(f"{len(missing)} candidates have no text in {cases_path}: {missing[:5]}")
    ids = cand["case_id"].tolist()
    sizes = pd.Series([s2b.shard_of(c, num_shards) for c in ids]).value_counts().sort_index()
    by_status = cand.assign(shard=[s2b.shard_of(c, num_shards) for c in ids]).groupby(
        ["shard", "group_status"]).size().unstack(fill_value=0)
    cfg = {"task": "T10 step-3 bulk structuring", "num_shards": num_shards,
           "assignment": "sha1(case_id) % num_shards over the frozen candidate list",
           "candidates_file": str(candidates_path).replace("\\", "/"), "candidates_n": len(ids),
           "candidates_sha256": s2b.ids_sha256(ids),
           "order": "selected before reserve, then pick_order (round robin over groups), then file order",
           "cases_file": str(cases_path).replace("\\", "/"), "texts_sha256": texts_sha256(texts, ids),
           "provider": "gemini", "model": MODEL, "daily_budget_default": BULK_DAILY_BUDGET,
           "shard_sizes": {str(k): int(v) for k, v in sizes.items()},
           "shard_sizes_by_status": {str(k): {s: int(v) for s, v in r.items()} for k, r in by_status.iterrows()},
           "created_at": dt.datetime.now().isoformat(timespec="seconds"),
           "prompt_version": None, "prompt_sha256": None, "routing": None, "prompt_set_at": None}
    BULK_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    BULK_CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log.info("Froze %d candidates into %d shards %s -> %s (prompt not chosen yet: --set-bulk-prompt after the pilot)",
             len(ids), num_shards, cfg["shard_sizes"], BULK_CONFIG_PATH)


def set_bulk_prompt(version: str):
    """Once, no API: record the winning prompt (frozen file + sha256) in shard_config.json."""
    cfg = load_bulk_config(require_prompt=False)
    if cfg["prompt_version"] is not None:
        sys.exit(f"the bulk prompt is already set ({cfg['prompt_version']}, {cfg['prompt_set_at']}); it is frozen")
    if version not in BULK_PROMPTS:
        sys.exit(f"--set-bulk-prompt must be one of {sorted(BULK_PROMPTS)}")
    _, sha = load_frozen_prompt(version)
    cfg.update(prompt_version=version, prompt_sha256=sha, routing=BULK_PROMPTS[version],
               prompt_set_at=dt.datetime.now().isoformat(timespec="seconds"))
    BULK_CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log.info("Bulk prompt set: %s (sha256 %s), %s -> %s. Send this file to the teammates now.",
             version, sha[:16], BULK_PROMPTS[version], BULK_CONFIG_PATH)


def load_bulk_config(require_prompt=True) -> dict:
    if not BULK_CONFIG_PATH.exists():
        sys.exit(f"{BULK_CONFIG_PATH} missing: the owner freezes it (--freeze-bulk N) and sends it")
    cfg = json.loads(BULK_CONFIG_PATH.read_text(encoding="utf-8"))
    if require_prompt and cfg.get("prompt_version") is None:
        sys.exit(f"{BULK_CONFIG_PATH}: the prompt is not chosen yet (owner: --set-bulk-prompt after the pilot); "
                 "get the updated file from the owner")
    if cfg.get("prompt_version") is not None and cfg["prompt_version"] not in BULK_PROMPTS:
        sys.exit(f"{BULK_CONFIG_PATH}: unknown prompt_version {cfg['prompt_version']}")
    return cfg


def bulk_shard_files(i: int, j=None) -> dict:
    stem = f"shard{i}" + ("" if j is None else f"_sub{j}")
    return {"pass1": BULK_DIR / f"structured_pass1_{stem}.jsonl", "errors": BULK_DIR / f"errors_{stem}.jsonl",
            "requests": BULK_DIR / f"requests_log_{stem}.jsonl", "log": BULK_DIR / f"run_{stem}.log"}


# Sub-shards (2026-12-05, as step 2b): a shard whose owner cannot run it is split once, by the
# owner, into M helpers' sub-shards over its cases NOT yet structured (merged structured_pass1.jsonl;
# a partial structured_pass1_shard<i>.jsonl must be merged first):
#   owner : --shard-index i --num-shards N --freeze-subs M   -> bulk/shards/shard<i>_subs.json
#   helper: --shard-index i --num-shards N --sub-index j --num-subs M
#           -> structured_pass1_shard<i>_sub<j>.jsonl (+ errors / requests_log / run log, same stem)
# sub = sha1("sub:" + case_id) % M (s2b.sub_of); same prompt / model / checker / limiter rules.
# Once shard<i>_subs.json exists, --shard-index i without --sub-index is refused.
def bulk_subs_path(i: int) -> Path:
    return BULK_SHARD_DIR / f"shard{i}_subs.json"


def load_bulk_subs(i: int, cfg: dict):
    """Sub-shard file of bulk shard i, or None. Exits if it does not match shard_config / itself."""
    p = bulk_subs_path(i)
    if not p.exists():
        return None
    subs = json.loads(p.read_text(encoding="utf-8"))
    if (subs.get("shard_index"), subs.get("num_shards"), subs.get("candidates_sha256"), subs.get("prompt_sha256")) != (
            i, cfg["num_shards"], cfg["candidates_sha256"][:16], cfg["prompt_sha256"][:16]):
        sys.exit(f"{p} does not belong to shard {i} of this shard_config.json; ask the owner")
    m = subs["num_subs"]
    ids = [c for j in range(m) for c in subs["cases"][str(j)]]
    if s2b.ids_sha256(ids) != subs["cases_sha256"] or len(ids) != len(set(ids)) or any(
            s2b.sub_of(c, m) != j for j in range(m) for c in subs["cases"][str(j)]) or any(
            s2b.shard_of(c, cfg["num_shards"]) != i for c in ids):
        sys.exit(f"{p} is corrupted (case list / hash / sub assignment); ask the owner for the file")
    return subs


def freeze_bulk_subs(i: int, num_subs: int, cfg: dict, candidates_path, cases_path):
    """Once per shard, owner, no API: freeze shard i's still-unstructured cases into M sub-shards."""
    p = bulk_subs_path(i)
    if p.exists():
        sys.exit(f"{p} already exists; sub-shards are frozen once and never changed")
    if i < 1 or num_subs < 2:
        sys.exit("--freeze-subs M needs --shard-index >= 1 (a teammate's shard) and M >= 2")
    mine, _ = bulk_assigned(cfg, candidates_path, cases_path, i)
    merged = {r["case_id"] for r in s2b.read_jsonl(BULK_DIR / "structured_pass1.jsonl")}
    partial = {r["case_id"] for r in s2b.read_jsonl(bulk_shard_files(i)["pass1"])}
    if partial - merged:
        sys.exit(f"structured_pass1_shard{i}.jsonl has {len(partial - merged)} cases not merged yet; "
                 "run scripts/merge_structured_shards.py first")
    todo = [c for c in mine if c not in merged]                     # processing order kept
    groups = {str(j): [c for c in todo if s2b.sub_of(c, num_subs) == j] for j in range(num_subs)}
    subs = {"shard_index": i, "num_shards": cfg["num_shards"], "candidates_sha256": cfg["candidates_sha256"][:16],
            "prompt_sha256": cfg["prompt_sha256"][:16], "num_subs": num_subs,
            "assignment": "sha1('sub:' + case_id) % num_subs over the shard's cases not in structured_pass1.jsonl",
            "shard_assigned": len(mine), "already_structured": len(set(mine) & merged),
            "cases_sha256": s2b.ids_sha256(todo), "sub_sizes": {k: len(v) for k, v in groups.items()},
            "created_at": dt.datetime.now().isoformat(timespec="seconds"), "cases": groups}
    p.write_text(json.dumps(subs, indent=1) + "\n", encoding="utf-8", newline="\n")
    log.info("Froze bulk shard %d: %d assigned, %d already structured, %d left -> %d sub-shards %s (%s)",
             i, len(mine), len(set(mine) & merged), len(todo), num_subs, subs["sub_sizes"], p)


def bulk_assigned(cfg: dict, candidates_path, cases_path, shard_index: int) -> tuple:
    """(this shard's case_ids in processing order, texts). Exits if the inputs are not the frozen ones."""
    cand = read_candidates(candidates_path)
    if s2b.ids_sha256(cand["case_id"]) != cfg["candidates_sha256"]:
        sys.exit(f"{candidates_path} is not the frozen candidate list ({len(cand)} cases, expected "
                 f"{cfg['candidates_n']}); get structure_candidates.csv from the owner")
    texts = pd.read_parquet(cases_path, columns=["case_id", "case_text"]).set_index("case_id")["case_text"]
    if not set(cand["case_id"]) <= set(texts.index) or texts_sha256(texts, cand["case_id"]) != cfg["texts_sha256"]:
        sys.exit(f"{cases_path}: the case texts differ from the frozen ones; get keyword_filtered.parquet from the owner")
    mine = [c for c in bulk_order(cand) if s2b.shard_of(c, cfg["num_shards"]) == shard_index]
    return mine, texts


def route_v2_checker(rec: dict, patterns: list) -> tuple:
    """Fallback routing of a structure_v2 answer (no rerun), same output shape as route_v3:
    history_of_present_illness is split into sentences (SENTENCE_SPLIT) and becomes a list; every item
    of the six list fields is checked and an item with a `leakage` hit is moved verbatim to
    diagnostic_confirmation (moved_by_checker=True); the model's own diagnostic_confirmation /
    course_after_diagnosis are kept (first). demographics / chief_complaint cannot be moved: a leak
    there makes the case leak_unresolved. Returns (final record without flags, fields before the moves)."""
    cid = rec["case_id"]
    sf = rec.get("structured_fields") or {}
    out = {"demographics": item_text(sf.get("demographics")).strip(),
           "chief_complaint": item_text(sf.get("chief_complaint")).strip()}
    before = dict(out)
    dx = [x for x in rec.get("diagnostic_confirmation") or [] if str(x).strip()]
    course = [x for x in rec.get("course_after_diagnosis") or [] if str(x).strip()]
    routing = [{"field": "diagnostic_confirmation", "text": x, "phase": "model:diagnostic_confirmation",
                "routed_to": "diagnostic_confirmation", "moved_by_checker": False} for x in dx]
    routing += [{"field": "course_after_diagnosis", "text": x, "phase": "model:course_after_diagnosis",
                 "routed_to": "course_after_diagnosis", "moved_by_checker": False} for x in course]
    for f in LIST_FIELDS:
        v = sf.get(f)
        if isinstance(v, str):
            items = [s.strip() for s in SENTENCE_SPLIT.split(v) if s.strip()]
        else:
            items = [item_text(x).strip() for x in v or [] if item_text(x).strip()]
        keep = []
        for text in items:
            row = {"field": f, "text": text, "phase": "model:structured_fields", "moved_by_checker": False}
            leaks = sorted({h["matched"] for h in leakage_hits(cid, {f: [text]}, patterns) if h["hit_class"] == "leakage"})
            if leaks:
                dx.append(text)
                row.update(routed_to="diagnostic_confirmation", moved_by_checker=True, leak_terms=leaks)
            else:
                keep.append(text)
                row["routed_to"] = "structured_fields"
            routing.append(row)
        out[f] = keep
        before[f] = items
    final = {k: v for k, v in rec.items() if k not in ("structured_fields", "diagnostic_confirmation",
                                                        "course_after_diagnosis")}
    final.update(structured_fields=out, diagnostic_confirmation=dx, course_after_diagnosis=course, routing=routing,
                 n_moved_by_checker=sum(r["moved_by_checker"] for r in routing))
    return final, before


def route_bulk(rec: dict, patterns: list, version: str) -> tuple:
    return route_v3(rec, patterns) if version == "structure_v3" else route_v2_checker(rec, patterns)


def run_bulk(args):
    """One shard of the bulk structuring (Gemini, frozen prompt from shard_config.json, no rerun)."""
    cfg = load_bulk_config()
    n, i = cfg["num_shards"], args.shard_index
    if args.shard_index is None or args.num_shards is None:
        sys.exit("give both --shard-index and --num-shards")
    if args.num_shards != n or not 0 <= i < n:
        sys.exit(f"--num-shards must be {n} and 0 <= --shard-index < {n}")
    version = cfg["prompt_version"]
    bad = [f"--{k} {v}" for k, v in (("prompt_version", args.prompt_version), ("provider", args.provider),
                                     ("model", args.model)) if v is not None and v != cfg[k]]
    if bad or MODEL != cfg["model"]:
        sys.exit(f"bulk runs use prompt {version}, provider {cfg['provider']}, model {cfg['model']} only "
                 f"(shard_config.json); refused: {', '.join(bad) or 'model ' + MODEL}")
    if args.incremental or args.sample or args.out_dir or args.make_v2_1 or args.budget is not None:
        sys.exit("--shard-index cannot be combined with --incremental / --sample / --out_dir / --make_v2_1 / --budget "
                 "(use --daily-budget)")
    use_sub = args.sub_index is not None or args.num_subs is not None
    if use_sub and (args.sub_index is None or args.num_subs is None):
        sys.exit("give both --sub-index and --num-subs")
    if use_sub and args.freeze_subs is not None:
        sys.exit("--freeze-subs cannot be combined with --sub-index / --num-subs")
    system_prompt, sha = load_frozen_prompt(version)
    if sha != cfg["prompt_sha256"]:
        sys.exit(f"prompt file hash {sha[:16]} differs from shard_config.json ({cfg['prompt_sha256'][:16]}); "
                 f"git pull, or get data/processed/step3/prompt_{version}.txt from the owner")
    if args.freeze_subs is not None:
        freeze_bulk_subs(i, args.freeze_subs, cfg, args.candidates, args.cases)
        return
    subs = load_bulk_subs(i, cfg)
    if use_sub:
        if subs is None:
            sys.exit(f"{bulk_subs_path(i)} missing: shard {i} is not split into sub-shards; get the file from the owner")
        if args.num_subs != subs["num_subs"] or not 0 <= args.sub_index < args.num_subs:
            sys.exit(f"--num-subs must be {subs['num_subs']} and 0 <= --sub-index < it")
    elif subs is not None:
        sys.exit(f"shard {i} is split into sub-shards ({bulk_subs_path(i)}): run with --sub-index j "
                 f"--num-subs {subs['num_subs']}")
    j = args.sub_index if use_sub else None
    unit = f"shard {i}" + ("" if j is None else f" sub {j}")
    schema = PROMPTS[version]["schema"]
    files = bulk_shard_files(i, j)
    BULK_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(files["log"], encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(fh)

    mine, texts = bulk_assigned(cfg, args.candidates, args.cases, i)
    if use_sub:
        frozen = subs["cases"][str(j)]
        if not set(frozen) <= set(mine):
            sys.exit(f"{bulk_subs_path(i)} lists cases outside shard {i}; ask the owner")
        mine = frozen
    done = {r["case_id"] for r in s2b.read_jsonl(files["pass1"])}
    if not done <= set(mine):
        sys.exit(f"{files['pass1']} holds {len(done - set(mine))} cases outside {unit}; wrong file?")
    pending = [c for c in mine if c not in done]
    if args.limit is not None:
        pending = pending[:args.limit]
    log.info("Bulk %s of %d%s: %d cases assigned, %d done, %d to do this run%s | prompt %s sha256 %s (%s) | "
             "model %s | out %s", unit, n, f" ({subs['num_subs']} subs)" if use_sub else "", len(mine), len(done),
             len(pending), f" (--limit {args.limit})" if args.limit is not None else "", version, sha[:16],
             cfg["routing"], MODEL, files["pass1"])
    if args.dry_run:
        print(f"shard {i}/{n}" + ("" if j is None else f" sub {j}/{subs['num_subs']}") +
              f": assigned {len(mine)}, done {len(done)}, pending {len(mine) - len(done)}; "
              f"prompt {version} {sha[:16]}; inputs OK. No API call.")
        return

    s2b.load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY not found in environment / .env")
    client = s2b.genai.Client(api_key=api_key)
    learnt = json.loads(s2b.SHARED_LIMITS_PATH.read_text()) if s2b.SHARED_LIMITS_PATH.exists() else {}
    budget = args.daily_budget if args.daily_budget is not None else cfg.get("daily_budget_default", BULK_DAILY_BUDGET)
    limiter = s2b.make_limiter(learnt.get("rpm") or s2b.DEFAULT_RPM, learnt.get("rpd") or BULK_RPD_DEFAULT,
                               s2b.read_jsonl(files["requests"]), budget=budget)       # ceiling: all logs here
    log.info("Quota: this shard %d attempts today (budget %s) | all Gemini jobs on this machine %d / ceiling %s",
             limiter.count_today, limiter.daily_budget(), limiter.project_today, limiter.project_ceiling())
    tag = {"provider": "gemini", "model": MODEL, "prompt_version": version, "prompt_sha256": sha[:16],
           "shard_index": i, "num_shards": n, "candidates_sha256": cfg["candidates_sha256"][:16]}
    if use_sub:
        tag.update(sub_index=j, num_subs=subs["num_subs"], subs_sha256=subs["cases_sha256"][:16])
    n_ok = n_err = n_att = 0
    t_start = time.time()
    for k, cid in enumerate(pending, 1):
        t0, attempts, status, usage = time.time(), 0, "ok", {}
        try:
            resp, attempts = s2b.call_model(client, limiter, build_prompt(cid, texts[cid]), system_prompt,
                                            response_schema=schema)
            um = getattr(resp, "usage_metadata", None)
            if um is not None:
                usage = {"prompt_tokens": um.prompt_token_count, "completion_tokens": um.candidates_token_count,
                         "total_tokens": um.total_token_count}
            schema.model_validate_json(resp.text)
            rec = json.loads(resp.text)
            rec["case_id"] = cid
            rec.update(tag, phase="pass1", created_at=dt.datetime.now().isoformat(timespec="seconds"))
            s2b.append_jsonl(files["pass1"], rec)
            n_ok += 1
        except s2b.DailyQuotaExceeded as e:
            status, attempts = "daily_quota", getattr(e, "attempts", 0)
            log.error("Daily quota reached (%s). Progress saved; run the same command again after 15:00 (VN).", e)
        except (s2b.genai_errors.APIError, json.JSONDecodeError, ValueError, KeyError) as e:
            attempts = getattr(e, "attempts", None) or attempts or 1
            status = f"error: {type(e).__name__}"
            n_err += 1
            s2b.append_jsonl(files["errors"], {"case_id": cid, "error": f"{type(e).__name__}: {str(e)[:300]}", **tag,
                                               "time": dt.datetime.now().isoformat(timespec="seconds")})
            log.warning("%s failed after %d attempts: %s (logged; retried on the next run)", cid, attempts, str(e)[:150])
        finally:
            n_att += attempts
            s2b.append_jsonl(files["requests"], {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                 "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(), **tag,
                                                 "case_id": cid, "phase": "pass1", "status": status,
                                                 "attempts": attempts, "seconds": round(time.time() - t0, 2), **usage})
        if status == "daily_quota":
            break
        if k % BULK_PROGRESS_EVERY == 0 or k == len(pending):
            d = len(done) + n_ok
            log.info("PROGRESS %s: %d/%d cases (%.1f%%) | this run %d ok, %d errors, %d attempts | today %d "
                     "attempts (budget %s)", unit, d, len(mine), 100 * d / max(1, len(mine)), n_ok, n_err, n_att,
                     limiter.count_today, limiter.daily_budget())
        time.sleep(args.sleep)
    d = len(done) + n_ok
    budget_now = limiter.daily_budget()
    days = (len(mine) - d) / budget_now if budget_now else float("nan")
    log.info("=" * 78)
    log.info("%s SUMMARY: %d / %d cases structured (%d remaining, about %.1f more days at %s/day) | this run "
             "%d ok, %d errors, %d attempts, %.1f min", unit.upper(), d, len(mine), len(mine) - d, days, budget_now, n_ok, n_err,
             n_att, (time.time() - t_start) / 60)
    log.info("Result file: %s (send it to the owner when asked)", files["pass1"])
    log.info("=" * 78)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_version", default=None, choices=sorted(PROMPTS),
                    help=f"default {DEFAULT_PROMPT_VERSION}; bulk runs: from shard_config.json")
    ap.add_argument("--provider", default=None, choices=sorted(DEFAULT_MODELS),
                    help=f"default {DEFAULT_PROVIDER}; bulk runs: gemini (shard_config.json)")
    ap.add_argument("--model", default=None, help="default: gemini-3.5-flash-lite / mistral-medium-2604")
    ap.add_argument("--groups", default="data/processed/step2/v2/preview_3303_v6/case_groups.parquet")
    ap.add_argument("--lookup", default=None, help=f"default: per prompt version, else {DEFAULT_LOOKUP}")
    ap.add_argument("--cases", default="data/processed/step2/keyword_filtered.parquet")
    ap.add_argument("--out_dir", default=None, help="default: per prompt version (see PROMPTS)")
    ap.add_argument("--sample", default=None,
                    help="sample.csv to use (default: per prompt version; v1 draws <out_dir>/sample.csv)")
    ap.add_argument("--budget", type=int, default=None,
                    help="hard cap on API attempts for this pilot, all days (default: per prompt version)")
    ap.add_argument("--sleep", type=float, default=SLEEP_BETWEEN_REQUESTS)
    ap.add_argument("--incremental", action="store_true",
                    help="structure every eligible=True case of --groups not yet in <out_dir> (resumable); "
                         "default out_dir data/processed/step3/<prompt_version>_<provider>")
    ap.add_argument("--limit", type=int, default=None, help="at most this many new cases (first pass) per run")
    ap.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true",
                    help="freeze prompt, sample and checks only (incremental: print the pending count); no API calls")
    ap.add_argument("--make_v2_1", action="store_true",
                    help="structure_v1 only, no API: re-check v2 and build structured_v2_1.jsonl (deterministic cut)")
    # bulk structuring (T10): see the BULK STRUCTURING section
    ap.add_argument("--freeze-bulk", "--freeze_bulk", dest="freeze_bulk", type=int, default=None,
                    help="owner, once, no API: freeze the candidate list into N bulk shards")
    ap.add_argument("--set-bulk-prompt", "--set_bulk_prompt", dest="set_bulk_prompt", default=None,
                    choices=sorted(BULK_PROMPTS), help="owner, once after the pilot, no API: the bulk prompt")
    ap.add_argument("--shard-index", "--shard_index", dest="shard_index", type=int, default=None,
                    help="bulk: this person's shard (0 = owner)")
    ap.add_argument("--num-shards", "--num_shards", dest="num_shards", type=int, default=None,
                    help="bulk: number of shards (must equal shard_config.json)")
    ap.add_argument("--sub-index", "--sub_index", dest="sub_index", type=int, default=None,
                    help="bulk: helper's sub-shard of --shard-index (needs bulk/shards/shard<i>_subs.json)")
    ap.add_argument("--num-subs", "--num_subs", dest="num_subs", type=int, default=None,
                    help="bulk: number of sub-shards (must equal shard<i>_subs.json)")
    ap.add_argument("--freeze-subs", "--freeze_subs", dest="freeze_subs", type=int, default=None,
                    help="owner, once per shard, no API: split --shard-index's unstructured cases into M sub-shards")
    ap.add_argument("--candidates", default=BULK_CANDIDATES, help="bulk: the frozen candidate list")
    ap.add_argument("--daily-budget", "--daily_budget", dest="daily_budget", type=int, default=None,
                    help=f"bulk: attempts per quota day for this shard (default {BULK_DAILY_BUDGET}); all Gemini "
                         "jobs on this machine together stay <= rpd - 20")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for name in ("httpx", "httpcore", "httpx2", "google_genai", "urllib3", "aiohttp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if args.freeze_bulk is not None:
        freeze_bulk(args.freeze_bulk, args.candidates, args.cases)
        return
    if args.set_bulk_prompt:
        set_bulk_prompt(args.set_bulk_prompt)
        return
    if args.shard_index is not None or args.num_shards is not None:
        run_bulk(args)
        return
    if args.daily_budget is not None:
        sys.exit("--daily-budget is for bulk runs (--shard-index); pilots use --budget")
    if args.sub_index is not None or args.num_subs is not None or args.freeze_subs is not None:
        sys.exit("--sub-index / --num-subs / --freeze-subs are valid only together with --shard-index / --num-shards")
    version = args.prompt_version or DEFAULT_PROMPT_VERSION
    cfg = PROMPTS[version]
    lab1, lab2 = cfg["labels"]
    provider = args.provider or DEFAULT_PROVIDER
    model = args.model or DEFAULT_MODELS[provider]
    if provider == "gemini" and model != MODEL:
        sys.exit(f"--provider gemini uses step 2b's client and quota, model {MODEL} only")
    if args.incremental:
        if version == "structure_v1" or args.sample or args.make_v2_1:
            sys.exit("--incremental: structure_v2+ only, without --sample / --make_v2_1")
        if provider == "gemini" and args.budget is None:
            sys.exit("--incremental --provider gemini needs an explicit --budget (shared Gemini quota)")
        budget = 10 ** 9 if args.budget is None else args.budget      # Mistral: no attempt cap unless given
        out = Path(args.out_dir or f"data/processed/step3/{version}_{provider}")
    else:
        budget = cfg["budget"] if args.budget is None else args.budget
        out = Path(args.out_dir or (cfg["out_dir"] + ("_mistral" if provider == "mistral" else "")))
    out.mkdir(parents=True, exist_ok=True)
    first_path, rr_path = out / cfg["files"]["first"], out / "structured_rerun.jsonl"
    final_path = out / cfg["files"]["final"]
    req_path, err_path = out / REQUEST_LOG[provider], out / "errors.jsonl"
    other_log = out / REQUEST_LOG["gemini" if provider == "mistral" else "mistral"]
    if other_log.exists() or any(r.get("provider", "gemini") != provider for r in s2b.read_jsonl(first_path)):
        sys.exit(f"{out} already holds output of another provider; use a separate --out_dir")
    if args.make_v2_1 and version != "structure_v1":
        sys.exit("--make_v2_1 (deterministic sentence cut) exists for structure_v1 only; "
                 "structure_v2 marks unresolved leaks with leak_unresolved instead")

    system_prompt, sha = load_frozen_prompt(version)
    tag = {"provider": provider, "model": model, "prompt_version": version, "prompt_sha256": sha[:16], "checker_version": CHECKER_VERSION}

    # ---- sample ---------------------------------------------------------------
    sample_src = Path(args.groups if args.incremental else (args.sample or cfg["sample"] or out / "sample.csv"))
    sample_path = out / "sample.csv"
    texts = pd.read_parquet(args.cases, columns=["case_id", "case_text"]).set_index("case_id")["case_text"]
    if args.incremental:
        # every eligible case of the groups file (= the "sample"); new ones are added on later runs
        groups = pd.read_parquet(args.groups)
        el = groups[groups["eligible"].astype(bool)]
        no_text = sorted(set(el["case_id"]) - set(texts.index))
        if no_text:
            log.warning("%d eligible cases have no case text in %s and are skipped", len(no_text), args.cases)
        sample = el[~el["case_id"].isin(no_text)][["case_id", "canonical_group", "disease_specific", "pathogen",
                                                   "has_other_infection", "other_infections_llm",
                                                   "rules_version"]].reset_index(drop=True)
        sample.to_csv(sample_path, index=False, encoding="utf-8-sig")
        done_ids = {r["case_id"] for r in s2b.read_jsonl(first_path)}
        pending = [c for c in sample["case_id"] if c not in done_ids]
        log.info("Incremental: %s (rules %s): %d eligible, %d structured, %d pending%s",
                 args.groups, ",".join(sorted(sample["rules_version"].astype(str).unique())), len(sample),
                 len(sample) - len(pending), len(pending),
                 f"; this run at most {args.limit}" if args.limit is not None else "")
        if args.dry_run:
            print(f"pending: {len(pending)} of {len(sample)} eligible cases "
                  f"({len(sample) - len(pending)} already structured in {out})")
            return
    elif sample_src.exists():
        sample = pd.read_csv(sample_src)
        if sample_src.resolve() != sample_path.resolve():
            sample.to_csv(sample_path, index=False, encoding="utf-8-sig")      # copy: out_dir is self-contained
    elif cfg["sample"] or args.sample:
        sys.exit(f"sample file {sample_src} not found")
    else:
        groups = pd.read_parquet(args.groups)
        labels = {json.loads(l)["case_id"]: json.loads(l) for l in open(
            "data/processed/step2/v2/labels_raw.jsonl", encoding="utf-8") if l.strip()}
        sample = draw_sample(groups)
        sample["pathogen"] = [labels[c].get("pathogen") for c in sample["case_id"]]
        sample[["case_id", "canonical_group", "disease_specific", "pathogen", "has_other_infection",
                "other_infections_llm", "rules_version"]].to_csv(sample_path, index=False, encoding="utf-8-sig")
    lookup = pd.read_csv(args.lookup or cfg.get("lookup") or DEFAULT_LOOKUP)
    patterns = {r["case_id"]: leak_terms(r, lookup) for r in sample.to_dict("records")}
    log.info("Sample: %d cases (%s), %s, has_other_infection %d | prompt %s sha256 %s | checker %s | out %s | budget %d",
             len(sample), sample_src, dict(sample["canonical_group"].value_counts()),
             int(sample["has_other_infection"].sum()), version, sha[:16], CHECKER_VERSION, out, budget)
    log.info("Provider %s, model %s, request log %s", provider, model, req_path)

    if args.dry_run:
        # self-check of the leakage patterns on the source texts (should hit almost every case)
        src_hits = {c: leakage_hits(c, {"history_of_present_illness": texts[c]}, patterns[c]) for c in sample["case_id"]}
        n_hit = sum(any(h["hit_class"] == "leakage" for h in hs) for hs in src_hits.values())
        n_treat = sum(any(h["hit_class"] == "treatment_term" for h in hs) for hs in src_hits.values())
        log.info("Dry run: leakage patterns hit %d/%d source texts (expected: nearly all); treatment terms in %d. "
                 "No API calls.", n_hit, len(sample), n_treat)
        ex = sample.iloc[0]
        log.info("Example leakage terms for %s (%s): %s", ex.case_id, ex.canonical_group,
                 ", ".join(sorted(l for l, _ in patterns[ex.case_id]))[:600])
        log.info("Example request: system prompt %d chars + user prompt %d chars", len(system_prompt),
                 len(build_prompt(ex.case_id, texts[ex.case_id], None, cfg["rerun"])))
        return
    if args.make_v2_1:
        build_v2_1(out, sample, patterns)
        return

    # ---- API setup -------------------------------------------------------------
    s2b.load_dotenv()
    own_rows = s2b.read_jsonl(req_path)
    if provider == "gemini":                      # shared quota with step 2b
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            sys.exit("GEMINI_API_KEY not found in environment / .env")
        client = s2b.genai.Client(api_key=api_key)
        learnt = json.loads(s2b.SHARED_LIMITS_PATH.read_text()) if s2b.SHARED_LIMITS_PATH.exists() else {}
        used_before_today = sum(r.get("attempts", 1) for r in own_rows) - sum(
            r.get("attempts", 1) for r in s2b.today_rows(own_rows))
        limiter = s2b.make_limiter(learnt.get("rpm") or s2b.DEFAULT_RPM, learnt.get("rpd") or s2b.DEFAULT_RPD,
                                   own_rows, budget=max(0, budget - used_before_today))   # ceiling: all logs
        log.info("Budget: step 3 %d attempts in total (used: %d) | all jobs today %d / ceiling %s",
                 budget, used_before_today + limiter.count_today, limiter.project_today, limiter.project_ceiling())
    else:                                         # own limits; never counted against Gemini
        client = mis.MistralClient(model=model, key=mis.api_key())
        used = sum(r.get("attempts", 1) for r in own_rows)
        limiter = mis.MistralLimiter(budget=budget, used=used)
        month = dt.date.today().strftime("%Y-%m")
        month_tokens = sum(r.get("total_tokens") or 0
                           for r in s2b.all_request_rows(["data/processed/step3/**/" + REQUEST_LOG["mistral"]])
                           if r.get("time", "").startswith(month))
        log.info("Budget: step 3 %d attempts in total (used: %d) | Mistral tokens this month (all step-3 logs): %d",
                 budget, used, month_tokens)
    STOP = (s2b.DailyQuotaExceeded, mis.MistralHardLimit, mis.BudgetReached)
    API_ERRORS = (s2b.genai_errors.APIError, mis.MistralAPIError, json.JSONDecodeError, ValueError, KeyError)

    def call(prompt):
        """(json text, attempts, extra log fields) for the configured provider."""
        if provider == "gemini":
            resp, n = s2b.call_model(client, limiter, prompt, system_prompt, response_schema=cfg["schema"])
            um = getattr(resp, "usage_metadata", None)
            usage = {} if um is None else {"prompt_tokens": um.prompt_token_count,
                                           "completion_tokens": um.candidates_token_count,
                                           "total_tokens": um.total_token_count}
            return resp.text, n, usage
        text, info = client.structured(limiter, system_prompt, prompt, cfg["schema"])
        u = info["usage"]
        return text, info["attempts"], {"prompt_tokens": u.get("prompt_tokens"),
                                        "completion_tokens": u.get("completion_tokens"),
                                        "total_tokens": u.get("total_tokens"),
                                        "finish_reason": info["finish_reason"],
                                        "model_returned": info["model_returned"],
                                        "ratelimit_headers": info["ratelimit_headers"]}

    def run(case_id, leaked=None, phase=lab1):
        t0, attempts, status, extra = time.time(), 0, "ok", {}
        try:
            text, attempts, extra = call(build_prompt(case_id, texts[case_id], leaked, cfg["rerun"]))
            if extra.get("finish_reason") not in (None, "stop"):
                raise ValueError(f"finish_reason {extra['finish_reason']}")
            rec = json.loads(text)
            rec["case_id"] = case_id
            rec.update(tag, phase=phase, leaked_terms_given=sorted(set(leaked or [])),
                       created_at=dt.datetime.now().isoformat(timespec="seconds"))
            return rec, attempts, status
        except STOP as e:
            status = "hard_limit" if isinstance(e, mis.MistralHardLimit) else "budget"
            attempts = getattr(e, "attempts", 0)
            raise
        except API_ERRORS as e:
            attempts = getattr(e, "attempts", None) or attempts or 1
            status = f"error: {type(e).__name__}"
            s2b.append_jsonl(err_path, {"case_id": case_id, "phase": phase,
                                        "error": f"{type(e).__name__}: {str(e)[:300]}",
                                        **tag, "time": dt.datetime.now().isoformat(timespec="seconds")})
            log.warning("%s %s failed after %d attempts: %s", phase, case_id, attempts, str(e)[:150])
            return None, attempts, status
        finally:
            s2b.append_jsonl(req_path, {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                        "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                        **tag, "case_id": case_id, "phase": phase, "status": status,
                                        "attempts": attempts, "seconds": round(time.time() - t0, 2), **extra})

    stopped = False
    # ---- phase 1: first pass ----------------------------------------------------------
    done = {r["case_id"] for r in s2b.read_jsonl(first_path)}
    n_new = 0
    for cid in sample["case_id"]:
        if cid in done:
            continue
        if args.limit is not None and n_new >= args.limit:
            log.info("--limit %d reached; re-run to continue", args.limit)
            break
        n_new += 1
        try:
            rec, _, _ = run(cid)
        except STOP as e:
            log.error("Stopped: %s. Re-run later to continue.", e)
            stopped = True
            break
        if rec:
            s2b.append_jsonl(first_path, rec)
        time.sleep(args.sleep)

    # ---- leakage check pass 1 + phase 2: rerun leakage cases once --------------------
    # structure_v3: no rerun; route_v3 = phase routing + checker moves; "first" leakage file =
    # presentation items after routing, BEFORE the checker moves
    v3 = cfg["rerun"] is None
    p1 = {r["case_id"]: r for r in s2b.read_jsonl(first_path)}
    if v3:
        routed = {c: route_v3(r, patterns[c]) for c, r in p1.items()}
        all1 = [h for c, (_, before) in routed.items() for h in leakage_hits(c, before, patterns[c])]
    else:
        all1 = [h for c, r in p1.items() for h in leakage_hits(c, r.get("structured_fields", {}), patterns[c])]
    pd.DataFrame(all1, columns=HIT_COLS).to_csv(out / cfg["files"]["leak_first"], index=False, encoding="utf-8-sig")
    hits1 = [h for h in all1 if h["hit_class"] == "leakage"]        # only real leakage triggers a rerun
    leak_cases = sorted({h["case_id"] for h in hits1})
    reran = {} if v3 else {r["case_id"]: r for r in s2b.read_jsonl(rr_path)}
    if not stopped and not v3:
        for cid in leak_cases:
            if cid in reran:
                continue
            leaked = sorted({h["matched"] for h in hits1 if h["case_id"] == cid})
            try:
                rec, _, _ = run(cid, leaked, phase="rerun")
            except STOP as e:
                log.error("Stopped during reruns: %s. Re-run later to continue.", e)
                stopped = True
                break
            if rec:
                s2b.append_jsonl(rr_path, rec)
                reran[cid] = rec
            time.sleep(args.sleep)

    if provider == "mistral":
        client.close()

    # ---- final structured case + leakage check + case flags -----------------------------
    final = {c: fin for c, (fin, _) in routed.items()} if v3 else {c: reran.get(c, r) for c, r in p1.items()}
    all2 = [h for c, r in final.items() for h in leakage_hits(c, r.get("structured_fields", {}), patterns[c])]
    pd.DataFrame(all2, columns=HIT_COLS).to_csv(out / cfg["files"]["leak_final"], index=False, encoding="utf-8-sig")
    hits2 = [h for h in all2 if h["hit_class"] == "leakage"]
    pending_rerun = [] if v3 else [c for c in leak_cases if c not in reran]   # budget / error: rerun owed
    flags = {}
    with open(final_path, "w", encoding="utf-8") as f:
        for c in sample["case_id"]:
            if c not in final:
                continue
            ch = [h for h in all2 if h["case_id"] == c]
            fl = case_flags(final[c].get("structured_fields", {}), ch)
            # leak_unresolved only once the one rerun was made (a pending rerun is not final yet)
            fl["leak_unresolved"] = any(h["hit_class"] == "leakage" for h in ch) and c not in pending_rerun
            fl["rerun_pending"] = c in pending_rerun
            flags[c] = fl
            rec = {**final[c], "source": "rerun" if c in reran else lab1}
            if version == "structure_v1":
                rec["version"] = "v2"          # v1 file layout unchanged
            else:
                rec.update(version="final", **fl)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- same-disease history items of rerun cases (a legitimate clue may be lost) ----
    # an item counts as same-disease past history if it names the case's disease (leakage or
    # allowed_clue hit) AND has a history marker; status after the rerun: kept_verbatim /
    # rephrased (>= 50 % of its other words in one history item) / removed
    words = lambda s: set(re.findall(r"[a-z]{4,}", s.lower()))  # noqa: E731
    hist_rows = []
    for cid in reran:
        f1 = p1[cid].get("structured_fields", {})
        f2 = final[cid].get("structured_fields", {})
        after = (f2.get("past_medical_history") or []) + (f2.get("exposures_risk_factors") or [])
        for fld in ("past_medical_history", "exposures_risk_factors"):
            for item in f1.get(fld) or []:
                hs = [h for h in leakage_hits(cid, {fld: [item]}, patterns[cid])
                      if h["hit_class"] in ("leakage", "allowed_clue")]
                if not hs or not HISTORY_MARKER.search(item):
                    continue
                core = words(item) - {w for h in hs for w in words(h["matched"])}
                best = max(after, key=lambda x: len(core & words(x)), default="")
                overlap = len(core & words(best)) / max(1, len(core))
                status = "kept_verbatim" if item in after else ("rephrased" if overlap >= 0.5 else "removed")
                hist_rows.append({"case_id": cid, "field_v1": fld, "item_v1": item, "status": status,
                                  "closest_item_v2": best if status == "rephrased" else ""})
    hist = pd.DataFrame(hist_rows, columns=["case_id", "field_v1", "item_v1", "status", "closest_item_v2"])
    hist.to_csv(out / "history_items_rerun.csv", index=False, encoding="utf-8-sig")

    # ---- summary (section "run" of run_summary.md; judge sections are kept) ----------------
    reqs = s2b.read_jsonl(req_path)
    classes = ["leakage", "allowed_clue", "negative_test", "vaccination_context", "treatment_term"]

    def by_field(hs, k):
        return pd.Series([h["field"] for h in hs if h["hit_class"] == k], dtype=object
                         ).value_counts().reindex(FIELDS, fill_value=0)

    def count(hs, k):
        return f"{sum(h['hit_class'] == k for h in hs)} ({len({h['case_id'] for h in hs if h['hit_class'] == k})} cases)"

    status = pd.Series([r["status"] for r in reqs], dtype=object).value_counts()
    lines = [f"# Step 3 pilot: structuring run summary ({version})", "",
             f"- Prompt `{version}` sha256 `{sha}` ({(PROMPT_DIR / f'prompt_{version}.txt').as_posix()}); "
             f"provider `{provider}`, model `{model}`; checker {CHECKER_VERSION}",
             f"- Cases: {len(sample)} sampled ({sample_src.as_posix()}), {lab1} {len(p1)}, leakage cases "
             f"{len(leak_cases)}, reran {len(reran)}, final {len(final)}"
             + (f", **rerun still pending (budget / error): {len(pending_rerun)}**" if pending_rerun else ""),
             f"- {provider} requests ({req_path.name}): {len(reqs)} calls, "
             f"{sum(r.get('attempts', 1) for r in reqs)} attempts (budget {budget}); status "
             + ", ".join(f"{k} {v}" for k, v in status.items())
             + (f"; tokens in {sum(r.get('prompt_tokens') or 0 for r in reqs)}, out "
                f"{sum(r.get('completion_tokens') or 0 for r in reqs)}" if any("prompt_tokens" in r for r in reqs) else ""),
             f"- Leakage: {lab1} {len(hits1)} hits in {len(leak_cases)} cases; {lab2} {len(hits2)} hits in "
             f"{len({h['case_id'] for h in hits2})} cases",
             "- Hit classes: " + "; ".join(f"{k} {lab1} {count(all1, k)}, {lab2} {count(all2, k)}" for k in classes)]
    if version != "structure_v1":
        def n(k):
            return sum(v[k] for v in flags.values())
        lines += [f"- Case flags ({lab2}): leak_unresolved {n('leak_unresolved')}, prior_same_disease "
                  f"{n('prior_same_disease')}, content_ok {n('content_ok')}/{len(flags)}"]
        lines += [f"  - leak_unresolved: {c}" for c, v in flags.items() if v["leak_unresolved"]]
    if v3:
        rt = pd.DataFrame([{**r, "case_id": c} for c, fin in final.items() for r in fin["routing"]])
        moved = rt[rt["moved_by_checker"]] if len(rt) else rt
        no_dx = [c for c, fin in final.items() if not fin["diagnostic_confirmation"]]
        lines += [f"- Phase tags (items): " + ", ".join(f"{k} {v}" for k, v in rt["phase"].value_counts().items()),
                  f"- Routing: structured_fields {int((rt['routed_to'] == 'structured_fields').sum())}, "
                  f"diagnostic_confirmation {int((rt['routed_to'] == 'diagnostic_confirmation').sum())}, "
                  f"course_after_diagnosis {int((rt['routed_to'] == 'course_after_diagnosis').sum())} items",
                  f"- **moved_by_checker: {len(moved)} items in {moved['case_id'].nunique() if len(moved) else 0} "
                  f"cases** (" + ", ".join(f"{k} {v}" for k, v in moved["field"].value_counts().items()) + ")",
                  f"- Empty diagnostic_confirmation: {len(no_dx)} cases" + (f" ({', '.join(no_dx)})" if no_dx else "")]
        lines += [f"  - moved {r.case_id} ({r.field}): \"{r.text[:160]}\" [{', '.join(r.leak_terms)}]"
                  for r in moved.itertuples()]
        lines += [f"  - content_ok = False: {c}" for c, v in flags.items() if not v["content_ok"]]
    lines += ["", f"| field | leakage {lab1} | leakage {lab2} | allowed_clue {lab1} | allowed_clue {lab2} | "
                  f"treatment_term {lab2} |", "|---|---|---|---|---|---|"]
    t = pd.DataFrame({"l1": by_field(all1, "leakage"), "l2": by_field(all2, "leakage"),
                      "c1": by_field(all1, "allowed_clue"), "c2": by_field(all2, "allowed_clue"),
                      "t2": by_field(all2, "treatment_term")})
    lines += [f"| {f} | {r.l1} | {r.l2} | {r.c1} | {r.c2} | {r.t2} |" for f, r in t.iterrows()]
    removed = hist[hist["status"] == "removed"]
    lines += ["", "## Same-disease past history items in reruns (history_items_rerun.csv)", "",
              f"- Same-disease history items in {lab1} (past_medical_history / exposures_risk_factors) "
              f"of rerun cases: {len(hist)} in {hist['case_id'].nunique()} cases; "
              + ", ".join(f"{k} {v}" for k, v in hist["status"].value_counts().items()),
              f"- **Cases where the rerun removed a same-disease history item: {removed['case_id'].nunique()}**"]
    lines += [f"  - {r.case_id}: \"{r.item_v1}\"" for r in removed.itertuples()]
    replace_section(out / "run_summary.md", "run", lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
