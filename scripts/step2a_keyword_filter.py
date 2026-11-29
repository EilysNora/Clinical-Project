"""
STEP 2A - Broad keyword filter for infectious-disease cases (course pipeline,
box 2: "MultiCaRe (93k) -> broad keyword filter (~28k)").

Recall-oriented: a case is kept if its title or case_text mentions ANY
infection-related term or common pathogen name (INFECTION_TERMS /
PATHOGEN_TERMS below). Precision is handled later by the LLM label extraction
(step2b), so the term list is deliberately broad.

The quality rules are imported unchanged from step 1 v3.1
(scripts/step1_filter_multicare_v3_1.py), so both steps use identical rules:
  - non-case titles (symposium, review of, epidemiology, cohort, ...)
  - veterinary (non-human) patients
  - no patient-style opening in the first 400 characters (v3.1 rule)
  - fewer than 150 words
  - duplicate case_text

Outputs (in --out_dir):
  keyword_filtered.parquet   case_id, article_id, title, case_text, n_words,
                             matched_terms (first matched terms, for auditing)
  keyword_filter_counts.csv  number of cases after each stage
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

# step-1 rules are reused, not copied (single source of truth)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_filter_multicare_v3_1 as step1  # noqa: E402

# =============================================================================
# TERM LISTS  (edit here)
# Each entry is a regular expression, matched case-insensitively with word
# boundaries. Entries in CASE_SENSITIVE_TERMS are matched case-sensitively
# (acronyms such as HIV would otherwise match inside other words / "hiv" in
# unrelated tokens).
# =============================================================================
INFECTION_TERMS = [
    r"infections?", r"infectious", r"infected",
    r"sepsis", r"septic",
    r"febrile", r"fevers?",
    r"bacteri(?:a|al|um|emia|aemia)",
    r"virus(?:es)?", r"viral", r"viremia", r"viraemia",
    r"fung(?:al|us|i|emia|aemia)", r"mycos(?:is|es)",
    r"parasites?", r"parasitic", r"parasitaemia", r"parasitemia",
    r"protozoa(?:n|l)?", r"helminths?", r"helminthic", r"helminthiasis",
    r"culture grew", r"blood cultures?",
    r"PCR (?:was |were )?positive", r"positive PCR",
    r"serolog(?:y|ical|ic)",
    r"antibiotics?", r"antivirals?", r"antifungals?", r"antiparasitics?",
    r"anthelmint(?:h)?ics?",
]

PATHOGEN_TERMS = [
    # bacteria
    r"mycobacteri(?:um|a|al)", r"salmonella", r"leptospira", r"brucella",
    r"burkholderia", r"rickettsia(?:l)?", r"orientia", r"staphylococc(?:us|i|al)",
    r"streptococc(?:us|i|al)", r"klebsiella", r"pseudomonas", r"escherichia",
    r"e\. coli", r"enterococc(?:us|i)", r"acinetobacter", r"enterobacter",
    r"haemophilus", r"neisseria", r"listeria", r"legionella", r"clostridi(?:um|oides)",
    r"treponema", r"borrelia", r"bartonella", r"coxiella", r"nocardia",
    r"actinomyces", r"vibrio", r"shigella", r"campylobacter", r"yersinia",
    r"francisella", r"chlamydia", r"mycoplasma", r"tuberculosis", r"leprosy",
    # fungi
    r"cryptococc(?:us|al|osis)", r"talaromyces", r"candida", r"candidiasis",
    r"aspergill(?:us|osis)", r"histoplasm(?:a|osis)", r"mucor(?:mycosis)?",
    r"pneumocystis", r"coccidioid(?:es|omycosis)", r"blastomyc(?:es|osis)",
    r"sporothri(?:x|chosis)",
    # parasites
    r"plasmodium", r"malaria", r"leishmania(?:sis)?", r"schistosom(?:a|iasis)",
    r"strongyloides", r"entamoeba", r"amoebi?(?:c|asis)", r"amebi?(?:c|asis)",
    r"toxoplasm(?:a|osis)", r"trypanosom(?:a|iasis)", r"echinococc(?:us|osis)",
    r"taenia", r"cysticerc(?:us|osis)", r"giardia", r"cryptosporidi(?:um|osis)",
    r"fasciola", r"filaria(?:l|sis)?", r"ascaris", r"toxocara", r"naegleria",
    r"acanthamoeba",
    # viruses / viral diseases
    r"dengue", r"zika", r"chikungunya", r"rabies", r"hepatitis", r"herpes",
    r"cytomegalovirus", r"epstein-barr", r"varicella", r"measles", r"influenza",
    r"covid(?:-19)?", r"sars-cov-2", r"encephalitis", r"meningitis",
    r"typhoid", r"typhus", r"melioidosis", r"leptospirosis", r"brucellosis",
    r"scrub typhus", r"cholera", r"tetanus", r"diphtheria", r"pertussis",
]

CASE_SENSITIVE_TERMS = [r"HIV", r"AIDS", r"CMV", r"EBV", r"HSV", r"VZV", r"HBV",
                        r"HCV", r"TB", r"MRSA"]

log = logging.getLogger("step2a")


def build_regex():
    ci = "|".join(INFECTION_TERMS + PATHOGEN_TERMS)
    cs = "|".join(CASE_SENSITIVE_TERMS)
    return re.compile(rf"(?<!\w)(?:(?i:{ci})|{cs})(?!\w)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="data/processed/step2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = []

    def stage(name, frame):
        stages.append({"stage": name, "n_cases": len(frame)})
        log.info("%-40s %6d", name, len(frame))

    # ---- load (same flattening as step 1) -----------------------------------
    df = step1.load_cases(Path(args.data_dir))
    stage("All MultiCaRe cases", df)

    # ---- broad keyword filter ------------------------------------------------
    rx = build_regex()
    df["matched_terms"] = [
        ", ".join(sorted({m.group(0).lower() for m in rx.finditer(t + " \n " + x)})[:10])
        for t, x in zip(df["title"], df["case_text"])]
    df = df[df["matched_terms"] != ""]
    stage("Keyword match (title or text)", df)

    # ---- step-1 quality rules (unchanged, from v3.1) --------------------------
    df = df[df["title"].apply(step1.non_case_title).isna()]
    stage("- non-case titles removed", df)
    vet = [step1.looks_veterinary(t, x) for t, x in zip(df["title"], df["case_text"])]
    df = df[[v is None for v in vet]]
    stage("- veterinary cases removed", df)
    df = df[df["case_text"].apply(step1.has_patient_opening)]
    stage("- no patient opening removed", df)
    df["n_words"] = df["case_text"].str.split().str.len()
    df = df[df["n_words"] >= step1.MIN_WORDS]
    stage(f"- shorter than {step1.MIN_WORDS} words removed", df)
    norm = df["case_text"].str.lower().str.split().str.join(" ")
    df = df.assign(_n=norm).sort_values("case_id").drop_duplicates("_n").drop(columns="_n")
    stage("- duplicate case_text removed", df)

    cols = ["case_id", "article_id", "title", "case_text", "n_words", "matched_terms"]
    df[cols].reset_index(drop=True).to_parquet(out_dir / "keyword_filtered.parquet", index=False)
    pd.DataFrame(stages).to_csv(out_dir / "keyword_filter_counts.csv", index=False)
    log.info("Articles in output: %d", df["article_id"].nunique())
    log.info("Wrote %s", (out_dir / "keyword_filtered.parquet").resolve())


if __name__ == "__main__":
    main()
