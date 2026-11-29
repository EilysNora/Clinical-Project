"""
STEP 1 (v3.1) - Filter MultiCaRe into a tropical / infectious disease sub-dataset.

v3.1 = v3 with a less strict "no_patient_opening" rule (see PATIENT_OPENING_RE);
all other rules are identical to v3.

v3 = v2 + fixes from the manual review of 90 v2 confident cases
(70 yes / 15 partial / 5 no). v1 and v2 are kept unchanged.
  v3.1 Free-living amoebae (Naegleria, Acanthamoeba, Balamuthia, PAM / GAE) are
       not amoebiasis -> excluded, drop_reason=free_living_amoeba.
  v3.2 Decoy rule only applies when the title does NOT name the assigned
       disease; "lymphoma" and "sarcoidosis" removed from the decoys.
  v3.3 Stronger non-case filter: more non-case title terms (excluded), and a
       patient-style opening is required in the first 400 characters
       (failures -> maybe.parquet, maybe_reason=no_patient_opening).
  v3.4 Class "japanese encephalitis" dropped (drop_reason=class_dropped).
  v3.5 Column multi_patient flags texts describing several patients.
  v3.6 Report against the manual v2 labels (review_sample_v2_labeled.csv).

--- v2 description ---

v2 changes the v1 rules after a manual review of 90 v1 cases (rabies 0/5,
tuberculosis 1/5, japanese encephalitis 1/5 correct). v1 is kept unchanged in
step1_filter_multicare.py.

Changes compared to v1 (numbers refer to the review feedback):
  1. Title rule   - "confident" only if the assigned disease is named in the
                    article title; otherwise the case goes to maybe.parquet.
  2. Non-case     - drop texts that do not read like a patient case, and titles
                    of symposia / reviews / epidemiological studies.
  3. Veterinary   - drop non-human patients.
  4. Negation     - mentions followed by a negative result in the same sentence
                    are ignored.
  5. Non-diagnostic mentions - rabies prophylaxis / vaccination and
                    "history of / previous / prior / past" are ignored.
  6. Tuberculosis - the bare abbreviation "TB" is removed ("TB CT" = total-body CT).
  7. Decoys       - a competing non-target diagnosis in the title moves the case
                    to maybe.parquet.
  8. "amoebic liver abscess" is renamed "amoebiasis" with broader synonyms.
  9. Every removed case gets a drop_reason and is saved in excluded.parquet.
 10. article_id is kept in every output (cases of one article must stay in the
     same split in step 3).

Pipeline (each case is assigned to exactly one output):
  raw dictionary hit -> scoring -> [excluded rules, in order] -> dedup
  -> [no patient opening -> maybe] -> [decoy in title (no target in title) -> maybe]
  -> [no title match -> maybe] -> confident

Outputs (in --out_dir):
  candidates.parquet  confident cases
  maybe.parquet       cases to verify later (column maybe_reason)
  excluded.parquet    removed cases (column drop_reason)
  disease_counts.csv  v2 confident | v3 confident | maybe | excluded by reason
  review_sample.csv   5 random confident cases per disease (random_state=42)
  image_list.csv      image files of confident + maybe cases (column subset)
  review90_v3_status.csv  (only if --labeled_review exists) fate of the
                      manually reviewed v2 cases under v3
"""

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

# =============================================================================
# DISEASE DICTIONARY  (edit here)
# canonical name -> synonyms, clinical names and pathogen names.
# Case-insensitive, whole-word matching, except for entries written fully in
# upper case (acronyms), which are matched case-sensitively.
# =============================================================================
DISEASES = {
    "dengue": ["dengue", "DENV", "breakbone fever"],
    "malaria": ["malaria", "malarial", "plasmodium", "falciparum", "vivax",
                "knowlesi", "plasmodium ovale", "plasmodium malariae"],
    "leptospirosis": ["leptospirosis", "leptospira", "leptospiral",
                      "weil's disease", "weil disease", "weil syndrome"],
    "scrub typhus": ["scrub typhus", "tsutsugamushi", "orientia"],
    "typhoid fever": ["typhoid", "paratyphoid", "enteric fever",
                      "salmonella typhi", "salmonella paratyphi", "s. typhi",
                      "serovar typhi", "serotype typhi"],
    "melioidosis": ["melioidosis", "pseudomallei"],
    "brucellosis": ["brucellosis", "brucella", "malta fever", "undulant fever"],
    # v2: bare "TB" removed (matched "TB CT" = total-body CT and "TB-DNA" test
    # names). "MTB" is kept: it only abbreviates M. tuberculosis.
    "tuberculosis": ["tuberculosis", "tuberculous", "mycobacterium tuberculosis",
                     "tuberculoma", "MTB", "pott's disease", "pott disease",
                     "scrofula"],
    "chikungunya": ["chikungunya", "CHIKV"],
    "zika": ["zika", "ZIKV"],
    "japanese encephalitis": ["japanese encephalitis", "JEV"],
    "rabies": ["rabies", "rabid", "lyssavirus", "hydrophobia"],
    "leishmaniasis": ["leishmaniasis", "leishmania", "leishmanial",
                      "kala-azar", "kala azar"],
    "schistosomiasis": ["schistosomiasis", "schistosoma", "schistosomal",
                        "bilharzia", "bilharziasis"],
    "strongyloidiasis": ["strongyloidiasis", "strongyloides", "stercoralis"],
    # v2: was "amoebic liver abscess"; amoebic colitis / ameboma were labelled
    # by reviewers as genuine amoebiasis, so the class is widened.
    "amoebiasis": ["amoebiasis", "amebiasis", "amoebic", "amebic", "ameboma",
                   "amoeboma", "entamoeba histolytica", "e. histolytica"],
    "cryptococcosis": ["cryptococcosis", "cryptococcus", "cryptococcal",
                       "cryptococcoma"],
    "talaromycosis": ["talaromycosis", "talaromyces", "marneffei",
                      "penicilliosis"],
}

# Competing diagnoses that are NOT target classes. If one is named in the
# title (non-negated, so "tuberculosis mimicking lymphoma" does not count) the
# title is probably about that disease -> case goes to maybe.parquet.
# v3: applied only when the title does NOT also name the assigned disease
# (co-infections / comorbidities named together with the target stay
# confident). "lymphoma" and "sarcoidosis" were removed: they are mostly the
# underlying condition ("cryptococcal meningoencephalitis in patients with
# mantle cell lymphoma"), not a competing infectious diagnosis.
DECOYS = ["west nile", "murine typhus", "rickettsiosis", "rickettsia",
          "rickettsial", "cat scratch", "cat-scratch", "bartonella", "nocardia",
          "nocardiosis", "histoplasmosis", "histoplasma", "pneumocystis"]

# v3.1: free-living amoebae cause amoebic meningoencephalitis / keratitis, a
# different disease from (Entamoeba) amoebiasis, but match "amoebic". A
# non-negated mention in the title or text of an amoebiasis case -> excluded.
# Negated mentions ("Naegleria PCR was negative") do not trigger the rule.
FREE_LIVING_AMOEBA = ["naegleria", "primary amoebic meningoencephalitis",
                      "primary amebic meningoencephalitis", "acanthamoeba",
                      "balamuthia", "granulomatous amoebic encephalitis",
                      "granulomatous amebic encephalitis"]

# v3.4: classes removed from the target set (too few genuine cases). They stay
# in DISEASES so their cases are not silently relabelled to another class.
DROPPED_CLASSES = ["japanese encephalitis"]

# Mentions inside these phrases are not diagnoses (item 5). The regex is
# searched around the mention; if the mention lies inside a match it is ignored.
NON_DIAGNOSTIC_CONTEXT = {
    "rabies": [
        r"(?:anti-?\s?)rabies(?:\s+\w+)?",
        r"rabies\s+(?:\w+\s+)?vaccin\w*",
        r"rabies\s+(?:\w+\s+)?(?:immuno)?globulins?",
        r"rabies\s+(?:immune\s+globulin|immuni[sz]ation\w*|prophyla\w*|PEP)",
        r"post-?\s?exposure\s+(?:\w+\s+){0,2}prophyla\w*",
        r"(?:pre|post)-?\s?exposure\s+rabies",
    ],
}

# =============================================================================
# NEGATION / NON-DIAGNOSTIC RULES
# =============================================================================
NEG_WINDOW = 60      # characters before the mention (cut at sentence boundary)
PRE_NEGATIONS = [
    # negation (v1)
    "negative for", "ruled out", "rule out", "rule-out", "r/o", "excluded",
    "exclusion of", "to exclude", "no evidence of", "no sign of", "no signs of",
    "no features of", "absence of", "without", "free of", "denied", "denies",
    "unlikely", "not consistent with", "not suggestive of", "nor",
    # "the disease is not the real diagnosis"
    "mimicking", "mimic", "mimics", "masquerading as", "misdiagnosed as",
    "simulating", "mistaken for", "presenting as", "differentiation from",
    "differentiated from", "distinguished from",
    # v2 item 5: past / previous disease is not the current diagnosis
    "history of", "previous", "previously", "prior", "past",
]

# v2 item 4: negative result in the SAME SENTENCE after the mention.
# Guards added (documented data decisions):
#   - "HIV-negative", "culture-negative", "Vi-negative" are attributes, not
#     negations of the mention  -> "negative" directly after a hyphen or after
#     "HIV" is ignored;
#   - "CHIKV IgM was positive but negative for dengue" -> the window is cut at
#     a contrast word (but / while / whereas / however / although);
#   - if "positive" / "confirmed" / "grew" occurs before the negation word,
#     the sentence is reporting a positive finding for this mention.
POST_NEGATION_RE = re.compile(
    r"(?<!-)(?<!HIV )(?<!hiv )\bnegative\b|\bruled out\b|\bexcluded\b|"
    r"\bunlikely\b|\bnot detected\b", re.IGNORECASE)
POST_CUT_RE = re.compile(r"\b(?:but|while|whereas|however|although)\b|[.!?](?:\s|$)|\n",
                         re.IGNORECASE)
POST_POSITIVE_RE = re.compile(r"\b(?:positive|confirmed|grew|isolated|identified)\b",
                              re.IGNORECASE)
POST_MAX_CHARS = 250

# =============================================================================
# CASE-LEVEL FILTERS
# =============================================================================
# item 2: a patient case normally states an age or a presentation verb.
AGE_RE = re.compile(r"\b(?:\d{1,3}|[a-z]+(?:-[a-z]+)?)[- ](?:year|yr|month|week|day)s?[- ]old\b",
                    re.IGNORECASE)
PRESENTATION_RE = re.compile(r"\b(?:presented|admitted|was referred)\b", re.IGNORECASE)

# item 2: titles of non-case articles. Data decision: "review of" is ignored in
# "... and review of the literature" (a very common case-report title), and the
# softer terms are ignored when the title explicitly says it reports a case.
# v3.3a: more study-type terms. Like the v2 terms they are ignored when the
# title explicitly reports a case ("... : a case report"), except "symposium"
# and "case study of ... district/region/province/hospital" (a health-system
# case study, not a patient).
NON_CASE_TITLE_RE = re.compile(
    r"symposium|case study of .*\b(?:district|region|province|hospital)\b|"
    r"review of(?!\s+(?:the\s+)?(?:\w+\s+)?literature)|epidemiolog|surveillance|incidence|"
    r"evaluation|implementation|prevalence|risk factors|cohort|training|"
    r"retrospective analysis|outbreak among",
    re.IGNORECASE)
HARD_NON_CASE_TITLE_RE = re.compile(r"symposium|case study of", re.IGNORECASE)
CASE_REPORT_TITLE_RE = re.compile(r"\bcase report|\bcase of\b|\ba case\b|\bcase series\b|\breport of\b",
                                  re.IGNORECASE)

# item 3: non-human patient. Animal words count only when the animal looks like
# the patient: not when it bit / scratched the (human) patient, is the owner's
# pet, or "canine" refers to a tooth.
ANIMAL_RE = re.compile(r"\b(?:feline|canine|cats?|dogs?|horses?|cattle|veterinary)\b",
                       re.IGNORECASE)
ANIMAL_AFTER_EXEMPT = re.compile(
    r"^\W*(?:\w+\W+)?(?:bites?|bitten|scratch\w*|owners?|exposure|contacts?|"
    r"teeth|tooth|fossa|space|eminence)", re.IGNORECASE)
ANIMAL_BEFORE_EXEMPT = re.compile(
    r"(?:bitten by|bite from|bites? of|scratched by|contact with|exposure to|"
    r"his|her|their|pet|own(?:ed|s)?)\s+(?:an?\s+|the\s+)?(?:\w+\s+)?$",
    re.IGNORECASE)
VET_HEAD_CHARS = 300
# In the first 300 chars of the TEXT, animal words are very often exposures of a
# human patient ("contact with sheep and cattle", "bitten by a street dog",
# "a 75 year old cattle farmer"); v2-first-run dropped ~10 human cases this way.
# So in the text we only accept patterns where the animal IS the patient:
# "<age> ... dog/cat/..." or typical veterinary signalment words.
# The gap between age and animal may not contain a human word ("a 5-year-old
# child was bitten by a dog"), the age may not belong to someone's animal
# ("bitten by his 1-year-old dog"), and "calf" is excluded (human body part).
VET_PATIENT_TEXT_RE = re.compile(
    r"(?<!his )(?<!her )(?<!their )(?<!by )(?<!by a )(?<!by an )"
    r"\b(?:\d{1,3}|[a-z]+)[- ](?:year|month|week)s?[- ]old\b"
    r"(?:(?!\b(?:man|woman|boy|girl|child|patient|infant|lady|gentleman|pregnant|"
    r"bitten|bite|male|female|farmer)\b)[^.]){0,60}?\b"
    r"(?:cat|dog|horse|mare|stallion|gelding|cow|bull|heifer|puppy|kitten|bitch)\b"
    r"(?!\s+(?:farmer|owner|breeder|handler|worker|keeper|bite))"
    r"|\b(?:spayed|neutered|castrated|domestic (?:short|long)hair)\b"
    r"|\bveterinary (?:hospital|clinic|teaching|pathology)",
    re.IGNORECASE)

# v3.3b: a patient-style sentence in the first 400 characters. "years old"
# without an article ("patients over 40 years old") does not count.
# Spelled-out ages ("a forty-year-old man") are accepted as well.
OPENING_CHARS = 400
# v3.1: the v3 rule (article + age) was too strict: it missed "The 57-year-old
# was ...", "Our 70-year-old male patient", "the patient is 22 years old".
# A case now has a patient opening if ANY of the patterns below matches
# (the v3 patterns are kept, so nothing accepted by v3 is rejected now).
PATIENT_OPENING_RE = re.compile(
    # v3
    r"\b(?:a|an)\s+(?:\d{1,3}|[a-z]+(?:-[a-z]+)?)[- ](?:year|month|week|day)s?[- ]old\b"
    r"|\bcase \d+ was a\b"
    r"|\b(?:presented|was admitted|was referred)\b"
    # v3.1: hyphenated / compact age anywhere ("The 45-year-old male")
    r"|\b\d{1,3}[- ](?:year|month|week|day)s?[- ]old\b"
    # v3.1: numbered patients and one more presentation verb
    r"|\b(?:patient|case) \d+ was\b"
    r"|\bwas brought\b",
    re.IGNORECASE)
# v3.1: "45 years old" counts only if it does not describe a population
# ("patients over 40 years old", "aged > 65 years old").
SPACED_AGE_RE = re.compile(r"\b\d{1,3} (?:years?|months?) old\b", re.IGNORECASE)
POPULATION_AGE_RE = re.compile(r"(?:\bover|\bunder|\babove|\bbelow|\baged\s*>)", re.IGNORECASE)


def has_patient_opening(text: str) -> bool:
    head = text[:OPENING_CHARS]
    if PATIENT_OPENING_RE.search(head):
        return True
    for m in SPACED_AGE_RE.finditer(head):
        if not POPULATION_AGE_RE.search(head[max(0, m.start() - 10):m.start()]):
            return True
    return False

# v3.5: aggregate descriptions of several patients (flag only, nothing removed)
MULTI_PATIENT_RE = re.compile(
    r"\bcases\b|\bpatients were\b|\ball (?:the )?patients\b|\bof the \d+ patients\b",
    re.IGNORECASE)

TITLE_WEIGHT = 3
TEXT_WEIGHT = 1
MIN_SCORE = 2
MIN_WORDS = 150
REVIEW_PER_DISEASE = 5
RANDOM_STATE = 42
MIN_CONFIDENT_CASES = 10   # below this a class is flagged as a drop candidate

DROP_ORDER = ["no_valid_mention", "low_score", "class_dropped", "free_living_amoeba",
              "non_case_title", "veterinary", "non_case_text", "short_text",
              "duplicate_text"]

log = logging.getLogger("step1_v3_1")


# -----------------------------------------------------------------------------
# Regex helpers
# -----------------------------------------------------------------------------
def build_term_pattern(terms) -> re.Pattern:
    ci = [t for t in terms if not t.isupper()]
    cs = [t for t in terms if t.isupper()]
    parts = []
    if ci:
        parts.append("(?i:" + "|".join(re.escape(t) for t in sorted(ci, key=len, reverse=True)) + ")")
    if cs:
        parts.append("|".join(re.escape(t) for t in cs))
    # "non-tuberculous mycobacteria" is a different entity
    return re.compile(r"(?<!non-)(?<!non )(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")


PRE_NEG_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(p) for p in sorted(PRE_NEGATIONS, key=len, reverse=True))
    + r")(?!\w)", re.IGNORECASE)
# sentence boundary, but not the dot of "M. tuberculosis" / "P. falciparum"
SENT_BOUNDARY_RE = re.compile(r"(?<![\s(][A-Za-z])[.!?;]\s+|\n")
CONTEXT_RES = {d: [re.compile(p, re.IGNORECASE) for p in pats]
               for d, pats in NON_DIAGNOSTIC_CONTEXT.items()}


def pre_negated(text, start):
    before = text[max(0, start - NEG_WINDOW):start]
    cuts = list(SENT_BOUNDARY_RE.finditer(before))
    if cuts:
        before = before[cuts[-1].end():]
    return PRE_NEG_RE.search(before) is not None


def post_negated(text, end):
    after = text[end:end + POST_MAX_CHARS]
    cut = POST_CUT_RE.search(after)
    if cut:
        after = after[:cut.start()]
    neg = POST_NEGATION_RE.search(after)
    if not neg:
        return False
    return POST_POSITIVE_RE.search(after[:neg.start()]) is None


def non_diagnostic(text, start, end, disease):
    for rx in CONTEXT_RES.get(disease, []):
        for m in rx.finditer(text, max(0, start - 40), min(len(text), end + 40)):
            if m.start() <= start and m.end() >= end:
                return True
    return False


def valid_mentions(text, pattern, disease=None):
    """Non-negated, diagnostic mentions -> (count, first snippet)."""
    n, snippet = 0, ""
    for m in pattern.finditer(text):
        if pre_negated(text, m.start()) or post_negated(text, m.end()):
            continue
        if disease and non_diagnostic(text, m.start(), m.end(), disease):
            continue
        n += 1
        if not snippet:
            snippet = text[max(0, m.start() - 80):m.end() + 80].replace("\n", " ")
    return n, snippet


def looks_veterinary(title, text):
    """Title: any animal word unless it bit / belongs to the patient.
    Text head: only patterns where the animal is the patient."""
    for m in ANIMAL_RE.finditer(title):
        if m.group(0) == "CAT":              # CAT scan
            continue
        if ANIMAL_AFTER_EXEMPT.search(title[m.end():m.end() + 30]):
            continue
        if ANIMAL_BEFORE_EXEMPT.search(title[max(0, m.start() - 40):m.start()]):
            continue
        return "title: " + m.group(0)
    m = VET_PATIENT_TEXT_RE.search(text[:VET_HEAD_CHARS])
    return "text: " + m.group(0) if m else None


def non_case_title(title):
    m = NON_CASE_TITLE_RE.search(title)
    if not m:
        return None
    if not HARD_NON_CASE_TITLE_RE.search(m.group(0)) and CASE_REPORT_TITLE_RE.search(title):
        return None
    return m.group(0).lower()


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------
def load_cases(data_dir: Path) -> pd.DataFrame:
    cases = pd.read_parquet(data_dir / "cases.parquet")
    meta = pd.read_parquet(data_dir / "metadata.parquet")
    flat = cases.explode("cases", ignore_index=True)
    flat = pd.concat([flat[["article_id"]], pd.json_normalize(flat["cases"].tolist())], axis=1)
    meta["title"] = meta["article_metadata"].apply(lambda d: d.get("title") or "")
    flat = flat.merge(meta[["article_id", "title"]], on="article_id", how="left")
    flat["title"] = flat["title"].fillna("")
    flat["case_text"] = flat["case_text"].fillna("")
    return flat[["case_id", "article_id", "title", "case_text", "age", "gender"]]


def load_images(data_dir: Path):
    cap = pd.read_csv(
        data_dir / "captions_and_labels.csv", low_memory=False,
        usecols=["file", "file_path", "main_image", "patient_id", "image_component",
                 "image_type", "image_subtype", "caption"])
    cap = cap.rename(columns={"patient_id": "case_id"})
    cap["zip_member"] = cap["file_path"].str.replace(r"^.*/MultiCaRe/", "", regex=True)
    cap["zip_file"] = cap["zip_member"].str.split("/").str[0] + ".zip"
    ci = pd.read_parquet(data_dir / "case_images.parquet")
    n_fig = {e["case_id"]: len(e["case_image_list"]) for lst in ci["case_images"] for e in lst}
    return cap, pd.Series(n_fig, name="n_figures")


# -----------------------------------------------------------------------------
# Labelling
# -----------------------------------------------------------------------------
def label_cases(df, patterns, decoy_patterns):
    records = []
    for row in df.itertuples(index=False):
        scores, title_hits, snippets = {}, {}, {}
        for name, pat in patterns.items():
            t, _ = valid_mentions(row.title, pat, name)
            x, snip = valid_mentions(row.case_text, pat, name)
            s = TITLE_WEIGHT * (t > 0) + TEXT_WEIGHT * x
            if s > 0:
                scores[name], title_hits[name] = s, t > 0
                snippets[name] = snip or row.title
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best, best_s = ranked[0] if ranked else (None, 0)
        second, second_s = ranked[1] if len(ranked) > 1 else (None, 0)
        decoys = [d for d, p in decoy_patterns.items() if valid_mentions(row.title, p)[0] > 0]
        records.append({
            "disease": best, "match_score": best_s,
            "title_match": bool(title_hits.get(best, False)),
            "second_disease": second, "second_score": second_s,
            "all_scores": "; ".join(f"{k}={v}" for k, v in ranked),
            "decoy_in_title": ", ".join(decoys),
            "evidence": snippets.get(best, ""),
        })
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(records)], axis=1)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="data/processed/step1_v3_1")
    ap.add_argument("--prev_dir", default="data/processed/step1_v2",
                    help="v2 outputs, only read for the comparison table")
    ap.add_argument("--labeled_review",
                    default="data/processed/step1_v2/review_sample_v2_labeled.csv",
                    help="manually labelled v2 review sample (columns case_id, label_correct)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load + raw pre-filter ------------------------------------------
    df = load_cases(data_dir)
    log.info("All MultiCaRe cases:                %6d", len(df))
    all_terms = [t for terms in DISEASES.values() for t in terms]
    any_re = re.compile("|".join(re.escape(t) for t in all_terms), re.IGNORECASE)
    df = df[df["case_text"].str.contains(any_re) | df["title"].str.contains(any_re)]
    log.info("Raw dictionary hit (scored below):  %6d", len(df))

    # ---- 2. Labelling -------------------------------------------------------
    patterns = {d: build_term_pattern(t) for d, t in DISEASES.items()}
    decoy_patterns = {d: build_term_pattern([d]) for d in DECOYS}
    df = label_cases(df, patterns, decoy_patterns)
    df["n_words"] = df["case_text"].str.split().str.len()
    df["needs_review"] = (df["second_score"] >= MIN_SCORE) | (
        (df["second_score"] == df["match_score"]) & (df["match_score"] > 0))

    # ---- 3. Exclusion rules (first failing rule = drop_reason) -------------
    df["drop_reason"] = None
    df["drop_detail"] = ""

    def drop(mask, reason, detail=None):
        mask = mask & df["drop_reason"].isna()
        df.loc[mask, "drop_reason"] = reason
        if detail is not None:
            df.loc[mask, "drop_detail"] = detail[mask]
        log.info("  - %-18s removes %5d -> %5d left", reason, mask.sum(), df["drop_reason"].isna().sum())

    log.info("Exclusion rules:")
    drop(df["match_score"] == 0, "no_valid_mention")
    drop(df["match_score"] < MIN_SCORE, "low_score")
    drop(df["disease"].isin(DROPPED_CLASSES), "class_dropped")
    fla_pat = build_term_pattern(FREE_LIVING_AMOEBA)
    fla = pd.Series([
        (valid_mentions(t, fla_pat)[1] or valid_mentions(x, fla_pat)[1]) if d == "amoebiasis" else ""
        for d, t, x in zip(df["disease"], df["title"], df["case_text"])], index=df.index)
    drop(fla != "", "free_living_amoeba", fla.str.slice(0, 200))
    nct = df["title"].apply(non_case_title)
    drop(nct.notna(), "non_case_title", nct.fillna(""))
    literal = df["title"].str.contains(NON_CASE_TITLE_RE) & df["drop_reason"].isna()
    log.info("    (non_case_title guard kept %d case-report / literature-review titles)", literal.sum())
    vet = pd.Series([looks_veterinary(t, x) for t, x in zip(df["title"], df["case_text"])], index=df.index)
    drop(vet.notna(), "veterinary", vet.fillna(""))
    is_case = df["case_text"].str.contains(AGE_RE) | df["case_text"].str.contains(PRESENTATION_RE)
    drop(~is_case, "non_case_text")
    drop(df["n_words"] < MIN_WORDS, "short_text")
    norm = df["case_text"].str.lower().str.split().str.join(" ")
    df = df.assign(_norm=norm).sort_values("case_id").reset_index(drop=True)
    # duplicates are only checked among the still-kept cases
    kept = df[df["drop_reason"].isna()]
    dup_mask = df.index.isin(kept.index[kept.duplicated("_norm")])
    drop(pd.Series(dup_mask, index=df.index), "duplicate_text")
    df = df.drop(columns="_norm")

    # ---- 4. maybe vs confident ---------------------------------------------
    kept = df["drop_reason"].isna()
    df["maybe_reason"] = None
    opening = df["case_text"].apply(has_patient_opening)
    no_open = kept & ~opening
    df.loc[no_open, "maybe_reason"] = "no_patient_opening"
    dec = kept & df["maybe_reason"].isna() & (df["decoy_in_title"] != "") & ~df["title_match"]
    df.loc[dec, "maybe_reason"] = "decoy_in_title: " + df.loc[dec, "decoy_in_title"]
    no_title = kept & df["maybe_reason"].isna() & ~df["title_match"]
    df.loc[no_title, "maybe_reason"] = "no_title_match"
    confident = kept & df["maybe_reason"].isna()
    df["multi_patient"] = df["case_text"].str.contains(MULTI_PATIENT_RE)
    log.info("Kept after exclusion rules:         %6d", kept.sum())
    log.info("  -> maybe (no patient opening):    %6d", no_open.sum())
    log.info("  -> maybe (decoy, target not in title): %d", dec.sum())
    log.info("  -> maybe (no title match):        %6d", no_title.sum())
    log.info("  -> confident:                     %6d", confident.sum())
    log.info("  multi_patient among confident:    %6d", (confident & df["multi_patient"]).sum())

    # ---- 5. Images ----------------------------------------------------------
    cap, n_fig = load_images(data_dir)
    sel = df[kept].copy()
    sel["subset"] = ["confident" if c else "maybe" for c in confident[kept]]
    img = cap[cap["case_id"].isin(sel["case_id"])].merge(
        sel[["case_id", "article_id", "disease", "subset"]], on="case_id")
    df["n_images"] = df["case_id"].map(cap.groupby("case_id").size()).fillna(0).astype(int)
    df["n_figures"] = df["case_id"].map(n_fig).fillna(0).astype(int)
    files = cap.groupby("case_id")["file"].apply(list)
    df["image_files"] = df["case_id"].map(files).apply(lambda x: x if isinstance(x, list) else [])

    # ---- 6. Outputs ---------------------------------------------------------
    base = ["case_id", "article_id", "disease", "match_score", "needs_review", "n_words",
            "n_images", "title", "case_text", "title_match", "n_figures", "second_disease",
            "second_score", "all_scores", "decoy_in_title", "multi_patient", "evidence",
            "age", "gender", "image_files"]
    out_conf = df[confident].sort_values(["disease", "case_id"])[base]
    out_maybe = df[kept & ~confident].sort_values(["disease", "case_id"])[base + ["maybe_reason"]]
    out_excl = df[~kept].sort_values(["drop_reason", "case_id"])[base + ["drop_reason", "drop_detail"]]
    out_conf.to_parquet(out_dir / "candidates.parquet", index=False)
    out_maybe.to_parquet(out_dir / "maybe.parquet", index=False)
    out_excl.to_parquet(out_dir / "excluded.parquet", index=False)

    img_cols = ["case_id", "article_id", "disease", "subset", "file", "zip_file", "zip_member",
                "main_image", "image_component", "image_type", "image_subtype", "caption"]
    img.sort_values(["subset", "disease", "case_id", "file"])[img_cols].to_csv(
        out_dir / "image_list.csv", index=False, encoding="utf-8-sig")

    # disease_counts: v1 | confident | maybe | excluded by reason
    counts = pd.DataFrame(index=list(DISEASES))
    prev_path = Path(args.prev_dir) / "candidates.parquet"
    if prev_path.exists():
        counts["v2_confident"] = pd.read_parquet(prev_path, columns=["disease"])["disease"].value_counts()
    counts["v3_confident"] = out_conf["disease"].value_counts()
    counts["v3_multi_patient"] = out_conf.groupby("disease")["multi_patient"].sum()
    counts["v3_confident_images"] = out_conf.groupby("disease")["n_images"].sum()
    counts["v3_maybe"] = out_maybe["disease"].value_counts()
    counts["v3_maybe_no_opening"] = (out_maybe[out_maybe["maybe_reason"] == "no_patient_opening"]
                                     ["disease"].value_counts())
    excl_tab = pd.crosstab(out_excl["disease"], out_excl["drop_reason"])
    excl_tab = excl_tab.reindex(columns=[r for r in DROP_ORDER if r in excl_tab.columns])
    counts = counts.join(excl_tab.add_prefix("excl_"))
    counts = counts.fillna(0).astype(int).sort_values("v3_confident", ascending=False)
    counts.index.name = "disease"
    counts.to_csv(out_dir / "disease_counts.csv")

    review = pd.concat([g.sample(min(len(g), REVIEW_PER_DISEASE), random_state=RANDOM_STATE)
                        for _, g in out_conf.groupby("disease")])
    review = review[["disease", "case_id", "article_id", "match_score", "needs_review", "multi_patient",
                     "all_scores", "title", "evidence", "n_images", "case_text"]]
    review.assign(label_correct="", notes="").to_csv(
        out_dir / "review_sample.csv", index=False, encoding="utf-8-sig")

    print("\n" + counts.to_string())
    print(f"\nExcluded with no disease assigned (no_valid_mention): "
          f"{(out_excl['disease'].isna()).sum()}")
    small = [d for d in counts.index[counts["v3_confident"] < MIN_CONFIDENT_CASES]
             if d not in DROPPED_CLASSES]
    print(f"Classes with < {MIN_CONFIDENT_CASES} confident cases (drop candidates): {small}")
    shared = out_conf.groupby("article_id").size()
    print(f"Confident cases sharing an article with another confident case: {shared[shared > 1].sum()}")

    # ---- 7. Re-check the manually reviewed v2 cases ------------------------
    lab_path = Path(args.labeled_review)
    if lab_path.exists():
        lab = pd.read_csv(lab_path)
        status = df.set_index("case_id")
        def fate(cid):
            if cid not in status.index:
                return "excluded: no raw hit", None
            r = status.loc[cid]
            if pd.notna(r["drop_reason"]):
                return "excluded: " + r["drop_reason"], r["disease"]
            if pd.notna(r["maybe_reason"]):
                return "maybe: " + r["maybe_reason"].split(":")[0], r["disease"]
            return "confident", r["disease"]
        lab[["v3_status", "v3_disease"]] = [fate(c) for c in lab["case_id"]]
        lab["label_changed"] = lab["v3_disease"].notna() & (lab["v3_disease"] != lab["disease"])
        lab.drop(columns=["case_text"], errors="ignore").to_csv(
            out_dir / "review90_v3_status.csv", index=False, encoding="utf-8-sig")
        lc = lab["label_correct"].astype(str).str.strip().str.lower()
        removed = lab["v3_status"] != "confident"
        print(f"\nReviewed v2 cases ({lab_path}):")
        print(pd.crosstab(lab["v3_status"], lc, margins=True).to_string())
        for lbl in ["no", "yes", "partial"]:
            print(f"  '{lbl}' cases no longer confident in v3: "
                  f"{(removed & (lc == lbl)).sum()} / {(lc == lbl).sum()}")
    else:
        print(f"\n[!] Labelled review file not found: {lab_path} - review comparison skipped.")

    log.info("Wrote outputs to %s", out_dir.resolve())


if __name__ == "__main__":
    main()
