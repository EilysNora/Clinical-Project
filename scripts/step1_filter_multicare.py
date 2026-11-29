"""
STEP 1 - Filter MultiCaRe into a tropical / infectious disease sub-dataset.

Pipeline
--------
1. Flatten cases.parquet (one row per article -> one row per case) and attach
   the article title from metadata.parquet (join key: article_id == pmcid).
2. Rule-based labelling with the DISEASES dictionary below:
     score(disease) = 3 * [title mentions disease] + 1 * (#mentions in case_text)
   Negated mentions are ignored (see NEGATION rules). The disease with the
   highest score becomes the label.
3. Cleaning: score >= MIN_SCORE, case_text >= MIN_WORDS words, no duplicate text.
4. Images: attach the extractable image files (captions_and_labels.csv) and the
   number of figures (case_images.parquet). Nothing is unzipped here.

Outputs (in --out_dir):
    candidates.parquet, disease_counts.csv, review_sample.csv, image_list.csv

The original files in --data_dir are only read, never written.
"""

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

# =============================================================================
# DISEASE DICTIONARY  (edit here)
# canonical name -> synonyms, clinical names and pathogen names.
# Matching is case-insensitive with word boundaries, EXCEPT for entries that are
# written fully in upper case (acronyms such as "TB", "DENV"): those are matched
# case-sensitively so that e.g. "TB" does not match "tb" inside other tokens.
# Deliberately NOT included (too ambiguous):
#   - "typhus" alone (murine / epidemic typhus are different diseases)
#   - "ovale" alone (matches "foramen ovale"), "DHF", "JE", "VL"
#   - generic "amoebiasis" (amoebic colitis is not a liver abscess)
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
    "tuberculosis": ["tuberculosis", "tuberculous", "tuberculoma", "TB", "MTB",
                     "pott's disease", "pott disease", "scrofula",
                     "koch's disease"],
    "chikungunya": ["chikungunya", "CHIKV"],
    "zika": ["zika", "ZIKV"],
    "japanese encephalitis": ["japanese encephalitis", "JEV"],
    "rabies": ["rabies", "rabid", "lyssavirus", "hydrophobia"],
    "leishmaniasis": ["leishmaniasis", "leishmania", "leishmanial",
                      "kala-azar", "kala azar"],
    "schistosomiasis": ["schistosomiasis", "schistosoma", "schistosomal",
                        "bilharzia", "bilharziasis"],
    "strongyloidiasis": ["strongyloidiasis", "strongyloides", "stercoralis"],
    "amoebic liver abscess": ["amoebic liver abscess", "amebic liver abscess",
                              "amoebic abscess", "amebic abscess",
                              "hepatic amoebiasis", "hepatic amebiasis",
                              "entamoeba histolytica", "e. histolytica"],
    "cryptococcosis": ["cryptococcosis", "cryptococcus", "cryptococcal",
                       "cryptococcoma"],
    "talaromycosis": ["talaromycosis", "talaromyces", "marneffei",
                      "penicilliosis"],
}

# Prefixes that turn a match into a different entity, e.g. "non-tuberculous
# mycobacteria" must not count as tuberculosis. ("anti-tuberculosis therapy" is
# NOT excluded: it is evidence for the diagnosis.)
EXCLUDED_PREFIXES = r"(?<!non-)(?<!non )"

# =============================================================================
# NEGATION RULES
# A mention is discarded if a PRE-negation phrase occurs in the NEG_WINDOW
# characters before it. The window is cut at the last sentence boundary, so
# negation in a previous sentence does not carry over (data decision: avoids
# "No fever. Dengue NS1 was positive." being treated as negated).
# "mimicking / misdiagnosed as / masquerading as" are treated as negation too:
# in case-report titles they mean that the disease was NOT the final diagnosis.
# =============================================================================
NEG_WINDOW = 60
PRE_NEGATIONS = [
    # bare "negative" is not used: "smear-negative tuberculosis" is still TB
    "negative for", "ruled out", "rule out", "rule-out", "r/o",
    "excluded", "exclusion of", "to exclude", "no evidence of", "no sign of",
    "no signs of", "no history of", "no features of", "absence of",
    "without", "free of", "denied", "denies", "unlikely", "not consistent with",
    "not suggestive of", "not suggestive", "nor", "mimicking", "mimic",
    "mimics", "masquerading as", "misdiagnosed as", "simulating",
]

# Extension of the spec: many tropical work-ups are reported as
# "<test for X> was negative". We look up to POST_WINDOW characters AFTER the
# mention, within the same clause (cut at , ; . or newline). Set to 0 to disable.
POST_WINDOW = 40
POST_NEGATIONS = [
    "negative", "was ruled out", "were ruled out", "was excluded",
    "were excluded", "not detected", "non-reactive", "nonreactive",
    "was unlikely",
]

TITLE_WEIGHT = 3   # a match in the article title is strong evidence of the topic
TEXT_WEIGHT = 1    # per non-negated mention in case_text
MIN_SCORE = 2      # a single passing mention in the text (score 1) is not enough
MIN_WORDS = 150    # very short "cases" are usually fragments of multi-case reports
REVIEW_PER_DISEASE = 5
RANDOM_STATE = 42

log = logging.getLogger("step1")


# -----------------------------------------------------------------------------
# Regex helpers
# -----------------------------------------------------------------------------
def build_disease_patterns(diseases: dict) -> dict:
    """One compiled alternation per disease (case-insensitive + case-sensitive)."""
    patterns = {}
    for name, terms in diseases.items():
        ci = [t for t in terms if not t.isupper()]
        cs = [t for t in terms if t.isupper()]
        parts = []
        if ci:
            alt = "|".join(re.escape(t) for t in sorted(ci, key=len, reverse=True))
            parts.append(f"(?i:{alt})")
        if cs:
            parts.append("|".join(re.escape(t) for t in cs))
        # \b on both sides; plain \b fails before "e. histolytica"-style dots,
        # so we use look-arounds on word characters instead.
        patterns[name] = re.compile(
            EXCLUDED_PREFIXES + r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")
    return patterns


def _phrase_regex(phrases):
    alt = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    return re.compile(r"(?<!\w)(?:" + alt + r")(?!\w)", re.IGNORECASE)


PRE_NEG_RE = _phrase_regex(PRE_NEGATIONS)
POST_NEG_RE = _phrase_regex(POST_NEGATIONS)
# Sentence boundary = . ! ? ; or newline followed by space, but NOT the dot of a
# genus abbreviation such as "M. tuberculosis" / "P. falciparum".
SENT_BOUNDARY_RE = re.compile(r"(?<![\s(][A-Za-z])[.!?;]\s+|\n")
CLAUSE_BOUNDARY_RE = re.compile(r"[,;.\n]")


def is_negated(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - NEG_WINDOW):start]
    cuts = list(SENT_BOUNDARY_RE.finditer(before))
    if cuts:
        before = before[cuts[-1].end():]
    if PRE_NEG_RE.search(before):
        return True
    if POST_WINDOW:
        after = text[end:end + POST_WINDOW]
        cut = CLAUSE_BOUNDARY_RE.search(after)
        if cut:
            after = after[:cut.start()]
        if POST_NEG_RE.search(after):
            return True
    return False


def count_mentions(text: str, pattern: re.Pattern):
    """Return (#non-negated mentions, #negated mentions, first evidence snippet)."""
    kept, negated, snippet = 0, 0, ""
    for m in pattern.finditer(text):
        if is_negated(text, m.start(), m.end()):
            negated += 1
        else:
            kept += 1
            if not snippet:
                snippet = text[max(0, m.start() - 80):m.end() + 80].replace("\n", " ")
    return kept, negated, snippet


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------
def load_cases(data_dir: Path) -> pd.DataFrame:
    cases = pd.read_parquet(data_dir / "cases.parquet")
    meta = pd.read_parquet(data_dir / "metadata.parquet")

    flat = cases.explode("cases", ignore_index=True)
    flat = pd.concat([flat[["article_id"]],
                      pd.json_normalize(flat["cases"].tolist())], axis=1)

    meta["title"] = meta["article_metadata"].apply(lambda d: d.get("title") or "")
    flat = flat.merge(meta[["article_id", "title"]], on="article_id", how="left")
    flat["title"] = flat["title"].fillna("")
    flat["case_text"] = flat["case_text"].fillna("")
    return flat[["case_id", "article_id", "title", "case_text", "age", "gender"]]


def load_images(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Extractable image files (from captions) and #figures per case."""
    cap = pd.read_csv(
        data_dir / "captions_and_labels.csv", low_memory=False,
        usecols=["file", "file_path", "main_image", "patient_id", "image_component",
                 "image_type", "image_subtype", "caption"])
    cap = cap.rename(columns={"patient_id": "case_id"})
    # file_path looks like /content/MultiCaRe/PMC1/PMC10/<file>; the part after
    # /MultiCaRe/ is the member path inside images/zips/PMC1.zip.
    cap["zip_member"] = cap["file_path"].str.replace(r"^.*/MultiCaRe/", "", regex=True)
    cap["zip_file"] = cap["zip_member"].str.split("/").str[0] + ".zip"

    ci = pd.read_parquet(data_dir / "case_images.parquet")
    n_fig = {e["case_id"]: len(e["case_image_list"])
             for lst in ci["case_images"] for e in lst}
    return cap, pd.Series(n_fig, name="n_figures")


# -----------------------------------------------------------------------------
# Labelling
# -----------------------------------------------------------------------------
def label_cases(df: pd.DataFrame, patterns: dict) -> pd.DataFrame:
    # Cheap pre-filter: only cases with at least one raw hit are scored in detail.
    # (plain case-insensitive substrings, no look-arounds -> much faster; the
    # exact rules are applied afterwards)
    all_terms = [t for terms in DISEASES.values() for t in terms]
    any_re = re.compile("|".join(re.escape(t) for t in all_terms), re.IGNORECASE)
    hit = df["case_text"].str.contains(any_re) | df["title"].str.contains(any_re)
    df = df[hit].copy()
    log.info("Cases with any raw dictionary hit:   %6d", len(df))

    records = []
    for row in df.itertuples(index=False):
        scores, snippets, negs = {}, {}, 0
        for name, pat in patterns.items():
            title_kept, _, _ = count_mentions(row.title, pat)
            text_kept, text_neg, snip = count_mentions(row.case_text, pat)
            negs += text_neg
            s = TITLE_WEIGHT * (title_kept > 0) + TEXT_WEIGHT * text_kept
            if s > 0:
                scores[name] = s
                snippets[name] = snip or row.title
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best, best_s = ranked[0] if ranked else (None, 0)
        second, second_s = ranked[1] if len(ranked) > 1 else (None, 0)
        records.append({
            "disease": best,
            "match_score": best_s,
            "second_disease": second,
            "second_score": second_s,
            "all_scores": "; ".join(f"{k}={v}" for k, v in ranked),
            "n_negated_mentions": negs,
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
    ap.add_argument("--out_dir", default="data/processed/step1")
    ap.add_argument("--zip_dir", default="images/zips",
                    help="only used to verify that listed images exist in the zips")
    ap.add_argument("--skip_zip_check", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load ------------------------------------------------------------
    df = load_cases(data_dir)
    log.info("All MultiCaRe cases:                 %6d", len(df))

    # ---- 2. Label -----------------------------------------------------------
    patterns = build_disease_patterns(DISEASES)
    df = label_cases(df, patterns)
    df = df[df["match_score"] > 0]
    log.info("Cases with a non-negated match:      %6d", len(df))

    # ---- 3. Cleaning --------------------------------------------------------
    df = df[df["match_score"] >= MIN_SCORE]
    log.info("After match_score >= %d:              %6d", MIN_SCORE, len(df))

    df["n_words"] = df["case_text"].str.split().str.len()
    df = df[df["n_words"] >= MIN_WORDS]
    log.info("After n_words >= %d:                %6d", MIN_WORDS, len(df))

    # Duplicates: same text after whitespace/case normalisation (MultiCaRe has
    # some articles indexed twice). Keep the first case_id (sorted) for stability.
    norm = df["case_text"].str.lower().str.split().str.join(" ")
    df = df.assign(_norm=norm).sort_values("case_id")
    df = df.drop_duplicates("_norm").drop(columns="_norm")
    log.info("After removing duplicate case_text:  %6d", len(df))

    # Several diseases matched -> keep the case but flag it. We call a second
    # disease a "match" if it would itself pass MIN_SCORE, or if it ties with
    # the winner (the argmax is then arbitrary). Lower-scoring passing mentions
    # (differential diagnoses, history) are kept in all_scores for inspection.
    df["needs_review"] = (df["second_score"] >= MIN_SCORE) | (
        df["second_score"] == df["match_score"])

    # ---- 4. Images ----------------------------------------------------------
    cap, n_fig = load_images(data_dir)
    img = cap[cap["case_id"].isin(df["case_id"])].merge(
        df[["case_id", "article_id", "disease"]], on="case_id")
    df["n_images"] = df["case_id"].map(img.groupby("case_id").size()).fillna(0).astype(int)
    df["n_figures"] = df["case_id"].map(n_fig).fillna(0).astype(int)
    df["image_files"] = df["case_id"].map(img.groupby("case_id")["file"].apply(list))
    df["image_files"] = df["image_files"].apply(lambda x: x if isinstance(x, list) else [])
    log.info("Selected cases with >=1 image file:  %6d", (df["n_images"] > 0).sum())
    log.info("Image files needed:                  %6d", len(img))

    if not args.skip_zip_check:
        import zipfile
        missing = 0
        for zname, grp in img.groupby("zip_file"):
            zpath = Path(args.zip_dir) / zname
            if not zpath.exists():
                log.warning("Zip not found: %s", zpath)
                missing += len(grp)
                continue
            with zipfile.ZipFile(zpath) as z:
                names = set(z.namelist())
            missing += (~grp["zip_member"].isin(names)).sum()
        log.info("Image files missing from zips:       %6d", missing)

    # ---- 5. Outputs ---------------------------------------------------------
    cols = ["case_id", "article_id", "disease", "match_score", "needs_review",
            "n_words", "n_images", "title", "case_text",
            # extra columns kept for auditing / later steps
            "n_figures", "second_disease", "second_score", "all_scores",
            "n_negated_mentions", "evidence", "age", "gender", "image_files"]
    df = df.sort_values(["disease", "case_id"]).reset_index(drop=True)
    df[cols].to_parquet(out_dir / "candidates.parquet", index=False)

    counts = (df.groupby("disease")
              .agg(n_cases=("case_id", "size"),
                   n_needs_review=("needs_review", "sum"),
                   n_cases_with_images=("n_images", lambda s: (s > 0).sum()),
                   n_images=("n_images", "sum"))
              .reindex(list(DISEASES)).fillna(0).astype(int)
              .sort_values("n_cases", ascending=False))
    counts.to_csv(out_dir / "disease_counts.csv")

    review = pd.concat([g.sample(min(len(g), REVIEW_PER_DISEASE),
                                 random_state=RANDOM_STATE)
                        for _, g in df.groupby("disease")])
    review = review[["disease", "case_id", "match_score", "needs_review",
                     "all_scores", "title", "evidence", "n_images", "case_text"]]
    review = review.assign(label_correct="", notes="")
    review.to_csv(out_dir / "review_sample.csv", index=False, encoding="utf-8-sig")

    img_cols = ["case_id", "article_id", "disease", "file", "zip_file", "zip_member",
                "main_image", "image_component", "image_type", "image_subtype", "caption"]
    img.sort_values(["disease", "case_id", "file"])[img_cols].to_csv(
        out_dir / "image_list.csv", index=False, encoding="utf-8-sig")

    log.info("Wrote outputs to %s", out_dir.resolve())
    print("\n" + counts.to_string())


if __name__ == "__main__":
    main()
