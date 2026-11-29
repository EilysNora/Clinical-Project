"""
STEP 2C - Normalise the LLM disease names into a two-level label per case
(no API calls). Input: labels_raw.jsonl from step2b (prompt v2).

  canonical_group   disease group (organism level), e.g. "Leishmaniasis"
  disease_specific  normalised specific disease inside the group, e.g.
                    "Visceral leishmaniasis", "Lassa fever", "Pulmonary tuberculosis"

Why: the LLM's disease_group is not perfectly consistent ("Amebiasis" vs
"Amoebiasis", "Typhoid" vs "Salmonellosis" for S. Typhi, combined strings such
as "Scrub typhus and Influenza"). Grouping must be deterministic and
reviewable, so it is done here with an ordered list of regex rules.

Per case:
  1. Combined strings ("X and Y", "X; Y", "X & Y", "X plus Y", "X co-infection
     with Y") are split; the FIRST part is the primary disease. other_infections_llm (and
     has_other_infection=True) come only from genuinely separate infections:
     further parts of the primary string and other_diagnoses entries that map
     to another group; never from the raw group an override replaced, the
     pathogen of the primary infection, the case's own group (rules v2), or a
     same-organism group (SAME_ORGANISM, rules v3). LLM-extracted and
     informational only: not used for eligibility, splitting or scoring.
  2. primary_infection_specific and disease_group are mapped with
     CANONICAL_RULES. If both map and disagree, the SPECIFIC one wins.
  3. Neither maps -> the pathogen field is mapped with the same rules.
  4. Still unmapped and the name is only a syndrome (endocarditis, UTI,
     pneumonia, sepsis, abscess, ... SYNDROME_RE): "<Genus> infection" from the
     pathogen field if it names an organism, else "Unspecified infection
     (syndrome only)" (never eligible for the top 30).
  5. Otherwise the LLM's disease_group is kept (cleaned) as "unmapped".
  Post-rules:
  - staphylococci are decided from primary_infection_specific + pathogen (not
    from disease_group): aureus / MRSA / MSSA named -> "Staphylococcus aureus
    infection", else "Staphylococcal infection (non-aureus or unspecified)";
  - a Burkholderia group whose pathogen is B. pseudomallei / B. mallei becomes
    Melioidosis / Glanders.
  - Cholera only for O1/O139 or unqualified V. cholerae with a cholera
    (intestinal) picture; non-O1/non-O139 or extraintestinal V. cholerae ->
    "Vibrio infection (non-cholera)";
  - a generic herpesvirus name with a specific herpesvirus as pathogen -> that
    herpesvirus group;
  - rheumatic fever / post-infectious glomerulonephritis: immune_sequela=True,
    never eligible (not an active infection);
  - multi-case articles (title starts with Editorial / Commentary / Letter /
    Reply / Erratum / Corrigendum) are not eligible (exclusion_reason =
    non_single_case_article; rules v3, title-start only since v4).
No case is removed here; filtering happens in the top-30 / split step.

Rules version: RULES_VERSION (now "v3"). The sha256 of this file is frozen in
data/processed/step2/normalize_rules_<version>.sha256 on the first run, written to
<out_dir>/README.md, and checked on every run, so that the preview and the
full 36k corpus are normalised with exactly the same rules.

Matching: every pattern must start at a word start (so "coccidioid" does not
match inside "paracoccidioid"); the prefix "neuro" is allowed in front
("neurocysticercosis", "neurobrucellosis"). The first matching rule wins, so
specific names come before broader ones.

Tropical status is NOT taken from the per-case LLM flag: it is looked up per
canonical group in data/processed/step2/tropical_groups.csv (one row per
group, column tropical_or_neglected yes/no, prefilled from the WHO NTD list +
classic tropical infections, reviewed manually). New groups are appended to
that file; existing rows (manual review) are never overwritten.

Outputs (in --out_dir):
  group_lookup.csv     raw string (+ source field) -> canonical group, rule used, count
  case_groups.parquet  case_id -> canonical_group, disease_specific, mapping_source,
                       conflict, tropical, eligible, exclusion_reason,
                       has_other_infection, other_infections_llm
  group_summary.csv    canonical group | n cases | n eligible | tropical | specifics | raw strings
  group_summary.md     the same as a markdown table, for manual review
  README.md            rules version + sha256, column notes
  * eligible = human & single patient & infection present & not a multi-case
    article & infection_role in {main, cause_of_complication, coinfection} &
    not syndrome-only & not an immune sequela
"""

import argparse
import datetime as dt
import hashlib
import sys
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

SYNDROME_GROUP = "Unspecified infection (syndrome only)"
STAPH_AUREUS = "Staphylococcus aureus infection"
STAPH_OTHER = "Staphylococcal infection (non-aureus or unspecified)"
BURKHOLDERIA_OTHER = "Burkholderia cepacia complex and other Burkholderia"
ELIGIBLE_ROLES = {"main", "cause_of_complication", "coinfection"}
TROPICAL_CSV = Path("data/processed/step2/tropical_groups.csv")
# Rules are frozen per version: the sha256 of this file is stored on the first
# run; a later run with a different file but the same RULES_VERSION is refused.
RULES_VERSION = "v5"   # v2: other infections only from separate infections
#                        v3: rename to has_other_infection / other_infections_llm,
#                            same-organism dedup, non-single-case articles not eligible
#                        v4: non-single-case articles by title start only (the "case series +
#                            >1 age" half is dropped: MultiCaRe already splits series per patient)
#                        v5: same rules as v4; the freeze hash ignores line endings (CRLF/LF)

# v3: pairs of groups that are the same organism; never "other infections" of each other
_SAME_ORGANISM_PAIRS = [("Enteric fever (typhoid/paratyphoid)", "Salmonellosis (non-typhoidal)"),
                        ("Cholera", "Vibrio infection (non-cholera)"),
                        ("Staphylococcus aureus infection", "Staphylococcal infection (non-aureus or unspecified)")]
SAME_ORGANISM = {}
for _a, _b in _SAME_ORGANISM_PAIRS:
    SAME_ORGANISM.setdefault(_a, set()).add(_b)
    SAME_ORGANISM.setdefault(_b, set()).add(_a)

# v3: multi-case articles (affects the PRIMARY label -> not eligible)
NON_CASE_TITLE_START = re.compile(r"^\s*(?:editorial|commentary|letter|reply|erratum|corrigendum)\b", re.IGNORECASE)
OTHER_INFECTIONS_NOTE = ("LLM-extracted, informational only, not used for eligibility, splitting or scoring. "
                         "Spot-check precision 46/61 = 75% (Wilson 95% CI 63-84%); main error = past history "
                         "listed as current (data/processed/step2/checks/).")


def non_single_case_article(title, text):
    """Titles starting with Editorial / Commentary / Letter / Reply / Erratum /
    Corrigendum (rules v4; `text` is unused, kept for the call signature)."""
    return bool(NON_CASE_TITLE_START.match(_str(title)))
FROZEN_RULES_PATH = Path(f"data/processed/step2/normalize_rules_{RULES_VERSION}.sha256")

# =============================================================================
# CANONICAL RULES  (edit here) - ORDER MATTERS: the first matching rule wins.
# Matched case-insensitively against one disease string, from a word start.
# =============================================================================
CANONICAL_RULES = [
    # --- mycobacteria (Buruli and leprosy before NTM / TB)
    ("Buruli ulcer", r"buruli|mycobacterium ulcerans"),
    ("Leprosy", r"leprosy|hansen|mycobacterium leprae"),
    ("Nontuberculous mycobacterial infection", r"non-?\s?tubercul|NTM\b|mycobacterium (?!tuberculosis|bovis|leprae)[a-z]+|MAC\b|mycobacterial infection"),
    ("Tuberculosis", r"tubercul|TB\b|pott'?s\b|scrofula|mycobacterium bovis|BCG(?:-?itis| infection| related)"),
    # --- free-living amoebae before Entamoeba
    ("Naegleria infection (PAM)", r"naegleria|primary am(?:o)?ebic meningoencephalitis|PAM\b"),
    ("Acanthamoeba infection", r"acanthamoeb"),
    ("Balamuthia infection", r"balamuthia|granulomatous am(?:o)?ebic encephalitis"),
    ("Amoebiasis", r"am(?:o)?eb(?:iasis|ic|oma)|entamoeba|histolytica"),
    # --- enteric fever before other salmonella
    ("Enteric fever (typhoid/paratyphoid)", r"typhoid|paratyphoid|enteric fever|(?:salmonella (?:enterica )?(?:serovar |serotype )?)?typhi\b|paratyphi"),
    ("Salmonellosis (non-typhoidal)", r"salmonell"),
    # --- rickettsial: scrub / murine / epidemic before generic
    ("Scrub typhus", r"scrub typhus|tsutsugamushi|orientia"),
    ("Murine typhus", r"murine typhus|endemic typhus|flea-?borne typhus|rickettsia typhi"),
    ("Epidemic typhus", r"epidemic typhus|louse-?borne typhus|prowazekii|brill-?zinsser"),
    ("Rickettsiosis (spotted fever and other)", r"rickettsi|spotted fever|boutonneuse"),
    ("Q fever", r"q fever|coxiella"),
    ("Ehrlichiosis / anaplasmosis", r"ehrlichi|anaplasm"),
    # --- Burkholderia: pseudomallei / mallei before the others
    ("Melioidosis", r"melioid|(?:burkholderia |b\. ?)pseudomallei"),
    ("Glanders", r"glanders|(?:burkholderia |b\. ?)mallei"),
    (BURKHOLDERIA_OTHER, r"burkholderia|b\. ?cepacia"),
    # --- bacterial tropical / zoonotic
    ("Brucellosis", r"brucell|malta fever|undulant fever"),
    ("Leptospirosis", r"leptospir|weil'?s? (?:disease|syndrome)"),
    ("Cholera", r"cholera|vibrio cholerae"),
    ("Plague", r"plague|yersinia pestis"),
    ("Tularemia", r"tularem|francisella"),
    ("Anthrax", r"anthrax|bacillus anthracis"),
    ("Yaws", r"yaws\b|treponema pertenue"),
    ("Syphilis", r"syphili|treponema pallidum"),
    ("Relapsing fever", r"relapsing fever|borrelia (?:recurrentis|hermsii|miyamotoi)"),
    ("Lyme disease", r"lyme|borreli"),
    ("Cat scratch disease / bartonellosis", r"cat[- ]scratch|bartonell"),
    ("Mycetoma", r"mycetoma|madura|eumycetoma|actinomycetoma"),   # before Nocardia / Actinomyces
    ("Nocardiosis", r"nocardi"),
    ("Actinomycosis", r"actinomyc"),
    ("Tetanus", r"tetanus"),
    ("Botulism", r"botulism"),
    ("Diphtheria", r"diphtheri"),
    ("Pertussis", r"pertussis|whooping cough|bordetella"),
    ("Listeriosis", r"listeri"),
    ("Legionellosis", r"legionell"),
    ("Whipple disease", r"whipple"),
    ("Psittacosis", r"psittac"),
    ("Trachoma", r"trachoma\b"),
    ("Chlamydia trachomatis infection", r"chlamydia trachomatis|lymphogranuloma"),
    ("Pasteurellosis", r"pasteurell"),
    ("Rhodococcus infection", r"rhodococc"),
    ("Gonorrhea", r"gonorrh|neisseria gonorrh"),
    ("Meningococcal disease", r"meningococc|neisseria meningitidis"),
    ("Clostridioides difficile infection", r"(?:clostridioides |clostridium |c\. ?)difficile|difficile"),
    ("Clostridial infection (non-difficile)", r"clostridi|gas gangrene"),
    ("Helicobacter pylori infection", r"helicobacter|h\. pylori"),
    ("Mycoplasma infection", r"mycoplasma"),
    ("Fusobacterium infection", r"fusobacter|lemierre"),
    # --- common bacteria (pathogen level; organ syndromes are not groups)
    (STAPH_AUREUS, r"staphylococcus aureus|s\. aureus|MRSA\b|MSSA\b"),
    (STAPH_OTHER, r"staphylococc|staph\b|botryomycosis"),
    ("Streptococcal infection", r"streptococc|scarlet fever|erysipelas|rheumatic fever|post-?streptococcal|post-?infectious glomerulonephritis"),
    ("Enterococcal infection", r"enterococc"),
    ("Escherichia coli infection", r"escherichia|e\. coli"),
    ("Klebsiella infection", r"klebsiella"),
    ("Pseudomonas infection", r"pseudomonas"),
    ("Acinetobacter infection", r"acinetobacter"),
    ("Haemophilus infection", r"haemophilus|hemophilus"),
    ("Vibrio infection (non-cholera)", r"vibrio"),
    ("Campylobacteriosis", r"campylobact"),
    ("Plesiomonas infection", r"plesiomonas"),
    ("Shigellosis", r"shigell"),
    ("Yersiniosis", r"yersini"),
    ("Stenotrophomonas infection", r"stenotrophomonas"),
    ("Myroides infection", r"myroides"),
    # --- fungal (para- / chromo- before the shorter names)
    ("Cryptococcosis", r"cryptococc"),
    ("Talaromycosis", r"talaromyc|marneffei|penicilliosis"),
    ("Histoplasmosis", r"histoplasm"),
    ("Paracoccidioidomycosis", r"paracoccidioid|south american blastomycosis"),
    ("Coccidioidomycosis", r"coccidioid|valley fever"),
    ("Chromoblastomycosis", r"chromoblastomyc|chromomycosis"),
    ("Blastomycosis", r"blastomyc"),
    ("Sporotrichosis", r"sporotri"),
    ("Basidiobolomycosis", r"basidiobol|entomophthoromycosis"),
    ("Phaeohyphomycosis", r"phaeohyphomyc|exophiala|alternaria|corynespora|cladophialophora"),
    ("Pneumocystis pneumonia", r"pneumocystis|PCP\b|PJP\b"),
    ("Aspergillosis", r"aspergill"),
    ("Mucormycosis", r"mucor|zygomyc|rhizopus"),
    ("Candidiasis", r"candid"),
    # --- parasitic
    ("Malaria", r"malaria|plasmodium|falciparum|vivax|knowlesi"),
    ("Leishmaniasis", r"leishmani|kala.?azar|PKDL\b"),
    ("Chagas disease", r"chagas|trypanosoma cruzi|american trypanosom"),
    ("African trypanosomiasis", r"sleeping sickness|trypanosoma brucei|african trypanosom|trypanosom"),
    ("Schistosomiasis", r"schistosom|bilharz"),
    ("Strongyloidiasis", r"strongyloid"),
    ("Toxoplasmosis", r"toxoplasm"),
    ("Echinococcosis", r"echinococc|hydatid"),
    ("Cysticercosis", r"cysticerc|taenia solium"),
    ("Taeniasis", r"taenia"),
    ("Fascioliasis", r"fasciol"),
    ("Clonorchiasis / opisthorchiasis", r"clonorch|opisthorch"),
    ("Paragonimiasis", r"paragonim"),
    ("Dirofilariasis", r"dirofilar"),
    ("Filariasis", r"(?:lymphatic )?filaria|wuchereria|brugia"),
    ("Onchocerciasis", r"onchocerc"),
    ("Loiasis", r"loiasis|loa loa\b"),
    ("Dracunculiasis", r"dracuncul|guinea worm"),
    ("Toxocariasis", r"toxocar"),
    ("Baylisascariasis", r"baylisascar"),
    ("Ascariasis", r"ascari"),
    ("Hookworm infection", r"hookworm|ancylostom|necator"),
    ("Trichuriasis", r"trichuri"),
    ("Trichinellosis", r"trichinel|trichinos"),
    ("Angiostrongyliasis", r"angiostrongyl"),
    ("Gnathostomiasis", r"gnathostom"),
    ("Giardiasis", r"giardi"),
    ("Cryptosporidiosis", r"cryptosporid"),
    ("Cyclosporiasis", r"cyclospor"),
    ("Babesiosis", r"babesi"),
    ("Scabies", r"scabies|sarcoptes"),
    ("Myiasis", r"myiasis"),
    ("Tungiasis", r"tungiasis|tunga penetrans"),
    # --- viral
    ("Dengue", r"dengue|DENV\b"),
    ("Chikungunya", r"chikungunya|CHIKV\b"),
    ("Zika", r"zika|ZIKV\b"),
    ("Yellow fever", r"yellow fever"),
    ("Japanese encephalitis", r"japanese encephalitis|JEV\b"),
    ("West Nile virus infection", r"west nile|WNV\b"),
    ("Tick-borne encephalitis", r"tick-?borne encephalitis"),
    ("Rabies", r"rabies|lyssavirus"),
    ("Hantavirus infection", r"hanta"),
    ("Viral hemorrhagic fever", r"ebola|marburg|lassa|lujo|crimean|congo hemorrhagic|viral h(?:a)?emorrhagic fever"),
    ("Mpox", r"mpox|monkeypox"),
    ("Measles", r"measles|rubeola"),
    ("Rubella", r"rubella"),
    ("Mumps", r"mumps"),
    ("COVID-19", r"covid|sars-?cov-?2|coronavirus disease 2019"),
    ("Influenza", r"influenza"),
    ("HIV infection", r"HIV\b|AIDS\b|human immunodeficiency"),
    ("HTLV-1 infection", r"htlv"),
    ("Hepatitis B", r"hepatitis b\b|HBV\b"),
    ("Hepatitis C", r"hepatitis c\b|HCV\b"),
    ("Hepatitis E", r"hepatitis e\b|HEV\b"),
    ("Hepatitis A", r"hepatitis a\b|HAV\b"),
    ("Cytomegalovirus infection", r"cytomegalo|CMV\b"),
    ("Epstein-Barr virus infection", r"epstein|EBV\b|infectious mononucleosis"),
    ("Varicella-zoster virus infection", r"varicella|(?:herpes )?zoster|shingles|VZV\b|chickenpox"),
    ("Herpes simplex virus infection", r"herpes simplex|HSV\b"),
    ("Human herpesvirus 6 infection", r"(?:human )?herpes ?virus[- ]?6|HHV-?6"),
    ("Human herpesvirus 8 infection", r"(?:human )?herpes ?virus[- ]?8|HHV-?8|KSHV\b|kaposi'?s? sarcoma[- ]associated herpesvirus"),
    ("Other herpesvirus infection", r"herpes ?virus"),
    ("Parvovirus B19 infection", r"parvovirus"),
    ("Human papillomavirus infection", r"papilloma|HPV\b"),
    ("Polyomavirus infection", r"BK virus|JC virus|polyoma|progressive multifocal leukoencephalopathy"),
    ("Adenovirus infection", r"adenovir"),
    ("Enterovirus infection", r"enterovir|coxsackie|hand,? foot"),
    ("Respiratory syncytial virus infection", r"respiratory syncytial|RSV\b"),
]
# word-start anchor; "neuro" may precede ("neurocysticercosis", "neurobrucellosis")
_RULES = [(name, re.compile(rf"(?<![a-z])(?:neuro-?)?(?:{p})", re.IGNORECASE)) for name, p in CANONICAL_RULES]

# organ syndromes / non-specific names: not a disease group on their own
SYNDROME_RE = re.compile(
    r"^(?:(?:acute|chronic|severe|bacterial|infective|infectious|septic|fungal|polymicrobial|mixed|"
    r"community-acquired|hospital-acquired|nosocomial|post-?operative|catheter-related|prosthetic|"
    r"native valve|deep|disseminated|necrotizing|complicated)\s+)*"
    r"(?:endocarditis|urinary tract infection|uti|pyelonephritis|cystitis|pneumonia|bronchopneumonia|"
    r"sepsis|septic shock|septicemia|bacter(?:a)?emia|fungemia|abscess(?:es)?|osteomyelitis|meningitis|"
    r"ventriculitis|cellulitis|peritonitis|fasciitis|infection|gastroenteritis|enteritis|colitis|diarrh(?:o)?ea|"
    r"endometritis|arthritis|wound infection|surgical site infection|hepatitis|mycosis|empyema|myositis|"
    r"pyomyositis|keratitis|endophthalmitis|spondylodiscitis|discitis|lymphadenitis|cholangitis|mastitis|"
    r"prostatitis|skin and soft tissue infection|soft tissue infection|device infection|"
    r"prosthetic joint infection|pacemaker infection|febrile illness|fever)$", re.IGNORECASE)

# words that cannot be a genus in "<Genus> infection" from the pathogen field
NOT_GENUS = {"bacteria", "bacterial", "bacterium", "gram", "gram-negative", "gram-positive", "polymicrobial",
             "mixed", "unknown", "unidentified", "none", "not", "fungal", "fungi", "fungus", "virus", "viral",
             "anaerobic", "anaerobes", "aerobic", "coliform", "coliforms", "nan", "lice", "multiple", "various",
             "normal", "oral", "skin", "intestinal", "human", "bovine", "group", "beta-hemolytic"}

SPLIT_RE = re.compile(r"\s+(?:and|&|plus)\s+|\s*;\s*|\s+co-?infect(?:ion|ed)?\s+with\s+|\s*\+\s*", re.IGNORECASE)
TRAILING_RE = re.compile(r"\s+(?:co-?infection|coinfection|mixed infection)$", re.IGNORECASE)
AUREUS_RE = re.compile(r"aureus|MRSA\b|MSSA\b|S\. ?aureus", re.IGNORECASE)
CHOLERA_PICTURE_RE = re.compile(r"\bcholera\b|\bO1\b|O139|diarrh|watery|rice[- ]water|intestinal|gastroenter|"
                                r"dehydrat|enteritis", re.IGNORECASE)
# other_diagnoses entries that are not a current infection of this patient
NOT_CURRENT_RE = re.compile(r"\bhistory\b|\bhx\b|previous|prior\b|past\b|treated\b|ruled out|excluded|negative|"
                            r"vaccin|prophyla|immuni[sz]ation|exposure|suspected|differential|"
                            r"rule-out|resolved|old\b|healed|sequela|post-?\w+ syndrome", re.IGNORECASE)
NON_O1_RE = re.compile(r"non-?\s?O1|non-?\s?O139|non-?toxigenic", re.IGNORECASE)
# immune sequelae, not active infection -> never eligible
SEQUELA_RE = re.compile(r"rheumatic fever|rheumatic heart|post-?(?:infectious|streptococcal) glomerulonephritis|PSGN\b|APSGN\b", re.IGNORECASE)


# =============================================================================
# SPECIFIC (second level) rules: group -> ordered (specific name, regex) list,
# matched against primary_infection_specific + pathogen + final_diagnosis.
# Groups not listed: disease_specific = cleaned primary_infection_specific.
# =============================================================================
SPECIFIC_RULES = {
    "Viral hemorrhagic fever": [
        ("Lassa fever", r"lassa"), ("Lujo hemorrhagic fever", r"lujo"), ("Ebola virus disease", r"ebola"), ("Marburg virus disease", r"marburg"),
        ("Crimean-Congo hemorrhagic fever", r"crimean|congo|CCHF")],
    "Leishmaniasis": [
        ("Post-kala-azar dermal leishmaniasis", r"post-?kala|PKDL"),
        ("Mucocutaneous leishmaniasis", r"mucocutaneous|mucosal|espundia"),
        ("Visceral leishmaniasis", r"visceral|kala.?azar|donovani|infantum"),
        ("Cutaneous leishmaniasis", r"cutaneous"),
        ("Leishmaniasis, form unspecified", r".")],
    "Tuberculosis": [
        ("Miliary / disseminated tuberculosis", r"miliary|disseminated"),
        ("Pulmonary tuberculosis", r"^(?:(?:active|primary|post-?primary|cavitary|drug-resistant|multidrug-resistant|MDR|XDR|smear-positive)\s+)*pulmonary (?:tuberculosis|TB)$"),
        ("Extrapulmonary tuberculosis", r"extra-?pulmonary|tubercul\w* (?:meningitis|lymphadenitis|pericarditis|peritonitis|spondylitis|osteomyelitis|arthritis|uveitis)|"
                                         r"(?:abdominal|intestinal|spinal|cerebral|cns|renal|genitourinary|urogenital|skeletal|osteoarticular|bone|joint|cutaneous|ocular|"
                                         r"pleural|pericardial|lymph node|breast|hepatic|splenic|laryngeal|tonsillar|endometrial|cardiac|adrenal|thyroid|muscular|"
                                         r"peritoneal|testicular|epididymal|prostatic|pancreatic|gastric|esophageal|oral|nasal|parotid|orbital|sternal|chest wall)\s+(?:tuberculosis|TB)|"
                                         r"pott|scrofula|tuberculoma|lupus vulgaris|scrofuloderma|meningitis|lymphadenitis|spondylitis"),
        ("Pulmonary tuberculosis", r"pulmonary"),
        ("Tuberculosis, site unspecified", r".")],
    "Enteric fever (typhoid/paratyphoid)": [
        ("Paratyphoid fever", r"paratyph"), ("Typhoid fever", r".")],
    "Malaria": [
        ("Mixed-species malaria", r"mixed|(?:falciparum|vivax|ovale|malariae|knowlesi).*(?:and|\+|/).*(?:falciparum|vivax|ovale|malariae|knowlesi)"),
        ("Plasmodium falciparum malaria", r"falciparum"), ("Plasmodium vivax malaria", r"vivax"),
        ("Plasmodium knowlesi malaria", r"knowlesi"), ("Plasmodium ovale malaria", r"ovale"),
        ("Plasmodium malariae malaria", r"malariae"), ("Malaria, species unspecified", r".")],
    "Echinococcosis": [
        ("Alveolar echinococcosis", r"alveolar|multilocularis"),
        ("Cystic echinococcosis", r"cystic|hydatid|granulosus"), ("Echinococcosis, type unspecified", r".")],
    "Cysticercosis": [("Neurocysticercosis", r"neuro|cerebr|brain|spinal|intraventricular|subarachnoid"),
                      ("Cysticercosis, other or site not stated", r".")],
    "Dengue": [("Severe dengue", r"severe|h(?:a)?emorrhagic|shock|DHF|DSS|expanded"), ("Dengue", r".")],
    "Hantavirus infection": [
        ("Hantavirus pulmonary syndrome", r"pulmonary|cardiopulmonary|HPS|HCPS|sin nombre|andes"),
        ("Hemorrhagic fever with renal syndrome", r"renal|HFRS|nephropathia|puumala|hantaan|dobrava|seoul|saaremaa"),
        ("Hantavirus infection, type unspecified", r".")],
    "Filariasis": [("Lymphatic filariasis", r".")],
    "Streptococcal infection": [
        ("Pneumococcal infection", r"\b(?:pneumoniae|pneumococc)"),
        ("Group A streptococcal infection", r"\b(?:pyogenes|group a\b|GAS\b|scarlet fever|rheumatic|post-?(?:infectious|streptococcal)|PSGN)"),
        ("Viridans/anginosus group streptococcal infection", r"\b(?:mitis|oralis|sanguinis|parasanguinis|anginosus|constellatus|intermedius|vestibularis|viridans|gordonii|salivarius|mutans|oral streptococc\w*)\b"),
        ("Other streptococcal infection", r".")],
    "Vibrio infection (non-cholera)": [
        ("Non-O1/non-O139 Vibrio cholerae infection", r"non-?\s?O1|non-?\s?O139|non-?toxigenic"),
        ("Vibrio cholerae extraintestinal infection (serogroup not stated)", r"cholerae"),
        ("Vibrio vulnificus infection", r"vulnificus"), ("Vibrio parahaemolyticus infection", r"parahaemolyticus"),
        ("Vibrio alginolyticus infection", r"alginolyticus"), ("Other Vibrio infection", r".")],
    STAPH_AUREUS: [("MRSA infection", r"MRSA|methicillin-?resistant"), ("MSSA / S. aureus infection", r".")],
    "Schistosomiasis": [
        ("Schistosoma haematobium (urogenital) infection", r"haematobium|urogenital|urinary|bladder|genital"),
        ("Schistosoma mansoni infection", r"mansoni"), ("Schistosoma japonicum infection", r"japonicum"),
        ("Neuroschistosomiasis", r"neuro|spinal|cerebral"), ("Schistosomiasis, species unspecified", r".")],
    "Chagas disease": [("Acute Chagas disease", r"acute|reactivation"), ("Chronic Chagas disease", r"chronic|cardiomyopathy|megacolon|megaesophagus"),
                       ("Chagas disease, phase unspecified", r".")],
}
_SPECIFIC = {g: [(n, re.compile(p, re.IGNORECASE)) for n, p in rules] for g, rules in SPECIFIC_RULES.items()}


# =============================================================================
# Tropical / neglected status per canonical group (prefill; reviewed manually
# in data/processed/step2/tropical_groups.csv, which takes precedence).
# =============================================================================
WHO_NTD = {  # WHO neglected tropical diseases (2021-2030 road map) present as groups here
    "Buruli ulcer", "Chagas disease", "Dengue", "Chikungunya", "Dracunculiasis", "Echinococcosis",
    "Fascioliasis", "Clonorchiasis / opisthorchiasis", "Paragonimiasis", "African trypanosomiasis",
    "Leishmaniasis", "Leprosy", "Filariasis", "Mycetoma", "Chromoblastomycosis", "Sporotrichosis",
    "Paracoccidioidomycosis", "Basidiobolomycosis", "Onchocerciasis", "Rabies", "Scabies", "Tungiasis",
    "Myiasis", "Schistosomiasis", "Ascariasis", "Hookworm infection", "Trichuriasis", "Strongyloidiasis",
    "Cysticercosis", "Taeniasis", "Trachoma", "Yaws",
}
CLASSIC_TROPICAL = {  # classic tropical infections (not on the WHO NTD list)
    "Malaria", "Zika", "Yellow fever", "Japanese encephalitis", "Leptospirosis", "Melioidosis", "Glanders",
    "Scrub typhus", "Murine typhus", "Epidemic typhus", "Enteric fever (typhoid/paratyphoid)", "Cholera",
    "Shigellosis", "Amoebiasis", "Talaromycosis", "Histoplasmosis", "Viral hemorrhagic fever",
    "Hepatitis E", "Loiasis", "Plague", "Relapsing fever", "Angiostrongyliasis", "Gnathostomiasis",
    "Brucellosis", "Tuberculosis",
}
TROPICAL_NOTES = {
    "Tuberculosis": "not an NTD; global, highest burden in tropical LMICs - review",
    "Brucellosis": "zoonosis endemic in Mediterranean / Middle East / Central Asia - review",
    "Histoplasmosis": "endemic mycosis (Americas, Africa, Asia); also temperate US - review",
    "Shigellosis": "global; burden in tropical LMICs - review",
    "Hantavirus infection": "mostly temperate (Americas HPS, Eurasia HFRS) - review",
    "Rickettsiosis (spotted fever and other)": "mixed: Mediterranean, RMSF, African tick-bite fever - review",
    "Basidiobolomycosis": "tropical subcutaneous mycosis (WHO 'other deep mycoses')",
    "Myiasis": "WHO 'scabies and other ectoparasitoses'",
    "Dirofilariasis": "zoonotic dog filaria, worldwide - review",
    "Toxocariasis": "neglected infection of poverty, worldwide - review",
    "Glanders": "rare; endemic Asia / Middle East / Africa",
    "Vibrio infection (non-cholera)": "warm coastal waters worldwide - review",
}


def tropical_prefill(group: str):
    if group in WHO_NTD:
        return "yes", "WHO NTD", TROPICAL_NOTES.get(group, "")
    if group in CLASSIC_TROPICAL:
        return "yes", "classic tropical", TROPICAL_NOTES.get(group, "")
    return "no", "", TROPICAL_NOTES.get(group, "")


def update_tropical_csv(groups_with_n: dict, path: Path) -> pd.DataFrame:
    """Append groups missing from the reviewed CSV (prefilled); never overwrite rows."""
    if path.exists():
        tab = pd.read_csv(path, dtype=str).fillna("")
    else:
        tab = pd.DataFrame(columns=["canonical_group", "tropical_or_neglected", "basis", "note"])
    known = set(tab["canonical_group"])
    all_groups = [n for n, _ in CANONICAL_RULES] + sorted(groups_with_n)
    new = []
    for g in dict.fromkeys(all_groups):
        if g and g not in known:
            yes_no, basis, note = tropical_prefill(g)
            new.append({"canonical_group": g, "tropical_or_neglected": yes_no, "basis": basis or "prefill: not tropical",
                        "note": note})
    if new:
        tab = pd.concat([tab, pd.DataFrame(new)], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(path, index=False, encoding="utf-8-sig")
    return tab


# =============================================================================
# Mapping
# =============================================================================
def canonical(s):
    """Return (canonical name, rule name) or (None, None) for one string."""
    if not isinstance(s, str) or not s.strip():
        return None, None
    for name, rx in _RULES:
        if rx.search(s):
            return name, name
    return None, None


def split_parts(s):
    """'Chlamydia psittaci and Cryptococcus co-infection' -> ['Chlamydia psittaci', 'Cryptococcus']"""
    if not isinstance(s, str) or not s.strip():
        return []
    parts = [TRAILING_RE.sub("", p.strip(" ,.")) for p in SPLIT_RE.split(s)]
    return [p for p in parts if p]


def clean_fallback(s):
    s = re.sub(r"\s+", " ", s).strip(" ,.")
    return s[:1].upper() + s[1:]


def _str(v):
    return v if isinstance(v, str) else ""


def pathogen_genus(pathogen):
    """'Abiotrophia defectiva' -> 'Abiotrophia'; None if no organism is named."""
    for part in split_parts(pathogen) + re.split(r",\s*", _str(pathogen)):
        m = re.match(r"([A-Z][a-z]{3,})(?:\s+(?:[a-z]{3,}|spp?\.?)\b|$)", part.strip())
        if m and m.group(1).lower() not in NOT_GENUS:
            return m.group(1)
    return None


def is_syndrome(s):
    return bool(SYNDROME_RE.match(_str(s).strip(" .")))


def map_case(rec):
    """Returns (group, source, conflict, has_other_infection, other_infections, n_same_organism_dropped)."""
    spec, grp, pathogen = rec.get("primary_infection_specific"), rec.get("disease_group"), rec.get("pathogen")
    spec_parts, grp_parts = split_parts(spec), split_parts(grp)
    spec_c = [canonical(p)[0] for p in spec_parts]
    grp_c = [canonical(p)[0] for p in grp_parts]
    spec_primary = spec_c[0] if spec_c else None
    grp_primary = grp_c[0] if grp_c else None

    conflict = bool(spec_primary and grp_primary and spec_primary != grp_primary)
    path_c = next((c for c in (canonical(p)[0] for p in split_parts(pathogen)) if c), None)
    if not spec_parts and not grp_parts:
        group, source = None, "no_infection"
    elif spec_primary and (conflict or not grp_primary):
        group, source = spec_primary, "specific_conflict" if conflict else "specific"
    elif grp_primary:
        group, source = grp_primary, "group"
    elif path_c:
        group, source = path_c, "pathogen"
    else:
        name = grp_parts[0] if grp_parts else spec_parts[0]
        if is_syndrome(name) or (spec_parts and is_syndrome(spec_parts[0]) and not grp_parts):
            genus = pathogen_genus(pathogen)
            group, source = (f"{genus} infection", "pathogen_genus") if genus else (SYNDROME_GROUP, "syndrome_only")
        else:
            group, source = clean_fallback(name), "unmapped"

    # staphylococci: decided from the specific name + pathogen, not disease_group
    if group in (STAPH_AUREUS, STAPH_OTHER):
        group = STAPH_AUREUS if AUREUS_RE.search(_str(spec) + " " + _str(pathogen)) else STAPH_OTHER
    # cholera: non-O1 / non-O139 V. cholerae is not cholera
    if group == "Cholera" and (NON_O1_RE.search(_str(spec) + " " + _str(pathogen)) or not CHOLERA_PICTURE_RE.search(
            _str(spec) + " " + _str(rec.get("final_diagnosis")))):
        group = "Vibrio infection (non-cholera)"
    # generic herpesvirus name, but the pathogen names a specific herpesvirus
    if group == "Other herpesvirus infection" and path_c and path_c != group:
        group = path_c
    # Burkholderia group with B. pseudomallei / B. mallei as pathogen
    if group == BURKHOLDERIA_OTHER and path_c in ("Melioidosis", "Glanders"):
        group = path_c

    # Secondary infections come ONLY from genuinely separate infections:
    #   - the 2nd, 3rd ... parts of a combined primary string ("X and Y"), and
    #   - other_diagnoses entries that map to a disease group (history / ruled-out
    #     / vaccination entries are ignored).
    # The first parts of primary_infection_specific / disease_group and the
    # pathogen all describe the PRIMARY infection, so whatever they mapped to and
    # whatever an override replaced (e.g. raw "Cholera" -> non-cholera Vibrio)
    # is never a secondary group.
    replaced = {spec_primary, grp_primary, path_c, group}
    candidates = [c for c in spec_c[1:] + grp_c[1:] if c]
    for item in rec.get("other_diagnoses") or []:
        if isinstance(item, str) and not NOT_CURRENT_RE.search(item):
            for part in split_parts(item):
                c = canonical(part)[0]
                if c:
                    candidates.append(c)
    secondary = {c for c in candidates if c not in replaced}
    # v3: same-organism dedup (e.g. "Typhoid fever" + "Salmonellosis" for one S. Typhi infection):
    # (a) drop the partner of the primary group; (b) if both members of a pair are
    # listed as other infections, keep the first (more specific) one of the pair
    same_org = SAME_ORGANISM.get(group, set()) & secondary
    for keep, drop in _SAME_ORGANISM_PAIRS:
        if keep in secondary and drop in secondary:
            same_org.add(drop)
    secondary -= same_org
    # an "other infection" needs a primary infection (no_infection cases keep the
    # list for information, but are never flagged)
    has_other = bool(secondary) and group is not None
    return group, source, conflict, has_other, sorted(secondary), len(same_org)


def specific_name(group, rec):
    """Second-level label inside the canonical group."""
    if group is None:
        return None
    spec_parts = split_parts(rec.get("primary_infection_specific"))
    spec = spec_parts[0] if spec_parts else ""
    if group == "Vibrio infection (non-cholera)" and NON_O1_RE.search(
            _str(rec.get("primary_infection_specific")) + " " + _str(rec.get("pathogen"))):
        return "Non-O1/non-O139 Vibrio cholerae infection"
    rules = _SPECIFIC.get(group)
    if rules:
        # the specific name first; pathogen / final diagnosis only as fallback
        for text in (spec, f"{spec} {_str(rec.get('pathogen'))} {_str(rec.get('final_diagnosis'))}"):
            for name, rx in rules:
                if rx.pattern != "." and rx.search(text):
                    return name
        return rules[-1][0] if rules[-1][1].pattern == "." else clean_fallback(spec or group)
    return clean_fallback(spec) if spec else group


# =============================================================================
def freeze_rules() -> str:
    """sha256 of this file; stored on the first run of RULES_VERSION, checked afterwards."""
    # line endings are normalised (CRLF -> LF) so that a git checkout on Windows
    # (core.autocrlf) does not change the hash (rules v5)
    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if not FROZEN_RULES_PATH.exists():
        FROZEN_RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
        FROZEN_RULES_PATH.write_text(sha + "\n", encoding="utf-8")
        print(f"Froze normalize rules {RULES_VERSION}: {sha[:16]} -> {FROZEN_RULES_PATH}")
    frozen = FROZEN_RULES_PATH.read_text(encoding="utf-8").strip()
    if frozen != sha:
        sys.exit(f"{Path(__file__).name} differs from the frozen rules {RULES_VERSION} ({FROZEN_RULES_PATH}). "
                 f"Set a new RULES_VERSION instead of editing {RULES_VERSION}.")
    return sha


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/processed/step2/v2/labels_raw.jsonl")
    ap.add_argument("--out_dir", default="data/processed/step2")
    ap.add_argument("--tropical_csv", default=str(TROPICAL_CSV))
    ap.add_argument("--cases", default="data/processed/step2/keyword_filtered.parquet",
                    help="case titles + texts (for the non-single-case article rule)")
    args = ap.parse_args()
    rules_sha = freeze_rules()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    recs = [json.loads(l) for l in open(args.labels, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(recs).drop_duplicates("case_id", keep="last").reset_index(drop=True)
    print(f"{len(df)} labelled cases from {args.labels}")

    rec_list = df.to_dict("records")
    mapped = [map_case(r) for r in rec_list]
    df["canonical_group"] = [m[0] for m in mapped]
    df["mapping_source"] = [m[1] for m in mapped]
    df["group_conflict"] = [m[2] for m in mapped]
    df["has_other_infection"] = [m[3] for m in mapped]
    df["other_infections_llm"] = ["; ".join(m[4]) for m in mapped]
    n_same_org = sum(m[5] for m in mapped)
    n_same_org_cases = sum(1 for m in mapped if m[5])
    df["disease_specific"] = [specific_name(m[0], r) for m, r in zip(mapped, rec_list)]

    cases = pd.read_parquet(args.cases, columns=["case_id", "title", "case_text"]).set_index("case_id")
    df["non_single_case_article"] = [
        non_single_case_article(cases.at[c, "title"], cases.at[c, "case_text"]) if c in cases.index else False
        for c in df["case_id"]]
    n_no_text = int((~df["case_id"].isin(cases.index)).sum())

    df["immune_sequela"] = [bool(SEQUELA_RE.search(_str(r.get("primary_infection_specific")) + " "
                                                   + _str(r.get("disease_group")))) for r in rec_list]
    df["rules_version"] = RULES_VERSION
    tab = update_tropical_csv(Counter(df["canonical_group"].dropna()), Path(args.tropical_csv))
    trop = dict(zip(tab["canonical_group"], tab["tropical_or_neglected"]))
    df["tropical"] = df["canonical_group"].map(trop)
    # first failing criterion = exclusion_reason ("" if eligible)
    criteria = [
        ("no_infection", df["primary_infection_specific"].isna() | df["canonical_group"].isna()),
        ("not_human", ~df["is_human_patient"].eq(True)),
        ("not_single_patient", ~df["is_single_patient_case"].eq(True)),
        ("non_single_case_article", df["non_single_case_article"]),
        ("infection_role_incidental", ~df["infection_role"].isin(ELIGIBLE_ROLES)),
        ("syndrome_only", df["canonical_group"].eq(SYNDROME_GROUP)),
        ("immune_sequela", df["immune_sequela"]),
    ]
    reason = pd.Series("", index=df.index)
    for name, mask in reversed(criteria):
        reason = reason.mask(mask, name)
    df["exclusion_reason"] = reason
    df["eligible"] = reason.eq("")

    # ---- lookup table: every raw string (both fields, every split part) ------
    rows = Counter()
    for r in rec_list:
        for field in ("disease_group", "primary_infection_specific"):
            raw = r.get(field)
            if not isinstance(raw, str) or not raw.strip():
                continue
            for part in split_parts(raw):
                canon, rule = canonical(part)
                rows[(field, raw, part, canon or clean_fallback(part), "rule" if canon else "unmapped")] += 1
    lookup = pd.DataFrame([dict(source_field=k[0], raw_string=k[1], part=k[2], canonical_group=k[3],
                                matched_by=k[4], n=v) for k, v in rows.items()])
    lookup = lookup.sort_values(["canonical_group", "source_field", "n"], ascending=[True, True, False])
    lookup.to_csv(out / "group_lookup.csv", index=False, encoding="utf-8-sig")

    cols = ["case_id", "canonical_group", "disease_specific", "mapping_source", "group_conflict",
            "has_other_infection", "other_infections_llm", "tropical", "eligible", "exclusion_reason",
            "immune_sequela", "non_single_case_article", "disease_group", "primary_infection_specific", "pathogen",
            "infection_role", "diagnosis_confirmed", "is_human_patient", "is_single_patient_case", "multi_patient",
            "prompt_version", "rules_version"]
    df[[c for c in cols if c in df.columns]].to_parquet(out / "case_groups.parquet", index=False)

    # ---- summary for manual review ---------------------------------------------
    raw_by_group, spec_by_group = defaultdict(Counter), defaultdict(Counter)
    for r in df.itertuples():
        if r.canonical_group:
            raw_by_group[r.canonical_group][str(r.disease_group)] += 1
            spec_by_group[r.canonical_group][str(r.disease_specific)] += 1
    summ = (df[df["canonical_group"].notna()].groupby("canonical_group")
            .agg(n_cases=("case_id", "size"), n_eligible=("eligible", "sum"),
                 tropical=("tropical", "first"), n_has_other_infection=("has_other_infection", "sum"),
                 n_conflict_resolved=("group_conflict", "sum"),
                 source=("mapping_source", lambda s: ", ".join(sorted(set(s)))))
            .sort_values(["n_eligible", "n_cases"], ascending=False))
    summ["disease_specific"] = ["; ".join(f"{k} ({v})" for k, v in spec_by_group[g].most_common()) for g in summ.index]
    summ["raw_disease_group_strings"] = [
        "; ".join(f"{k} ({v})" for k, v in raw_by_group[g].most_common()) for g in summ.index]
    summ.to_csv(out / "group_summary.csv", encoding="utf-8-sig")

    src = df["mapping_source"].value_counts()
    md = ["# Canonical disease groups (for manual review before choosing the top 30)", "",
          f"- Source: `{args.labels}` ({len(df)} labelled cases)",
          f"- Tropical status per group from `{args.tropical_csv}` (not the per-case LLM flag)",
          "- Mapping source: " + ", ".join(f"{k} {v}" for k, v in src.items()),
          f"- Eligible (human, single patient, infection, not a multi-case article, role "
          f"main/cause_of_complication/coinfection, not syndrome-only, not an immune sequela): "
          f"{int(df['eligible'].sum())}",
          f"- Multi-case articles flagged (non_single_case_article): {int(df['non_single_case_article'].sum())} "
          f"cases, of which excluded for this reason only: "
          f"{int((df['exclusion_reason'] == 'non_single_case_article').sum())}",
          "- Exclusion reasons: " + ", ".join(f"{k} {v}" for k, v in df["exclusion_reason"].replace("", "eligible")
                                              .value_counts().items()),
          f"- has_other_infection: {int(df['has_other_infection'].sum())} ({OTHER_INFECTIONS_NOTE}); "
          f"same-organism duplicates dropped: {n_same_org} in {n_same_org_cases} cases",
          f"- Immune sequelae (rheumatic fever, post-infectious GN; not eligible): {int(df['immune_sequela'].sum())}",
          f"- Normalize rules {RULES_VERSION}, sha256 `{rules_sha[:16]}`",
          "",
          "> **Note:** the `tropical` column is for reporting only. The top-30 selection uses the "
          "`eligible` counts over ALL infectious groups (tropical or not).",
          "", "| # | canonical_group | cases | eligible | tropical | mapped by | disease_specific (n) | raw disease_group strings (n) |",
          "|---|---|---|---|---|---|---|---|"]
    for i, (g, r) in enumerate(summ.iterrows(), 1):
        md.append(f"| {i} | {g} | {r.n_cases} | {r.n_eligible} | {r.tropical} | {r.source} | "
                  f"{r.disease_specific.replace('|', '/')} | {r.raw_disease_group_strings.replace('|', '/')} |")
    (out / "group_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    readme = [f"# Step 2C group normalisation output", "",
              f"- Rules: `scripts/step2c_normalize_groups.py`, normalize rules **{RULES_VERSION}**",
              f"- Rules file sha256: `{rules_sha}` (frozen in `{FROZEN_RULES_PATH}`)",
              f"- Input: `{args.labels}` ({len(df)} cases)",
              f"- Case titles / texts: `{args.cases}` (cases not found: {n_no_text})",
              f"- Tropical lookup: `{args.tropical_csv}`",
              f"- Run at: {dt.datetime.now().isoformat(timespec='seconds')}", "",
              "The same rules version must be applied unchanged to the full corpus; the script refuses "
              "to run if the rules file no longer matches the frozen hash.", "",
              "## Columns", "",
              "- `canonical_group` / `disease_specific`: two-level PRIMARY label (used for the top 30).",
              "- `eligible` / `exclusion_reason`: eligibility for the top-30 / splits; the reason is the first "
              "failing criterion (no_infection, not_human, not_single_patient, non_single_case_article, "
              "infection_role_incidental, syndrome_only, immune_sequela).",
              "- `tropical`: from the reviewed tropical_groups.csv; reporting only.",
              f"- `has_other_infection` / `other_infections_llm`: {OTHER_INFECTIONS_NOTE}",
              f"  Same-organism pairs are never other infections of each other (dropped here: {n_same_org} "
              f"in {n_same_org_cases} cases)."]
    (out / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
