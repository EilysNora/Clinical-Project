"""Shared paths and helpers of the RAG retrieval module (scripts/rag/). CPU only."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

RAG_DIR = Path("data/processed/rag")
POOL_PATH = RAG_DIR / "rag_pool.parquet"
CORPUS_PATH = RAG_DIR / "corpus.parquet"
CORPUS_MANIFEST = RAG_DIR / "corpus_manifest.json"
INDEX_ROOT = RAG_DIR / "index"
EVAL_DIR = RAG_DIR / "eval"
# exclusion lists picked up by default by retrieve.py (one id per line; see README, Dec 7)
DEFAULT_EXCLUDE_CASES = RAG_DIR / "exclude_case_ids.txt"
DEFAULT_EXCLUDE_ARTICLES = RAG_DIR / "exclude_article_ids.txt"

MODELS = {"bge-small": "BAAI/bge-small-en-v1.5",                  # default, 33M params, 384 dims
          "pubmedbert": "NeuML/pubmedbert-base-embeddings"}       # medical, 110M params, 768 dims
DEFAULT_MODEL = "bge-small"
MODES = ("chunk", "head")

# structured case (agreed format, step 3): demographics / chief_complaint strings, the other six
# fields lists of strings; history_of_present_illness may be a string (older) or a list of sentences
FIELDS = ["demographics", "chief_complaint", "history_of_present_illness", "past_medical_history",
          "exposures_risk_factors", "physical_exam_findings", "lab_findings", "imaging_findings"]
# multi-query retrieval: three views of the case
QUERY_VIEWS = {"complaint_hpi": ["chief_complaint", "history_of_present_illness"],
               "exam_lab_imaging": ["physical_exam_findings", "lab_findings", "imaging_findings"],
               "background": ["demographics", "past_medical_history", "exposures_risk_factors"]}


def model_id(name: str) -> str:
    """Alias (bge-small, pubmedbert) or a Hugging Face model id."""
    return MODELS.get(name, name)


def model_slug(name: str) -> str:
    return model_id(name).replace("/", "__")


def index_dir(model: str, mode: str) -> Path:
    return INDEX_ROOT / f"{model_slug(model)}__{mode}"


def load_model(name: str):
    """SentenceTransformer on CPU (quiet: no tokenizer length warnings)."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import transformers
    transformers.logging.set_verbosity_error()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_id(name), device="cpu")


def encode(model, texts, batch_size=32, show_progress=False) -> np.ndarray:
    """L2-normalised float32 vectors (inner product = cosine)."""
    v = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=show_progress)
    return np.ascontiguousarray(v, dtype="float32")


def field_text(v) -> str:
    """A field value as text: lists (e.g. HPI as a list of sentences) are joined."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x).strip() for x in v if str(x).strip())
    return str(v).strip()


def fields_text(fields: dict, names) -> str:
    """Selected fields of a structured case joined into one query text (empty fields skipped)."""
    return "\n".join(t for t in (field_text(fields.get(f)) for f in names) if t)


def read_ids(path) -> set:
    """One id per line; '#' comments and blank lines ignored. Missing file -> empty set."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        sys.exit(f"exclusion file not found: {p}")
    return {ln.split("#")[0].strip() for ln in p.read_text(encoding="utf-8").splitlines()} - {""}


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
