"""
RAG step 2 (T18) - embed the corpus and build a FAISS index. CPU only, no API calls.

Text modes (--mode):
  chunk  every case split into windows of --chunk_tokens (default 400, allowed 300-500) model
         tokens with --overlap (default 50) tokens of overlap; the last window ends at the text end;
  head   one vector per case: the first --head_tokens (default 510 = 512 minus [CLS]/[SEP]) tokens,
         where the presentation usually is.
Token counts use the embedding model's own tokenizer; chunk text is cut from the original text at
token offsets (no re-joined word pieces). Vectors are L2-normalised; FAISS IndexFlatIP (exact
inner product = cosine).

Outputs (data/processed/rag/index/<model>__<mode>/): index.faiss, chunks.parquet (row i = vector i:
chunk_id, case_id, article_id, label, disease_specific, pool, chunk_no, n_chunks_case, tok_start,
tok_end, text), meta.json (model, dims, parameters, corpus sha, build / embed seconds, sizes).

  python scripts/rag/build_index.py --model bge-small --mode chunk
  python scripts/rag/build_index.py --model pubmedbert --mode head
  python scripts/rag/build_index.py --all          # both models x both modes
"""

import argparse
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def make_chunks(tokenizer, text: str, mode: str, chunk_tokens: int, overlap: int, head_tokens: int) -> list:
    """[(tok_start, tok_end, text)] for one case."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    off = enc["offset_mapping"]
    n = len(off)
    if n == 0:
        return []
    if mode == "head":
        e = min(n, head_tokens)
        return [(0, e, text[:off[e - 1][1]])]
    out, stride, s = [], chunk_tokens - overlap, 0
    while True:
        e = min(n, s + chunk_tokens)
        out.append((s, e, text[off[s][0]:off[e - 1][1]]))
        if e == n:
            return out
        s += stride


def build_one(model_name: str, mode: str, args, model=None) -> dict:
    corpus = pd.read_parquet(args.corpus)
    import faiss
    import torch
    t0 = time.time()
    model = model or C.load_model(model_name)
    tok = model.tokenizer
    limit = min(model.max_seq_length, 512) - 2          # room for [CLS] / [SEP]
    if mode == "chunk" and not (300 <= args.chunk_tokens <= 500 and args.chunk_tokens <= limit
                                and 0 <= args.overlap < args.chunk_tokens):
        sys.exit(f"--chunk_tokens must be 300-500 and <= {limit}, 0 <= --overlap < chunk_tokens")
    head = min(args.head_tokens, limit)
    rows = []
    for r in corpus.itertuples(index=False):
        ch = make_chunks(tok, r.case_text, mode, args.chunk_tokens, args.overlap, head)
        for i, (s, e, text) in enumerate(ch):
            rows.append({"chunk_id": f"{r.case_id}#{i}", "case_id": r.case_id, "article_id": r.article_id,
                         "label": r.label, "disease_specific": r.disease_specific, "pool": r.pool,
                         "chunk_no": i, "n_chunks_case": len(ch), "tok_start": s, "tok_end": e, "text": text})
    chunks = pd.DataFrame(rows)
    t1 = time.time()
    vecs = C.encode(model, chunks["text"], batch_size=args.batch_size, show_progress=True)
    t2 = time.time()
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    out = C.index_dir(model_name, mode)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    chunks.to_parquet(out / "chunks.parquet", index=False)
    manifest = json.loads(C.CORPUS_MANIFEST.read_text(encoding="utf-8")) if C.CORPUS_MANIFEST.exists() else {}
    ntok = chunks["tok_end"] - chunks["tok_start"]
    meta = {"model": C.model_id(model_name), "model_alias": model_name, "mode": mode, "dim": int(vecs.shape[1]),
            "max_seq_length": int(model.max_seq_length), "normalized": True, "faiss_index": "IndexFlatIP",
            "chunk_tokens": args.chunk_tokens if mode == "chunk" else None,
            "overlap": args.overlap if mode == "chunk" else None, "head_tokens": head if mode == "head" else None,
            "corpus": str(args.corpus), "corpus_case_ids_sha256": C.ids_sha256(corpus["case_id"]),
            "corpus_manifest_sha256": manifest.get("case_ids_sha256"),
            "n_cases": int(corpus["case_id"].nunique()), "n_chunks": len(chunks),
            "tokens_per_chunk": {"mean": round(float(ntok.mean()), 1), "max": int(ntok.max())},
            "cases_truncated_by_head": int((corpus["case_id"].map(chunks.groupby("case_id")["tok_end"].max())
                                            >= head).sum()) if mode == "head" else None,
            "seconds": {"load_and_chunk": round(t1 - t0, 1), "embed": round(t2 - t1, 1),
                        "total": round(time.time() - t0, 1)},
            "bytes": {"index.faiss": (out / "index.faiss").stat().st_size,
                      "chunks.parquet": (out / "chunks.parquet").stat().st_size},
            "cpu": platform.processor(), "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
            "faiss": faiss.__version__, "built_at": dt.datetime.now().isoformat(timespec="seconds")}
    C.write_json(out / "meta.json", meta)
    print(f"[{model_name} / {mode}] {meta['n_cases']} cases -> {meta['n_chunks']} vectors x {meta['dim']} dims | "
          f"tokens/chunk mean {meta['tokens_per_chunk']['mean']} | chunking {meta['seconds']['load_and_chunk']} s, "
          f"embedding {meta['seconds']['embed']} s, total {meta['seconds']['total']} s | index "
          f"{meta['bytes']['index.faiss'] / 1e6:.1f} MB + chunks {meta['bytes']['chunks.parquet'] / 1e6:.1f} MB -> {out}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=C.DEFAULT_MODEL, help=f"alias {list(C.MODELS)} or a Hugging Face id")
    ap.add_argument("--mode", default="chunk", choices=C.MODES)
    ap.add_argument("--all", action="store_true", help="both default models x both modes")
    ap.add_argument("--corpus", default=str(C.CORPUS_PATH))
    ap.add_argument("--chunk_tokens", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--head_tokens", type=int, default=510)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    if not Path(args.corpus).exists():
        sys.exit(f"{args.corpus} missing: run scripts/rag/build_corpus.py first")
    if args.all:
        for m in C.MODELS:
            model = C.load_model(m)
            for mode in C.MODES:
                build_one(m, mode, args, model)
    else:
        build_one(args.model, args.mode, args)


if __name__ == "__main__":
    main()
