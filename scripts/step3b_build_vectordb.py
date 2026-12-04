from pathlib import Path
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = PROJECT_ROOT / "data" / "processed" / "rag"
RAG_POOL_PATH = RAG_DIR / "rag_pool.parquet"
CHROMA_DIR = RAG_DIR / "chroma_rag_db"

COLLECTION_NAME = "clinical_rag_top20"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

MAX_CASES_PER_LABEL = 150
CHUNK_SIZE_WORDS = 350
CHUNK_OVERLAP_WORDS = 50


def detect_text_column(df: pd.DataFrame) -> str:
    preferred = ["case_text", "text", "full_text", "abstract", "content", "patient_text"]
    for col in preferred:
        if col in df.columns:
            return col
    raise ValueError(f"Không tìm thấy cột văn bản trong các cột: {list(df.columns)}")


def select_balanced_pool(df: pd.DataFrame, max_per_label: int = 150) -> pd.DataFrame:
    df = df.copy()
    df["is_rag_only"] = (df["pool"].astype(str) == "rag_only").astype(int)
    df_sorted = df.sort_values(
        by=["label", "is_rag_only", "case_id"],
        ascending=[True, False, True],
    )
    return (
        df_sorted.groupby("label", group_keys=False)
        .head(max_per_label)
        .drop(columns=["is_rag_only"])
        .reset_index(drop=True)
    )


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 50) -> list[str]:
    words = str(text).split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
    return chunks


def get_chroma_collection():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_db(rebuild: bool = True):
    if not RAG_POOL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {RAG_POOL_PATH}")

    print(f"Đang đọc dữ liệu từ: {RAG_POOL_PATH}")
    df = pd.read_parquet(RAG_POOL_PATH)
    print(f"Tổng số ca trong rag_pool.parquet: {len(df)}")

    required_cols = {"case_id", "article_id", "label", "pool"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu các cột metadata bắt buộc: {missing}")

    text_col = detect_text_column(df)
    print(f"Sử dụng cột văn bản gốc: '{text_col}'")

    df_selected = select_balanced_pool(df, max_per_label=MAX_CASES_PER_LABEL)
    print(f"Số ca sau lọc tối đa {MAX_CASES_PER_LABEL} ca/bệnh (ưu tiên rag_only): {len(df_selected)}")
    print("Phân bố theo pool sau lọc:\n", df_selected["pool"].value_counts().to_string())

    if rebuild and CHROMA_DIR.exists():
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = get_chroma_collection()

    ids, documents, metadatas = [], [], []
    for row in df_selected.itertuples(index=False):
        raw_text = getattr(row, text_col)
        if pd.isna(raw_text) or not str(raw_text).strip():
            continue
        chunks = chunk_text(str(raw_text), CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
        for idx, ch in enumerate(chunks):
            ids.append(f"{row.case_id}__chunk_{idx}")
            documents.append(ch)
            metadatas.append(
                {
                    "case_id": str(row.case_id),
                    "article_id": str(row.article_id),
                    "label": str(row.label),
                    "pool": str(row.pool),
                    "chunk_index": idx,
                }
            )

    print(f"Tổng số đoạn (chunks) cần nhúng vector: {len(ids)}")
    batch_size = 256
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )
        if (i // batch_size) % 5 == 0 or (i + batch_size) >= len(ids):
            print(f"Đã lưu {min(i + batch_size, len(ids))} / {len(ids)} chunks...")

    print(f"Hoàn tất dựng Vector DB tại: {CHROMA_DIR}")


def retrieve_similar_cases(
    query_text: str,
    query_case_id: str,
    query_article_id: str,
    top_k_cases: int = 5,
    n_chunk_candidates: int = 30,
) -> list[dict]:
    collection = get_chroma_collection()
    results = collection.query(
        query_texts=[query_text],
        n_results=n_chunk_candidates,
        where={
            "$and": [
                {"case_id": {"$ne": str(query_case_id)}},
                {"article_id": {"$ne": str(query_article_id)}},
            ]
        },
    )

    seen_cases = {}
    if not results["ids"] or not results["ids"][0]:
        return []

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        cid = meta["case_id"]
        if cid == str(query_case_id) or meta["article_id"] == str(query_article_id):
            continue
        if cid not in seen_cases:
            seen_cases[cid] = {
                "case_id": cid,
                "article_id": meta["article_id"],
                "label": meta["label"],
                "pool": meta["pool"],
                "distance": float(dist),
                "matched_chunk": doc,
            }
        if len(seen_cases) >= top_k_cases:
            break

    return list(seen_cases.values())


if __name__ == "__main__":
    build_vector_db(rebuild=True)

    df_test = pd.read_parquet(RAG_POOL_PATH)
    tcol = detect_text_column(df_test)
    sample = df_test.iloc[0]
    hits = retrieve_similar_cases(
        query_text=str(sample[tcol])[:1500],
        query_case_id=sample["case_id"],
        query_article_id=sample["article_id"],
        top_k_cases=5,
    )
    print("\nKIỂM TRA TRUY VẤN MẪU")
    for h in hits:
        assert h["case_id"] != str(sample["case_id"])
        assert h["article_id"] != str(sample["article_id"])
        print(f"Case: {h['case_id']} | Article: {h['article_id']} | Label: {h['label']} | Pool: {h['pool']} | Dist: {h['distance']:.4f}")
