"""
app/core/vector_store.py
FAISS-based vector store with full CRUD operations.
The index is persisted to disk after every mutating operation.
"""
import json
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.core.config import VECTOR_STORE_PATH
from app.core.embeddings import get_embeddings

_INDEX_DIR = VECTOR_STORE_PATH
_FAISS_NAME = "index"
_META_FILE = _INDEX_DIR / "metadata.json"


# ── Persistence helpers ──────────────────────────────────────────────────────

def _save(store: FAISS) -> None:
    """Persist the FAISS index to disk."""
    store.save_local(str(_INDEX_DIR), index_name=_FAISS_NAME)


def _load_meta() -> dict:
    if _META_FILE.exists():
        with open(_META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_meta(meta: dict) -> None:
    with open(_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def index_exists() -> bool:
    """Return True if a persisted FAISS index is found on disk."""
    return (_INDEX_DIR / f"{_FAISS_NAME}.faiss").exists()


# ── Public API ───────────────────────────────────────────────────────────────

def build_index(chunks: List[Document]) -> FAISS:
    """
    Create a brand-new FAISS index from a list of chunks and persist it.
    Each chunk gets a unique ID stored in its metadata.
    """
    embeddings = get_embeddings()
    # Assign stable IDs
    ids = [str(uuid.uuid4()) for _ in chunks]
    for chunk, cid in zip(chunks, ids):
        chunk.metadata["doc_id"] = cid

    store = FAISS.from_documents(chunks, embeddings)
    _save(store)
    return store


def load_index() -> Optional[FAISS]:
    """Load and return the persisted FAISS index, or None if not found."""
    if not index_exists():
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(
        str(_INDEX_DIR),
        embeddings,
        index_name=_FAISS_NAME,
        allow_dangerous_deserialization=True,
    )


def add_chunks(chunks: List[Document]) -> FAISS:
    """Add new chunks to an existing index (or create one if absent)."""
    ids = [str(uuid.uuid4()) for _ in chunks]
    for chunk, cid in zip(chunks, ids):
        chunk.metadata["doc_id"] = cid

    store = load_index()
    if store is None:
        return build_index(chunks)

    store.add_documents(chunks)
    _save(store)
    return store


def get_all_chunks() -> List[Document]:
    """
    Return every document stored in the FAISS index as a list.
    """
    store = load_index()
    if store is None:
        return []
    # Access the underlying docstore
    docs = list(store.docstore._dict.values())
    return docs


def delete_by_source(source_path: str) -> int:
    """
    Remove all chunks whose metadata['source'] matches source_path.
    Returns the number of chunks deleted.
    """
    store = load_index()
    if store is None:
        return 0

    # Find internal FAISS IDs to delete
    ids_to_delete = [
        doc_id
        for doc_id, doc in store.docstore._dict.items()
        if doc.metadata.get("source") == source_path
    ]
    if not ids_to_delete:
        return 0

    store.delete(ids_to_delete)
    _save(store)
    return len(ids_to_delete)


def delete_chunk_by_id(doc_id: str) -> bool:
    """
    Remove a single chunk by its internal FAISS docstore ID.
    Returns True if deleted, False if not found.
    """
    store = load_index()
    if store is None:
        return False
    if doc_id not in store.docstore._dict:
        return False
    store.delete([doc_id])
    _save(store)
    return True


def update_chunk(doc_id: str, new_text: str) -> bool:
    """
    Replace the page_content of a chunk in-place and re-embed it.
    Returns True on success, False if the chunk ID was not found.
    """
    store = load_index()
    if store is None or doc_id not in store.docstore._dict:
        return False

    old_doc = store.docstore._dict[doc_id]
    # Delete old entry, re-add with updated text
    store.delete([doc_id])
    new_doc = Document(page_content=new_text, metadata=old_doc.metadata)
    store.add_documents([new_doc])
    _save(store)
    return True


def get_unique_sources() -> List[str]:
    """Return a sorted list of unique source file paths in the index."""
    chunks = get_all_chunks()
    sources = sorted({c.metadata.get("source", "unknown") for c in chunks})
    return sources


def similarity_search_with_scores(
    query: str, k: int = 5
) -> List[Tuple[Document, float]]:
    """
    Run a similarity search and return (Document, score) pairs.
    Score is the raw L2 distance (lower = more similar).
    """
    store = load_index()
    if store is None:
        return []
    return store.similarity_search_with_score(query, k=k)
