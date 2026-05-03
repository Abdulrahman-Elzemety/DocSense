"""
app/core/chunker.py
Splits LangChain Documents into smaller chunks.
Supported strategies:
  - "recursive"  : RecursiveCharacterTextSplitter (default)
  - "character"  : CharacterTextSplitter (fixed-size)
"""
from typing import List, Literal

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter

Strategy = Literal["recursive", "character"]
STRATEGY_LABELS = {
    "recursive": "Recursive Character (recommended)",
    "character": "Character (fixed-size)",
}


def chunk_documents(
    docs: List[Document],
    strategy: Strategy = "recursive",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split a list of Documents into smaller chunks.

    Args:
        docs: Source documents to split.
        strategy: Splitting strategy ('recursive' or 'character').
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of chunked Documents with enriched metadata.
    """
    if strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
    elif strategy == "character":
        splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n\n",
            add_start_index=True,
        )
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    chunks = splitter.split_documents(docs)

    # Tag each chunk with a sequential index within its source file
    _source_counters: dict = {}
    for chunk in chunks:
        src = chunk.metadata.get("source", "unknown")
        idx = _source_counters.get(src, 0)
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_size_used"] = chunk_size
        chunk.metadata["chunk_overlap_used"] = chunk_overlap
        chunk.metadata["strategy_used"] = strategy
        _source_counters[src] = idx + 1

    return chunks
