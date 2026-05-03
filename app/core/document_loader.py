"""
app/core/document_loader.py
Loads documents from files or folders.
Supported formats: PDF, DOCX, TXT, Markdown, CSV.
"""
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    CSVLoader,
)


_LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".markdown": UnstructuredMarkdownLoader,
    ".csv": CSVLoader,
}


def _load_file(path: str) -> List[Document]:
    """Load a single file and return a list of LangChain Documents."""
    ext = Path(path).suffix.lower()
    loader_cls = _LOADER_MAP.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext!r} ({path})")
    loader = loader_cls(path)
    docs = loader.load()
    # Ensure every document carries the source path
    for doc in docs:
        doc.metadata.setdefault("source", path)
    return docs


def load_documents(paths: List[str]) -> List[Document]:
    """
    Load documents from a list of file paths.
    Returns a flat list of LangChain Documents.
    """
    all_docs: List[Document] = []
    errors: List[str] = []
    for path in paths:
        try:
            docs = _load_file(path)
            all_docs.extend(docs)
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    if errors:
        raise RuntimeError("Some files failed to load:\n" + "\n".join(errors))
    return all_docs


def collect_files_from_folder(folder: str, recursive: bool = True) -> List[str]:
    """
    Return all supported file paths under `folder`.
    """
    folder_path = Path(folder)
    found: List[str] = []
    pattern = "**/*" if recursive else "*"
    for p in folder_path.glob(pattern):
        if p.is_file() and p.suffix.lower() in _LOADER_MAP:
            found.append(str(p))
    return sorted(found)


def supported_extensions() -> List[str]:
    return list(_LOADER_MAP.keys())
