"""Persistent ChromaDB collection with duplicate-safe ingestion."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import chromadb

from .chunking import Chunk, chunk_pages
from .config import COLLECTION_NAME, DB_DIR, DocumentNotFoundError, PDF_PATH
from .document_loader import load_pages

EmbedFn = Callable[[list[str]], list[list[float]]]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_collection(chunks: list[Chunk], doc_hash: str, embed_fn: EmbedFn,
                      db_dir: Path = DB_DIR, force: bool = False):
    """Return (collection, rebuilt). Re-embeds only if forced, empty or the PDF changed."""
    client = chromadb.PersistentClient(path=str(db_dir))
    existing = None
    try:
        existing = client.get_collection(COLLECTION_NAME)
    except Exception:
        existing = None

    if existing is not None and not force:
        same_doc = (existing.metadata or {}).get("doc_hash") == doc_hash
        if same_doc and existing.count() == len(chunks) and existing.count() > 0:
            return existing, False          # reuse - no duplicates on restart

    if existing is not None:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine", "doc_hash": doc_hash}
    )
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embed_fn([c.text for c in chunks]),
        metadatas=[c.metadata() for c in chunks],
    )
    return collection, True


def ingest(embed_fn: EmbedFn, pdf_path: Path = PDF_PATH, db_dir: Path = DB_DIR,
           force: bool = False):
    """Full pipeline: PDF -> pages -> chunks -> embeddings -> ChromaDB."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise DocumentNotFoundError(
            f"Policy PDF not found at: {pdf_path}\n"
            "Place the Leave Policy PDF at documents/hr_policy.pdf and try again."
        )
    chunks = chunk_pages(load_pages(pdf_path))
    return ensure_collection(chunks, file_hash(pdf_path), embed_fn, db_dir, force)
