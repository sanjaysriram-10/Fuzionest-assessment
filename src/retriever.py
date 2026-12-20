"""Top-k semantic retrieval from ChromaDB."""
from __future__ import annotations

from .config import TOP_K
from .vector_store import EmbedFn


def retrieve(collection, question: str, embed_fn: EmbedFn, k: int = TOP_K) -> list[dict]:
    """Return the k most similar chunks as dicts: text, metadata, distance."""
    if not question.strip():
        raise ValueError("Question must not be empty.")
    n = min(k, collection.count())
    if n == 0:
        raise ValueError("The vector database is empty. Rebuild it from the menu.")
    res = collection.query(query_embeddings=embed_fn([question]), n_results=n,
                           include=["documents", "metadatas", "distances"])
    return [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
