"""all-MiniLM-L6-v2 embeddings: sentence-transformers if it loads, else ChromaDB's ONNX copy."""
from __future__ import annotations

from .config import EMBEDDING_MODEL

_model = None
_onnx = None


def embed_texts(texts: list[str]) -> list[list[float]]:
    global _model, _onnx
    if _onnx is None:
        try:
            if _model is None:
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer(EMBEDDING_MODEL)
            return _model.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()
        except ImportError:
            # torch/transformers blocked or missing -> same model via ONNX runtime
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            _onnx = ONNXMiniLM_L6_V2()
    return [list(map(float, v)) for v in _onnx(texts)]