"""Embedding helper using sentence-transformers/all-MiniLM-L6-v2 with safe fallback."""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL_INSTANCE = None
_MODEL_LOAD_FAILED = False


def get_embedding_model():
    """Load and cache all-MiniLM-L6-v2 once per process. Returns None if unavailable."""
    global _MODEL_INSTANCE, _MODEL_LOAD_FAILED
    if _MODEL_INSTANCE is not None:
        return _MODEL_INSTANCE
    if _MODEL_LOAD_FAILED:
        return None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _MODEL_INSTANCE = SentenceTransformer(EMBEDDING_MODEL_ID)
        logger.info("Loaded embedding model: %s", EMBEDDING_MODEL_ID)
        return _MODEL_INSTANCE
    except Exception as exc:
        _MODEL_LOAD_FAILED = True
        logger.warning("Embedding model unavailable (%s); will use fallback.", exc)
        return None


def encode_texts(texts: Sequence[str], batch_size: int = 64) -> Optional[np.ndarray]:
    """Return L2-normalized float32 embeddings matrix (N, D), or None if unavailable."""
    if not texts:
        return None
    model = get_embedding_model()
    if model is None:
        return None
    vecs = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype=np.float32)


def vec_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vec(blob: bytes | None) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32)


def encode_query(query_text: str) -> Optional[np.ndarray]:
    mat = encode_texts([query_text], batch_size=1)
    if mat is None or mat.shape[0] == 0:
        return None
    return mat[0]
