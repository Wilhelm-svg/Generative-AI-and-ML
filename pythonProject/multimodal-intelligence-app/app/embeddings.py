"""Text embeddings, with an honest report of which implementation is live.

WHY THE FALLBACK IS REPORTED RATHER THAN HIDDEN

This module degrades to a hash-based vector when sentence-transformers is not
installed, and it used to do so silently — `except ImportError: _model = "hash"`,
with no way for a caller to find out. That matters because the two are not
interchangeable. `all-MiniLM-L6-v2` places "Who wrote Python?" near "Guido van
Rossum created Python"; the hash embedder places strings near each other when they
share characters, so it scores "Python" against "Pythagoras" highly and against
"Guido van Rossum" at chance. Q&A over it is not semantic search, it is noise with
a cosine similarity attached.

The fallback is kept, because it lets the service and its tests run without a
~90MB model download. What changes is that `describe()` reports which one is
active and `/status` surfaces it, so "semantic retrieval" is a checkable claim
rather than an assumption.

Note also that `infra/postgres/init.sql` declares `video_sessions.embeddings` as
`vector(768)[]` while both implementations here are 384-dimensional. Nothing
currently writes that column, so this is latent rather than broken — but it is why
`describe()` reports dimensions, and persisting embeddings requires reconciling
the two first.
"""

from __future__ import annotations

import math
from typing import Any

from app.models import EmbedderInfo

_SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
_DIMENSIONS = 384

_model: Any | None = None
_provider: str = "unloaded"


def _get_model() -> Any:
    global _model, _provider
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(_SENTENCE_TRANSFORMER_MODEL)
            _provider = _SENTENCE_TRANSFORMER_MODEL
        except ImportError:
            _model = "hash"
            _provider = "lexical-hash-fallback"
    return _model


def describe() -> EmbedderInfo:
    """Which embedder is loaded, and whether it is actually semantic.

    Triggers the load, so calling this from `/status` reports the truth rather
    than a guess about what would happen on first use.
    """
    _get_model()
    return EmbedderInfo(
        provider=_provider,
        dimensions=_DIMENSIONS,
        semantic=_provider == _SENTENCE_TRANSFORMER_MODEL,
    )


def embed(text: str) -> list[float]:
    model = _get_model()
    if model == "hash":
        return _hash_embed(text, _DIMENSIONS)
    encoded: list[float] = model.encode(text, normalize_embeddings=True).tolist()
    return encoded


def embed_batch(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    if model == "hash":
        return [_hash_embed(text, _DIMENSIONS) for text in texts]
    encoded: list[list[float]] = model.encode(texts, normalize_embeddings=True).tolist()
    return encoded


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _hash_embed(text: str, dims: int) -> list[float]:
    """A deterministic character-bucket vector.

    Not semantic. See the module docstring — this exists so the service runs
    without a model download, and `describe().semantic` is False when it is in use.
    """
    vec = [0.0] * dims
    for i, char in enumerate(text):
        vec[i % dims] += ord(char) / 255
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]
