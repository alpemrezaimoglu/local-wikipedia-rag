"""
Shared Ollama embedding helper (handles response shape differences across ollama versions).
"""

from numbers import Real
from typing import Any, List, Optional

import ollama

EMBEDDING_MODEL = "nomic-embed-text"


def _pick_vector_from_dict(d: dict) -> Any:
    if not isinstance(d, dict):
        return None
    v = d.get("embedding")
    if v is not None:
        return v
    embs = d.get("embeddings")
    if isinstance(embs, (list, tuple)) and len(embs) > 0:
        return embs[0]
    return None


def _pick_vector_from_attrs(obj: Any) -> Any:
    if obj is None or isinstance(obj, dict):
        return None
    v = getattr(obj, "embedding", None)
    if v is not None:
        return v
    embs = getattr(obj, "embeddings", None)
    if isinstance(embs, (list, tuple)) and len(embs) > 0:
        return embs[0]
    return None


def _response_to_dict(response: Any) -> Optional[dict]:
    if isinstance(response, dict):
        return response
    if hasattr(response, "model_dump"):
        try:
            d = response.model_dump()
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    try:
        d = dict(response)
        if isinstance(d, dict):
            return d
    except Exception:
        pass
    return None


def _to_float_list(vec: Any) -> List[float]:
    """Validate a non-empty sequence of real numbers and return list[float]."""
    if vec is None:
        raise ValueError("Embedding value is None")

    if isinstance(vec, (list, tuple)):
        seq = vec
    else:
        try:
            seq = list(vec)
        except TypeError as exc:
            raise ValueError(
                f"Embedding is not a sequence; got {type(vec).__name__}"
            ) from exc

    if len(seq) == 0:
        raise ValueError("Embedding vector is empty")

    out: List[float] = []
    for i, x in enumerate(seq):
        if isinstance(x, bool):
            raise ValueError(f"Embedding entry at index {i} must be numeric, not bool")
        if isinstance(x, Real):
            out.append(float(x))
        else:
            raise ValueError(
                f"Embedding entry at index {i} must be int or float, got {type(x).__name__}"
            )
    return out


def _extract_raw_vector(response: Any) -> Any:
    """
    Return the raw embedding sequence from various Ollama client return types.
    """
    raw = _pick_vector_from_dict(response) if isinstance(response, dict) else None
    if raw is not None:
        return raw

    raw = _pick_vector_from_attrs(response)
    if raw is not None:
        return raw

    as_dict = _response_to_dict(response)
    if as_dict is not None:
        raw = _pick_vector_from_dict(as_dict)
        if raw is not None:
            return raw

    return None


def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> List[float]:
    """
    Call Ollama embeddings and return a single flat list[float].

    Handles dict responses, EmbeddingsResponse-like objects, and model_dump()/dict().
    """
    response: Any = ollama.embeddings(model=model, prompt=text)

    raw = _extract_raw_vector(response)
    if raw is None:
        raise ValueError(
            "Could not read embedding from Ollama response: no 'embedding' or "
            "'embeddings' found (tried dict keys, attributes, model_dump(), and dict())."
        )

    return _to_float_list(raw)
