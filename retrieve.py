"""
Query classification and retrieval logic for ChromaDB.
"""

import math
import re
from typing import Any, Dict, List, Tuple

import chromadb

from entities import PEOPLE, PLACES
from utils.embeddings import get_embedding

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "wikipedia_entities"


def _entity_matches_query(entity: str, q_lower: str) -> bool:
    """True if full entity name appears in q_lower with sensible word boundaries."""
    parts = entity.strip().split()
    pattern = r"\b" + r"\s+".join(re.escape(p.lower()) for p in parts) + r"\b"
    return re.search(pattern, q_lower) is not None


def find_mentioned_entities(query: str) -> Tuple[List[str], List[str]]:
    """
    Detect which configured entities appear in the query (case-insensitive).

    Returns:
        (mentioned_people, mentioned_places) — canonical names from entities.py
    """
    q_lower = query.lower()
    mentioned_people: List[str] = []
    mentioned_places: List[str] = []

    for name in PEOPLE:
        if _entity_matches_query(name, q_lower):
            mentioned_people.append(name)

    for name in PLACES:
        if _entity_matches_query(name, q_lower):
            mentioned_places.append(name)

    return mentioned_people, mentioned_places


def detect_query_type(query: str) -> str:
    """
    Classify query as person / place / both.

    If specific entities are mentioned, type follows mentioned categories.
    Otherwise falls back to simple keyword heuristics.
    """
    mentioned_people, mentioned_places = find_mentioned_entities(query)

    if mentioned_people and mentioned_places:
        return "both"
    if mentioned_people:
        return "person"
    if mentioned_places:
        return "place"

    q = query.lower()
    comparison_terms = ["compare", "difference", "versus", "vs", "between"]
    if any(term in q for term in comparison_terms):
        return "both"
    if "where" in q or "located" in q or "location" in q:
        return "place"
    if q.strip().startswith("who") or " who " in q:
        return "person"
    return "both"


def _get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION_NAME)


def _pack_query_results(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    output: List[Dict[str, Any]] = []
    for doc, meta, distance in zip(documents, metadatas, distances):
        output.append(
            {
                "text": doc,
                "entity": meta.get("entity", ""),
                "type": meta.get("type", ""),
                "chunk_id": meta.get("chunk_id", ""),
                "source": meta.get("source", ""),
                "distance": float(distance) if distance is not None else 0.0,
            }
        )
    return output


def retrieve_context(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    mentioned_people, mentioned_places = find_mentioned_entities(query)
    all_mentioned = mentioned_people + mentioned_places
    query_type = detect_query_type(query)

    try:
        collection = _get_collection()
    except Exception as exc:
        raise RuntimeError(
            f"Could not load Chroma collection '{COLLECTION_NAME}'. Run ingest.py first. Details: {exc}"
        ) from exc

    try:
        count = collection.count()
    except Exception:
        count = 0
    if count == 0:
        raise RuntimeError("ChromaDB collection is empty. Run ingest.py first.")

    try:
        query_embedding = get_embedding(query)
    except ValueError as exc:
        raise RuntimeError(
            f"Failed to embed query. Is Ollama running with nomic-embed-text? Details: {exc}"
        ) from exc
    merged: List[Dict[str, Any]] = []

    if len(all_mentioned) == 1:
        entity_name = all_mentioned[0]
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"entity": entity_name},
        )
        merged = _pack_query_results(results)
    elif len(all_mentioned) > 1:
        per_entity = max(1, math.ceil(top_k / len(all_mentioned)))
        for entity_name in all_mentioned:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=per_entity,
                where={"entity": entity_name},
            )
            merged.extend(_pack_query_results(results))
        merged.sort(key=lambda r: r["distance"])
        merged = merged[:top_k]
    else:
        where = None
        if query_type == "person":
            where = {"type": "person"}
        elif query_type == "place":
            where = {"type": "place"}
        # "both" -> no metadata filter

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )
        merged = _pack_query_results(results)
        merged.sort(key=lambda r: r["distance"])

    return merged


if __name__ == "__main__":
    # Manual checks (run after `python ingest.py` with Ollama up):
    #
    # r1 = retrieve_context("Who was Albert Einstein?", top_k=3)
    # Expected: r1[0]["entity"] == "Albert Einstein"
    #
    # r2 = retrieve_context("Compare Lionel Messi and Cristiano Ronaldo", top_k=6)
    # Expected: {"Lionel Messi", "Cristiano Ronaldo"} <= {row["entity"] for row in r2}
    #
    # Example:
    #   python -c "from retrieve import retrieve_context; print(retrieve_context('Who was Albert Einstein?', 3)[0])"
    pass
