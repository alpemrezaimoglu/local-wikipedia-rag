"""
Ingest Wikipedia page introductions, chunk text, embed locally with Ollama,
and store vectors in ChromaDB.
"""

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import chromadb
import requests
from requests.exceptions import RequestException

from entities import PEOPLE, PLACES
from utils.chunking import chunk_text
from utils.embeddings import get_embedding

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
RAW_DATA_PATH = DATA_DIR / "wikipedia_pages.json"
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "wikipedia_entities"

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"

# Wikipedia requires a descriptive User-Agent; without it, requests often get 403.
REQUEST_HEADERS = {
    "User-Agent": "LocalWikipediaRAG/1.0 (student project; contact: student@example.com)",
    "Accept": "application/json",
}

# Be polite to Wikipedia: pause between API calls (seconds).
REQUEST_DELAY_SEC = 0.5

# Drop lines that look like references / catalog metadata (sometimes leaked into extracts).
_CITATION_LINE_MARKERS = (
    "Archived from the original",
    "Retrieved",
    "doi:",
    "ISBN",
    "OCLC",
)


def clean_wikipedia_text(text: str) -> str:
    """
    Normalize newlines, drop empty lines, and remove citation-like lines.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    kept: List[str] = []
    for line in normalized.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if any(marker in stripped for marker in _CITATION_LINE_MARKERS):
            continue
        kept.append(stripped)

    return "\n".join(kept)


def fetch_wikipedia_page(title: str) -> Optional[Dict[str, str]]:
    """
    Fetch the Wikipedia *introduction* (lead section) only via the MediaWiki API.

    Returns:
        {
            "title": actual_title,
            "text": extract_text,
            "url": "https://en.wikipedia.org/wiki/<title_with_underscores>",
        }
        or None if the page is missing, extract is empty, or the request fails.
    """
    # Use 1 for boolean API flags (requests would stringify True as "True").
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exintro": 1,
        "redirects": 1,
        "titles": title,
        "format": "json",
    }

    try:
        response = requests.get(
            WIKI_API_URL,
            params=params,
            headers=REQUEST_HEADERS,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except RequestException as exc:
        print(f"[WARN] Failed to fetch '{title}': {exc}")
        return None
    except ValueError:
        print(f"[WARN] Invalid JSON in Wikipedia response for '{title}'.")
        return None

    pages_block = data.get("query", {}).get("pages", {})
    if not pages_block:
        print(f"[WARN] No pages in API response for '{title}'. Skipping.")
        return None

    for page in pages_block.values():
        if page.get("missing"):
            print(f"[WARN] Wikipedia page missing for '{title}'. Skipping.")
            return None

        actual_title = page.get("title") or title
        extract_text = (page.get("extract") or "").strip()
        if not extract_text:
            print(
                f"[WARN] Empty extract for '{title}' (resolved title: '{actual_title}'). Skipping."
            )
            return None

        wiki_slug = quote(actual_title.replace(" ", "_"), safe="():_%'")
        url = f"https://en.wikipedia.org/wiki/{wiki_slug}"

        return {
            "title": actual_title,
            "text": extract_text,
            "url": url,
        }

    print(f"[WARN] Could not parse Wikipedia result for '{title}'. Skipping.")
    return None


def collect_pages() -> List[Dict[str, str]]:
    pages: List[Dict[str, str]] = []

    for person in PEOPLE:
        print(f"[INFO] Fetching person: {person}")
        result = fetch_wikipedia_page(person)
        if result:
            raw = result["text"]
            original_len = len(raw.strip())
            cleaned_text = clean_wikipedia_text(raw)
            cleaned_len = len(cleaned_text)
            print(
                f"[INFO] Cleaned {person}: original length {original_len}, cleaned length {cleaned_len}"
            )
            if not cleaned_text:
                print(f"[WARN] No text left after cleaning for '{person}'. Skipping.")
            else:
                pages.append(
                    {
                        "entity": person,
                        "type": "person",
                        "source": result["title"],
                        "text": cleaned_text,
                        "url": result["url"],
                    }
                )
        time.sleep(REQUEST_DELAY_SEC)

    for place in PLACES:
        print(f"[INFO] Fetching place: {place}")
        result = fetch_wikipedia_page(place)
        if result:
            raw = result["text"]
            original_len = len(raw.strip())
            cleaned_text = clean_wikipedia_text(raw)
            cleaned_len = len(cleaned_text)
            print(
                f"[INFO] Cleaned {place}: original length {original_len}, cleaned length {cleaned_len}"
            )
            if not cleaned_text:
                print(f"[WARN] No text left after cleaning for '{place}'. Skipping.")
            else:
                pages.append(
                    {
                        "entity": place,
                        "type": "place",
                        "source": result["title"],
                        "text": cleaned_text,
                        "url": result["url"],
                    }
                )
        time.sleep(REQUEST_DELAY_SEC)

    return pages


def save_raw_pages(pages: List[Dict[str, str]]) -> None:
    RAW_DATA_PATH.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")


def build_chunks(pages: List[Dict[str, str]]) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
    documents: List[str] = []
    ids: List[str] = []
    metadatas: List[Dict[str, str]] = []

    for page in pages:
        chunks = chunk_text(page["text"], chunk_size=800, overlap=150)
        for idx, chunk in enumerate(chunks):
            doc_id = f"{page['type']}_{page['entity'].replace(' ', '_')}_{idx}"
            documents.append(chunk)
            ids.append(doc_id)
            metadatas.append(
                {
                    "entity": page["entity"],
                    "type": page["type"],
                    "chunk_id": str(idx),
                    "source": page["source"],
                }
            )

    return documents, ids, metadatas


def store_in_chromadb(documents: List[str], ids: List[str], metadatas: List[Dict[str, str]]) -> None:
    if not documents:
        print("[WARN] No documents to store.")
        return

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    embeddings: List[List[float]] = []
    for doc in documents:
        try:
            embeddings.append(get_embedding(doc))
        except ValueError as exc:
            raise RuntimeError(
                f"Failed to generate embedding. Is Ollama running and model pulled? Details: {exc}"
            ) from exc

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def main() -> None:
    try:
        if CHROMA_DIR.exists():
            shutil.rmtree(CHROMA_DIR)
            print(f"[INFO] Cleared ChromaDB directory: {CHROMA_DIR}")
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        pages = collect_pages()
        save_raw_pages(pages)
        documents, ids, metadatas = build_chunks(pages)
        store_in_chromadb(documents, ids, metadatas)

        print(f"[INFO] Total pages saved: {len(pages)}")
        print(f"[INFO] Total chunks stored: {len(documents)}")
        print("[INFO] Ingestion completed.")
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
    except Exception as exc:
        print(f"[ERROR] Unexpected failure during ingestion: {exc}")


if __name__ == "__main__":
    main()
