# Product Requirements Document (PRD)

## Product Name
Local Wikipedia RAG Assistant

## Purpose
Build a fully local Retrieval-Augmented Generation (RAG) assistant for university homework.  
The assistant answers user questions about famous people and famous places using locally retrieved Wikipedia context.

## Target User
- University students learning RAG fundamentals
- Instructors evaluating local AI pipelines
- Developers who want a simple offline-capable prototype

## Core Features
1. **Entity-based knowledge scope**
   - Famous people and famous places defined in `entities.py`.

2. **Wikipedia ingestion**
   - Fetches page summaries from Wikipedia.
   - Stores raw text locally in `data/wikipedia_pages.json`.

3. **Manual chunking**
   - Custom fixed-size chunking logic with overlap.
   - No auto-chunking library.

4. **Local embeddings**
   - Uses Ollama model `nomic-embed-text`.
   - No external embedding API.

5. **Vector storage and retrieval**
   - Chunks saved in local ChromaDB (`chroma_db/`).
   - Metadata includes `entity`, `type`, `chunk_id`, `source`.

6. **Query-type routing**
   - Rule-based detection: `person`, `place`, `both`.
   - Metadata filtering for focused retrieval.

7. **Grounded local generation**
   - Uses Ollama model `llama3.2:3b`.
   - Prompt enforces context-only answers and fallback to "I don't know."

8. **Simple chat UI**
   - Streamlit interface for asking questions.
   - Optional display of retrieved chunks.
   - Clear/reset chat state button.

## System Workflow
1. User runs `python ingest.py`.
2. App fetches Wikipedia summaries for configured entities.
3. Text is chunked manually.
4. Chunk embeddings are created locally via Ollama.
5. Embeddings + metadata are stored in ChromaDB.
6. User asks a question in Streamlit.
7. System classifies query type and retrieves top-k chunks.
8. LLM generates answer only from retrieved context.
9. UI displays answer and optional source chunks.

## Success Criteria
- Runs fully on localhost with no external LLM APIs.
- Ingestion completes and populates ChromaDB.
- Relevant top-k chunks are retrieved for common entity questions.
- Answers are grounded in retrieved context.
- Unknown/out-of-scope questions return "I don't know."
- Code is clear, modular, and understandable for homework evaluation.

## Limitations
- Knowledge is limited to selected entities and summary-level Wikipedia text.
- Rule-based query type detection is basic and can misclassify edge cases.
- No reranking stage; retrieval quality depends on embedding similarity only.
- No strict citation formatting in final answer text.
- Single-user local app; no authentication, rate limits, or production hardening.
