# Local Wikipedia RAG Assistant

A simple university homework project that runs fully on localhost.

This app:
- collects Wikipedia summaries for famous people and places,
- chunks the text manually,
- creates local embeddings with Ollama (`nomic-embed-text`),
- stores vectors in local ChromaDB,
- retrieves relevant chunks for a question,
- generates a grounded answer with local Ollama (`llama3.2:3b`),
- serves a chat UI with Streamlit.

No external LLM API is used.

## 1) Prerequisites

- Python 3.10+ recommended
- [Ollama installed](https://ollama.com/download) and running

## 2) Project setup

```bash
cd local-wikipedia-rag
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 3) Pull local models in Ollama

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## 4) Run ingestion

```bash
python ingest.py
```

This will:
- fetch Wikipedia summaries,
- save raw data to `data/wikipedia_pages.json`,
- chunk data,
- create embeddings,
- store chunks in `chroma_db/`.

## 5) Start the Streamlit app

```bash
streamlit run app.py
```

## 6) Example queries

- Who was Albert Einstein and what is he known for?
- What did Marie Curie discover?
- Compare Lionel Messi and Cristiano Ronaldo.
- Where is Hagia Sophia located?
- Compare Eiffel Tower and Statue of Liberty.
- Who is the president of Mars?

The last example should return something like "I don't know." because it is not in context.

## Notes

- If Ollama is not running, ingestion/generation will fail with a clear error message.
- If ChromaDB is empty, the app asks you to run `python ingest.py` first.
- This homework version is intentionally simple and easy to understand.
