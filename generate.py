"""
Local answer generation with grounded prompting via Ollama llama3.2:3b.
"""

from typing import List, Dict

import ollama


SYSTEM_PROMPT = (
    "You are a local Wikipedia RAG assistant. "
    "Answer only using the provided context. "
    "If the answer is not in the context, say 'I don't know.'"
)


def _format_context(chunks: List[Dict[str, str]]) -> str:
    if not chunks:
        return ""

    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[Source {idx}] {chunk.get('source', '')} ({chunk.get('type', '')})\n"
            f"{chunk.get('text', '')}\n"
        )
    return "\n".join(lines)


def generate_answer(query: str, context_chunks: List[Dict[str, str]]) -> str:
    context_text = _format_context(context_chunks)
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    try:
        response = ollama.chat(
            model="llama3.2:3b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.2},
        )
        return response["message"]["content"].strip()
    except Exception as exc:
        return (
            "Generation failed. Please ensure Ollama is running and model "
            f"'llama3.2:3b' is available. Details: {exc}"
        )
