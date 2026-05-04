# Production Recommendations

This homework project is intentionally local and simple.  
For real-world deployment, consider the following improvements.

## 1) Better Embeddings
- Evaluate stronger embedding models (e.g., larger multilingual/domain-tuned options).
- Benchmark recall/precision on a labeled evaluation set.
- Normalize and clean text more aggressively before embedding.

## 2) Stronger Retrieval + Reranking
- Add a reranking step (cross-encoder or LLM reranker) after vector search.
- Combine keyword search (BM25) with embeddings for hybrid retrieval.
- Tune chunking strategy by semantics (headings/paragraphs), not only fixed length.

## 3) Explicit Citations
- Return source references per claim (document title, chunk id, snippet).
- Show citations directly in the final answer format.
- Add confidence scoring and clear provenance tracking.

## 4) Monitoring and Evaluation
- Log query, retrieved chunks, model latency, and failure reasons.
- Build offline eval suites for factuality and grounding.
- Track "I don't know" rate and hallucination rate over time.

## 5) Caching and Performance
- Cache query embeddings and frequently retrieved results.
- Cache generation for repeated identical prompts.
- Precompute embeddings in background jobs and use batching.

## 6) Improved UI/UX
- Streaming token output for better user experience.
- Better conversation history controls and saved sessions.
- Filters by entity category, date, or relevance score.

## 7) Larger / Better Models
- For higher quality answers, test larger local models than `llama3.2:3b`.
- Use quantization variants based on available hardware.
- Introduce fallback model selection based on latency constraints.

## 8) Docker Deployment
- Containerize app + dependencies for reproducibility.
- Use `docker-compose` for app + Ollama + persistent vector storage.
- Add health checks for Ollama and Chroma initialization.

## 9) Cloud Option (Future)
- Keep local-first mode as baseline.
- Optional cloud deployment can use managed vector DB + scalable serving.
- Preserve privacy and cost controls with feature flags.

---
The current homework version should remain fully localhost and API-independent, exactly as required.
