# Models & Fallbacks

| Role | Default Choice | Fallback | Notes |
|---|---|---|---|
| Brief parser LLM (Stage 1) | Optional API: Gemini (`gemini-3.5-flash-lite`, default), Groq (`llama-3.1-8b-instant`), or Anthropic (`claude-3-5-haiku-latest`) | Rule-based regex parser (`app/parser.py`) | Receives **only redacted** text (`app/redact.py`). Validates JSON schema; retries once on invalid output; falls back to rules if no API key or on error. |
| Embeddings (Stage 2) | `sentence-transformers/all-MiniLM-L6-v2` | TF-IDF (if model download unavailable) | Not yet downloaded/verified in Stage 1. |
| Reranker (Stage 2) | `cross-encoder/ms-marco-MiniLM-L-6-v2` | BM25 + TF-IDF score | Not yet downloaded/verified in Stage 1. |
