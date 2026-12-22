# Models & Fallbacks

| Role | Primary Model | Fallback | Status |
|---|---|---|---|
| Brief parser LLM (Stage 1) | Optional API: Gemini (`gemini-3.5-flash-lite`, default), Groq (`llama-3.1-8b-instant`), or Anthropic (`claude-3-5-haiku-latest`) | Rule-based regex parser (`app/parser.py`) | Receives **only redacted** text (`app/redact.py`). Validates JSON schema; retries once on invalid output; falls back to rules if no key or on error. |
| Embeddings (Stage 2) | `sentence-transformers/all-MiniLM-L6-v2` (L2-normalized `float32`, stored in SQLite `candidates.embedding`) | `scikit-learn` TF-IDF cosine (`tfidf_cosine`) | Installed and verified (`torch 2.16.0+cpu`, `sentence-transformers 6.3.0`). |
| Reranker (Stage 2) | `cross-encoder/ms-marco-MiniLM-L-6-v2` (top 50 → top 12, cached once per process) | Deterministic structured reranker (`deterministic_structured_fallback`) | Installed and verified. Active reranker name is returned in API responses and logged in `eval/results.md`. |
