# Stage 2 Evaluation Results (Synthetic Data)

- **Date:** 2026-12-22 11:08 UTC
- **Pool size:** 600 synthetic CVs (`seed_background=42`, `seed_planted=2026`)
- **Briefs evaluated:** 15 (`data/briefs.json`, 135 total planted good candidates — 9 per brief)
- **Retrieval stack:** `rank-bm25` + `tfidf_cosine` fused via RRF (k=60, top 50)
- **Reranker:** `deterministic_structured_fallback` (top 12)

> **Honest disclosure:** All candidates, briefs, and planted answers are **100% synthetic**. This measures whether the pipeline recovers planted matches and catches planted flag conditions better than plain keyword search—it says nothing about real placement outcomes. Because `sentence-transformers`/`torch` was not installed in this build environment, vector retrieval used `scikit-learn` TF-IDF cosine similarity and reranking used the deterministic structured fallback (`app/rerank.py`).

## Ranking comparison (averaged across 15 briefs)

| System | NDCG@7 | Recall@12 | Precision@5 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|
| Baseline A | 0.742 | 0.681 | 0.760 | 0.0197 |
| Baseline B | 0.696 | 0.622 | 0.800 | 0.0039 |
| Ours | 0.861 | 0.867 | 0.853 | 0.0247 |

## Trust & Flag Metrics (Ours)

| Metric | Value | Detail |
|---|---:|---|
| **Evidence validity** | **100.0%** | 505/505 displayed reasons verified verbatim in `cv_lines` |
| **Flag recall** | **97.2%** | 105/108 planted flag cases caught |
| **Flag precision** | **77.8%** | 105/135 raised flags matched a planted flag |

## Slide 3 draft line (synthetic data only)

> On 15 synthetic briefs (600 CVs), **117 of 135** planted good candidates reached the top 12, against **92** for plain keyword search (BM25 raw brief, no filters). Synthetic data, so it shows the method works, not what real placements will do.
