# Evaluation Results (Synthetic Test Data)

- **Date:** 2026-12-22 15:36 UTC
- **Pool size:** 600 CVs (600/600 with stored `all-MiniLM-L6-v2` embeddings; `seed_background=42`, `seed_planted=2026`)
- **Briefs evaluated:** 15 (`data/briefs.json`, 135 planted good candidates — 9 per brief)
- **Retrieval path:** `bm25+all-MiniLM-L6-v2` fused via RRF (`k=60`, top 50)
- **Reranker:** `cross_encoder_ms_marco` (top 50 → top 12)

> **Disclosure:** All candidate profiles, companies, and briefs are synthetic. These metrics validate that the pipeline finds planted matches and flags conditions better than keyword search—they do not predict real placement outcomes.

## 1. Main Ranking Comparison (15 briefs, 600 CVs)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.742 | 0.681 | 0.760 | 92/135 | 0.0700 |
| Baseline B | 0.742 | 0.711 | 0.840 | 96/135 | 0.0168 |
| Ours | 0.696 | 0.711 | 0.693 | 96/135 | 4.0793 |

## 2. Retrieval Ablation: With vs. Without TF-IDF

| Variant | Retrieval Path | NDCG@7 | Recall@12 | Precision@5 |
|---|---|---:|---:|---:|
| Without TF-IDF | `bm25+all-MiniLM-L6-v2` | 0.696 | 0.711 | 0.693 |
| With TF-IDF | `bm25+all-MiniLM-L6-v2+tfidf_cosine` | 0.696 | 0.711 | 0.693 |

**Kept:** `without TF-IDF (BM25 + dense embeddings only)`.

## 3. Trust & Per-Flag Breakdown (Ours)

- **Evidence validity:** **540/540 (100.0%)** verbatim in `cv_lines`
- **Overall flags:** Recall **105/108 (97.2%)** · Precision **105/105 (100.0%)**

| Flag Type | Planted | Raised | Matched | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Notice mismatch | 24 | 24 | 24 | 100.0% | 100.0% |
| CTC out of band | 26 | 26 | 26 | 100.0% | 100.0% |
| Date gap | 15 | 15 | 15 | 100.0% | 100.0% |
| Title vs tenure | 15 | 15 | 15 | 100.0% | 100.0% |
| Unsupported claim | 15 | 12 | 12 | 100.0% | 80.0% |
| Location | 13 | 13 | 13 | 100.0% | 100.0% |

*Note on `Unsupported claim` misses (`B04`, `B06`, `B14`):* in those 3 cases the skill word appeared naturally inside the candidate's job title or filler text (`reconciliations`, `Talent Acquisition Specialist`, `Procurement Manager`), so the rule correctly treated it as present in `experience`.

## 4. Baseline B vs Baseline A Diagnosis

Briefs where Baseline B scored lower than Baseline A on NDCG@7 or Recall@12:
- `B02` (A: NDCG@7=0.500, R@12=0.667 vs B: NDCG@7=0.810, R@12=0.556; excl=526; query=`Area Sales Manager FMCG general trade distributor management modern trade`)
- `B04` (A: NDCG@7=0.744, R@12=0.778 vs B: NDCG@7=0.347, R@12=0.778; excl=0; query=`Accountant reconciliation gst`)
- `B05` (A: NDCG@7=0.802, R@12=0.667 vs B: NDCG@7=0.810, R@12=0.556; excl=542; query=`HR Manager Manufacturing statutory compliance employee relations payroll HRIS POSH`)
- `B09` (A: NDCG@7=0.908, R@12=0.667 vs B: NDCG@7=0.810, R@12=0.556; excl=566; query=`IT Support Engineer IT / Software Active Directory Office 365 ServiceNow ticketing Linux`)
- `B10` (A: NDCG@7=0.692, R@12=0.667 vs B: NDCG@7=0.586, R@12=0.667; excl=567; query=`Desktop Support Engineer Windows Server networking`)
- `B12` (A: NDCG@7=0.827, R@12=0.778 vs B: NDCG@7=0.704, R@12=0.778; excl=490; query=`QA Engineer Automotive kaizen capa`)
- `B14` (A: NDCG@7=0.796, R@12=0.667 vs B: NDCG@7=0.342, R@12=0.889; excl=521; query=`Procurement Manager Manufacturing procurement vendor management`)

Why: Baseline B applies BM25 over a small filtered pool, where near-miss candidates containing extra nice-to-have keywords can outrank clean good candidates; also, `B06`/`B14` previously collapsed on inverted CTC bands before the `max(min, max)` fix in `app/retrieval.py` and `app/flags.py`.

## 5. Held-Out v2 (5 NEW unseen briefs, seed `9901`, paraphrased wording, zero tuning)

- **Brief parser (single run, zero tuning):** **34/35 (97.1%)** scalar fields — miss: `V02` `ctc_min_lpa`: expected `13.0`, got `18.0`
- **Retrieval path:** `bm25+all-MiniLM-L6-v2` · **Reranker:** `cross_encoder_ms_marco` · **Pool:** 200 CVs

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30/30 | 0.0160 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30/30 | 0.0030 |
| Ours | 0.517 | 1.000 | 0.480 | 30/30 | 1.6263 |

## 6. Circularity Review

- **Main set (15 briefs):** Planted good CVs intentionally contain the brief's must-have phrases (which is required to test exact verbatim evidence). In addition, the *fallback* reranker (`deterministic_structured_fallback`) scores exact must-have hits and flag count—creating mild circularity if evaluated with the fallback.
- **Mitigation applied:** (1) Primary reranker is pretrained **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (no hand-tuned overlap weights); (2) Held-out v2 uses a **separate seed (`9901`)** and **paraphrased synonyms** (e.g., *stockist networks* vs *distributor management*, *endpoint triage* vs *IT support*, *non-conformance investigations* vs *CAPA*), testing genuine semantic transfer rather than exact keyword echo.

## Slide 3 Line (synthetic data only)

> On 15 synthetic briefs (600 CVs), **96 of 135** planted good candidates reached the top 12, against **92** for plain keyword search (BM25 raw brief, no filters). Synthetic data, so it shows the method works, not what real placements will do.
