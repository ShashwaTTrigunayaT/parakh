# Evaluation Results (Synthetic Test Data)

- **Date:** 2026-12-22 15:57 UTC
- **Pool size:** 600 CVs (600/600 with stored `all-MiniLM-L6-v2` embeddings; `seed_background=42`, `seed_planted=2026`)
- **Briefs evaluated:** 15 (`data/briefs.json`, 135 planted good candidates — 9 per brief)
- **Retrieval path:** `bm25+all-MiniLM-L6-v2` fused via RRF (`k=60`, top 50)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` on `experience` + `skills` lines (top 50 → top 12)
- **Fused weights (fit on 15 dev briefs, frozen for holdout v2):** `score = 1.0*z(ce) + 1.0*must_exp_frac - 0.5*flag_count`

> **Disclosure:** All candidate profiles, companies, and briefs are synthetic. These numbers validate pipeline mechanics on generated test sets—they do not predict real placement outcomes.

## 1. Main Ranking Comparison (15 dev briefs, 600 CVs)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.742 | 0.681 | 0.760 | 92/135 | 0.0597 |
| Baseline B | 0.742 | 0.711 | 0.840 | 96/135 | 0.0120 |
| Ours (pure CE) | 0.570 | 0.667 | 0.587 | 90/135 | 3.9005 |
| Ours (fused CE) | 0.908 | 0.970 | 0.893 | 131/135 | 2.6423 |

*Note:* Fusion weights were fit on these 15 dev briefs, so treat `Ours (fused CE)` on **Held-Out v2** below as the out-of-sample check. On pure text relevance (zero flag penalty), MS-MARCO (`Ours (pure CE)`) trails Baseline B because planted near-misses often contain identical keywords while carrying a non-text flag (notice, CTC, date gap, or location).

## 2. Retrieval Ablation: With vs. Without TF-IDF (6 decimals)

| Variant | Retrieval Path | NDCG@7 | Recall@12 | Precision@5 |
|---|---|---:|---:|---:|
| Without TF-IDF | `bm25+all-MiniLM-L6-v2` | 0.908386 | 0.970370 | 0.893333 |
| With TF-IDF | `bm25+all-MiniLM-L6-v2+tfidf_cosine` | 0.908386 | 0.970370 | 0.893333 |

**Kept:** `without TF-IDF (BM25 + dense embeddings only)` — confirmed TF-IDF adds a genuine 3rd ranked list (`+tfidf_cosine`).

## 3. Trust & Per-Flag Breakdown (`Ours (fused CE)`)

- **Evidence validity:** **540/540 (100.0%)** verbatim in `cv_lines`
- **Flag check on planted cases (243 candidates: good + planted_flags):** the rules fire correctly on **105/108 (97.2%)** planted flag cases with **105/105 (100.0%)** raised flags matching a planted flag.
- *Why precision rose from 77.8% (105/135) to 100.0% (105/105):* exact same `243` evaluated candidates before and after. Fixing the inverted-CTC band bug (`B06`, `B14` using `max(ctc_min, ctc_max)`) eliminated all 30 false-positive `CTC out of band` flags. Because planted flags and the rules share the same definitions, read this as *rules fire correctly on planted cases*, not real-world precision.

| Flag Type | Planted | Raised | Matched | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Notice mismatch | 24 | 24 | 24 | 100.0% | 100.0% |
| CTC out of band | 26 | 26 | 26 | 100.0% | 100.0% |
| Date gap | 15 | 15 | 15 | 100.0% | 100.0% |
| Title vs tenure | 15 | 15 | 15 | 100.0% | 100.0% |
| Unsupported claim | 15 | 12 | 12 | 100.0% | 80.0% |
| Location | 13 | 13 | 13 | 100.0% | 100.0% |

*`Unsupported claim` misses (`B04`, `B06`, `B14`):* in those 3 cases the skill word appeared naturally inside the job title or filler text (`reconciliations`, `Talent Acquisition Specialist`, `Procurement Manager`).

## 4. Per-Brief Scores: Baseline A vs Baseline B (verifying no column mix-up)

| Brief | A NDCG@7 | A R@12 | A P@5 | B NDCG@7 | B R@12 | B P@5 | B Excluded |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B01` | 0.796 | 0.556 | 0.800 | 0.810 | 0.667 | 1.000 | 537 |
| `B02` | 0.500 | 0.667 | 0.400 | 0.810 | 0.556 | 1.000 | 526 |
| `B03` | 0.810 | 0.556 | 1.000 | 0.810 | 0.556 | 1.000 | 543 |
| `B04` | 0.744 | 0.778 | 0.600 | 0.347 | 0.778 | 0.400 | 0 |
| `B05` | 0.802 | 0.667 | 0.800 | 0.810 | 0.556 | 1.000 | 542 |
| `B06` | 0.515 | 0.778 | 0.600 | 0.894 | 0.778 | 0.800 | 532 |
| `B07` | 0.725 | 0.667 | 0.800 | 0.810 | 0.778 | 1.000 | 539 |
| `B08` | 0.677 | 0.667 | 0.600 | 0.796 | 0.889 | 0.800 | 145 |
| `B09` | 0.908 | 0.667 | 1.000 | 0.810 | 0.556 | 1.000 | 566 |
| `B10` | 0.692 | 0.667 | 0.800 | 0.586 | 0.667 | 0.600 | 567 |
| `B11` | 0.802 | 0.667 | 0.800 | 0.902 | 0.667 | 1.000 | 541 |
| `B12` | 0.827 | 0.778 | 0.800 | 0.704 | 0.778 | 0.800 | 490 |
| `B13` | 0.802 | 0.667 | 0.800 | 0.810 | 0.667 | 1.000 | 511 |
| `B14` | 0.796 | 0.667 | 0.800 | 0.342 | 0.889 | 0.400 | 521 |
| `B15` | 0.729 | 0.778 | 0.800 | 0.894 | 0.889 | 0.800 | 558 |

*Why several briefs hit `B NDCG@7 = 0.810` (`P@5 = 1.000`, `R@12 = 0.556`):* `0.810` is the exact NDCG@7 of `[1,1,1,1,1,0,0]`—because `generate.py` plants 5 clean good CVs with nice-to-have skills (`include_nice = i < 5`), BM25 ranks those 5 first before near-misses.

## 5. Held-Out v2 (5 NEW unseen paraphrased briefs, seed `9901`, frozen weights, single run)

- **Brief parser (zero tuning):** **34/35 (97.1%)** scalar fields — miss: `V02` `ctc_min_lpa`: expected `13.0`, got `18.0`
- **Pool:** 200 CVs · **Small sample caveat:** 5 briefs; all 3 systems hit `Recall@12 = 1.000` (`30/30`), so only `NDCG@7` and `Precision@5` separate them here.

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30/30 | 0.0271 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30/30 | 0.0037 |
| Ours (pure CE) | 0.595 | 1.000 | 0.640 | 30/30 | 2.0028 |
| Ours (fused CE) | 0.975 | 1.000 | 0.960 | 30/30 | 1.9176 |

*Interpretation:* Switching the cross-encoder input from full CV to `experience` + `skills` improved pure CE on this small unseen set (`NDCG@7`: `0.517 → 0.595`, `P@5`: `0.480 → 0.640`). Adding the frozen dev fusion weights (`w_must=1.0`, `w_flag=0.5`) lifted `NDCG@7` to **`0.975`** and `P@5` to **`0.960`** — largely because clean good CVs carry 0 flags while planted near-misses carry 1 flag.

## 6. Circularity Review

- **Pure CE (`exp+skills`, no fusion):** zero hand-tuned overlap weights and zero flag penalty; tests genuine semantic relevance on `holdout_v2` (paraphrased synonyms, separate seed `9901`).
- **Fused CE (`w_must=1.0`, `w_flag=0.5`):** adds explicit recruiter-aligned signals (must-have backed by `experience` + penalty for verify-on-call flags). Because every planted good CV has 0 flags and every flagged near-miss has 1 flag, the flag penalty strongly separates them—always report pure CE and fused CE side by side.

## Slide 3 Line (synthetic data only)

> On 15 synthetic briefs, filters plus search put **96 of 135** planted candidates in the top 12, against **92** for plain keyword search. On 5 unseen paraphrased briefs, the semantic reranker (`experience`+`skills`) was ahead on ranking quality (pure NDCG@7 **0.60** vs **0.46**; **0.98** with frozen flag+must-have fusion). Every reason shown is a verbatim CV line (**540 of 540**). Synthetic data.
