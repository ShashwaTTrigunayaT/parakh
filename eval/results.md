# Evaluation Results (Synthetic Test Data)

- **Date:** 2026-12-22 16:07 UTC
- **Main pool:** 600 CVs (600/600 with `all-MiniLM-L6-v2` embeddings; `seed_background=42`, `seed_planted=2026`)
- **Retrieval path:** `bm25+all-MiniLM-L6-v2` fused via RRF (`k=60`, top 50)
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` on `experience` + `skills` lines (top 50 → top 12)
- **Fusion formula (weights fit on 15 dev briefs, frozen for v2 & v3):** `score = 1.0*z(ce) + 1.0*must_exp_frac - 0.5*flag_count`

> **Disclosure:** All candidate profiles, companies, and briefs are synthetic. These numbers test pipeline mechanics on generated sets—they do not predict real placement outcomes.

## 1. Dev Set Ablation (15 briefs, 600 CVs — *in-sample* for fused weights)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.742 | 0.681 | 0.760 | 92/135 | 0.0827 |
| Baseline B | 0.742 | 0.711 | 0.840 | 96/135 | 0.0143 |
| CE only | 0.570 | 0.667 | 0.587 | 90/135 | 3.7857 |
| CE + must-have | 0.618 | 0.726 | 0.600 | 98/135 | 2.7202 |
| CE + flag penalty | 0.834 | 0.970 | 0.813 | 131/135 | 2.7431 |
| CE + must-have + flag penalty | 0.908 | 0.970 | 0.893 | 131/135 | 2.9990 |

## 2. Held-Out v2 Ablation (5 unseen paraphrased briefs, 200 CVs, seed `9901` — *out-of-sample, frozen weights*)

- **Brief parser (zero tuning):** **34/35 (97.1%)** — miss: `V02` `ctc_min_lpa`: expected `13.0`, got `18.0`
- **Small-sample caveat:** 5 briefs; all systems hit `Recall@12 = 1.000` (`30/30`), so only `NDCG@7` and `Precision@5` separate them.

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30/30 | 0.0252 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30/30 | 0.0037 |
| CE only | 0.595 | 1.000 | 0.640 | 30/30 | 1.1098 |
| CE + must-have | 0.595 | 1.000 | 0.640 | 30/30 | 1.1857 |
| CE + flag penalty | 0.975 | 1.000 | 0.960 | 30/30 | 1.1587 |
| CE + must-have + flag penalty | 0.975 | 1.000 | 0.960 | 30/30 | 1.1563 |

## 3. Held-Out v3 — Flags Uncorrelated With Relevance (5 unseen briefs, 200 CVs, seed `7703`)

- **Design:** Per brief, **6 GOOD** candidates (3 clean + **3 with soft-margin flag**) and **6 WRONG-DOMAIN near-misses (ALL 6 have 0 flags!)**. Tests whether the cross-encoder adds value **beyond** flag rules.
- **Brief parser (zero tuning):** **35/35 (100.0%)**

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 1.000 | 1.000 | 1.000 | 30/30 | 0.0172 |
| Baseline B | 0.919 | 1.000 | 0.920 | 30/30 | 0.0028 |
| CE only | 1.000 | 1.000 | 1.000 | 30/30 | 1.3068 |
| CE + must-have | 1.000 | 1.000 | 1.000 | 30/30 | 1.1680 |
| CE + flag penalty | 1.000 | 1.000 | 1.000 | 30/30 | 1.3030 |
| CE + must-have + flag penalty | 1.000 | 1.000 | 1.000 | 30/30 | 1.4327 |

## 4. Trust & Per-Flag Check (Dev 15 briefs, 243 evaluated candidates: good + planted_flags)

- **Evidence validity:** **540/540 (100.0%)** verbatim in `cv_lines`
- **Flag check on planted cases:** rules fire correctly on **105/108 (97.2%)** planted flag cases (`105/105` raised matched a planted flag). *Because planted flags and rules share definitions, read this as rule correctness on planted cases, not real-world precision.*

| Flag Type | Planted | Raised | Matched | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Notice mismatch | 24 | 24 | 24 | 100.0% | 100.0% |
| CTC out of band | 26 | 26 | 26 | 100.0% | 100.0% |
| Date gap | 15 | 15 | 15 | 100.0% | 100.0% |
| Title vs tenure | 15 | 15 | 15 | 100.0% | 100.0% |
| Unsupported claim | 15 | 12 | 12 | 100.0% | 80.0% |
| Location | 13 | 13 | 13 | 100.0% | 100.0% |

## 5. Per-Brief Scores: Baseline A vs Baseline B (verifying no column mix-up)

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

*Why `B01, B02, B03, B05, B07, B09, B13` hit `B NDCG@7 = 0.810`:* exact NDCG@7 of `[1,1,1,1,1,0,0]` (`include_nice = i < 5` puts 5 clean good CVs at ranks 1–5).
