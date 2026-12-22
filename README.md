# Parakh

## 10-Line Summary
1. Local-first prototype proving **Stages 1 & 2** of a recruiting copilot on synthetic test data (600 main CVs + 200 `holdout_v2` CVs + 200 `holdout_v3` CVs).
2. **Stage 1** redacts emails, phones, and labelled names, parses raw client briefs into validated JSON (optional `gemini-3.5-flash-lite` or offline rule fallback), and emits fixed template questions for missing/conflicting fields.
3. **Stage 2** applies pass-and-soft-margin filters, retrieves via **BM25 + `all-MiniLM-L6-v2` embeddings** (RRF `k=60`, top 50), and reranks with **`cross-encoder/ms-marco-MiniLM-L-6-v2`** on `experience` + `skills` lines (top 12, warmed up at startup).
4. Score fusion (`1.0*z(ce) + 1.0*must_exp_frac - 0.5*flag_count`) was fit on the 15 dev briefs (**in-sample**) and frozen before running `holdout_v2` and `holdout_v3`.
5. Every displayed reason is checked **verbatim in `cv_lines`** by code (**540/540 = 100.0%**).
6. Six deterministic "verify on call" rules fire correctly on **105/108 (97.2%)** planted flag cases (`105/105` matched after fixing the inverted-CTC bug in `B06`/`B14`).
7. On the **15 dev briefs**, pure CE (`exp+skills`, no fusion) scored `NDCG@7 0.570 / P@5 0.587 / 90/135` (full-CV pure CE scored `0.696 / 0.693 / 96/135` vs `Baseline A` `0.742 / 0.760 / 92/135` and `Baseline B` `0.742 / 0.840 / 96/135`). With **in-sample** fusion, dev reached `0.908 / 0.893 / 131/135`.
8. On **Holdout v2** (*out-of-sample*, 5 unseen paraphrased briefs, seed `9901`, frozen weights), **pure CE** was **ahead on a small test** (`NDCG@7 0.595 / P@5 0.640` vs `A 0.456 / 0.400`, `B 0.381 / 0.280`); fused hit `0.975 / 0.960`. All systems tied `Recall@12 = 1.000` (`30/30`).
9. On **Holdout v3** (*flags uncorrelated with relevance*, 5 unseen briefs, seed `7703`), **pure CE** scored `NDCG@7 1.000 / P@5 1.000` vs **`Baseline B` `0.919 / 0.920`** (confirming semantic domain separation beyond flag rules).
10. **Not built:** Stage 3 learning, client messaging, Saarthi 360 integration, real candidate data, login/multi-user.

> **Data note:** All candidate profiles, companies, and briefs in this repo are synthetic (`seed_background=42`, `seed_planted=2026`, `seed_holdout_v2=9901`, `seed_holdout_v3=7703`). No real Talent Corner, client, or candidate data is used, and nothing is sent externally.

---

## Screenshots (60-day notice limit)

![Parakh Ranked view — 60-day notice limit, verbatim CV quotes](docs/screenshots/ranked_view.png)

![Parakh Filtered view — 60-day notice limit, PASS and SOFT MARGIN badges](docs/screenshots/filtered_view.png)

---

## Quick Start

**Prerequisites:** Python `3.11+` (tested on **Python `3.12.10`** on Windows).

```powershell
cd brief-to-shortlist
python -m pip install -r requirements.txt
python data/generate.py      # embeds & seeds 600 main + 200 v2 + 200 v3 CVs
python eval/run_eval.py      # writes eval/results.md
python -m pytest -v          # runs all 21 unit & API tests
uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000`**. Both models warm up automatically in FastAPI `lifespan` (skip with `BTS_SKIP_WARMUP=1`). Starts cleanly at **`Pool (600) → Filtered (—) → Ranked (—)`**. No API key is required.

---

## Optional LLM Configuration (Stage 1 Brief Parser)

By default, the offline rule-based parser runs with no key. To enable live LLM parsing (redacts the brief first, validates JSON schema, retries once, auto-falls back to rules on error), create `.env` (gitignored):

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```
*(Also supports `GROQ_API_KEY` or `ANTHROPIC_API_KEY`.)*

---

## Evaluation Results

Full report (including per-flag table and per-brief `A` vs `B` table): **[eval/results.md](eval/results.md)**.

### Stage 1 — Brief Parser

| Brief Set | Rule-Based | `gemini-3.5-flash-lite` (redacted) | Notes |
|---|---:|---:|---|
| **Dev (15 briefs)** | 76 / 76 (100.0%) | 75 / 76 (98.7%) *(13 LLM, 2 fallback)* | `B09` returned `"SaaS"` vs `"IT / Software"` |
| **Held-out v1 (original frozen)** | **29 / 35 (82.9%)** | — | Original frozen figure before Indian CTC & title fixes |
| **Held-out v1 (post-fix, incl. H04 `plant`)** | 35 / 35 (100.0%) | 33 / 35 (94.3%) *(4 LLM, 1 fallback)* | Fixed `₹8L to 10L`, `800000`, `"someone ..."`, `H04` `plant` |
| **Held-out v2 (5 unseen, zero tuning)** | **34 / 35 (97.1%)** | — | Single miss: `V02` `"ceiling: 18 LPA (floor 13 LPA)"` |
| **Held-out v3 (5 unseen, zero tuning)** | **35 / 35 (100.0%)** | — | Flags uncorrelated set |

### Stage 2 — Ablation: Dev (15 briefs, *in-sample* for fused weights)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A (BM25 raw, no filters) | 0.742 | 0.681 | 0.760 | 92/135 |
| Baseline B (BM25 structured + filters) | 0.742 | 0.711 | 0.840 | 96/135 |
| CE only (`exp+skills`) | 0.570 | 0.667 | 0.587 | 90/135 |
| CE + must-have | 0.618 | 0.726 | 0.600 | 98/135 |
| CE + flag penalty *(in-sample)* | 0.834 | 0.970 | 0.813 | 131/135 |
| CE + must-have + flag penalty *(in-sample)* | **0.908** | **0.970** | **0.893** | **131/135** |

### Stage 2 — Ablation: Held-Out v2 (5 unseen paraphrased briefs, 200 CVs, seed `9901` — *out-of-sample, frozen weights*)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30/30 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30/30 |
| CE only (`exp+skills`) | 0.595 | 1.000 | 0.640 | 30/30 |
| CE + must-have | 0.595 | 1.000 | 0.640 | 30/30 |
| CE + flag penalty | **0.975** | 1.000 | **0.960** | 30/30 |
| CE + must-have + flag penalty | **0.975** | 1.000 | **0.960** | 30/30 |

*Small-sample caveat:* 5 briefs; all systems hit `Recall@12 = 1.000` (`30/30`), so only `NDCG@7` and `Precision@5` separate them. Say *"ahead on a small test,"* not *"beats."*

### Stage 2 — Held-Out v3 (5 unseen briefs, 200 CVs, seed `7703` — *flags uncorrelated with relevance*)

Per brief: **6 GOOD** candidates (3 clean + **3 with soft-margin flag**) and **6 WRONG-DOMAIN near-misses (ALL 6 clean, 0 flags)**. Tests whether the cross-encoder adds value **beyond** flag rules.

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A | 1.000 | 1.000 | 1.000 | 30/30 |
| Baseline B | 0.919 | 1.000 | 0.920 | 30/30 |
| **CE only (`exp+skills`)** | **1.000** | **1.000** | **1.000** | **30/30** |
| CE + must-have | 1.000 | 1.000 | 1.000 | 30/30 |
| CE + flag penalty | 1.000 | 1.000 | 1.000 | 30/30 |
| CE + must-have + flag penalty | 1.000 | 1.000 | 1.000 | 30/30 |

### Trust & Per-Flag Check (243 evaluated dev candidates: good + planted_flags)

- **Evidence validity:** **540 / 540 (100.0%)** verbatim in `cv_lines`.
- **Flag check:** rules fire correctly on **105 / 108 (97.2%)** planted cases (`105 / 105` raised flags matched a planted flag after fixing inverted-CTC handling on `B06` / `B14`). Because planted flags and the rules share definitions, read this as *rule correctness on planted cases*, not real-world precision.

---

## Recruiter UI & API Reference

Built with the exact **1:1 Stitch Option 2** (*Focused Master-Detail Shortlist*) layout and `tailwind.config.js` tokens:
- **Panel 1 — Brief:** Sample brief loader (20 briefs), separated **`Parse Brief`** and **`Apply & Rank`**, editable criteria, optional Gemini toggle, **Copy** client questions.
- **Pool tab:** Search + City/Role dropdowns, JSON CV import, **Full CV Drawer**.
- **Filtered tab:** **`Passed` | `Excluded` | `All`** toggle with exact rule-by-rule badges (`PASS`, `SOFT MARGIN`, `OVERRIDE`, `EXCLUDED`), exclusion counts, and **`Override & Include`**.
- **Ranked tab:** Highlighted verbatim CV quotes, checkable **"Verify on call"** flags, status dropdown & call note (SQLite), **View Full CV**, **Move Up / Down / Remove**.
- **Panel 3 — Approve:** Live summary preview + **`Approve and Export CSV`** (saves to `exports/` + audit log + **direct browser download**).

17 FastAPI routes: `GET /`, `GET /tailwind.config.js`, `GET /health`, `GET /api/briefs`, `POST /api/parse-brief`, `POST /api/search`, `GET /api/pool`, `GET /api/candidate/{id}`, `POST /api/filtered`, `POST /api/override`, `POST /api/import-candidates`, `POST /api/reorder`, `POST /api/recruiter-state`, `GET /api/recruiter-state`, `POST /api/approve`, `GET /api/exports/{filename}`, `GET /api/audit`.

---

## Known Limits & Disclosures

- **Redaction scope (`app/redact.py`):** Redacts **emails, phones, honorific names, labelled names (`Contact:`, `Hiring Manager:`), and explicitly supplied known names**. Does **not** automatically redact unlabelled names (e.g., `"ask Priya"`) or client company names.
- **Synthetic data:** Metrics validate pipeline mechanics on generated test sets, not real placement outcomes.
- **Single-user local app:** No login or multi-user permissions.
- **Latency:** Cross-encoder rerank runs ~1.1–3.0 s/brief on CPU (`experience` + `skills` text) after startup warm-up.
