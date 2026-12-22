# Parakh

## 10-Line Summary
1. Local-first prototype proving **Stages 1 & 2** of a recruiting copilot on synthetic test data (600 main CVs + 200 separate held-out-v2 CVs).
2. **Stage 1** redacts emails, phones, and labelled names, parses raw client briefs into validated JSON (optional `gemini-3.5-flash-lite` or offline rule fallback), and emits fixed template questions for missing/conflicting fields.
3. **Stage 2** applies pass-and-soft-margin filters, retrieves via **BM25 + `all-MiniLM-L6-v2` embeddings** (RRF `k=60`, top 50), and reranks with **`cross-encoder/ms-marco-MiniLM-L-6-v2`** on `experience` + `skills` lines (top 12, warmed up at startup).
4. Score fusion (`z(ce) + 1.0*must_exp_frac - 0.5*flag_count`) was fit on the 15 dev briefs and frozen before running `holdout_v2`; both **pure CE** and **fused CE** are reported side by side.
5. Every displayed reason is checked **verbatim in `cv_lines`** by code (**100.0%**).
6. Six deterministic "verify on call" rules fire correctly on **105/108 (97.2%)** planted flag cases (`105/105` matched after fixing the inverted-CTC bug in `B06`/`B14`).
7. On the **15 dev briefs**, pure CE (`exp+skills`, no fusion) got `NDCG@7 0.570 / P@5 0.587 / 90/135` (previous full-CV pure CE got `0.696 / 0.693 / 96/135` vs `Baseline A` `0.742 / 0.760 / 92/135` and `Baseline B` `0.742 / 0.840 / 96/135`). With dev-fit fusion (`w_must=1.0, w_flag=0.5`), `Ours (fused CE)` hit `0.908 / 0.893 / 131/135`.
8. On **5 new paraphrased unseen briefs** (`holdout_v2`, seed `9901`, frozen weights), **pure CE (`exp+skills`)** was **ahead on a small test** (`NDCG@7 0.595 / P@5 0.640` vs `Baseline A` `0.456 / 0.400` and `Baseline B` `0.381 / 0.280`), and **fused CE** hit `0.975 / 0.960`. All systems hit `Recall@12 = 1.000` (`30/30`), so recall cannot separate them on this small set.
9. Original frozen held-out brief parser score: **29/35 (82.9%)**; new unseen `holdout_v2` parser score (zero tuning): **34/35 (97.1%)**.
10. **Not built:** Stage 3 learning, client messaging, Saarthi 360 integration, real candidate data, login/multi-user.

> **Data note:** All candidate profiles, companies, and briefs in this repo are synthetic (`seed_background=42`, `seed_planted=2026`, `seed_holdout_v2=9901`). No real Talent Corner, client, or candidate data is used, and nothing is sent externally.

---

## Screenshots

![Parakh Ranked view — verbatim quote and Verify on call flag](docs/screenshots/ranked_view.png)

![Parakh Filtered view — PASS and SOFT MARGIN badges](docs/screenshots/filtered_view.png)

---

## Quick Start

**Prerequisites:** Python `3.11+` (tested on **Python `3.12.10`** on Windows).

```powershell
cd brief-to-shortlist
python -m pip install -r requirements.txt
python data/generate.py      # embeds & seeds 600 main CVs + 200 holdout-v2 CVs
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

## Stack

- **API & UI:** FastAPI, `uvicorn`, `pydantic`, single-page Stitch Option 2 HTML + `tailwind.config.js`
- **Database:** SQLite (`candidates` with `embedding` BLOB, `cv_lines` with `section`, `audit`, `recruiter_notes`, `overrides`)
- **Retrieval:** `rank-bm25` + `sentence-transformers/all-MiniLM-L6-v2` (384-dim L2-normalized vectors stored in SQLite) fused via RRF (`k=60`, top 50). *(TF-IDF ablation tied to 6 decimal places, so TF-IDF is kept only as the emergency fallback when `sentence-transformers` is unavailable.)*
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` on `experience` + `skills` lines (top 50 → top 12, warmed up & cached once per process) with score fusion `z(ce) + 1.0*must_exp_frac - 0.5*flag_count` and deterministic structured fallback (`app/rerank.py`).
- **Tests:** `pytest` + `httpx` (`TestClient`).

---

## Evaluation Results

Full report (including 6-decimal TF-IDF ablation, per-brief `A` vs `B` table, per-flag table, and circularity review): **[eval/results.md](eval/results.md)**.

### Stage 1 — Brief Parser

| Brief Set | Rule-Based | `gemini-3.5-flash-lite` (redacted) | Notes |
|---|---:|---:|---|
| **Dev (15 briefs)** | 76 / 76 (100.0%) | 75 / 76 (98.7%) *(13 LLM, 2 fallback)* | `B09` returned `"SaaS"` vs `"IT / Software"` |
| **Held-out v1 (original frozen)** | **29 / 35 (82.9%)** | — | Original frozen figure before Indian CTC & title fixes |
| **Held-out v1 (post-fix, incl. H04 `plant`)** | 35 / 35 (100.0%) | 33 / 35 (94.3%) *(4 LLM, 1 fallback)* | Fixed `₹8L to 10L`, `800000`, `"someone ..."`, `H04` `plant` |
| **Held-out v2 (5 NEW unseen, zero tuning)** | **34 / 35 (97.1%)** | — | Single miss: `V02` `"ceiling: 18 LPA (floor 13 LPA)"` |

### Stage 2 — Main Ranking Comparison (15 dev briefs, 600 CVs)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| **Baseline A** (BM25 raw, no filters) | 0.742 | 0.681 | 0.760 | 92/135 |
| **Baseline B** (BM25 structured + filters) | 0.742 | 0.711 | 0.840 | 96/135 |
| **Ours (pure CE, `exp+skills`, no fusion)** | 0.570 | 0.667 | 0.587 | 90/135 |
| **Ours (fused CE, weights fit on dev)** | **0.908** | **0.970** | **0.893** | **131/135** |

*Previous full-CV pure CE (no fusion) scored `NDCG@7 0.696 / Recall@12 0.711 / P@5 0.693 / 96/135` — lower than Baseline B on both NDCG@7 and P@5. Adding the flag penalty (`w_flag=0.5`) alone lifted dev `NDCG@7` from `0.570 → 0.834`, empirically confirming that non-text flags accounted for the gap.*

### Stage 2 — Held-Out v2 (5 NEW unseen paraphrased briefs, 200 CVs, seed `9901`, frozen weights)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30/30 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30/30 |
| **Ours (pure CE, `exp+skills`)** | **0.595** | 1.000 | **0.640** | 30/30 |
| **Ours (fused CE, frozen weights)** | **0.975** | 1.000 | **0.960** | 30/30 |

*Small-sample caveat:* 5 briefs; all systems hit `Recall@12 = 1.000` (`30/30`), so only `NDCG@7` and `Precision@5` separate them. Say *"ahead on a small test,"* not *"beats."*

### Trust & Per-Flag Check (243 evaluated candidates: good + planted_flags)

- **Evidence validity:** **100.0%** verbatim in `cv_lines` (see exact count in [eval/results.md](eval/results.md)).
- **Flag check:** rules fire correctly on **105 / 108 (97.2%)** planted cases (`105 / 105` raised flags matched a planted flag after fixing inverted-CTC handling on `B06` / `B14`). Because planted flags and the rules share definitions, treat this as rule correctness on planted cases, not real-world precision.

---

## Recruiter UI Features & API Reference

Built with the exact **1:1 Stitch Option 2** (*Focused Master-Detail Shortlist*) layout and `tailwind.config.js` tokens:
- **Panel 1 — Brief:** Sample brief loader (20 briefs), separated **`Parse Brief`** and **`Apply & Rank`** buttons, editable criteria, optional Gemini toggle, **Copy** client questions.
- **Pool tab:** Search + City/Role dropdowns, JSON CV import, **Full CV Drawer**.
- **Filtered tab:** **`Passed` | `Excluded` | `All`** toggle with exact rule-by-rule badges (`PASS`, `SOFT MARGIN`, `OVERRIDE`, `EXCLUDED`), exclusion counts, **`Override & Include`**.
- **Ranked tab:** Highlighted verbatim CV quotes, checkable **"Verify on call"** flags, status dropdown & call note (SQLite), **View Full CV**, **Move Up / Down / Remove**.
- **Panel 3 — Approve:** Live summary preview + **`Approve and Export CSV`** (saves to `exports/` + audit log + **direct browser download**).

17 FastAPI routes: `GET /`, `GET /tailwind.config.js`, `GET /health`, `GET /api/briefs`, `POST /api/parse-brief`, `POST /api/search`, `GET /api/pool`, `GET /api/candidate/{id}`, `POST /api/filtered`, `POST /api/override`, `POST /api/import-candidates`, `POST /api/reorder`, `POST /api/recruiter-state`, `GET /api/recruiter-state`, `POST /api/approve`, `GET /api/exports/{filename}`, `GET /api/audit`.

---

## Known Limits & Disclosures

- **Redaction scope (`app/redact.py`):** Redacts **emails, phones, honorific names, labelled names (`Contact:`, `Hiring Manager:`), and explicitly supplied known names**. Does **not** automatically redact unlabelled names (e.g., `"ask Priya"`) or client company names.
- **Synthetic data:** Metrics validate pipeline mechanics on generated test sets, not real placement outcomes.
- **Single-user local app:** No login or multi-user permissions.
- **Latency:** Cross-encoder rerank runs ~1.4–2.5 s/brief on CPU (`experience` + `skills` text) once warmed up at startup.

---

## Repository Layout

```text
brief-to-shortlist/
  README.md
  requirements.txt
  models.md
  docs/screenshots/
    ranked_view.png
    filtered_view.png
  app/
    main.py                 FastAPI app (UI + 17 routes + startup warm-up)
    parser.py               Stage 1 parser (Gemini/Groq/Anthropic + rules + templates)
    redact.py               PII redaction
    store.py                SQLite schema (candidates, cv_lines, audit, recruiter_notes, overrides)
    audit.py                audit log helpers
    embeddings.py           all-MiniLM-L6-v2 encoder & BLOB helpers (cached)
    retrieval.py            filters, BM25, embedding cosine, RRF fusion
    rerank.py               cross-encoder/ms-marco-MiniLM-L-6-v2 (exp+skills + fusion) + fallback
    evidence.py             verbatim quote selector & hard trust rule
    flags.py                6 verify-on-call rules
    pipeline.py             Stage 2 orchestrator
  data/
    generate.py             seeded generator (600 main + 200 holdout-v2 CVs, embedded)
    briefs.json             15 dev briefs
    briefs_holdout.json     5 held-out v1 briefs
    briefs_holdout_v2.json  5 NEW unseen paraphrased briefs
    ground_truth.json       planted answers for main 15
    ground_truth_holdout_v2.json  planted answers for holdout-v2
  eval/
    run_eval.py             full eval (pure + fused CE, ablation, per-brief, per-flag, holdout-v2)
    results.md              latest measured numbers
  tests/
    test_stage1.py
    test_stage2.py
    test_operational.py
    test_models_and_patches.py
  web/
    index.html              1:1 Stitch Option 2 UI wired to live APIs
    tailwind.config.js      exact Stitch theme tokens
    stitch_option2.html     original Stitch export reference
    DESIGN.md               Stitch design system reference
```
