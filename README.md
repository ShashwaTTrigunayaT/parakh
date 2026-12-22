# Brief-to-Shortlist Copilot

## 10-Line Summary
1. Local-first prototype proving **Stages 1 & 2** of a recruiting copilot on synthetic test data (600 main CVs + 200 separate held-out-v2 CVs).
2. **Stage 1** redacts emails, phones, and labelled names, parses raw client briefs into validated JSON (optional `gemini-3.5-flash-lite` or offline rule fallback), and emits fixed template questions for missing/conflicting fields.
3. **Stage 2** applies pass-and-soft-margin filters, retrieves via **BM25 + `all-MiniLM-L6-v2` embeddings** (RRF `k=60`, top 50), and reranks with **`cross-encoder/ms-marco-MiniLM-L-6-v2`** (top 12).
4. Every displayed reason is checked **verbatim in `cv_lines`** by code (**540/540 = 100.0%**).
5. Six deterministic "verify on call" flags caught **105/108 (97.2%)** planted cases at **105/105 (100.0%)** precision after fixing the inverted-CTC band bug.
6. On the **15 literal dev briefs**, `Ours` placed **96/135** planted good CVs in top 12 vs **92/135** for raw BM25 (`Baseline A`), tying `Baseline B` (`96/135`) and trailing it on NDCG@7 (`0.696` vs `0.742`) because MS-MARCO doesn't penalize non-text flags.
7. On **5 new paraphrased unseen briefs** (`holdout_v2`, seed `9901`, zero tuning), `Ours` beat **both** baselines: **NDCG@7 `0.517` / P@5 `0.480`** vs `Baseline A` (`0.456` / `0.400`) and `Baseline B` (`0.381` / `0.280`).
8. Original frozen held-out brief parser score: **29/35 (82.9%)**; new unseen `holdout_v2` parser score (zero tuning): **34/35 (97.1%)**.
9. Single-page **Stitch Option 2** UI gives recruiters clickable **Pool**, **Filtered** (`PASS` / `SOFT MARGIN` / `EXCLUDED` + manual overrides), **Ranked Shortlist** (Full CV drawer, checkable flags, call status/notes), direct CSV download, and an SQLite audit log.
10. **Not built:** Stage 3 learning, client messaging, Saarthi 360 integration, real candidate data, login/multi-user.

> **Data note:** All candidate profiles, companies, and briefs in this repo are synthetic (`seed_background=42`, `seed_planted=2026`, `seed_holdout_v2=9901`). No real Talent Corner, client, or candidate data is used, and nothing is sent externally.

---

## Quick Start

**Prerequisites:** Python `3.11+` (tested on **Python `3.12.10`** on Windows).

```powershell
cd brief-to-shortlist
python -m pip install -r requirements.txt
python data/generate.py      # embeds & seeds 600 main CVs + 200 holdout-v2 CVs
python eval/run_eval.py      # writes eval/results.md
python -m pytest -v          # runs all unit & API tests
uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000`**. Starts cleanly at **`Pool (600) → Filtered (—) → Ranked (—)`**. No API key is required.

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
- **Retrieval:** `rank-bm25` + `sentence-transformers/all-MiniLM-L6-v2` (384-dim L2-normalized vectors stored in SQLite) fused via RRF (`k=60`, top 50). *(TF-IDF ablation tied identically, so TF-IDF is kept only as the offline emergency fallback when `sentence-transformers` is unavailable.)*
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (top 50 → top 12, cached once per process), with deterministic structured fallback (`app/rerank.py`).
- **Tests:** `pytest` + `httpx` (`TestClient`).

---

## Evaluation Results

Full report with ablation, per-flag table, Baseline B diagnosis, and circularity review: **[eval/results.md](eval/results.md)**.

### Stage 1 — Brief Parser

| Brief Set | Rule-Based | `gemini-3.5-flash-lite` (redacted) | Notes |
|---|---:|---:|---|
| **Dev (15 briefs)** | 76 / 76 (100.0%) | 75 / 76 (98.7%) *(13 LLM, 2 fallback)* | `B09` returned `"SaaS"` vs `"IT / Software"` |
| **Held-out v1 (original frozen)** | **29 / 35 (82.9%)** | — | Original frozen figure before Indian CTC & title fixes |
| **Held-out v1 (post-fix, incl. H04 `plant`)** | 35 / 35 (100.0%) | 33 / 35 (94.3%) *(4 LLM, 1 fallback)* | Fixed `₹8L to 10L`, `800000`, `"someone ..."`, `H04` `plant` |
| **Held-out v2 (5 NEW unseen, zero tuning)** | **34 / 35 (97.1%)** | — | Single miss: `V02` `"ceiling: 18 LPA (floor 13 LPA)"` |

### Stage 2 — Main Ranking Comparison (15 briefs, 600 CVs, `bm25+all-MiniLM-L6-v2` + `cross_encoder_ms_marco`)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| **Baseline A** (BM25 raw, no filters) | 0.742 | 0.681 | 0.760 | 92/135 | 0.0700 |
| **Baseline B** (BM25 structured + filters) | 0.742 | 0.711 | 0.840 | 96/135 | 0.0168 |
| **Ours** (BM25 + MiniLM + CrossEncoder) | 0.696 | 0.711 | 0.693 | 96/135 | 4.0793 |

*Why Baseline B beats `A` overall yet trails on a few briefs:* BM25 over a small filtered pool lets near-misses with extra nice-to-have keywords occasionally outrank clean good CVs (and before the `max(min, max)` inverted-CTC fix, `B06`/`B14` collapsed).

### Stage 2 — Held-Out v2 (5 NEW unseen paraphrased briefs, 200 CVs, seed `9901`, zero tuning)

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30/30 | 0.0160 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30/30 | 0.0030 |
| **Ours** | **0.517** | **1.000** | **0.480** | **30/30** | 1.6263 |

### Trust & Per-Flag Breakdown (15 briefs)

- **Evidence validity:** **540 / 540 (100.0%)** verbatim in `cv_lines`
- **Flag recall:** **105 / 108 (97.2%)** · **Flag precision:** **105 / 105 (100.0%)**
- `Notice mismatch` `24/24`, `CTC out of band` `26/26`, `Date gap` `15/15`, `Title vs tenure` `15/15`, `Location` `13/13`, `Unsupported claim` `12/15` (3 misses where skill word appeared naturally inside job title / `"reconciliations"`).

---

## Recruiter UI Features & Screenshots

- **Header:** `SYNTHETIC DATA ONLY` badge, parser mode readout, **Import CVs**, **View Log** (last 20 audit rows).
- **Panel 1 — Brief:** Sample brief loader (20 briefs), separated **`Parse Brief`** and **`Apply & Rank`** buttons, editable criteria, optional Gemini toggle, **Copy** client questions.
- **Pool tab:** Search + City/Role dropdowns, JSON CV import, click any row for **Full CV Drawer**.
- **Filtered tab:** **`Passed` | `Excluded` | `All`** toggle with exact rule-by-rule badges (`PASS`, `SOFT MARGIN`, `OVERRIDE`, `EXCLUDED`), exclusion counts, and **`Override & Include`**.
- **Ranked tab:** Highlighted verbatim CV quotes, checkable **"Verify on call"** flags, status dropdown & call note persisted in SQLite, **View Full CV**, **Move Up / Down / Remove**.
- **Panel 3 — Approve:** Live summary preview + **`Approve and Export CSV`** (saves to `exports/` + logs audit + **direct browser download**).

---

## API Reference

| Method & Path | Purpose |
|---|---|
| `GET /` | Serves `web/index.html` (Stitch Option 2) |
| `GET /tailwind.config.js` | Serves Stitch Tailwind theme tokens |
| `GET /health` | Status, stage, `synthetic_data_only`, `llm_configured` |
| `GET /api/briefs` | Lists sample briefs (`briefs.json` + `briefs_holdout.json`) |
| `POST /api/parse-brief` | Redacts → parses (LLM or rules) → validates → template questions → audit |
| `POST /api/search` | Filters (+ overrides) → BM25+MiniLM RRF → CrossEncoder → evidence → flags |
| `GET /api/pool` | Searchable/filterable pool (`?q=&city=&role=&limit=`) |
| `GET /api/candidate/{id}` | Full candidate + structured `cv_lines` |
| `POST /api/filtered` | `passed` + `excluded` rows with exact rule-by-rule reasons |
| `POST /api/override` | Add/remove manual filter override (SQLite + audit) |
| `POST /api/import-candidates` | Import JSON CVs into SQLite + split `cv_lines` |
| `POST /api/reorder` | Record recruiter reorder/remove in audit |
| `POST /api/recruiter-state` / `GET` | Persist status, call note, checked-off flags per brief |
| `POST /api/approve` | Write CSV to `exports/`, log approval, return `download_url` |
| `GET /api/exports/{filename}` | Direct browser CSV download |
| `GET /api/audit?limit=20` | Recent audit log entries |

---

## Known Limits & Disclosures

- **Redaction scope (`app/redact.py`):** Redacts **emails, phones, honorific names, labelled names (`Contact:`, `Hiring Manager:`), and explicitly supplied known names**. Does **not** automatically redact unlabelled names (e.g., `"ask Priya"`) or client company names.
- **Data scope:** All test CVs, briefs, and planted answers are generated test data; metrics validate pipeline mechanics, not real-world placement outcomes.
- **Single-user local app:** No login or multi-user permissions.
- **Latency:** Cross-encoder rerank runs ~4.1 s/brief on CPU (50 pairs) vs ~0.02 s for BM25 alone; cached once per process after first load.

---

## Repository Layout

```text
brief-to-shortlist/
  README.md                 this file
  requirements.txt          dependencies (incl. torch & sentence-transformers)
  models.md                 model IDs & fallbacks
  app/
    main.py                 FastAPI app (UI + 17 routes)
    parser.py               Stage 1 parser (Gemini/Groq/Anthropic + rules + templates)
    redact.py               PII redaction
    store.py                SQLite schema (candidates, cv_lines, audit, recruiter_notes, overrides)
    audit.py                audit log helpers
    embeddings.py           all-MiniLM-L6-v2 encoder & BLOB helpers (cached)
    retrieval.py            filters, BM25, embedding cosine, RRF fusion
    rerank.py               cross-encoder/ms-marco-MiniLM-L-6-v2 + deterministic fallback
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
    run_eval.py             full eval, TF-IDF ablation, per-flag table, holdout-v2
    results.md              latest measured numbers
  tests/
    test_stage1.py          Stage 1 tests (incl. Indian formats & H04 fix)
    test_stage2.py          Stage 2 tests
    test_operational.py     end-to-end operational API test
    test_models_and_patches.py  inverted-CTC fix, retrieval & rerank/fallback tests
  web/
    index.html              1:1 Stitch Option 2 UI wired to live APIs
    tailwind.config.js      exact Stitch theme tokens
    stitch_option2.html     original Stitch export reference
    DESIGN.md               Stitch design system reference
```
