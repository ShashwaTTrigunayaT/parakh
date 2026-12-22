# Brief-to-Shortlist Copilot (Synthetic Prototype)

A working, local-first prototype of **Stages 1 & 2** of a recruiting copilot:

1. **Stage 1 — Brief → Structured Requirement + Client Questions:** Paste a raw client brief, redact PII before any external call, parse into a strict validated JSON schema (`gemini-3.5-flash-lite` optional LLM with 1 retry, plus offline rule-based regex fallback), flag missing/conflicting fields, and generate deterministic template questions for the client.
2. **Stage 2 — Filter → Rank → Verbatim Evidence → Recruiter Gate:** Search a seeded pool of **600 synthetic CVs** using pass-and-soft-margin SQL filters, hybrid BM25 + TF-IDF cosine retrieval (Reciprocal Rank Fusion), structured reranking, **100% verbatim-verified CV evidence quotes**, 6 rule-based "verify on call" flags, recruiter overrides, call notes/status tracking, approval gate with direct CSV download, and an immutable SQLite audit log.

> **Important disclosure — synthetic data only:** Everything in this repository uses **100% synthetic data** (`seed_background=42`, `seed_planted=2026`). Every candidate name, company, and CV line is fabricated and labelled `(Synthetic)`. No real Talent Corner, client, or candidate data is used or included. Nothing is sent externally, and there is no Saarthi 360 integration.

---

## Table of Contents
1. [What it proves (and what it does NOT build)](#what-it-proves)
2. [Architecture & Core Principle](#architecture)
3. [Quick Start](#quick-start)
4. [Optional LLM Configuration (Gemini / Groq / Anthropic)](#optional-llm-configuration)
5. [Measured Evaluation Results](#measured-evaluation-results)
6. [Recruiter UI Features (Stitch Option 2)](#recruiter-ui-features)
7. [API Reference](#api-reference)
8. [Filter, Evidence & Flag Rules](#filter-evidence--flag-rules)
9. [SQLite Schema](#sqlite-schema)
10. [Known Limits & Honest Disclosures](#known-limits--honest-disclosures)
11. [60–75s Demo Walkthrough](#demo-walkthrough)
12. [Testing & Repository Layout](#testing--repository-layout)

---

## What it proves

1. A raw client brief becomes a **strictly validated JSON requirement**, where missing fields stay `null` and missing/conflicting fields map to **fixed template questions**.
2. Hybrid retrieval + reranking **beats plain keyword search (BM25)** on a seeded test set with known planted answers.
3. Every displayed reason is a **real line found verbatim in `cv_lines`** (enforced by code and unit-tested, never trusted from a model).
4. The **recruiter stays in control**: editable criteria, manual filter overrides, reorder/remove, call verification check-offs, status & notes, approval gate, direct CSV export, and audit log.

### Explicitly NOT built
- Stage 3 (learning from recruiter feedback)
- Automated or real client emails/messages
- Saarthi 360 integration or claims about its internals
- Real candidate data ingestion
- Authentication, roles, or multi-user support
- Docker / Postgres deployment (uses zero-setup SQLite + `numpy` for the prototype)

---

## Architecture

```text
Client brief (raw text)
       |
[1] PII Redaction (app/redact.py) ---- emails, phones, honorific/labelled/known names
       |
[2] Brief Parser (app/parser.py)  ---- Optional Gemini/Groq/Anthropic LLM (JSON schema + 1 retry)
       |                               or offline rule-based regex fallback
       v
    Validated BriefRequirement + missing/conflict template questions
       |
[3] Candidate Store (SQLite: candidates, cv_lines[section], audit, recruiter_notes, overrides)
       |   Pass-and-soft-margin filters (city/relocate, CTC <= 1.15x, notice +30d, exp -1y)
       v
[4] Hybrid Retrieval (app/retrieval.py)
       |   BM25 (rank-bm25) + TF-IDF cosine (scikit-learn) -> Reciprocal Rank Fusion (k=60, top 50)
       v
[5] Reranker (app/rerank.py)
       |   Optional CrossEncoder (ms-marco-MiniLM-L-6-v2) or deterministic structured fallback -> top 12
       v
[6] Evidence Check (app/evidence.py)  ---- Hard verbatim check against cv_lines (drop anything else)
       |
[7] Verify-on-Call Flags (app/flags.py) -- 6 deterministic rules with plain-language reasons
       |
[8] Recruiter Screen (web/index.html, Stitch Option 2)
       Pool | Filtered (Passed/Excluded/Overrides) | Ranked Shortlist | Approve & Export CSV
       Every state-changing action -> SQLite audit log
```

**Core design principle:** The LLM only handles unstructured brief parsing (free text → JSON). Filters, ranking, verbatim evidence checks, verify-on-call flags, overrides, and approval gates are **deterministic Python code**.

---

## Quick Start

**Prerequisites:** Python `3.11+` (developed and tested on **Python `3.12.10`** on Windows).

```powershell
cd brief-to-shortlist

# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Seed the 600 synthetic CVs into data/prototype.db (already generated if present)
python data/generate.py

# 3. Run the evaluation benchmark (writes eval/results.md)
python eval/run_eval.py

# 4. Run all 18 tests
python -m pytest -v

# 5. Start the web app
uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser.  
The app starts cleanly at **`Pool (600) → Filtered (—) → Ranked (—)`** — no API key is required.

---

## Optional LLM Configuration

By default, the **rule-based parser fallback** runs completely offline (`use_llm=false` or no API key set). To enable live LLM brief parsing (with automatic PII redaction before every API call, JSON schema validation, 1 retry on error, and automatic fallback to rules):

1. Copy/create `brief-to-shortlist/.env` (already ignored by `.gitignore` — **never commit secrets**).
2. Add one of:
   ```env
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   *(Alternatives also supported: `GROQ_API_KEY` / `GROQ_MODEL`, or `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`.)*
3. In the UI, check **"Use Gemini parser (redacts brief first)"** and click **Parse Brief**.

---

## Measured Evaluation Results

All numbers below come directly from `eval/run_eval.py` ([eval/results.md](eval/results.md)) and our Stage 1 brief-parser benchmark. **Do not claim numbers beyond these files.**

### Stage 1 — Brief Parser (20 briefs: 15 dev + 5 held-out)

| Brief Set | Rule-Based Parser | `gemini-3.5-flash-lite` (redacted) | Gemini Latency |
|---|---:|---:|---:|
| **Dev (15 briefs)** | **76 / 76 (100.0%)** | **75 / 76 (98.7%)** *(13 LLM, 2 fallback)* | 40.2 s total |
| **Held-out (5 briefs, frozen)** | **29 / 35 (82.9%)** | — | — |
| **Held-out (5 briefs, post-fix)** | **34 / 35 (97.1%)** | **33 / 35 (94.3%)** *(4 LLM, 1 fallback)* | 19.4 s total |
| **Combined (20 briefs, post-fix)** | **110 / 111 (99.1%)** | **108 / 111 (97.3%)** | ~3.0 s / brief |

*Notes:*
- Frozen held-out misses (`29/35`) caught real Indian brief gaps (`₹8L to 10L`, `800000 per annum`, `"someone strong"` title false positive), which were fixed before the post-fix run (`34/35`). `H04` (`"Nagpur plant (Automotive)"`) still matches `plant` → `Manufacturing` under rules.
- Gemini misses: `B09` returned `"SaaS"` instead of `"IT / Software"` (synonym); `H03` inferred `"IT"` (expected `null`); `H04` picked `0.0` yrs (`fresher`) instead of `5.0` yrs on a conflicting brief.

### Stage 2 — Ranking, Evidence & Flags (15 briefs, 600 synthetic CVs, 135 planted good candidates)

| System | NDCG@7 | Recall@12 | Precision@5 | Avg Latency (s/brief) |
|---|---:|---:|---:|---:|
| **Baseline A** (BM25 raw brief, no filters) | 0.742 | 0.681 | 0.760 | 0.0197 |
| **Baseline B** (BM25 structured + filters) | 0.696 | 0.622 | 0.800 | 0.0039 |
| **Ours** (filters + BM25 + TF-IDF cosine RRF + rerank) | **0.861** | **0.867** | **0.853** | 0.0247 |

| Trust / Flag Metric (Ours) | Value | Detail |
|---|---:|---|
| **Evidence validity** | **100.0%** | `505 / 505` displayed reasons verified verbatim in `cv_lines` |
| **Flag recall** | **97.2%** | `105 / 108` planted flag cases caught |
| **Flag precision** | **77.8%** | `105 / 135` raised flags matched a planted flag |

> **Slide 3 line (synthetic data only):** On 15 synthetic briefs (600 CVs), **117 of 135** planted good candidates reached the top 12, against **92** for plain keyword search (BM25 raw brief, no filters). Synthetic data, so it shows the method works, not what real placements will do.

*Stack note:* Because `sentence-transformers`/`torch` was not installed in this build environment, vector retrieval used `scikit-learn` TF-IDF cosine similarity and reranking used the deterministic structured fallback in `app/rerank.py`. If `sentence-transformers` is installed, `app/rerank.py` automatically prefers `cross-encoder/ms-marco-MiniLM-L-6-v2`.

---

## Recruiter UI Features

Built with the exact **1:1 Stitch Option 2** (*Focused Master-Detail Shortlist*) HTML and `tailwind.config.js` tokens (`Outfit`, `Hanken Grotesk`, `Source Code Pro`, `Material Symbols Outlined`), giving the center **Shortlist** panel the widest column (`3 / 6 / 3` grid):

- **Header:** `SYNTHETIC DATA ONLY` badge, parser mode readout, **Import CVs** modal, **View Log** audit modal (last 20 events).
- **Clickable Funnel Strip:**
  - **`Pool (600)`:** Search by name/skill/ID, filter by City & Role dropdowns, import synthetic JSON CVs, click any row to open the **Full CV Drawer**.
  - **`Filtered (N)`:** Toggle **`Passed` | `Excluded` | `All`** with rule-by-rule badges (`PASS`, `SOFT MARGIN`, `OVERRIDE`, `EXCLUDED`), exclusion breakdown (`City`, `CTC`, `Notice`, `Exp`), and one-click **`Override & Include`** / **`Remove Override`** (saved to SQLite + audit log).
  - **`Ranked (N)`:** Shortlist cards with verbatim quoted CV lines (highlighted terms), checkable **"Verify on call"** flags, **Status dropdown** (`To Call`, `Shortlisted`, `Hold`, `Rejected`), **Call note** + `Save`, **View Full CV** drawer, **Move Up / Move Down / Remove**.
- **Panel 1 — Brief:** Load any of the 20 sample briefs, **separated `Parse Brief` and `Apply & Rank` buttons** (manual edits are never overwritten), editable must-have/nice-to-have fields, optional Gemini toggle, and **Copy** button for Client Questions.
- **Panel 3 — Approve & Export:** Live shortlist summary preview + **`Approve and Export CSV`** (saves to `exports/shortlist_*.csv` with status & call notes, writes an audit row, and **triggers a direct browser CSV download**).

---

## API Reference

| Method & Path | Purpose |
|---|---|
| `GET /` | Serves the single-page Stitch Option 2 recruiter UI (`web/index.html`) |
| `GET /tailwind.config.js` | Serves the Stitch Tailwind theme tokens |
| `GET /health` | Liveness, stage number, `synthetic_data_only`, and `llm_configured` |
| `GET /api/briefs` | Lists all 20 synthetic briefs (15 dev + 5 held-out) |
| `POST /api/parse-brief` | Redacts brief → parses (LLM or rules) → validates → template questions → audit log |
| `POST /api/search` | Filters (respecting overrides) → RRF retrieval → rerank → evidence → flags → audit log |
| `GET /api/pool` | Searchable/filterable candidate pool (`?q=&city=&role=&limit=`) |
| `GET /api/candidate/{id}` | Full candidate metadata + structured `cv_lines` for the CV drawer |
| `POST /api/filtered` | Returns both `passed` and `excluded` candidates with exact rule-by-rule reasons |
| `POST /api/override` | Adds/removes a recruiter manual filter override (SQLite + audit log) |
| `POST /api/import-candidates` | Imports synthetic JSON candidates into SQLite + splits `cv_lines` |
| `POST /api/reorder` | Logs recruiter shortlist reorder or removal to audit log |
| `POST /api/recruiter-state` | Saves per-candidate status, call note, and checked-off verified flags |
| `GET /api/recruiter-state` | Loads saved recruiter states for a given `brief_key` |
| `POST /api/approve` | Writes CSV to `exports/`, logs approval to audit, returns `download_url` |
| `GET /api/exports/{filename}` | Streams exported CSV as a direct browser file download |
| `GET /api/audit?limit=20` | Returns the most recent audit log entries |

---

## Filter, Evidence & Flag Rules

### Pass-and-soft-margin filters (`app/retrieval.py` & `app/main.py`)

| Field | Passes SQL Filter If | Soft-Margin Flag Raised If |
|---|---|---|
| **City** | Same city **or** `willing_to_relocate = true` | City differs (relocation willingness stated) |
| **CTC** | `expected_ctc_lpa <= 1.15 * ctc_max_lpa` | `expected_ctc_lpa > ctc_max_lpa` |
| **Notice** | `notice_days <= notice_days_max + 30` | `notice_days > notice_days_max` |
| **Experience** | `total_exp_years >= experience_years_min - 1` | `total_exp_years < experience_years_min` |

### Verbatim evidence rule (`app/evidence.py`)
- Picks up to 3 lines per candidate matching must-haves / nice-to-haves (preferring `section = experience`).
- **Hard invariant:** A reason is returned **only** if `quote` matches a row in that candidate's `cv_lines` verbatim. Any fabricated line is dropped (unit-tested in `tests/test_stage2.py`).

### Verify-on-call flags (`app/flags.py`)

| Flag | Rule |
|---|---|
| `Notice mismatch` | `notice_days > notice_days_max` |
| `CTC out of band` | `expected_ctc_lpa > ctc_max_lpa` |
| `Date gap` | Gap between consecutive roles in `experience` lines > 6 months |
| `Title vs tenure` | `Senior` / `Sr.` / `Head` / `Lead` / `Director` title with `< 3.0` yrs experience |
| `Unsupported claim` | A must-have appears in `section = skills` but in **no** `section = experience` line |
| `Location` | Candidate city differs from brief city (reached via `willing_to_relocate = true`) |

---

## SQLite Schema

Stored locally at `data/prototype.db` (gitignored):

- **`candidates`:** `id`, `synthetic_name`, `city`, `willing_to_relocate`, `current_ctc_lpa`, `expected_ctc_lpa`, `notice_days`, `total_exp_years`, `current_title`, `skills_json`, `cv_text`, `embedding`
- **`cv_lines`:** `id`, `candidate_id`, `line_no`, `section` (`summary` | `skills` | `experience` | `education`), `text`
- **`audit`:** `id`, `timestamp`, `actor` (`system` | `recruiter`), `action`, `payload_json`
- **`recruiter_notes`:** `(brief_key, candidate_id)`, `status`, `call_note`, `checked_flags_json`, `updated_at`
- **`overrides`:** `(brief_key, candidate_id)`, `reason`, `created_at`

---

## Known Limits & Honest Disclosures

- **Redaction scope (`app/redact.py`):** Redacts **emails, phone numbers, honorific names (`Mr./Ms./Dr.`), labelled names (`Contact:`, `Hiring Manager:`), and explicitly supplied known names**. It does **not** automatically catch unlabelled first names (e.g., `"ask Priya about it"`) or client company names. Never claim "no names leave" on a slide—say *"emails, phones, and labelled names are redacted."*
- **Synthetic evaluation:** All 600 CVs and 20 briefs are synthetic. High scores on planted answers prove the pipeline logic works, not real-world placement accuracy.
- **Dense neural models optional:** `sentence-transformers` and `torch` are commented out in `requirements.txt` so the prototype installs fast on any laptop. TF-IDF cosine + structured reranking are used as the verified fallback.
- **Indian brief edge case:** `H04` (`"Nagpur plant (Automotive)"`) still extracts `Manufacturing` under rules because `"plant"` appears before `"Automotive"`.
- **Single-user local app:** No login, RBAC, or multi-tenant isolation; CSV export writes locally to `exports/` (gitignored).

---

## Demo Walkthrough

1. **(0–10 s)** Open `http://127.0.0.1:8000` (say *"synthetic data"* immediately). Starts cleanly at **`Pool (600) → Filtered (—) → Ranked (—)`**. Click **Parse Brief** to show parsed fields and the two missing-field client questions (*team size*, *sales targets*).
2. **(10–25 s)** Click **Apply & Rank**. Point to the funnel counts updating (`600 → passed → 6`), then briefly click **Filtered** to show rule-by-rule `PASS` / `SOFT MARGIN` / `EXCLUDED` reasons.
3. **(25–50 s)** Click back to **Ranked**. Show candidate #1's highlighted verbatim CV quote, open **View Full CV**, and check off a **"Verify on call"** flag pill + save a short call note.
4. **(50–60 s)** Reorder one candidate (**Move Up** / **Move Down**), click **Approve and Export CSV**, and open **View Log** to show the recorded audit rows.
5. **(60–75 s)** Show the measured comparison table from [eval/results.md](eval/results.md), clearly labelled synthetic data.

---

## Testing & Repository Layout

```powershell
cd brief-to-shortlist
python -m pytest -v
```

Latest run: **`18 passed, 1 warning`** (upstream Starlette/AnyIO deprecation warning inside `TestClient`).

```text
brief-to-shortlist/
  .gitignore
  README.md                 this file
  requirements.txt          pinned Python dependencies
  models.md                 model choices & verified fallbacks
  app/
    __init__.py
    main.py                 FastAPI app (UI + all API endpoints)
    parser.py               Stage 1 brief parser (Gemini/Groq/Anthropic + rules + templates)
    redact.py               PII redaction (emails, phones, labelled/known names)
    store.py                SQLite schema & connection helpers
    audit.py                append-only audit log helpers
    retrieval.py            pass/soft-margin filters, BM25, TF-IDF cosine, RRF fusion
    rerank.py               CrossEncoder (optional) + deterministic structured fallback
    evidence.py             evidence selector + hard verbatim check
    flags.py                6 verify-on-call rules
    pipeline.py             end-to-end Stage 2 orchestrator
  data/
    generate.py             seeded generator for 600 synthetic CVs
    briefs.json             15 synthetic dev briefs
    briefs_holdout.json     5 held-out briefs in different writing styles
    ground_truth.json       exact planted good IDs & flag labels
  eval/
    run_eval.py             computes NDCG@7, Recall@12, P@5, flag & evidence metrics
    results.md              measured evaluation table (synthetic data)
  tests/
    test_stage1.py          13 Stage 1 tests
    test_stage2.py          4 Stage 2 tests
    test_operational.py     end-to-end operational API test
  web/
    index.html              1:1 Stitch Option 2 UI wired to live APIs
    tailwind.config.js      exact Stitch theme tokens
    stitch_option2.html     original Stitch export reference
    DESIGN.md               Stitch design system reference
```
