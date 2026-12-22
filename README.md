<div align="center">

# Parakh

**Brief-to-Shortlist Recruiting Copilot — Local-First Prototype**

*Turn messy client briefs into structured requirements, rank candidates with semantic reranking, and back every single reason with a verbatim line from the CV.*

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white" />
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-Local%20Store-003B57?logo=sqlite&logoColor=white" />
  <img alt="Tests" src="https://img.shields.io/badge/pytest-21%20passed-047857" />
  <img alt="Evidence" src="https://img.shields.io/badge/Verbatim%20Evidence-100%25-780026" />
  <img alt="Data" src="https://img.shields.io/badge/Data-Synthetic%20Only-006A63" />
</p>

[Highlights](#-at-a-glance) · [Screenshots](#-screenshots) · [Quick Start](#-quick-start) · [Results](#-evaluation-results) · [Architecture](#-architecture) · [API](#-api-reference)

</div>

> **Data note:** Every candidate profile, company, and brief in this repository is synthetic (`seed_background=42`, `seed_planted=2026`, `seed_holdout_v2=9901`, `seed_holdout_v3=7703`). No real client or candidate data is used, and nothing is sent externally.

---

## ⚡ At a Glance

1. **Stages 1 & 2 working end-to-end** on 600 main CVs, 200 `holdout_v2` CVs, and 200 `holdout_v3` CVs.
2. **Stage 1 — Brief Parser:** redacts emails, phones, and labelled names, extracts strict JSON (optional `gemini-3.5-flash-lite` or offline rule fallback), and generates fixed template questions for missing/conflicting fields.
3. **Stage 2 — Retrieval & Rerank:** pass-and-soft-margin filters → **BM25 + `all-MiniLM-L6-v2`** (RRF `k=60`, top 50) → **`cross-encoder/ms-marco-MiniLM-L-6-v2`** on `experience` + `skills` lines (top 12, warmed up at startup).
4. **Score Fusion:** `1.0·z(ce) + 1.0·must_exp_frac − 0.5·flag_count` (weights fit on 15 dev briefs — *in-sample* — and frozen for `v2` and `v3`).
5. **100% Verbatim Evidence:** every displayed reason is verified verbatim in `cv_lines` by code (**540 / 540**).
6. **6 Verify-on-Call Flags:** rules fire correctly on **105 / 108 (97.2%)** planted cases (`105 / 105` raised matched a planted flag after fixing inverted-CTC handling on `B06`/`B14`).
7. **Dev Set (15 briefs):** pure CE (`exp+skills`) scored `NDCG@7 0.570 / P@5 0.587 / 90/135` (full-CV pure CE: `0.696 / 0.693 / 96/135`, trailing `Baseline A` `0.742 / 0.760 / 92/135` and `Baseline B` `0.742 / 0.840 / 96/135`). With *in-sample* fusion: **`0.908 / 0.893 / 131/135`**.
8. **Holdout v2 (5 unseen paraphrased briefs, *out-of-sample*):** pure CE was **ahead on a small test** (`NDCG@7 0.595 / P@5 0.640` vs `A 0.456 / 0.400`, `B 0.381 / 0.280`); fused hit **`0.975 / 0.960`**. All systems tied `Recall@12 = 1.000` (`30/30`).
9. **Holdout v3 (5 unseen briefs, *flags uncorrelated with relevance*):** **pure CE** scored **`NDCG@7 1.000 / P@5 1.000`** (`Baseline A` also scored `1.000`; `Baseline B` `0.919 / 0.920`), confirming it separates domains without relying on flags (not a claim of beating keyword search).
10. **Not built:** Stage 3 learning, client messaging, external ATS integration, real candidate data, login/multi-user.

---

## 📸 Screenshots

*Captured at a matching **15-day notice limit** (in both brief text and criteria) with the `SYNTHETIC DATA ONLY` badge visible.*

<table>
  <tr>
    <th width="50%">Ranked Shortlist — Verbatim CV Evidence</th>
    <th width="50%">Filtered View — PASS &amp; SOFT MARGIN Rules</th>
  </tr>
  <tr>
    <td><img src="docs/screenshots/ranked_view.png" alt="Parakh Ranked view — 15-day notice limit, verbatim CV quotes and Verify on call flag" /></td>
    <td><img src="docs/screenshots/filtered_view.png" alt="Parakh Filtered view — 15-day notice limit, PASS and SOFT MARGIN badges" /></td>
  </tr>
  <tr>
    <td><sub>Highlighted verbatim quotes, checkable <i>Verify on call</i> flags, call status/notes, Full CV drawer, reorder &amp; CSV export.</sub></td>
    <td><sub>Rule-by-rule <code>PASS</code>, <code>SOFT MARGIN</code>, <code>EXCLUDED</code>, and manual <code>Override &amp; Include</code> controls logged to audit.</sub></td>
  </tr>
</table>

---

## 🏗 Architecture

```text
Client Brief (raw text)
       │
       ▼
  [1] PII Redaction        emails · phones · honorific / labelled / known names
       │
       ▼
  [2] Brief Parser         optional Gemini/Groq/Anthropic (JSON + 1 retry) or regex fallback
       │                   → validated BriefRequirement + fixed template questions
       ▼
  [3] Pass/Flag Filters    city/relocate · CTC ≤ 1.15× · notice +30d · exp −1y
       │                   (near-misses survive inside soft margins so they can be flagged)
       ▼
  [4] Hybrid Retrieval     BM25 (rank-bm25) + all-MiniLM-L6-v2 cosine → RRF (k=60, top 50)
       │
       ▼
  [5] Reranker             cross-encoder/ms-marco-MiniLM-L-6-v2 on experience + skills → top 12
       │                   score = 1.0·z(ce) + 1.0·must_exp_frac − 0.5·flag_count
       ▼
  [6] Trust & Flags        verbatim cv_lines check (hard invariant) + 6 verify-on-call rules
       │
       ▼
  [7] Recruiter Gate       Pool · Filtered · Ranked · Overrides · Call Notes · CSV · Audit Log
```

**Design principle:** The LLM only handles free-text brief parsing. Filters, ranking, verbatim evidence checks, flags, overrides, and approval gates are deterministic Python code.

---

## 🚀 Quick Start

**Prerequisites:** Python `3.11+` *(tested on Python `3.12.10`, Windows)*. No API key required.

```powershell
cd brief-to-shortlist
python -m pip install -r requirements.txt
python data/generate.py      # embeds & seeds 600 main + 200 v2 + 200 v3 CVs
python eval/run_eval.py      # regenerates eval/results.md
python -m pytest -v          # runs all 21 unit & API tests
uvicorn app.main:app --reload
```

Open **`http://127.0.0.1:8000`**. The UI starts cleanly at **`Pool (600) → Filtered (—) → Ranked (—)`**, and both neural models warm up automatically at startup *(skip with `BTS_SKIP_WARMUP=1`)*.

<details>
<summary><b>Optional: Enable live LLM brief parsing (.env)</b></summary>

Create `brief-to-shortlist/.env` *(already gitignored — never commit secrets)*:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Also supports `GROQ_API_KEY` (`llama-3.1-8b-instant`) and `ANTHROPIC_API_KEY` (`claude-3-5-haiku-latest`). Every call receives **redacted** brief text only, validates JSON against Pydantic, retries once on error, and falls back to rules automatically.

</details>

---

## 📊 Evaluation Results

Full report (including 6-decimal TF-IDF ablation and per-brief `A` vs `B` scores): **[`eval/results.md`](eval/results.md)**.

### Stage 1 — Brief Parser (Scalar Field Accuracy)

| Brief Set | Rule-Based | `gemini-3.5-flash-lite` *(redacted)* | Notes |
|---|---:|---:|---|
| **Dev (15 briefs)** | 76 / 76 (100.0%) | 75 / 76 (98.7%) *(13 LLM, 2 fallback)* | `B09`: `"SaaS"` vs `"IT / Software"` |
| **Held-out v1 *(original frozen)*** | **29 / 35 (82.9%)** | — | Before Indian CTC & title fixes |
| **Held-out v1 *(post-fix, incl. H04)*** | 35 / 35 (100.0%) | 33 / 35 (94.3%) *(4 LLM, 1 fallback)* | Fixed `₹8L to 10L`, `800000`, `"someone ..."`, `plant` |
| **Held-out v2 *(5 unseen, zero tuning)*** | **34 / 35 (97.1%)** | — | Miss: `V02` `"ceiling: 18 LPA (floor 13 LPA)"` |
| **Held-out v3 *(5 unseen, zero tuning)*** | **35 / 35 (100.0%)** | — | Uncorrelated-flags set |

### Stage 2 — Dev Ablation *(15 briefs, 600 CVs — in-sample for fused weights)*

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A *(BM25 raw, no filters)* | 0.742 | 0.681 | 0.760 | 92 / 135 |
| Baseline B *(BM25 structured + filters)* | 0.742 | 0.711 | 0.840 | 96 / 135 |
| CE only *(`exp+skills`)* | 0.570 | 0.667 | 0.587 | 90 / 135 |
| CE + must-have | 0.618 | 0.726 | 0.600 | 98 / 135 |
| CE + flag penalty *(in-sample)* | 0.834 | 0.970 | 0.813 | 131 / 135 |
| **CE + must-have + flag penalty *(in-sample)*** | **0.908** | **0.970** | **0.893** | **131 / 135** |

### Stage 2 — Held-Out v2 *(5 unseen paraphrased briefs, 200 CVs, seed `9901` — out-of-sample, frozen weights)*

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A | 0.456 | 1.000 | 0.400 | 30 / 30 |
| Baseline B | 0.381 | 1.000 | 0.280 | 30 / 30 |
| **CE only *(`exp+skills`)*** | **0.595** | 1.000 | **0.640** | 30 / 30 |
| CE + must-have | 0.595 | 1.000 | 0.640 | 30 / 30 |
| **CE + flag penalty** | **0.975** | 1.000 | **0.960** | 30 / 30 |
| **CE + must-have + flag penalty** | **0.975** | 1.000 | **0.960** | 30 / 30 |

<sub>*Small-sample caveat:* 5 briefs; all systems hit `Recall@12 = 1.000` (`30/30`), so only `NDCG@7` and `Precision@5` separate them. Treat pure CE as *ahead on a small test*, not proof of superiority at scale.</sub>

### Stage 2 — Held-Out v3 *(5 unseen briefs, 200 CVs, seed `7703` — flags uncorrelated with relevance)*

> Per brief: **6 GOOD** candidates (3 clean + **3 with soft-margin flags**) vs **6 WRONG-DOMAIN near-misses (ALL 6 clean, 0 flags)**. Shows the reranker separates domains **without relying on flags**; does **not** prove a win over keyword search (`Baseline A` also scores `1.000` because wrong-domain CVs share few keywords, and `Recall@12` is trivially `1.000` with 12 planted candidates per brief).

| System | NDCG@7 | Recall@12 | Precision@5 | Good in Top 12 |
|---|---:|---:|---:|---:|
| Baseline A | 1.000 | 1.000 | 1.000 | 30 / 30 |
| Baseline B | 0.919 | 1.000 | 0.920 | 30 / 30 |
| **CE only *(`exp+skills`)*** | **1.000** | **1.000** | **1.000** | **30 / 30** |
| CE + must-have | 1.000 | 1.000 | 1.000 | 30 / 30 |
| CE + flag penalty | 1.000 | 1.000 | 1.000 | 30 / 30 |
| CE + must-have + flag penalty | 1.000 | 1.000 | 1.000 | 30 / 30 |

### Trust & Verify-on-Call Rules *(243 evaluated dev candidates)*

| Check | Result |
|---|---:|
| **Verbatim evidence validity** | **540 / 540 (100.0%)** found verbatim in `cv_lines` |
| **Rules firing on planted flag cases** | **105 / 108 (97.2%)** recall · **105 / 105 (100.0%)** matched |

<sub>Because planted flags and the rules share definitions, read the flag check as *rule correctness on planted cases*, not real-world precision.</sub>

---

## 🖥 Recruiter UI (Stitch Option 2)

| Panel / Tab | What You Can Do |
|---|---|
| **1. Brief** | Load any of 20 sample briefs · separate **`Parse Brief`** & **`Apply & Rank`** buttons · edit criteria without losing changes · optional Gemini toggle · **Copy** client questions |
| **Pool tab** | Search by name/skill/ID · filter by City & Role · **`Import CVs`** (JSON) · click any row for **Full CV Drawer** |
| **Filtered tab** | Toggle **`Passed` · `Excluded` · `All`** · rule-by-rule `PASS` / `SOFT MARGIN` / `OVERRIDE` / `EXCLUDED` reasons · one-click **`Override & Include`** |
| **Ranked tab** | Verbatim CV quotes with highlighted terms · checkable *Verify on call* flags · status & call note saved to SQLite · **View Full CV** · **Move Up / Down / Remove** |
| **3. Approve** | Live shortlist summary · **`Approve and Export CSV`** (saves to `exports/`, writes audit log, triggers **direct browser download**) |

---

## 🔌 API Reference

<details>
<summary><b>View all 17 FastAPI routes</b></summary>

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves single-page Stitch Option 2 UI (`web/index.html`) |
| `GET` | `/tailwind.config.js` | Serves Stitch Tailwind theme tokens |
| `GET` | `/health` | Liveness, stage, `synthetic_data_only`, `llm_configured` |
| `GET` | `/api/briefs` | Lists sample briefs (`briefs.json` + `briefs_holdout.json`) |
| `POST` | `/api/parse-brief` | Redacts → parses (LLM or rules) → validates → template questions → audit |
| `POST` | `/api/search` | Filters (+ overrides) → BM25+MiniLM RRF → CrossEncoder → evidence → flags |
| `GET` | `/api/pool` | Searchable/filterable pool (`?q=&city=&role=&limit=`) |
| `GET` | `/api/candidate/{id}` | Full candidate + structured `cv_lines` |
| `POST` | `/api/filtered` | `passed` + `excluded` rows with exact rule-by-rule reasons |
| `POST` | `/api/override` | Add/remove manual filter override (SQLite + audit) |
| `POST` | `/api/import-candidates` | Import JSON CVs into SQLite + split `cv_lines` |
| `POST` | `/api/reorder` | Record recruiter reorder/remove in audit |
| `POST` | `/api/recruiter-state` | Save status, call note, checked-off flags per brief |
| `GET` | `/api/recruiter-state` | Load saved recruiter states for a brief |
| `POST` | `/api/approve` | Write CSV to `exports/`, log approval, return `download_url` |
| `GET` | `/api/exports/{filename}` | Direct browser CSV download |
| `GET` | `/api/audit?limit=20` | Recent audit log entries |

</details>

---

## ⚠️ Known Limits & Next Tests

- **Redaction (`app/redact.py`):** Redacts **emails, phones, honorific names, labelled names (`Contact:`, `Hiring Manager:`), and explicitly supplied known names**. Does **not** automatically redact unlabelled names (e.g., `"ask Priya"`) or client company names.
- **Test data:** Metrics validate pipeline mechanics on generated sets, not real placement outcomes.
- **Single-user local app:** No authentication, roles, or multi-user permissions.
- **CPU latency:** Cross-encoder rerank runs ~1.1–3.0 s/brief on CPU (`experience` + `skills`) after startup warm-up.
- **Next tests:** Build an evaluation set with **keyword-sharing negated/wrong-context near-misses** (e.g., *"no experience in distributor management"*) and larger pools (>12 passing candidates per brief) — the real place a cross-encoder should beat BM25.

---

## 📂 Repository Layout

```text
brief-to-shortlist/
├── README.md                     # This file
├── requirements.txt              # Python dependencies (incl. torch & sentence-transformers)
├── models.md                     # Model IDs & fallbacks
├── docs/screenshots/
│   ├── ranked_view.png           # 15-day notice limit — Ranked view with flag
│   └── filtered_view.png         # 15-day notice limit — Filtered view (PASS & SOFT MARGIN)
├── app/
│   ├── main.py                   # FastAPI app (UI + 17 routes + startup warm-up)
│   ├── parser.py                 # Stage 1 brief parser (LLM + regex fallback + templates)
│   ├── redact.py                 # PII redaction
│   ├── store.py                  # SQLite schema & helpers
│   ├── audit.py                  # Append-only audit log
│   ├── embeddings.py             # all-MiniLM-L6-v2 encoder & BLOB helpers (cached)
│   ├── retrieval.py              # Filters, BM25, embedding cosine, RRF fusion
│   ├── rerank.py                 # ms-marco-MiniLM-L-6-v2 (exp+skills + fusion) + fallback
│   ├── evidence.py               # Verbatim quote selector & hard trust rule
│   ├── flags.py                  # 6 verify-on-call rules
│   └── pipeline.py               # Stage 2 orchestrator
├── data/
│   ├── generate.py               # Seeded generator (600 main + 200 v2 + 200 v3 CVs)
│   ├── briefs.json               # 15 dev briefs
│   ├── briefs_holdout.json       # 5 held-out v1 briefs
│   ├── briefs_holdout_v2.json    # 5 unseen paraphrased briefs
│   ├── briefs_holdout_v3.json    # 5 unseen briefs (flags uncorrelated with relevance)
│   ├── ground_truth*.json        # Planted answers & flag labels
├── eval/
│   ├── run_eval.py               # Full ablation & evaluation runner
│   └── results.md                # Latest measured numbers
├── tests/                        # 21 pytest checks (Stage 1, Stage 2, Ops, Models)
└── web/
    ├── index.html                # 1:1 Stitch Option 2 UI wired to live APIs
    ├── tailwind.config.js        # Exact Stitch theme tokens
    ├── stitch_option2.html       # Original Stitch export reference
    └── DESIGN.md                 # Stitch design system reference
```
