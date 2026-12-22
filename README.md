# Brief-to-Shortlist Copilot (Prototype)

A working prototype of **Stages 1 & 2** from `Prototype_Blueprint_Brief_to_Shortlist.md`:

- **Stage 1 (implemented):** Paste a raw client brief → redact PII → parse into a validated JSON requirement (LLM with JSON schema + retry + rule-based fallback) → detect missing/conflicting fields → generate deterministic template questions for the client → log to SQLite audit table.
- **Stage 2 (next):** Synthetic CV pool (`candidates` + `cv_lines` with `section`), SQL pass/flag filters, BM25 + embedding hybrid retrieval (RRF), cross-encoder rerank, verbatim evidence verification, verify-on-call flags, and recruiter screen.

> **Important:** Everything in this repository uses **synthetic data only**. No real Talent Corner, client, or candidate data is used or included. No external messages are sent, and no Saarthi 360 integration exists.

## What is NOT built
- Stage 3 (learning from recruiter feedback)
- Real client messaging or email sending
- Saarthi 360 integration
- Real candidate data
- Authentication or multi-user features

## Quick start (Stage 1)

```powershell
cd brief-to-shortlist
python -m pip install -r requirements.txt
pytest -v
uvicorn app.main:app --reload
```

### Optional LLM mode
By default, `app/parser.py` runs the **rule-based fallback parser** with no API key required. To enable LLM parsing (with automatic PII redaction before calling the API, JSON schema validation, 1 retry, and automatic fallback to rules):

- Set `GROQ_API_KEY` (optional `GROQ_MODEL`, default `llama-3.1-8b-instant`), or
- Set `ANTHROPIC_API_KEY` (optional `ANTHROPIC_MODEL`, default `claude-3-5-haiku-latest`).

### API Endpoints (Stage 1)
- `GET /health` — liveness & parser mode check
- `POST /api/parse-brief` — body: `{"brief_text": "...", "use_llm": true}` → returns structured `requirement`, `questions`, `redaction`, `parser_mode`, and `warnings`
- `GET /api/audit?limit=20` — returns the latest audit log rows

## Known limits (honest disclosures)
- **Redaction scope:** `app/redact.py` redacts **emails, phone numbers, honorific names (`Mr./Ms./Dr.`), labelled names (`Contact:`, `Hiring Manager:`), and explicitly provided known names**. It does **not** automatically catch unlabelled first names (e.g., `"ask Priya about it"`) or client company names. Never claim "no names leave" on a slide—say "emails, phones, and labelled names are redacted."
- **Live LLM untested:** Retry/fallback logic is verified with a mocked caller in `tests/test_stage1.py`. No `GROQ_API_KEY` or `ANTHROPIC_API_KEY` is configured in this dev environment, so a live API accuracy comparison against rules has not been run yet.
- **Stage 1 brief parser baseline (frozen before fixes):**
  - 15 dev briefs (`data/briefs.json`): **76/76 (100.0%)** labelled scalar fields matched.
  - 5 held-out briefs (`data/briefs_holdout.json`, written in WhatsApp/email/terse styles): **29/35 (82.9%)** matched on the frozen parser before adding `₹8L to 10L`, raw INR (`800000`), and `"someone ..."` fixes.

## Repository layout
```
brief-to-shortlist/
  README.md
  requirements.txt
  models.md
  app/
    __init__.py
    redact.py         PII redaction (briefs + CVs)
    parser.py         brief parser (LLM + rule fallback + templates)
    store.py          SQLite schema & connection helpers
    audit.py          audit log read/write helpers
    main.py           FastAPI app
  data/
    briefs.json       15 synthetic dev briefs (complete, vague, conflicting)
    briefs_holdout.json 5 held-out briefs in different writing styles
  tests/
    test_stage1.py    Stage 1 pytest suite
```
