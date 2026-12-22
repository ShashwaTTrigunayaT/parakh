"""FastAPI app for Brief-to-Shortlist Copilot (Stages 1 & 2, operational features)."""

from __future__ import annotations

import csv
import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .audit import get_recent_events, log_event
from .embeddings import get_embedding_model
from .parser import BriefRequirement, ParsedBriefResult, _load_dotenv_if_present, parse_brief
from .pipeline import run_shortlist_pipeline
from .rerank import get_cross_encoder
from .retrieval import load_pool, passes_filters
from .store import get_connection, init_db

ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX = ROOT / "web" / "index.html"
WEB_TAILWIND = ROOT / "web" / "tailwind.config.js"
EXPORTS_DIR = ROOT / "exports"
BRIEFS_PATH = ROOT / "data" / "briefs.json"
HOLDOUT_PATH = ROOT / "data" / "briefs_holdout.json"


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_dotenv_if_present()
    init_db()
    # Pre-warm both local models at startup so the first user search hits steady-state latency.
    if os.environ.get("BTS_SKIP_WARMUP") != "1":
        get_embedding_model()
        get_cross_encoder()
    yield


app = FastAPI(
    title="Parakh (Synthetic Prototype)",
    version="0.3.0",
    lifespan=lifespan,
)


class ParseBriefRequest(BaseModel):
    brief_text: str = Field(..., min_length=1, max_length=10000)
    use_llm: bool = True


class SearchRequest(BaseModel):
    requirement: BriefRequirement
    raw_brief: str = ""
    top_k_final: int = Field(default=12, ge=1, le=50)
    brief_key: str = "default"


class ReorderRequest(BaseModel):
    candidate_ids: List[str]
    action_note: str = "manual_reorder"
    brief_key: str = "default"


class OverrideRequest(BaseModel):
    brief_key: str = "default"
    candidate_id: str
    include: bool = True
    reason: str = "Recruiter manual override"


class RecruiterStateRequest(BaseModel):
    brief_key: str = "default"
    candidate_id: str
    status: str = Field(default="To Call")
    call_note: str = Field(default="", max_length=1000)
    checked_flags: List[str] = Field(default_factory=list)


class ImportCandidateItem(BaseModel):
    id: Optional[str] = None
    synthetic_name: str
    current_title: str = "Candidate"
    city: str = "Mumbai"
    willing_to_relocate: bool = False
    current_ctc_lpa: float = 0.0
    expected_ctc_lpa: float = 0.0
    notice_days: int = 30
    total_exp_years: float = 3.0
    skills: List[str] = Field(default_factory=list)
    cv_text: str = ""


class ImportCandidatesRequest(BaseModel):
    candidates: List[ImportCandidateItem]


class ApprovedCandidate(BaseModel):
    rank: int
    id: str
    synthetic_name: str
    current_title: str
    city: str
    expected_ctc_lpa: float
    notice_days: int
    total_exp_years: float
    status: str = "To Call"
    call_note: str = ""
    evidence_quotes: List[str] = Field(default_factory=list)
    flags: List[str] = Field(default_factory=list)


class ApproveRequest(BaseModel):
    brief_title: Optional[str] = None
    candidates: List[ApprovedCandidate]


def _get_overrides(brief_key: str) -> Dict[str, str]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT candidate_id, reason FROM overrides WHERE brief_key = ?",
            (brief_key,),
        ).fetchall()
    return {r["candidate_id"]: r["reason"] for r in rows}


def _get_recruiter_states(brief_key: str) -> Dict[str, Dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT candidate_id, status, call_note, checked_flags_json, updated_at FROM recruiter_notes WHERE brief_key = ?",
            (brief_key,),
        ).fetchall()
    return {
        r["candidate_id"]: {
            "status": r["status"],
            "call_note": r["call_note"],
            "checked_flags": json.loads(r["checked_flags_json"]),
            "updated_at": r["updated_at"],
        }
        for r in rows
    }


def _evaluate_filter_reasons(candidate: Dict[str, object], req: BriefRequirement) -> Dict[str, Any]:
    """Return exact rule-by-rule pass / soft-margin / exclusion explanation for one candidate."""
    fail_reasons: List[str] = []
    soft_reasons: List[str] = []

    cand_city = str(candidate["city"]).strip()
    if req.city is not None and cand_city.lower() != req.city.strip().lower():
        if bool(candidate["willing_to_relocate"]):
            soft_reasons.append(f"City differs ({cand_city} → {req.city}), willing to relocate")
        else:
            fail_reasons.append(f"City {cand_city} ≠ {req.city} (relocate not stated)")

    exp_ctc = float(candidate["expected_ctc_lpa"])
    band_max = (
        max(float(req.ctc_min_lpa), float(req.ctc_max_lpa))
        if (req.ctc_max_lpa is not None and req.ctc_min_lpa is not None)
        else (float(req.ctc_max_lpa) if req.ctc_max_lpa is not None else None)
    )
    if band_max is not None:
        cap = round(1.15 * band_max, 2)
        if exp_ctc > cap:
            fail_reasons.append(f"Expected CTC {exp_ctc:.1f} > soft cap {cap:.1f} LPA (1.15×)")
        elif exp_ctc > band_max:
            soft_reasons.append(f"Expected CTC {exp_ctc:.1f} > band max {band_max:.1f} LPA (soft margin)")

    notice = int(candidate["notice_days"])
    if req.notice_days_max is not None:
        cap_n = int(req.notice_days_max) + 30
        if notice > cap_n:
            fail_reasons.append(f"Notice {notice}d > soft cap {cap_n}d (+30d margin)")
        elif notice > int(req.notice_days_max):
            soft_reasons.append(f"Notice {notice}d > limit {req.notice_days_max}d (soft margin)")

    total_exp = float(candidate["total_exp_years"])
    if req.experience_years_min is not None:
        floor_e = float(req.experience_years_min) - 1.0
        if total_exp < floor_e:
            fail_reasons.append(f"Exp {total_exp:.1f}y < soft min {floor_e:.1f}y (-1y margin)")
        elif total_exp < float(req.experience_years_min):
            soft_reasons.append(f"Exp {total_exp:.1f}y < min {req.experience_years_min:.1f}y (soft margin)")

    passed_sql = len(fail_reasons) == 0
    if passed_sql and soft_reasons:
        decision = "PASS_SOFT"
    elif passed_sql:
        decision = "PASS"
    else:
        decision = "EXCLUDED"

    return {
        "passed_sql": passed_sql,
        "decision": decision,
        "reasons": fail_reasons if fail_reasons else (soft_reasons if soft_reasons else ["Meets all brief criteria"]),
        "fail_fields": {
            "city": req.city is not None and cand_city.lower() != req.city.strip().lower() and not bool(candidate["willing_to_relocate"]),
            "ctc": band_max is not None and exp_ctc > 1.15 * band_max,
            "notice": req.notice_days_max is not None and notice > int(req.notice_days_max) + 30,
            "experience": req.experience_years_min is not None and total_exp < float(req.experience_years_min) - 1.0,
        },
    }


def _split_imported_cv_lines(cv_text: str, skills: List[str]) -> List[tuple[int, str, str]]:
    lines_out: List[tuple[int, str, str]] = []
    line_no = 0
    raw_lines = [ln.strip() for ln in cv_text.splitlines() if ln.strip()]
    if skills:
        line_no += 1
        lines_out.append((line_no, "skills", f"Key skills: {', '.join(skills)}."))
    for ln in raw_lines:
        line_no += 1
        low = ln.lower()
        if any(k in low for k in ("b.tech", "bachelor", "master", "mba", "university", "degree", "b.com", "b.sc")):
            sec = "education"
        elif low.startswith("skills") or low.startswith("key skills"):
            sec = "skills"
        elif line_no <= 2 and not any(k in low for k in ("201", "202", "present", "managed", "led", "handled")):
            sec = "summary"
        else:
            sec = "experience"
        lines_out.append((line_no, sec, ln))
    return lines_out


@app.get("/", response_class=HTMLResponse)
def index():
    if WEB_INDEX.is_file():
        return FileResponse(WEB_INDEX)
    return HTMLResponse("<h1>Parakh</h1><p>UI not built yet.</p>")


@app.get("/tailwind.config.js")
def tailwind_config():
    if WEB_TAILWIND.is_file():
        return FileResponse(WEB_TAILWIND, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="tailwind.config.js not found")


@app.get("/health")
def health() -> Dict[str, Any]:
    _load_dotenv_if_present()
    llm_configured = bool(
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
    )
    return {
        "status": "ok",
        "stage": 2,
        "synthetic_data_only": True,
        "llm_configured": llm_configured,
    }


@app.get("/api/briefs")
def api_briefs() -> Dict[str, Any]:
    items = []
    if BRIEFS_PATH.is_file():
        for b in json.loads(BRIEFS_PATH.read_text(encoding="utf-8")):
            items.append({
                "id": b["id"],
                "category": b.get("category", "dev"),
                "role_family": b.get("role_family", ""),
                "brief_text": b["brief_text"],
            })
    if HOLDOUT_PATH.is_file():
        for b in json.loads(HOLDOUT_PATH.read_text(encoding="utf-8")):
            items.append({
                "id": b["id"],
                "category": b.get("category", "holdout"),
                "role_family": b.get("role_family", ""),
                "brief_text": b["brief_text"],
            })
    return {"briefs": items}


@app.post("/api/parse-brief", response_model=ParsedBriefResult)
def api_parse_brief(req: ParseBriefRequest) -> ParsedBriefResult:
    result = parse_brief(req.brief_text, use_llm=req.use_llm)
    log_event(
        actor="system",
        action="brief_parsed",
        payload={
            "parser_mode": result.parser_mode,
            "title": result.requirement.title,
            "city": result.requirement.city,
            "missing": result.requirement.missing,
            "conflicts": result.requirement.conflicts,
            "redactions": result.redaction["total_redactions"],
        },
    )
    return result


@app.post("/api/search")
def api_search(req: SearchRequest) -> Dict[str, Any]:
    overrides = _get_overrides(req.brief_key)
    states = _get_recruiter_states(req.brief_key)
    result = run_shortlist_pipeline(
        req.requirement,
        raw_brief=req.raw_brief,
        top_k_final=req.top_k_final,
        override_ids=list(overrides.keys()),
    )
    for card in result["shortlist"]:
        st = states.get(card["id"], {"status": "To Call", "call_note": "", "checked_flags": []})
        card["recruiter_status"] = st["status"]
        card["call_note"] = st["call_note"]
        card["checked_flags"] = st["checked_flags"]

    log_event(
        actor="system",
        action="filters_applied",
        payload={
            "brief_key": req.brief_key,
            "title": req.requirement.title,
            "city": req.requirement.city,
            "pool": result["funnel"]["pool"],
            "passed_filters": result["funnel"]["passed_filters"],
            "filtered_out": result["funnel"]["filtered_out"],
            "overrides_active": len(overrides),
        },
    )
    log_event(
        actor="system",
        action="candidates_ranked",
        payload={
            "brief_key": req.brief_key,
            "ranked_count": result["funnel"]["ranked"],
            "top_ids": [c["id"] for c in result["shortlist"][:5]],
            "models": result["models"],
            "latency_seconds": result["latency_seconds"],
        },
    )
    return result


@app.post("/api/reorder")
def api_reorder(req: ReorderRequest) -> Dict[str, Any]:
    event_id = log_event(
        actor="recruiter",
        action="shortlist_reordered",
        payload={
            "brief_key": req.brief_key,
            "action_note": req.action_note,
            "candidate_ids": req.candidate_ids,
        },
    )
    return {"status": "ok", "audit_id": event_id, "candidate_ids": req.candidate_ids}


@app.post("/api/override")
def api_override(req: OverrideRequest) -> Dict[str, Any]:
    init_db()
    ts = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        if req.include:
            conn.execute(
                """
                INSERT INTO overrides (brief_key, candidate_id, reason, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(brief_key, candidate_id) DO UPDATE SET
                    reason = excluded.reason, created_at = excluded.created_at
                """,
                (req.brief_key, req.candidate_id, req.reason, ts),
            )
            action = "filter_override_added"
        else:
            conn.execute(
                "DELETE FROM overrides WHERE brief_key = ? AND candidate_id = ?",
                (req.brief_key, req.candidate_id),
            )
            action = "filter_override_removed"
        conn.commit()
    event_id = log_event(
        actor="recruiter",
        action=action,
        payload={
            "brief_key": req.brief_key,
            "candidate_id": req.candidate_id,
            "reason": req.reason if req.include else "removed",
        },
    )
    return {"status": "ok", "audit_id": event_id, "include": req.include, "candidate_id": req.candidate_id}


@app.post("/api/recruiter-state")
def api_save_recruiter_state(req: RecruiterStateRequest) -> Dict[str, Any]:
    init_db()
    ts = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO recruiter_notes (brief_key, candidate_id, status, call_note, checked_flags_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(brief_key, candidate_id) DO UPDATE SET
                status = excluded.status,
                call_note = excluded.call_note,
                checked_flags_json = excluded.checked_flags_json,
                updated_at = excluded.updated_at
            """,
            (req.brief_key, req.candidate_id, req.status, req.call_note, json.dumps(req.checked_flags), ts),
        )
        conn.commit()
    event_id = log_event(
        actor="recruiter",
        action="recruiter_note_saved",
        payload={
            "brief_key": req.brief_key,
            "candidate_id": req.candidate_id,
            "status": req.status,
            "checked_flags": req.checked_flags,
        },
    )
    return {"status": "ok", "audit_id": event_id, "updated_at": ts}


@app.get("/api/recruiter-state")
def api_get_recruiter_state(brief_key: str = Query(default="default")) -> Dict[str, Any]:
    return {"brief_key": brief_key, "states": _get_recruiter_states(brief_key)}


@app.post("/api/approve")
def api_approve(req: ApproveRequest) -> Dict[str, Any]:
    if not req.candidates:
        raise HTTPException(status_code=400, detail="Cannot approve an empty shortlist.")
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = EXPORTS_DIR / f"shortlist_{ts}.csv"
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "id", "synthetic_name", "current_title", "city",
            "expected_ctc_lpa", "notice_days", "total_exp_years",
            "status", "call_note", "evidence_quotes", "flags",
        ])
        for c in req.candidates:
            writer.writerow([
                c.rank, c.id, c.synthetic_name, c.current_title, c.city,
                c.expected_ctc_lpa, c.notice_days, c.total_exp_years,
                c.status, c.call_note,
                " | ".join(c.evidence_quotes),
                " | ".join(c.flags),
            ])

    event_id = log_event(
        actor="recruiter",
        action="shortlist_approved_exported",
        payload={
            "brief_title": req.brief_title,
            "count": len(req.candidates),
            "candidate_ids": [c.id for c in req.candidates],
            "csv_file": str(out_file.name),
            "sent_externally": False,
        },
    )
    return {
        "status": "approved_and_exported",
        "csv_file": out_file.name,
        "download_url": f"/api/exports/{out_file.name}",
        "count": len(req.candidates),
        "audit_id": event_id,
        "sent_externally": False,
    }


@app.get("/api/exports/{filename}")
def api_download_export(filename: str):
    if not re.fullmatch(r"shortlist_[A-Za-z0-9_]+\.csv", filename):
        raise HTTPException(status_code=400, detail="Invalid export filename.")
    target = (EXPORTS_DIR / filename).resolve()
    if not target.is_file() or target.parent != EXPORTS_DIR.resolve():
        raise HTTPException(status_code=404, detail="Export file not found.")
    return FileResponse(target, media_type="text/csv", filename=filename)


@app.get("/api/audit")
def api_audit(limit: int = Query(default=20, ge=1, le=200)) -> Dict[str, List[Dict[str, Any]]]:
    return {"events": get_recent_events(limit=limit)}


@app.get("/api/candidate/{candidate_id}")
def api_candidate_detail(candidate_id: str) -> Dict[str, Any]:
    candidates, lines_by_id = load_pool()
    for c in candidates:
        if c["id"] == candidate_id:
            return {
                **c,
                "cv_lines": lines_by_id.get(candidate_id, []),
            }
    raise HTTPException(status_code=404, detail="Candidate not found.")


@app.get("/api/pool")
def api_pool(
    q: str = Query(default=""),
    city: str = Query(default=""),
    role: str = Query(default=""),
    limit: int = Query(default=600, ge=1, le=2000),
) -> Dict[str, Any]:
    candidates, _ = load_pool()
    cities = sorted({str(c["city"]) for c in candidates})
    roles = sorted({str(c["current_title"]) for c in candidates})

    ql = q.strip().lower()
    city_l = city.strip().lower()
    role_l = role.strip().lower()

    matched = []
    for c in candidates:
        if city_l and str(c["city"]).strip().lower() != city_l:
            continue
        if role_l and str(c["current_title"]).strip().lower() != role_l:
            continue
        if ql:
            hay = " ".join([
                str(c["id"]),
                str(c["synthetic_name"]),
                str(c["current_title"]),
                str(c["city"]),
                " ".join(str(s) for s in c["skills"]),
            ]).lower()
            if ql not in hay:
                continue
        matched.append({
            "id": c["id"],
            "synthetic_name": c["synthetic_name"],
            "current_title": c["current_title"],
            "city": c["city"],
            "willing_to_relocate": bool(c["willing_to_relocate"]),
            "expected_ctc_lpa": c["expected_ctc_lpa"],
            "notice_days": c["notice_days"],
            "total_exp_years": c["total_exp_years"],
            "skills": c["skills"],
        })

    return {
        "total": len(candidates),
        "matched_count": len(matched),
        "cities": cities,
        "roles": roles,
        "candidates": matched[:limit],
    }


@app.post("/api/import-candidates")
def api_import_candidates(req: ImportCandidatesRequest) -> Dict[str, Any]:
    if not req.candidates:
        raise HTTPException(status_code=400, detail="No candidates provided.")
    init_db()
    inserted_ids: List[str] = []
    ts_tag = datetime.now(timezone.utc).strftime("%H%M%S")
    with get_connection() as conn:
        existing_count = conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        for idx, item in enumerate(req.candidates, start=1):
            cid = item.id.strip() if item.id else f"IMP-{ts_tag}-{existing_count + idx:04d}"
            name = item.synthetic_name.strip()
            cv_lines = _split_imported_cv_lines(item.cv_text or f"{item.current_title} in {item.city}.", item.skills)
            cv_text = "\n".join(txt for _, _, txt in cv_lines)
            conn.execute(
                """
                INSERT OR REPLACE INTO candidates (
                    id, synthetic_name, city, willing_to_relocate,
                    current_ctc_lpa, expected_ctc_lpa, notice_days,
                    total_exp_years, current_title, skills_json, cv_text, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    cid, name, item.city.strip(), int(item.willing_to_relocate),
                    float(item.current_ctc_lpa), float(item.expected_ctc_lpa), int(item.notice_days),
                    float(item.total_exp_years), item.current_title.strip(),
                    json.dumps(item.skills), cv_text,
                ),
            )
            conn.execute("DELETE FROM cv_lines WHERE candidate_id = ?", (cid,))
            conn.executemany(
                "INSERT INTO cv_lines (candidate_id, line_no, section, text) VALUES (?, ?, ?, ?)",
                [(cid, ln_no, sec, txt) for ln_no, sec, txt in cv_lines],
            )
            inserted_ids.append(cid)
        conn.commit()

    event_id = log_event(
        actor="recruiter",
        action="candidates_imported",
        payload={"count": len(inserted_ids), "ids": inserted_ids[:10]},
    )
    return {"status": "ok", "imported_count": len(inserted_ids), "ids": inserted_ids, "audit_id": event_id}


@app.post("/api/filtered")
def api_filtered(req: SearchRequest) -> Dict[str, Any]:
    candidates, _ = load_pool()
    overrides = _get_overrides(req.brief_key)

    passed_rows = []
    excluded_rows = []
    excluded_reasons = {"city": 0, "ctc": 0, "notice": 0, "experience": 0}

    for c in candidates:
        ev = _evaluate_filter_reasons(c, req.requirement)
        cid = str(c["id"])
        is_override = cid in overrides
        row = {
            "id": cid,
            "synthetic_name": c["synthetic_name"],
            "current_title": c["current_title"],
            "city": c["city"],
            "willing_to_relocate": bool(c["willing_to_relocate"]),
            "expected_ctc_lpa": c["expected_ctc_lpa"],
            "notice_days": c["notice_days"],
            "total_exp_years": c["total_exp_years"],
            "decision": "OVERRIDE" if (is_override and not ev["passed_sql"]) else ev["decision"],
            "reasons": ([f"Overridden by recruiter: {overrides[cid]}"] + ev["reasons"]) if is_override and not ev["passed_sql"] else ev["reasons"],
            "override_included": is_override,
        }
        if ev["passed_sql"] or is_override:
            passed_rows.append(row)
        else:
            excluded_rows.append(row)
            for key, failed in ev["fail_fields"].items():
                if failed:
                    excluded_reasons[key] += 1

    return {
        "pool": len(candidates),
        "passed_count": len(passed_rows),
        "excluded_count": len(excluded_rows),
        "overrides_count": len(overrides),
        "excluded_reasons": excluded_reasons,
        "passed": passed_rows,
        "excluded": excluded_rows,
        "candidates": passed_rows,
    }
