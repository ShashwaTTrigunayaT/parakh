"""FastAPI app for Brief-to-Shortlist Copilot (Stages 1 & 2)."""

from __future__ import annotations

import csv
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .audit import get_recent_events, log_event
from .parser import BriefRequirement, ParsedBriefResult, _load_dotenv_if_present, parse_brief
from .pipeline import run_shortlist_pipeline
from .retrieval import load_pool, passes_filters
from .store import init_db

ROOT = Path(__file__).resolve().parent.parent
WEB_INDEX = ROOT / "web" / "index.html"
WEB_TAILWIND = ROOT / "web" / "tailwind.config.js"
EXPORTS_DIR = ROOT / "exports"


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_dotenv_if_present()
    init_db()
    yield


app = FastAPI(
    title="Brief-to-Shortlist Copilot (Synthetic Prototype)",
    version="0.2.0",
    lifespan=lifespan,
)


class ParseBriefRequest(BaseModel):
    brief_text: str = Field(..., min_length=1, max_length=10000)
    use_llm: bool = True


class SearchRequest(BaseModel):
    requirement: BriefRequirement
    raw_brief: str = ""
    top_k_final: int = Field(default=12, ge=1, le=50)


class ReorderRequest(BaseModel):
    candidate_ids: List[str]
    action_note: str = "manual_reorder"


class ApprovedCandidate(BaseModel):
    rank: int
    id: str
    synthetic_name: str
    current_title: str
    city: str
    expected_ctc_lpa: float
    notice_days: int
    total_exp_years: float
    evidence_quotes: List[str] = Field(default_factory=list)
    flags: List[str] = Field(default_factory=list)


class ApproveRequest(BaseModel):
    brief_title: Optional[str] = None
    candidates: List[ApprovedCandidate]


@app.get("/", response_class=HTMLResponse)
def index():
    if WEB_INDEX.is_file():
        return FileResponse(WEB_INDEX)
    return HTMLResponse("<h1>Brief-to-Shortlist Copilot</h1><p>UI not built yet.</p>")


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
    result = run_shortlist_pipeline(
        req.requirement,
        raw_brief=req.raw_brief,
        top_k_final=req.top_k_final,
    )
    log_event(
        actor="system",
        action="filters_applied",
        payload={
            "title": req.requirement.title,
            "city": req.requirement.city,
            "pool": result["funnel"]["pool"],
            "passed_filters": result["funnel"]["passed_filters"],
            "filtered_out": result["funnel"]["filtered_out"],
        },
    )
    log_event(
        actor="system",
        action="candidates_ranked",
        payload={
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
            "action_note": req.action_note,
            "candidate_ids": req.candidate_ids,
        },
    )
    return {"status": "ok", "audit_id": event_id, "candidate_ids": req.candidate_ids}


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
            "evidence_quotes", "flags",
        ])
        for c in req.candidates:
            writer.writerow([
                c.rank, c.id, c.synthetic_name, c.current_title, c.city,
                c.expected_ctc_lpa, c.notice_days, c.total_exp_years,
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
        "count": len(req.candidates),
        "audit_id": event_id,
        "sent_externally": False,
    }


@app.get("/api/audit")
def api_audit(limit: int = Query(default=20, ge=1, le=200)) -> Dict[str, List[Dict[str, Any]]]:
    return {"events": get_recent_events(limit=limit)}


@app.get("/api/pool")
def api_pool(limit: int = Query(default=600, ge=1, le=600)) -> Dict[str, Any]:
    candidates, _ = load_pool()
    slim = [
        {
            "id": c["id"],
            "synthetic_name": c["synthetic_name"],
            "current_title": c["current_title"],
            "city": c["city"],
            "willing_to_relocate": bool(c["willing_to_relocate"]),
            "expected_ctc_lpa": c["expected_ctc_lpa"],
            "notice_days": c["notice_days"],
            "total_exp_years": c["total_exp_years"],
            "skills": c["skills"],
        }
        for c in candidates[:limit]
    ]
    return {"total": len(candidates), "candidates": slim}


@app.post("/api/filtered")
def api_filtered(req: SearchRequest) -> Dict[str, Any]:
    candidates, _ = load_pool()
    passed = []
    excluded_reasons = {"city": 0, "ctc": 0, "notice": 0, "experience": 0}
    for c in candidates:
        if passes_filters(c, req.requirement):
            passed.append({
                "id": c["id"],
                "synthetic_name": c["synthetic_name"],
                "current_title": c["current_title"],
                "city": c["city"],
                "willing_to_relocate": bool(c["willing_to_relocate"]),
                "expected_ctc_lpa": c["expected_ctc_lpa"],
                "notice_days": c["notice_days"],
                "total_exp_years": c["total_exp_years"],
            })
        else:
            if req.requirement.city is not None:
                if str(c["city"]).strip().lower() != req.requirement.city.strip().lower() and not bool(c["willing_to_relocate"]):
                    excluded_reasons["city"] += 1
            if req.requirement.ctc_max_lpa is not None and float(c["expected_ctc_lpa"]) > 1.15 * float(req.requirement.ctc_max_lpa):
                excluded_reasons["ctc"] += 1
            if req.requirement.notice_days_max is not None and int(c["notice_days"]) > int(req.requirement.notice_days_max) + 30:
                excluded_reasons["notice"] += 1
            if req.requirement.experience_years_min is not None and float(c["total_exp_years"]) < float(req.requirement.experience_years_min) - 1.0:
                excluded_reasons["experience"] += 1
    return {
        "pool": len(candidates),
        "passed_count": len(passed),
        "excluded_count": len(candidates) - len(passed),
        "excluded_reasons": excluded_reasons,
        "candidates": passed,
    }
