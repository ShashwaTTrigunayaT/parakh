"""FastAPI app for Brief-to-Shortlist Copilot (Stage 1 endpoints)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from .audit import get_recent_events, log_event
from .parser import ParsedBriefResult, parse_brief
from .store import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Brief-to-Shortlist Copilot (Synthetic Prototype)",
    version="0.1.0",
    lifespan=lifespan,
)


class ParseBriefRequest(BaseModel):
    brief_text: str = Field(..., min_length=1, max_length=10000)
    use_llm: bool = True


@app.get("/health")
def health() -> Dict[str, Any]:
    llm_configured = bool(os.environ.get("GROQ_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))
    return {
        "status": "ok",
        "stage": 1,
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


@app.get("/api/audit")
def api_audit(limit: int = Query(default=20, ge=1, le=200)) -> Dict[str, List[Dict[str, Any]]]:
    return {"events": get_recent_events(limit=limit)}
