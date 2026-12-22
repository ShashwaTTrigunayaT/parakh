"""Retrieval: pass/flag SQL filters, BM25, TF-IDF/embedding cosine, and RRF fusion (Section 3.3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .parser import BriefRequirement
from .store import get_connection

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def load_pool(db_path: str | Path | None = None) -> Tuple[List[Dict[str, object]], Dict[str, List[Dict[str, object]]]]:
    """Load all candidates and their cv_lines (grouped by candidate_id) from SQLite."""
    with get_connection(db_path) as conn:
        cand_rows = conn.execute(
            """
            SELECT id, synthetic_name, city, willing_to_relocate,
                   current_ctc_lpa, expected_ctc_lpa, notice_days,
                   total_exp_years, current_title, skills_json, cv_text
            FROM candidates
            ORDER BY id
            """
        ).fetchall()
        line_rows = conn.execute(
            "SELECT candidate_id, line_no, section, text FROM cv_lines ORDER BY candidate_id, line_no"
        ).fetchall()

    candidates: List[Dict[str, object]] = []
    for r in cand_rows:
        candidates.append({
            "id": r["id"],
            "synthetic_name": r["synthetic_name"],
            "city": r["city"],
            "willing_to_relocate": bool(r["willing_to_relocate"]),
            "current_ctc_lpa": float(r["current_ctc_lpa"]),
            "expected_ctc_lpa": float(r["expected_ctc_lpa"]),
            "notice_days": int(r["notice_days"]),
            "total_exp_years": float(r["total_exp_years"]),
            "current_title": r["current_title"],
            "skills": json.loads(r["skills_json"]),
            "cv_text": r["cv_text"],
        })

    lines_by_id: Dict[str, List[Dict[str, object]]] = {}
    for lr in line_rows:
        lines_by_id.setdefault(lr["candidate_id"], []).append({
            "line_no": int(lr["line_no"]),
            "section": lr["section"],
            "text": lr["text"],
        })
    return candidates, lines_by_id


def passes_filters(candidate: Dict[str, object], req: BriefRequirement) -> bool:
    """Apply the exact pass conditions from Section 3.3 of the blueprint.

    Near-misses within soft margins survive here so Section 3.6 flags them.
    """
    # City: same city OR willing_to_relocate is true
    if req.city is not None:
        cand_city = str(candidate["city"]).strip().lower()
        if cand_city != req.city.strip().lower() and not bool(candidate["willing_to_relocate"]):
            return False

    # CTC: expected_ctc <= 1.15 * band max (candidates asking below band min also pass)
    if req.ctc_max_lpa is not None:
        if float(candidate["expected_ctc_lpa"]) > 1.15 * float(req.ctc_max_lpa):
            return False

    # Notice: notice_days <= limit + 30
    if req.notice_days_max is not None:
        if int(candidate["notice_days"]) > int(req.notice_days_max) + 30:
            return False

    # Experience: total_exp_years >= minimum - 1
    if req.experience_years_min is not None:
        if float(candidate["total_exp_years"]) < float(req.experience_years_min) - 1.0:
            return False

    return True


def apply_filters(
    candidates: Sequence[Dict[str, object]],
    req: BriefRequirement,
) -> Tuple[List[Dict[str, object]], int]:
    """Return (passing_candidates, excluded_count)."""
    passed = [c for c in candidates if passes_filters(c, req)]
    return passed, len(candidates) - len(passed)


def build_structured_query(req: BriefRequirement, raw_brief: str = "") -> str:
    parts: List[str] = []
    if req.title:
        parts.append(req.title)
    if req.industry:
        parts.append(req.industry)
    parts.extend(req.must_have)
    parts.extend(req.nice_to_have)
    if not parts and raw_brief:
        return raw_brief
    return " ".join(parts)


def rank_bm25(candidates: Sequence[Dict[str, object]], query_text: str) -> List[Tuple[str, float]]:
    if not candidates:
        return []
    docs = [tokenize(str(c["cv_text"])) for c in candidates]
    bm25 = BM25Okapi(docs)
    q_tokens = tokenize(query_text)
    scores = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(candidates))
    ranked = sorted(
        [(str(c["id"]), float(scores[i])) for i, c in enumerate(candidates)],
        key=lambda x: (-x[1], x[0]),
    )
    return ranked


def rank_dense_or_tfidf(
    candidates: Sequence[Dict[str, object]],
    query_text: str,
) -> Tuple[List[Tuple[str, float]], str]:
    """Semantic vector similarity using TF-IDF cosine (fast, offline, deterministic)."""
    if not candidates:
        return [], "tfidf_cosine"
    texts = [str(c["cv_text"]) for c in candidates]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    mat = vec.fit_transform(texts)
    q_vec = vec.transform([query_text])
    sims = (mat @ q_vec.T).toarray().ravel()
    ranked = sorted(
        [(str(c["id"]), float(sims[i])) for i, c in enumerate(candidates)],
        key=lambda x: (-x[1], x[0]),
    )
    return ranked, "tfidf_cosine"


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Tuple[str, float]]],
    k: int = 60,
    top_n: int = 50,
) -> List[Tuple[str, float]]:
    """Combine ranked lists via Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    scores: Dict[str, float] = {}
    for ranked in rankings:
        for rank_idx, (cid, _) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank_idx)
    fused = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return fused[:top_n]


def retrieve_baseline_a(
    candidates: Sequence[Dict[str, object]],
    raw_brief: str,
    top_n: int = 12,
) -> List[str]:
    """Baseline A: BM25 on raw brief text, no filters."""
    return [cid for cid, _ in rank_bm25(candidates, raw_brief)[:top_n]]


def retrieve_baseline_b(
    candidates: Sequence[Dict[str, object]],
    req: BriefRequirement,
    raw_brief: str = "",
    top_n: int = 12,
) -> Tuple[List[str], int]:
    """Baseline B: pass/flag filters + BM25 on structured query."""
    passed, excluded = apply_filters(candidates, req)
    query = build_structured_query(req, raw_brief)
    return [cid for cid, _ in rank_bm25(passed, query)[:top_n]], excluded


def retrieve_hybrid(
    candidates: Sequence[Dict[str, object]],
    req: BriefRequirement,
    raw_brief: str = "",
    top_n: int = 50,
) -> Tuple[List[Tuple[str, float]], int, str]:
    """Filters + BM25 + TF-IDF/embedding cosine fused with RRF."""
    passed, excluded = apply_filters(candidates, req)
    query = build_structured_query(req, raw_brief)
    bm25_ranked = rank_bm25(passed, query)
    vec_ranked, vec_mode = rank_dense_or_tfidf(passed, query)
    fused = reciprocal_rank_fusion([bm25_ranked, vec_ranked], k=60, top_n=top_n)
    return fused, excluded, vec_mode
