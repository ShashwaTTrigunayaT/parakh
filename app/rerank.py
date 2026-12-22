"""Rerank top-50 candidates down to top-12 (Section 3.4).

Primary target in blueprint: cross-encoder/ms-marco-MiniLM-L-6-v2.
Deterministic CPU fallback when sentence-transformers/torch is not installed:
scores exact title match, must-have coverage in `experience` lines vs `skills`-only,
nice-to-have bonus, clean-flag preference, and RRF prior.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from .flags import compute_flags
from .parser import BriefRequirement

try:
    from sentence_transformers import CrossEncoder  # type: ignore
    _HAS_CROSS_ENCODER = True
except Exception:
    CrossEncoder = None
    _HAS_CROSS_ENCODER = False


def _term_in(term: str, text: str) -> bool:
    tl = term.strip().lower()
    if not tl:
        return False
    low = text.lower()
    return bool(re.search(rf"\b{re.escape(tl)}\b", low)) or (len(tl) >= 3 and tl in low)


def rerank_candidates(
    fused_top: Sequence[Tuple[str, float]],
    candidates_by_id: Dict[str, Dict[str, object]],
    lines_by_id: Dict[str, List[Dict[str, object]]],
    req: BriefRequirement,
    raw_brief: str = "",
    top_k: int = 12,
) -> Tuple[List[Tuple[str, float]], str]:
    """Rerank top candidates and return ([(cid, score), ...], reranker_mode)."""
    if not fused_top:
        return [], "none"

    if _HAS_CROSS_ENCODER:
        try:
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [
                (raw_brief or (req.title or ""), str(candidates_by_id[cid]["cv_text"]))
                for cid, _ in fused_top
                if cid in candidates_by_id
            ]
            scores = model.predict(pairs)
            scored = [
                (cid, float(scores[idx]))
                for idx, (cid, _) in enumerate(fused_top)
                if cid in candidates_by_id
            ]
            scored.sort(key=lambda x: (-x[1], x[0]))
            return scored[:top_k], "cross_encoder_ms_marco"
        except Exception:
            pass

    # Deterministic structured reranker (fallback when CrossEncoder unavailable).
    scored_fallback: List[Tuple[str, float]] = []
    for cid, rrf_score in fused_top:
        cand = candidates_by_id.get(cid)
        if cand is None:
            continue
        lines = lines_by_id.get(cid, [])
        exp_text = " \n ".join(str(l["text"]) for l in lines if l["section"] == "experience")
        skills_text = " \n ".join(str(l["text"]) for l in lines if l["section"] == "skills")
        cand_title = str(cand.get("current_title", "")).lower()

        # 1. Exact/partial title alignment
        title_score = 0.0
        if req.title:
            req_t = req.title.lower()
            if cand_title == req_t:
                title_score = 3.0
            elif req_t in cand_title or cand_title in req_t:
                title_score = 1.8

        # 2. Must-have coverage (strongly rewards skills backed by experience lines!)
        must_exp_hits = 0
        must_skill_only_hits = 0
        for m in req.must_have:
            if _term_in(m, exp_text):
                must_exp_hits += 1
            elif _term_in(m, skills_text):
                must_skill_only_hits += 1

        # 3. Nice-to-have bonus
        nice_hits = sum(1 for n in req.nice_to_have if _term_in(n, exp_text) or _term_in(n, skills_text))

        # 4. Flag penalty (clean candidates rank ahead of flagged near-misses)
        flags = compute_flags(cand, lines, req)
        flag_penalty = len(flags) * 2.2

        total = (
            rrf_score * 50.0
            + title_score
            + must_exp_hits * 4.5
            + must_skill_only_hits * 0.8
            + nice_hits * 1.0
            - flag_penalty
        )
        scored_fallback.append((cid, round(total, 4)))

    scored_fallback.sort(key=lambda x: (-x[1], x[0]))
    return scored_fallback[:top_k], "deterministic_structured_fallback"
