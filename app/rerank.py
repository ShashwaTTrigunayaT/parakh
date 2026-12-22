"""Rerank top-50 candidates down to top-12 (Section 3.4).

Primary reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 (cached once per process).
Fallback when sentence-transformers/torch is unavailable or forced: deterministic
structured reranker scoring title match, experience-backed must-haves, nice-to-haves,
and flag count. Always returns (ranked_pairs, reranker_name) so the caller logs it.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Sequence, Tuple

from .flags import compute_flags
from .parser import BriefRequirement

logger = logging.getLogger(__name__)

CROSS_ENCODER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_CROSS_ENCODER_INSTANCE = None
_CROSS_ENCODER_LOAD_FAILED = False


def get_cross_encoder():
    """Load and cache CrossEncoder once per process. Returns None if unavailable."""
    global _CROSS_ENCODER_INSTANCE, _CROSS_ENCODER_LOAD_FAILED
    if _CROSS_ENCODER_INSTANCE is not None:
        return _CROSS_ENCODER_INSTANCE
    if _CROSS_ENCODER_LOAD_FAILED:
        return None
    try:
        from sentence_transformers import CrossEncoder  # type: ignore

        _CROSS_ENCODER_INSTANCE = CrossEncoder(CROSS_ENCODER_MODEL_ID)
        logger.info("Loaded cross-encoder model: %s", CROSS_ENCODER_MODEL_ID)
        return _CROSS_ENCODER_INSTANCE
    except Exception as exc:
        _CROSS_ENCODER_LOAD_FAILED = True
        logger.warning("Cross-encoder unavailable (%s); using deterministic fallback.", exc)
        return None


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
    force_fallback: bool = False,
) -> Tuple[List[Tuple[str, float]], str]:
    """Rerank top-50 candidates and return ([(cid, score), ...], reranker_mode)."""
    if not fused_top:
        return [], "none"

    if not force_fallback:
        model = get_cross_encoder()
        if model is not None:
            try:
                query_text = raw_brief.strip() or " ".join(
                    p for p in ([req.title, req.industry] + list(req.must_have) + list(req.nice_to_have)) if p
                )
                valid_ids = [cid for cid, _ in fused_top if cid in candidates_by_id]
                pairs = [(query_text, str(candidates_by_id[cid]["cv_text"])) for cid in valid_ids]
                scores = model.predict(pairs, show_progress_bar=False)
                scored = [(valid_ids[i], float(scores[i])) for i in range(len(valid_ids))]
                scored.sort(key=lambda x: (-x[1], x[0]))
                logger.info("Reranked %d -> %d via %s", len(valid_ids), min(top_k, len(scored)), CROSS_ENCODER_MODEL_ID)
                return scored[:top_k], "cross_encoder_ms_marco"
            except Exception as exc:
                logger.warning("Cross-encoder prediction failed (%s); falling back.", exc)

    scored_fallback: List[Tuple[str, float]] = []
    for cid, rrf_score in fused_top:
        cand = candidates_by_id.get(cid)
        if cand is None:
            continue
        lines = lines_by_id.get(cid, [])
        exp_text = " \n ".join(str(l["text"]) for l in lines if l["section"] == "experience")
        skills_text = " \n ".join(str(l["text"]) for l in lines if l["section"] == "skills")
        cand_title = str(cand.get("current_title", "")).lower()

        title_score = 0.0
        if req.title:
            req_t = req.title.lower()
            if cand_title == req_t:
                title_score = 3.0
            elif req_t in cand_title or cand_title in req_t:
                title_score = 1.8

        must_exp_hits = 0
        must_skill_only_hits = 0
        for m in req.must_have:
            if _term_in(m, exp_text):
                must_exp_hits += 1
            elif _term_in(m, skills_text):
                must_skill_only_hits += 1

        nice_hits = sum(1 for n in req.nice_to_have if _term_in(n, exp_text) or _term_in(n, skills_text))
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
    logger.info("Reranked %d -> %d via deterministic_structured_fallback", len(scored_fallback), min(top_k, len(scored_fallback)))
    return scored_fallback[:top_k], "deterministic_structured_fallback"
