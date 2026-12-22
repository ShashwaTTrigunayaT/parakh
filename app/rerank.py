"""Rerank top-50 candidates down to top-12 (Section 3.4).

Primary reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 fed `experience` + `skills`
lines (avoids filler/education noise and 512-token truncation), cached once per process.
Score fusion combines the z-normalized cross-encoder score with experience-backed
must-have coverage and a soft-margin/flag penalty:
    score = w_ce * z(ce_score) + w_must * must_exp_frac - w_flag * flag_count
Default weights (1.0, 1.0, 0.5) were fit on the 15 dev briefs and validated once on
unseen holdout_v2 without tuning. Deterministic fallback stays available if unavailable.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .flags import compute_flags
from .parser import BriefRequirement

logger = logging.getLogger(__name__)

CROSS_ENCODER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_W_CE = 1.0
DEFAULT_W_MUST = 1.0
DEFAULT_W_FLAG = 0.5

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


def _exp_and_skills_text(lines: Sequence[Dict[str, object]], fallback_cv_text: str) -> str:
    kept = [str(l["text"]) for l in lines if l.get("section") in ("experience", "skills")]
    return "\n".join(kept) if kept else fallback_cv_text


def rerank_candidates(
    fused_top: Sequence[Tuple[str, float]],
    candidates_by_id: Dict[str, Dict[str, object]],
    lines_by_id: Dict[str, List[Dict[str, object]]],
    req: BriefRequirement,
    raw_brief: str = "",
    top_k: int = 12,
    force_fallback: bool = False,
    w_ce: float = DEFAULT_W_CE,
    w_must: float = DEFAULT_W_MUST,
    w_flag: float = DEFAULT_W_FLAG,
    use_exp_skills_only: bool = True,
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
                docs = [
                    _exp_and_skills_text(lines_by_id.get(cid, []), str(candidates_by_id[cid]["cv_text"]))
                    if use_exp_skills_only
                    else str(candidates_by_id[cid]["cv_text"])
                    for cid in valid_ids
                ]
                pairs = [(query_text, doc) for doc in docs]
                raw_scores = np.asarray(model.predict(pairs, show_progress_bar=False), dtype=np.float32)
                std = float(raw_scores.std())
                z_scores = (raw_scores - float(raw_scores.mean())) / (std if std > 1e-6 else 1.0)

                scored: List[Tuple[str, float]] = []
                for i, cid in enumerate(valid_ids):
                    cand = candidates_by_id[cid]
                    lines = lines_by_id.get(cid, [])
                    exp_text = " \n ".join(str(l["text"]) for l in lines if l.get("section") == "experience")
                    must_frac = (
                        sum(1 for m in req.must_have if _term_in(m, exp_text)) / len(req.must_have)
                        if req.must_have
                        else 0.0
                    )
                    flag_count = len(compute_flags(cand, lines, req))
                    total = w_ce * float(z_scores[i]) + w_must * must_frac - w_flag * flag_count
                    scored.append((cid, round(total, 4)))

                scored.sort(key=lambda x: (-x[1], x[0]))
                mode = (
                    "cross_encoder_ms_marco_fused"
                    if (w_must > 0 or w_flag > 0)
                    else "cross_encoder_ms_marco"
                )
                logger.info("Reranked %d -> %d via %s (exp_skills_only=%s)", len(valid_ids), min(top_k, len(scored)), mode, use_exp_skills_only)
                return scored[:top_k], mode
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
