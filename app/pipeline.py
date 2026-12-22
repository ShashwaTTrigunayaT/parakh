"""End-to-end Stage 2 ranking pipeline (Section 2 & 3.3–3.6)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from .evidence import select_evidence_lines
from .flags import compute_flags
from .parser import BriefRequirement
from .rerank import rerank_candidates
from .retrieval import build_structured_query, load_pool, rank_bm25, rank_dense_or_tfidf, reciprocal_rank_fusion, retrieve_hybrid


def run_shortlist_pipeline(
    req: BriefRequirement,
    raw_brief: str = "",
    db_path: str | Path | None = None,
    top_k_retrieve: int = 50,
    top_k_final: int = 12,
    candidates_cache: Optional[List[Dict[str, object]]] = None,
    lines_cache: Optional[Dict[str, List[Dict[str, object]]]] = None,
    override_ids: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Run filters -> BM25+vector RRF -> rerank -> verbatim evidence -> flags."""
    t0 = time.perf_counter()

    if candidates_cache is not None and lines_cache is not None:
        candidates = candidates_cache
        lines_by_id = lines_cache
    else:
        candidates, lines_by_id = load_pool(db_path)

    candidates_by_id = {str(c["id"]): c for c in candidates}
    pool_size = len(candidates)

    override_set = set(override_ids or [])
    if override_set:
        from .retrieval import passes_filters
        passed = [c for c in candidates if passes_filters(c, req) or str(c["id"]) in override_set]
        excluded_count = pool_size - len(passed)
        query = build_structured_query(req, raw_brief)
        bm25_ranked = rank_bm25(passed, query)
        vec_ranked, vec_mode = rank_dense_or_tfidf(passed, query)
        fused_top = reciprocal_rank_fusion([bm25_ranked, vec_ranked], k=60, top_n=top_k_retrieve)
    else:
        fused_top, excluded_count, vec_mode = retrieve_hybrid(
            candidates,
            req,
            raw_brief=raw_brief,
            top_n=top_k_retrieve,
        )
    filtered_in = pool_size - excluded_count

    reranked, reranker_mode = rerank_candidates(
        fused_top,
        candidates_by_id,
        lines_by_id,
        req,
        raw_brief=raw_brief,
        top_k=top_k_final,
    )

    shortlist: List[Dict[str, object]] = []
    for rank_idx, (cid, score) in enumerate(reranked, start=1):
        cand = candidates_by_id[cid]
        cv_lines = lines_by_id.get(cid, [])
        evidence = select_evidence_lines(
            cv_lines,
            must_have=req.must_have,
            nice_to_have=req.nice_to_have,
            title=req.title,
            max_lines=3,
        )
        flags = compute_flags(cand, cv_lines, req)
        shortlist.append({
            "rank": rank_idx,
            "id": cid,
            "synthetic_name": cand["synthetic_name"],
            "current_title": cand["current_title"],
            "city": cand["city"],
            "willing_to_relocate": bool(cand["willing_to_relocate"]),
            "current_ctc_lpa": cand["current_ctc_lpa"],
            "expected_ctc_lpa": cand["expected_ctc_lpa"],
            "notice_days": cand["notice_days"],
            "total_exp_years": cand["total_exp_years"],
            "score": round(float(score), 4),
            "override_included": cid in override_set,
            "evidence": evidence,
            "flags": flags,
        })

    latency_s = time.perf_counter() - t0
    return {
        "funnel": {
            "pool": pool_size,
            "filtered_out": excluded_count,
            "passed_filters": filtered_in,
            "retrieved_top": len(fused_top),
            "ranked": len(shortlist),
        },
        "models": {
            "vector_retrieval": vec_mode,
            "reranker": reranker_mode,
        },
        "latency_seconds": round(latency_s, 4),
        "shortlist": shortlist,
    }
