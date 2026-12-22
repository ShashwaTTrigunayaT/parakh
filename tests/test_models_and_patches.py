"""Tests for inverted-CTC fix, embedding retrieval, cross-encoder rerank, and fallbacks."""

from __future__ import annotations

import numpy as np

from app.embeddings import vec_to_blob
from app.flags import compute_flags
from app.parser import BriefRequirement, parse_brief_rules
from app.pipeline import run_shortlist_pipeline
from app.rerank import get_cross_encoder, rerank_candidates
from app.retrieval import passes_filters, reciprocal_rank_fusion, retrieve_hybrid


def test_inverted_ctc_band_does_not_drop_valid_or_false_flag():
    # Brief B06 style: inverted CTC 12-8 LPA
    req = parse_brief_rules("Talent Acquisition Specialist in Hyderabad. 4+ years. CTC 12-8 LPA. Notice 60 days.")
    assert "ctc_range_inverted" in req.conflicts
    good_cand = {
        "city": "Hyderabad",
        "willing_to_relocate": False,
        "expected_ctc_lpa": 10.5,
        "notice_days": 30,
        "total_exp_years": 5.0,
        "current_title": "Talent Acquisition Specialist",
    }
    good_lines = [
        {"line_no": 1, "section": "skills", "text": "Key skills: talent acquisition, HRIS."},
        {"line_no": 2, "section": "experience", "text": "Talent Acquisition Specialist (Jan 2022 - Present): Led talent acquisition and HRIS."},
    ]
    assert passes_filters(good_cand, req) is True
    flag_types = {f["type"] for f in compute_flags(good_cand, good_lines, req)}
    assert "CTC out of band" not in flag_types

    # Candidate genuinely above max(12, 8) = 12.0 STILL gets flagged
    over_cand = {**good_cand, "expected_ctc_lpa": 13.0}
    assert "CTC out of band" in {f["type"] for f in compute_flags(over_cand, good_lines, req)}


def test_rrf_and_retrieval_fallback_paths():
    req = BriefRequirement(title="Sales Manager", city="Pune", must_have=["distributor management"])
    fake_vec = vec_to_blob(np.ones(4, dtype=np.float32) / 2.0)
    cands = [
        {
            "id": "C1", "synthetic_name": "A", "city": "Pune", "willing_to_relocate": False,
            "current_ctc_lpa": 8.0, "expected_ctc_lpa": 9.0, "notice_days": 30,
            "total_exp_years": 6.0, "current_title": "Sales Manager",
            "skills": ["distributor management"],
            "cv_text": "Sales Manager Pune distributor management FMCG",
            "embedding": fake_vec,
        },
        {
            "id": "C2", "synthetic_name": "B", "city": "Pune", "willing_to_relocate": False,
            "current_ctc_lpa": 8.0, "expected_ctc_lpa": 9.0, "notice_days": 30,
            "total_exp_years": 6.0, "current_title": "Accountant",
            "skills": ["gst"],
            "cv_text": "Accountant Pune GST TDS Tally",
            "embedding": fake_vec,
        },
    ]
    fused, excl, mode = retrieve_hybrid(cands, req, raw_brief="Sales Manager Pune", force_tfidf_fallback=True)
    assert excl == 0
    assert mode == "bm25+tfidf_cosine"
    assert fused[0][0] == "C1"

    r_out = reciprocal_rank_fusion([[("C1", 1.0), ("C2", 0.5)], [("C2", 1.0), ("C1", 0.5)]], k=60, top_n=2)
    assert len(r_out) == 2


def test_rerank_fallback_and_cross_encoder_when_installed():
    req = BriefRequirement(title="Sales Manager", city="Pune", must_have=["distributor management"])
    cands_by_id = {
        "C1": {
            "id": "C1", "city": "Pune", "willing_to_relocate": False,
            "expected_ctc_lpa": 9.0, "notice_days": 30, "total_exp_years": 6.0,
            "current_title": "Sales Manager",
            "cv_text": "Sales Manager in Pune leading distributor management for FMCG.",
        },
        "C2": {
            "id": "C2", "city": "Pune", "willing_to_relocate": False,
            "expected_ctc_lpa": 9.0, "notice_days": 30, "total_exp_years": 6.0,
            "current_title": "Accountant",
            "cv_text": "Accountant handling GST filing and bank reconciliation.",
        },
    }
    lines_by_id = {
        "C1": [{"line_no": 1, "section": "experience", "text": "Sales Manager leading distributor management."}],
        "C2": [{"line_no": 1, "section": "experience", "text": "Accountant handling GST filing."}],
    }
    fused = [("C1", 0.03), ("C2", 0.02)]

    # Always verify fallback path works cleanly
    fb_out, fb_mode = rerank_candidates(fused, cands_by_id, lines_by_id, req, force_fallback=True)
    assert fb_mode == "deterministic_structured_fallback"
    assert fb_out[0][0] == "C1"

    # If CrossEncoder is installed & cached, verify both pure and fused neural paths
    if get_cross_encoder() is not None:
        ce_pure, ce_pure_mode = rerank_candidates(
            fused, cands_by_id, lines_by_id, req,
            raw_brief="Sales Manager distributor management Pune", top_k=2,
            w_must=0.0, w_flag=0.0,
        )
        assert ce_pure_mode == "cross_encoder_ms_marco"
        assert ce_pure[0][0] == "C1"

        ce_fused, ce_fused_mode = rerank_candidates(
            fused, cands_by_id, lines_by_id, req,
            raw_brief="Sales Manager distributor management Pune", top_k=2,
        )
        assert ce_fused_mode == "cross_encoder_ms_marco_fused"
        assert ce_fused[0][0] == "C1"
