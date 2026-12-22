"""Pytest suite covering all Stage 2 requirements (Sections 3.3–3.8 & Section 6)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.evidence import filter_verified_evidence, is_verbatim_in_cv_lines, select_evidence_lines
from app.flags import compute_flags
from app.parser import BriefRequirement, parse_brief_rules
from app.pipeline import run_shortlist_pipeline
from app.retrieval import passes_filters
from data.generate import generate_dataset


# ---------------------------------------------------------------------------
# Filter tests (pass conditions & soft margins)
# ---------------------------------------------------------------------------


def test_filters_pass_soft_margin_and_exclude_outside():
    req = BriefRequirement(
        title="Sales Manager",
        city="Pune",
        experience_years_min=5,
        ctc_min_lpa=8,
        ctc_max_lpa=10,
        notice_days_max=60,
    )
    clean = {"city": "Pune", "willing_to_relocate": False, "expected_ctc_lpa": 9.5, "notice_days": 45, "total_exp_years": 6.0}
    assert passes_filters(clean, req) is True

    # Soft margin survivors (must pass filter so flags can fire)
    notice_soft = {**clean, "notice_days": 85}  # +25 <= +30
    assert passes_filters(notice_soft, req) is True
    ctc_soft = {**clean, "expected_ctc_lpa": 11.2}  # <= 1.15 * 10 = 11.5
    assert passes_filters(ctc_soft, req) is True
    exp_soft = {**clean, "total_exp_years": 4.2}  # >= 5 - 1
    assert passes_filters(exp_soft, req) is True
    reloc_ok = {**clean, "city": "Mumbai", "willing_to_relocate": True}
    assert passes_filters(reloc_ok, req) is True

    # Hard exclusions
    assert passes_filters({**clean, "notice_days": 95}, req) is False
    assert passes_filters({**clean, "expected_ctc_lpa": 12.0}, req) is False
    assert passes_filters({**clean, "total_exp_years": 3.5}, req) is False
    assert passes_filters({**clean, "city": "Mumbai", "willing_to_relocate": False}, req) is False


# ---------------------------------------------------------------------------
# Evidence trust-rule tests (verbatim check + hallucination rejection)
# ---------------------------------------------------------------------------


def test_evidence_rejects_fabricated_lines():
    cv_lines = [
        {"line_no": 1, "section": "summary", "text": "Sales Manager with 6 years in FMCG."},
        {"line_no": 2, "section": "experience", "text": "Led distributor management across western Maharashtra."},
    ]
    assert is_verbatim_in_cv_lines("Led distributor management across western Maharashtra.", cv_lines) is True
    assert is_verbatim_in_cv_lines("Fabricated line not in the CV at all.", cv_lines) is False

    mixed = [
        {"quote": "Led distributor management across western Maharashtra.", "matched_terms": ["distributor management"]},
        {"quote": "Managed 50 distributors and grew revenue 300%.", "matched_terms": ["distributors"]},
    ]
    verified = filter_verified_evidence(mixed, cv_lines)
    assert len(verified) == 1
    assert verified[0]["quote"] == "Led distributor management across western Maharashtra."

    picked = select_evidence_lines(cv_lines, must_have=["distributor management"], title="Sales Manager")
    assert picked
    assert all(is_verbatim_in_cv_lines(item["quote"], cv_lines) for item in picked)


# ---------------------------------------------------------------------------
# Flag tests (every single one of the 6 rules fires & stays silent on clean)
# ---------------------------------------------------------------------------


def test_all_six_flags_fire_and_clean_is_silent():
    req = BriefRequirement(
        title="Sales Manager",
        city="Pune",
        experience_years_min=5,
        must_have=["distributor management"],
        ctc_min_lpa=8,
        ctc_max_lpa=10,
        notice_days_max=60,
    )
    clean_cand = {
        "city": "Pune", "willing_to_relocate": False,
        "expected_ctc_lpa": 9.5, "notice_days": 45,
        "total_exp_years": 6.0, "current_title": "Sales Manager",
    }
    clean_lines = [
        {"line_no": 1, "section": "skills", "text": "Key skills: distributor management, modern trade."},
        {"line_no": 2, "section": "experience", "text": "Sales Manager (Jan 2023 - Present): Led distributor management."},
        {"line_no": 3, "section": "experience", "text": "Executive (Jan 2019 - Dec 2022): Managed territory sales."},
    ]
    assert compute_flags(clean_cand, clean_lines, req) == []

    # 1. Notice mismatch
    f1 = {f["type"] for f in compute_flags({**clean_cand, "notice_days": 75}, clean_lines, req)}
    assert "Notice mismatch" in f1
    # 2. CTC out of band
    f2 = {f["type"] for f in compute_flags({**clean_cand, "expected_ctc_lpa": 11.2}, clean_lines, req)}
    assert "CTC out of band" in f2
    # 3. Date gap (> 6 months)
    gap_lines = [
        {"line_no": 1, "section": "experience", "text": "Sales Manager (Sep 2023 - Present): Led distributor management."},
        {"line_no": 2, "section": "experience", "text": "Executive (Jan 2019 - Oct 2022): Managed sales."},
    ]
    f3 = {f["type"] for f in compute_flags(clean_cand, gap_lines, req)}
    assert "Date gap" in f3
    # 4. Title vs tenure
    f4 = {f["type"] for f in compute_flags({**clean_cand, "current_title": "Senior Sales Manager", "total_exp_years": 2.2}, clean_lines, req)}
    assert "Title vs tenure" in f4
    # 5. Unsupported claim (in skills only, not experience)
    unsup_lines = [
        {"line_no": 1, "section": "skills", "text": "Key skills: distributor management."},
        {"line_no": 2, "section": "experience", "text": "Sales Manager (Jan 2023 - Present): Handled institutional accounts."},
    ]
    f5 = {f["type"] for f in compute_flags(clean_cand, unsup_lines, req)}
    assert "Unsupported claim" in f5
    # 6. Location
    f6 = {f["type"] for f in compute_flags({**clean_cand, "city": "Mumbai", "willing_to_relocate": True}, clean_lines, req)}
    assert "Location" in f6


# ---------------------------------------------------------------------------
# Determinism & End-to-End API tests (using temp seeded DB)
# ---------------------------------------------------------------------------


def test_determinism_and_stage2_api_flow(tmp_path, monkeypatch):
    db_file = tmp_path / "stage2.db"
    monkeypatch.setenv("BTS_DB_PATH", str(db_file))
    generate_dataset(db_path=db_file, compute_embeddings=False)

    raw_brief = "Need a Sales Manager for our FMCG client in Pune. 5+ years experience. Must have distributor management. Nice to have modern trade. CTC 8-10 LPA, notice max 60 days."
    req = parse_brief_rules(raw_brief)

    r1 = run_shortlist_pipeline(req, raw_brief=raw_brief, db_path=db_file, force_tfidf_fallback=True, force_rerank_fallback=True)
    r2 = run_shortlist_pipeline(req, raw_brief=raw_brief, db_path=db_file, force_tfidf_fallback=True, force_rerank_fallback=True)
    assert [c["id"] for c in r1["shortlist"]] == [c["id"] for c in r2["shortlist"]]
    assert r1["funnel"]["pool"] == 600
    assert r1["funnel"]["ranked"] == 12
    assert r1["models"]["vector_retrieval"] == "bm25+tfidf_cosine"
    assert r1["models"]["reranker"] == "deterministic_structured_fallback"

    client = TestClient(app_main.app)
    s_resp = client.post("/api/search", json={"requirement": req.model_dump(), "raw_brief": raw_brief, "top_k_final": 7})
    assert s_resp.status_code == 200
    shortlist = s_resp.json()["shortlist"]
    assert len(shortlist) == 7

    ids = [c["id"] for c in shortlist]
    ids[0], ids[1] = ids[1], ids[0]
    ro_resp = client.post("/api/reorder", json={"candidate_ids": ids, "action_note": "moved_up"})
    assert ro_resp.status_code == 200

    ap_payload = {
        "brief_title": req.title,
        "candidates": [
            {
                "rank": i + 1,
                "id": c["id"],
                "synthetic_name": c["synthetic_name"],
                "current_title": c["current_title"],
                "city": c["city"],
                "expected_ctc_lpa": c["expected_ctc_lpa"],
                "notice_days": c["notice_days"],
                "total_exp_years": c["total_exp_years"],
                "evidence_quotes": [e["quote"] for e in c["evidence"]],
                "flags": [f["type"] for f in c["flags"]],
            }
            for i, c in enumerate(shortlist)
        ],
    }
    ap_resp = client.post("/api/approve", json=ap_payload)
    assert ap_resp.status_code == 200
    assert ap_resp.json()["sent_externally"] is False

    audit_resp = client.get("/api/audit?limit=10")
    actions = [e["action"] for e in audit_resp.json()["events"]]
    assert "filters_applied" in actions
    assert "candidates_ranked" in actions
    assert "shortlist_reordered" in actions
    assert "shortlist_approved_exported" in actions
