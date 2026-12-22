"""Pytest suite covering all Stage 1 requirements from Prototype_Blueprint_Brief_to_Shortlist.md."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.audit import get_recent_events
from app.parser import BriefRequirement, parse_brief, parse_brief_rules
from app.redact import redact_text
from app.store import get_connection, init_db

BRIEFS_PATH = Path(__file__).resolve().parent.parent / "data" / "briefs.json"


def _load_briefs():
    return json.loads(BRIEFS_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Redaction tests (Section 3.2 & Section 6)
# ---------------------------------------------------------------------------


def test_redact_removes_email_phone_and_labeled_name():
    text = (
        "Need a Sales Manager in Pune. CTC 8-10 LPA. "
        "Hiring Manager: Priya Sharma. Reach out to priya.sharma@acme-test.com "
        "or call +91 98765 43210. Speak with Mr. Rajesh Kumar."
    )
    res = redact_text(text)
    assert "priya.sharma@acme-test.com" not in res.redacted_text
    assert "98765" not in res.redacted_text
    assert "43210" not in res.redacted_text
    assert "Priya Sharma" not in res.redacted_text
    assert "Rajesh Kumar" not in res.redacted_text
    assert "[EMAIL_1]" in res.redacted_text
    assert "[PHONE_1]" in res.redacted_text
    assert "[NAME_1]" in res.redacted_text
    # Ensure job info is preserved for parsing
    assert "Sales Manager" in res.redacted_text
    assert "Pune" in res.redacted_text
    assert "8-10 LPA" in res.redacted_text


def test_redact_known_names_and_preserves_role_words():
    text = "Candidate Rohan Verma applied for Regional Sales Manager. Reporting to VP Sales."
    res = redact_text(text, known_names=["Rohan Verma"])
    assert "Rohan Verma" not in res.redacted_text
    assert "[NAME_1]" in res.redacted_text
    assert "Regional Sales Manager" in res.redacted_text
    assert "VP Sales" in res.redacted_text


def test_redact_unlabelled_name_is_known_limit():
    text = "Please ask Priya about it before scheduling."
    res = redact_text(text)
    # Conservative regex intentionally does not strip unlabelled capitalized words.
    assert "Priya" in res.redacted_text
    assert res.total_redactions == 0


def test_indian_brief_formats_and_conflict_rules():
    r1 = parse_brief_rules("CTC 8–10 lacs")
    assert (r1.ctc_min_lpa, r1.ctc_max_lpa) == (8.0, 10.0)

    r2 = parse_brief_rules("Budget ₹8L to 10L")
    assert (r2.ctc_min_lpa, r2.ctc_max_lpa) == (8.0, 10.0)

    r3 = parse_brief_rules("Salary up to 10 LPA")
    assert (r3.ctc_min_lpa, r3.ctc_max_lpa) == (None, 10.0)

    r4 = parse_brief_rules("Salary around 800000 per annum")
    assert (r4.ctc_min_lpa, r4.ctc_max_lpa) == (8.0, 8.0)

    r5 = parse_brief_rules("notice 2 months")
    assert r5.notice_days_max == 60

    r6 = parse_brief_rules("immediate joiner preferred")
    assert r6.notice_days_max == 0

    r7 = parse_brief_rules("Experience 5-7 years in sales")
    assert r7.experience_years_min == 5.0

    c_exp = parse_brief_rules("Sales Manager Pune. Fresher welcome, 5+ years required.")
    assert "fresher_vs_experience" in c_exp.conflicts

    c_notice = parse_brief_rules("Accountant Mumbai. Immediate joiner needed, notice period 60 days.")
    assert "immediate_vs_notice" in c_notice.conflicts

    # H04 fix: specific sector overrides generic facility noun "plant"
    h04 = parse_brief_rules("Operations Manager wanted for Nagpur plant (Automotive). 5+ years experience.")
    assert h04.industry == "Automotive"
    bare_plant = parse_brief_rules("Plant Manager needed for client plant in Chennai.")
    assert bare_plant.industry == "Manufacturing"


# ---------------------------------------------------------------------------
# Rule-based parser & schema validation tests (Section 3.1 & Section 6)
# ---------------------------------------------------------------------------


def test_demo_sales_manager_brief():
    text = (
        "Need a Sales Manager for our FMCG client in Pune. "
        "5+ years experience. Must have distributor management. "
        "Nice to have modern trade. CTC 8-10 LPA, notice max 60 days."
    )
    result = parse_brief(text, use_llm=False)
    req = result.requirement
    assert result.parser_mode == "rule_based"
    assert req.title == "Sales Manager"
    assert req.industry == "FMCG"
    assert req.city == "Pune"
    assert req.experience_years_min == 5
    assert "distributor management" in [s.lower() for s in req.must_have]
    assert "modern trade" in [s.lower() for s in req.nice_to_have]
    assert req.ctc_min_lpa == 8
    assert req.ctc_max_lpa == 10
    assert req.notice_days_max == 60
    assert "team size" in req.missing
    assert "sales targets" in req.missing
    assert req.conflicts == []
    questions_by_field = {q.field: q.question for q in result.questions}
    assert questions_by_field["team size"] == "What is the team size this role manages?"
    assert "sales targets" in questions_by_field


def test_missing_fields_are_null_and_listed():
    req = parse_brief_rules("Looking for someone urgent.")
    assert req.industry is None
    assert req.city is None
    assert req.experience_years_min is None
    assert req.ctc_min_lpa is None
    assert req.ctc_max_lpa is None
    assert req.notice_days_max is None
    assert req.must_have == []
    for field in ["industry", "city", "experience_years_min", "must_have", "ctc_band", "notice_days_max"]:
        assert field in req.missing


def test_edge_case_two_ctc_bands_and_no_city():
    two_ctc = parse_brief(
        "Need a Sales Manager in Pune. FMCG. 5+ yrs. Must have distributor management. "
        "CTC 8-10 LPA. Later line: budget 12-15 LPA. Notice 60 days.",
        use_llm=False,
    )
    assert "multiple_ctc_bands" in two_ctc.requirement.conflicts
    assert any(q.kind == "conflict" and q.field == "multiple_ctc_bands" for q in two_ctc.questions)

    no_city = parse_brief(
        "Hiring Senior Accountant for BFSI firm. 5+ years experience. Must have GST, TDS. CTC 9-12 LPA. Notice 45 days.",
        use_llm=False,
    )
    assert no_city.requirement.city is None
    assert "city" in no_city.requirement.missing
    assert any(q.kind == "missing" and q.field == "city" for q in no_city.questions)


def test_schema_rejects_invalid_ranges():
    with pytest.raises(Exception):
        BriefRequirement(experience_years_min=-2)
    with pytest.raises(Exception):
        BriefRequirement(notice_days_max=500)
    with pytest.raises(Exception):
        BriefRequirement(ctc_min_lpa=-5)


def test_all_15_synthetic_briefs():
    briefs = _load_briefs()
    assert len(briefs) == 15
    for item in briefs:
        res = parse_brief(item["brief_text"], use_llm=False)
        req = res.requirement
        exp = item["expected"]
        if "title" in exp:
            assert req.title == exp["title"], f"{item['id']} title mismatch: {req.title}"
        if "industry" in exp:
            assert req.industry == exp["industry"], f"{item['id']} industry mismatch: {req.industry}"
        if "city" in exp:
            assert req.city == exp["city"], f"{item['id']} city mismatch: {req.city}"
        if "experience_years_min" in exp:
            assert req.experience_years_min == exp["experience_years_min"], f"{item['id']} exp mismatch"
        if "ctc_min_lpa" in exp:
            assert req.ctc_min_lpa == exp["ctc_min_lpa"], f"{item['id']} ctc_min mismatch"
        if "ctc_max_lpa" in exp:
            assert req.ctc_max_lpa == exp["ctc_max_lpa"], f"{item['id']} ctc_max mismatch"
        if "notice_days_max" in exp:
            assert req.notice_days_max == exp["notice_days_max"], f"{item['id']} notice mismatch"
        if "missing_contains" in exp:
            for m in exp["missing_contains"]:
                assert m in req.missing, f"{item['id']} missing {m} not in {req.missing}"
        if "conflicts_contains" in exp:
            for c in exp["conflicts_contains"]:
                assert c in req.conflicts, f"{item['id']} conflict {c} not in {req.conflicts}"
        if "conflicts" in exp and exp["conflicts"] == []:
            assert req.conflicts == [], f"{item['id']} unexpected conflicts: {req.conflicts}"
        # Every missing and conflict must produce a template question.
        assert len(res.questions) == len(req.missing) + len(req.conflicts)


# ---------------------------------------------------------------------------
# LLM path: redaction enforcement + 1 retry + fallback
# ---------------------------------------------------------------------------


def test_llm_receives_only_redacted_text_and_retries_once():
    seen_prompts = []

    def fake_llm(redacted_brief: str, error_feedback):
        seen_prompts.append((redacted_brief, error_feedback))
        if len(seen_prompts) == 1:
            return "NOT VALID JSON"
        return json.dumps(
            {
                "title": "Sales Manager",
                "industry": "FMCG",
                "city": "Pune",
                "experience_years_min": 5,
                "must_have": ["distributor management"],
                "nice_to_have": ["modern trade"],
                "ctc_min_lpa": 8,
                "ctc_max_lpa": 10,
                "notice_days_max": 60,
                "missing": ["team size", "sales targets"],
                "conflicts": [],
            }
        )

    raw_brief = (
        "Need a Sales Manager for FMCG in Pune. 5+ yrs. "
        "Contact Priya Sharma at priya@example.test or 9876543210."
    )
    res = parse_brief(raw_brief, use_llm=True, llm_caller=fake_llm)
    assert res.parser_mode == "llm_custom"
    assert len(seen_prompts) == 2
    assert seen_prompts[1][1] is not None  # retry carried validation feedback
    for prompt, _ in seen_prompts:
        assert "Priya Sharma" not in prompt
        assert "priya@example.test" not in prompt
        assert "9876543210" not in prompt


def test_llm_invalid_twice_falls_back_to_rules():
    def bad_llm(redacted_brief: str, error_feedback):
        return '{"title": 123, "extra_bad_key": true}'

    res = parse_brief(
        "Sales Manager FMCG Pune 5+ yrs CTC 8-10 LPA notice 60 days",
        use_llm=True,
        llm_caller=bad_llm,
    )
    assert res.parser_mode == "rule_based"
    assert res.requirement.title == "Sales Manager"
    assert len(res.warnings) == 1


# ---------------------------------------------------------------------------
# SQLite schema + Audit log + FastAPI endpoint tests
# ---------------------------------------------------------------------------


def test_sqlite_schema_has_required_columns(tmp_path):
    db_file = tmp_path / "test.db"
    init_db(db_file)
    with get_connection(db_file) as conn:
        cand_cols = {r["name"] for r in conn.execute("PRAGMA table_info(candidates)").fetchall()}
        line_cols = {r["name"] for r in conn.execute("PRAGMA table_info(cv_lines)").fetchall()}
        audit_cols = {r["name"] for r in conn.execute("PRAGMA table_info(audit)").fetchall()}
    assert "willing_to_relocate" in cand_cols
    assert "section" in line_cols
    assert {"timestamp", "actor", "action", "payload_json"}.issubset(audit_cols)


def test_api_parse_brief_writes_audit_row(tmp_path, monkeypatch):
    db_file = tmp_path / "api_test.db"
    monkeypatch.setenv("BTS_DB_PATH", str(db_file))
    client = TestClient(app_main.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["synthetic_data_only"] is True

    resp = client.post(
        "/api/parse-brief",
        json={
            "brief_text": (
                "Need a Sales Manager for FMCG in Pune. 5+ yrs. "
                "Must have: distributor management. CTC 8-10 LPA. Notice 60 days. "
                "Contact Rajesh Kulkarni at rajesh@example.test"
            ),
            "use_llm": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["requirement"]["title"] == "Sales Manager"
    assert data["redaction"]["total_redactions"] >= 2

    audit_resp = client.get("/api/audit?limit=5")
    assert audit_resp.status_code == 200
    events = audit_resp.json()["events"]
    assert len(events) == 1
    assert events[0]["action"] == "brief_parsed"
    assert events[0]["payload"]["title"] == "Sales Manager"
