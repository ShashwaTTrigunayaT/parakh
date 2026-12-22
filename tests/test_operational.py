"""Pytest tests for operational features: pool search, filtered reasons, overrides, CV drawer, notes, import, export download."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import main as app_main
from app.parser import parse_brief_rules
from data.generate import generate_dataset


def test_operational_endpoints_end_to_end(tmp_path, monkeypatch):
    db_file = tmp_path / "ops.db"
    monkeypatch.setenv("BTS_DB_PATH", str(db_file))
    generate_dataset(db_path=db_file, compute_embeddings=False)
    client = TestClient(app_main.app)

    # 1. Sample briefs list
    br = client.get("/api/briefs")
    assert br.status_code == 200
    assert len(br.json()["briefs"]) == 20  # 15 dev + 5 held-out

    # 2. Searchable/filterable pool
    pool = client.get("/api/pool?city=Pune&q=distributor&limit=50")
    assert pool.status_code == 200
    p_data = pool.json()
    assert p_data["total"] == 600
    assert p_data["matched_count"] >= 1
    first_id = p_data["candidates"][0]["id"]

    # 3. Full CV drawer endpoint
    detail = client.get(f"/api/candidate/{first_id}")
    assert detail.status_code == 200
    assert len(detail.json()["cv_lines"]) >= 4

    # 4. Filtered view with exact pass/exclude reasons
    req = parse_brief_rules(
        "Need a Sales Manager for our FMCG client in Pune. 5+ years experience. Must have distributor management. CTC 8-10 LPA, notice max 60 days."
    )
    filt = client.post("/api/filtered", json={"requirement": req.model_dump(), "brief_key": "B01"})
    assert filt.status_code == 200
    f_data = filt.json()
    assert f_data["passed_count"] >= 1
    assert f_data["excluded_count"] >= 1
    excl_cand = f_data["excluded"][0]
    assert excl_cand["decision"] == "EXCLUDED"
    assert excl_cand["reasons"]

    # 5. Manual Override & Include on excluded candidate
    ov = client.post(
        "/api/override",
        json={"brief_key": "B01", "candidate_id": excl_cand["id"], "include": True, "reason": "Great referral"},
    )
    assert ov.status_code == 200
    filt2 = client.post("/api/filtered", json={"requirement": req.model_dump(), "brief_key": "B01"}).json()
    assert filt2["passed_count"] == f_data["passed_count"] + 1
    assert any(c["id"] == excl_cand["id"] and c["override_included"] for c in filt2["passed"])

    # 6. Recruiter status, call note, and checked-off flag persistence
    sv = client.post(
        "/api/recruiter-state",
        json={
            "brief_key": "B01",
            "candidate_id": first_id,
            "status": "Shortlisted",
            "call_note": "Confirmed 30d buyout.",
            "checked_flags": ["Notice mismatch"],
        },
    )
    assert sv.status_code == 200
    loaded = client.get("/api/recruiter-state?brief_key=B01").json()["states"][first_id]
    assert loaded["status"] == "Shortlisted"
    assert loaded["call_note"] == "Confirmed 30d buyout."
    assert "Notice mismatch" in loaded["checked_flags"]

    # 7. Import new synthetic candidate
    imp = client.post(
        "/api/import-candidates",
        json={
            "candidates": [
                {
                    "id": "IMP-TEST-01",
                    "synthetic_name": "Kiran Rao (Synthetic)",
                    "current_title": "Sales Manager",
                    "city": "Pune",
                    "willing_to_relocate": False,
                    "current_ctc_lpa": 8.0,
                    "expected_ctc_lpa": 9.2,
                    "notice_days": 30,
                    "total_exp_years": 6.5,
                    "skills": ["distributor management"],
                    "cv_text": "Sales Manager in FMCG Pune.\nLed distributor management across 40 stockists.",
                }
            ]
        },
    )
    assert imp.status_code == 200
    assert imp.json()["imported_count"] == 1
    assert client.get("/api/pool?limit=1").json()["total"] == 601

    # 8. Approve export + direct CSV download endpoint
    ap = client.post(
        "/api/approve",
        json={
            "brief_title": "Sales Manager",
            "candidates": [
                {
                    "rank": 1,
                    "id": first_id,
                    "synthetic_name": p_data["candidates"][0]["synthetic_name"],
                    "current_title": "Sales Manager",
                    "city": "Pune",
                    "expected_ctc_lpa": 9.0,
                    "notice_days": 30,
                    "total_exp_years": 6.0,
                    "status": "Shortlisted",
                    "call_note": "Confirmed 30d buyout.",
                }
            ],
        },
    )
    assert ap.status_code == 200
    dl_url = ap.json()["download_url"]
    dl = client.get(dl_url)
    assert dl.status_code == 200
    assert "Confirmed 30d buyout." in dl.text
