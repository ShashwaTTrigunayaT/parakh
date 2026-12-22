"""Seeded synthetic CV pool & planted-answer generator (Section 4).

Generates exactly 600 synthetic CVs across 7 role families and populates SQLite:
  - 300 planted CVs for the 15 test briefs (9 known-good + 11 near-misses/flagged per brief)
  - 300 background noise CVs (separate random seed from planted test set)

Everything is 100% synthetic. No real people, clients, or companies are used.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.embeddings import encode_texts, vec_to_blob
from app.parser import parse_brief_rules
from app.store import get_connection, init_db

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Rohan", "Karthik", "Nikhil", "Siddharth", "Arjun",
    "Pranav", "Varun", "Kunal", "Harsh", "Dev", "Manish", "Gaurav", "Deepak",
    "Ananya", "Diya", "Isha", "Kavya", "Meera", "Neha", "Pooja", "Priya",
    "Riya", "Sakshi", "Sneha", "Tanvi", "Aishwarya", "Nandini", "Shruti", "Swati",
]

LAST_NAMES = [
    "Patel", "Shah", "Mehta", "Desai", "Kulkarni", "Joshi", "Rao", "Nair",
    "Iyer", "Menon", "Reddy", "Sharma", "Verma", "Gupta", "Agarwal", "Malhotra",
    "Kapoor", "Bhatia", "Chopra", "Sinha", "Banerjee", "Chatterjee", "Sen", "Das",
    "Kamble", "Pawar", "Chauhan", "Thakur", "Mishra", "Dubey",
]

CITIES = [
    "Mumbai", "Pune", "Bengaluru", "Hyderabad", "Chennai", "Delhi NCR",
    "Noida", "Gurugram", "Kolkata", "Ahmedabad", "Jaipur", "Indore", "Coimbatore",
]

COMPANIES = [
    "ApexCorp Synthetic Ltd", "Meridian Goods Demo Pvt Ltd", "Northstar Industries (Synthetic)",
    "Crestline Logistics Demo", "Silverline Systems (Synthetic)", "Verve Pharma Demo",
    "Orchid Retail Synthetic", "Summit Manufacturing Demo", "Clearview FinServe (Synthetic)",
    "BrightPath Solutions Demo",
]

ROLE_TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "sales": {
        "titles": ["Sales Manager", "Area Sales Manager", "Territory Sales Manager", "Key Account Manager", "Business Development Manager"],
        "skills": ["distributor management", "modern trade", "general trade", "b2b sales", "channel sales", "primary sales", "secondary sales", "key account management"],
        "extra_exp": [
            "Expanded regional dealer footprint by {pct}% across assigned territories.",
            "Managed monthly sales forecasting, pricing negotiations, and scheme rollouts.",
            "Coordinated with supply chain to maintain on-time stock replenishment for top accounts.",
        ],
    },
    "accounts": {
        "titles": ["Senior Accountant", "Accountant", "Accounts Manager", "Finance Manager"],
        "skills": ["gst", "tds", "tally", "sap fico", "reconciliation", "statutory audit", "mis reporting", "zoho books"],
        "extra_exp": [
            "Closed monthly and quarterly ledgers with zero audit qualifications.",
            "Prepared bank reconciliations, AP/AR ageing schedules, and variance notes.",
            "Filed timely statutory returns and supported external audit teams.",
        ],
    },
    "hr": {
        "titles": ["HR Manager", "HR Business Partner", "Talent Acquisition Specialist"],
        "skills": ["statutory compliance", "employee relations", "payroll", "talent acquisition", "hris", "posh", "pf and esi"],
        "extra_exp": [
            "Reduced average time-to-hire by {pct}% through structured sourcing pipelines.",
            "Conducted policy refreshers, grievance redressal, and quarterly engagement surveys.",
            "Oversaw onboarding, attendance records, and annual appraisal cycles.",
        ],
    },
    "operations": {
        "titles": ["Operations Manager", "Plant Operations Lead", "Warehouse Manager"],
        "skills": ["shift scheduling", "sla management", "warehouse management", "inventory management", "erp", "lean manufacturing", "5s"],
        "extra_exp": [
            "Led daily floor huddles to track throughput, safety, and dispatch SLAs.",
            "Cut operational turnaround delays by {pct}% via workflow standardization.",
            "Managed vendor rosters, equipment uptime logs, and shift handovers.",
        ],
    },
    "it_support": {
        "titles": ["IT Support Engineer", "Desktop Support Engineer", "Service Desk Analyst"],
        "skills": ["active directory", "office 365", "servicenow", "ticketing", "windows server", "networking", "linux"],
        "extra_exp": [
            "Resolved L1/L2 endpoint and access tickets within SLA targets ({pct}% first-contact resolution).",
            "Managed user onboarding, laptop imaging, and patch deployment schedules.",
            "Documented troubleshooting runbooks and escalated network outages.",
        ],
    },
    "quality": {
        "titles": ["Quality Manager", "QA Engineer", "Quality Assurance Manager", "Quality Control Engineer"],
        "skills": ["iso 9001", "gmp", "root cause analysis", "capa", "six sigma", "kaizen", "qa/qc", "audit"],
        "extra_exp": [
            "Reduced customer defect escapes by {pct}% through structured RCA workshops.",
            "Maintained batch inspection logs, calibration calendars, and audit readiness.",
            "Partnered with production teams to close corrective actions on schedule.",
        ],
    },
    "supply_chain": {
        "titles": ["Supply Chain Manager", "Procurement Manager", "Logistics Coordinator"],
        "skills": ["demand planning", "vendor management", "sap mm", "inventory management", "procurement", "wms", "freight forwarding", "power bi"],
        "extra_exp": [
            "Negotiated annual rate contracts saving {pct}% across key material categories.",
            "Tracked OTIF delivery metrics, safety stock norms, and lane utilization.",
            "Automated weekly inventory dashboards for planning and finance reviews.",
        ],
    },
}


def _make_name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)} (Synthetic)"


def _build_cv_lines(
    rng: random.Random,
    title: str,
    industry: str,
    city: str,
    total_exp: float,
    skills: List[str],
    exp_skills: List[str],
    role_family: str,
    date_gap: bool = False,
) -> List[Tuple[str, str]]:
    """Return list of (section, text) lines for a synthetic CV."""
    tpl = ROLE_TEMPLATES[role_family]
    lines: List[Tuple[str, str]] = []

    lines.append((
        "summary",
        f"{title} with {total_exp:.1f} years of experience in {industry}, based in {city}.",
    ))
    lines.append((
        "skills",
        f"Key skills: {', '.join(skills)}.",
    ))

    comp1 = rng.choice(COMPANIES)
    comp2 = rng.choice([c for c in COMPANIES if c != comp1])
    if date_gap:
        # Clear 11-month gap between Oct 2022 and Sep 2023.
        span_recent = "Sep 2023 - Present"
        span_prev = "Jan 2019 - Oct 2022"
    else:
        span_recent = "Jan 2023 - Present"
        span_prev = "Jan 2019 - Dec 2022"

    # Weave experience-backed skills directly into experience lines.
    if exp_skills:
        skill_phrase = ", ".join(exp_skills[:2])
        lines.append((
            "experience",
            f"{title} at {comp1} ({span_recent}): Led hands-on delivery across {skill_phrase} in {industry}.",
        ))
        if len(exp_skills) > 2:
            rest = ", ".join(exp_skills[2:])
            lines.append((
                "experience",
                f"Previous Role at {comp2} ({span_prev}): Owned {rest} and weekly stakeholder reporting.",
            ))
        else:
            lines.append((
                "experience",
                f"Previous Role at {comp2} ({span_prev}): {rng.choice(tpl['extra_exp']).format(pct=rng.randint(12, 34))}",
            ))
    else:
        lines.append((
            "experience",
            f"{title} at {comp1} ({span_recent}): Handled day-to-day execution and team coordination in {industry}.",
        ))
        lines.append((
            "experience",
            f"Previous Role at {comp2} ({span_prev}): {rng.choice(tpl['extra_exp']).format(pct=rng.randint(10, 30))}",
        ))

    lines.append((
        "experience",
        f"Impact ({span_recent}): {rng.choice(tpl['extra_exp']).format(pct=rng.randint(10, 38))}",
    ))
    lines.append((
        "education",
        f"Bachelor's Degree, Synthetic State University ({rng.randint(2010, 2020)}).",
    ))
    return lines


def _make_candidate_record(
    cid: str,
    rng: random.Random,
    role_family: str,
    title: str,
    industry: str,
    city: str,
    willing_to_relocate: bool,
    current_ctc: float,
    expected_ctc: float,
    notice_days: int,
    total_exp: float,
    skills: List[str],
    exp_skills: List[str],
    date_gap: bool = False,
) -> Dict[str, object]:
    cv_lines = _build_cv_lines(
        rng=rng,
        title=title,
        industry=industry,
        city=city,
        total_exp=total_exp,
        skills=skills,
        exp_skills=exp_skills,
        role_family=role_family,
        date_gap=date_gap,
    )
    cv_text = "\n".join(text for _, text in cv_lines)
    return {
        "id": cid,
        "synthetic_name": _make_name(rng),
        "city": city,
        "willing_to_relocate": int(willing_to_relocate),
        "current_ctc_lpa": round(current_ctc, 1),
        "expected_ctc_lpa": round(expected_ctc, 1),
        "notice_days": int(notice_days),
        "total_exp_years": round(total_exp, 1),
        "current_title": title,
        "skills": skills,
        "cv_lines": [
            {"line_no": i + 1, "section": sec, "text": txt}
            for i, (sec, txt) in enumerate(cv_lines)
        ],
        "cv_text": cv_text,
    }


def _embed_and_write_candidates(
    candidates: List[Dict[str, object]],
    db_path: str | Path | None,
    compute_embeddings: bool = True,
) -> int:
    """Persist candidates + cv_lines (+ float32 embedding BLOBs) into SQLite.

    Returns the number of rows written with non-NULL embeddings.
    """
    blobs: List[bytes | None] = [None] * len(candidates)
    embedded_count = 0
    if compute_embeddings and candidates:
        texts = [str(c["cv_text"]) for c in candidates]
        mat = encode_texts(texts, batch_size=64)
        if mat is not None:
            for i in range(len(candidates)):
                blobs[i] = vec_to_blob(mat[i])
            embedded_count = len(candidates)

    target_db = init_db(db_path)
    with get_connection(target_db) as conn:
        conn.execute("DELETE FROM cv_lines")
        conn.execute("DELETE FROM candidates")
        for idx, c in enumerate(candidates):
            conn.execute(
                """
                INSERT INTO candidates (
                    id, synthetic_name, city, willing_to_relocate,
                    current_ctc_lpa, expected_ctc_lpa, notice_days,
                    total_exp_years, current_title, skills_json, cv_text, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c["id"], c["synthetic_name"], c["city"], c["willing_to_relocate"],
                    c["current_ctc_lpa"], c["expected_ctc_lpa"], c["notice_days"],
                    c["total_exp_years"], c["current_title"], json.dumps(c["skills"]), c["cv_text"], blobs[idx],
                ),
            )
            conn.executemany(
                "INSERT INTO cv_lines (candidate_id, line_no, section, text) VALUES (?, ?, ?, ?)",
                [(c["id"], ln["line_no"], ln["section"], ln["text"]) for ln in c["cv_lines"]],
            )
        conn.commit()
    return embedded_count


def generate_dataset(db_path: str | Path | None = None, compute_embeddings: bool = True) -> Dict[str, object]:
    """Generate 600 synthetic CVs, write SQLite DB + data/ground_truth.json."""
    briefs = json.loads((ROOT / "data" / "briefs.json").read_text(encoding="utf-8"))
    # Separate seeds: 2026 for planted test candidates, 42 for background pool noise.
    rng_planted = random.Random(2026)
    rng_bg = random.Random(42)

    candidates: List[Dict[str, object]] = []
    ground_truth: Dict[str, Dict[str, object]] = {}
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"SYNTH-{counter:04d}"

    # 1. Plant 9 known-good + 11 near-miss/flagged CVs per brief (15 * 20 = 300 CVs)
    for brief in briefs:
        bid = brief["id"]
        role_family = brief["role_family"]
        tpl = ROLE_TEMPLATES[role_family]
        req = parse_brief_rules(brief["brief_text"])

        title = req.title or tpl["titles"][0]
        industry = req.industry or "General Corporate"
        city = req.city or rng_planted.choice(CITIES)
        exp_min = req.experience_years_min if req.experience_years_min is not None else 4.0
        ctc_min = req.ctc_min_lpa if req.ctc_min_lpa is not None else 6.0
        ctc_max = req.ctc_max_lpa if req.ctc_max_lpa is not None else 12.0
        if ctc_min > ctc_max:
            ctc_min, ctc_max = ctc_max, ctc_min
        notice_max = req.notice_days_max if req.notice_days_max is not None else 45
        musts = list(req.must_have) if req.must_have else tpl["skills"][:2]
        nices = list(req.nice_to_have)

        good_ids: List[str] = []
        near_miss_ids: List[str] = []
        planted_flags: Dict[str, List[str]] = {}

        # 9 known-good candidates (clean pass, all must-haves in experience lines)
        for i in range(9):
            cid = next_id()
            exp = max(exp_min + rng_planted.uniform(0.2, 2.8), 3.2)
            expected = rng_planted.uniform(ctc_min, ctc_max)
            current = max(2.0, expected * rng_planted.uniform(0.75, 0.9))
            notice = max(0, min(notice_max, rng_planted.choice([0, 15, 30, 45, 60])))
            include_nice = i < 5
            skills = list(dict.fromkeys(musts + (nices if include_nice else []) + [rng_planted.choice(tpl["skills"])]))
            exp_skills = list(dict.fromkeys(musts + (nices[:1] if include_nice else [])))
            rec = _make_candidate_record(
                cid, rng_planted, role_family, title, industry, city,
                willing_to_relocate=False,
                current_ctc=current, expected_ctc=expected,
                notice_days=notice, total_exp=exp,
                skills=skills, exp_skills=exp_skills, date_gap=False,
            )
            candidates.append(rec)
            good_ids.append(cid)

        # 11 near-misses / planted flag cases
        # 3 missing one must-have
        for _ in range(3):
            cid = next_id()
            subset = musts[:-1] if len(musts) > 1 else []
            distractor = [s for s in tpl["skills"] if s not in musts][:2]
            skills = list(dict.fromkeys(subset + distractor))
            exp = max(exp_min + rng_planted.uniform(0.0, 2.0), 3.2)
            expected = rng_planted.uniform(ctc_min, ctc_max)
            rec = _make_candidate_record(
                cid, rng_planted, role_family, title, industry, city,
                willing_to_relocate=False,
                current_ctc=expected * 0.85, expected_ctc=expected,
                notice_days=min(notice_max, 30), total_exp=exp,
                skills=skills, exp_skills=skills,
            )
            candidates.append(rec)
            near_miss_ids.append(cid)

        # 2 Notice mismatch (inside soft margin: +15 / +25 days)
        for delta in (15, 25):
            cid = next_id()
            expected = rng_planted.uniform(ctc_min, ctc_max)
            exp = max(exp_min + 1.0, 3.5)
            rec = _make_candidate_record(
                cid, rng_planted, role_family, title, industry, city,
                willing_to_relocate=False,
                current_ctc=expected * 0.85, expected_ctc=expected,
                notice_days=notice_max + delta, total_exp=exp,
                skills=list(dict.fromkeys(musts + nices)),
                exp_skills=list(dict.fromkeys(musts)),
            )
            candidates.append(rec)
            near_miss_ids.append(cid)
            if req.notice_days_max is not None:
                planted_flags[cid] = ["Notice mismatch"]

        # 2 CTC out of band (inside soft margin: 1.06x - 1.12x max)
        for mult in (1.06, 1.12):
            cid = next_id()
            expected = round(ctc_max * mult, 1)
            exp = max(exp_min + 1.0, 3.5)
            rec = _make_candidate_record(
                cid, rng_planted, role_family, title, industry, city,
                willing_to_relocate=False,
                current_ctc=ctc_max * 0.92, expected_ctc=expected,
                notice_days=min(notice_max, 30), total_exp=exp,
                skills=list(dict.fromkeys(musts + nices)),
                exp_skills=list(dict.fromkeys(musts)),
            )
            candidates.append(rec)
            near_miss_ids.append(cid)
            if req.ctc_max_lpa is not None:
                planted_flags[cid] = ["CTC out of band"]

        # 1 Date gap (> 6 months)
        cid = next_id()
        expected = rng_planted.uniform(ctc_min, ctc_max)
        rec = _make_candidate_record(
            cid, rng_planted, role_family, title, industry, city,
            willing_to_relocate=False,
            current_ctc=expected * 0.85, expected_ctc=expected,
            notice_days=min(notice_max, 30), total_exp=max(exp_min + 1.0, 4.5),
            skills=list(dict.fromkeys(musts + nices)),
            exp_skills=list(dict.fromkeys(musts)),
            date_gap=True,
        )
        candidates.append(rec)
        near_miss_ids.append(cid)
        planted_flags[cid] = ["Date gap"]

        # 1 Title vs tenure ("Senior ..." with 2.4 yrs exp)
        cid = next_id()
        expected = rng_planted.uniform(ctc_min, ctc_max)
        senior_title = title if "senior" in title.lower() else f"Senior {title}"
        rec = _make_candidate_record(
            cid, rng_planted, role_family, senior_title, industry, city,
            willing_to_relocate=False,
            current_ctc=expected * 0.85, expected_ctc=expected,
            notice_days=min(notice_max, 30), total_exp=2.4,
            skills=list(dict.fromkeys(musts + nices)),
            exp_skills=list(dict.fromkeys(musts)),
        )
        candidates.append(rec)
        near_miss_ids.append(cid)
        planted_flags[cid] = ["Title vs tenure"]

        # 1 Unsupported claim (must-have in skills list only, NOT in experience)
        cid = next_id()
        expected = rng_planted.uniform(ctc_min, ctc_max)
        exp_without_first = musts[1:] if len(musts) > 1 else []
        rec = _make_candidate_record(
            cid, rng_planted, role_family, title, industry, city,
            willing_to_relocate=False,
            current_ctc=expected * 0.85, expected_ctc=expected,
            notice_days=min(notice_max, 30), total_exp=max(exp_min + 0.8, 3.5),
            skills=list(dict.fromkeys(musts + nices)),
            exp_skills=exp_without_first,
        )
        candidates.append(rec)
        near_miss_ids.append(cid)
        if req.must_have:
            planted_flags[cid] = ["Unsupported claim"]

        # 1 Location flag (different city, willing_to_relocate=True)
        cid = next_id()
        other_city = rng_planted.choice([c for c in CITIES if c.lower() != city.lower()])
        expected = rng_planted.uniform(ctc_min, ctc_max)
        rec = _make_candidate_record(
            cid, rng_planted, role_family, title, industry, other_city,
            willing_to_relocate=True,
            current_ctc=expected * 0.85, expected_ctc=expected,
            notice_days=min(notice_max, 30), total_exp=max(exp_min + 0.5, 3.5),
            skills=list(dict.fromkeys(musts + nices)),
            exp_skills=list(dict.fromkeys(musts)),
        )
        candidates.append(rec)
        near_miss_ids.append(cid)
        if req.city is not None:
            planted_flags[cid] = ["Location"]

        ground_truth[bid] = {
            "good_ids": good_ids,
            "near_miss_ids": near_miss_ids,
            "planted_flags": planted_flags,
        }

    # 2. Background noise pool to reach exactly 600 CVs (300 background CVs)
    families = list(ROLE_TEMPLATES.keys())
    while len(candidates) < 600:
        cid = next_id()
        fam = rng_bg.choice(families)
        tpl = ROLE_TEMPLATES[fam]
        title = rng_bg.choice(tpl["titles"])
        industry = rng_bg.choice(["FMCG", "Pharma", "Manufacturing", "Logistics", "IT / Software", "Retail", "BFSI", "Automotive", "E-commerce", "Healthcare"])
        city = rng_bg.choice(CITIES)
        reloc = rng_bg.random() < 0.25
        exp = round(rng_bg.uniform(1.5, 11.5), 1)
        expected = round(rng_bg.uniform(4.5, 22.0), 1)
        current = round(max(2.5, expected * rng_bg.uniform(0.75, 0.92)), 1)
        notice = rng_bg.choice([0, 15, 30, 45, 60, 90])
        chosen_skills = rng_bg.sample(tpl["skills"], k=min(len(tpl["skills"]), rng_bg.randint(2, 4)))
        rec = _make_candidate_record(
            cid, rng_bg, fam, title, industry, city,
            willing_to_relocate=reloc,
            current_ctc=current, expected_ctc=expected,
            notice_days=notice, total_exp=exp,
            skills=chosen_skills, exp_skills=chosen_skills,
            date_gap=(rng_bg.random() < 0.08),
        )
        candidates.append(rec)

    # 3. Embed + write SQLite database cleanly
    embedded_count = _embed_and_write_candidates(candidates, db_path=db_path, compute_embeddings=compute_embeddings)

    gt_path = ROOT / "data" / "ground_truth.json"
    gt_payload = {
        "seed_background": 42,
        "seed_planted": 2026,
        "total_candidates": len(candidates),
        "embedded_count": embedded_count,
        "briefs": ground_truth,
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


# ---------------------------------------------------------------------------
# Held-out v2 dataset (separate seed 9901, paraphrased wording — NOT tuned!)
# ---------------------------------------------------------------------------

HOLDOUT_V2_PROFILES: Dict[str, Dict[str, object]] = {
    "V01": {
        "role_family": "sales",
        "title": "Regional Channel Lead",
        "industry": "Consumer Packaged Goods",
        "city": "Surat",
        "exp_range": (6.2, 8.5),
        "ctc_range": (10.5, 13.8),
        "notice_max": 45,
        "good_summary": "Regional Channel Lead driving secondary volumes via stockist networks across Gujarat.",
        "good_skills": "stockist network, channel partner onboarding, organized retail chains, territory growth",
        "good_exp": "Managed 55 regional stockists and dealer schemes; grew big-box supermarket accounts across South Gujarat.",
        "distractor_exp": "Handled telesales renewals and inbound customer queries from office desk.",
    },
    "V02": {
        "role_family": "accounts",
        "title": "Finance Manager",
        "industry": "Digital Payments / FinTech",
        "city": "Kochi",
        "exp_range": (7.2, 10.5),
        "ctc_range": (13.5, 17.5),
        "notice_max": 60,
        "good_summary": "Finance Manager experienced in monthly book closure and board-level financial decks.",
        "good_skills": "financial close, statutory audit, MIS reporting, regulatory filings, treasury",
        "good_exp": "Closed monthly and annual books for a payments platform; led external statutory audits and executive MIS reporting.",
        "distractor_exp": "Processed vendor invoices and petty cash reimbursements for branch office.",
    },
    "V03": {
        "role_family": "it_support",
        "title": "Service Desk Analyst",
        "industry": "Cloud SaaS",
        "city": "Chandigarh",
        "exp_range": (2.2, 4.0),
        "ctc_range": (6.0, 7.2),
        "notice_max": 0,
        "good_summary": "Service Desk Analyst specializing in employee endpoint triage and identity administration.",
        "good_skills": "Active Directory, ServiceNow, Jira, endpoint troubleshooting, SSO",
        "good_exp": "Administered user identities in Active Directory and cleared 95% of L1/L2 Jira and ServiceNow tickets within SLA.",
        "distractor_exp": "Built marketing landing pages using HTML and graphic design tools.",
    },
    "V04": {
        "role_family": "quality",
        "title": "Quality Control Engineer",
        "industry": "Medical Devices",
        "city": "Lucknow",
        "exp_range": (4.2, 6.8),
        "ctc_range": (7.2, 9.4),
        "notice_max": 30,
        "good_summary": "Quality Control Engineer ensuring sterile device compliance and deviation closure.",
        "good_skills": "root cause analysis, CAPA, ISO 9001, internal audits, defect containment",
        "good_exp": "Owned non-conformance investigations, CAPA closure timelines, root cause analysis, and ISO 9001 plant audits.",
        "distractor_exp": "Scheduled dispatch trucks and prepared daily attendance rosters.",
    },
    "V05": {
        "role_family": "supply_chain",
        "title": "Logistics Coordinator",
        "industry": "Third-Party Logistics (3PL)",
        "city": "Thane",
        "exp_range": (3.2, 5.5),
        "ctc_range": (6.8, 8.9),
        "notice_max": 30,
        "good_summary": "Logistics Coordinator coordinating multi-modal shipments and warehouse dispatch slots.",
        "good_skills": "freight forwarding, WMS, demand planning, lane scheduling, customs docs",
        "good_exp": "Coordinated port freight forwarding, inbound/outbound WMS dock operations, and weekly demand planning forecasts.",
        "distractor_exp": "Maintained office stationery orders and front-desk visitor logs.",
    },
}


def generate_holdout_v2_dataset(
    db_path: str | Path | None = None,
    compute_embeddings: bool = True,
) -> Dict[str, object]:
    """Generate a separate held-out evaluation pool (seed 9901, paraphrased wording)."""
    rng = random.Random(9901)
    target_db = Path(db_path) if db_path is not None else (ROOT / "data" / "holdout_v2.db")
    briefs = json.loads((ROOT / "data" / "briefs_holdout_v2.json").read_text(encoding="utf-8"))

    candidates: List[Dict[str, object]] = []
    ground_truth: Dict[str, Dict[str, object]] = {}
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"HV2-{counter:04d}"

    for brief in briefs:
        bid = brief["id"]
        prof = HOLDOUT_V2_PROFILES[bid]
        good_ids: List[str] = []
        near_miss_ids: List[str] = []
        planted_flags: Dict[str, List[str]] = {}
        lo_e, hi_e = prof["exp_range"]  # type: ignore[misc]
        lo_c, hi_c = prof["ctc_range"]  # type: ignore[misc]
        nmax = int(prof["notice_max"])  # type: ignore[arg-type]
        city = str(prof["city"])
        title = str(prof["title"])

        # 6 known-good candidates per brief with paraphrased phrasing
        for _ in range(6):
            cid = next_id()
            exp = round(rng.uniform(lo_e, hi_e), 1)
            ctc = round(rng.uniform(lo_c, hi_c), 1)
            cur = round(max(2.0, ctc * rng.uniform(0.76, 0.89)), 1)
            notice = rng.choice([0, min(15, nmax), nmax]) if nmax > 0 else 0
            cv_lines = [
                {"line_no": 1, "section": "summary", "text": str(prof["good_summary"])},
                {"line_no": 2, "section": "skills", "text": f"Capabilities: {prof['good_skills']}."},
                {"line_no": 3, "section": "experience", "text": f"{title} at {rng.choice(COMPANIES)} (Feb 2022 - Present): {prof['good_exp']}"},
                {"line_no": 4, "section": "experience", "text": f"Associate at {rng.choice(COMPANIES)} (Jan 2019 - Jan 2022): Delivered quarterly KPIs and stakeholder updates."},
                {"line_no": 5, "section": "education", "text": f"Bachelor's Degree, Demo Institute ({rng.randint(2012, 2020)})."},
            ]
            candidates.append({
                "id": cid,
                "synthetic_name": _make_name(rng),
                "city": city,
                "willing_to_relocate": 0,
                "current_ctc_lpa": cur,
                "expected_ctc_lpa": ctc,
                "notice_days": notice,
                "total_exp_years": exp,
                "current_title": title,
                "skills": [s.strip() for s in str(prof["good_skills"]).split(",")],
                "cv_lines": cv_lines,
                "cv_text": "\n".join(ln["text"] for ln in cv_lines),
            })
            good_ids.append(cid)

        # 6 distractor / near-miss candidates per brief (3 wrong focus, 1 notice+20, 1 ctc+8%, 1 reloc)
        for _ in range(3):
            cid = next_id()
            exp = round(rng.uniform(lo_e, hi_e), 1)
            ctc = round(rng.uniform(lo_c, hi_c), 1)
            cv_lines = [
                {"line_no": 1, "section": "summary", "text": f"{title} with general coordination background in {city}."},
                {"line_no": 2, "section": "skills", "text": "Capabilities: email coordination, spreadsheets, status calls."},
                {"line_no": 3, "section": "experience", "text": f"Coordinator at {rng.choice(COMPANIES)} (Jan 2021 - Present): {prof['distractor_exp']}"},
                {"line_no": 4, "section": "education", "text": f"Bachelor's Degree, Demo Institute ({rng.randint(2012, 2020)})."},
            ]
            candidates.append({
                "id": cid,
                "synthetic_name": _make_name(rng),
                "city": city,
                "willing_to_relocate": 0,
                "current_ctc_lpa": round(ctc * 0.85, 1),
                "expected_ctc_lpa": ctc,
                "notice_days": nmax,
                "total_exp_years": exp,
                "current_title": title,
                "skills": ["coordination", "spreadsheets"],
                "cv_lines": cv_lines,
                "cv_text": "\n".join(ln["text"] for ln in cv_lines),
            })
            near_miss_ids.append(cid)

        # 1 notice mismatch (+20d), 1 ctc (+8%), 1 relocation
        for kind in ("notice", "ctc", "reloc"):
            cid = next_id()
            exp = round(rng.uniform(lo_e, hi_e), 1)
            ctc = round(hi_c * 1.08, 1) if kind == "ctc" else round(rng.uniform(lo_c, hi_c), 1)
            notice = nmax + 20 if kind == "notice" else nmax
            cand_city = rng.choice([c for c in CITIES if c.lower() != city.lower()]) if kind == "reloc" else city
            cv_lines = [
                {"line_no": 1, "section": "summary", "text": str(prof["good_summary"])},
                {"line_no": 2, "section": "skills", "text": f"Capabilities: {prof['good_skills']}."},
                {"line_no": 3, "section": "experience", "text": f"{title} at {rng.choice(COMPANIES)} (Feb 2022 - Present): {prof['good_exp']}"},
                {"line_no": 4, "section": "education", "text": f"Bachelor's Degree, Demo Institute ({rng.randint(2012, 2020)})."},
            ]
            candidates.append({
                "id": cid,
                "synthetic_name": _make_name(rng),
                "city": cand_city,
                "willing_to_relocate": 1 if kind == "reloc" else 0,
                "current_ctc_lpa": round(ctc * 0.85, 1),
                "expected_ctc_lpa": ctc,
                "notice_days": notice,
                "total_exp_years": exp,
                "current_title": title,
                "skills": [s.strip() for s in str(prof["good_skills"]).split(",")],
                "cv_lines": cv_lines,
                "cv_text": "\n".join(ln["text"] for ln in cv_lines),
            })
            near_miss_ids.append(cid)
            flag_map = {"notice": "Notice mismatch", "ctc": "CTC out of band", "reloc": "Location"}
            planted_flags[cid] = [flag_map[kind]]

        ground_truth[bid] = {
            "good_ids": good_ids,
            "near_miss_ids": near_miss_ids,
            "planted_flags": planted_flags,
        }

    # Add 140 background noise CVs (total = 200 CVs in separate holdout_v2 pool)
    families = list(ROLE_TEMPLATES.keys())
    while len(candidates) < 200:
        cid = next_id()
        fam = rng.choice(families)
        tpl = ROLE_TEMPLATES[fam]
        chosen_skills = rng.sample(tpl["skills"], k=min(len(tpl["skills"]), rng.randint(2, 3)))
        rec = _make_candidate_record(
            cid, rng, fam, rng.choice(tpl["titles"]),
            rng.choice(["FMCG", "Pharma", "Manufacturing", "Logistics", "IT / Software", "Retail", "BFSI", "Healthcare"]),
            rng.choice(CITIES),
            willing_to_relocate=(rng.random() < 0.25),
            current_ctc=round(rng.uniform(4.0, 16.0), 1),
            expected_ctc=round(rng.uniform(5.0, 20.0), 1),
            notice_days=rng.choice([0, 15, 30, 45, 60, 90]),
            total_exp=round(rng.uniform(1.5, 10.5), 1),
            skills=chosen_skills, exp_skills=chosen_skills,
        )
        candidates.append(rec)

    embedded_count = _embed_and_write_candidates(candidates, db_path=target_db, compute_embeddings=compute_embeddings)
    gt_path = ROOT / "data" / "ground_truth_holdout_v2.json"
    gt_payload = {
        "seed": 9901,
        "total_candidates": len(candidates),
        "embedded_count": embedded_count,
        "briefs": ground_truth,
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


# ---------------------------------------------------------------------------
# Held-out v3 dataset: flags UNCORRELATED with relevance (seed 7703)
# ---------------------------------------------------------------------------

HOLDOUT_V3_PROFILES: Dict[str, Dict[str, object]] = {
    "U01": {
        "title": "Area Sales Manager",
        "city": "Ahmedabad",
        "exp_range": (5.2, 8.0),
        "ctc_range": (9.5, 12.8),
        "notice_max": 45,
        "good_summary": "Area Sales Manager scaling packaged consumer goods through dealer networks.",
        "good_skills": "retail stockists, dealer schemes, primary sales, channel growth",
        "good_exp": "Managed 48 FMCG retail stockists and seasonal dealer schemes across Gujarat.",
        "wrong_title": "Inside Sales Manager",
        "wrong_summary": "Area Sales Manager focused on enterprise SaaS software subscriptions.",
        "wrong_skills": "cloud CRM, outbound demos, SaaS renewals, enterprise proposals",
        "wrong_exp": "Closed annual B2B cloud software licenses and managed inside sales SDRs for tech accounts.",
    },
    "U02": {
        "title": "Finance Manager",
        "city": "Pune",
        "exp_range": (6.2, 9.5),
        "ctc_range": (12.5, 15.8),
        "notice_max": 30,
        "good_summary": "Finance Manager leading financial close and statutory compliance in financial services.",
        "good_skills": "financial close, tax filings, external audits, NBFC compliance",
        "good_exp": "Owned month-end financial close, quarterly tax filings, and external audits for a BFSI lender.",
        "wrong_title": "Finance Manager",
        "wrong_summary": "Finance Manager specializing in real-estate project budgeting and site billing.",
        "wrong_skills": "construction billing, site cashflow, RERA docs, contractor invoices",
        "wrong_exp": "Reviewed civil contractor invoices, land lease schedules, and construction project costings.",
    },
    "U03": {
        "title": "HR Business Partner",
        "city": "Bengaluru",
        "exp_range": (5.2, 8.5),
        "ctc_range": (10.5, 13.8),
        "notice_max": 60,
        "good_summary": "HR Business Partner partnering with engineering teams on culture and compliance.",
        "good_skills": "employee relations, onboarding, statutory compliance, policy rollouts",
        "good_exp": "Led employee relations, tech onboarding, and labor law compliance for a 300-person software product org.",
        "wrong_title": "HR Business Partner",
        "wrong_summary": "HR Business Partner supporting factory shift labor and union settlements.",
        "wrong_skills": "canteen ops, shift rosters, factory welfare, contract labor billing",
        "wrong_exp": "Managed blue-collar shift attendance, canteen vendors, and plant safety committees.",
    },
    "U04": {
        "title": "IT Support Engineer",
        "city": "Chennai",
        "exp_range": (3.2, 5.8),
        "ctc_range": (6.2, 8.8),
        "notice_max": 30,
        "good_summary": "IT Support Engineer running workplace endpoint and cloud identity support.",
        "good_skills": "laptop support, cloud access, identity administration, SSO, endpoint ops",
        "good_exp": "Resolved laptop hardware/OS tickets, provisioned cloud access, and managed SSO identity issues for SaaS staff.",
        "wrong_title": "IT Support Engineer",
        "wrong_summary": "IT Support Engineer maintaining industrial PLC controllers and warehouse scanners.",
        "wrong_skills": "PLC wiring, barcode printers, CCTV NVR, floor cabling",
        "wrong_exp": "Installed CCTV cameras, pulled CAT6 floor cabling, and repaired conveyor barcode printers.",
    },
    "U05": {
        "title": "Supply Chain Manager",
        "city": "Hyderabad",
        "exp_range": (6.2, 9.0),
        "ctc_range": (13.5, 16.8),
        "notice_max": 45,
        "good_summary": "Supply Chain Manager optimizing retail replenishment and carrier schedules.",
        "good_skills": "inventory planning, vendor contracts, freight scheduling, retail distribution",
        "good_exp": "Owned store inventory planning, annual vendor contracts, and multi-lane freight scheduling for retail hubs.",
        "wrong_title": "Supply Chain Manager",
        "wrong_summary": "Supply Chain Manager sourcing clinical lab reagents for research hospitals.",
        "wrong_skills": "cold-chain pharma, lab reagents, clinical kits, hospital tenders",
        "wrong_exp": "Procured cryogenic lab reagents and scheduled clinical trial sample kits across diagnostic centers.",
    },
}


def generate_holdout_v3_dataset(
    db_path: str | Path | None = None,
    compute_embeddings: bool = True,
) -> Dict[str, object]:
    """Generate v3 test set (seed 7703) where flags are UNCORRELATED with relevance.

    Per brief:
      - 6 GOOD candidates: 3 clean (0 flags) + 3 with soft-margin flag (notice +15d, CTC +7%, or reloc).
      - 6 NEAR-MISS candidates: ALL 6 have ZERO flags (within every constraint!), just wrong domain/function.
      - Plus 140 background noise CVs (total = 200 CVs).
    """
    rng = random.Random(7703)
    target_db = Path(db_path) if db_path is not None else (ROOT / "data" / "holdout_v3.db")
    briefs = json.loads((ROOT / "data" / "briefs_holdout_v3.json").read_text(encoding="utf-8"))

    candidates: List[Dict[str, object]] = []
    ground_truth: Dict[str, Dict[str, object]] = {}
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"HV3-{counter:04d}"

    for brief in briefs:
        bid = brief["id"]
        prof = HOLDOUT_V3_PROFILES[bid]
        lo_e, hi_e = prof["exp_range"]  # type: ignore[misc]
        lo_c, hi_c = prof["ctc_range"]  # type: ignore[misc]
        nmax = int(prof["notice_max"])  # type: ignore[arg-type]
        city = str(prof["city"])
        title = str(prof["title"])

        good_ids: List[str] = []
        near_miss_ids: List[str] = []
        planted_flags: Dict[str, List[str]] = {}

        # 6 GOOD candidates: 3 clean + 3 carrying soft-margin flags
        flag_kinds = [None, None, None, "notice", "ctc", "reloc"]
        for fk in flag_kinds:
            cid = next_id()
            exp = round(rng.uniform(lo_e, hi_e), 1)
            ctc = round(hi_c * 1.08, 1) if fk == "ctc" else round(rng.uniform(lo_c, hi_c), 1)
            notice = nmax + 15 if fk == "notice" else max(0, min(nmax, rng.choice([15, 30, nmax])))
            cand_city = rng.choice([c for c in CITIES if c.lower() != city.lower()]) if fk == "reloc" else city
            cv_lines = [
                {"line_no": 1, "section": "summary", "text": str(prof["good_summary"])},
                {"line_no": 2, "section": "skills", "text": f"Key skills: {prof['good_skills']}."},
                {"line_no": 3, "section": "experience", "text": f"{title} at {rng.choice(COMPANIES)} (Jan 2022 - Present): {prof['good_exp']}"},
                {"line_no": 4, "section": "experience", "text": f"Senior Executive at {rng.choice(COMPANIES)} (Jan 2019 - Dec 2021): Consistently met quarterly operational KPIs."},
                {"line_no": 5, "section": "education", "text": f"Bachelor's Degree, Demo University ({rng.randint(2012, 2020)})."},
            ]
            candidates.append({
                "id": cid,
                "synthetic_name": _make_name(rng),
                "city": cand_city,
                "willing_to_relocate": 1 if fk == "reloc" else 0,
                "current_ctc_lpa": round(max(2.0, ctc * 0.85), 1),
                "expected_ctc_lpa": ctc,
                "notice_days": notice,
                "total_exp_years": exp,
                "current_title": title,
                "skills": [s.strip() for s in str(prof["good_skills"]).split(",")],
                "cv_lines": cv_lines,
                "cv_text": "\n".join(ln["text"] for ln in cv_lines),
            })
            good_ids.append(cid)
            if fk is not None:
                planted_flags[cid] = [{"notice": "Notice mismatch", "ctc": "CTC out of band", "reloc": "Location"}[fk]]

        # 6 WRONG-DOMAIN NEAR-MISS candidates: ALL clean (0 flags, right city/CTC/notice/exp!)
        for _ in range(6):
            cid = next_id()
            exp = round(rng.uniform(lo_e, hi_e), 1)
            ctc = round(rng.uniform(lo_c, hi_c), 1)
            notice = max(0, min(nmax, rng.choice([0, 15, nmax])))
            w_title = str(prof["wrong_title"])
            cv_lines = [
                {"line_no": 1, "section": "summary", "text": str(prof["wrong_summary"])},
                {"line_no": 2, "section": "skills", "text": f"Key skills: {prof['wrong_skills']}."},
                {"line_no": 3, "section": "experience", "text": f"{w_title} at {rng.choice(COMPANIES)} (Jan 2022 - Present): {prof['wrong_exp']}"},
                {"line_no": 4, "section": "experience", "text": f"Associate at {rng.choice(COMPANIES)} (Jan 2019 - Dec 2021): Delivered annual targets on schedule."},
                {"line_no": 5, "section": "education", "text": f"Bachelor's Degree, Demo University ({rng.randint(2012, 2020)})."},
            ]
            candidates.append({
                "id": cid,
                "synthetic_name": _make_name(rng),
                "city": city,
                "willing_to_relocate": 0,
                "current_ctc_lpa": round(max(2.0, ctc * 0.85), 1),
                "expected_ctc_lpa": ctc,
                "notice_days": notice,
                "total_exp_years": exp,
                "current_title": w_title,
                "skills": [s.strip() for s in str(prof["wrong_skills"]).split(",")],
                "cv_lines": cv_lines,
                "cv_text": "\n".join(ln["text"] for ln in cv_lines),
            })
            near_miss_ids.append(cid)

        ground_truth[bid] = {
            "good_ids": good_ids,
            "near_miss_ids": near_miss_ids,
            "planted_flags": planted_flags,
        }

    # 140 background noise CVs (total = 200)
    families = list(ROLE_TEMPLATES.keys())
    while len(candidates) < 200:
        cid = next_id()
        fam = rng.choice(families)
        tpl = ROLE_TEMPLATES[fam]
        chosen_skills = rng.sample(tpl["skills"], k=min(len(tpl["skills"]), rng.randint(2, 3)))
        rec = _make_candidate_record(
            cid, rng, fam, rng.choice(tpl["titles"]),
            rng.choice(["FMCG", "Pharma", "Manufacturing", "Logistics", "IT / Software", "Retail", "BFSI", "Healthcare"]),
            rng.choice(CITIES),
            willing_to_relocate=(rng.random() < 0.25),
            current_ctc=round(rng.uniform(4.0, 16.0), 1),
            expected_ctc=round(rng.uniform(5.0, 20.0), 1),
            notice_days=rng.choice([0, 15, 30, 45, 60, 90]),
            total_exp=round(rng.uniform(1.5, 10.5), 1),
            skills=chosen_skills, exp_skills=chosen_skills,
        )
        candidates.append(rec)

    embedded_count = _embed_and_write_candidates(candidates, db_path=target_db, compute_embeddings=compute_embeddings)
    gt_path = ROOT / "data" / "ground_truth_holdout_v3.json"
    gt_payload = {
        "seed": 7703,
        "total_candidates": len(candidates),
        "embedded_count": embedded_count,
        "briefs": ground_truth,
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


if __name__ == "__main__":
    s1 = generate_dataset()
    print(f"Generated {s1['total_candidates']} CVs ({s1['embedded_count']} embedded) -> data/prototype.db")
    s2 = generate_holdout_v2_dataset()
    print(f"Generated {s2['total_candidates']} holdout-v2 CVs ({s2['embedded_count']} embedded) -> data/holdout_v2.db")
    s3 = generate_holdout_v3_dataset()
    print(f"Generated {s3['total_candidates']} holdout-v3 CVs ({s3['embedded_count']} embedded) -> data/holdout_v3.db")
