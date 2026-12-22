"""Rule-based 'verify on call' flags (Section 3.6)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

from .parser import BriefRequirement

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Matches date spans like "Jan 2020 - Mar 2022" or "2019 - Present" in experience lines.
DATE_SPAN_RE = re.compile(
    r"(?i)(?:(?P<sm>jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?P<sy>20\d{2}|19\d{2})"
    r"\s*(?:-|–|to)\s*"
    r"(?:(?P<em_present>present|current|till\s*date)|(?:(?P<em>jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?P<ey>20\d{2}|19\d{2}))"
)


def _to_month_index(year: int, month: Optional[int]) -> int:
    return year * 12 + (month if month is not None else 6)


def detect_date_gap_months(cv_lines: Sequence[Dict[str, object]], current_year: int = 2026, current_month: int = 12) -> int:
    """Return the largest gap in months between consecutive roles in `experience` lines."""
    spans: List[tuple[int, int]] = []
    for line in cv_lines:
        if line.get("section") != "experience":
            continue
        text = str(line.get("text", ""))
        for m in DATE_SPAN_RE.finditer(text):
            sm_raw = m.group("sm")
            sy = int(m.group("sy"))
            start_idx = _to_month_index(sy, MONTH_MAP[sm_raw.lower()[:3]] if sm_raw else 1)
            if m.group("em_present"):
                end_idx = _to_month_index(current_year, current_month)
            else:
                em_raw = m.group("em")
                ey = int(m.group("ey"))
                end_idx = _to_month_index(ey, MONTH_MAP[em_raw.lower()[:3]] if em_raw else 12)
            if end_idx >= start_idx:
                spans.append((start_idx, end_idx))

    if len(spans) < 2:
        return 0
    spans.sort(key=lambda x: x[0])
    max_gap = 0
    prev_end = spans[0][1]
    for start_idx, end_idx in spans[1:]:
        if start_idx > prev_end:
            gap = start_idx - prev_end
            if gap > max_gap:
                max_gap = gap
        if end_idx > prev_end:
            prev_end = end_idx
    return max_gap


def _term_in_text(term: str, text: str) -> bool:
    tl = term.strip().lower()
    if not tl:
        return False
    low = text.lower()
    return bool(re.search(rf"\b{re.escape(tl)}\b", low)) or (len(tl) >= 3 and tl in low)


def compute_flags(
    candidate: Dict[str, object],
    cv_lines: Sequence[Dict[str, object]],
    req: BriefRequirement,
) -> List[Dict[str, str]]:
    """Compute all deterministic verify-on-call flags with plain-language reasons."""
    flags: List[Dict[str, str]] = []

    notice_days = int(candidate.get("notice_days", 0))
    if req.notice_days_max is not None and notice_days > req.notice_days_max:
        flags.append({
            "type": "Notice mismatch",
            "reason": f"Notice period is {notice_days} days, above the brief limit of {req.notice_days_max} days.",
        })

    expected_ctc = float(candidate.get("expected_ctc_lpa", 0.0))
    if req.ctc_max_lpa is not None:
        band_max = max(req.ctc_min_lpa, req.ctc_max_lpa) if req.ctc_min_lpa is not None else req.ctc_max_lpa
        if expected_ctc > band_max:
            flags.append({
                "type": "CTC out of band",
                "reason": f"Expected CTC ({expected_ctc:.1f} LPA) is above the band max ({band_max:.1f} LPA).",
            })

    gap_months = detect_date_gap_months(cv_lines)
    if gap_months > 6:
        flags.append({
            "type": "Date gap",
            "reason": f"Detected a {gap_months}-month gap between roles in experience history.",
        })

    title = str(candidate.get("current_title", ""))
    total_exp = float(candidate.get("total_exp_years", 0.0))
    if re.search(r"\b(senior|sr\.?|head|lead|director)\b", title, re.IGNORECASE) and total_exp < 3.0:
        flags.append({
            "type": "Title vs tenure",
            "reason": f"Current title is '{title}' with only {total_exp:.1f} years total experience.",
        })

    # Unsupported claim: must-have appears in `skills` section but in NO `experience` line.
    skills_text = " \n ".join(str(l.get("text", "")) for l in cv_lines if l.get("section") == "skills")
    exp_text = " \n ".join(str(l.get("text", "")) for l in cv_lines if l.get("section") == "experience")
    unsupported_terms: List[str] = []
    for must in req.must_have:
        if _term_in_text(must, skills_text) and not _term_in_text(must, exp_text):
            unsupported_terms.append(must)
    if unsupported_terms:
        joined = ", ".join(unsupported_terms)
        flags.append({
            "type": "Unsupported claim",
            "reason": f"Must-have skill(s) listed in skills only, not backed by any experience line: {joined}.",
        })

    cand_city = str(candidate.get("city", "")).strip()
    if req.city is not None and cand_city.lower() != req.city.strip().lower():
        reloc = bool(candidate.get("willing_to_relocate", 0))
        reloc_note = "willing to relocate stated — confirm on call" if reloc else "willingness to relocate not stated"
        flags.append({
            "type": "Location",
            "reason": f"Candidate is in {cand_city}, brief is for {req.city} ({reloc_note}).",
        })

    return flags
