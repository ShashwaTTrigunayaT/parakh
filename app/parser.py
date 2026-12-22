"""Stage 1 Brief Parser: LLM with JSON schema + validation + 1 retry + rule-based fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .redact import RedactionResult, redact_text

# ---------------------------------------------------------------------------
# Fixed template questions (Section 3.1: predictable, no free generation)
# ---------------------------------------------------------------------------

MISSING_QUESTION_TEMPLATES: Dict[str, str] = {
    "title": "What is the exact job title for this role?",
    "industry": "Which industry or sector background should the candidate come from?",
    "city": "Which city (or cities) is this role based in, and is relocation acceptable?",
    "experience_years_min": "What is the minimum years of relevant experience required?",
    "must_have": "Which skills or experiences are strict must-haves for this role?",
    "ctc_band": "What is the approved annual CTC budget range (min and max in LPA)?",
    "ctc_min_lpa": "What is the minimum annual CTC budgeted for this role (in LPA)?",
    "ctc_max_lpa": "What is the maximum annual CTC budgeted for this role (in LPA)?",
    "notice_days_max": "What is the maximum acceptable notice period (in days)?",
    "team size": "What is the team size this role manages?",
    "sales targets": "What are the expected sales targets or quota for this role?",
    "reporting structure": "Who does this role report to?",
}

CONFLICT_QUESTION_TEMPLATES: Dict[str, str] = {
    "ctc_range_inverted": "The stated CTC minimum is higher than the maximum—what is the correct LPA budget range?",
    "multiple_ctc_bands": "More than one CTC range appears in the brief—which LPA budget band is approved?",
    "fresher_vs_experience": "The brief mentions both fresher/entry-level and multi-year experience—what is the actual minimum experience needed?",
    "immediate_vs_notice": "The brief asks for both an immediate joiner and a longer notice period—what is the true maximum notice period in days?",
    "multiple_cities": "More than one city is listed as required—is this role open to any of those cities or restricted to a single primary location?",
    "unrealistic_ctc_experience": "The budget appears unusually low or high for the stated experience—please confirm the approved CTC band.",
}

# ---------------------------------------------------------------------------
# Pydantic schema (Section 3.1)
# ---------------------------------------------------------------------------


class BriefRequirement(BaseModel):
    """Structured representation of a client brief."""

    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    industry: Optional[str] = None
    city: Optional[str] = None
    experience_years_min: Optional[float] = Field(default=None, ge=0, le=50)
    must_have: List[str] = Field(default_factory=list)
    nice_to_have: List[str] = Field(default_factory=list)
    ctc_min_lpa: Optional[float] = Field(default=None, ge=0, le=500)
    ctc_max_lpa: Optional[float] = Field(default=None, ge=0, le=500)
    notice_days_max: Optional[int] = Field(default=None, ge=0, le=365)
    missing: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)

    @field_validator("title", "industry", "city", mode="before")
    @classmethod
    def _clean_optional_str(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s if s else None

    @field_validator("must_have", "nice_to_have", "missing", "conflicts", mode="before")
    @classmethod
    def _clean_str_list(cls, v: Any) -> List[str]:
        if v is None:
            return []
        if not isinstance(v, list):
            return [str(v).strip()] if str(v).strip() else []
        seen = set()
        out: List[str] = []
        for item in v:
            text = str(item).strip()
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                out.append(text)
        return out


class ClientQuestion(BaseModel):
    """Deterministic template question tied to a missing field or conflict."""

    kind: str  # "missing" or "conflict"
    field: str
    question: str


class ParsedBriefResult(BaseModel):
    """Complete output of Stage 1 brief parsing."""

    requirement: BriefRequirement
    questions: List[ClientQuestion]
    parser_mode: str  # "llm_groq", "llm_anthropic", or "rule_based"
    redaction: Dict[str, Any]
    warnings: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Lookup tables for rule-based fallback
# ---------------------------------------------------------------------------

CITY_ALIASES: Dict[str, str] = {
    "mumbai": "Mumbai",
    "navi mumbai": "Navi Mumbai",
    "thane": "Thane",
    "pune": "Pune",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "chennai": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "ncr": "Delhi NCR",
    "delhi ncr": "Delhi NCR",
    "noida": "Noida",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "kolkata": "Kolkata",
    "ahmedabad": "Ahmedabad",
    "jaipur": "Jaipur",
    "indore": "Indore",
    "surat": "Surat",
    "vadodara": "Vadodara",
    "nagpur": "Nagpur",
    "chandigarh": "Chandigarh",
    "coimbatore": "Coimbatore",
    "kochi": "Kochi",
    "lucknow": "Lucknow",
}

INDUSTRY_PATTERNS: List[Tuple[str, str]] = [
    (r"\bfmcg\b|\bconsumer goods\b", "FMCG"),
    (r"\bpharma(?:ceutical)?s?\b", "Pharma"),
    (r"\blogistics\b|\bfreight\b|\b3pl\b|\bwarehous(?:e|ing)\b", "Logistics"),
    (r"\bsupply chain\b(?!\s+(?:manager|lead|head|coordinator|analyst|executive|specialist)\b)", "Supply Chain"),
    (r"\be-?commerce\b|\bd2c\b", "E-commerce"),
    (r"\bretail\b", "Retail"),
    (r"\bbfsi\b|\bbanking\b|\bfinancial services\b|\bfintech\b|\bnbcf\b|\bnbfc\b", "BFSI"),
    (r"\bhealthcare\b|\bhospital\b", "Healthcare"),
    (r"\bautomotive\b|\bauto\s+components?\b", "Automotive"),
    (r"(?<!lean\s)\bmanufacturing\b", "Manufacturing"),
    (r"\bit\s+services\b|\bsaas\b|\bsoftware\b|\btech(?:nology)?\b", "IT / Software"),
    (r"\btelecom\b", "Telecom"),
    (r"\bconstruction\b|\breal estate\b|\binfra(?:structure)?\b", "Construction / Infra"),
]

GENERIC_FACILITY_PATTERNS: List[Tuple[str, str]] = [
    (r"\bfactory\b|\bplant\b", "Manufacturing"),
]

KNOWN_TITLES: List[str] = [
    "Regional Sales Manager",
    "Area Sales Manager",
    "Territory Sales Manager",
    "Sales Manager",
    "Key Account Manager",
    "Business Development Manager",
    "Accounts Manager",
    "Senior Accountant",
    "Accountant",
    "Finance Manager",
    "HR Business Partner",
    "HR Manager",
    "Talent Acquisition Specialist",
    "Operations Manager",
    "Plant Operations Lead",
    "IT Support Engineer",
    "Desktop Support Engineer",
    "Service Desk Analyst",
    "Quality Assurance Manager",
    "Quality Manager",
    "QA Engineer",
    "Quality Control Engineer",
    "Supply Chain Manager",
    "Procurement Manager",
    "Logistics Coordinator",
    "Warehouse Manager",
]

ROLE_SKILL_HINTS: List[str] = [
    "distributor management",
    "modern trade",
    "general trade",
    "channel sales",
    "b2b sales",
    "key account management",
    "primary sales",
    "secondary sales",
    "gst",
    "tds",
    "tally",
    "sap",
    "sap fico",
    "sap mm",
    "zoho books",
    "mis reporting",
    "reconciliation",
    "statutory audit",
    "payroll",
    "statutory compliance",
    "talent acquisition",
    "employee relations",
    "hris",
    "posh",
    "pf and esi",
    "shift scheduling",
    "lean manufacturing",
    "six sigma",
    "kaizen",
    "5s",
    "erp",
    "sla management",
    "active directory",
    "windows server",
    "office 365",
    "networking",
    "ticketing",
    "servicenow",
    "jira",
    "linux",
    "iso 9001",
    "qa/qc",
    "root cause analysis",
    "capa",
    "audit",
    "gmp",
    "inventory management",
    "vendor management",
    "demand planning",
    "warehouse management",
    "wms",
    "freight forwarding",
    "procurement",
    "excel",
    "power bi",
    "sql",
]

STOP_SKILL_FRAGMENTS = {
    "etc",
    "and more",
    "good communication",
    "strong communication",
    "team player",
    "self starter",
}

SALES_KEYWORDS = ("sales", "business development", "key account", "territory")

# ---------------------------------------------------------------------------
# Extraction helpers (rule-based fallback)
# ---------------------------------------------------------------------------


def _split_skill_list(raw: str) -> List[str]:
    # Stop at sentence endings or new labeled sections.
    raw = re.split(r"[.;\n]|(?:\b(?:nice|good)\s+to\s+have\b|\bpreferred\b|\bbonus\b|\bctc\b|\bbudget\b|\bnotice\b|\bexperience\b|\bexp\b|\blocation\b)", raw, maxsplit=1, flags=re.IGNORECASE)[0]
    parts = re.split(r",|\band\b|/|&", raw, flags=re.IGNORECASE)
    cleaned: List[str] = []
    seen = set()
    for part in parts:
        item = re.sub(r"^(?:strong|solid|hands-?on|proven|experience\s+(?:in|with)|knowledge\s+of|familiarity\s+with)\s+", "", part.strip(), flags=re.IGNORECASE)
        item = item.strip(" -:()[]")
        if not item or len(item) < 2 or len(item) > 60:
            continue
        low = item.lower()
        if low in STOP_SKILL_FRAGMENTS or low in seen:
            continue
        # Skip pure numeric/CTC/notice fragments.
        if re.fullmatch(r"[\d\s.\-+lpaLPAyrsyearsdaysmonths]+", item):
            continue
        seen.add(low)
        cleaned.append(item)
    return cleaned


def _extract_title(text: str) -> Optional[str]:
    low = text.lower()
    for title in sorted(KNOWN_TITLES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(title.lower())}\b", low):
            return title

    # Generic pattern: "Looking for / Hiring / Need [a/an] <Title> in/for/with/,"
    m = re.search(
        r"(?i)\b(?:looking\s+for|hiring|need|require|seeking)\s+(?:an?\s+|the\s+)?"
        r"([A-Za-z][A-Za-z /&\-]{2,40}?)(?=\s+(?:for|in|at|with|based|having|,|\.|\n|$))",
        text,
    )
    if m:
        candidate = m.group(1).strip(" -:,.")
        # Avoid capturing redacted tokens or generic nouns.
        if "[" not in candidate and not re.match(r"(?i)^(?:someone|somebody|anyone|candidate|person|resource)\b", candidate):
            return candidate
    return None


def _extract_industry(text: str) -> Optional[str]:
    best_pos: Optional[int] = None
    best_industry: Optional[str] = None
    for pattern, canonical in INDUSTRY_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m and (best_pos is None or m.start() < best_pos):
            best_pos = m.start()
            best_industry = canonical
    if best_industry is not None:
        return best_industry
    for pattern, canonical in GENERIC_FACILITY_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return canonical
    return None


def _extract_cities(text: str) -> List[str]:
    low = text.lower()
    found: List[Tuple[int, str]] = []
    seen_canonical = set()
    for alias in sorted(CITY_ALIASES.keys(), key=len, reverse=True):
        m = re.search(rf"\b{re.escape(alias)}\b", low)
        if m:
            canonical = CITY_ALIASES[alias]
            if canonical not in seen_canonical:
                # Avoid matching "Delhi" separately when "Delhi NCR" already matched.
                if canonical == "Delhi" and "Delhi NCR" in seen_canonical:
                    continue
                if canonical == "Delhi NCR" and "Delhi" in seen_canonical:
                    found = [(pos, c) for pos, c in found if c != "Delhi"]
                    seen_canonical.discard("Delhi")
                seen_canonical.add(canonical)
                found.append((m.start(), canonical))
    found.sort(key=lambda x: x[0])
    return [c for _, c in found]


def _extract_experience(text: str) -> Tuple[Optional[float], bool]:
    """Return (experience_years_min, mentions_fresher)."""
    mentions_fresher = bool(re.search(r"\bfresher(?:s)?\b|\bentry[- ]level\b|\b0\s*(?:yrs?|years?)\b", text, re.IGNORECASE))

    # Range: "5-8 years", "5 to 8 yrs"
    m_range = re.search(
        r"(?i)\b(\d+(?:\.\d+)?)\s*(?:to|–|-)\s*(\d+(?:\.\d+)?)\s*(?:\+\s*)?(?:yrs?|years?)\b",
        text,
    )
    if m_range:
        return float(m_range.group(1)), mentions_fresher

    # Minimum / plus: "5+ years", "min 5 years", "minimum 4 yrs", "at least 3 years"
    m_min = re.search(
        r"(?i)(?:\b(?:min(?:imum)?|at\s+least)\s+)?(\d+(?:\.\d+)?)\s*\+?\s*(?:yrs?|years?)(?:\s+(?:of\s+)?(?:exp(?:erience)?))?",
        text,
    )
    if m_min:
        return float(m_min.group(1)), mentions_fresher

    if mentions_fresher:
        return 0.0, True

    return None, False


def _extract_all_ctc_ranges(text: str) -> List[Tuple[float, float]]:
    """Find all explicit min-max CTC ranges in LPA so conflicting bands are caught."""
    matches = re.findall(
        r"(?i)(?:₹|rs\.?\s*|inr\s*)?\b(\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?|l)?\s*(?:to|–|-)\s*(?:₹|rs\.?\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?|l\b)",
        text,
    )
    seen = set()
    ranges: List[Tuple[float, float]] = []
    for lo, hi in matches:
        pair = (float(lo), float(hi))
        if pair not in seen:
            seen.add(pair)
            ranges.append(pair)
    return ranges


def _extract_ctc(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract (ctc_min_lpa, ctc_max_lpa)."""
    ranges = _extract_all_ctc_ranges(text)
    if ranges:
        return ranges[0]

    # Cap: "up to 12 LPA", "max 10 LPA", "budget 15 lakhs", "under 9 LPA"
    m_max = re.search(
        r"(?i)\b(?:up\s*to|upto|max(?:imum)?|budget|ctc|under|below)\s*(?:of\s+|is\s+|:\s*|-\s*)?(?:₹|rs\.?\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?|l\b)",
        text,
    )
    if m_max:
        return None, float(m_max.group(1))

    # Floor: "min 8 LPA", "above 6 LPA", "at least 7 LPA"
    m_min = re.search(
        r"(?i)\b(?:min(?:imum)?|above|from|at\s+least)\s*(?:₹|rs\.?\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?|l\b)",
        text,
    )
    if m_min:
        return float(m_min.group(1)), None

    # Standalone single figure: "10 LPA"
    m_single = re.search(r"(?i)(?:₹|rs\.?\s*|inr\s*)?\b(\d+(?:\.\d+)?)\s*(?:lpa|lakhs?|lacs?)\b", text)
    if m_single:
        val = float(m_single.group(1))
        return val, val

    # Raw annual INR figure: "800000", "8,00,000" (converted to LPA when between 1L and 5Cr)
    m_raw_inr = re.search(r"(?i)(?:ctc|salary|budget|package|pay)[^.\n]{0,20}?\b(\d{1,2},?\d{2},?\d{3}|\d{6,8})\b", text)
    if m_raw_inr:
        amount = float(m_raw_inr.group(1).replace(",", ""))
        if 100_000 <= amount <= 50_000_000:
            lpa = round(amount / 100_000, 2)
            return lpa, lpa

    return None, None


def _extract_notice(text: str) -> Tuple[Optional[int], bool]:
    """Return (notice_days_max, mentions_immediate)."""
    mentions_immediate = bool(re.search(r"\bimmediate\s*(?:joiner|joining|start)?\b", text, re.IGNORECASE))

    # Explicit months: "2 months notice", "notice up to 2 months"
    m_months = re.search(
        r"(?i)(?:notice(?:\s+period)?[^.\n]{0,20}?)?\b(\d+)\s*months?\s*(?:notice)?",
        text,
    )
    if m_months and re.search(r"(?i)notice|join", text[max(0, m_months.start() - 25): m_months.end() + 25]):
        return int(m_months.group(1)) * 30, mentions_immediate

    # Explicit days: "notice 60 days", "60 days notice", "max 45 days"
    m_days = re.search(
        r"(?i)(?:notice(?:\s+period)?[^.\n]{0,25}?)?\b(\d{1,3})\s*days?\b",
        text,
    )
    if m_days and re.search(r"(?i)notice|join|max|within|up\s*to", text[max(0, m_days.start() - 30): m_days.end() + 25]):
        return int(m_days.group(1)), mentions_immediate

    if mentions_immediate:
        return 0, True

    return None, False


def _extract_skills(text: str) -> Tuple[List[str], List[str]]:
    must_have: List[str] = []
    nice_to_have: List[str] = []

    # Labeled must-have section
    m_must = re.search(
        r"(?i)\b(?:must[- ]have(?:s)?|required(?:\s+skills)?|mandatory(?:\s+skills)?)\s*[:\-]\s*([^\n]+)",
        text,
    )
    if m_must:
        must_have.extend(_split_skill_list(m_must.group(1)))

    # Labeled nice-to-have section
    m_nice = re.search(
        r"(?i)\b(?:nice[- ]to[- ]have(?:s)?|good[- ]to[- ]have|preferred|bonus(?:\s+skills)?|plus)\s*[:\-]\s*([^\n]+)",
        text,
    )
    if m_nice:
        nice_to_have.extend(_split_skill_list(m_nice.group(1)))

    # Fallback inline skill hint matching if labeled sections weren't present.
    low = text.lower()
    existing_lower = {s.lower() for s in must_have} | {s.lower() for s in nice_to_have}

    # Capture clauses explicitly marked as nice-to-have even without a colon.
    nice_span_matches = list(
        re.finditer(
            r"(?i)\b(?:nice[- ]to[- ]have|good[- ]to[- ]have|preferred|is\s+a\s+plus|bonus)\b[^.\n]*",
            text,
        )
    )
    nice_spans = [(m.start(), m.end()) for m in nice_span_matches]

    def _in_nice_span(pos: int) -> bool:
        return any(start <= pos <= end for start, end in nice_spans)

    for skill in sorted(ROLE_SKILL_HINTS, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(skill)}\b", low)
        if not m:
            continue
        if skill in existing_lower:
            continue
        # Don't add substring skills if a longer skill already covers it.
        if any(skill in ex for ex in existing_lower):
            continue
        existing_lower.add(skill)
        if _in_nice_span(m.start()):
            nice_to_have.append(skill)
        else:
            must_have.append(skill)

    # Ensure nice_to_have doesn't duplicate must_have.
    must_lower = {s.lower() for s in must_have}
    nice_to_have = [s for s in nice_to_have if s.lower() not in must_lower]

    return must_have, nice_to_have


# ---------------------------------------------------------------------------
# Post-parse validation: missing fields, conflict detection, questions
# ---------------------------------------------------------------------------


def _enrich_missing_and_conflicts(
    req: BriefRequirement,
    raw_text: str,
    cities_found: Optional[List[str]] = None,
    mentions_fresher: bool = False,
    mentions_immediate: bool = False,
) -> BriefRequirement:
    missing = list(req.missing)
    conflicts = list(req.conflicts)

    def add_missing(key: str) -> None:
        if key not in missing:
            missing.append(key)

    def add_conflict(key: str) -> None:
        if key not in conflicts:
            conflicts.append(key)

    if req.title is None:
        add_missing("title")
    if req.industry is None:
        add_missing("industry")
    if req.city is None:
        add_missing("city")
    if req.experience_years_min is None:
        add_missing("experience_years_min")
    if not req.must_have:
        add_missing("must_have")
    if req.ctc_min_lpa is None and req.ctc_max_lpa is None:
        add_missing("ctc_band")
    elif req.ctc_min_lpa is None:
        add_missing("ctc_min_lpa")
    elif req.ctc_max_lpa is None:
        add_missing("ctc_max_lpa")
    if req.notice_days_max is None:
        add_missing("notice_days_max")

    # Domain-specific commonly missing brief fields highlighted in the blueprint demo.
    low = raw_text.lower()
    is_manager_or_lead = bool(req.title and re.search(r"\b(manager|lead|head|director|supervisor)\b", req.title, re.IGNORECASE))
    if is_manager_or_lead and not re.search(r"\bteam\s*(?:of\s*\d+|size)|\b\d+\s*(?:reportees|direct\s+reports|members)\b", low):
        add_missing("team size")

    is_sales_role = bool(
        (req.title and any(k in req.title.lower() for k in SALES_KEYWORDS))
        or re.search(r"\bsales\s+manager\b|\barea\s+sales\b|\bregional\s+sales\b", low)
    )
    if is_sales_role and not re.search(r"\b(?:target|quota|revenue|crore|cr\b|turnover)\b", low):
        add_missing("sales targets")

    # Conflict checks (deterministic rules).
    if req.ctc_min_lpa is not None and req.ctc_max_lpa is not None and req.ctc_min_lpa > req.ctc_max_lpa:
        add_conflict("ctc_range_inverted")

    if len(_extract_all_ctc_ranges(raw_text)) >= 2:
        add_conflict("multiple_ctc_bands")

    if mentions_fresher and req.experience_years_min is not None and req.experience_years_min >= 3:
        add_conflict("fresher_vs_experience")

    if mentions_immediate and req.notice_days_max is not None and req.notice_days_max >= 30:
        add_conflict("immediate_vs_notice")

    if cities_found and len(cities_found) >= 2:
        # Check whether the brief presents them as conflicting requirements ("based in X ... based in Y")
        # vs optional ("X or Y").
        if not re.search(r"\b(?:or|either|/)\b", low) or re.search(r"\bmust\s+be\s+(?:in|from|based)\b", low):
            add_conflict("multiple_cities")

    return req.model_copy(update={"missing": missing, "conflicts": conflicts})


def build_questions(req: BriefRequirement) -> List[ClientQuestion]:
    """Generate one deterministic template question per missing field or conflict."""
    questions: List[ClientQuestion] = []
    seen = set()

    for item in req.missing:
        key = item.strip().lower()
        if ("missing", key) in seen:
            continue
        seen.add(("missing", key))
        template = MISSING_QUESTION_TEMPLATES.get(
            key,
            f"Please clarify the requirement for '{item.strip()}'.",
        )
        questions.append(ClientQuestion(kind="missing", field=item.strip(), question=template))

    for item in req.conflicts:
        key = item.strip().lower()
        if ("conflict", key) in seen:
            continue
        seen.add(("conflict", key))
        template = CONFLICT_QUESTION_TEMPLATES.get(
            key,
            f"There appears to be a conflict regarding '{item.strip()}'—could you clarify?",
        )
        questions.append(ClientQuestion(kind="conflict", field=item.strip(), question=template))

    return questions


# ---------------------------------------------------------------------------
# Rule-based parser (offline / no-API-key fallback)
# ---------------------------------------------------------------------------


def parse_brief_rules(text: str) -> BriefRequirement:
    """Deterministic regex-based parser matching the BriefRequirement schema."""
    title = _extract_title(text)
    industry = _extract_industry(text)
    cities = _extract_cities(text)
    city = cities[0] if cities else None
    exp_min, mentions_fresher = _extract_experience(text)
    ctc_min, ctc_max = _extract_ctc(text)
    notice_max, mentions_immediate = _extract_notice(text)
    must_have, nice_to_have = _extract_skills(text)

    req = BriefRequirement(
        title=title,
        industry=industry,
        city=city,
        experience_years_min=exp_min,
        must_have=must_have,
        nice_to_have=nice_to_have,
        ctc_min_lpa=ctc_min,
        ctc_max_lpa=ctc_max,
        notice_days_max=notice_max,
        missing=[],
        conflicts=[],
    )
    return _enrich_missing_and_conflicts(
        req,
        text,
        cities_found=cities,
        mentions_fresher=mentions_fresher,
        mentions_immediate=mentions_immediate,
    )


# ---------------------------------------------------------------------------
# Optional LLM parser (receives ONLY redacted text; retries once on bad JSON)
# ---------------------------------------------------------------------------

LLM_SYSTEM_PROMPT = """You are a strict brief-to-JSON extractor for recruiting.
Extract ONLY facts explicitly stated in the client brief. NEVER guess or infer absent values.
If a field is absent, set it to null (or [] for lists) and include the field name in "missing".
Return ONLY a valid JSON object matching these exact keys:
{
  "title": string or null,
  "industry": string or null,
  "city": string or null,
  "experience_years_min": number or null,
  "must_have": array of strings,
  "nice_to_have": array of strings,
  "ctc_min_lpa": number or null,
  "ctc_max_lpa": number or null,
  "notice_days_max": integer or null,
  "missing": array of strings,
  "conflicts": array of strings
}
Also include "team size" in missing for manager/lead roles if not stated, and "sales targets" in missing for sales roles if not stated.
Flag conflicts with keys such as "ctc_range_inverted", "fresher_vs_experience", "immediate_vs_notice", or "multiple_cities"."""


def _extract_json_object(raw_content: str) -> str:
    content = raw_content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        return content[start : end + 1]
    return content


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from brief-to-shortlist/.env without overriding existing env vars."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


def _call_gemini_api(redacted_brief: str, error_feedback: Optional[str] = None) -> str:
    api_key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    user_msg = f"Client brief:\n{redacted_brief}"
    if error_feedback:
        user_msg += f"\n\nYour previous output failed validation: {error_feedback}. Return corrected JSON only."

    encoded_model = urllib.parse.quote(model, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{encoded_model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": LLM_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["candidates"][0]["content"]["parts"][0]["text"]


def _call_groq_api(redacted_brief: str, error_feedback: Optional[str] = None) -> str:
    api_key = os.environ["GROQ_API_KEY"]
    model = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
    user_msg = f"Client brief:\n{redacted_brief}"
    if error_feedback:
        user_msg += f"\n\nYour previous output failed validation: {error_feedback}. Return corrected JSON only."

    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def _call_anthropic_api(redacted_brief: str, error_feedback: Optional[str] = None) -> str:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    user_msg = f"Client brief:\n{redacted_brief}"
    if error_feedback:
        user_msg += f"\n\nYour previous output failed validation: {error_feedback}. Return corrected JSON only."

    payload = {
        "model": model,
        "max_tokens": 600,
        "temperature": 0,
        "system": LLM_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_msg}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["content"][0]["text"]


def _default_llm_caller() -> Tuple[Optional[str], Optional[Callable[[str, Optional[str]], str]]]:
    _load_dotenv_if_present()
    if os.environ.get("GEMINI_API_KEY"):
        return "llm_gemini", _call_gemini_api
    if os.environ.get("GROQ_API_KEY"):
        return "llm_groq", _call_groq_api
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "llm_anthropic", _call_anthropic_api
    return None, None


def parse_brief(
    brief_text: str,
    use_llm: bool = True,
    llm_caller: Optional[Callable[[str, Optional[str]], str]] = None,
) -> ParsedBriefResult:
    """Full Stage 1 pipeline: redact -> parse (LLM with 1 retry or rules) -> validate -> template questions."""
    warnings: List[str] = []
    redaction: RedactionResult = redact_text(brief_text)

    mode = "rule_based"
    requirement: Optional[BriefRequirement] = None

    caller_mode: Optional[str] = None
    caller: Optional[Callable[[str, Optional[str]], str]] = None
    if use_llm:
        if llm_caller is not None:
            caller_mode = "llm_custom"
            caller = llm_caller
        else:
            caller_mode, caller = _default_llm_caller()

    if caller is not None and caller_mode is not None:
        last_error: Optional[str] = None
        for attempt in range(2):  # 1 initial call + 1 retry on schema/JSON error
            try:
                raw_response = caller(redaction.redacted_text, last_error)
                json_text = _extract_json_object(raw_response)
                parsed_obj = json.loads(json_text)
                requirement = BriefRequirement.model_validate(parsed_obj)
                mode = caller_mode
                break
            except (json.JSONDecodeError, ValidationError, KeyError, IndexError, TypeError) as exc:
                last_error = str(exc)
                if attempt == 1:
                    warnings.append(f"LLM output invalid after retry; fell back to rule-based parser ({exc}).")
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                warnings.append(f"LLM request failed; fell back to rule-based parser ({exc}).")
                break
    elif use_llm:
        warnings.append(
            "No LLM API key configured (GEMINI_API_KEY, GROQ_API_KEY, or ANTHROPIC_API_KEY); used rule-based fallback."
        )

    if requirement is None:
        requirement = parse_brief_rules(redaction.redacted_text)
    else:
        # Always run deterministic missing/conflict enrichment so code remains the source of truth.
        _, mentions_fresher = _extract_experience(redaction.redacted_text)
        _, mentions_immediate = _extract_notice(redaction.redacted_text)
        cities = _extract_cities(redaction.redacted_text)
        requirement = _enrich_missing_and_conflicts(
            requirement,
            redaction.redacted_text,
            cities_found=cities,
            mentions_fresher=mentions_fresher,
            mentions_immediate=mentions_immediate,
        )

    questions = build_questions(requirement)
    return ParsedBriefResult(
        requirement=requirement,
        questions=questions,
        parser_mode=mode,
        redaction=redaction.to_summary(),
        warnings=warnings,
    )
