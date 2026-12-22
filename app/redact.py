"""PII redaction for both client briefs and CV text before any external LLM call."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Matches Indian mobile numbers (+91/0/bare 10-digit starting 6-9) and generic intl phone formats.
PHONE_RE = re.compile(
    r"(?<!\d)"
    r"(?:(?:\+?91[\s.-]?)?[6-9]\d{4}[\s.-]?\d{5}"
    r"|(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}"
    r"|(?:\+?91[\s.-]?)?[6-9]\d{9})"
    r"(?!\d)"
)

# Matches explicit contact/hiring-manager name labels in client briefs or CVs.
# Intentionally conservative so job titles like "Sales Manager" are not stripped.
LABELED_NAME_RE = re.compile(
    r"(?i)\b(?P<label>"
    r"contact(?:\s+person)?|hiring\s+manager|reporting\s+to|reports\s+to|"
    r"candidate\s+name|applicant\s+name|name|coordinator|recruiter|"
    r"regards|thanks|from|signed\s+by|call|reach\s+out\s+to|speak\s+with|ask\s+for"
    r")\s*(?:[:\-]|is)?\s*"
    r"(?P<honorific>(?:Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s+)?"
    r"(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"
)

# Matches honorific + capitalized name anywhere in text.
HONORIFIC_NAME_RE = re.compile(
    r"\b(?:Mr\.?|Ms\.?|Mrs\.?|Dr\.?)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b"
)

# Words that look capitalized after labels like "Reporting to:" / "From:" but are roles/places, not person names.
NON_NAME_WORDS = {
    "VP", "AVP", "GM", "AGM", "DGM", "CEO", "CFO", "CTO", "COO", "CHRO",
    "Head", "Director", "Manager", "Lead", "Principal", "Senior", "Junior",
    "Regional", "National", "Zonal", "Area", "Branch", "Cluster", "Plant",
    "Sales", "Marketing", "Operations", "Finance", "Accounts", "Quality",
    "Supply", "Chain", "Human", "Resources", "Engineering", "Product",
    "Team", "Client", "Company", "Department", "India", "Mumbai", "Pune",
    "Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Chennai", "Kolkata",
    "Ahmedabad", "Noida", "Gurugram", "Gurgaon", "Jaipur", "Indore", "Surat",
    "Immediate", "Urgent", "Hiring", "Looking", "Need", "Role", "Position",
}


@dataclass
class RedactionResult:
    """Result of redacting PII from a text string."""

    redacted_text: str
    replacements: Dict[str, str] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def total_redactions(self) -> int:
        return sum(self.counts.values())

    def to_summary(self) -> Dict[str, object]:
        return {
            "total_redactions": self.total_redactions,
            "counts": dict(self.counts),
            "tokens": sorted(self.replacements.keys()),
        }


def _is_likely_person_name(name: str) -> bool:
    tokens = name.strip().split()
    if not tokens or len(tokens) > 3:
        return False
    # If every word is a known role/city/generic word, don't treat it as a person name.
    if all(tok in NON_NAME_WORDS for tok in tokens):
        return False
    # Avoid redacting single common role words.
    if len(tokens) == 1 and tokens[0] in NON_NAME_WORDS:
        return False
    return True


def redact_text(
    text: str,
    known_names: Optional[Iterable[str]] = None,
) -> RedactionResult:
    """Replace emails, phone numbers, and person names with deterministic tokens.

    Runs on both raw client briefs and CV text prior to any external API call.
    """
    if not text:
        return RedactionResult(redacted_text="")

    replacements: Dict[str, str] = {}
    value_to_token: Dict[Tuple[str, str], str] = {}
    counts: Dict[str, int] = {"email": 0, "phone": 0, "name": 0}

    def get_token(kind: str, raw_value: str) -> str:
        key = (kind, raw_value.lower().strip())
        if key in value_to_token:
            return value_to_token[key]
        counts[kind] += 1
        token = f"[{kind.upper()}_{counts[kind]}]"
        value_to_token[key] = token
        replacements[token] = raw_value
        return token

    working = text

    # 1. Known names first (exact word-boundary match, longest first).
    if known_names:
        cleaned_names: List[str] = sorted(
            {n.strip() for n in known_names if n and n.strip()},
            key=len,
            reverse=True,
        )
        for full_name in cleaned_names:
            pattern = re.compile(rf"(?i)\b{re.escape(full_name)}\b")
            working = pattern.sub(lambda m: get_token("name", m.group(0)), working)

    # 2. Emails.
    working = EMAIL_RE.sub(lambda m: get_token("email", m.group(0)), working)

    # 3. Phone numbers (avoid eating CTC ranges like "8-10" or dates like "2024-2025").
    working = PHONE_RE.sub(lambda m: get_token("phone", m.group(0)), working)

    # 4. Honorific + capitalized names ("Mr. Rajesh Kumar").
    def _replace_honorific(match: re.Match[str]) -> str:
        raw = match.group(0)
        return get_token("name", raw)

    working = HONORIFIC_NAME_RE.sub(_replace_honorific, working)

    # 5. Explicitly labeled names ("Hiring Manager: Priya Sharma", "Call Amit Verma").
    def _replace_labeled(match: re.Match[str]) -> str:
        label = match.group("label")
        honorific = match.group("honorific") or ""
        name = match.group("name")
        if not _is_likely_person_name(name):
            return match.group(0)
        full_prefix = match.group(0)[: match.start("name") - match.start(0)]
        # Keep the label so the parser still sees context ("Hiring Manager: [NAME_1]").
        if honorific:
            token = get_token("name", f"{honorific}{name}".strip())
            prefix_without_honorific = match.group(0)[
                : match.start("honorific") - match.start(0)
            ]
            return f"{prefix_without_honorific}{token}"
        token = get_token("name", name)
        return f"{full_prefix}{token}"

    working = LABELED_NAME_RE.sub(_replace_labeled, working)

    return RedactionResult(
        redacted_text=working,
        replacements=replacements,
        counts={k: v for k, v in counts.items() if v > 0},
    )
