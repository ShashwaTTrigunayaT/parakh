"""Verbatim evidence selection and hard trust-rule verification (Section 3.5)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence


def is_verbatim_in_cv_lines(quote: str, cv_lines: Sequence[Dict[str, object]]) -> bool:
    """Hard trust rule: a reason is valid ONLY if its text appears verbatim in cv_lines."""
    if not quote:
        return False
    return any(str(line.get("text", "")) == quote for line in cv_lines)


def filter_verified_evidence(
    candidates_evidence: Sequence[Dict[str, object]],
    cv_lines: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Drop any evidence item whose quoted text is not verbatim in cv_lines."""
    verified: List[Dict[str, object]] = []
    for item in candidates_evidence:
        quote = str(item.get("quote", ""))
        if is_verbatim_in_cv_lines(quote, cv_lines):
            verified.append(dict(item))
    return verified


def _find_matched_terms(text: str, terms: Sequence[str]) -> List[str]:
    low = text.lower()
    matched: List[str] = []
    seen = set()
    for term in terms:
        t = term.strip()
        if not t:
            continue
        tl = t.lower()
        if tl in seen:
            continue
        if re.search(rf"\b{re.escape(tl)}\b", low) or (len(tl) >= 3 and tl in low):
            seen.add(tl)
            matched.append(t)
    return matched


def select_evidence_lines(
    cv_lines: Sequence[Dict[str, object]],
    must_have: Sequence[str],
    nice_to_have: Sequence[str] = (),
    title: Optional[str] = None,
    max_lines: int = 3,
) -> List[Dict[str, object]]:
    """Pick up to `max_lines` verbatim CV lines supporting must-haves (preferring experience)."""
    query_terms: List[str] = []
    for term in list(must_have) + list(nice_to_have) + ([title] if title else []):
        if term and term.strip():
            query_terms.append(term.strip())

    must_lower = {m.lower().strip() for m in must_have if m and m.strip()}
    scored = []
    for line in cv_lines:
        text = str(line.get("text", ""))
        section = str(line.get("section", ""))
        if not text:
            continue
        matched = _find_matched_terms(text, query_terms)
        if not matched:
            continue
        must_hits = sum(1 for m in matched if m.lower() in must_lower)
        # Prefer actual experience lines over bare skills-list lines.
        section_bonus = 3.0 if section == "experience" else (1.5 if section == "summary" else 0.5)
        score = must_hits * 5.0 + len(matched) * 1.0 + section_bonus
        scored.append(
            (
                -score,
                int(line.get("line_no", 0)),
                {
                    "line_no": int(line.get("line_no", 0)),
                    "section": section,
                    "quote": text,
                    "matched_terms": matched,
                },
            )
        )

    scored.sort(key=lambda x: (x[0], x[1]))
    chosen = [item for _, _, item in scored[:max_lines]]
    # Always enforce the hard verbatim check before returning.
    return filter_verified_evidence(chosen, cv_lines)
