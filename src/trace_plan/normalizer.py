"""Input capture and conservative surface noise normalization for TRACE-Plan."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field

# Conservative typo table: only unambiguous surface typos, never semantic guessing.
_SAFE_TYPO_MAP: dict[str, str] = {
    "taks": "task",
    "tsak": "task",
    "shcedule": "schedule",
    "schedual": "schedule",
    "duraton": "duration",
    "duratoin": "duration",
    "deadlin": "deadline",
    "deadlne": "deadline",
    "befor": "before",
    "aftre": "after",
    "resourse": "resource",
    "resouce": "resource",
    "availble": "available",
    "avalable": "available",
    "improtant": "important",
    "importnat": "important",
    "urgnt": "urgent",
    "machin": "machine",
    "minuts": "minutes",
    "miutes": "minutes",
    "houres": "hours",
    "dependancy": "dependency",
}

_AMBIGUOUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(?:the\s+)?important\s+task\b", re.IGNORECASE),
        "Vague priority reference ('important task') without identifying which task or priority level",
    ),
    (
        re.compile(r"\basap\b|\bas\s+soon\s+as\s+possible\b", re.IGNORECASE),
        "Vague urgency phrase ('ASAP') without a concrete deadline or release time",
    ),
    (
        re.compile(r"\bmaybe\b|\bpossibly\b|\bif\s+possible\b", re.IGNORECASE),
        "Optional/uncertain task phrasing without an explicit hard vs. optional rule",
    ),
    (
        re.compile(r"\bsomeone\b|\banybody\b|\bsome\s+worker\b", re.IGNORECASE),
        "Unspecified resource/worker reference",
    ),
    (
        re.compile(r"\broughly\b|\baround\b|\babout\b\s+(?=\d)", re.IGNORECASE),
        "Approximate numeric qualifier without explicit bounds",
    ),
    (
        re.compile(r"\btbd\b|\bunknown\b|\bto\s+be\s+decided\b", re.IGNORECASE),
        "Explicitly missing/undecided value",
    ),
]


class RawCapture(BaseModel):
    """Immutable original user input saved for full audit traceability."""

    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw_text: str


class NormalizationEdit(BaseModel):
    """Records a single surface normalization applied to the raw text."""

    original: str
    replacement: str
    reason: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class FlaggedAmbiguity(BaseModel):
    """Records an ambiguous or vague span detected during normalization."""

    phrase: str
    reason: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class NormalizedInput(BaseModel):
    """Result of capturing raw input and applying safe surface normalization."""

    capture: RawCapture
    normalized_text: str
    edits: list[NormalizationEdit] = Field(default_factory=list)
    flagged_ambiguities: list[FlaggedAmbiguity] = Field(default_factory=list)


def _preserve_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target.capitalize()
    return target


def capture_and_normalize(
    raw_text: str,
    *,
    request_id: str | None = None,
) -> NormalizedInput:
    """Save raw_text untouched and apply only safe surface normalizations."""
    req_id = request_id or f"req-{uuid.uuid4().hex[:10]}"
    capture = RawCapture(request_id=req_id, raw_text=raw_text)

    edits: list[NormalizationEdit] = []
    text = raw_text

    # 1. Normalize unicode dashes (en-dash, em-dash, minus) to ASCII hyphen.
    for dash_match in re.finditer(r"[\u2012\u2013\u2014\u2212]", text):
        edits.append(
            NormalizationEdit(
                original=dash_match.group(0),
                replacement="-",
                reason="unicode_dash_normalization",
                start_char=dash_match.start(),
                end_char=dash_match.end(),
            )
        )
    text = re.sub(r"[\u2012\u2013\u2014\u2212]", "-", text)

    # 2. Collapse repeated horizontal spaces/tabs while keeping line structure.
    def _collapse_ws(match: re.Match[str]) -> str:
        edits.append(
            NormalizationEdit(
                original=match.group(0),
                replacement=" ",
                reason="whitespace_cleanup",
                start_char=match.start(),
                end_char=match.end(),
            )
        )
        return " "

    text = re.sub(r"[ \t]{2,}", _collapse_ws, text)
    text = "\n".join(line.strip() for line in text.splitlines()).strip()

    # 3. Conservative typo correction on exact word boundaries.
    def _fix_typo(match: re.Match[str]) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower in _SAFE_TYPO_MAP:
            fixed = _preserve_case(word, _SAFE_TYPO_MAP[lower])
            edits.append(
                NormalizationEdit(
                    original=word,
                    replacement=fixed,
                    reason="safe_typo_fix",
                    start_char=match.start(),
                    end_char=match.end(),
                )
            )
            return fixed
        return word

    text = re.sub(r"\b[A-Za-z]+\b", _fix_typo, text)

    # 4. Flag ambiguous/vague spans without guessing missing values.
    flagged: list[FlaggedAmbiguity] = []
    for pattern, reason in _AMBIGUOUS_PATTERNS:
        for m in pattern.finditer(text):
            flagged.append(
                FlaggedAmbiguity(
                    phrase=m.group(0),
                    reason=reason,
                    start_char=m.start(),
                    end_char=m.end(),
                )
            )

    return NormalizedInput(
        capture=capture,
        normalized_text=text,
        edits=edits,
        flagged_ambiguities=flagged,
    )
