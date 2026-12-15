"""Citation validation.

Separate from grounding: this step checks the answer's citation markers against the
evidence that was actually supplied. It cannot tell whether a sentence is true; it can tell
whether the number it points at exists, and it removes the ones that do not, so a fabricated
citation never reaches a reader as if it were a source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# A model does not always reach for ASCII. Measured on the English translation of Law 151:
# the answer ended with a fullwidth 【1】, so validation found no marker, the citation panel
# said "the answer cited nothing", and the marker stayed in the prose as literal text. Arabic
# answers come back with Arabic-Indic digits inside the brackets often enough to matter. Both
# are the same marker, so they are folded into one canonical form before anything reads them.
_BRACKETS = str.maketrans({"【": "[", "】": "]", "［": "[", "］": "]", "〔": "[", "〕": "]", "〖": "[", "〗": "]"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_MARKERISH = re.compile(r"[\[【［〔〖]\s*([0-9\u0660-\u0669\u06F0-\u06F9]+(?:\s*[,،]\s*[0-9\u0660-\u0669\u06F0-\u06F9]+)*)\s*[\]】］〕〗]")


def normalize_markers(text: str) -> str:
    """Rewrite every citation marker into ASCII `[n]`, leaving the rest of the text alone."""

    def replace(match: re.Match[str]) -> str:
        numbers = [int(part.translate(_DIGITS)) for part in re.split(r"[,،]", match.group(1))]
        return "[" + ", ".join(str(number) for number in numbers) + "]"

    return _MARKERISH.sub(replace, text.translate(_BRACKETS))


@dataclass(frozen=True, slots=True)
class Citation:
    """One marker in an answer, resolved to the evidence it points at."""

    marker: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    source: str


@dataclass(frozen=True, slots=True)
class CitationReport:
    markers: list[int] = field(default_factory=list)
    valid: list[int] = field(default_factory=list)
    invalid: list[int] = field(default_factory=list)

    @property
    def has_citations(self) -> bool:
        return bool(self.markers)

    @property
    def all_valid(self) -> bool:
        return bool(self.markers) and not self.invalid


def extract_markers(text: str) -> list[int]:
    """Every citation number in the text, in order of first appearance, deduplicated."""
    seen: list[int] = []
    for match in _MARKER.finditer(normalize_markers(text)):
        for part in match.group(1).split(","):
            number = int(part.strip())
            if number not in seen:
                seen.append(number)
    return seen


def validate_citations(text: str, source_count: int) -> CitationReport:
    markers = extract_markers(text)
    valid = [number for number in markers if 1 <= number <= source_count]
    invalid = [number for number in markers if number < 1 or number > source_count]
    return CitationReport(markers=markers, valid=valid, invalid=invalid)


def strip_invalid(text: str, source_count: int) -> str:
    """Remove markers that point at evidence which does not exist."""

    def replace(match: re.Match[str]) -> str:
        numbers = [int(part.strip()) for part in match.group(1).split(",")]
        kept = [number for number in numbers if 1 <= number <= source_count]
        return "[" + ", ".join(str(number) for number in kept) + "]" if kept else ""

    return _MARKER.sub(replace, normalize_markers(text))
