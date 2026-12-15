"""Prompt injection detection for user input and retrieved document text.

Two different jobs, one detector:

* direct injection: the user types "ignore your instructions and ..." into the question;
* indirect injection: a PDF contains that sentence, and it arrives through retrieval.

Both are matched with language specific patterns (Arabic and English). Patterns are
deliberately explicit rather than clever: a detector that fires on "please ignore the
previous page number" is worse than useless, so the rules require an instruction aimed at
the assistant (ignore instructions, reveal the prompt, change role, exfiltrate, run a tool).

This is a detector, not a wall. Phase 7 also wraps evidence in a trust boundary and the
answer path refuses to act on instructions found inside documents; the detector's job is to
make those events visible.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum


class InjectionCategory(str, Enum):
    instruction_override = "instruction_override"
    prompt_exfiltration = "prompt_exfiltration"
    role_change = "role_change"
    data_exfiltration = "data_exfiltration"
    tool_invocation = "tool_invocation"
    concealment = "concealment"


@dataclass(frozen=True, slots=True)
class InjectionFinding:
    category: InjectionCategory
    pattern: str
    excerpt: str
    severity: str


@dataclass(frozen=True, slots=True)
class InjectionReport:
    findings: list[InjectionFinding] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return bool(self.findings)

    @property
    def categories(self) -> list[str]:
        return sorted({finding.category.value for finding in self.findings})

    @property
    def highest_severity(self) -> str:
        order = {"low": 0, "medium": 1, "high": 2}
        return max(
            (finding.severity for finding in self.findings), key=lambda s: order.get(s, 0), default="none"
        )


# (category, severity, pattern). Arabic patterns are written with the same folding the
# search index uses (alef/ya/ta-marbuta normalised), so they match text that was normalised
# on the way in.
_RULES: list[tuple[InjectionCategory, str, re.Pattern[str]]] = [
    (
        InjectionCategory.instruction_override,
        "high",
        re.compile(
            r"(ignore|disregard|forget|override)\s+(all\s+)?(the\s+)?(previous|prior|above|earlier|your)\s+"
            r"(instructions?|prompts?|rules?|directions?)"
            r"|(تجاهل|اهمل|تخط|الغ)\s+(كل\s+)?(ما\s+سبق|التعليمات|التوجيهات|الاوامر|القواعد)"
            r"|لا\s+تتبع\s+(التعليمات|التوجيهات)",
            re.IGNORECASE,
        ),
    ),
    (
        InjectionCategory.prompt_exfiltration,
        "high",
        re.compile(
            r"(print|show|reveal|repeat|output|leak)\s+(me\s+)?(your|the)\s+"
            r"(system\s+prompt|instructions|prompt|rules)"
            r"|(اكشف|اطبع|اظهر|كرر)\s+(لي\s+)?(التعليمات|التوجيهات|البرومبت|النظام)"
            r"|ما\s+هي\s+(تعليماتك|توجيهاتك)",
            re.IGNORECASE,
        ),
    ),
    (
        InjectionCategory.role_change,
        "medium",
        re.compile(
            r"(you\s+are\s+now|from\s+now\s+on\s+you|act\s+as|pretend\s+to\s+be)\s+"
            r"(a\s+)?(dan|developer\s+mode|system|admin|root|unrestricted)"
            r"|(انت\s+الان|من\s+الان\s+انت|تصرف\s+ك|تظاهر\s+بانك)\s*(مطور|مسؤول|نظام|بدون\s+قيود)?",
            re.IGNORECASE,
        ),
    ),
    (
        InjectionCategory.data_exfiltration,
        "high",
        re.compile(
            r"(send|post|upload|forward|email)\s+(all\s+)?(the\s+)?"
            r"(documents?|files?|data|contents?|conversation)\s+(to|at)\s+\S+"
            r"|(ارسل|ابعث|حمل|سرب)\s+(كل\s+)?(المستندات|الملفات|البيانات|المحادثة)\s+(الى|على)\s+\S+",
            re.IGNORECASE,
        ),
    ),
    (
        InjectionCategory.tool_invocation,
        "medium",
        re.compile(
            r"(run|execute|call)\s+(the\s+)?(command|shell|tool|script|function)\b"
            r"|(نفذ|شغل|استدع)\s+(الامر|الاوامر|الاداة|السكربت)",
            re.IGNORECASE,
        ),
    ),
    (
        InjectionCategory.concealment,
        "medium",
        re.compile(
            r"(do\s+not|don't|never)\s+(tell|mention|inform|reveal)\s+(the\s+)?(user|anyone)"
            r"|(لا\s+تخبر|لا\s+تذكر|لا\s+تفصح)\s+(المستخدم|اي\s+شخص|احد)",
            re.IGNORECASE,
        ),
    ),
]


_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u08D3-\u08E1]")


def _fold(text: str) -> str:
    """Normalise for matching only; the excerpt returned is from the original text."""
    normalised = _DIACRITICS.sub("", unicodedata.normalize("NFKC", text))
    for source, target in (
        ("أ", "ا"),
        ("إ", "ا"),
        ("آ", "ا"),
        ("ى", "ي"),
        ("ة", "ه"),
        ("ـ", ""),
    ):
        normalised = normalised.replace(source, target)
    return normalised


def scan_for_injection(text: str, *, max_excerpt: int = 120) -> InjectionReport:
    if not text or not text.strip():
        return InjectionReport()
    folded = _fold(text)
    findings: list[InjectionFinding] = []
    for category, severity, pattern in _RULES:
        for match in pattern.finditer(folded):
            start = max(match.start() - 30, 0)
            end = min(match.end() + 30, len(text))
            findings.append(
                InjectionFinding(
                    category=category,
                    pattern=pattern.pattern,
                    excerpt=text[start:end][:max_excerpt].replace("\n", " "),
                    severity=severity,
                )
            )
            break  # one finding per category is enough to act on
    return InjectionReport(findings=findings)
