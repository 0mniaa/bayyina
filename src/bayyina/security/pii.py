"""PII detection and redaction with Presidio, plus Arabic recognisers.

Measured behaviour of stock Presidio 2.2.366 on Arabic text (tests/unit/test_pii.py asserts
exactly this):

* catches: emails and credit-card numbers written in ASCII digits;
* catches partially: international phone numbers (+20 ...) with a low score;
* misses: local Egyptian phone numbers (01001234567) and 14-digit national IDs;
* misses entirely: Arabic-Indic digits (٠١٠٠١٢٣٤٥٦٧) for every numeric entity;
* produces noise: the English spaCy model labels Arabic spans as PERSON/ORGANIZATION
  ("اتصل بأحمد" as a person), so PERSON results on Arabic are not trustworthy.

So Arabic coverage here is ours to build. Digits are transliterated to ASCII before analysis
(one code point to one code point, so offsets are preserved) and three recognisers are
registered on top: Egyptian mobile numbers in both digit systems, Egyptian national IDs and
IBANs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from typing import TYPE_CHECKING

from bayyina.common.errors import ConfigurationError
from bayyina.observability.logging import get_logger

if TYPE_CHECKING:  # presidio is an optional extra: never import it at module scope
    from presidio_analyzer import AnalyzerEngine

PII_EXTRA_HINT = (
    'PII redaction needs the optional "pii" extra: '
    'pip install -e ".[pii]"  (installs presidio-analyzer and the en_core_web_sm spaCy model)'
)

logger = get_logger(__name__)

ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
EASTERN_ARABIC = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

DEFAULT_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "EG_NATIONAL_ID",
    "IP_ADDRESS",
]


@dataclass(frozen=True, slots=True)
class PIIEntity:
    entity_type: str
    start: int
    end: int
    score: float
    text: str


def _transliterate_digits(text: str) -> str:
    return text.translate(ARABIC_INDIC).translate(EASTERN_ARABIC)


def build_analyzer(*, score_threshold: float = 0.4) -> AnalyzerEngine:
    try:
        from presidio_analyzer import (
            AnalyzerEngine,
            Pattern,
            PatternRecognizer,
            RecognizerRegistry,
        )
        from presidio_analyzer.nlp_engine import NlpEngineProvider
    except ImportError as exc:  # pragma: no cover - exercised in a subprocess test
        raise ConfigurationError(
            f"presidio is not installed ({exc}). {PII_EXTRA_HINT}",
            details={"missing": "presidio-analyzer", "install": 'pip install -e ".[pii]"'},
        ) from exc

    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
    )
    try:
        nlp_engine = provider.create_engine()
    except OSError as exc:
        raise ConfigurationError(
            f"the spaCy model en_core_web_sm is not installed ({exc}). {PII_EXTRA_HINT}",
            details={"missing": "en_core_web_sm", "install": 'pip install -e ".[pii]"'},
        ) from exc
    engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

    eg_mobile = PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="Egyptian mobile",
        supported_language="en",
        patterns=[
            Pattern(
                name="egyptian mobile",
                regex=r"(?<!\d)(?:\+?20|0)?1[0125]\d{8}(?!\d)",
                score=0.85,
            )
        ],
        context=["هاتف", "موبايل", "جوال", "phone", "mobile"],
    )
    national_id = PatternRecognizer(
        supported_entity="EG_NATIONAL_ID",
        name="Egyptian national id",
        supported_language="en",
        patterns=[
            Pattern(name="14 digits starting 2 or 3", regex=r"(?<!\d)[23]\d{13}(?!\d)", score=0.7)
        ],
        context=["رقم قومي", "بطاقة", "national", "id"],
    )
    iban = PatternRecognizer(
        supported_entity="IBAN_CODE",
        name="IBAN",
        supported_language="en",
        patterns=[
            Pattern(
                name="iban",
                regex=r"(?<![A-Z0-9])[A-Z]{2}\d{2}[A-Z0-9]{10,30}(?![A-Z0-9])",
                score=0.8,
            )
        ],
    )
    registry: RecognizerRegistry = engine.registry
    for recognizer in (eg_mobile, national_id, iban):
        registry.add_recognizer(recognizer)
    return engine


class PIIRedactor:
    def __init__(
        self,
        analyzer: "AnalyzerEngine | None" = None,
        *,
        score_threshold: float = 0.4,
        entities: list[str] | None = None,
    ) -> None:
        self._analyzer = analyzer or build_analyzer(score_threshold=score_threshold)
        self._threshold = score_threshold
        self._entities = entities or DEFAULT_ENTITIES

    def analyze(self, text: str) -> list[PIIEntity]:
        if not text.strip():
            return []
        prepared = _transliterate_digits(text)
        try:
            results = self._analyzer.analyze(
                text=prepared, language="en", entities=self._entities, score_threshold=self._threshold
            )
        except Exception:
            logger.exception("pii_analysis_failed")
            raise
        entities = [
            PIIEntity(
                entity_type=result.entity_type,
                start=result.start,
                end=result.end,
                score=float(result.score),
                text=text[result.start : result.end],
            )
            for result in results
        ]
        entities.sort(key=lambda entity: (entity.start, -(entity.end - entity.start), -entity.score))
        kept: list[PIIEntity] = []
        for entity in entities:
            if kept and entity.start < kept[-1].end:
                continue
            kept.append(entity)
        return kept

    def redact(self, text: str) -> tuple[str, list[PIIEntity]]:
        entities = self.analyze(text)
        if not entities:
            return text, []
        pieces: list[str] = []
        cursor = 0
        for entity in entities:
            pieces.append(text[cursor : entity.start])
            pieces.append(f"<{entity.entity_type}>")
            cursor = entity.end
        pieces.append(text[cursor:])
        return "".join(pieces), entities


def looks_like_pii(text: str) -> bool:
    return bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+|\d{11,}", _transliterate_digits(text)))
