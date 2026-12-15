"""The security gate the answer path passes through.

Three jobs, in order:

1. **User input**: scan the question for injection. With `block_on_injection` on, a detected
   attempt is refused before any retrieval or model call happens.
2. **Retrieved evidence**: documents are untrusted. Each chunk is scanned; flagged chunks are
   removed from the context (and reported) rather than passed to the model, because a
   retrieved instruction is exactly the indirect injection case.
3. **PII**: with `redact_pii_in_prompts` on, identifiers are replaced with placeholders before
   the text leaves the process. Off by default: it costs a Presidio pass per chunk and can
   remove numbers a question is actually about (a rent figure is not PII, an IBAN is).

NeMo Guardrails is not wired into this gate yet; see docs/ROADMAP.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from bayyina.config.settings import SecuritySettings
from bayyina.observability.logging import get_logger
from bayyina.retrieval.models import RetrievedChunk
from bayyina.security.injection import InjectionReport, scan_for_injection
from bayyina.security.pii import PIIRedactor

logger = get_logger(__name__)


class BlockedInput(Exception):
    """Raised when the question itself is an injection attempt."""

    def __init__(self, report: InjectionReport) -> None:
        super().__init__("input blocked by the security gate")
        self.report = report


@dataclass(frozen=True, slots=True)
class EvidenceCheck:
    chunks: list[RetrievedChunk]
    removed: list[dict[str, object]] = field(default_factory=list)
    pii_redacted: int = 0


class SecurityGate:
    def __init__(
        self,
        settings: SecuritySettings,
        *,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self._settings = settings
        self._redactor = redactor

    def check_question(self, question: str) -> InjectionReport:
        if not self._settings.injection_detection:
            return InjectionReport()
        report = scan_for_injection(question)
        if report.detected:
            logger.warning(
                "injection_detected_in_question",
                categories=report.categories,
                severity=report.highest_severity,
            )
            if self._settings.block_on_injection:
                raise BlockedInput(report)
        return report

    def check_evidence(self, chunks: list[RetrievedChunk]) -> EvidenceCheck:
        kept: list[RetrievedChunk] = []
        removed: list[dict[str, object]] = []
        redacted_count = 0
        for chunk in chunks:
            if self._settings.injection_detection:
                report = scan_for_injection(chunk.text)
                if report.detected:
                    logger.warning(
                        "injection_detected_in_evidence",
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        categories=report.categories,
                    )
                    removed.append(
                        {
                            "chunk_id": chunk.chunk_id,
                            "document_id": chunk.document_id,
                            "page_number": chunk.page_number,
                            "categories": report.categories,
                        }
                    )
                    continue
            if self._settings.redact_pii_in_prompts:
                redacted, entities = self._pii().redact(chunk.text)
                if entities:
                    redacted_count += len(entities)
                    chunk = RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        text=redacted,
                        source=chunk.source,
                        score=chunk.score,
                        dense_rank=chunk.dense_rank,
                        sparse_rank=chunk.sparse_rank,
                        fused_score=chunk.fused_score,
                        rerank_score=chunk.rerank_score,
                    )
            kept.append(chunk)
        return EvidenceCheck(chunks=kept, removed=removed, pii_redacted=redacted_count)

    def _pii(self) -> PIIRedactor:
        if self._redactor is None:
            self._redactor = PIIRedactor(score_threshold=self._settings.pii_score_threshold)
        return self._redactor
