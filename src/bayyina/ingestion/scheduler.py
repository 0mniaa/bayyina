"""Background ingestion scheduling.

One worker by default: ingestion is CPU and memory heavy on a small host, and running
documents one at a time keeps memory predictable. A document is never queued twice
while it is already running.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from bayyina.ingestion.pipeline import IngestionOutcome, IngestionPipeline
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


class IngestionScheduler:
    def __init__(self, pipeline: IngestionPipeline, *, max_workers: int = 1) -> None:
        self._pipeline = pipeline
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ingest")
        self._lock = threading.Lock()
        self._running: set[str] = set()
        self._futures: dict[str, Future[IngestionOutcome]] = {}

    def submit(self, document_id: str) -> bool:
        with self._lock:
            if document_id in self._running:
                return False
            self._running.add(document_id)
            self._futures[document_id] = self._executor.submit(self._run, document_id)
            return True

    def _run(self, document_id: str) -> IngestionOutcome:
        try:
            return self._pipeline.run(document_id)
        except Exception:
            logger.exception("ingestion_task_failed", document_id=document_id)
            raise
        finally:
            with self._lock:
                self._running.discard(document_id)

    def is_running(self, document_id: str) -> bool:
        with self._lock:
            return document_id in self._running

    def wait(self, document_id: str, timeout: float | None = None) -> IngestionOutcome | None:
        with self._lock:
            future = self._futures.get(document_id)
        return future.result(timeout=timeout) if future else None

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=False)
