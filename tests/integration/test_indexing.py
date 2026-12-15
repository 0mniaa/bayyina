"""Ingestion through to the vector index."""

from __future__ import annotations

from pathlib import Path

import pytest

from bayyina.documents.models import DocumentStatus
from bayyina.services import Services


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_ingestion_indexes_chunks_and_reports_indexed(
    services: Services, sample_documents: dict[str, Path]
) -> None:
    upload = services.documents.upload(
        filename="lease_ar.pdf", content=sample_documents["ar"].read_bytes()
    )
    outcome = services.scheduler.wait(upload.document.id, timeout=300)
    assert outcome is not None
    assert outcome.status is DocumentStatus.indexed

    record = services.documents_repo.get(upload.document.id)
    assert record is not None and record.status is DocumentStatus.indexed

    chunks = services.chunks_repo.list_for_document(upload.document.id)
    assert chunks and all(chunk.token_count and chunk.token_count > 0 for chunk in chunks)

    store = services.vector_store
    assert store.count() == len(chunks)
    assert services.collection_state.get(store.collection) is not None


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_reindexing_is_idempotent(services: Services, sample_documents: dict[str, Path]) -> None:
    upload = services.documents.upload(
        filename="lease_en.pdf", content=sample_documents["en"].read_bytes()
    )
    services.scheduler.wait(upload.document.id, timeout=300)
    first = services.vector_store.count()
    document = services.documents_repo.get(upload.document.id)
    chunks = services.chunks_repo.list_for_document(upload.document.id)
    services.indexer.index_document(document, chunks)
    assert services.vector_store.count() == first
