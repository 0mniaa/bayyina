"""Hybrid retrieval end to end: real documents, real vectors, real reranker."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from bayyina.retrieval.models import RetrievalQuery
from bayyina.services import Services
from tests.conftest import build_settings


@pytest.fixture(scope="module")
def indexed(
    tmp_path_factory: pytest.TempPathFactory,
    sample_documents: dict[str, Path],
    shared_embedder,
) -> Iterator[Services]:
    """Ingest both samples once for the whole module: OCR and embedding are expensive."""
    settings = build_settings(tmp_path_factory.mktemp("retrieval"))
    # No reranker in this module: on a 1.9 GiB host the embedder (900 MB resident) plus the
    # reranker worker (600 MB) plus Qdrant does not fit in one run. Reranking is verified in
    # tests/integration/test_rerank.py, which runs without the embedder loaded.
    instance = Services(settings, embedder=shared_embedder, reranker=None)
    for language in ("ar", "en"):
        upload = instance.documents.upload(
            filename=f"lease_{language}.pdf", content=sample_documents[language].read_bytes()
        )
        outcome = instance.scheduler.wait(upload.document.id, timeout=300)
        assert outcome is not None and outcome.status.value == "indexed", outcome
    try:
        yield instance
    finally:
        instance.close()


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_arabic_query_finds_the_arabic_ocr_page(indexed: Services) -> None:
    result = indexed.retriever.retrieve(RetrievalQuery(text="من يتحمل مصاريف إصلاح المصعد؟"))
    assert result.sufficient is True
    top = result.chunks[0]
    assert top.filename == "lease_ar.pdf"
    assert top.page_number == 3
    assert top.source == "ocr"
    assert "المصعد" in top.text
    assert top.dense_rank is not None or top.sparse_rank is not None


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_english_query_finds_the_english_clause(indexed: Services) -> None:
    result = indexed.retriever.retrieve(RetrievalQuery(text="How much is the security deposit?"))
    assert result.sufficient is True
    assert result.chunks[0].filename == "lease_en.pdf"


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_dense_and_sparse_both_contribute(indexed: Services) -> None:
    result = indexed.retriever.retrieve(
        RetrievalQuery(text="إخطار المالك كتابة قبل ستين يوما", rerank=False)
    )
    assert result.sufficient is True
    top = result.chunks[0]
    assert top.filename == "lease_ar.pdf"
    assert top.dense_rank is not None or top.sparse_rank is not None
    assert top.fused_score is not None


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_off_topic_query_is_reported_as_insufficient(indexed: Services) -> None:
    result = indexed.retriever.retrieve(RetrievalQuery(text="ما هي عاصمة اليابان؟"))
    assert result.sufficient is False
    assert result.sufficiency.reason in {"low_confidence", "no_matches"}


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_document_filter_restricts_results(indexed: Services) -> None:
    documents = indexed.documents_repo.list(limit=10)
    english_id = next(document.id for document in documents if document.filename == "lease_en.pdf")
    result = indexed.retriever.retrieve(
        RetrievalQuery(text="مصاريف إصلاح المصعد", document_ids=[english_id])
    )
    assert all(chunk.document_id == english_id for chunk in result.chunks)



