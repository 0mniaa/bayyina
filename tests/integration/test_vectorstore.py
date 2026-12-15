"""Qdrant integration: real collection, real BM25 inference, real searches."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient, models

from bayyina.services import Services
from bayyina.vectorstore.qdrant_store import ChunkPoint, CollectionMismatch, build_filter

ARABIC_ELEVATOR = "يتحمل المالك مصاريف إصلاح المصعد بالكامل خلال الشهر الأول"
ARABIC_NOTICE = "يلتزم المستأجر بإخطار المالك كتابة قبل ستين يوما من عدم التجديد"
ENGLISH_DEPOSIT = "The tenant shall pay a security deposit of 2,400 US dollars"


def _points(services: Services, texts: list[str]) -> list[ChunkPoint]:
    batch = services.embedder.encode_documents(texts)
    return [
        ChunkPoint(
            chunk_id=f"chk_test_{index}",
            document_id="doc_test",
            page_number=index + 1,
            chunk_index=0,
            text=text,
            text_normalized=text,
            filename="test.pdf",
            language="ar" if any("\u0600" <= char <= "\u06FF" for char in text) else "en",
            vector=vector,
        )
        for index, (text, vector) in enumerate(zip(texts, batch.vectors, strict=True))
    ]


@pytest.mark.qdrant
@pytest.mark.models
def test_collection_is_created_and_matches_the_manifest(services: Services) -> None:
    store = services.vector_store
    store.ensure_collection()
    live = store.describe()
    assert store.manifest.compare(live) == []
    assert live["dense_vectors"]["dense"]["size"] == 1024
    assert live["sparse_vectors"]["bm25"]["modifier"] == "idf"
    assert services.settings.manifest_path.exists()


@pytest.mark.qdrant
@pytest.mark.models
def test_dense_and_sparse_search_return_the_right_chunks(services: Services) -> None:
    store = services.vector_store
    store.upsert_chunks(_points(services, [ARABIC_ELEVATOR, ARABIC_NOTICE, ENGLISH_DEPOSIT]))
    assert store.count() == 3

    dense = store.search_dense(services.embedder.encode_query("من يدفع إصلاح المصعد؟"), limit=3)
    assert dense and dense[0].chunk_id == "chk_test_0"

    sparse = store.search_sparse("إصلاح المصعد", limit=3)
    assert sparse and sparse[0].chunk_id == "chk_test_0"

    english = store.search_sparse("security deposit", limit=3)
    assert english and english[0].chunk_id == "chk_test_2"


@pytest.mark.qdrant
@pytest.mark.models
def test_metadata_filter_restricts_results(services: Services) -> None:
    store = services.vector_store
    store.upsert_chunks(_points(services, [ARABIC_ELEVATOR, ENGLISH_DEPOSIT]))
    filtered = store.search_dense(
        services.embedder.encode_query("deposit"),
        limit=5,
        query_filter=build_filter(languages=["en"]),
    )
    assert filtered and all(point.payload["language"] == "en" for point in filtered)


@pytest.mark.qdrant
@pytest.mark.models
def test_schema_mismatch_raises_and_leaves_the_collection_alone(services: Services) -> None:
    collection = services.settings.vectorstore.collection
    client = QdrantClient(url=services.settings.vectorstore.url, timeout=10)
    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": models.VectorParams(size=768, distance=models.Distance.COSINE)},
    )
    with pytest.raises(CollectionMismatch) as error:
        services.vector_store.ensure_collection()
    assert any("dense size" in item for item in error.value.details["differences"])
    assert client.collection_exists(collection), "a mismatch must never drop the collection"
    assert client.get_collection(collection).config.params.vectors["dense"].size == 768


@pytest.mark.qdrant
@pytest.mark.models
def test_delete_document_removes_only_its_points(services: Services) -> None:
    store = services.vector_store
    other = ChunkPoint(
        chunk_id="chk_test_other",
        document_id="doc_other",
        page_number=1,
        chunk_index=0,
        text=ENGLISH_DEPOSIT,
        text_normalized=ENGLISH_DEPOSIT,
        filename="other.pdf",
        language="en",
        vector=services.embedder.encode_documents([ENGLISH_DEPOSIT]).vectors[0],
    )
    store.upsert_chunks(_points(services, [ARABIC_ELEVATOR]) + [other])
    assert store.count() == 2
    store.delete_document("doc_test")
    assert store.count() == 1
    remaining = store.search_dense(services.embedder.encode_query("deposit"), limit=5)
    assert [point.chunk_id for point in remaining] == ["chk_test_other"]
