"""API tests through the real application, with real ingestion behind the upload."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bayyina.api.app import create_app
from bayyina.config.settings import Settings
from tests.conftest import build_settings


def _wait_until(client: TestClient, document_id: str, statuses: set[str], timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/documents/{document_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in statuses:
            return payload
        time.sleep(0.2)
    raise AssertionError(f"document {document_id} did not reach {statuses}")


def test_health_endpoints(client: TestClient) -> None:
    assert client.get("/health/live").json()["status"] == "ok"
    ready = client.get("/health/ready").json()
    assert ready["status"] == "ok"
    assert ready["checks"]["database"] == "ok"
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "bayyina_http_requests_total" in metrics.text


@pytest.mark.slow
@pytest.mark.qdrant
@pytest.mark.models
def test_upload_process_and_read_chunks(client: TestClient, sample_documents: dict[str, Path]) -> None:
    content = sample_documents["ar"].read_bytes()
    response = client.post(
        "/api/v1/documents",
        files={"file": ("lease_ar.pdf", content, "application/pdf")},
    )
    assert response.status_code == 202, response.text
    created = response.json()
    assert created["deduplicated"] is False
    document_id = created["document"]["id"]

    finished = _wait_until(client, document_id, {"indexed", "chunked", "failed"})
    assert finished["status"] in {"indexed", "chunked"}, finished
    assert finished["page_count"] == 3
    assert finished["ocr_pages"] == 1

    chunks = client.get(f"/api/v1/documents/{document_id}/chunks").json()
    assert chunks and all(chunk["page_number"] in {1, 2, 3} for chunk in chunks)

    pages = client.get(f"/api/v1/documents/{document_id}/pages").json()
    assert [page["page_number"] for page in pages] == [1, 2, 3]
    assert pages[2]["ocr_used"] is True

    listing = client.get("/api/v1/documents").json()
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == document_id


@pytest.mark.slow
@pytest.mark.qdrant
@pytest.mark.models
def test_duplicate_upload_returns_the_same_document(
    client: TestClient, sample_documents: dict[str, Path]
) -> None:
    content = sample_documents["en"].read_bytes()
    first = client.post(
        "/api/v1/documents", files={"file": ("a.pdf", content, "application/pdf")}
    ).json()
    second = client.post(
        "/api/v1/documents", files={"file": ("b.pdf", content, "application/pdf")}
    ).json()
    assert second["deduplicated"] is True
    assert second["document"]["id"] == first["document"]["id"]


def test_api_key_is_enforced_when_configured(tmp_path: Path) -> None:
    settings: Settings = build_settings(tmp_path, api={"api_key": "secret-key"})
    with TestClient(create_app(settings)) as protected:
        assert protected.get("/api/v1/documents").status_code == 401
        assert (
            protected.get("/api/v1/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        )
        assert (
            protected.get("/api/v1/documents", headers={"X-API-Key": "secret-key"}).status_code
            == 200
        )
        assert protected.get("/health/live").status_code == 200


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_search_endpoint_returns_evidence_and_sufficiency(
    client: TestClient, sample_documents: dict[str, Path]
) -> None:
    content = sample_documents["ar"].read_bytes()
    created = client.post(
        "/api/v1/documents", files={"file": ("lease_ar.pdf", content, "application/pdf")}
    ).json()
    _wait_until(client, created["document"]["id"], {"indexed"}, timeout=120)

    response = client.post("/api/v1/search", json={"query": "من يتحمل إصلاح المصعد؟"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["sufficient"] is True
    assert payload["results"]
    assert payload["results"][0]["page_number"] == 3
    assert payload["results"][0]["source"] == "ocr"
    assert payload["results"][0]["rerank_score"] is not None


def test_unknown_document_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/documents/doc_missing")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
