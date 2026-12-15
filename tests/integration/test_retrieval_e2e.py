"""End to end retrieval across two processes.

One process ingests (OCR + embeddings + indexing), a second one queries (dense + BM25 +
RRF + reranker + sufficiency). They are separate because this host cannot hold the
embedder, the reranker worker and the ingestion subprocesses in one address space; the
seam is a data directory, not a mock.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[2]
SERVER = os.environ.get("BAYYINA_VECTORSTORE__URL", "http://127.0.0.1:6333")


def _run(script: str, data_dir: Path, collection: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / script),
            "--data-dir",
            str(data_dir),
            "--collection",
            collection,
        ],
        capture_output=True,
        text=True,
        timeout=900,
        cwd=str(ROOT),
    )


@pytest.mark.qdrant
@pytest.mark.models
@pytest.mark.slow
def test_ingest_then_query_in_separate_processes(tmp_path: Path) -> None:
    collection = f"bayyina_e2e_{uuid.uuid4().hex[:8]}"
    try:
        ingest = _run("e2e_ingest.py", tmp_path, collection)
        assert ingest.returncode == 0, ingest.stderr[-3000:]
        summary = json.loads(ingest.stdout.strip().splitlines()[-1])
        assert all(document["status"] == "indexed" for document in summary["documents"])
        assert summary["points"] == sum(document["chunks"] for document in summary["documents"])
        assert all(document["ocr_pages"] == 1 for document in summary["documents"])

        query = _run("e2e_retrieval.py", tmp_path, collection)
        assert query.returncode == 0, query.stderr[-3000:]
        report = json.loads(query.stdout)

        for entry in report["queries"]:
            assert entry["sufficient"] is True, entry
            assert entry["top"]["filename"] == (
                "lease_ar.pdf" if entry["id"].startswith("ar") else "lease_en.pdf"
            ), entry
            assert entry["top"]["rerank"] is not None, "the reranker must have scored the result"
            assert entry["top"]["dense_rank"] or entry["top"]["sparse_rank"], entry
        assert report["off_topic"]["sufficient"] is False
    finally:
        try:
            QdrantClient(url=SERVER, timeout=10).delete_collection(collection)
        except Exception:
            pass
