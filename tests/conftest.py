"""Shared test fixtures.

Ordinary tests never touch the network or a live LLM. Tests that need the ONNX models
or a running Qdrant server are marked and skipped when those are absent.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bayyina.api.app import create_app
from bayyina.config.settings import PROJECT_ROOT, Settings
from bayyina.documents.service import DocumentService
from bayyina.embeddings.onnx_bge_m3 import OnnxBgeM3Embedder
from bayyina.retrieval.rerank import OnnxCrossEncoderReranker, SubprocessReranker
from bayyina.services import Services

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

TESSDATA = PROJECT_ROOT / "models" / "tessdata"


def pytest_addoption(parser: pytest.Parser) -> None:
    """Opt-in switches for tests that need a real model on disk.

    Flags rather than environment variables on purpose: an environment variable prefixed with
    the settings prefix can be scrubbed from a child process, and then the test silently skips
    and reads as "verified". A flag cannot be lost that way.
    """
    parser.addoption(
        "--hf-embedder-model",
        action="store",
        default=None,
        help="local directory of a Hugging Face embedding model; runs the hf embedder tests",
    )
    parser.addoption(
        "--hf-reranker-model",
        action="store",
        default=None,
        help="local directory of a Hugging Face cross-encoder; runs the hf reranker tests",
    )


@pytest.fixture(scope="session")
def sample_documents(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    import sample_docs

    directory = tmp_path_factory.mktemp("samples")
    return {
        "ar": sample_docs.build_arabic_sample(directory / "lease_ar.pdf"),
        "en": sample_docs.build_english_sample(directory / "lease_en.pdf"),
    }


def build_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "environment": "test",
        "log_json": False,
        "log_level": "WARNING",
        "base_dir": tmp_path,
        "database": {"path": tmp_path / "bayyina.db"},
        "storage": {"root": tmp_path / "storage"},
        "api": {"api_key": None, "max_upload_bytes": 20 * 1024 * 1024},
        "chunking": {"chunk_size_chars": 600, "chunk_overlap_chars": 100, "min_chunk_chars": 20},
        "ocr": {"tessdata_dir": TESSDATA, "dpi": 200},
        "vectorstore": {"collection": f"bayyina_test_{uuid.uuid4().hex[:8]}"},
        "embeddings": {"model_dir": PROJECT_ROOT / "models" / "bge-m3-onnx"},
        "reranker": {"model_dir": PROJECT_ROOT / "models" / "jina-reranker-v2"},
        "ingestion": {"retry_backoff_seconds": 0},
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return build_settings(tmp_path)


def qdrant_reachable(settings: Settings) -> bool:
    from qdrant_client import QdrantClient

    try:
        QdrantClient(url=settings.vectorstore.url, timeout=5).get_collections()
        return True
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _service_requirements(request: pytest.FixtureRequest, settings: Settings) -> Iterator[None]:
    """Skip tests whose marker names a service this machine does not have running."""
    if request.node.get_closest_marker("models"):
        if not settings.embedding_model_path.exists():
            pytest.skip("ONNX models are not downloaded (run scripts/fetch_models.py)")
    if request.node.get_closest_marker("qdrant") and not qdrant_reachable(settings):
        pytest.skip("no Qdrant server at " + settings.vectorstore.url)
    yield
    # onnxruntime with the arena disabled still leaves freed blocks in the heap; hand
    # them back so a full run does not creep towards the host's memory ceiling
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # pragma: no cover - non glibc hosts
        pass
    if request.node.get_closest_marker("qdrant"):
        from qdrant_client import QdrantClient

        try:
            QdrantClient(url=settings.vectorstore.url, timeout=5).delete_collection(
                settings.vectorstore.collection
            )
        except Exception:
            pass


@pytest.fixture(scope="session")
def shared_embedder() -> OnnxBgeM3Embedder | None:
    """One embedding session for the whole test run: each session costs ~570 MB of RSS."""
    settings = Settings(
        environment="test",
        base_dir=PROJECT_ROOT,
        # smaller windows and batches: this host has 1.9 GiB and two models to fit
        embeddings={"model_dir": PROJECT_ROOT / "models" / "bge-m3-onnx", "max_tokens": 384, "batch_size": 2},
    )
    if not settings.embedding_model_path.exists():
        return None
    return OnnxBgeM3Embedder(
        settings.embeddings,
        model_path=settings.embedding_model_path,
        tokenizer_path=settings.embedding_tokenizer_path,
    )


@pytest.fixture(scope="session")
def shared_reranker():
    """One reranker for the whole run, loaded only when a test actually reranks."""
    settings = Settings(
        environment="test",
        base_dir=PROJECT_ROOT,
        reranker={"model_dir": PROJECT_ROOT / "models" / "jina-reranker-v2", "max_tokens": 256, "batch_size": 4},
    )
    if not settings.reranker_model_path.exists():
        return None
    # the production path: a worker process, so the test process does not hold the model
    reranker = SubprocessReranker(
        settings.reranker,
        model_path=settings.reranker_model_path,
        tokenizer_path=settings.reranker_tokenizer_path,
    )
    yield reranker
    reranker.close()


@pytest.fixture
def services(
    settings: Settings,
    shared_embedder: OnnxBgeM3Embedder | None,
    shared_reranker,
) -> Iterator[Services]:
    instance = Services(settings, embedder=shared_embedder, reranker=shared_reranker)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def manual_documents(services: Services) -> DocumentService:
    """Document service with no background worker, so a test can run the pipeline itself."""
    return DocumentService(
        settings=services.settings,
        documents=services.documents_repo,
        chunks=services.chunks_repo,
        pages=services.pages_repo,
        jobs=services.jobs_repo,
        storage=services.storage,
        scheduler=None,
    )


@pytest.fixture
def client(
    settings: Settings,
    shared_embedder: OnnxBgeM3Embedder | None,
    shared_reranker,
) -> Iterator[TestClient]:
    app = create_app(
        settings,
        services_factory=lambda s: Services(
            s, embedder=shared_embedder, reranker=shared_reranker
        ),
    )
    with TestClient(app) as test_client:
        yield test_client
