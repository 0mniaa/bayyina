"""The embedding registry, per-model config, and the collection keyed to the model."""

from __future__ import annotations

import numpy as np
import pytest

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import EmbeddingSettings, Settings
from bayyina.embeddings.base import EmbeddingBatch
from bayyina.embeddings.hf_embedder import HfEmbedder, resolve_model_source
from bayyina.embeddings.pooling import l2_normalize, pool_hidden
from bayyina.embeddings.registry import build_embedder
from bayyina.retrieval.hf_reranker import HfCrossEncoderReranker
from bayyina.retrieval.rerank_registry import build_reranker


def _hidden() -> tuple[np.ndarray, np.ndarray]:
    # batch of 2, 3 tokens, 2 dimensions; the second row is padded after two tokens
    hidden = np.array(
        [
            [[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]],
            [[4.0, 0.0], [0.0, 5.0], [9.0, 9.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 1], [1, 1, 0]], dtype=np.float32)
    return hidden, mask


def test_cls_pooling_takes_the_first_token() -> None:
    hidden, mask = _hidden()
    pooled = pool_hidden(hidden, mask, "cls")
    assert pooled.tolist() == [[1.0, 0.0], [4.0, 0.0]]


def test_mean_pooling_ignores_padding() -> None:
    hidden, mask = _hidden()
    pooled = pool_hidden(hidden, mask, "mean")
    assert np.allclose(pooled[0], [4 / 3, 5 / 3])
    # the padded third token must not pull the second row towards 9
    assert np.allclose(pooled[1], [2.0, 2.5])


def test_last_token_pooling_uses_the_last_real_token() -> None:
    hidden, mask = _hidden()
    pooled = pool_hidden(hidden, mask, "last_token")
    assert pooled[0].tolist() == [3.0, 3.0]
    assert pooled[1].tolist() == [0.0, 5.0], "the padded slot must be skipped"


def test_unknown_pooling_is_rejected() -> None:
    hidden, mask = _hidden()
    with pytest.raises(ValueError):
        pool_hidden(hidden, mask, "max")


def test_l2_normalize_makes_unit_vectors() -> None:
    vectors = np.array([[3.0, 4.0]], dtype=np.float32)
    assert np.allclose(l2_normalize(vectors), [[0.6, 0.8]])


def test_registry_builds_the_onnx_backend_by_default(tmp_path) -> None:
    settings = EmbeddingSettings()
    embedder = build_embedder(
        settings, onnx_model_path=tmp_path / "m.onnx", onnx_tokenizer_path=tmp_path / "t.json"
    )
    assert type(embedder).__name__ == "OnnxBgeM3Embedder"
    assert embedder.dimension == settings.dimension


def test_registry_builds_the_hf_backend() -> None:
    settings = EmbeddingSettings(backend="hf", model_id="BAAI/bge-m3", pooling="cls")
    embedder = build_embedder(settings)
    assert isinstance(embedder, HfEmbedder)
    assert embedder.dimension == settings.dimension


def test_registry_rejects_an_unknown_backend() -> None:
    settings = EmbeddingSettings.model_construct(backend="tei", model_id="x")
    with pytest.raises(ConfigurationError):
        build_embedder(settings, onnx_model_path=None, onnx_tokenizer_path=None)


def test_hf_backend_requires_a_model_id() -> None:
    with pytest.raises(ValueError, match="model_id is required"):
        EmbeddingSettings(backend="hf")


def test_a_local_directory_is_used_as_is() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        assert resolve_model_source(directory) == directory
    assert resolve_model_source("BAAI/bge-m3") == "BAAI/bge-m3"


def test_prefixes_are_applied_per_side() -> None:
    class Capturing(HfEmbedder):
        def __init__(self, settings):  # noqa: D107 - test double
            super().__init__(settings)
            self.seen: list[str] = []

        def _encode(self, texts):  # noqa: D102 - test double
            self.seen.extend(texts)
            return EmbeddingBatch(vectors=[[0.0, 0.0]], token_counts=[1])

    embedder = Capturing(
        EmbeddingSettings(backend="hf", model_id="intfloat/multilingual-e5-small", query_prefix="query: ", document_prefix="passage: ")
    )
    embedder.encode_query("ما هو الإيجار؟")
    embedder.encode_documents(["عقد إيجار"])
    assert embedder.seen == ["query: ما هو الإيجار؟", "passage: عقد إيجار"]


def test_reranker_registry_returns_none_when_disabled() -> None:
    from bayyina.config.settings import RerankerSettings

    assert build_reranker(RerankerSettings(enabled=False)) is None


def test_reranker_registry_builds_the_hf_backend_in_process() -> None:
    from bayyina.config.settings import RerankerSettings

    reranker = build_reranker(
        RerankerSettings(backend="hf", model_id="BAAI/bge-reranker-v2-m3", mode="in_process")
    )
    assert reranker is not None
    assert isinstance(reranker._factory(), HfCrossEncoderReranker)  # noqa: SLF001 - lazy wrapper


def test_collection_follows_the_embedder_identity() -> None:
    bge = Settings(environment="test")
    qwen = Settings(
        environment="test",
        embeddings={"backend": "hf", "model_id": "Qwen/Qwen3-Embedding-0.6B", "pooling": "last_token"},
    )
    assert bge.vectorstore.collection != qwen.vectorstore.collection, "same dimension, different space"
    assert bge.vectorstore.collection.startswith("bayyina_chunks__")
    assert bge.embeddings.dimension == qwen.embeddings.dimension == 1024
    again = Settings(environment="test")
    assert again.vectorstore.collection == bge.vectorstore.collection, "derivation must be stable"


def test_collection_can_be_pinned_manually() -> None:
    settings = Settings(environment="test", vectorstore={"collection_auto": False})
    assert settings.vectorstore.collection == "bayyina_chunks"


def test_manifest_records_the_identity() -> None:
    from bayyina.vectorstore.manifest import CollectionManifest

    settings = Settings(environment="test")
    manifest = CollectionManifest.from_settings(settings)
    assert manifest.embedding_identity == settings.embeddings.identity
    assert manifest.embedding_identity.startswith("onnx:")


# ---------------------------------------------------------------------------------------------
# Opt-in real-weights test. It downloads nothing: point it at a directory you already have.
#     pytest tests/unit/test_embedding_backends.py --hf-embedder-model=<local dir or repo id>
# Verified on the build host with BAAI/bge-m3 loaded from a local snapshot in float16:
# dimension 1024, L2 norm 1.0, and an Arabic question scored 0.71 against its own clause
# versus 0.46 against an unrelated English clause.
# ---------------------------------------------------------------------------------------------
import os  # noqa: E402


def test_hf_backend_loads_real_weights_and_separates_arabic_from_english(
    request: pytest.FixtureRequest,
) -> None:
    # a flag, not an env var: a prefixed env var can be scrubbed from the child process and
    # then this test skips silently, which reads as "verified" when nothing ran
    model = request.config.getoption("--hf-embedder-model") or os.environ.get(
        "BAYYINA_TEST_HF_MODEL"
    )
    if not model:
        pytest.skip("pass --hf-embedder-model=<local model directory> to run this")
    embedder = HfEmbedder(
        EmbeddingSettings(
            backend="hf",
            model_id=model,
            pooling=os.environ.get("BAYYINA_TEST_HF_POOLING", "cls"),
            dimension=int(os.environ.get("BAYYINA_TEST_HF_DIMENSION", "1024")),
            dtype=os.environ.get("BAYYINA_TEST_HF_DTYPE", "float16"),
            batch_size=2,
        )
    )
    query = np.asarray(embedder.encode_query("من يتحمل مصاريف إصلاح المصعد؟"))
    documents = embedder.encode_documents(
        [
            "اتفق الطرفان على أن يتحمل المالك مصاريف إصلاح المصعد بالكامل.",
            "The tenant shall pay a security deposit refundable within 30 days.",
        ]
    ).vectors
    assert np.isclose(np.linalg.norm(query), 1.0, atol=1e-4), "normalisation is on by default"
    assert float(query @ np.asarray(documents[0])) > float(query @ np.asarray(documents[1]))
