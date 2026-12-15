from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from bayyina.config.settings import Settings


def _base(tmp_path: Path) -> dict[str, object]:
    return {
        "environment": "test",
        "base_dir": tmp_path,
        "database": {"path": tmp_path / "db.sqlite"},
        "storage": {"root": tmp_path / "storage"},
    }


def test_overlap_must_be_smaller_than_chunk_size(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Settings(**_base(tmp_path), chunking={"chunk_size_chars": 500, "chunk_overlap_chars": 500})


def test_retrieval_limits_must_be_ordered(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Settings(
            **_base(tmp_path),
            retrieval={"fused_top_k": 5, "dense_top_k": 3, "sparse_top_k": 3},
        )
    with pytest.raises(ValidationError):
        Settings(**_base(tmp_path), retrieval={"final_top_k": 10, "rerank_top_n": 5})


def test_production_requires_an_api_key(tmp_path: Path) -> None:
    base = _base(tmp_path)
    base["environment"] = "production"
    with pytest.raises(ValidationError):
        Settings(**base)
    settings = Settings(**{**base, "api": {"api_key": "secret"}})
    assert settings.api.api_key is not None


def test_paths_resolve_against_base_dir(tmp_path: Path) -> None:
    settings = Settings(**_base(tmp_path), embeddings={"model_dir": Path("models/m")})
    assert settings.embedding_model_path == tmp_path / "models/m" / "model_int8.onnx"
    assert settings.database_path == tmp_path / "db.sqlite"
