"""Which embedder to build, from settings.

Two backends: `onnx` (the int8 export, the default) and `hf` (a transformers model from a
local directory or a repo id). Adding a third means adding a branch here and nothing else:
everything downstream takes the `Embedder` protocol.
"""

from __future__ import annotations

from pathlib import Path

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import EmbeddingSettings
from bayyina.embeddings.base import Embedder

BACKENDS = ("onnx", "hf")


def build_embedder(
    settings: EmbeddingSettings,
    *,
    onnx_model_path: Path | None = None,
    onnx_tokenizer_path: Path | None = None,
) -> Embedder:
    if settings.backend == "onnx":
        from bayyina.embeddings.onnx_bge_m3 import OnnxBgeM3Embedder

        if onnx_model_path is None or onnx_tokenizer_path is None:
            raise ConfigurationError(
                "the onnx backend needs the model and tokenizer paths from settings",
                details={"backend": settings.backend},
            )
        return OnnxBgeM3Embedder(
            settings, model_path=onnx_model_path, tokenizer_path=onnx_tokenizer_path
        )
    if settings.backend == "hf":
        from bayyina.embeddings.hf_embedder import HfEmbedder

        return HfEmbedder(settings)
    raise ConfigurationError(
        f"unknown embedding backend {settings.backend!r}",
        details={"known": list(BACKENDS)},
    )
