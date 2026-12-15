"""Which reranker to build, from settings: the same two backends as the embedder."""

from __future__ import annotations

from pathlib import Path

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import RerankerSettings
from bayyina.retrieval.rerank import (
    LazyReranker,
    OnnxCrossEncoderReranker,
    Reranker,
    SubprocessReranker,
)

BACKENDS = ("onnx", "hf")


def build_reranker(
    settings: RerankerSettings,
    *,
    onnx_model_path: Path | None = None,
    onnx_tokenizer_path: Path | None = None,
) -> Reranker | None:
    if not settings.enabled:
        return None
    if settings.backend not in BACKENDS:
        raise ConfigurationError(
            f"unknown reranker backend {settings.backend!r}",
            details={"known": list(BACKENDS)},
        )

    def build_direct() -> Reranker:
        if settings.backend == "onnx":
            if onnx_model_path is None or onnx_tokenizer_path is None:
                raise ConfigurationError("the onnx reranker needs model and tokenizer paths")
            return OnnxCrossEncoderReranker(
                settings, model_path=onnx_model_path, tokenizer_path=onnx_tokenizer_path
            )
        from bayyina.retrieval.hf_reranker import HfCrossEncoderReranker

        return HfCrossEncoderReranker(settings)

    if settings.mode == "subprocess":
        return SubprocessReranker(
            settings,
            model_path=onnx_model_path,
            tokenizer_path=onnx_tokenizer_path,
        )
    return LazyReranker(build_direct)
