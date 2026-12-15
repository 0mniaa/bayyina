"""Embeddings from a transformers model: a local directory or a HuggingFace repo id.

This backend exists so a machine that already holds safetensors weights (a normal PyTorch
install, a downloaded model cache) can use them without exporting to ONNX first. Point
`embedding.model_id` at a directory or a repo id; nothing else changes.

torch and transformers are imported inside `_load`, so the rest of the application keeps
working on a machine that only ever uses the ONNX backend.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import EmbeddingSettings
from bayyina.embeddings.base import EmbeddingBatch
from bayyina.embeddings.pooling import l2_normalize, pool_hidden
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)

_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def resolve_model_source(model_id: str) -> str:
    """A local directory is used as-is; anything else is passed to transformers as a repo id.

    Checked here so a typo produces one clear error instead of a confusing Hub download.
    """
    candidate = Path(model_id).expanduser()
    if candidate.is_dir():
        return str(candidate)
    return model_id


class HfEmbedder:
    def __init__(self, settings: EmbeddingSettings) -> None:
        self._settings = settings
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._settings.model_id or str(self._settings.model_dir)

    @property
    def dimension(self) -> int:
        return self._settings.dimension

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._torch, self._model, self._tokenizer
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - depends on the machine
                raise ConfigurationError(
                    "the hf embedding backend needs torch and transformers: "
                    'pip install -e ".[hf]"',
                    details={"missing": str(exc)},
                ) from exc

            source = resolve_model_source(self._settings.model_id)
            started = time.perf_counter()
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(self._settings.tokenizer_path or source),
                    trust_remote_code=self._settings.trust_remote_code,
                )
                dtype = getattr(torch, _DTYPES[self._settings.dtype])
                try:
                    # transformers 5 renamed torch_dtype to dtype; 4.x only knows the old name
                    model = AutoModel.from_pretrained(
                        source, trust_remote_code=self._settings.trust_remote_code, dtype=dtype
                    )
                except TypeError:  # pragma: no cover - transformers 4.x
                    model = AutoModel.from_pretrained(
                        source, trust_remote_code=self._settings.trust_remote_code, torch_dtype=dtype
                    )
            except Exception as exc:  # transformers raises a wide range of errors
                raise ConfigurationError(
                    f"could not load the embedding model {self._settings.model_id!r}: {exc}",
                    details={"source": source},
                ) from exc
            model.eval()
            model.to(self._settings.device)

            hidden = getattr(model.config, "hidden_size", None) or getattr(
                model.config, "d_model", None
            )
            if hidden and int(hidden) != self._settings.dimension:
                raise ConfigurationError(
                    "embedding.dimension does not match the model: set it before indexing, "
                    "because the dimension decides the collection and the manifest",
                    details={"model_hidden_size": int(hidden), "configured": self._settings.dimension},
                )

            self._torch, self._model, self._tokenizer = torch, model, tokenizer
            logger.info(
                "hf_embedding_model_loaded",
                source=source,
                load_ms=round((time.perf_counter() - started) * 1000, 1),
                dimension=self._settings.dimension,
                pooling=self._settings.pooling,
                normalize=self._settings.normalize,
            )
            return self._torch, self._model, self._tokenizer

    def count_tokens(self, texts: list[str]) -> list[int]:
        _, _, tokenizer = self._load()
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=True,
            max_length=self._settings.max_tokens,
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        return self._encode([self._settings.document_prefix + text for text in texts])

    def encode_query(self, text: str) -> list[float]:
        return self._encode([self._settings.query_prefix + text]).vectors[0]

    def _encode(self, texts: list[str]) -> EmbeddingBatch:
        if not texts:
            return EmbeddingBatch(vectors=[], token_counts=[])
        torch, model, tokenizer = self._load()
        started = time.perf_counter()
        vectors: list[list[float]] = []
        token_counts: list[int] = []
        batch_size = self._settings.batch_size
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self._settings.max_tokens,
                return_tensors="pt",
            )
            token_counts.extend(int(mask.sum()) for mask in encoded["attention_mask"])
            encoded = {key: value.to(self._settings.device) for key, value in encoded.items()}
            with torch.no_grad():
                output = model(**encoded)
            hidden = output.last_hidden_state.detach().to(torch.float32).cpu().numpy()
            mask = encoded["attention_mask"].detach().cpu().numpy()
            pooled = pool_hidden(hidden, mask, self._settings.pooling).astype(np.float32)
            if self._settings.normalize:
                pooled = l2_normalize(pooled)
            vectors.extend(pooled.tolist())
        logger.info(
            "hf_embedding_encoded",
            texts=len(texts),
            ms=round((time.perf_counter() - started) * 1000, 1),
            pooling=self._settings.pooling,
        )
        return EmbeddingBatch(vectors=vectors, token_counts=token_counts)
