"""BGE-M3 dense embeddings on CPU, int8 ONNX.

BGE-M3's dense vector is the CLS token of the last hidden state, L2 normalised. The int8
export is 568 MB instead of 2.27 GB of fp32 torch weights, which is the difference between
running and not running on a CPU-only host.

The session is created lazily: importing the application must not cost half a gigabyte.
"""

from __future__ import annotations

import ctypes
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from bayyina.common.errors import ConfigurationError, TransientFailure
from bayyina.config.settings import EmbeddingSettings
from bayyina.embeddings.base import EmbeddingBatch
from bayyina.observability import metrics
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


def _trim_heap() -> None:
    """Return freed onnxruntime buffers to the OS.

    With the memory arena disabled onnxruntime frees its per-run buffers, but glibc keeps
    them on the heap. On a 1.9 GiB host that retained memory is the difference between the
    process living and being killed, so it is handed back after every encode.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:  # pragma: no cover - non glibc hosts
        pass


class OnnxBgeM3Embedder:
    def __init__(self, settings: EmbeddingSettings, *, model_path: Path, tokenizer_path: Path) -> None:
        self._settings = settings
        self._model_path = model_path
        self._tokenizer_path = tokenizer_path
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._lock = threading.Lock()

    @property
    def dimension(self) -> int:
        return self._settings.dimension

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def _load(self) -> tuple[ort.InferenceSession, Tokenizer]:
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer
            for path in (self._model_path, self._tokenizer_path):
                if not path.exists():
                    raise ConfigurationError(
                        "embedding model files are missing; run scripts/fetch_models.py",
                        details={"missing": str(path)},
                    )
            options = ort.SessionOptions()
            options.intra_op_num_threads = self._settings.intra_op_threads
            options.inter_op_num_threads = 1
            # this host has a hard 2 GB envelope: the arena reserves memory the model never
            # uses, and both models must fit beside Qdrant and the API
            options.enable_cpu_mem_arena = False
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            started = time.perf_counter()
            try:
                session = ort.InferenceSession(
                    str(self._model_path), options, providers=["CPUExecutionProvider"]
                )
            except Exception as exc:  # onnxruntime raises its own exception types
                raise ConfigurationError(f"could not load the embedding model: {exc}") from exc
            tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
            tokenizer.enable_truncation(max_length=self._settings.max_tokens)
            tokenizer.enable_padding(pad_id=1, pad_token="[PAD]")
            self._session, self._tokenizer = session, tokenizer
            logger.info(
                "embedding_model_loaded",
                path=str(self._model_path),
                load_ms=round((time.perf_counter() - started) * 1000, 1),
                dimension=self._settings.dimension,
            )
            return session, tokenizer

    def count_tokens(self, texts: list[str]) -> list[int]:
        _, tokenizer = self._load()
        return [len(encoding.ids) for encoding in tokenizer.encode_batch(texts, add_special_tokens=True)]

    def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        return self._encode(texts, kind="document")

    def encode_query(self, text: str) -> list[float]:
        return self._encode([text], kind="query").vectors[0]

    def _encode(self, texts: list[str], *, kind: str) -> EmbeddingBatch:
        if not texts:
            return EmbeddingBatch(vectors=[], token_counts=[])
        session, tokenizer = self._load()
        started = time.perf_counter()
        # Sorting by length before batching keeps padding (and the small numeric variance
        # int8 kernels show under padding) to a minimum. Results are restored afterwards.
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors: list[list[float] | None] = [None] * len(texts)
        token_counts: list[int] = [0] * len(texts)
        batch_size = self._settings.batch_size
        try:
            for start in range(0, len(order), batch_size):
                positions = order[start : start + batch_size]
                batch = [texts[index] for index in positions]
                encodings = tokenizer.encode_batch(batch)
                input_ids = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
                attention_mask = np.array(
                    [encoding.attention_mask for encoding in encodings], dtype=np.int64
                )
                outputs = session.run(
                    None, {"input_ids": input_ids, "attention_mask": attention_mask}
                )
                hidden = outputs[0]
                if hidden.shape[-1] != self._settings.dimension:
                    raise ConfigurationError(
                        "embedding model output does not match the configured dimension",
                        details={
                            "model_dimension": int(hidden.shape[-1]),
                            "configured_dimension": self._settings.dimension,
                        },
                    )
                pooled = hidden[:, 0, :]
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                normalized = pooled / norms
                for position, vector, encoding in zip(
                    positions, normalized.astype(np.float32).tolist(), encodings, strict=True
                ):
                    vectors[position] = vector
                    token_counts[position] = len(encoding.ids)
        except (ConfigurationError, TransientFailure):
            raise
        except Exception as exc:
            raise TransientFailure(f"embedding failed: {exc}") from exc
        _trim_heap()
        metrics.EMBEDDING_LATENCY.labels(kind=kind).observe(time.perf_counter() - started)
        logger.debug(
            "embedded",
            kind=kind,
            texts=len(texts),
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return EmbeddingBatch(vectors=[vector or [] for vector in vectors], token_counts=token_counts)
