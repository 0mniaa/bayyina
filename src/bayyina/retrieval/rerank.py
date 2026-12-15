"""Cross-encoder reranking.

A cross-encoder reads the query and the chunk together, which is much more accurate than
comparing two independent vectors and much more expensive. It runs only on the fused
candidates (20 by default), never on the whole collection.

Model: jina-reranker-v2-base-multilingual int8 ONNX (280 MB, Arabic and English). The
model named in the prompt, bge-reranker-v2-m3, is 568 MB in its int8 export and does not
fit next to the 568 MB embedder on a CPU-only 1.9 GiB host. Swapping back is one setting.
"""

from __future__ import annotations

import json
import select
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from bayyina.common.errors import ConfigurationError, TransientFailure, UpstreamFailure
from bayyina.config.settings import RerankerSettings
from bayyina.observability import metrics
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class OnnxCrossEncoderReranker:
    name = "jina-reranker-v2-base-multilingual-int8"

    def __init__(self, settings: RerankerSettings, *, model_path: Path, tokenizer_path: Path) -> None:
        self._settings = settings
        self._model_path = model_path
        self._tokenizer_path = tokenizer_path
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        """Load the model now instead of on the first score call."""
        self._load()

    def _load(self) -> tuple[ort.InferenceSession, Tokenizer]:
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return self._session, self._tokenizer
            for path in (self._model_path, self._tokenizer_path):
                if not path.exists():
                    raise ConfigurationError(
                        "reranker model files are missing; run scripts/fetch_models.py",
                        details={"missing": str(path)},
                    )
            options = ort.SessionOptions()
            options.intra_op_num_threads = self._settings.intra_op_threads
            options.inter_op_num_threads = 1
            # this host has a hard 2 GB envelope: the arena reserves memory the model never
            # uses, and both models must fit beside Qdrant and the API
            options.enable_cpu_mem_arena = False
            try:
                session = ort.InferenceSession(
                    str(self._model_path), options, providers=["CPUExecutionProvider"]
                )
            except Exception as exc:
                raise ConfigurationError(f"could not load the reranker: {exc}") from exc
            tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
            tokenizer.enable_truncation(max_length=self._settings.max_tokens)
            tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
            self._session, self._tokenizer = session, tokenizer
            logger.info("reranker_loaded", path=str(self._model_path))
            return session, tokenizer

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        session, tokenizer = self._load()
        started = time.perf_counter()
        scores: list[float] = []
        try:
            for start in range(0, len(documents), self._settings.batch_size):
                batch = documents[start : start + self._settings.batch_size]
                encodings = tokenizer.encode_batch([(query, document) for document in batch])
                input_ids = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
                attention_mask = np.array(
                    [encoding.attention_mask for encoding in encodings], dtype=np.int64
                )
                feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
                if any(item.name == "token_type_ids" for item in session.get_inputs()):
                    feeds["token_type_ids"] = np.array(
                        [encoding.type_ids for encoding in encodings], dtype=np.int64
                    )
                logits = session.run(None, feeds)[0]
                scores.extend(np.asarray(logits).reshape(-1).astype(float).tolist())
        except (ConfigurationError, TransientFailure):
            raise
        except Exception as exc:
            raise TransientFailure(f"reranking failed: {exc}") from exc
        metrics.RERANK_LATENCY.observe(time.perf_counter() - started)
        return scores


class SubprocessReranker:
    """Reranker in a child process, spawned on demand and stopped when idle."""

    name = "jina-reranker-v2-base-multilingual-int8 (worker)"

    def __init__(
        self,
        settings: RerankerSettings,
        *,
        model_path: Path | None = None,
        tokenizer_path: Path | None = None,
        python_executable: str | None = None,
    ) -> None:
        self._settings = settings
        self._model_path = model_path
        self._tokenizer_path = tokenizer_path
        self._python = python_executable or sys.executable
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._requests = 0

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _spawn(self) -> subprocess.Popen[str]:
        if self.is_running:
            return self._process  # type: ignore[return-value]
        if self._settings.backend == "onnx":
            for path in (self._model_path, self._tokenizer_path):
                if path is None or not path.exists():
                    raise ConfigurationError(
                        "reranker model files are missing; run scripts/fetch_models.py",
                        details={"missing": str(path)},
                    )
        command = [
            self._python,
            "-m",
            "bayyina.retrieval.rerank_worker",
            "--backend",
            self._settings.backend,
            "--model-id",
            self._settings.model_id or "",
            "--model-path",
            str(self._model_path or ""),
            "--tokenizer-path",
            str(self._tokenizer_path or ""),
            "--max-tokens",
            str(self._settings.max_tokens),
            "--batch-size",
            str(self._settings.batch_size),
            "--threads",
            str(self._settings.intra_op_threads),
            "--idle-timeout",
            str(self._settings.idle_timeout_seconds),
            "--device",
            self._settings.device,
            "--score-activation",
            self._settings.score_activation,
        ]
        logger.info("reranker_worker_starting", command=command)
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        ready = self._read_line(process, timeout=180.0)
        if not ready or not json.loads(ready).get("ready"):
            process.kill()
            raise UpstreamFailure("the reranker worker did not start", details={"line": ready})
        self._process = process
        logger.info("reranker_worker_ready", pid=process.pid)
        return process

    def _read_line(self, process: subprocess.Popen[str], *, timeout: float) -> str | None:
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], timeout)
        if not ready:
            return None
        return process.stdout.readline()

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        with self._lock:
            last_error: Exception | None = None
            for attempt in (1, 2):
                try:
                    process = self._spawn()
                    self._requests += 1
                    assert process.stdin is not None
                    process.stdin.write(
                        json.dumps({"id": self._requests, "query": query, "documents": documents},
                                   ensure_ascii=False)
                        + "\n"
                    )
                    process.stdin.flush()
                    line = self._read_line(process, timeout=self._settings.request_timeout_seconds)
                    if line is None:
                        raise UpstreamFailure("the reranker worker did not answer in time")
                    payload = json.loads(line)
                    if payload.get("error"):
                        raise UpstreamFailure(f"reranker worker error: {payload['error']}")
                    return [float(score) for score in payload["scores"]]
                except (OSError, ValueError, UpstreamFailure) as exc:
                    last_error = exc
                    logger.warning("reranker_worker_retry", attempt=attempt, error=str(exc))
                    self.close()
            raise UpstreamFailure(f"reranking failed: {last_error}")

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
            process.wait(timeout=10)
        except Exception:
            process.kill()
        logger.info("reranker_worker_stopped")


class LazyReranker:
    """Load the reranker on first use: 280 MB of RSS that an idle process does not need."""

    def __init__(self, factory) -> None:  # noqa: ANN001 - callable returning a Reranker
        self._factory = factory
        self._resolved: Reranker | None = None
        self.name = "lazy-reranker"

    def load(self) -> Reranker:
        """Load the model now instead of on the first query."""
        if self._resolved is None:
            self._resolved = self._factory()
        return self._resolved

    def score(self, query: str, documents: list[str]) -> list[float]:
        return self.load().score(query, documents)
