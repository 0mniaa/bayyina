"""Cross-encoder reranking from a transformers model: a local directory or a repo id.

Same reason as the HF embedder: a machine with safetensors weights should not need an ONNX
export. `reranker.score_activation` says whether the model emits a raw logit or a probability.
"""

from __future__ import annotations

import threading
from pathlib import Path

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import RerankerSettings
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


class HfCrossEncoderReranker:
    def __init__(self, settings: RerankerSettings) -> None:
        self._settings = settings
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"{self._settings.model_id or self._settings.model_dir} (hf)"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        self._load()

    def _load(self):
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._torch, self._model, self._tokenizer
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - depends on the machine
                raise ConfigurationError(
                    "the hf reranker backend needs torch, transformers<5 and einops: "
                    'pip install -e ".[hf]"',
                    details={"missing": str(exc)},
                ) from exc
            source = Path(self._settings.model_id).expanduser()
            source_arg = str(source) if source.is_dir() else self._settings.model_id
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    str(self._settings.tokenizer_path or source_arg),
                    trust_remote_code=self._settings.trust_remote_code,
                )
                dtype = getattr(torch, self._settings.dtype)
                try:
                    # transformers 5 renamed torch_dtype to dtype; 4.x only knows the old name
                    model = AutoModelForSequenceClassification.from_pretrained(
                        source_arg,
                        trust_remote_code=self._settings.trust_remote_code,
                        num_labels=1,
                        dtype=dtype,
                    )
                except TypeError:  # pragma: no cover - transformers 4.x
                    model = AutoModelForSequenceClassification.from_pretrained(
                        source_arg,
                        trust_remote_code=self._settings.trust_remote_code,
                        num_labels=1,
                        torch_dtype=dtype,
                    )
            except Exception as exc:
                raise ConfigurationError(
                    f"could not load the reranker {self._settings.model_id!r}: {exc}",
                    details={"source": source_arg},
                ) from exc
            model.eval()
            model.to(self._settings.device)
            self._torch, self._model, self._tokenizer = torch, model, tokenizer
            logger.info("hf_reranker_loaded", source=source_arg)
            return self._torch, self._model, self._tokenizer

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        torch, model, tokenizer = self._load()
        scores: list[float] = []
        batch_size = self._settings.batch_size
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self._settings.max_tokens,
                return_tensors="pt",
            )
            encoded = {key: value.to(self._settings.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = model(**encoded).logits
            values = logits.detach().to(torch.float32).cpu().reshape(len(batch), -1)[:, -1]
            if self._settings.score_activation == "sigmoid":
                values = torch.sigmoid(values)
            scores.extend(float(value) for value in values)
        return scores
