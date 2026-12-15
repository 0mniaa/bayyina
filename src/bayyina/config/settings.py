"""Typed configuration.

One settings object per process, built from environment variables with the BAYYINA_
prefix and a nested delimiter of "__" (for example BAYYINA_INGESTION__CHUNK_SIZE_CHARS).
Validation is strict: an invalid combination fails at startup, not at request time.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ApiSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_key: SecretStr | None = None
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, gt=0)
    cors_origins: list[str] = Field(default_factory=list)


class DatabaseSettings(BaseModel):
    path: Path = Path("data/bayyina.db")
    busy_timeout_ms: int = Field(default=5000, ge=0)


class StorageSettings(BaseModel):
    root: Path = Path("data/storage")


class ChunkingSettings(BaseModel):
    chunk_size_chars: int = Field(default=1200, ge=200)
    chunk_overlap_chars: int = Field(default=200, ge=0)
    min_chunk_chars: int = Field(default=40, ge=1)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> ChunkingSettings:
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
        return self


class OcrSettings(BaseModel):
    enabled: bool = True
    engine: Literal["auto", "ocrmypdf", "tesseract"] = "auto"
    languages: str = "ara+eng"
    dpi: int = Field(default=300, ge=72, le=600)
    min_chars_per_page: int = Field(default=40, ge=0)
    timeout_seconds: int = Field(default=300, ge=10)
    tessdata_dir: Path = Path("models/tessdata")


class IngestionSettings(BaseModel):
    max_pages: int = Field(default=500, ge=1)
    retry_attempts: int = Field(default=2, ge=1, le=5)
    retry_backoff_seconds: float = Field(default=1.0, ge=0)
    max_concurrent_documents: int = Field(default=1, ge=1, le=8)


class EmbeddingSettings(BaseModel):
    """Which embedder to use, and what that model actually needs.

    backend=onnx loads the int8 ONNX export described by model_dir/onnx_file (the default,
    BGE-M3). backend=hf loads a transformers model from a HuggingFace repo id or a local
    directory, which is what you want when the machine already holds safetensors weights.

    pooling, normalize and the two prefixes are per-model facts, not global ones: BGE-M3 is
    CLS + L2, an E5 model wants "query: "/"passage: " prefixes and mean pooling, a Qwen3
    embedding model wants the last token. Getting these wrong produces vectors that still
    look plausible and retrieve badly, so they are configuration, not assumptions.
    """

    backend: Literal["onnx", "hf"] = "onnx"
    model_dir: Path = Path("models/bge-m3-onnx")
    onnx_file: str = "model_int8.onnx"
    # hf only: a repo id ("BAAI/bge-m3") or a local directory holding the weights
    model_id: str = ""
    tokenizer_path: Path | None = None
    dimension: int = Field(default=1024, ge=1)
    max_tokens: int = Field(default=512, ge=16, le=8192)
    batch_size: int = Field(default=4, ge=1, le=64)
    intra_op_threads: int = Field(default=1, ge=1)
    pooling: Literal["cls", "mean", "last_token"] = "cls"
    normalize: bool = True
    query_prefix: str = ""
    document_prefix: str = ""
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    trust_remote_code: bool = False

    @property
    def identity(self) -> str:
        """What has to be recorded with the index: change any part and vectors are not comparable."""
        model = self.model_id or self.model_dir.name
        prefix = f"q:{self.query_prefix}|d:{self.document_prefix}"
        return f"{self.backend}:{model}:{self.pooling}:norm={int(self.normalize)}:{self.dimension}:{prefix}"

    @model_validator(mode="after")
    def _hf_needs_a_model(self) -> EmbeddingSettings:
        if self.backend == "hf" and not self.model_id:
            raise ValueError("embedding.model_id is required when embedding.backend is 'hf'")
        return self


class RerankerSettings(BaseModel):
    enabled: bool = True
    # subprocess: the worker loads the model, answers, and exits when idle, so an idle API
    # process does not hold 280 MB it is not using. in_process keeps everything in one process.
    mode: Literal["subprocess", "in_process"] = "subprocess"
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    model_dir: Path = Path("models/jina-reranker-v2")
    onnx_file: str = "model_int8.onnx"
    max_tokens: int = Field(default=512, ge=16)
    batch_size: int = Field(default=8, ge=1, le=64)
    idle_timeout_seconds: int = Field(default=300, ge=0)
    intra_op_threads: int = Field(default=1, ge=1)
    # same two backends as the embedder, so a cross-encoder can be swapped without code
    backend: Literal["onnx", "hf"] = "onnx"
    model_id: str = ""
    tokenizer_path: Path | None = None
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    trust_remote_code: bool = False
    # some cross-encoders emit a logit, some a probability; say which
    score_activation: Literal["none", "sigmoid"] = "none"

    @property
    def identity(self) -> str:
        model = self.model_id or self.model_dir.name
        return f"{self.backend}:{model}:{self.score_activation}"

    @model_validator(mode="after")
    def _hf_needs_a_model(self) -> RerankerSettings:
        if self.backend == "hf" and not self.model_id:
            raise ValueError("reranker.model_id is required when reranker.backend is 'hf'")
        return self


class VectorStoreSettings(BaseModel):
    url: str = "http://127.0.0.1:6333"
    api_key: SecretStr | None = None
    collection: str = "bayyina_chunks"
    # Two models can share a dimension and still live in unrelated vector spaces, so the
    # collection name carries the embedder's fingerprint: a model switch lands in its own
    # collection instead of silently mixing vectors that cannot be compared.
    collection_auto: bool = True
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"
    timeout_seconds: float = Field(default=30.0, gt=0)
    manifest_path: Path = Path("data/qdrant_manifest.json")
    on_disk_payload: bool = True
    bm25_k1: float = Field(default=1.2, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)


class RetrievalSettings(BaseModel):
    dense_top_k: int = Field(default=30, ge=1, le=500)
    sparse_top_k: int = Field(default=30, ge=1, le=500)
    fused_top_k: int = Field(default=20, ge=1, le=500)
    final_top_k: int = Field(default=5, ge=1, le=100)
    rerank_top_n: int = Field(default=20, ge=1, le=200)
    # Both ONNX models resident at once do not fit a 2 GB host; a deployment can run
    # dense + BM25 + RRF without the cross-encoder instead of dying on the OOM killer.
    rerank_enabled: bool = True
    rrf_k: int = Field(default=60, ge=1)
    # Compared against the top chunk's dense cosine similarity (never against the fused
    # ranking score, which is 1/(k+rank) and lives around 0.03). Measured on a 28 page
    # English legal document with bge-m3: in-document questions 0.553 to 0.713, an
    # in-document question whose answer is absent 0.598, out-of-document questions 0.328
    # and 0.431. 0.45 refuses the two out-of-document questions and keeps every
    # in-document one. Calibrated on one corpus: a labelled set per language is still the
    # right way to set it (docs/ROADMAP.md, ADR 0010).
    min_dense_score: float = 0.45
    # Compared against the top chunk's cross-encoder score when reranking is on. Same
    # measurement: out-of-document -2.79 and -3.14, in-document -1.06 to +1.19. -2.0 refuses
    # what is outside the document and keeps what is inside it. It does NOT refuse an
    # in-document question whose specific answer is missing: that case sits inside the
    # in-document band and needs an answer-level check (ADR 0010).
    min_rerank_score: float = -2.0
    # The second cutoff, used only when reranking is on: how far the best candidate must stand
    # above the mean of the rest. 0.0 disables it, so a run can measure the absolute floor alone
    # before the margin is calibrated on a labelled set.
     

    @model_validator(mode="after")
    def _consistent_limits(self) -> RetrievalSettings:
        if self.fused_top_k > self.dense_top_k + self.sparse_top_k:
            raise ValueError("fused_top_k cannot exceed dense_top_k + sparse_top_k")
        if self.rerank_top_n > self.fused_top_k:
            raise ValueError("rerank_top_n cannot exceed fused_top_k")
        if self.final_top_k > self.rerank_top_n:
            raise ValueError("final_top_k cannot exceed rerank_top_n")
        return self


class TracingSettings(BaseModel):
    enabled: bool = False
    service_name: str = "bayyina"
    console_exporter: bool = False


class CacheSettings(BaseModel):
    backend: Literal["redis", "memory"] = "redis"
    url: str = "redis://127.0.0.1:6379/0"
    ttl_seconds: int = Field(default=900, ge=0)
    timeout_seconds: float = Field(default=0.2, gt=0)
    enabled: bool = True


class SecuritySettings(BaseModel):
    injection_detection: bool = True
    block_on_injection: bool = True
    redact_pii_in_prompts: bool = False
    pii_score_threshold: float = Field(default=0.4, ge=0.0, le=1.0)


class WorkflowSettings(BaseModel):
    """Full RAG workflow switches.

    HyDE and multi-query are off by default: the prompt says they stay optional until an
    evaluation shows they help, and enabling them multiplies LLM calls on a free tier.
    """

    multi_query: bool = False
    multi_query_count: int = Field(default=3, ge=1, le=8)
    hyde: bool = False
    timeout_seconds: float = Field(default=180.0, gt=0)


class LLMSettings(BaseModel):
    provider: Literal["stub", "groq"] = "stub"
    model: str = "openai/gpt-oss-120b"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    groq_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    price_per_1k_prompt_tokens: float = Field(default=0.0, ge=0)
    price_per_1k_completion_tokens: float = Field(default=0.0, ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BAYYINA_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = True
    base_dir: Path = PROJECT_ROOT

    api: ApiSettings = Field(default_factory=ApiSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    ocr: OcrSettings = Field(default_factory=OcrSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    vectorstore: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    workflow: WorkflowSettings = Field(default_factory=WorkflowSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)

    def resolve(self, path: Path) -> Path:
        """Resolve a configured path against the project base directory."""
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def database_path(self) -> Path:
        return self.resolve(self.database.path)

    @property
    def storage_root(self) -> Path:
        return self.resolve(self.storage.root)

    @property
    def embedding_model_path(self) -> Path:
        return self.resolve(self.embeddings.model_dir) / self.embeddings.onnx_file

    @property
    def embedding_tokenizer_path(self) -> Path:
        return self.resolve(self.embeddings.model_dir) / "tokenizer.json"

    @property
    def reranker_model_path(self) -> Path:
        return self.resolve(self.reranker.model_dir) / self.reranker.onnx_file

    @property
    def reranker_tokenizer_path(self) -> Path:
        return self.resolve(self.reranker.model_dir) / "tokenizer.json"

    @property
    def tessdata_path(self) -> Path:
        return self.resolve(self.ocr.tessdata_dir)

    @property
    def manifest_path(self) -> Path:
        return self.resolve(self.vectorstore.manifest_path)

    @model_validator(mode="after")
    def _production_requirements(self) -> Settings:
        if self.environment == "production" and self.api.api_key is None:
            raise ValueError("BAYYINA_API__API_KEY is required when environment=production")
        return self

    @model_validator(mode="after")
    def _derive_collection_from_embedder(self) -> Settings:
        """Make the collection name follow the embedder, so a model switch cannot collide."""
        if self.vectorstore.collection_auto:
            slug = hashlib.sha256(self.embeddings.identity.encode("utf-8")).hexdigest()[:10]
            if not self.vectorstore.collection.endswith(f"__{slug}"):
                self.vectorstore.collection = f"{self.vectorstore.collection}__{slug}"
        return self

    def ensure_directories(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
