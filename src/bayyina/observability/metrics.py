"""Prometheus metrics.

Metric names are stable and prefixed with bayyina_. Labels stay low-cardinality:
route templates rather than raw paths, enumerated statuses rather than free text.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUESTS = Counter(
    "bayyina_http_requests_total",
    "HTTP requests handled",
    ["method", "route", "status"],
    registry=REGISTRY,
)
HTTP_LATENCY = Histogram(
    "bayyina_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    registry=REGISTRY,
)
DOCUMENTS_PROCESSED = Counter(
    "bayyina_documents_processed_total",
    "Documents that finished ingestion, by terminal status",
    ["status"],
    registry=REGISTRY,
)
INGESTION_STAGE_LATENCY = Histogram(
    "bayyina_ingestion_stage_duration_seconds",
    "Time spent in each ingestion stage",
    ["stage"],
    registry=REGISTRY,
)
OCR_PAGES = Counter(
    "bayyina_ocr_pages_total",
    "Pages that went through OCR",
    ["engine", "status"],
    registry=REGISTRY,
)
EMBEDDING_LATENCY = Histogram(
    "bayyina_embedding_duration_seconds",
    "Embedding latency",
    ["kind"],
    registry=REGISTRY,
)
RETRIEVAL_LATENCY = Histogram(
    "bayyina_retrieval_duration_seconds",
    "End to end retrieval latency",
    ["mode"],
    registry=REGISTRY,
)
RETRIEVAL_CANDIDATES = Histogram(
    "bayyina_retrieval_candidates",
    "Candidate counts per retrieval stage",
    ["stage"],
    registry=REGISTRY,
)
RERANK_LATENCY = Histogram(
    "bayyina_rerank_duration_seconds",
    "Reranking latency",
    registry=REGISTRY,
)
INDEXED_CHUNKS = Gauge(
    "bayyina_indexed_chunks",
    "Chunks indexed in the vector store for this deployment",
    registry=REGISTRY,
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
