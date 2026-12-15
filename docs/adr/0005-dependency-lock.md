# ADR 0005: dependency pins and the lock file

Status: accepted (phase 0)

## Context

The stack mixes FastAPI, Pydantic v2, Qdrant, OCR tooling and ONNX inference. The feared
conflicts (NeMo Guardrails, Ragas, Presidio against Pydantic v2) were checked against the
current releases before any code was written and no longer exist.

## Decision

* Pin the versions that were verified to resolve together: fastapi 0.168.1, pydantic 2.14.4,
  qdrant-client 1.20.1, pymupdf 2.2, ocrmypdf 17.15.1, redis 8.2.1.
* Let `uv` resolve the rest, then freeze the full environment into `requirements.lock`
  (87 packages) so the build is reproducible.
* Python is 3.12.16, installed by `uv`; the system interpreter (3.10) is not used.

## Consequences

* `uv pip install -e '.[dev]'` reproduces the environment; `requirements.lock` records it.
* Optional features are optional extras, not undeclared imports: PII redaction is
  `pip install -e ".[pii]"` (presidio-analyzer 2.2.366 plus the `en_core_web_sm` spaCy
  model), and `security/guardrails.py` imports nemoguardrails inside the function that needs
  it and raises `configuration_error` when it is absent. Anything imported at module scope
  must be a declared dependency, which `tests/unit/test_declared_imports.py` enforces.
