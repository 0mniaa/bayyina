# ADR 0007: Security posture - detect, gate, and refuse to pretend

Status: accepted (phase 7).

## Context

Documents arrive from outside and are quoted into prompts. Her prompt asks for prompt
injection detection, PII handling and guardrails, integrated and tested.

## Decision

Three layers, each with its own tests, each able to stop a request:

1. `security/injection.py` - pattern and structure checks over retrieved chunks and the
   incoming question; flagged content is reported, not silently dropped.
2. `security/pii.py` - Presidio plus custom recognisers for Egyptian mobile numbers,
   national IDs and IBANs. Detection is used to mask evidence before it reaches the model.
3. `security/guard.py` + `security/rails/` - a single gate in the request path that decides
   pass / mask / refuse, backed by a deterministic NeMo Guardrails 0.25 rail.

## Consequences

- Refusals are explicit: the API returns a reason and the UI shows it as a refused run.
- Presidio does not detect Arabic personal names reliably. That is documented as a known gap
  with a failing case in `tests/unit/test_pii.py` rather than hidden behind a passing test.
- The guardrails rail is deterministic on purpose: a model-based rail would add latency and
  a second failure mode to a security decision.
