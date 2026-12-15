# ADR 0011: Claim-level grounding and the simple RAG path are removed

Status: accepted (user decision)

## Context

The full workflow carried a `claim_grounding` stage and there was a second, sequential answer
path (`SimpleRAG`, `POST /api/v1/answer`). Both were measured on a real document (Law 151/2020,
28 pages, English) with a real model (Groq `gpt-oss-120b`):

* grounding splits the answer into sentences and scores each by **lexical token overlap** with
  the evidence it cites, threshold 0.3. It is not a semantic check and it does not involve a
  model.
* On an English answer over the English document it scored claims at 0.75, 0.80, 0.44 and 0.83:
  supported, and correct.
* On an Arabic answer over the same English document it scored the single claim at **0.037**:
  unsupported. The claim was substantively right; there was simply no shared vocabulary between
  an Arabic sentence and an English paragraph.
* It could not detect the error that actually reached the user: an answer saying
  "خلال سبعة‑وعشرين (72) ساعة" where the document says seventy-two hours. Both spellings are in
  the answer, so the sentence is self-consistent in its own tokens, and overlap cannot see a
  number that contradicts another number.
* A metric that reads 0 or 1 for reasons unrelated to correctness teaches the reader to ignore
  it. Shown in a UI, "0/1 supported" looks like a finding when it is an artefact of the language
  of the answer.

The simple path duplicated retrieval, sufficiency, generation and citation validation with fewer
recorded stages, so it was a second implementation of the same thing with less observability.

## Decision

* Delete `workflows/grounding.py`, its stage, and every field that carried it: `claims_total`,
  `claims_supported`, `grounding_coverage`, `unsupported_claims`, `grounding_threshold`, and
  `workflow.claim_grounding`. Removed from the run state, the persisted run, the API models and
  the UI.
* Delete `rag/simple.py`, `POST /api/v1/answer` and its router. `Citation` moved to
  `rag/citations.py`, where citation types already lived, before the module was deleted.
* The database columns `workflow_runs.claims_total` / `claims_supported` stay: migrations only
  add, and dropping columns would rewrite history for no gain. Nothing writes them now; they
  default to 0.

## Consequences

* One answer path, one set of stages, one thing to reason about.
* Nothing in the system now claims to check whether a sentence is true. Citation validation
  checks that `[2]` exists; the sufficiency gate checks that the evidence is good enough to try;
  an answer with no valid citation is returned as insufficient (ADR 0010). Beyond that, the
  answer is the model's, and the README says so.
* The two checks worth having instead are recorded as proposals, not built: a deterministic
  check that every numeral in the answer appears in the evidence it cites (this is the one that
  would have caught the real error), and a language rule that makes the answer follow the
  question.
* `scripts/groq_smoke.py` now drives the workflow rather than the removed path.
