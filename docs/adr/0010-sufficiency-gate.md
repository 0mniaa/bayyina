# ADR 0010: What the sufficiency gate can and cannot decide

Status: accepted

## Context

The gate exists so the system refuses instead of inventing an answer. On the first real
document (Law 151/2020, 28 pages, 55 chunks) it passed every question, including "What is the
capital of France?". Two faults, both measured:

1. `retrieval.min_dense_score` defaulted to `0.0`, so nothing could ever fall below it;
2. the value compared against it was `top.score`, which after fusion is the RRF score
   `1/(60+rank)` around `0.03`. A threshold expressed in cosine units was being compared with a
   rank-fusion score. The units never matched, so the number could not mean anything.

Measured on that document with bge-m3 (dense cosine) and the jina cross-encoder (rerank score)
on the top 20 candidates:

| question | dense | rerank |
|---|---|---|
| answerable: consent conditions | 0.553 | -0.924 |
| answerable: penalties | 0.701 | +0.663 |
| answerable: data subject rights | 0.713 | +1.192 |
| trap: encryption at rest (word absent from the document) | 0.598 | -0.761 |
| trap: encryption in transit | 0.562 | -1.058 |
| outside the document: capital of France | 0.328 | -3.142 |
| outside the document: tomorrow's weather | 0.431 | -2.795 |

## Decision

* The chunk now carries `dense_score`, the raw cosine similarity, separate from `score`, the
  fused ranking score. The gate compares a similarity against a similarity and never uses the
  fused score for the decision.
* With reranking on, the gate uses the top chunk's cross-encoder score against
  `min_rerank_score`; with reranking off it uses `dense_score` against `min_dense_score`.
* Defaults from the table: `min_dense_score = 0.45`, `min_rerank_score = -2.0`. Both refuse what
  is outside the document and keep what is inside it. Both are settings, not constants, and both
  were calibrated on one corpus: a labelled set per language is still the right way to set them.
* The fused score stays in the result as `fused_score`, where it belongs: ranking, not
  confidence.

## What this gate does not do, stated plainly

A score threshold cannot tell an in-document question from an in-document question whose answer
is missing. The encryption trap scores 0.598 dense and -0.761 reranked, which sits between a weak
but legitimate question (0.553 / -0.924) and a strong one (0.713 / +1.192). A floor that rejects
the trap at -0.5 also rejects the legitimate consent question at -0.924. That trade-off is a
setting (`min_rerank_score`), not something the gate solves, and the tests pin it so nobody can
quietly claim otherwise.

Catching that case needs an answer-level check: does the generated answer's evidence actually
support it (claim-level grounding plus citation validation), or an explicit "does this text
answer this question" pass. That needs a real model to test and is the next thing to verify.

## Consequences

* Out-of-document questions are now refused with `reason=low_confidence` instead of answered.
* An in-document question with a missing answer still gets through the gate. The answer-level
  stages are the ones that must catch it, and until they are measured, that is a known gap, not
  a solved problem.
* Raising `min_dense_score` above ~0.55 starts refusing legitimate questions on this corpus;
  lowering it below ~0.35 starts passing off-topic ones. The band is documented here so the next
  calibration starts from data.

## Measured with a real model

Groq `openai/gpt-oss-120b`, her document, the trap question:

* the gate passes it (`sufficient: true`, top dense similarity 0.561), exactly as this ADR says
  it will;
* the model answers "The evidence provided does not contain any provision that specifies
  requirements for encrypting personal data at rest" with zero citations, which is the correct
  behaviour and the reason the word never appears in the document;
* but the result still said `sufficient: true`, so nothing downstream could tell a grounded
  answer from a refusal.

So the answer level now closes it: an answer with no valid citation is returned as
`sufficient: false`, `reason: no_supported_evidence`, with the model's own words kept as the
answer text. A question the document does answer still returns `sufficient: true` with its
citations (verified on the consent question: 2 citations, 0 invalid).

This is the rule that makes the trap behave, not the score threshold. It is also model-dependent
in the sense that a model which invents a citation-shaped answer instead of refusing would get
past it; citation validation and claim-level grounding are what stand between that and the user,
and they are the next thing to measure.
