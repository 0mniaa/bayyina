# Proposals: answer language, number checks, cross-lingual grounding

Status: proposed, nothing applied. Written for a decision, not a commit.

## What was measured, on her document

Her PDF is the English translation of Law 151/2020 (28 pages, 55 chunks). Two questions were
run end to end through the workflow with Groq `gpt-oss-120b`:

| question | answer language | grounding |
|---|---|---|
| "What rights does a data subject have over their personal data?" | English | claims at 0.75, 0.80, 0.44, 0.83 - supported |
| "Within how many hours must a data breach be notified, and to whom?" | Arabic | one claim at **0.037** - unsupported |

The second answer contained `خلال سبعة‑وعشرين (72) ساعة`: the digit says seventy-two, the Arabic
words say twenty-seven, and the document says seventy-two.

So the "grounding reports 0 supported claims" symptom is not a broken stage. `ground_claims` is
lexical (`workflows/grounding.py`, token overlap against the cited chunk, threshold 0.3). When the
answer is Arabic and the evidence is English the two share no vocabulary and every claim scores
near zero. The language rule is the root cause; grounding is the messenger.

## (a) A language rule that is passed in, not left to the model

**What**: `build_messages` takes the question's language (already available: `detect_language`)
and the system prompt states it as a fact rather than a preference: "The question is in English;
write the whole answer in English." The prompt's rule 5 already says this, and the model ignored
it twice out of six.

**Cost**: small. One parameter through `build_messages`, one line in the system prompt, a test per
language pair, and a `RAGState` field so the run records which language was requested.

**What it cannot do**: it is still an instruction, not a guarantee. Long answers can drift back
into the evidence's language, and a genuinely mixed question ("اشرح Article 7 in English") has no
single right answer. It also does not help a user who deliberately asks in Arabic about an English
document: the answer will be Arabic, correctly, and grounding stays blind.

**Optional hardening in the same change**: after generation, run `detect_language` on the answer
and record a mismatch in the run (`language_requested` vs `language_produced`). That turns a silent
inconsistency into a visible one without a second model call.

## (b) A deterministic number check

**What**: every numeral in the answer must appear in the chunk it cites, otherwise that claim is
unsupported. Her case: `72` is in the document, `27` is not, so the sentence fails without any
model involvement.

**Cost**: small and self-contained. A module that extracts numerals (digits, plus Arabic number
words so `سبعة وعشرين` is read as 27), a hook inside `ground_claims` so both the simple and the
full workflow get it, and tests. No model, no latency to speak of, no new dependency.

A prototype of the word-number reader was written and run against the real sentence before this
proposal: it read `سبعة‑وعشرين (72)` as a conflict (27 against 72) and left the correct
`اثنين وسبعين (72)` alone. That prototype is not in the tree.

**What it cannot do**: it checks presence, not meaning.

* A number that is in the cited chunk but attached to the wrong claim passes ("2,000,000" is in
  the document; citing it for a licence fee when the article says permits is not caught).
* A correct number expressed only as words in the document, answered as a digit, needs the word
  reader on the evidence side too, otherwise it is a false accusation.
* A wrong number that is present in a *different* chunk than the one cited passes, unless the
  check looks at every chunk, which then weakens it.
* It says nothing about non-numeric errors: "the controller" instead of "the processor" is
  invisible to it.

## (c) Cross-lingual grounding

**What**: when the answer language differs from the evidence language, lexical overlap is not a
valid measure. Two ways to handle it.

1. **Record it as not evaluated** (cheap, honest). Detect the language of the claim and of the
   cited chunk; if they differ, mark the claim `not_evaluated` with a reason, instead of
   `unsupported` at 0.037. The user then sees "not checked" rather than "wrong", and the run is
   honest about what it did.
2. **Semantic grounding** (larger). Compare claim and chunk with the multilingual embedder that is
   already loaded (bge-m3 or Qwen3), with a calibrated floor. This works across languages because
   the vectors are shared, and it is the only option here that actually evaluates a translated
   answer.

**Cost**: (1) is roughly fifteen lines plus tests and a UI string. (2) is a new stage: embed each
claim and its cited chunk, choose a floor from measurements, and decide what a mid-range score
means. On this CPU, bge-m3 costs about 40 ms per short text, so a five-claim answer adds ~0.4 s.
It also introduces a new failure mode: embeddings rate a paraphrased wrong claim as similar,
because they model topic, not entailment.

**What it cannot do**: neither variant makes a lexical check work across languages, and (2) is not
an entailment check. For real cross-lingual verification the answer-level judge has to be a model.

## (d) Cosmetic, listed because she noticed it

Citation markers arrive sometimes as `[1]` and sometimes as `【1】` (full-width brackets from the
model). `validate_citations` accepts only `[n]`, so a full-width marker is currently invisible to
the citation report *and* displayed raw to the user. Normalising `【】` to `[]` before validation is
a few lines and makes the two shapes behave the same. Not a correctness fix, but it removes a
"two systems" impression that costs trust.

## Recommendation, for what it is worth

(a) first: it is the root cause and it makes the existing grounding meaningful again for this
document. (b) second: it is cheap and it catches the error that actually reached her. (c.1) third,
because it is nearly free and stops the system from reporting "unsupported" when it means "could
not check". (c.2) only when someone can calibrate it against labelled pairs. (d) whenever the
citation code is next touched.

## Update after her decision: grounding and SimpleRAG are being removed

She is deleting claim grounding and the simple RAG path herself, so the two proposals that lived
inside `ground_claims` need new homes. Nothing below is applied.

### (b) The number check, without claim decomposition

Home: a stage of its own in the workflow, right after citation validation and before the run is
recorded. It does not need to split the answer into claims:

1. read every numeral in the answer (digits, and Arabic number words so `سبعة وعشرين` is read as
   27);
2. take the union of the chunks the answer cites (from `citation_report.valid`, which already
   exists and does not depend on grounding);
3. a numeral that appears in none of them is reported as `number_not_in_evidence`.

The result goes into `RAGState` and the run detail, and the run is flagged rather than silently
accepted. Flag or refuse is a setting, not a hard-coded choice: flagging keeps a mostly-correct
answer readable with a warning, refusing is safer for a legal document. That trade-off should be
hers.

What it still cannot catch, unchanged: a correct number attached to the wrong article, a number
that is in a cited chunk but means something else there, and every non-numeric error. It is a
narrow, deterministic check that happens to catch the error she actually received.

### (a) The language rule, with grounding gone

The same change as before, and it matters more now: nothing downstream re-reads the answer, so a
wrong-language answer is not just untidy, it is the only thing the reader gets. Pass the question's
language into `build_messages`, state it as a fact, and record `language_requested` against
`language_produced` in the run so drift is visible even when the prompt is ignored.
