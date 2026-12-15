# Evaluation harnesses (phase 10, not executed here)

Two harnesses are specified by her prompt. Neither has been run in this environment.

## Ragas

`ragas_eval.py` builds a dataset from the demo corpus (question, retrieved contexts, answer,
ground truth) and reports faithfulness, answer relevancy and context precision. It needs:

    pip install ragas datasets

Not run here: `ragas` is not installed, and the host has a 2 GB memory ceiling that the
embedder and reranker already contest. Run it on a machine with headroom, with
`retrieval.rerank_enabled=true`.

## Promptfoo

`promptfooconfig.yaml` drives the answer endpoint with a fixed question set (Arabic and
English, answerable and unanswerable) and asserts on structure - a citation marker present,
no marker that the API itself reports as invalid, a refusal for the unanswerable questions.

    npx promptfoo@latest eval -c eval/promptfooconfig.yaml

Run here against the live API (`npx promptfoo@latest eval -c eval/promptfooconfig.yaml`,
promptfoo 0.128.0, API with `retrieval.rerank_enabled=false`):

    5 of 6 assertions pass. Both answerable questions return `sufficient: true` with a citation
    marker, no invalid citations, and a `lease_en.pdf` citation for the English one. The
    unanswerable question fails its assertion: the gate returns `sufficient: true` and the model
    answers from the lease anyway. That is a finding about the sufficiency gate, recorded in
    `docs/ACCEPTANCE.md` item 13, not a harness bug.
