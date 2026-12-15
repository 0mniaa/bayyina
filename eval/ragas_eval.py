"""Ragas evaluation for Bayyina. Not executed in this environment; see eval/README.md.

Builds an evaluation set from the demo corpus, calls the answer endpoint for each question,
and reports faithfulness, answer relevancy and context precision.

    pip install ragas datasets
    BAYYINA_API=http://127.0.0.1:8000 .venv/bin/python eval/ragas_eval.py
"""

from __future__ import annotations

import json
import os
import urllib.request

API = os.environ.get("BAYYINA_API", "http://127.0.0.1:8000")

# question, ground truth. Contexts and answers come from the live API.
CASES = [
    ("من يتحمل مصاريف إصلاح المصعد؟", "المالك يتحمل مصاريف إصلاح المصعد بالكامل."),
    ("كم مبلغ التأمين المستحق على المستأجر؟", "ألف ومئتان وخمسون جنيهاً مصرياً."),
    ("How much is the security deposit?", "1,250 EGP."),
    ("How many days of notice must the tenant give to renew?", "Sixty days."),
    ("ما هي سياسة الإجازات السنوية؟", "لا توجد إجابة في المستندات."),
]


def post(path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        f"{API}{path}",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def build_rows() -> list[dict]:
    rows = []
    for question, truth in CASES:
        search = post("/api/v1/search", {"query": question})
        answer = post("/api/v1/workflows/rag", {"query": question})
        rows.append(
            {
                "user_input": question,
                "response": answer.get("answer") or "",
                "retrieved_contexts": [hit["text"] for hit in search.get("results", [])],
                "reference": truth,
            }
        )
    return rows


def main() -> None:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    dataset = Dataset.from_list(build_rows())
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
    print(result)


if __name__ == "__main__":
    main()
