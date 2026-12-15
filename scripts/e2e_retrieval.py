"""Phase 2 of the split-process end to end run: query what the other process ingested.

Every stage is exercised for real: dense search, native BM25, RRF, the reranker worker,
sufficiency, and citation-bearing evidence with page and OCR provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bayyina.observability.logging import configure_logging  # noqa: E402
from bayyina.retrieval.models import RetrievalQuery  # noqa: E402
from bayyina.services import Services  # noqa: E402
from e2e_ingest import build_settings  # noqa: E402

QUERIES = [
    {"id": "ar_elevator", "text": "من يتحمل مصاريف إصلاح المصعد؟", "expect_file": "lease_ar.pdf"},
    {"id": "ar_notice", "text": "كم يوما قبل الإخطار بعدم التجديد؟", "expect_file": "lease_ar.pdf"},
    {"id": "en_deposit", "text": "How much is the security deposit?", "expect_file": "lease_en.pdf"},
    {"id": "en_generator", "text": "Who installs the backup generator?", "expect_file": "lease_en.pdf"},
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--collection", required=True)
    arguments = parser.parse_args()

    configure_logging("INFO", json_logs=True, stream=sys.stderr)
    base = Path(arguments.data_dir)
    services = Services(build_settings(base, arguments.collection))
    failures: list[str] = []
    report: dict[str, object] = {"queries": []}
    try:
        for spec in QUERIES:
            result = services.retriever.retrieve(RetrievalQuery(text=spec["text"]))
            top = result.chunks[0] if result.chunks else None
            entry = {
                "id": spec["id"],
                "query": spec["text"],
                "sufficient": result.sufficient,
                "reason": result.sufficiency.reason,
                "top": None
                if top is None
                else {
                    "filename": top.filename,
                    "page": top.page_number,
                    "source": top.source,
                    "dense_rank": top.dense_rank,
                    "sparse_rank": top.sparse_rank,
                    "fused": round(top.fused_score or 0.0, 5),
                    "rerank": None if top.rerank_score is None else round(top.rerank_score, 3),
                    "text": top.text[:90],
                },
                "candidates": result.candidates,
                "timings_ms": result.timings_ms,
            }
            report["queries"].append(entry)  # type: ignore[union-attr]
            if not result.sufficient:
                failures.append(f"{spec['id']}: insufficient ({result.sufficiency.reason})")
            elif top is None or top.filename != spec["expect_file"]:
                failures.append(f"{spec['id']}: top was {top.filename if top else None}")
            elif top.rerank_score is None:
                failures.append(f"{spec['id']}: reranker did not score the result")

        off_topic = services.retriever.retrieve(RetrievalQuery(text="ما هي عاصمة اليابان؟"))
        report["off_topic"] = {
            "sufficient": off_topic.sufficient,
            "reason": off_topic.sufficiency.reason,
        }
        if off_topic.sufficient:
            failures.append("off-topic query was reported as sufficient")
    finally:
        services.close()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        print("FAILURES:", *failures, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
