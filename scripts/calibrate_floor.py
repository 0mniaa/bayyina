"""Calibrate the sufficiency floor for the embedder you actually run.

    python scripts/calibrate_floor.py --db data/bayyina.db
    python scripts/calibrate_floor.py --questions my_questions.json --json eval/floor.json

The floor (`retrieval.min_dense_score`) decides whether the gate refuses before generation. It
is a property of the embedding model, not of the project: a value measured on BGE-M3 is not the
right value for Qwen3-Embedding-0.6B, and a value measured on same-language pairs is not the
right value for a question in Arabic over a document in English.

This script measures the distribution instead of guessing:

* for every question it runs dense search only and records the best cosine among the top k;
* questions are bucketed by language pair (question language vs document language) and by
  whether the document actually answers them (gold_page set) or not (gold_page null);
* it prints the distribution per bucket and the floor that best separates the two, with the
  error each candidate floor makes: false refusals (answerable questions refused) and missed
  refusals (unanswerable questions answered).

If the buckets overlap, the script says so and reports the floor with the lowest total error
rather than inventing a clean separation that the data does not have.

Nothing is written to the database and nothing is downloaded.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bayyina.config.settings import Settings  # noqa: E402

_ARABIC = re.compile(r"[\u0600-\u06FF]")


_last_document_id = ""


def language_of(text: str) -> str:
    return "ar" if _ARABIC.search(text) else "en"


def _questions(path: Path | None) -> list[dict[str, Any]]:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from eval_matrix import QUESTIONS  # the same ten shapes the matrix uses

    return QUESTIONS


def _document_languages(database: Path) -> dict[str, str]:
    import sqlite3

    if not database.exists():
        return {}
    with sqlite3.connect(database) as connection:
        try:
            rows = connection.execute("SELECT id, language FROM documents").fetchall()
        except sqlite3.Error:
            return {}
    return {row[0]: (row[1] or "") for row in rows}


def _best_dense(services, question: str, *, limit: int) -> tuple[float | None, str]:
    """Best cosine among the answering set, and the language of the passage that carries it."""
    from bayyina.retrieval.models import RetrievalQuery

    result = services.retriever.retrieve(RetrievalQuery(text=question, top_k=limit, rerank=False))
    scores = [chunk.dense_score for chunk in result.chunks if chunk.dense_score is not None]
    document = result.chunks[0].document_id if result.chunks else ""  # noqa: F841
    language = ""
    if result.chunks:
        language = language_of(result.chunks[0].text)
    global _last_document_id
    _last_document_id = document
    return (max(scores) if scores else None), language


def _bucket_name(question_language: str, document_language: str) -> str:
    if not document_language:
        return f"{question_language}->unknown"
    return f"{question_language}->{document_language}" if question_language != document_language else f"{question_language}->{question_language} (same language)"


def _distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    def at(fraction: float) -> float:
        index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
        return ordered[index]

    return {
        "n": float(len(ordered)),
        "min": ordered[0],
        "p10": at(0.10),
        "median": statistics.median(ordered),
        "p90": at(0.90),
        "max": ordered[-1],
    }


def _best_floor(answerable: list[float], unanswerable: list[float]) -> dict[str, Any]:
    """The floor with the fewest errors, and what those errors are."""
    values = sorted(answerable + unanswerable)
    candidates = set(values)
    # the useful floors are the gaps between measured scores, not the scores themselves
    for left, right in zip(values, values[1:]):
        candidates.add(round((left + right) / 2, 4))
    if not candidates:
        return {}
    best: dict[str, Any] | None = None
    for floor in candidates:
        false_refusals = sum(1 for value in answerable if value < floor)
        missed_refusals = sum(1 for value in unanswerable if value >= floor)
        errors = false_refusals + missed_refusals
        if best is None or errors < best["errors"]:
            best = {
                "floor": floor,
                "errors": errors,
                "false_refusals": false_refusals,
                "missed_refusals": missed_refusals,
                "answerable": len(answerable),
                "unanswerable": len(unanswerable),
            }
    return best or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate retrieval.min_dense_score")
    parser.add_argument("--questions", type=Path, default=None, help="JSON question set; default is the matrix set")
    parser.add_argument("--db", type=Path, default=None, help="SQLite database, to read document languages")
    parser.add_argument("--limit", type=int, default=5, help="chunks per question (default 5, the answering set)")
    parser.add_argument("--json", type=Path, default=None, help="write the measurements here")
    arguments = parser.parse_args(argv)

    settings = Settings()
    from bayyina.services import Services

    database = arguments.db or settings.database.path
    document_languages = _document_languages(database)
    questions = _questions(arguments.questions)
    services = Services(settings)
    rows: list[dict[str, Any]] = []
    try:
        for item in questions:
            score, document_language = _best_dense(services, item["question"], limit=arguments.limit)
            document_id = _last_document_id
            rows.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "answerable": item.get("gold_page") is not None,
                    "score": score,
                    "bucket": _bucket_name(
                        language_of(item["question"]),
                        document_languages.get(document_id) or document_language or "",
                    ),
                }
            )
    finally:
        services.close()

    print(f"embedder: {settings.embeddings.backend} "
          f"{settings.embeddings.model_id or settings.embeddings.model_dir} "
          f"(pooling {settings.embeddings.pooling}, dimension {settings.embeddings.dimension})")
    print(f"current floor: {settings.retrieval.min_dense_score}\n")

    buckets: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if row["score"] is None:
            continue
        bucket = buckets.setdefault(row["bucket"], {"answerable": [], "unanswerable": []})
        bucket["answerable" if row["answerable"] else "unanswerable"].append(row["score"])

    recommendations: dict[str, Any] = {}
    print(f"{'bucket':<34} {'kind':<13} {'n':>3} {'min':>7} {'p10':>7} {'median':>7} {'p90':>7} {'max':>7}")
    for bucket, groups in buckets.items():
        for kind, values in groups.items():
            if not values:
                continue
            stats = _distribution(values)
            print(
                f"{bucket:<34} {kind:<13} {int(stats['n']):>3} {stats['min']:>7.3f} {stats['p10']:>7.3f} "
                f"{stats['median']:>7.3f} {stats['p90']:>7.3f} {stats['max']:>7.3f}"
            )
        if groups["answerable"] and groups["unanswerable"]:
            best = _best_floor(groups["answerable"], groups["unanswerable"])
            recommendations[bucket] = best
            overlap = max(groups["unanswerable"]) >= min(groups["answerable"])
            print(
                f"{'':<34} best floor {best['floor']:.3f}: "
                f"{best['false_refusals']}/{best['answerable']} answerable refused, "
                f"{best['missed_refusals']}/{best['unanswerable']} unanswerable answered"
                + ("  (the buckets overlap: no floor separates them cleanly)" if overlap else "")
            )
        print()

    print("Add the line for your configuration to .env, then restart the API:")
    overall = _best_floor(
        [row["score"] for row in rows if row["answerable"] and row["score"] is not None],
        [row["score"] for row in rows if not row["answerable"] and row["score"] is not None],
    )
    if overall:
        print(f"  BAYYINA_RETRIEVAL__MIN_DENSE_SCORE={overall['floor']:.2f}")
        print(
            f"  # measured: {overall['false_refusals']} of {overall['answerable']} answerable questions refused, "
            f"{overall['missed_refusals']} of {overall['unanswerable']} unanswerable answered"
        )
        recommendations["overall"] = overall

    if arguments.json:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(
            json.dumps(
                {
                    "embedder": f"{settings.embeddings.backend}:{settings.embeddings.model_id or settings.embeddings.model_dir}",
                    "pooling": settings.embeddings.pooling,
                    "dimension": settings.embeddings.dimension,
                    "current_floor": settings.retrieval.min_dense_score,
                    "rows": rows,
                    "recommendations": recommendations,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwritten to {arguments.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
