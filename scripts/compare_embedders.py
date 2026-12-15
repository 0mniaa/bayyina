"""Compare two embedding models on a question set you supply. No index is written.

It reads the chunks already in SQLite, encodes them in memory with each configured embedder,
and reports nDCG@10 and recall@k for both, so the choice is made on your corpus with numbers
instead of someone's opinion.

    # two configs, each a comma-separated list of settings overrides
    python scripts/compare_embedders.py --set my_questions.yaml \
        --config "A:backend=onnx" \
        --config "B:backend=hf,model_id=C:/Users/omnia/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/<rev>,pooling=last_token,dimension=1024"

The question set is a YAML file:

    questions:
      - question: "كم الإيجار الشهري؟"
        gold: {document: lease_ar.pdf, page: 1}
      - question: "..."
        gold: {chunk_ids: [chk_...]}

Nothing here touches Qdrant, and no vector is stored: this is a measurement, not an index.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayyina.config.settings import Settings  # noqa: E402
from bayyina.embeddings.registry import build_embedder  # noqa: E402
from bayyina.observability.logging import configure_logging  # noqa: E402
from bayyina.services import Services  # noqa: E402


def _parse_config(spec: str) -> tuple[str, dict[str, Any]]:
    name, _, body = spec.partition(":")
    if not name or not body:
        raise SystemExit(f"config must look like name:key=value,key=value - got {spec!r}")
    overrides: dict[str, Any] = {}
    for pair in body.split(","):
        key, _, value = pair.partition("=")
        if not key or not value:
            raise SystemExit(f"bad override {pair!r} in {spec!r}")
        if value.lower() in {"true", "false"}:
            overrides[key.strip()] = value.lower() == "true"
        elif value.replace(".", "", 1).isdigit():
            overrides[key.strip()] = int(value) if value.isdigit() else float(value)
        else:
            overrides[key.strip()] = value
    return name, overrides


def _load_corpus(settings: Settings) -> tuple[list[str], list[str], list[list[str]], list[list[int]]]:
    """Return chunk ids, their text, and for each chunk its (filename, page) for gold matching."""
    services = Services(settings)
    try:
        ids: list[str] = []
        texts: list[str] = []
        files: list[list[str]] = []
        pages: list[list[int]] = []
        for document in services.documents_repo.list(limit=100_000):
            for chunk in services.chunks_repo.list_for_document(document.id, limit=1_000_000):
                ids.append(chunk.id)
                texts.append(chunk.text)
                files.append([document.filename])
                pages.append([chunk.page_number])
    finally:
        services.close()
    return ids, texts, files, pages


def _dcg(gains: list[float]) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))


def _evaluate(
    name: str, embedder, questions: list[dict], ids: list[str], texts: list[str],
    files: list[list[str]], pages: list[list[int]], top_k: int,
) -> dict[str, Any]:
    document_vectors = np.asarray(embedder.encode_documents(texts).vectors, dtype=np.float32)
    document_vectors /= np.clip(np.linalg.norm(document_vectors, axis=1, keepdims=True), 1e-12, None)

    ndcgs: list[float] = []
    recalls: list[float] = []
    hits1: list[float] = []
    index_of = {chunk_id: position for position, chunk_id in enumerate(ids)}

    for item in questions:
        gold = item.get("gold") or {}
        gold_ids = set(gold.get("chunk_ids") or [])
        if not gold_ids:
            gold_ids = {
                ids[position]
                for position in range(len(ids))
                if gold.get("document") in files[position] and gold.get("page") in pages[position]
            }
        if not gold_ids:
            print(f"  skip {item.get('question')!r}: no chunk matches its gold label", file=sys.stderr)
            continue

        query = np.asarray(embedder.encode_query(str(item["question"])), dtype=np.float32)
        query /= max(float(np.linalg.norm(query)), 1e-12)
        ranking = np.argsort(-(document_vectors @ query))[:top_k]

        gains = [1.0 if ids[position] in gold_ids else 0.0 for position in ranking]
        ideal = [1.0] * min(len(gold_ids), top_k)
        ndcgs.append(_dcg(gains) / _dcg(ideal) if ideal else 0.0)
        found = sum(1 for position in ranking if ids[position] in gold_ids)
        recalls.append(found / len(gold_ids))
        hits1.append(1.0 if gains and gains[0] > 0 else 0.0)

    count = max(len(ndcgs), 1)
    return {
        "name": name,
        "identity": getattr(embedder, "identity", None) or embedder.dimension,
        "dimension": embedder.dimension,
        "questions": len(ndcgs),
        "ndcg@10": sum(ndcgs) / count,
        f"recall@{top_k}": sum(recalls) / count,
        "hit@1": sum(hits1) / count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, help="YAML question set with gold labels")
    parser.add_argument("--config", action="append", required=True, help="name:key=value,key=value (repeat twice)")
    parser.add_argument("--top-k", type=int, default=10)
    arguments = parser.parse_args()

    configure_logging("WARNING", json_logs=False, stream=sys.stderr)
    questions = yaml.safe_load(Path(arguments.set).read_text())["questions"]
    base = Settings()
    ids, texts, files, pages = _load_corpus(base)
    if not ids:
        raise SystemExit("no chunks in the database; ingest your documents first")

    print(f"corpus: {len(ids)} chunks | questions: {len(questions)} | top_k: {arguments.top_k}\n")
    results = []
    for spec in arguments.config:
        name, overrides = _parse_config(spec)
        settings = base.model_copy(deep=True)
        settings.embeddings = settings.embeddings.model_copy(update=overrides)
        embedder = build_embedder(
            settings.embeddings,
            onnx_model_path=settings.embedding_model_path,
            onnx_tokenizer_path=settings.embedding_tokenizer_path,
        )
        print(f"[{name}] {settings.embeddings.identity}")
        results.append(_evaluate(name, embedder, questions, ids, texts, files, pages, arguments.top_k))

    header = f"{'config':<12}{'dim':>6}{'nDCG@10':>10}{'recall@' + str(arguments.top_k):>12}{'hit@1':>8}"
    print("\n" + header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['name']:<12}{row['dimension']:>6}{row['ndcg@10']:>10.4f}"
            f"{row[f'recall@{arguments.top_k}']:>12.4f}{row['hit@1']:>8.4f}"
        )
    print(
        "\nA higher number is better, but a small hand-written set proves the harness works, "
        "not that a model is better. Use enough questions, and include unanswerable ones."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
