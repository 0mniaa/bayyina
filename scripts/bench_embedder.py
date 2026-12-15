"""Measure embedding throughput on this machine, using your own indexed chunks.

    python scripts/bench_embedder.py --db data/bayyina.db --dtype float16 --batch 8

It reads chunk text out of the SQLite database (so the text is your documents, not a shipped
sample), encodes it with the embedder your settings describe, and prints milliseconds per
chunk, chunks per second and peak memory. Nothing is written: no vectors are stored, no
collection is touched.

Run it once per combination you want to compare, in separate processes. Two transformer models
resident at once is more than most machines can take, and a clean process is the only honest
way to attribute the time.

    for dtype in float32 float16; do
      python scripts/bench_embedder.py --db data/bayyina.db --dtype $dtype --batch 8
    done

The same flags also work with the ONNX backend (--backend onnx), which is the default.
"""

from __future__ import annotations

import argparse
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from bayyina.config.settings import PROJECT_ROOT, Settings  # noqa: E402
from bayyina.embeddings.registry import build_embedder  # noqa: E402


def read_chunks(database: Path, limit: int) -> list[str]:
    if not database.exists():
        raise SystemExit(f"no database at {database}; ingest a document first, or pass --db")
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT text FROM chunks WHERE length(text) > 0 ORDER BY document_id, page_number, "
            "chunk_index LIMIT ?",
            (limit,),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        raise SystemExit(f"could not read chunks from {database}: {exc}") from exc
    finally:
        connection.close()
    texts = [row[0] for row in rows]
    if not texts:
        raise SystemExit("the chunks table is empty; ingest a document first")
    return texts


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure embedding throughput on your chunks.")
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "data" / "bayyina.db")
    parser.add_argument("--limit", type=int, default=55, help="chunks to encode (default 55)")
    parser.add_argument("--backend", choices=["onnx", "hf"], default=None)
    parser.add_argument("--model-id", default=None, help="hf only: local directory or repo id")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=2, help="timed passes; the first is warm-up")
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()

    settings = Settings()
    embeddings = settings.embeddings.model_copy(deep=True)
    if arguments.backend:
        embeddings.backend = arguments.backend
    if arguments.model_id:
        embeddings.model_id = arguments.model_id
    if arguments.dtype:
        embeddings.dtype = arguments.dtype
    if arguments.batch:
        embeddings.batch_size = arguments.batch

    texts = read_chunks(arguments.db, arguments.limit)
    characters = sum(len(text) for text in texts)

    started = time.perf_counter()
    embedder = build_embedder(
        embeddings,
        onnx_model_path=settings.embedding_model_path,
        onnx_tokenizer_path=settings.embeddings.model_dir / "tokenizer.json",
    )
    embedder.encode_documents(texts[:1])
    load_seconds = time.perf_counter() - started

    timings: list[float] = []
    vectors = None
    for _ in range(max(1, arguments.repeat)):
        pass_started = time.perf_counter()
        encoded = embedder.encode_documents(texts)
        timings.append(time.perf_counter() - pass_started)
        vectors = np.asarray(encoded.vectors)

    timed = timings[-1]
    result = {
        "backend": embeddings.backend,
        "model": embeddings.model_id or str(embeddings.model_dir),
        "dtype": embeddings.dtype,
        "batch_size": embeddings.batch_size,
        "chunks": len(texts),
        "characters": characters,
        "load_seconds": round(load_seconds, 2),
        "seconds_per_pass": round(timed, 2),
        "ms_per_chunk": round(timed * 1000 / len(texts), 1),
        "chunks_per_second": round(len(texts) / timed, 2),
        "dimension": int(vectors.shape[1]),
        "all_finite": bool(np.isfinite(vectors).all()),
        "norm_min": round(float(np.linalg.norm(vectors, axis=1).min()), 4),
        "norm_max": round(float(np.linalg.norm(vectors, axis=1).max()), 4),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }
    if arguments.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{result['backend']} {result['model']} dtype={result['dtype']} "
              f"batch={result['batch_size']}")
        print(f"  chunks: {result['chunks']} ({result['characters']} characters)")
        print(f"  load: {result['load_seconds']}s")
        print(f"  {result['ms_per_chunk']} ms/chunk, {result['chunks_per_second']} chunks/s "
              f"({result['seconds_per_pass']}s per pass)")
        print(f"  vectors: dim {result['dimension']}, finite={result['all_finite']}, "
              f"norm {result['norm_min']}..{result['norm_max']}")
        print(f"  peak memory: {result['peak_rss_mb']} MB")
        if not result["all_finite"]:
            print("  WARNING: non-finite values in the vectors; this dtype is not usable here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
