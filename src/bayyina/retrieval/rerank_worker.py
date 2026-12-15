"""Out-of-process reranker worker.

The reranker is 280 MB of weights plus activation buffers. Keeping it in the API process
means that memory is resident for every request, even the ones that never rerank, and on a
small host it does not fit next to the 570 MB embedder. So it runs here: load on first
request, answer, and exit when nothing has arrived for `--idle-timeout` seconds.

Protocol: one JSON object per line in, one per line out, on stdin/stdout.
    in : {"id": 1, "query": "...", "documents": ["...", "..."]}
    out: {"id": 1, "scores": [0.1, -2.3], "error": null}
The first line written is {"ready": true} once the model is loaded.
"""

from __future__ import annotations

import argparse
import json
import select
import sys
from pathlib import Path

from bayyina.config.settings import RerankerSettings
from bayyina.retrieval.rerank_registry import build_reranker
from bayyina.observability.logging import configure_logging
from bayyina.retrieval.rerank import OnnxCrossEncoderReranker


def _respond(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bayyina reranker worker")
    parser.add_argument("--backend", choices=("onnx", "hf"), default="onnx")
    parser.add_argument("--model-id", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--tokenizer-path", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--score-activation", choices=("none", "sigmoid"), default="none")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--idle-timeout", type=float, default=300.0)
    arguments = parser.parse_args(argv)

    # stdout carries the protocol; logs must never be written there
    configure_logging("INFO", json_logs=True, stream=sys.stderr)

    model_path = Path(arguments.model_path) if arguments.model_path else None
    tokenizer_path = Path(arguments.tokenizer_path) if arguments.tokenizer_path else None
    settings = RerankerSettings(
        # the worker is itself the separate process, so it must build the model directly:
        # with mode="subprocess" build_reranker returns a SubprocessReranker, which then tries
        # to spawn another worker and has no load() at all.
        mode="in_process",
        backend=arguments.backend,
        model_id=arguments.model_id,
        model_dir=(model_path.parent if model_path else Path("models/jina-reranker-v2")),
        onnx_file=(model_path.name if model_path else "model_int8.onnx"),
        tokenizer_path=tokenizer_path,
        max_tokens=arguments.max_tokens,
        batch_size=arguments.batch_size,
        intra_op_threads=arguments.threads,
        device=arguments.device,
        score_activation=arguments.score_activation,
    )
    reranker = build_reranker(
        settings, onnx_model_path=model_path, onnx_tokenizer_path=tokenizer_path
    )
    assert reranker is not None
    reranker.load()
    _respond({"ready": True})

    while True:
        readable, _, _ = select.select([sys.stdin], [], [], arguments.idle_timeout)
        if not readable:
            break  # idle: exit and give the memory back
        line = sys.stdin.readline()
        if not line:
            break
        try:
            request = json.loads(line)
            scores = reranker.score(str(request["query"]), list(request["documents"]))
            _respond({"id": request.get("id"), "scores": scores, "error": None})
        except Exception as exc:  # report, do not die: the parent decides what to do
            _respond({"id": None, "scores": [], "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
