"""Run registry: every evaluation run recorded with the things that make it reproducible.

    python scripts/eval_runs.py list
    python scripts/eval_runs.py show <run-id>
    python scripts/eval_runs.py compare <run-id-a> <run-id-b>

One run is one JSON file under `eval/runs/`, and `eval/runs/index.jsonl` is the append-only
line-per-run index the table reads. A record carries:

    config       the settings the run actually used (collection, thresholds, model paths)
    models       embedder and reranker identity
    prompt       sha256 of the prompt module, so a prompt edit is visible as a new version
    dataset      sha256 over the question set plus the collection's point count
    metrics      whatever the harness measured, numbers only
    git          commit the run came from, and whether the tree was dirty

`--backend mlflow` writes the same record through MLflow when `mlflow` is installed
(`pip install -e ".[mlops]"`); without it the local store is used, so a run is never lost
because an optional dependency is missing. Nothing here contacts a server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bayyina.config.settings import PROJECT_ROOT, Settings  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "eval" / "runs"
INDEX = RUNS_DIR / "index.jsonl"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        )
    except OSError:
        return {"commit": "", "dirty": None}
    return {"commit": commit, "dirty": dirty}


def prompt_version() -> str:
    return _sha(PROJECT_ROOT / "src" / "bayyina" / "rag" / "prompts.py")


def dataset_hash(questions: list[dict[str, Any]], *, collection: str, points: int) -> str:
    payload = json.dumps(
        {"questions": questions, "collection": collection, "points": points},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def config_snapshot(settings: Settings) -> dict[str, Any]:
    return {
        "collection": settings.vectorstore.collection,
        "embedding_backend": settings.embeddings.backend,
        "embedding_model_dir": str(settings.embeddings.model_dir),
        "reranker_backend": settings.reranker.backend,
        "reranker_model_dir": str(settings.reranker.model_dir),
        "rerank_enabled": settings.retrieval.rerank_enabled,
        "min_dense_score": settings.retrieval.min_dense_score,
        "min_rerank_score": settings.retrieval.min_rerank_score,
        "rrf_k": settings.retrieval.rrf_k,
        "final_top_k": settings.retrieval.final_top_k,
        "chunk_size_chars": settings.chunking.chunk_size_chars,
        "chunk_overlap_chars": settings.chunking.chunk_overlap_chars,
        "llm_provider": settings.llm.provider,
        "llm_model": settings.llm.model,
        "llm_temperature": settings.llm.temperature,
    }


def log_run(
    *,
    name: str,
    metrics: dict[str, float],
    config: dict[str, Any] | None = None,
    dataset: str = "",
    backend: str = "local",
    tags: dict[str, str] | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record one run. Returns the record, whether it went to MLflow or the local store."""
    settings = Settings()
    now = datetime.now(UTC)
    record: dict[str, Any] = {
        "id": f"{now.strftime('%Y%m%dT%H%M%SZ')}-{name}",
        "name": name,
        "run_at": now.isoformat(timespec="seconds"),
        "config": config if config is not None else config_snapshot(settings),
        "models": {
            "embedding": f"{settings.embeddings.backend}:{settings.embeddings.onnx_file}",
            "reranker": (
                f"{settings.reranker.backend}:{settings.reranker.onnx_file}"
                if settings.reranker.enabled
                else "disabled"
            ),
        },
        "prompt": prompt_version(),
        "dataset": dataset,
        "metrics": {key: float(value) for key, value in metrics.items()},
        "git": _git(),
        "tags": tags or {},
        "artifacts": artifacts or {},
        "backend": backend,
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"{record['id']}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with INDEX.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": record["id"], "name": name, "run_at": record["run_at"]}) + "\n")

    if backend == "mlflow":
        try:
            import mlflow  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "backend=mlflow needs the optional extra: pip install -e \".[mlops]\""
            ) from exc
        mlflow.set_tracking_uri(f"file:{(PROJECT_ROOT / 'eval' / 'mlruns').as_posix()}")
        mlflow.set_experiment("bayyina")
        with mlflow.start_run(run_name=record["id"]):
            mlflow.log_params({key: str(value) for key, value in record["config"].items()})
            mlflow.log_params({"prompt": record["prompt"], "dataset": record["dataset"]})
            mlflow.log_metrics(record["metrics"])
            mlflow.set_tags({**record["tags"], "git": record["git"].get("commit", "")})
    return record


def _records() -> list[dict[str, Any]]:
    if not RUNS_DIR.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for path in sorted(RUNS_DIR.glob("*.json")):
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    return runs


def list_runs() -> int:
    runs = _records()
    if not runs:
        print(f"no runs under {RUNS_DIR}")
        return 1
    print(f"{'id':<40} {'prompt':<18} {'dataset':<18} {'metrics'}")
    for run in runs:
        metrics = " ".join(f"{key}={value:.3f}" for key, value in sorted(run["metrics"].items())[:6])
        print(f"{run['id']:<40} {run['prompt']:<18} {run['dataset']:<18} {metrics}")
    return 0


def show_run(run_id: str) -> int:
    for run in _records():
        if run["id"] == run_id or run["id"].endswith(run_id):
            print(json.dumps(run, ensure_ascii=False, indent=2))
            return 0
    print(f"no run matching {run_id!r}")
    return 1


def compare(a: str, b: str) -> int:
    runs = {run["id"]: run for run in _records()}
    first = next((run for key, run in runs.items() if key == a or key.endswith(a)), None)
    second = next((run for key, run in runs.items() if key == b or key.endswith(b)), None)
    if first is None or second is None:
        print("one of the two run ids was not found")
        return 1
    keys = sorted(set(first["metrics"]) | set(second["metrics"]))
    print(f"{'metric':<28} {'A':>10} {'B':>10} {'delta':>10}")
    for key in keys:
        left = first["metrics"].get(key)
        right = second["metrics"].get(key)
        if left is None or right is None:
            print(f"{key:<28} {left if left is not None else '-':>10} {right if right is not None else '-':>10} {'':>10}")
            continue
        print(f"{key:<28} {left:>10.4f} {right:>10.4f} {right - left:>+10.4f}")
    changed = {
        key: (first.get(key), second.get(key))
        for key in ("prompt", "dataset", "config")
        if first.get(key) != second.get(key)
    }
    if changed:
        print("\nnot comparable without care:")
        for key in changed:
            print(f"  {key} changed between the two runs")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluation run registry")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="every recorded run, newest last")
    show = sub.add_parser("show", help="one run, as JSON")
    show.add_argument("run_id")
    cmp = sub.add_parser("compare", help="metric-by-metric diff of two runs")
    cmp.add_argument("a")
    cmp.add_argument("b")
    arguments = parser.parse_args(argv)

    if arguments.command == "list":
        return list_runs()
    if arguments.command == "show":
        return show_run(arguments.run_id)
    return compare(arguments.a, arguments.b)


if __name__ == "__main__":
    sys.exit(main())
