"""One command that reproduces the whole evaluation and records it.

    python scripts/reproduce.py                 # matrix + case suite, logged
    python scripts/reproduce.py --suite-only    # case suite only
    python scripts/reproduce.py --two-pass      # small host: retrieval and rerank in two passes

What it runs, in order:

1. `scripts/test_suite.py` over the indexed documents, with a pass criterion per case type;
2. `scripts/eval_matrix.py` over the retrieval configurations;
3. the run registry (`scripts/eval_runs.py list`), one record per configuration plus one for
   the suite, each carrying config, models, prompt hash, dataset hash and the numbers.

On a host that cannot hold the embedder and the reranker at the same time (2 GB, ADR 0006)
pass `--two-pass`: the matrix runs hybrid first with `--save-rankings`, then the rerank
configuration in a second process that never loads the embedder. The rerank configuration is
then measured for real instead of being skipped or, worse, reported as if it had reranked.

Nothing is written to the database and no document is added to the corpus.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from bayyina.config.settings import PROJECT_ROOT  # noqa: E402

SUITE_JSON = PROJECT_ROOT / "eval" / "suite-latest.json"
MATRIX_JSON = PROJECT_ROOT / "eval" / "matrix-latest.json"


def _run(command: list[str]) -> int:
    print(f"\n$ {' '.join(command)}", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    print(f"  exit {result.returncode} in {time.perf_counter() - started:.1f}s", flush=True)
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce the evaluation and record it")
    parser.add_argument("--suite-only", action="store_true")
    parser.add_argument("--matrix-only", action="store_true")
    parser.add_argument(
        "--two-pass",
        action="store_true",
        help="retrieval and rerank in separate processes (a host that cannot hold both models)",
    )
    parser.add_argument(
        "--configs",
        default="dense,hybrid",
        help="matrix configurations for the single-pass run (default dense,hybrid)",
    )
    parser.add_argument("--mlflow-backend", choices=("local", "mlflow"), default="local")
    arguments = parser.parse_args(argv)

    python = sys.executable
    failures = 0

    if not arguments.matrix_only:
        failures += _run(
            [
                python,
                "scripts/test_suite.py",
                "--json",
                str(SUITE_JSON),
                "--report",
                str(PROJECT_ROOT / "eval" / "suite.md"),
            ]
        )
        if SUITE_JSON.exists():
            _log_suite()

    if not arguments.suite_only:
        matrix = [
            python,
            "scripts/eval_matrix.py",
            "--report",
            str(PROJECT_ROOT / "eval" / "report-matrix.md"),
            "--json",
            str(MATRIX_JSON),
            "--log-runs",
            "--mlflow-backend",
            arguments.mlflow_backend,
        ]
        if arguments.two_pass:
            with tempfile.TemporaryDirectory() as directory:
                rankings = Path(directory) / "rankings.json"
                failures += _run([*matrix, "--configs", "hybrid", "--save-rankings", str(rankings)])
                failures += _run(
                    [
                        python,
                        "scripts/eval_matrix.py",
                        "--configs",
                        "hybrid+rerank",
                        "--load-rankings",
                        str(rankings),
                        "--log-runs",
                        "--mlflow-backend",
                        arguments.mlflow_backend,
                    ]
                )
        else:
            failures += _run([*matrix, "--configs", arguments.configs])

    print("\n--- recorded runs ---", flush=True)
    subprocess.run([python, "scripts/eval_runs.py", "list"], cwd=PROJECT_ROOT, check=False)
    return 0 if failures == 0 else 1


def _log_suite() -> None:
    from scripts.eval_runs import dataset_hash, log_run

    suite = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    metrics: dict[str, float] = {}
    for kind, totals in suite.get("totals", {}).items():
        metrics[f"suite_{kind}_cases"] = float(totals["cases"])
        metrics[f"suite_{kind}_pass"] = float(totals["pass"])
    cases = suite.get("cases", [])
    metrics["suite_total_cases"] = float(len(cases))
    metrics["suite_total_pass"] = float(sum(1 for case in cases if case["passed"]))
    log_run(
        name="case-suite",
        metrics=metrics,
        dataset=dataset_hash(
            [{"id": case["id"], "kind": case["kind"]} for case in cases],
            collection=suite.get("collection", ""),
            points=0,
        ),
        backend="local",
        tags={"harness": "test_suite", "rerank": str(suite.get("rerank_enabled"))},
    )


if __name__ == "__main__":
    sys.exit(main())
