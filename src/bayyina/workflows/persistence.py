"""Persisted workflow execution.

Every stage writes a row: what ran, whether it succeeded, how long it took, and a small
detail payload. The frontend's workflow inspector reads these rows, which is the only way
its diagram can be real rather than decorative.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from bayyina.common.ids import new_id
from bayyina.common.time import utc_now_iso
from bayyina.db.database import Database
from bayyina.observability import tracing


@dataclass(frozen=True, slots=True)
class WorkflowRun:
    id: str
    workflow: str
    query: str
    status: str
    sufficient: bool
    answer_chars: int
    error_message: str | None
    started_at: str
    finished_at: str | None
    duration_ms: float | None
    detail: dict[str, Any]


@dataclass(frozen=True, slots=True)
class WorkflowEvent:
    id: str
    run_id: str
    sequence: int
    stage: str
    status: str
    started_at: str
    finished_at: str | None
    duration_ms: float | None
    detail: dict[str, Any]


class WorkflowRunRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def start(self, *, run_id: str, workflow: str, query: str, detail: dict[str, Any] | None = None) -> None:
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO workflow_runs (id, workflow, query, status, started_at, detail_json)
                VALUES (?, ?, ?, 'running', ?, ?)
                """,
                (run_id, workflow, query, utc_now_iso(), json.dumps(detail or {}, ensure_ascii=False)),
            )

    def record_event(
        self,
        *,
        run_id: str,
        stage: str,
        status: str,
        started_at: str,
        finished_at: str,
        duration_ms: float,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._db.transaction() as connection:
            sequence = int(
                connection.execute(
                    "SELECT COALESCE(MAX(sequence), 0) + 1 FROM workflow_events WHERE run_id = ?",
                    (run_id,),
                ).fetchone()[0]
            )
            connection.execute(
                """
                INSERT INTO workflow_events (id, run_id, sequence, stage, status, started_at,
                    finished_at, duration_ms, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id("wev"),
                    run_id,
                    sequence,
                    stage,
                    status,
                    started_at,
                    finished_at,
                    duration_ms,
                    json.dumps(detail or {}, ensure_ascii=False),
                ),
            )

    def finish(
        self,
        *,
        run_id: str,
        status: str,
        sufficient: bool,
        answer_chars: int,
        error_message: str | None = None,
        duration_ms: float | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._db.transaction() as connection:
            connection.execute(
                """
                UPDATE workflow_runs SET status = ?, sufficient = ?, answer_chars = ?,
                    error_message = ?, finished_at = ?, duration_ms = ?, detail_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    int(sufficient),
                    answer_chars,
                    error_message,
                    utc_now_iso(),
                    duration_ms,
                    json.dumps(detail or {}, ensure_ascii=False),
                    run_id,
                ),
            )

    def fail_orphaned_runs(self) -> int:
        """Mark runs left 'running' by a dead process as failed.

        A run row is written before the workflow starts and updated when it ends. If the
        process dies in between, the row would claim to be running forever, which makes the
        inspector lie. At startup the truth is knowable: nothing is running yet.
        """
        with self._db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE workflow_runs
                SET status = 'failed', finished_at = ?, error_message = 'the process ended before the run finished'
                WHERE status = 'running'
                """,
                (utc_now_iso(),),
            )
            return int(cursor.rowcount or 0)

    def get(self, run_id: str) -> tuple[WorkflowRun, list[WorkflowEvent]] | None:
        with self._db.connect() as connection:
            row = connection.execute("SELECT * FROM workflow_runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            events = connection.execute(
                "SELECT * FROM workflow_events WHERE run_id = ? ORDER BY sequence", (run_id,)
            ).fetchall()
        run = WorkflowRun(
            id=row["id"],
            workflow=row["workflow"],
            query=row["query"],
            status=row["status"],
            sufficient=bool(row["sufficient"]),
            answer_chars=row["answer_chars"],
            error_message=row["error_message"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            duration_ms=row["duration_ms"],
            detail=json.loads(row["detail_json"]),
        )
        return run, [
            WorkflowEvent(
                id=event["id"],
                run_id=event["run_id"],
                sequence=event["sequence"],
                stage=event["stage"],
                status=event["status"],
                started_at=event["started_at"],
                finished_at=event["finished_at"],
                duration_ms=event["duration_ms"],
                detail=json.loads(event["detail_json"]),
            )
            for event in events
        ]

    def list(self, *, limit: int = 50, offset: int = 0) -> list[WorkflowRun]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM workflow_runs ORDER BY started_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [
            WorkflowRun(
                id=row["id"],
                workflow=row["workflow"],
                query=row["query"],
                status=row["status"],
                sufficient=bool(row["sufficient"]),
                answer_chars=row["answer_chars"],
                error_message=row["error_message"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                duration_ms=row["duration_ms"],
                detail=json.loads(row["detail_json"]),
            )
            for row in rows
        ]


class RunRecorder:
    """Times and persists each stage of a run."""

    def __init__(self, repository: WorkflowRunRepository, run_id: str) -> None:
        self._repository = repository
        self._run_id = run_id

    @contextmanager
    def stage(self, name: str, detail: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        started_at = utc_now_iso()
        started = time.perf_counter()
        extra: dict[str, Any] = {}
        try:
            with tracing.span(f"workflow.{name}", stage=name):
                yield extra
        except Exception as exc:
            self._repository.record_event(
                run_id=self._run_id,
                stage=name,
                status="failed",
                started_at=started_at,
                finished_at=utc_now_iso(),
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
                detail={**(detail or {}), **extra, "error": f"{type(exc).__name__}: {exc}"},
            )
            raise
        self._repository.record_event(
            run_id=self._run_id,
            stage=name,
            status="succeeded",
            started_at=started_at,
            finished_at=utc_now_iso(),
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            detail={**(detail or {}), **extra},
        )
