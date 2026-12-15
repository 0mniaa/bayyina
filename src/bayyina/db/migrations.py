"""Schema migrations.

Each entry is the SQL that moves the database from version N-1 to N. Migrations are applied
in order at startup and the version is recorded in PRAGMA user_version. They only add
things: no migration drops or rewrites data.
"""

from __future__ import annotations

MIGRATIONS: dict[int, str] = {
    2: """
    -- Persisted workflow execution: what actually ran, stage by stage.
    CREATE TABLE IF NOT EXISTS workflow_runs (
        id              TEXT PRIMARY KEY,
        workflow        TEXT NOT NULL,
        query           TEXT NOT NULL,
        status          TEXT NOT NULL,
        sufficient      INTEGER NOT NULL DEFAULT 0,
        answer_chars    INTEGER NOT NULL DEFAULT 0,
        claims_total    INTEGER NOT NULL DEFAULT 0,
        claims_supported INTEGER NOT NULL DEFAULT 0,
        error_message   TEXT,
        started_at      TEXT NOT NULL,
        finished_at     TEXT,
        duration_ms     REAL,
        detail_json     TEXT NOT NULL DEFAULT '{}'
    );

    CREATE INDEX IF NOT EXISTS idx_workflow_runs_started ON workflow_runs(started_at DESC);

    CREATE TABLE IF NOT EXISTS workflow_events (
        id              TEXT PRIMARY KEY,
        run_id          TEXT NOT NULL REFERENCES workflow_runs(id) ON DELETE CASCADE,
        sequence        INTEGER NOT NULL,
        stage           TEXT NOT NULL,
        status          TEXT NOT NULL,
        started_at      TEXT NOT NULL,
        finished_at     TEXT,
        duration_ms     REAL,
        detail_json     TEXT NOT NULL DEFAULT '{}'
    );

    CREATE INDEX IF NOT EXISTS idx_workflow_events_run ON workflow_events(run_id, sequence);
    """,
    3: """
    -- Per-page OCR outcome: a page whose OCR failed says so, instead of the document failing.
    ALTER TABLE pages ADD COLUMN ocr_error TEXT;
    """,
}
