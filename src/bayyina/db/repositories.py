"""Repositories: the only place that knows SQL for a given aggregate."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from bayyina.common.time import utc_now_iso
from bayyina.db.database import Database
from bayyina.documents.models import (
    ChunkRecord,
    ChunkSource,
    DocumentRecord,
    DocumentStatus,
    IngestionJobRecord,
    PageRecord,
    PageSource,
)


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        id=row["id"],
        filename=row["filename"],
        content_sha256=row["content_sha256"],
        size_bytes=row["size_bytes"],
        media_type=row["media_type"],
        page_count=row["page_count"],
        status=DocumentStatus(row["status"]),
        language=row["language"],
        ocr_pages=row["ocr_pages"],
        error_message=row["error_message"],
        metadata=json.loads(row["metadata_json"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_page(row: sqlite3.Row) -> PageRecord:
    keys = row.keys()
    return PageRecord(
        id=row["id"],
        document_id=row["document_id"],
        page_number=row["page_number"],
        char_count=row["char_count"],
        source=PageSource(row["source"]),
        ocr_used=bool(row["ocr_used"]),
        text=row["text"],
        text_sha256=row["text_sha256"],
        ocr_error=row["ocr_error"] if "ocr_error" in keys else None,
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    return ChunkRecord(
        id=row["id"],
        document_id=row["document_id"],
        page_number=row["page_number"],
        chunk_index=row["chunk_index"],
        text=row["text"],
        text_normalized=row["text_normalized"],
        char_count=row["char_count"],
        token_count=row["token_count"],
        source=ChunkSource(row["source"]),
        text_sha256=row["text_sha256"],
        created_at=row["created_at"],
    )


class DocumentRepository:
    _UPDATABLE = {
        "filename",
        "page_count",
        "status",
        "language",
        "ocr_pages",
        "error_message",
        "metadata_json",
    }

    def __init__(self, database: Database) -> None:
        self._db = database

    def create(self, record: DocumentRecord) -> DocumentRecord:
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO documents (id, filename, content_sha256, size_bytes, media_type,
                    page_count, status, language, ocr_pages, error_message, metadata_json,
                    created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.filename,
                    record.content_sha256,
                    record.size_bytes,
                    record.media_type,
                    record.page_count,
                    record.status.value,
                    record.language,
                    record.ocr_pages,
                    record.error_message,
                    json.dumps(record.metadata, ensure_ascii=False),
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def get(self, document_id: str) -> DocumentRecord | None:
        with self._db.connect() as connection:
            row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return _row_to_document(row) if row else None

    def get_by_hash(self, content_sha256: str) -> DocumentRecord | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE content_sha256 = ?", (content_sha256,)
            ).fetchone()
        return _row_to_document(row) if row else None

    def list(
        self, *, limit: int = 50, offset: int = 0, status: DocumentStatus | None = None
    ) -> list[DocumentRecord]:
        query = "SELECT * FROM documents"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status.value)
        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._db.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [_row_to_document(row) for row in rows]

    def count(self, status: DocumentStatus | None = None) -> int:
        query = "SELECT COUNT(*) FROM documents"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status.value)
        with self._db.connect() as connection:
            return int(connection.execute(query, params).fetchone()[0])

    def update(self, document_id: str, **fields: Any) -> DocumentRecord:
        unknown = set(fields) - self._UPDATABLE
        if unknown:
            raise ValueError(f"cannot update unknown document fields: {sorted(unknown)}")
        if isinstance(fields.get("status"), DocumentStatus):
            fields["status"] = fields["status"].value
        if isinstance(fields.get("metadata_json"), dict):
            fields["metadata_json"] = json.dumps(fields["metadata_json"], ensure_ascii=False)
        fields["updated_at"] = utc_now_iso()
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with self._db.transaction() as connection:
            connection.execute(
                f"UPDATE documents SET {assignments} WHERE id = ?",
                (*fields.values(), document_id),
            )
        record = self.get(document_id)
        if record is None:
            raise KeyError(document_id)
        return record

    def delete(self, document_id: str) -> None:
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))


class PageRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def replace_for_document(self, document_id: str, pages: list[PageRecord]) -> None:
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            connection.executemany(
                """
                INSERT INTO pages (id, document_id, page_number, char_count, source, ocr_used,
                    text, text_sha256, ocr_error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        page.id,
                        page.document_id,
                        page.page_number,
                        page.char_count,
                        page.source.value,
                        int(page.ocr_used),
                        page.text,
                        page.text_sha256,
                        page.ocr_error,
                    )
                    for page in pages
                ],
            )

    def list_for_document(self, document_id: str) -> list[PageRecord]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM pages WHERE document_id = ? ORDER BY page_number", (document_id,)
            ).fetchall()
        return [_row_to_page(row) for row in rows]

    def get_page(self, document_id: str, page_number: int) -> PageRecord | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT * FROM pages WHERE document_id = ? AND page_number = ?",
                (document_id, page_number),
            ).fetchone()
        return _row_to_page(row) if row else None


class ChunkRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def replace_for_document(self, document_id: str, chunks: list[ChunkRecord]) -> None:
        with self._db.transaction() as connection:
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.executemany(
                """
                INSERT INTO chunks (id, document_id, page_number, chunk_index, text,
                    text_normalized, char_count, token_count, source, text_sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.page_number,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.text_normalized,
                        chunk.char_count,
                        chunk.token_count,
                        chunk.source.value,
                        chunk.text_sha256,
                        chunk.created_at,
                    )
                    for chunk in chunks
                ],
            )

    def list_for_document(
        self, document_id: str, *, limit: int = 100, offset: int = 0
    ) -> list[ChunkRecord]:
        with self._db.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM chunks WHERE document_id = ?
                ORDER BY page_number, chunk_index LIMIT ? OFFSET ?
                """,
                (document_id, limit, offset),
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def get_many(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._db.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", chunk_ids
            ).fetchall()
        return {row["id"]: _row_to_chunk(row) for row in rows}

    def count_for_document(self, document_id: str) -> int:
        with self._db.connect() as connection:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (document_id,)
                ).fetchone()[0]
            )

    def set_token_counts(self, counts: dict[str, int]) -> None:
        if not counts:
            return
        with self._db.transaction() as connection:
            connection.executemany(
                "UPDATE chunks SET token_count = ? WHERE id = ?",
                [(count, chunk_id) for chunk_id, count in counts.items()],
            )

    def count_all(self) -> int:
        with self._db.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


class IngestionJobRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def start(self, job: IngestionJobRecord) -> IngestionJobRecord:
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO ingestion_jobs (id, document_id, status, stage, attempts,
                    error_message, started_at, finished_at, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.document_id,
                    job.status,
                    job.stage,
                    job.attempts,
                    job.error_message,
                    job.started_at,
                    job.finished_at,
                    json.dumps(job.detail, ensure_ascii=False),
                ),
            )
        return job

    def finish(
        self,
        job_id: str,
        *,
        status: str,
        stage: str,
        error_message: str | None = None,
        detail: dict[str, Any] | None = None,
        attempts: int | None = None,
    ) -> None:
        fields: dict[str, Any] = {
            "status": status,
            "stage": stage,
            "error_message": error_message,
            "finished_at": utc_now_iso(),
        }
        if detail is not None:
            fields["detail_json"] = json.dumps(detail, ensure_ascii=False)
        if attempts is not None:
            fields["attempts"] = attempts
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with self._db.transaction() as connection:
            connection.execute(
                f"UPDATE ingestion_jobs SET {assignments} WHERE id = ?",
                (*fields.values(), job_id),
            )

    def list_for_document(self, document_id: str) -> list[IngestionJobRecord]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM ingestion_jobs WHERE document_id = ? ORDER BY started_at DESC",
                (document_id,),
            ).fetchall()
        return [
            IngestionJobRecord(
                id=row["id"],
                document_id=row["document_id"],
                status=row["status"],
                stage=row["stage"],
                attempts=row["attempts"],
                error_message=row["error_message"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                detail=json.loads(row["detail_json"]),
            )
            for row in rows
        ]


class CollectionStateRepository:
    """Index generation and collection manifest, mirrored in SQLite."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def get(self, collection: str) -> tuple[int, dict[str, Any]] | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT index_generation, manifest_json FROM collection_state WHERE collection = ?",
                (collection,),
            ).fetchone()
        if row is None:
            return None
        return int(row["index_generation"]), json.loads(row["manifest_json"])

    def upsert(self, collection: str, manifest: dict[str, Any], generation: int) -> None:
        with self._db.transaction() as connection:
            connection.execute(
                """
                INSERT INTO collection_state (collection, index_generation, manifest_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(collection) DO UPDATE SET
                    index_generation = excluded.index_generation,
                    manifest_json = excluded.manifest_json,
                    updated_at = excluded.updated_at
                """,
                (collection, generation, json.dumps(manifest, ensure_ascii=False), utc_now_iso()),
            )

    def bump_generation(self, collection: str, manifest: dict[str, Any]) -> int:
        current = self.get(collection)
        generation = 1 if current is None else current[0] + 1
        self.upsert(collection, manifest, generation)
        return generation
