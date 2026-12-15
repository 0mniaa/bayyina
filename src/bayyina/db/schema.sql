-- Bayyina schema, version 1.
-- SQLite is the system of record for documents, pages, chunks and ingestion state.
-- Vectors live in Qdrant; this database is what makes them recoverable and auditable.

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    filename        TEXT NOT NULL,
    content_sha256  TEXT NOT NULL UNIQUE,
    size_bytes      INTEGER NOT NULL,
    media_type      TEXT NOT NULL,
    page_count      INTEGER,
    status          TEXT NOT NULL,
    language        TEXT,
    ocr_pages       INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_created ON documents(created_at DESC);

CREATE TABLE IF NOT EXISTS pages (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number     INTEGER NOT NULL,
    char_count      INTEGER NOT NULL,
    source          TEXT NOT NULL,
    ocr_used        INTEGER NOT NULL DEFAULT 0,
    text            TEXT NOT NULL,
    text_sha256     TEXT NOT NULL,
    UNIQUE (document_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number     INTEGER NOT NULL,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    text_normalized TEXT NOT NULL,
    char_count      INTEGER NOT NULL,
    token_count     INTEGER,
    source          TEXT NOT NULL,
    text_sha256     TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    UNIQUE (document_id, page_number, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id, page_number, chunk_index);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status          TEXT NOT NULL,
    stage           TEXT NOT NULL,
    attempts        INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    detail_json     TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_jobs_document ON ingestion_jobs(document_id, started_at DESC);

-- Tracks the vector index generation per collection so caches and clients can tell
-- when the index changed underneath them.
CREATE TABLE IF NOT EXISTS collection_state (
    collection      TEXT PRIMARY KEY,
    index_generation INTEGER NOT NULL DEFAULT 0,
    manifest_json   TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
