"""SQLite access layer.

One connection per unit of work, WAL journaling, foreign keys enforced, explicit
transactions. No ORM: the schema is small and SQL stays readable.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from bayyina.common.errors import ConfigurationError
from bayyina.db.migrations import MIGRATIONS
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 3
_SCHEMA_FILE = Path(__file__).with_name("schema.sql")


class Database:
    def __init__(self, path: Path, *, busy_timeout_ms: int = 5000) -> None:
        self._path = path
        self._busy_timeout_ms = busy_timeout_ms

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            self._path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
        return connection

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the schema if needed and verify the on-disk version matches."""
        schema = _SCHEMA_FILE.read_text(encoding="utf-8")
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise ConfigurationError(
                    "database schema is newer than this build",
                    details={"database_version": version, "supported_version": SCHEMA_VERSION},
                )
            if version == 0:
                connection.executescript(schema)
                version = 1
                logger.info("database_initialized", path=str(self._path), version=version)
            if version < SCHEMA_VERSION:
                for target in range(version + 1, SCHEMA_VERSION + 1):
                    migration = MIGRATIONS.get(target)
                    if migration is None:
                        raise ConfigurationError(
                            "database schema is older than this build and no migration is registered",
                            details={"database_version": version, "target_version": target},
                        )
                    connection.executescript(migration)
                    connection.execute(f"PRAGMA user_version = {target}")
                    logger.info("database_migrated", path=str(self._path), version=target)

    def ping(self) -> bool:
        try:
            with self.connect() as connection:
                connection.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            logger.exception("database_ping_failed", path=str(self._path))
            return False
