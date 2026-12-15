"""Content addressed document storage.

Files are stored by SHA-256 so identical uploads cost one file and re-ingestion is
deterministic. Writes are atomic: a partial file never becomes visible.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from bayyina.common.errors import NotFound


class DocumentStorage:
    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, content_sha256: str) -> Path:
        return self._root / "documents" / content_sha256[:2] / f"{content_sha256}.pdf"

    def derived_path(self, content_sha256: str, suffix: str) -> Path:
        path = self._root / "derived" / content_sha256[:2] / f"{content_sha256}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def exists(self, content_sha256: str) -> bool:
        return self.path_for(content_sha256).exists()

    def put(self, content_sha256: str, content: bytes) -> Path:
        target = self.path_for(content_sha256)
        if target.exists() and target.stat().st_size == len(content):
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(dir=target.parent, suffix=".part")
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, target)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
        return target

    def require(self, content_sha256: str) -> Path:
        path = self.path_for(content_sha256)
        if not path.exists():
            raise NotFound(
                "the document file is not in storage",
                details={"content_sha256": content_sha256},
            )
        return path
