"""Identifier helpers.

Chunk identifiers must be deterministic: re-ingesting identical content must produce
identical chunk ids so that indexing is idempotent.
"""

from __future__ import annotations

import hashlib
import uuid


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def stable_chunk_id(document_id: str, page_number: int, chunk_index: int, text: str) -> str:
    """Deterministic chunk id derived from its full identity, not from random state."""
    digest = sha256_hex(f"{document_id}|{page_number}|{chunk_index}|{text}")
    return f"chk_{digest[:32]}"
