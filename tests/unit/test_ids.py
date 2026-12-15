from __future__ import annotations

from bayyina.common.ids import sha256_hex, stable_chunk_id


def test_stable_chunk_id_is_deterministic_and_position_sensitive() -> None:
    first = stable_chunk_id("doc_1", 1, 0, "نص")
    assert first == stable_chunk_id("doc_1", 1, 0, "نص")
    assert first != stable_chunk_id("doc_1", 1, 1, "نص")
    assert first != stable_chunk_id("doc_1", 2, 0, "نص")
    assert first.startswith("chk_")


def test_sha256_hex_accepts_text_and_bytes() -> None:
    assert sha256_hex("abc") == sha256_hex(b"abc")
