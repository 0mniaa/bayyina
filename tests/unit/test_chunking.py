from __future__ import annotations

from bayyina.documents.models import ChunkSource
from bayyina.ingestion.chunking import chunk_page

TEXT = " ".join(f"كلمة{i}" for i in range(300))


def _chunks(text: str, size: int = 300, overlap: int = 50, page: int = 2):
    return chunk_page(
        page,
        text,
        chunk_size_chars=size,
        chunk_overlap_chars=overlap,
        min_chunk_chars=10,
        source=ChunkSource.text,
    )


def test_chunks_stay_within_one_page() -> None:
    chunks = _chunks(TEXT)
    assert chunks
    assert {chunk.page_number for chunk in chunks} == {2}


def test_chunk_indices_are_contiguous_and_sized() -> None:
    chunks = _chunks(TEXT)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.char_count <= 300 for chunk in chunks)
    assert len(chunks) > 3


def test_overlap_carries_context_forward() -> None:
    chunks = _chunks(TEXT, size=200, overlap=60)
    assert len(chunks) > 1
    first_tail = chunks[0].text[-40:]
    assert any(first_tail.split()[-1] in chunk.text for chunk in chunks[1:])


def test_empty_and_short_pages_are_skipped() -> None:
    assert _chunks("   \n\n  ") == []
    assert _chunks("نص قصير") == []


def test_chunking_is_deterministic() -> None:
    assert [chunk.text for chunk in _chunks(TEXT)] == [chunk.text for chunk in _chunks(TEXT)]
