"""Page aware chunking.

Chunks never cross a page boundary: every chunk must be citable to exactly one page.
Sizes are configured in characters and cut on word boundaries so Arabic words are
never split mid-cluster.
"""

from __future__ import annotations

from dataclasses import dataclass

from bayyina.documents.models import ChunkSource
from bayyina.ingestion.normalize import display_text, search_text


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    page_number: int
    chunk_index: int
    text: str
    text_normalized: str
    char_count: int
    source: ChunkSource


def _windows(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        # skip whitespace at the seam so a chunk does not start with a blank line
        while next_start < length and text[next_start].isspace():
            next_start += 1
        start = next_start
    return pieces


def chunk_page(
    page_number: int,
    raw_text: str,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    min_chunk_chars: int,
    source: ChunkSource,
) -> list[ChunkDraft]:
    text = display_text(raw_text)
    if not text:
        return []
    drafts: list[ChunkDraft] = []
    for piece in _windows(text, chunk_size_chars, chunk_overlap_chars):
        normalized = search_text(piece)
        if len(normalized) < min_chunk_chars:
            continue
        drafts.append(
            ChunkDraft(
                page_number=page_number,
                chunk_index=len(drafts),
                text=piece,
                text_normalized=normalized,
                char_count=len(piece),
                source=source,
            )
        )
    return drafts
