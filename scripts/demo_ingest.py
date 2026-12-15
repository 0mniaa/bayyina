"""Ingest the two sample documents and print what the pipeline produced.

Run: .venv/bin/python scripts/demo_ingest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import sample_docs  # noqa: E402
from bayyina.config.settings import Settings  # noqa: E402
from bayyina.services import Services  # noqa: E402


def main() -> int:
    settings = Settings(environment="development", log_json=False, log_level="WARNING")
    services = Services(settings)
    samples = Path("data/samples")
    documents = {
        "ar": sample_docs.build_arabic_sample(samples / "lease_ar.pdf"),
        "en": sample_docs.build_english_sample(samples / "lease_en.pdf"),
    }
    try:
        for language, path in documents.items():
            upload = services.documents.upload(filename=path.name, content=path.read_bytes())
            outcome = services.scheduler.wait(upload.document.id, timeout=300)
            print(f"\n=== {language.upper()} {path.name} ===")
            print(
                f"status={outcome.status.value} pages={outcome.page_count} "
                f"chunks={outcome.chunk_count} ocr_pages={outcome.ocr_pages} "
                f"language={outcome.language} {outcome.duration_ms:.0f}ms"
            )
            for page in services.pages_repo.list_for_document(upload.document.id):
                preview = page.text.replace("\n", " ")[:80]
                print(f"  page {page.page_number} [{page.source.value}] {preview}")
            for chunk in services.chunks_repo.list_for_document(upload.document.id):
                print(
                    f"  chunk {chunk.id} p{chunk.page_number}#{chunk.chunk_index} "
                    f"{chunk.char_count}ch {chunk.source.value} :: {chunk.text[:70]!r}"
                )
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
