"""Rebuild the vector index from SQLite.

Vectors are derived data: this rebuilds them from chunks.text_normalized without
re-uploading or re-OCR-ing anything. It replaces points per document; it never drops the
collection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayyina.config.settings import Settings  # noqa: E402
from bayyina.services import Services  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document-id", help="reindex a single document")
    parser.add_argument("--dry-run", action="store_true", help="report what would be indexed")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="proceed even though the configured embedder differs from the one that built the index",
    )
    arguments = parser.parse_args()

    settings = Settings()
    print(f"embedder: {settings.embeddings.identity}")
    print(f"collection: {settings.vectorstore.collection}")

    from bayyina.vectorstore.manifest import CollectionManifest

    stored = (
        CollectionManifest.read(settings.manifest_path)
        if settings.manifest_path.exists()
        else None
    )
    if stored is not None and stored.embedding_identity and (
        stored.embedding_identity != settings.embeddings.identity
    ):
        print(f"the index was built with: {stored.embedding_identity}")
        if not arguments.yes:
            print(
                "refusing to mix vector spaces: re-run with --yes to write this model's vectors "
                "into a collection of their own (the collection name follows the embedder)."
            )
            return 2
    services = Services(settings)
    try:
        services.vector_store.ensure_collection()
        documents = services.documents_repo.list(limit=10_000)
        if arguments.document_id:
            documents = [d for d in documents if d.id == arguments.document_id]
        total = 0
        for document in documents:
            chunks = services.chunks_repo.list_for_document(document.id, limit=100_000)
            if not chunks:
                continue
            print(f"{document.id} {document.filename}: {len(chunks)} chunks")
            total += len(chunks)
            if arguments.dry_run:
                continue
            services.indexer.index_document(document, chunks)
        print(f"documents={len(documents)} chunks={total} collection={services.vector_store.collection}")
        print(f"points in collection: {services.vector_store.count()}")
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
