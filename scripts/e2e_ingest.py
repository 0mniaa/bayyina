"""Phase 1 of the split-process end to end run: ingest the samples into a data directory.

Run in its own process so that OCR subprocesses and the embedding model never share a
process with the query side. See scripts/e2e_retrieval.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import sample_docs  # noqa: E402
from bayyina.config.settings import Settings  # noqa: E402
from bayyina.observability.logging import configure_logging  # noqa: E402
from bayyina.services import Services  # noqa: E402


def build_settings(base: Path, collection: str) -> Settings:
    return Settings(
        environment="test",
        log_json=True,
        base_dir=base,
        database={"path": base / "bayyina.db"},
        storage={"root": base / "storage"},
        vectorstore={"collection": collection},
        embeddings={
            "model_dir": ROOT / "models" / "bge-m3-onnx",
            "max_tokens": 256,
            "batch_size": 1,
        },
        reranker={
            "model_dir": ROOT / "models" / "jina-reranker-v2",
            "max_tokens": 256,
            "batch_size": 2,
        },
        ocr={"tessdata_dir": ROOT / "models" / "tessdata"},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--collection", required=True)
    arguments = parser.parse_args()

    configure_logging("INFO", json_logs=True, stream=sys.stderr)
    base = Path(arguments.data_dir)
    base.mkdir(parents=True, exist_ok=True)
    settings = build_settings(base, arguments.collection)
    services = Services(settings)
    summary: dict[str, object] = {"documents": []}
    try:
        samples = {
            "ar": sample_docs.build_arabic_sample(base / "samples" / "lease_ar.pdf"),
            "en": sample_docs.build_english_sample(base / "samples" / "lease_en.pdf"),
        }
        for language, path in samples.items():
            upload = services.documents.upload(filename=path.name, content=path.read_bytes())
            outcome = services.scheduler.wait(upload.document.id, timeout=600)
            assert outcome is not None
            summary["documents"].append(  # type: ignore[union-attr]
                {
                    "language": language,
                    "document_id": upload.document.id,
                    "status": outcome.status.value,
                    "pages": outcome.page_count,
                    "chunks": outcome.chunk_count,
                    "ocr_pages": outcome.ocr_pages,
                }
            )
        summary["points"] = services.vector_store.count()
    finally:
        services.close()
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
