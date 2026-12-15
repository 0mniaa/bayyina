"""Print the live collection description and the manifest differences, in words."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayyina.config.settings import Settings  # noqa: E402
from bayyina.services import Services  # noqa: E402


def main() -> int:
    settings = Settings()
    services = Services(settings)
    try:
        store = services.vector_store
        print(f"url: {settings.vectorstore.url}")
        print(f"collection: {store.collection}")
        if not store.ping():
            print("qdrant is not reachable")
            return 1
        try:
            live = store.describe()
        except Exception as exc:
            print(f"collection does not exist yet ({exc.__class__.__name__})")
            print("manifest that would be created:")
            print(store.manifest.to_json())
            return 0
        print(f"points: {live['points_count']}")
        print(f"dense vectors: {live['dense_vectors']}")
        print(f"sparse vectors: {live['sparse_vectors']}")
        differences = store.manifest.compare(live)
        if differences:
            print("MISMATCH:")
            for difference in differences:
                print(f"  - {difference}")
            return 2
        print("manifest matches the live collection")
    finally:
        services.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
