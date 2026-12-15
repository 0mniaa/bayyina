from __future__ import annotations

from pathlib import Path

from bayyina.config.settings import Settings
from bayyina.vectorstore.manifest import CollectionManifest


def _manifest(tmp_path: Path) -> CollectionManifest:
    settings = Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
    )
    return CollectionManifest.from_settings(settings)


def _live(manifest: CollectionManifest, **overrides: object) -> dict[str, object]:
    live: dict[str, object] = {
        "collection": manifest.collection,
        "dense_vectors": {manifest.dense_vector: {"size": manifest.dimension, "distance": "Cosine"}},
        "sparse_vectors": {manifest.sparse_vector: {"modifier": "idf"}},
    }
    live.update(overrides)
    return live


def test_manifest_reflects_settings(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    assert manifest.dimension == 1024
    assert manifest.dense_vector == "dense"
    assert manifest.sparse_vector == "bm25"
    assert manifest.distance == "Cosine"
    assert manifest.sparse_modifier == "idf"
    assert manifest.bm25["model"] == "qdrant/bm25"


def test_matching_collection_has_no_differences(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    assert manifest.compare(_live(manifest)) == []


def test_wrong_dimension_is_reported(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    live = _live(manifest)
    live["dense_vectors"] = {manifest.dense_vector: {"size": 768, "distance": "Cosine"}}
    assert any("dense size" in difference for difference in manifest.compare(live))


def test_wrong_distance_is_reported(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    live = _live(manifest)
    live["dense_vectors"] = {manifest.dense_vector: {"size": 1024, "distance": "Dot"}}
    assert any("dense distance" in difference for difference in manifest.compare(live))


def test_missing_sparse_vector_and_wrong_modifier_are_reported(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    missing = _live(manifest, sparse_vectors={})
    assert any("sparse vector" in difference for difference in manifest.compare(missing))
    wrong = _live(manifest, sparse_vectors={manifest.sparse_vector: {"modifier": "none"}})
    assert any("sparse modifier" in difference for difference in manifest.compare(wrong))


def test_fingerprint_is_stable_and_sensitive(tmp_path: Path) -> None:
    first = _manifest(tmp_path)
    assert first.fingerprint() == _manifest(tmp_path).fingerprint()
    other = CollectionManifest(
        collection="other",
        dense_vector="dense",
        sparse_vector="bm25",
        dimension=1024,
        distance="Cosine",
        sparse_modifier="idf",
    )
    assert first.fingerprint() != other.fingerprint()
