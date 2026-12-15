from __future__ import annotations

from pathlib import Path

from bayyina.cache.keys import CacheKeyParts, config_fingerprint
from bayyina.cache.layer import CacheLayer, InMemoryCache
from bayyina.config.settings import CacheSettings, Settings


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
        **overrides,  # type: ignore[arg-type]
    )


def _key(**overrides: object) -> str:
    values = {"namespace": "retrieval", "query": "ما هي مدة الإيجار؟", "top_k": 5, "config": "abc"}
    values.update(overrides)
    return CacheKeyParts(**values).key()  # type: ignore[arg-type]


def test_key_is_stable_for_the_same_inputs() -> None:
    assert _key() == _key()


def test_key_changes_with_model_prompt_config_and_index_generation() -> None:
    base = _key()
    assert _key(model="other-embedder") != base
    assert _key(prompt_version="2026-12-16.1") != base
    assert _key(config="def") != base
    assert _key(index_generation=7) != base


def test_key_ignores_filter_order_but_not_filter_content() -> None:
    assert _key(document_ids=["a", "b"]) == _key(document_ids=["b", "a"])
    assert _key(document_ids=["a"]) != _key(document_ids=["a", "b"])


def test_config_fingerprint_reacts_to_retrieval_settings(tmp_path: Path) -> None:
    first = config_fingerprint(_settings(tmp_path))
    second = config_fingerprint(_settings(tmp_path, retrieval={"final_top_k": 3, "rerank_top_n": 5}))
    assert first != second


def test_unreachable_redis_bypasses_instead_of_failing(tmp_path: Path) -> None:
    layer = CacheLayer(CacheSettings(url="redis://127.0.0.1:6399/0", timeout_seconds=0.05))
    assert layer.backend_name == "memory"
    assert layer.bypassed is True
    layer.set("k", {"value": 1}, ttl_seconds=10)
    assert layer.get("k") == {"value": 1}


def test_cache_errors_are_swallowed_as_misses() -> None:
    class BrokenCache:
        name = "broken"

        def get(self, key: str):
            raise RuntimeError("boom")

        def set(self, key: str, value, ttl_seconds: int) -> None:
            raise RuntimeError("boom")

        def delete(self, key: str) -> None:
            raise RuntimeError("boom")

        def healthy(self) -> bool:
            return False

    layer = CacheLayer(CacheSettings(), backend=BrokenCache())
    assert layer.get("k") is None
    layer.set("k", {"v": 1})
    layer.delete("k")
    assert layer.healthy() is False


def test_in_memory_ttl_expiry() -> None:
    cache = InMemoryCache()
    cache.set("k", {"v": 1}, ttl_seconds=0)
    assert cache.get("k") is None
