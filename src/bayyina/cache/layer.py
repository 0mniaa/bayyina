"""Redis cache with a safe bypass.

The application must keep working when Redis is down:

* connection timeouts are short and the client is probed once at startup;
* if the probe fails the layer falls back to an in-process cache and logs it once;
* every operation is wrapped: a cache error is logged and treated as a miss, never raised.

The in-process fallback is not a distributed cache and is not presented as one; it exists so
a single node (and the test suite) behaves correctly with no Redis at all.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from bayyina.config.settings import CacheSettings
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


class Cache(Protocol):
    name: str

    def get(self, key: str) -> Any | None: ...

    def set(self, key: str, value: Any, ttl_seconds: int) -> None: ...

    def delete(self, key: str) -> None: ...

    def healthy(self) -> bool: ...


class InMemoryCache:
    name = "memory"

    def __init__(self) -> None:
        self._values: dict[str, tuple[float, str]] = {}

    def get(self, key: str) -> Any | None:
        entry = self._values.get(key)
        if entry is None:
            return None
        expires_at, payload = entry
        if expires_at < time.time():
            self._values.pop(key, None)
            return None
        return json.loads(payload)

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        self._values[key] = (time.time() + ttl_seconds, json.dumps(value, ensure_ascii=False))

    def delete(self, key: str) -> None:
        self._values.pop(key, None)

    def healthy(self) -> bool:
        return True

    def clear(self) -> None:
        self._values.clear()


class RedisCache:
    name = "redis"

    def __init__(self, url: str, *, timeout_seconds: float = 0.2) -> None:
        import redis

        self._client = redis.Redis.from_url(
            url,
            socket_connect_timeout=timeout_seconds,
            socket_timeout=timeout_seconds,
            decode_responses=True,
        )

    def get(self, key: str) -> Any | None:
        payload = self._client.get(key)
        return json.loads(payload) if payload else None

    def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        self._client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl_seconds)

    def delete(self, key: str) -> None:
        self._client.delete(key)

    def healthy(self) -> bool:
        return bool(self._client.ping())


class CacheLayer:
    """Facade that never lets a cache failure reach the caller."""

    def __init__(self, settings: CacheSettings, *, backend: Cache | None = None) -> None:
        self._settings = settings
        self._bypassed = False
        if backend is not None:
            self._backend: Cache = backend
            return
        if settings.backend == "redis" and settings.url:
            try:
                redis_backend = RedisCache(settings.url, timeout_seconds=settings.timeout_seconds)
                if redis_backend.healthy():
                    self._backend = redis_backend
                    logger.info("cache_backend_ready", backend="redis")
                    return
                logger.warning("cache_unavailable_bypassing", url=settings.url)
            except Exception as exc:
                logger.warning("cache_unavailable_bypassing", url=settings.url, error=str(exc))
            self._bypassed = True
        self._backend = InMemoryCache()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def bypassed(self) -> bool:
        return self._bypassed

    def get(self, key: str) -> Any | None:
        try:
            return self._backend.get(key)
        except Exception as exc:
            logger.warning("cache_get_failed", backend=self._backend.name, error=str(exc))
            return None

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        try:
            self._backend.set(key, value, ttl_seconds or self._settings.ttl_seconds)
        except Exception as exc:
            logger.warning("cache_set_failed", backend=self._backend.name, error=str(exc))

    def delete(self, key: str) -> None:
        try:
            self._backend.delete(key)
        except Exception as exc:
            logger.warning("cache_delete_failed", backend=self._backend.name, error=str(exc))

    def healthy(self) -> bool:
        try:
            return self._backend.healthy()
        except Exception:
            return False
