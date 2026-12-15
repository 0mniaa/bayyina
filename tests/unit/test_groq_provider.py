"""Groq provider behaviour against a mocked transport. No network, no key."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import LLMSettings, Settings
from bayyina.llm.base import ChatMessage, LLMError, LLMRateLimited
from bayyina.llm.groq import GroqProvider


def _settings(tmp_path: Path, **overrides: object) -> LLMSettings:
    values: dict[str, object] = {"provider": "groq", "groq_api_key": "test-key", "max_retries": 1}
    values.update(overrides)
    return Settings(
        environment="test",
        base_dir=tmp_path,
        database={"path": tmp_path / "db.sqlite"},
        storage={"root": tmp_path / "storage"},
        llm=values,
    ).llm


def _client(handler) -> httpx.Client:
    return httpx.Client(base_url="https://api.groq.test/openai/v1", transport=httpx.MockTransport(handler))


def test_missing_key_fails_readably(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as error:
        GroqProvider(_settings(tmp_path, groq_api_key=None))
    assert "GROQ_API_KEY" in error.value.message


def test_successful_completion_reports_usage_and_cost(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "answer [1]"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    provider = GroqProvider(
        _settings(tmp_path, price_per_1k_prompt_tokens=0.1, price_per_1k_completion_tokens=0.2),
        client=_client(handler),
    )
    response = provider.complete([ChatMessage(role="user", content="q")])
    assert response.text == "answer [1]"
    assert response.usage.total_tokens == 120
    assert response.usage.cost_usd == pytest.approx(0.014)


def test_rate_limit_is_retried_then_raised(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(429, headers={"retry-after": "0"}, json={"error": "rate"})

    provider = GroqProvider(_settings(tmp_path, max_retries=1), client=_client(handler))
    with pytest.raises(LLMRateLimited):
        provider.complete([ChatMessage(role="user", content="q")])
    assert attempts["count"] == 2


def test_client_error_is_classified(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    provider = GroqProvider(_settings(tmp_path), client=_client(handler))
    with pytest.raises(LLMError):
        provider.complete([ChatMessage(role="user", content="q")])
