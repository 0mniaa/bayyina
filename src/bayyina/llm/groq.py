"""Groq provider (OpenAI compatible chat completions).

Not verified against the live service in this build: no API key was available, so the only
exercise is through a mocked transport in the tests. Set BAYYINA_LLM__PROVIDER=groq and
BAYYINA_LLM__GROQ_API_KEY to use it, and expect to confirm it yourself the first time.

Free tier limits at the time of writing are 10 requests per minute and 100 per day per
model, which is why a 429 is retried with the server's Retry-After and why usage and cost
are recorded per call.
"""

from __future__ import annotations

import time

import httpx

from bayyina.common.errors import ConfigurationError
from bayyina.config.settings import LLMSettings
from bayyina.llm.base import ChatMessage, LLMError, LLMRateLimited, LLMResponse, LLMTimeout, LLMUsage
from bayyina.observability.logging import get_logger

logger = get_logger(__name__)


class GroqProvider:
    name = "groq"

    def __init__(self, settings: LLMSettings, *, client: httpx.Client | None = None) -> None:
        if settings.groq_api_key is None:
            raise ConfigurationError(
                "BAYYINA_LLM__GROQ_API_KEY is not set; the Groq provider cannot be used"
            )
        self._settings = settings
        self.model = settings.model
        self._client = client or httpx.Client(
            base_url=settings.groq_base_url, timeout=settings.timeout_seconds
        )

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
            "max_tokens": max_tokens or self._settings.max_tokens,
            "temperature": self._settings.temperature if temperature is None else temperature,
        }
        headers = {"Authorization": f"Bearer {self._settings.groq_api_key.get_secret_value()}"}
        started = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._client.post("/chat/completions", json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                raise LLMTimeout(
                    f"Groq did not answer within {self._settings.timeout_seconds}s"
                ) from exc
            except httpx.HTTPError as exc:
                raise LLMError(f"Groq request failed: {exc}") from exc

            if response.status_code == 429:
                retry_after = float(response.headers.get("retry-after", "1") or 1)
                if attempt > self._settings.max_retries:
                    raise LLMRateLimited(
                        "Groq rate limit reached", details={"retry_after": retry_after}
                    )
                logger.warning("groq_rate_limited", attempt=attempt, retry_after=retry_after)
                time.sleep(min(retry_after, 10.0))
                continue
            if response.status_code >= 500 and attempt <= self._settings.max_retries:
                logger.warning("groq_server_error", status=response.status_code, attempt=attempt)
                time.sleep(min(2.0 * attempt, 8.0))
                continue
            if response.status_code >= 400:
                raise LLMError(
                    "Groq rejected the request",
                    details={"status": response.status_code, "body": response.text[:500]},
                )
            break

        body = response.json()
        choice = (body.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        usage_payload = body.get("usage") or {}
        prompt_tokens = int(usage_payload.get("prompt_tokens", 0))
        completion_tokens = int(usage_payload.get("completion_tokens", 0))
        cost = (
            prompt_tokens / 1000 * self._settings.price_per_1k_prompt_tokens
            + completion_tokens / 1000 * self._settings.price_per_1k_completion_tokens
        )
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=int(usage_payload.get("total_tokens", prompt_tokens + completion_tokens)),
            cost_usd=round(cost, 6),
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "groq_completion",
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
        )
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.get("finish_reason"),
        )
