"""LLM provider interface.

The RAG pipeline depends on this, not on a vendor SDK, so a provider can be replaced (or a
deterministic stub used in tests) without touching retrieval, prompting or citations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from bayyina.common.errors import BayyinaError

Role = Literal["system", "user", "assistant"]


class LLMError(BayyinaError):
    code = "llm_error"
    status_code = 502


class LLMRateLimited(LLMError):
    code = "llm_rate_limited"
    status_code = 429


class LLMTimeout(LLMError):
    code = "llm_timeout"
    status_code = 504


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: LLMUsage
    latency_ms: float
    finish_reason: str | None = None


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse: ...
