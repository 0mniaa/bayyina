"""Deterministic provider used by every test and by the default configuration.

It is not a language model. It echoes the first piece of evidence with a citation so the
plumbing around it (prompt construction, citation validation, error handling) can be tested
without a key, a network call or a bill. Nothing it produces should be shown to a user as an
answer: `settings.llm.provider` must be `groq` for that.
"""

from __future__ import annotations

import time

from bayyina.config.settings import LLMSettings
from bayyina.llm.base import ChatMessage, LLMProvider, LLMResponse, LLMUsage


class StubProvider:
    name = "stub"

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings
        self.model = "stub-deterministic"
        self.calls: list[list[ChatMessage]] = []

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        self.calls.append(list(messages))
        user_content = messages[-1].content if messages else ""
        lines = user_content.splitlines()
        body = ""
        for index, line in enumerate(lines):
            if line.startswith("[1] "):
                # the header is "[1] file, page N"; the evidence itself is the next line
                for candidate in lines[index + 1 :]:
                    if candidate.strip():
                        body = candidate.strip()
                        break
                break
        if body:
            text = f"According to the evidence, the document states: {body} [1]"
        else:
            text = "The provided evidence does not contain an answer to this question."
        prompt_tokens = sum(len(message.content.split()) for message in messages)
        completion_tokens = len(text.split())
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=usage,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
            finish_reason="stop",
        )


def build_provider(settings: LLMSettings) -> LLMProvider:
    if settings.provider == "stub":
        return StubProvider(settings)
    from bayyina.llm.groq import GroqProvider

    return GroqProvider(settings)
