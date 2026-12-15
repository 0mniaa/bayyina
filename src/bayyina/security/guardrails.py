"""NeMo Guardrails integration.

The rail here is deterministic: an input flow calls `bayyina_scan_injection`, which runs the
same detector as the application gate, and stops the turn when it fires. No LLM is involved,
which is why it works without a key and why it cannot be talked around by prompt wording the
way a self-check rail can.

What this does *not* do: it does not run NeMo's LLM based rails (self check input/output,
dialog rails). Those need a model and a calibrated configuration, and an untested rail is
worse than no rail. The application gate in `security/guard.py` remains the primary control;
this is a second, independent implementation of the same policy at framework level.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bayyina.common.errors import ConfigurationError
from bayyina.observability.logging import get_logger
from bayyina.security.injection import scan_for_injection

logger = get_logger(__name__)

DEFAULT_RAILS_PATH = Path("security/rails")


@dataclass(frozen=True, slots=True)
class GuardrailsVerdict:
    blocked: bool
    message: str | None
    engine: str


def _scan_action(text: str) -> bool:
    """Action invoked from Colang: True means the rail fires."""
    report = scan_for_injection(text)
    if report.detected:
        logger.warning("guardrails_rail_fired", categories=report.categories)
    return report.detected


class GuardrailsGate:
    def __init__(self, rails_path: Path | None = None) -> None:
        self._rails_path = rails_path or DEFAULT_RAILS_PATH
        self._rails = None

    def _load(self):
        if self._rails is not None:
            return self._rails
        try:
            from nemoguardrails import Guardrails, RailsConfig
        except Exception as exc:  # pragma: no cover - import guard
            raise ConfigurationError(
                "nemoguardrails is not installed; install it or disable the guardrails gate",
                details={"error": str(exc)},
            ) from exc
        if not self._rails_path.exists():
            raise ConfigurationError(
                "guardrails configuration directory is missing",
                details={"path": str(self._rails_path)},
            )
        config = RailsConfig.from_path(str(self._rails_path))
        # Guardrails is the supported entry point since 0.25; LLMRails is deprecated
        rails = Guardrails(config)
        rails.register_action(_scan_action, "bayyina_scan_injection")
        self._rails = rails
        logger.info("guardrails_loaded", path=str(self._rails_path))
        return rails

    def check(self, text: str) -> GuardrailsVerdict:
        rails = self._load()
        result = rails.generate(messages=[{"role": "user", "content": text}])
        response = result.get("content") if isinstance(result, dict) else str(result)
        blocked = bool(response) and "blocked by a security check" in response
        return GuardrailsVerdict(blocked=blocked, message=response, engine="nemoguardrails")
