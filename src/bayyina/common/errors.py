"""Application error hierarchy.

Every error carries a stable machine code and an HTTP status so that the API layer
never has to guess. Errors are logged where they are raised; nothing is swallowed.
"""

from __future__ import annotations

from typing import Any


class BayyinaError(Exception):
    """Base class for all application errors."""

    code: str = "internal_error"
    status_code: int = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class ConfigurationError(BayyinaError):
    code = "configuration_error"
    status_code = 500


class ValidationFailure(BayyinaError):
    code = "validation_error"
    status_code = 422


class NotFound(BayyinaError):
    code = "not_found"
    status_code = 404


class Conflict(BayyinaError):
    code = "conflict"
    status_code = 409


class AuthenticationFailure(BayyinaError):
    code = "unauthenticated"
    status_code = 401


class UpstreamFailure(BayyinaError):
    code = "upstream_failure"
    status_code = 502


class InsufficientContext(BayyinaError):
    """Retrieved evidence is not good enough to answer from."""

    code = "insufficient_context"
    status_code = 200


class TransientFailure(BayyinaError):
    """A failure that is worth retrying (I/O, temporary resource exhaustion)."""

    code = "transient_failure"
    status_code = 503
