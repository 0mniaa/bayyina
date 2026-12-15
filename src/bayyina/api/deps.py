"""Request dependencies."""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, Header, Request

from bayyina.common.errors import AuthenticationFailure
from bayyina.config.settings import Settings
from bayyina.services import Services


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:  # pragma: no cover - startup ordering guard
        raise RuntimeError("application services are not initialised")
    return services


def get_settings(request: Request) -> Settings:
    return get_services(request).settings


ServicesDep = Annotated[Services, Depends(get_services)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Static API key check.

    The deployment is single-tenant, so there are no users to manage. A shared key
    still keeps the API closed when it is exposed beyond localhost.
    """
    settings = get_services(request).settings
    expected = settings.api.api_key
    if expected is None:
        return
    if x_api_key is None or not hmac.compare_digest(x_api_key, expected.get_secret_value()):
        raise AuthenticationFailure("a valid X-API-Key header is required")
