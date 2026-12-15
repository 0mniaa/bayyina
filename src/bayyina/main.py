"""ASGI entry point: uvicorn bayyina.main:app"""

from __future__ import annotations

from bayyina.api.app import create_app

app = create_app()
