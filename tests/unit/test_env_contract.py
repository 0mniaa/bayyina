"""The environment contract: what the docs tell a user to set must be what the code reads.

A wrong prefix or a renamed field is a silent no-op: the app starts, ignores the value, and
runs on defaults. That is worse than a crash on a first install, so it is a test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bayyina.config.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
PREFIX = Settings.model_config["env_prefix"]
TARGETS = [".env.example", "README.md", "scripts/setup_windows.ps1", "docker/Dockerfile"]
KEY = re.compile(rf"\b{re.escape(PREFIX.upper())}[A-Z0-9_]+\b")


def _documented_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(KEY.findall(path.read_text(encoding="utf-8")))


def _resolve(key: str) -> object:
    parts = key[len(PREFIX) :].lower().split("__")
    value: object = Settings(environment="test")
    for part in parts:
        value = getattr(value, part)
    return value


def test_the_prefix_is_the_one_settings_reads() -> None:
    assert PREFIX == "BAYYINA_", "the prefix in Settings changed; every doc must change with it"


@pytest.mark.parametrize("name", TARGETS)
def test_no_documented_key_uses_a_typo_prefix(name: str) -> None:
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"{name} is not in this checkout")
    text = path.read_text(encoding="utf-8")
    assert "BAYYYINA_" not in text, f"{name} carries a three-Y prefix Settings never reads"


@pytest.mark.parametrize("name", TARGETS)
def test_every_documented_key_maps_to_a_real_setting(name: str) -> None:
    keys = _documented_keys(ROOT / name)
    if not keys:
        pytest.skip(f"no settings documented in {name}")
    unknown = []
    for key in sorted(keys):
        try:
            _resolve(key)
        except AttributeError:
            unknown.append(key)
    assert not unknown, f"{name} documents settings the code does not read: {unknown}"


def test_env_example_covers_the_provider_and_the_key() -> None:
    keys = _documented_keys(ROOT / ".env.example")
    assert f"{PREFIX}LLM__PROVIDER" in keys
    assert f"{PREFIX}LLM__GROQ_API_KEY" in keys, "the Groq key must be documented where users look"
