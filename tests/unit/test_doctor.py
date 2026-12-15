"""The doctor script has to be right, or it teaches people to ignore it.

These tests cover the two things it is most likely to get wrong: deciding whether an env key
is real, and mistaking a working configuration for a broken one.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_doctor():
    spec = importlib.util.spec_from_file_location("bayyina_doctor", REPO_ROOT / "scripts" / "doctor.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve __module__ through sys.modules
    spec.loader.exec_module(module)
    return module


doctor = _load_doctor()


def _settings_class():
    from bayyina.config.settings import Settings

    return Settings


def test_valid_env_keys_include_nested_settings() -> None:
    keys = doctor._valid_env_keys(_settings_class(), "BAYYINA_")
    assert "BAYYINA_LLM__GROQ_API_KEY" in keys
    assert "BAYYINA_API__API_KEY" in keys
    assert "BAYYINA_SECURITY__REDACT_PII_IN_PROMPTS" in keys


def test_valid_env_keys_reject_typos() -> None:
    keys = doctor._valid_env_keys(_settings_class(), "BAYYINA_")
    assert "BAYYINA_LLM__GROQ_APIKEY" not in keys
    assert "BAYYINA_NOPE__THING" not in keys


def test_env_file_with_wrong_prefix_and_typo_fails(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "BAYYYINA_LLM__GROQ_API_KEY=three-y\n"
        "BAYYINA_LLM__GROQ_APIKEY=typo\n"
        "BAYYINA_API__API_KEY=fine\n",
        encoding="utf-8",
    )
    report = doctor.Report()
    doctor.check_env_file(report, _settings_class(), env)

    failures = report.failures
    assert len(failures) == 1
    detail = failures[0].detail
    assert "BAYYYINA_LLM__GROQ_API_KEY" in detail  # the prefix drift that shipped once
    assert "BAYYINA_LLM__GROQ_APIKEY" in detail  # a name no setting reads
    assert "BAYYINA_API__API_KEY" not in detail  # the good key is not reported


def test_env_file_with_only_valid_keys_passes(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "BAYYINA_API__API_KEY=fine\n"
        "BAYYINA_LLM__PROVIDER=stub\n",
        encoding="utf-8",
    )
    report = doctor.Report()
    doctor.check_env_file(report, _settings_class(), env)

    assert not report.failures
    assert any(check.status == doctor.OK for check in report.checks)


def test_missing_env_file_is_a_warning_not_a_failure(tmp_path: Path) -> None:
    report = doctor.Report()
    doctor.check_env_file(report, _settings_class(), tmp_path / "absent.env")
    assert not report.failures
    assert any(check.status == doctor.WARN for check in report.checks)


def test_the_shipped_env_example_only_uses_real_keys(tmp_path: Path) -> None:
    report = doctor.Report()
    doctor.check_env_file(report, _settings_class(), REPO_ROOT / ".env.example")
    assert not report.failures, [check.detail for check in report.failures]


@pytest.mark.parametrize(
    ("requirement", "expected"),
    [
        ("fastapi==0.168.1", "fastapi"),
        ("uvicorn[standard]", "uvicorn"),
        ("presidio-analyzer==2.2.366", "presidio-analyzer"),
        ("spacy>=3.8,<4", "spacy"),
        ("en-core-web-sm @ https://example.invalid/model.whl", "en-core-web-sm"),
    ],
)
def test_distribution_name_parsing(requirement: str, expected: str) -> None:
    assert doctor._distribution_name(requirement) == expected
