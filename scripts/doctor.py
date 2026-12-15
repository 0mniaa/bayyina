"""First-run check: one command that says what is missing and how to fix it.

    python scripts/doctor.py

Every check is read-only. Nothing is installed, downloaded or started. Exit code is 1 when a
required check fails, 0 when the install can run, so it can gate a setup script.

Why this exists: the first real install died on a module-scope import of a package the project
declared nowhere, and then on a missing vector store. Both were findable in one pass.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

OK = "ok"
WARN = "warn"
FAIL = "fail"

MARK = {OK: "  ok  ", WARN: " warn ", FAIL: " FAIL "}


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str, fix: str = "") -> None:
        self.checks.append(Check(name=name, status=status, detail=detail, fix=fix))

    @property
    def failures(self) -> list[Check]:
        return [check for check in self.checks if check.status == FAIL]

    @property
    def warnings(self) -> list[Check]:
        return [check for check in self.checks if check.status == WARN]


def _run(command: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)
    return completed.returncode, (completed.stdout + completed.stderr).strip()


def _declared_requirements() -> tuple[list[str], dict[str, list[str]]]:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core = list(project["dependencies"])
    extras = {name: list(items) for name, items in project.get("optional-dependencies", {}).items()}
    return core, extras


def _distribution_name(requirement: str) -> str:
    bare = requirement.split("@")[0].split("[")[0]
    for separator in ("==", ">=", "<=", "~=", "!=", ">", "<", ";"):
        bare = bare.split(separator)[0]
    return bare.strip()


def check_python(report: Report) -> None:
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info[:2] == (3, 12):
        report.add("python", OK, version)
    else:
        report.add(
            "python",
            FAIL,
            f"{version} - this project targets 3.12",
            "install Python 3.12 and create the venv with it: py -3.12 -m venv .venv",
        )


def check_venv(report: Report) -> None:
    if sys.prefix != sys.base_prefix:
        report.add("virtualenv", OK, sys.prefix)
    else:
        report.add(
            "virtualenv",
            WARN,
            "running outside a virtualenv",
            "create and activate one: python -m venv .venv  (Windows: .venv\\Scripts\\activate)",
        )


def check_dependencies(report: Report) -> None:
    core, extras = _declared_requirements()
    missing: list[str] = []
    for requirement in core:
        name = _distribution_name(requirement)
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        report.add(
            "dependencies",
            FAIL,
            f"{len(missing)} of {len(core)} declared dependencies are not installed: "
            + ", ".join(missing),
            "pip install -r requirements.windows.txt  (or: pip install -e .)",
        )
    else:
        report.add("dependencies", OK, f"all {len(core)} declared dependencies installed")

    # optional extras: absence is fine, but say what it costs
    for extra, requirements in sorted(extras.items()):
        absent = []
        for requirement in requirements:
            if requirement.split("@")[0].strip().startswith("en-"):
                # a spaCy model wheel: check the installed distribution name
                continue
            name = _distribution_name(requirement)
            try:
                importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                absent.append(name)
        if absent:
            report.add(
                f"extra:{extra}",
                WARN,
                f"not installed ({', '.join(absent)})",
                f"pip install -e \".[{extra}]\" - only needed for that feature",
            )
        else:
            report.add(f"extra:{extra}", OK, "installed")


def check_binary(report: Report, name: str, commands: list[str], fix: str, required: bool) -> str:
    for command in commands:
        if shutil.which(command):
            code, output = _run([command, "--version"])
            first = output.splitlines()[0] if output else command
            report.add(name, OK, first[:120])
            return command
    report.add(name, FAIL if required else WARN, "not found on PATH", fix)
    return ""


def check_tesseract(report: Report, settings: object | None) -> None:
    command = check_binary(
        report,
        "tesseract",
        ["tesseract"],
        "Windows: https://github.com/UB-Mannheim/tesseract/wiki (tick Arabic and English) | "
        "Debian: apt install tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng",
        required=True,
    )
    if not command:
        return

    # The app passes --tessdata-dir when the configured directory exists (ingestion/ocr.py),
    # so that directory decides what the app can read, not the system-wide language list.
    if settings is not None:
        raw = settings.ocr.languages
        wanted = [part for part in str(raw).replace(",", "+").split("+") if part] or ["ara", "eng"]
    else:
        wanted = ["ara", "eng"]

    configured_dir = settings.tessdata_path if settings is not None else None
    if configured_dir is not None and configured_dir.is_dir():
        available = sorted(path.stem for path in configured_dir.glob("*.traineddata"))
        source = str(configured_dir)
    else:
        code, output = _run([command, "--list-langs"])
        available = [line.strip() for line in output.splitlines()[1:] if line.strip()]
        source = "system tessdata"

    missing = [language for language in wanted if language not in available]
    if missing:
        report.add(
            "tesseract languages",
            FAIL,
            f"missing: {', '.join(missing)} (have: {', '.join(available) or 'none'} in {source})",
            "python scripts/fetch_models.py downloads tessdata, or install the traineddata "
            "for those languages, or set BAYYYINA_OCR__LANGUAGES",
        )
    else:
        report.add("tesseract languages", OK, f"{', '.join(wanted)} available in {source}")


def check_qdrant(report: Report, url: str) -> None:
    try:
        with urllib.request.urlopen(f"{url}/collections", timeout=5) as response:
            payload = response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:
        report.add(
            "qdrant",
            FAIL,
            f"not reachable at {url}: {exc}",
            "docker run -d -p 6333:6333 -v bayyina_qdrant:/qdrant/storage qdrant/qdrant:v1.20.3",
        )
        return
    report.add("qdrant", OK, f"reachable at {url} ({len(payload)} bytes of collections)")


def check_models(report: Report, settings: object) -> None:
    embeddings = getattr(settings, "embeddings")
    reranker = getattr(settings, "reranker")
    if embeddings.backend == "onnx":
        path = settings.embedding_model_path
        if path.exists():
            report.add("embedding model", OK, f"{path} ({path.stat().st_size // (1024 * 1024)} MB)")
        else:
            report.add(
                "embedding model",
                FAIL,
                f"missing: {path}",
                "python scripts/fetch_models.py  (~850 MB, once)",
            )
    else:
        report.add(
            "embedding model",
            OK,
            f"backend=hf, model_id={embeddings.model_id} (weights come from the HF cache)",
        )

    if not settings.retrieval.rerank_enabled:
        report.add("reranker", OK, "disabled (retrieval.rerank_enabled=false)")
    elif reranker.backend == "onnx":
        path = settings.reranker_model_path
        if path.exists():
            report.add("reranker", OK, f"{path} ({path.stat().st_size // (1024 * 1024)} MB)")
        else:
            report.add(
                "reranker", FAIL, f"missing: {path}", "python scripts/fetch_models.py"
            )
    else:
        report.add("reranker", OK, f"backend=hf, model_id={reranker.model_id}")

    tessdata = settings.tessdata_path
    if tessdata.is_dir():
        languages = sorted(path.stem for path in tessdata.glob("*.traineddata"))
        report.add("tessdata", OK, f"{tessdata}: {', '.join(languages) or 'empty'}")
    else:
        report.add(
            "tessdata",
            WARN,
            f"no directory at {tessdata} (tesseract will use its own language files)",
        )


def _valid_env_keys(model: type, prefix: str) -> set[str]:
    """Every environment key the settings tree actually reads, at any nesting depth."""
    from pydantic import BaseModel

    keys: set[str] = set()
    for name, info in model.model_fields.items():
        key = f"{prefix}{name.upper()}"
        keys.add(key)
        annotation = info.annotation
        candidates = [annotation, *getattr(annotation, "__args__", ())]
        for candidate in candidates:
            if isinstance(candidate, type) and issubclass(candidate, BaseModel):
                keys |= _valid_env_keys(candidate, f"{key}__")
    return keys


def check_env_file(report: Report, settings_class: object, path: Path | None = None) -> None:
    path = path or REPO_ROOT / ".env"
    if not path.exists():
        report.add(
            "env file",
            WARN,
            "no .env in the repo root - defaults are used, the Groq key will be empty",
            "copy .env.example to .env and fill BAYYYINA_LLM__GROQ_API_KEY",
        )
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        report.add("env file", FAIL, f"{path} is not readable: {exc}", "fix the file permissions")
        return

    prefix = settings_class.model_config.get("env_prefix", "")
    valid = _valid_env_keys(settings_class, prefix)
    unknown: list[str] = []
    keys: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key = stripped.split("=", 1)[0].strip()
        keys.append(key)
        if not key.startswith(prefix):
            unknown.append(f"{key} (prefix should be {prefix})")
        elif key not in valid:
            unknown.append(f"{key} (no such setting)")
    if unknown:
        report.add(
            "env file",
            FAIL,
            "these keys match no setting, so they would be silently ignored: " + "; ".join(unknown),
            "correct the key names in .env (see .env.example); nothing reads a misspelled key",
        )
    else:
        report.add("env file", OK, f"{len(keys)} keys, all map to a setting")


def check_llm(report: Report, settings: object) -> None:
    llm = settings.llm
    provider = llm.provider
    if provider == "stub":
        report.add(
            "llm",
            WARN,
            "provider=stub: answers are canned, not model output",
            "set BAYYYINA_LLM__PROVIDER=groq and BAYYYINA_LLM__GROQ_API_KEY=...",
        )
    elif provider == "groq":
        if getattr(llm, "groq_api_key", ""):
            report.add("llm", OK, "provider=groq, key present")
        else:
            report.add(
                "llm",
                FAIL,
                "provider=groq but no key",
                "set BAYYYINA_LLM__GROQ_API_KEY in .env",
            )
    else:
        report.add("llm", WARN, f"unknown provider {provider!r}")


def check_imports(report: Report) -> None:
    """Import the app the way uvicorn does, in this process, and report the first failure."""
    try:
        import bayyina.main  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - the message is the result
        report.add(
            "app import",
            FAIL,
            f"{type(exc).__name__}: {exc}",
            "this is the failure uvicorn would hit; fix it before starting the server",
        )
    else:
        report.add("app import", OK, "bayyina.main imports")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check that this install can run.")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    arguments = parser.parse_args()

    report = Report()
    check_python(report)
    check_venv(report)

    try:
        from bayyina.config.settings import Settings

        settings = Settings()
    except Exception as exc:  # noqa: BLE001 - a broken config is itself the finding
        report.add(
            "settings",
            FAIL,
            f"{type(exc).__name__}: {exc}",
            "fix the configuration before anything else",
        )
        settings = None

    check_dependencies(report)
    if settings is not None:
        check_env_file(report, Settings)
    check_tesseract(report, settings)
    check_binary(
        report,
        "ghostscript",
        ["gs", "gswin64c", "gswin32c"],
        "Windows: https://ghostscript.com/releases/gsdnld.html | Debian: apt install ghostscript",
        required=False,
    )
    check_binary(
        report,
        "qpdf",
        ["qpdf"],
        "Windows: https://qpdf.readthedocs.io/en/stable/installation.html | Debian: apt install qpdf",
        required=False,
    )
    if settings is not None:
        check_qdrant(report, settings.vectorstore.url)
        check_models(report, settings)
        check_llm(report, settings)
    check_imports(report)

    if arguments.json:
        import json

        print(
            json.dumps(
                {
                    "checks": [check.__dict__ for check in report.checks],
                    "failures": len(report.failures),
                    "warnings": len(report.warnings),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"Bayyina doctor - {REPO_ROOT}")
        print()
        for check in report.checks:
            print(f"[{MARK[check.status]}] {check.name}: {check.detail}")
            if check.fix and check.status in (FAIL, WARN):
                print(f"          fix: {check.fix}")
        print()
        if report.failures:
            print(f"{len(report.failures)} check(s) failed. Fix them before relying on the affected part.")
        elif report.warnings:
            print(f"{len(report.warnings)} warning(s). The app should run; read them.")
        else:
            print("Everything checks out. Start it with: uvicorn bayyina.main:app --port 8000")

    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
