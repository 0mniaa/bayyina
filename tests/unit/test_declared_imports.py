"""Guard: nothing the app imports at module scope may be undeclared.

The defect this exists for: `security/pii.py` imported `presidio_analyzer` at module
scope while presidio was declared nowhere, so a clean install died with
ModuleNotFoundError before the app could bind. The build box happened to have
presidio installed ad hoc, which is exactly why nobody noticed.

Two independent checks:

1. static: every third-party import at module scope in `src/bayyina` maps to a
   distribution declared in pyproject (core or an optional extra);
2. dynamic: with the optional extras blocked, every module under `bayyina` still
   imports, and the PII entry point fails with ConfigurationError and an install
   command instead of ModuleNotFoundError.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "bayyina"

# import name -> distribution name, where they differ beyond -/_ normalisation
IMPORT_TO_DISTRIBUTION = {
    "PIL": "pillow",
    "fitz": "pymupdf",
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
    "llama_index": "llama-index-core",
    "presidio_analyzer": "presidio-analyzer",
    "en_core_web_sm": "en-core-web-sm",
}

OPTIONAL_EXTRAS = ("presidio_analyzer", "presidio_anonymizer", "spacy", "en_core_web_sm")


def _normalise(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _declared_distributions() -> set[str]:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    names: set[str] = set()
    requirement_sets = [project["dependencies"], *project.get("optional-dependencies", {}).values()]
    for requirements in requirement_sets:
        for requirement in requirements:
            bare = requirement.split("@")[0].split("[")[0]
            for separator in ("==", ">=", "<=", "~=", "!=", ">", "<", ";"):
                bare = bare.split(separator)[0]
            names.add(_normalise(bare))
    return names


def _module_scope_imports(path: Path) -> list[tuple[str, int]]:
    """Third-party top-level imports executed when the module is imported.

    Walks module scope only: top-level statements plus the bodies of module-level
    try/if blocks (a guarded import still has to be satisfiable or handled). Imports
    inside functions or classes are runtime-optional by construction and are skipped.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, int]] = []

    def walk(statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    found.append((alias.name.split(".")[0], statement.lineno))
            elif isinstance(statement, ast.ImportFrom):
                if statement.level == 0 and statement.module:
                    found.append((statement.module.split(".")[0], statement.lineno))
            elif isinstance(statement, ast.Try):
                walk(statement.body)
                for handler in statement.handlers:
                    walk(handler.body)
            elif isinstance(statement, ast.If):
                walk(statement.body)
                walk(statement.orelse)

    walk(tree.body)
    return found


def test_module_scope_imports_are_declared_dependencies() -> None:
    declared = _declared_distributions()
    stdlib = set(sys.stdlib_module_names)
    undeclared: list[str] = []

    for path in sorted(SRC_ROOT.rglob("*.py")):
        for module, line in _module_scope_imports(path):
            if module in stdlib or module == "bayyina":
                continue
            distribution = _normalise(IMPORT_TO_DISTRIBUTION.get(module, module))
            if distribution not in declared:
                undeclared.append(f"{path.relative_to(REPO_ROOT)}:{line} imports {module}")

    assert not undeclared, (
        "module-scope imports with no declared dependency "
        "(add them to pyproject.toml, core or an optional extra):\n  " + "\n  ".join(undeclared)
    )


def _run_blocked(code: str) -> subprocess.CompletedProcess[str]:
    """Run `code` in a fresh interpreter where the optional extras cannot import."""
    blocker = textwrap.dedent(
        f"""
        import importlib.abc, importlib.machinery, sys

        BLOCKED = {OPTIONAL_EXTRAS!r}

        class BlockOptional(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in BLOCKED:
                    raise ModuleNotFoundError(f"No module named {{fullname!r}} (blocked by test)")
                return None

        sys.meta_path.insert(0, BlockOptional())
        for name in list(sys.modules):
            if name.split(".")[0] in BLOCKED:
                del sys.modules[name]
        """
    )
    return subprocess.run(
        [sys.executable, "-c", blocker + textwrap.dedent(code)],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_every_module_imports_with_optional_extras_absent() -> None:
    result = _run_blocked(
        """
        import importlib, pkgutil
        import bayyina

        failures = []
        for info in pkgutil.walk_packages(bayyina.__path__, prefix="bayyina."):
            try:
                importlib.import_module(info.name)
            except Exception as exc:  # noqa: BLE001 - the message is the point
                failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
        assert not failures, "modules failed to import without the pii extra:\\n  " + "\\n  ".join(failures)
        print("ok")
        """
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_pii_entry_point_without_presidio_raises_configuration_error() -> None:
    result = _run_blocked(
        """
        from bayyina.common.errors import ConfigurationError
        from bayyina.security.pii import build_analyzer

        try:
            build_analyzer()
        except ConfigurationError as exc:
            assert "presidio" in exc.message
            assert 'pip install -e ".[pii]"' in exc.message, exc.message
            print("ok:", exc.code)
        else:
            raise AssertionError("build_analyzer() did not raise ConfigurationError")
        """
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok: configuration_error" in result.stdout
