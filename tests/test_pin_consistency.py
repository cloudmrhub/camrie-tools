"""KomaInterface.jl pin consistency (camrie-v2 task 1.12, R18.12).

The Installer default, both CAMRIE-app Dockerfiles and the local Julia project Manifest must pin KomaInterface.jl to
the same exact commit (DESIGN_V2.md section 10). A branch or tag name is not an exact pin.

Locations:
- Installer default: ``DEFAULT_BRANCH`` in ``src/camrie_tools/_julia.py`` (read from source, not imported).
- Dockerfiles: ``CAMRIE_APP_DIR`` or the sibling directory ``CAMRIE-app-1``; skipped with a reason if absent.
- Manifest: ``$CAMRIE_JULIA_PROJECT/Manifest.toml`` or ``~/.camrie/julia/Manifest.toml``; skipped if absent.
"""

from __future__ import annotations

import ast
import os
import re
import tomllib
from pathlib import Path

import pytest

EXPECTED_PIN = "af1084802c5a4afab3cae14ee8e15f23b6b9a3a6"
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")

REPO_ROOT = Path(__file__).resolve().parents[1]
JULIA_PY = REPO_ROOT / "src" / "camrie_tools" / "_julia.py"
DOCKERFILES = ("DockerfileFargate", "DockerfileGpu")
# `camrie-install-julia ... --branch <rev>` on one logical line (backslash continuations joined first).
DOCKER_BRANCH = re.compile(r"camrie-install-julia\b[^\n]*?--branch[ =](\S+)")


def _app_dir() -> Path:
    env = os.environ.get("CAMRIE_APP_DIR")
    return Path(env) if env else REPO_ROOT.parent / "CAMRIE-app-1"


def _manifest_path() -> Path:
    env = os.environ.get("CAMRIE_JULIA_PROJECT")
    project = Path(env) if env else Path.home() / ".camrie" / "julia"
    return project / "Manifest.toml"


def _assert_exact_pin(value: str, where: str) -> None:
    assert FULL_COMMIT.fullmatch(value), (
        f"{where}: KomaInterface pin {value!r} is not a full 40-hex commit (branch or tag names are not exact pins)"
    )
    assert value == EXPECTED_PIN, f"{where}: KomaInterface pin {value!r} != expected {EXPECTED_PIN!r}"


def test_expected_pin_is_full_commit() -> None:
    assert FULL_COMMIT.fullmatch(EXPECTED_PIN)


def test_installer_default_pin() -> None:
    tree = ast.parse(JULIA_PY.read_text(encoding="utf-8"), filename=str(JULIA_PY))
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "DEFAULT_BRANCH" for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]
    assert len(values) == 1, f"{JULIA_PY}: expected one string assignment of DEFAULT_BRANCH, found {values!r}"
    _assert_exact_pin(values[0], f"{JULIA_PY} DEFAULT_BRANCH")


@pytest.mark.parametrize("name", DOCKERFILES)
def test_dockerfile_pin(name: str) -> None:
    app = _app_dir()
    path = app / "calculation" / "src" / name
    if not path.is_file():
        pytest.skip(f"CAMRIE-app not available: {path} not found (set CAMRIE_APP_DIR to the CAMRIE-app checkout)")
    text = path.read_text(encoding="utf-8").replace("\\\r\n", " ").replace("\\\n", " ")
    assert 'camrie-install-julia' in text
    assert '--branch' not in text
    refs = set(re.findall(r'^ARG CAMRIE_TOOLS_REF=(\S+)', text, re.M))
    assert len(refs) == 1 and re.fullmatch(r'[0-9a-f]{40}|v\d+\.\d+\.\d+', refs.pop()), 'one exact commit or release tag'
    assert "camrie_tools.__version__ == '2.0.0'" in text
    # The pinned v2 package owns its backend pin; the consumer cannot override it.
    test_installer_default_pin()



def test_manifest_pin() -> None:
    path = _manifest_path()
    if not path.is_file():
        pytest.skip(f"Julia project Manifest not found: {path} (set CAMRIE_JULIA_PROJECT to the project directory)")
    with path.open("rb") as fh:
        manifest = tomllib.load(fh)
    entries = manifest.get("deps", {}).get("KomaInterface")
    assert entries, f"{path}: no [[deps.KomaInterface]] entry"
    assert len(entries) == 1, f"{path}: expected one [[deps.KomaInterface]] entry, found {len(entries)}"
    rev = entries[0].get("repo-rev")
    assert rev is not None, f"{path}: [[deps.KomaInterface]] has no repo-rev (not pinned to a commit)"
    _assert_exact_pin(rev, f"{path} [[deps.KomaInterface]] repo-rev")
