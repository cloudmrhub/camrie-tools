"""Import-graph and removed-module tests (R4.6, R5.12, R6.4)."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / "camrie_tools"

# Design module map: the camrie_tools modules each core module may import.
ALLOWED_IMPORTS = {
    "errors": set(),
    "cpu": set(),
    "progress": set(),
    "geometry": {"errors"},
    "slice_layout": {"errors"},
    "sequence": {"errors", "slice_layout"},
    "body_model": {"geometry", "errors"},
    "isochromats": {"geometry", "body_model", "configuration", "errors"},
    "simulation": {"geometry", "isochromats", "errors", "cpu", "progress", "mr0_engine"},
    "mr0_engine": {"errors", "progress"},
    "configuration": {"geometry", "sequence", "body_model", "errors"},
    "reconstruction": {"geometry", "errors"},
}


def _camrie_imports(path: Path) -> set[str]:
    """Top-level camrie_tools submodules imported anywhere in the file (relative imports included)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "camrie_tools" and len(parts) > 1:
                    found.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            parts = (node.module or "").split(".")
            if node.level == 0 and parts[0] == "camrie_tools":
                if len(parts) > 1:
                    found.add(parts[1])
                else:
                    found.update(alias.name for alias in node.names)
            elif node.level == 1:
                if node.module:
                    found.add(parts[0])
                else:
                    found.update(alias.name for alias in node.names)
    return found


def _module_files(name: str) -> list[Path]:
    package = PACKAGE_DIR / name
    if package.is_dir():
        return sorted(package.rglob("*.py"))
    return [PACKAGE_DIR / f"{name}.py"]


@pytest.mark.parametrize("name", sorted(n for n in ALLOWED_IMPORTS if all(f.exists() for f in _module_files(n))))
def test_core_module_imports_only_allowed_modules(name):
    imported = set().union(*(_camrie_imports(f) for f in _module_files(name))) - {name}
    extra = imported - ALLOWED_IMPORTS[name]
    assert not extra, f"{name} imports {sorted(extra)}; allowed: {sorted(ALLOWED_IMPORTS[name])}"


def test_no_core_module_imports_pipeline_or_cli():
    offenders = {}
    for name in ALLOWED_IMPORTS:
        for f in _module_files(name):
            if f.exists() and _camrie_imports(f) & {"pipeline", "cli"}:
                offenders[str(f.relative_to(PACKAGE_DIR))] = sorted(_camrie_imports(f) & {"pipeline", "cli"})
    assert not offenders, offenders


def test_removed_v1_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("camrie_tools.MRI_pipeline")


def test_v1_spin_method_name_is_gone():
    from camrie_tools import isochromats, pipeline

    assert not hasattr(isochromats, "normalize_spin_methods")
    assert not hasattr(pipeline, "normalize_spin_methods")
    assert callable(pipeline.normalize_isochromat_methods)
