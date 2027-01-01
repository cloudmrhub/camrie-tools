"""margin_mm 'auto' (the default): half a slice thickness of tissue on each side of the slice."""
import pytest

from camrie_tools import configuration, isochromats
from camrie_tools.configuration import IsochromatsConfig
from camrie_tools.pipeline import _resolve_margin


def test_auto_is_half_a_slice_thickness_along_the_slice_only():
    assert isochromats.resolve_margin_mm("auto", 5.0) == (0.0, 0.0, 2.5)


@pytest.mark.parametrize("given", [(0, 0, 0), (1.0, 2.0, 2.75)])
def test_a_given_margin_is_kept(given):
    assert isochromats.resolve_margin_mm(given, 5.0) == tuple(float(v) for v in given)


@pytest.mark.parametrize("given", [{}, {"margin_mm": None}, {"margin_mm": "auto"}, {"margin_mm": " AUTO "}])
def test_absent_null_and_auto_are_the_default(given, files):
    assert _configured(given, files).isochromats.margin_mm == "auto"


def test_a_given_zero_is_not_the_default(files):
    assert _configured({"margin_mm": [0, 0, 0]}, files).isochromats.margin_mm == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad", ["half", [0, 0], [0, 0, -1], 2.5])
def test_other_values_are_refused(bad, files):
    with pytest.raises(configuration.ConfigurationError, match="isochromats.margin_mm"):
        _configured({"margin_mm": bad}, files)


def test_the_resolved_configuration_states_millimetres(files):
    from types import SimpleNamespace
    resolved = _resolve_margin(_configured({}, files), SimpleNamespace(slice_thickness_mm=3.0))
    assert isinstance(resolved.isochromats, IsochromatsConfig)
    assert resolved.isochromats.margin_mm == (0.0, 0.0, 1.5)


def test_the_default_survives_the_saved_file(files, tmp_path):
    rc = _configured({}, files)
    assert configuration.resolve(configuration.load_yaml(configuration.save_yaml(rc, tmp_path / "rc.yaml")), "yaml") == rc


def _configured(iso, files):
    raw = {"body_model": {name: files[name] for name in ("rho", "t1", "t2")}, "acquisition": {"sequence": files["seq"]},
           "isochromats": {"seed": 1, **iso}, "output": {"dir": files["out"]}}
    return configuration.resolve(raw, "yaml")
