"""Configuration_Schema tests: Properties 1, 3 and 5 (R6.4, R6.5, R6.13, R9.4, R11.3, R11.13, R16.8, R16.9, R17.11)."""
from __future__ import annotations

import os

import pytest
from config_strategies import valid_kwargs
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from camrie_tools import configuration as cfg
from camrie_tools.errors import ConfigurationError

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
finite = dict(allow_nan=False, allow_infinity=False)


def _case_variant(draw, text):
    flips = draw(st.lists(st.booleans(), min_size=len(text), max_size=len(text)))
    return "".join(c.upper() if f else c for c, f in zip(text, flips))


@st.composite
def legacy_names(draw):
    name = draw(st.sampled_from(sorted(cfg.LEGACY_PARAMETERS)))
    return name, _case_variant(draw, name)


legacy_values = st.one_of(st.none(), st.booleans(), st.integers(), st.floats(**finite), st.text(max_size=8),
                          st.lists(st.integers(), max_size=3))


# Feature: camrie-v2, Property 1: Resolved configuration round trip
@SETTINGS
@given(data=st.data())
def test_resolved_configuration_round_trip(data, files, tmp_path):
    rc = cfg.resolve(cfg.raw_from_api(**data.draw(valid_kwargs(files))), "api")
    path = cfg.save_yaml(rc, tmp_path / "resolved_config.yaml")
    assert cfg.resolve(cfg.load_yaml(path), "yaml") == rc
    assert cfg.ResolvedConfiguration.from_dict(rc.to_dict()) == rc


def test_round_trip_carries_resolved_and_run_record(files, tmp_path):
    raw = cfg.raw_from_api(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"],
                           sequence_file=files["seq"], output_dir=files["out"], seed=7,
                           isochromat_method="regular")
    raw["resolved"] = {"slice_spacing_mm": 5.0, "affine": [[1.0, 0, 0, 0]] * 4}
    raw["run_record"] = {"camrie_version": "2.0.0", "execution_backend": "cpu", "empty_slices": [1]}
    rc = cfg.resolve(raw, "api")
    loaded = cfg.resolve(cfg.load_yaml(cfg.save_yaml(rc, tmp_path / "rc.yaml")), "yaml")
    assert loaded == rc and loaded.run_record["empty_slices"] == [1]


# Feature: camrie-v2, Property 3: Legacy parameters are rejected, never translated
@SETTINGS
@given(data=st.data(), legacy=legacy_names(), value=legacy_values,
       where=st.sampled_from(["api", "top", "section", "parameters"]))
def test_legacy_parameters_are_rejected(data, legacy, value, where, files):
    name, spelled = legacy
    kwargs = data.draw(valid_kwargs(files))
    if where == "api":
        with pytest.raises(ConfigurationError) as info:
            cfg.raw_from_api(**{spelled: value}, **kwargs)
    else:
        raw = cfg.raw_from_api(**kwargs)
        target = {"top": raw, "section": raw.setdefault("acquisition", {}),
                  "parameters": raw.setdefault("isochromats", {}).setdefault("parameters", {})}[where]
        target[spelled] = value
        with pytest.raises(ConfigurationError) as info:
            cfg.resolve(raw, "yaml")
    message = str(info.value)
    assert spelled in message and "removed in CAMRIE v2" in message
    replacement = cfg.LEGACY_PARAMETERS[name]
    assert (replacement in message) if replacement else ("no replacement" in message)
    assert not os.path.exists(files["out"])


# Feature: camrie-v2, Property 5: Method normalization preserves order
@SETTINGS
@given(data=st.data())
def test_method_normalization_preserves_order(data, files):
    names = data.draw(st.lists(st.sampled_from(cfg.SAMPLING_METHODS), min_size=1, max_size=8, unique=True))
    spelled = [data.draw(st.sampled_from(["", " ", "\t"])) + _case_variant(data.draw, name) for name in names]
    assert cfg.normalize_isochromat_methods(spelled) == tuple(names)
    if len(names) == 1:
        assert cfg.normalize_isochromat_methods(spelled[0]) == tuple(names)
    kwargs = data.draw(valid_kwargs(files))
    kwargs.update(isochromat_method=spelled, isochromat_reference="sequence", method_parameters={})
    assert cfg.resolve(cfg.raw_from_api(**kwargs), "api").isochromats.methods == tuple(names)


def test_method_list_errors_are_reported_together():
    with pytest.raises(ConfigurationError) as info:
        cfg.normalize_isochromat_methods(["regular", "Regular", "bogus", "source_voxel_sampling", 3])
    message = str(info.value)
    for fragment in ("duplicate", "bogus", "source_voxel_sampling", "3"):
        assert fragment in message
    with pytest.raises(ConfigurationError):
        cfg.normalize_isochromat_methods([])
    with pytest.raises(ConfigurationError):
        cfg.normalize_isochromat_methods("regular,halton")  # no comma split
