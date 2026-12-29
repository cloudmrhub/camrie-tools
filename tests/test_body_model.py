"""Body model: tissue evaluation (Property 21), tissue rules, delta-w absent, unit conversion (Property 24)."""
from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.ndimage import map_coordinates

from camrie_tools import body_model as bm
from camrie_tools import configuration as cfg
from camrie_tools.errors import ConfigurationError, SimulationError
from test_geometry_prescription import rotation

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
finite = dict(allow_nan=False, allow_infinity=False)


def make_map(name, data, affine, unit):
    return bm.TissueMap(name, np.asarray(data, dtype=np.float64), np.asarray(affine, dtype=np.float64), unit)


@st.composite
def tissue_maps(draw, name="rho", unit="fraction"):
    shape = draw(st.tuples(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5)))  # (k, j, i)
    data = np.array(draw(st.lists(st.floats(-3, 3, **finite), min_size=int(np.prod(shape)),
                                  max_size=int(np.prod(shape))))).reshape(shape)
    spacing = np.array(draw(st.lists(st.floats(0.5, 4.0, **finite), min_size=3, max_size=3)))
    R = rotation(*(draw(st.floats(-180, 180, **finite)) for _ in range(3)))
    affine = np.eye(4)
    affine[:3, :3] = R @ np.diag(spacing)
    affine[:3, 3] = draw(st.lists(st.floats(-10, 10, **finite), min_size=3, max_size=3))
    return make_map(name, data, affine, unit)


def reference_evaluate(m: bm.TissueMap, points, factor=1.0):
    """Independent evaluation: scipy trilinear in index space with edge clamping, zero outside the extent."""
    index = (np.linalg.inv(m.affine_lps) @ np.c_[points, np.ones(len(points))].T).T[:, :3]  # (i, j, k)
    shape_ijk = np.array(m.data.shape[::-1])
    inside = np.all((index >= -0.5) & (index <= shape_ijk - 0.5), axis=1)
    kji = np.clip(index, 0, shape_ijk - 1)[:, ::-1].T
    values = map_coordinates(m.data, kji, order=1, mode="nearest")
    return np.where(inside, values * factor, 0.0)


# Feature: camrie-v2, Property 21: Tissue evaluated at the isochromat's own position
@SETTINGS
@given(m=tissue_maps(), data=st.data())
def test_evaluation_is_trilinear_at_the_points_own_position(m, data):
    # points inside, on the extent boundary and outside, plus exact voxel centers
    corners = np.array([(0.0, 0.0, 0.0), tuple(np.array(m.data.shape[::-1]) - 1.0)])
    index = np.array([data.draw(st.lists(st.floats(-2.0, 7.0, **finite), min_size=3, max_size=3)) for _ in range(8)])
    index = np.vstack([index, corners, [[-0.5, -0.5, -0.5]], np.array(m.data.shape[::-1])[None] - 0.5])
    points = (m.affine_lps @ np.c_[index, np.ones(len(index))].T).T[:, :3]
    factor = data.draw(st.sampled_from([1.0, 0.01, 1e-3]))
    np.testing.assert_allclose(m.evaluate(points, factor), reference_evaluate(m, points, factor),
                               atol=1e-9, rtol=1e-9)
    # a native voxel center returns the stored value exactly (R13.7)
    k, j, i = (data.draw(st.integers(0, n - 1)) for n in m.data.shape)
    center = (m.affine_lps @ np.array([i, j, k, 1.0]))[:3]
    assert m.evaluate(center[None], 1.0)[0] == pytest.approx(m.data[k, j, i], abs=1e-12, rel=1e-12)


@SETTINGS
@given(rho=tissue_maps("rho"), t1=tissue_maps("t1", "s"), t2=tissue_maps("t2", "s"), dw=tissue_maps("delta_w", "rad/s"),
       data=st.data())
def test_each_map_is_evaluated_through_its_own_affine(rho, t1, t2, dw, data):
    model = bm.BodyModel(rho, t1, t2, dw, b0=3.0)
    index = np.array([data.draw(st.lists(st.floats(-1.0, 5.0, **finite), min_size=3, max_size=3)) for _ in range(6)])
    points = (rho.affine_lps @ np.c_[index, np.ones(len(index))].T).T[:, :3]
    values = model.evaluate(points)
    np.testing.assert_allclose(values["rho"], np.maximum(reference_evaluate(rho, points), 0.0), atol=1e-9)
    np.testing.assert_allclose(values["t1"], reference_evaluate(t1, points), atol=1e-9)
    np.testing.assert_allclose(values["t2"], reference_evaluate(t2, points), atol=1e-9)
    np.testing.assert_allclose(values["dw"], reference_evaluate(dw, points), atol=1e-9)


def unit_map(values, name="rho", unit="fraction", spacing=1.0):
    return make_map(name, np.array(values, dtype=float).reshape(1, 1, -1), np.diag([spacing, spacing, spacing, 1.0]),
                    unit)


def model_from(rho, t1=(1.0, 1.0, 1.0), t2=(0.1, 0.1, 0.1), dw=None):
    return bm.BodyModel(unit_map(rho), unit_map(t1, "t1", "s"), unit_map(t2, "t2", "s"),
                        unit_map(dw, "delta_w", "rad/s") if dw is not None else None)


def at(i):
    return np.array([[float(i), 0.0, 0.0]])


# ═══════════════════════════════════════════════════════════════════════════════
# Tissue rules (one test per rule; each fails if the rule is violated)
# ═══════════════════════════════════════════════════════════════════════════════

def test_rule_outside_the_extent_everything_is_zero_and_the_isochromat_is_dropped():
    model = model_from((1.0, 1.0, 1.0), dw=(5.0, 5.0, 5.0))
    for i in (-0.5 - 1e-6, 2.5 + 1e-6, 10.0):
        v = model.evaluate(at(i))
        assert [v[n][0] for n in ("rho", "t1", "t2", "dw")] == [0.0, 0.0, 0.0, 0.0]
        assert not model.kept(v)[0]
    for i in (-0.5, 2.5):  # the extent reaches half a voxel beyond the outermost centers; edge value there
        v = model.evaluate(at(i))
        assert v["rho"][0] == 1.0 and model.kept(v)[0]


def test_rule_partial_volume_keeps_an_isochromat_with_its_own_positive_rho():
    model = model_from((0.0, 1.0, 1.0))
    v = model.evaluate(at(0.25))  # between a zero voxel and a unit voxel: 0.25 > 0, kept, not masked by the voxel
    assert v["rho"][0] == pytest.approx(0.25) and model.kept(v)[0]
    assert not model.kept(model.evaluate(at(0.0)))[0]  # the zero voxel center itself is dropped


def test_rule_negative_rho_is_clipped_to_zero_and_dropped_but_t1_t2_are_not_clipped():
    model = model_from((-0.5, 1.0, 1.0), t2=(-0.1, -0.1, -0.1))
    v = model.evaluate(at(0.0))
    assert v["rho"][0] == 0.0 and v["t2"][0] == pytest.approx(-0.1) and not model.kept(v)[0]  # dropped: no error
    with pytest.raises(SimulationError, match="t2"):
        model.kept(model.evaluate(at(1.0)))  # kept with T2 <= 0: an error naming the map


def test_rule_non_finite_values_among_kept_isochromats_name_the_map():
    model = model_from((1.0, 1.0, 1.0), t1=(1.0, np.nan, 1.0))
    with pytest.raises(SimulationError, match="t1"):
        model.kept(model.evaluate(at(1.0)))


def test_without_a_delta_w_map_every_isochromat_has_exactly_zero():
    model = model_from((1.0, 2.0, 3.0))
    pts = np.array([[float(i) / 3.0, 0.0, 0.0] for i in range(-3, 12)])
    assert np.array_equal(model.evaluate(pts)["dw"], np.zeros(len(pts)))


def test_a_missing_or_unreadable_map_is_named(tmp_path):
    good = tmp_path / "ok.nii.gz"
    sitk.WriteImage(sitk.Image(3, 3, 3, sitk.sitkFloat32), str(good))
    with pytest.raises(ConfigurationError, match="body_model.t2: required"):
        bm.BodyModel.from_files(str(good), str(good), None)
    with pytest.raises(ConfigurationError, match="body_model.t1: cannot read"):
        bm.BodyModel.from_files(str(good), str(tmp_path / "nope.nii.gz"), str(good))


def test_meter_unit_headers_are_read_as_millimetres(tmp_path):
    image = sitk.Image(4, 4, 4, sitk.sitkFloat32)
    image.SetSpacing((0.002, 0.002, 0.002))
    image.SetOrigin((0.01, 0.0, 0.0))
    path = tmp_path / "m.nii.gz"
    sitk.WriteImage(image, str(path))
    loaded = bm.load_tissue_map(str(path), "rho", "fraction")
    np.testing.assert_allclose(np.linalg.norm(loaded.affine_lps[:3, :3], axis=0), [2.0, 2.0, 2.0], rtol=1e-6)


def test_the_loaded_map_is_lps_and_the_center_uses_the_rho_voxel_center(tmp_path):
    arr = np.zeros((3, 4, 5), dtype=np.float32)
    arr[0, 0, 4] = 1.0
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((2.0, 3.0, 4.0))
    image.SetOrigin((10.0, 20.0, 30.0))
    path = tmp_path / "r.nii.gz"
    sitk.WriteImage(image, str(path))
    model = bm.BodyModel.from_files(str(path), str(path), str(path), units={"rho": "fraction"})
    np.testing.assert_allclose(model.center(), [10 + 2.0 * 2.0, 20 + 3.0 * 1.5, 30 + 4.0 * 1.0], atol=1e-4)
    v = model.evaluate(np.array([[18.0, 20.0, 30.0]]))  # voxel (4, 0, 0) center
    assert v["rho"][0] == pytest.approx(1.0, abs=1e-6)


# ═══════════════════════════════════════════════════════════════════════════════
# Property 24
# ═══════════════════════════════════════════════════════════════════════════════

# Feature: camrie-v2, Property 24: Unit conversion
@SETTINGS
@given(value=st.floats(-1e3, 1e3, **finite), b0=st.floats(0.1, 12.0, **finite))
def test_units_convert_to_the_internal_units_and_agree_with_each_other(value, b0):
    assert bm.unit_factor("rho", "percent") * value == pytest.approx(value / 100)
    assert bm.unit_factor("rho", "fraction") * value == value
    for name in ("t1", "t2"):
        assert bm.unit_factor(name, "ms") * value == pytest.approx(value * 1e-3)
        assert bm.unit_factor(name, "s") * value == value
    assert bm.unit_factor("delta_w", "rad/s", b0) * value == value
    assert bm.unit_factor("delta_w", "Hz", b0) * value == pytest.approx(value * 2 * np.pi)
    assert bm.unit_factor("delta_w", "ppm", b0) * value == pytest.approx(
        value * 2 * np.pi * 42.577478e6 * b0 * 1e-6)
    # the same physical quantity in two units gives the same internal value
    assert bm.unit_factor("rho", "percent") * (value * 100) == pytest.approx(bm.unit_factor("rho", "fraction") * value)
    assert bm.unit_factor("t2", "ms") * (value * 1e3) == pytest.approx(bm.unit_factor("t2", "s") * value)
    assert bm.unit_factor("delta_w", "Hz", b0) * (value / (2 * np.pi)) == pytest.approx(value)


@SETTINGS
@given(value=st.floats(0.01, 100.0, **finite), b0=st.floats(0.1, 12.0, **finite))
def test_a_body_model_applies_the_declared_units_at_evaluation(value, b0):
    rho = make_map("rho", [[[value]]], np.eye(4), "percent")
    t1 = make_map("t1", [[[value]]], np.eye(4), "ms")
    t2 = make_map("t2", [[[value]]], np.eye(4), "s")
    dw = make_map("delta_w", [[[value]]], np.eye(4), "ppm")
    v = bm.BodyModel(rho, t1, t2, dw, b0=b0).evaluate(np.zeros((1, 3)))
    assert v["rho"][0] == pytest.approx(value / 100) and v["t1"][0] == pytest.approx(value * 1e-3)
    assert v["t2"][0] == pytest.approx(value) and v["dw"][0] == pytest.approx(value * 2 * np.pi * 42.577478e6 * b0 * 1e-6)


def test_unsupported_units_and_ppm_without_b0_are_rejected():
    with pytest.raises(ConfigurationError, match="body_model.units.rho"):
        bm.unit_factor("rho", "furlongs")
    with pytest.raises(ConfigurationError, match="body_model.units.delta_w"):
        bm.unit_factor("delta_w", "cycles")
    with pytest.raises(ConfigurationError, match="b0"):
        bm.unit_factor("delta_w", "ppm", None)


def test_the_unit_tables_of_the_configuration_and_the_body_model_are_the_same_object():
    assert cfg.SUPPORTED_UNITS is bm.SUPPORTED_UNITS and cfg.DEFAULT_UNITS is bm.DEFAULT_UNITS
    for name, units in bm.SUPPORTED_UNITS.items():
        for unit in units:
            bm.unit_factor(name, unit, 3.0)
