"""Prescription geometry: Affine validation (Property 7) and the Normal_Prescription convention (Property 9).

Tolerances: 0.1 % on column lengths, 1e-3 on the cosine between columns, 1e-6 on the determinant floor (R7.7); 0.1 deg
and 0.1 mm for an Affine given together with a normal and isocenter (R7.8); 1e-6 mm for positions.
"""
from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from camrie_tools import configuration as cfg
from camrie_tools import geometry as geo
from camrie_tools.errors import ConfigurationError

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
finite = dict(allow_nan=False, allow_infinity=False)
spacing = st.floats(0.5, 10.0, **finite)
angle = st.floats(-180.0, 180.0, **finite)


def rotation(ax, ay, az):
    def about(axis, deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
                "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
    return about("z", az) @ about("y", ay) @ about("x", ax)


@st.composite
def valid_affines(draw):
    """(affine, dx, dy, s) with orthogonal columns of the stated lengths, either handedness."""
    dx, dy, s = draw(spacing), draw(spacing), draw(spacing)
    R = rotation(draw(angle), draw(angle), draw(angle))
    if draw(st.booleans()):
        R[:, 2] = -R[:, 2]  # left-handed
    A = np.eye(4)
    A[:3, :3] = R @ np.diag([dx, dy, s])
    A[:3, 3] = draw(st.lists(st.floats(-300, 300, **finite), min_size=3, max_size=3))
    return A, dx, dy, s


# Feature: camrie-v2, Property 7: Affine validation
@SETTINGS
@given(valid_affines())
def test_valid_affines_pass_in_both_handednesses(case):
    A, dx, dy, s = case
    assert geo.affine_problems(A, dx, dy, s) == []


MUTATIONS = {
    "non_finite": (lambda A: A.__setitem__((1, 2), np.nan), "affine[1][2]"),
    "bad_last_row": (lambda A: A.__setitem__((3, 0), 1e-9), "affine row 3"),
    "column_0_long": (lambda A: A.__setitem__((slice(0, 3), 0), A[:3, 0] * 1.01), "column 0"),
    "column_1_short": (lambda A: A.__setitem__((slice(0, 3), 1), A[:3, 1] * 0.99), "column 1"),
    "column_2_long": (lambda A: A.__setitem__((slice(0, 3), 2), A[:3, 2] * 1.01), "column 2"),
    "shear": (lambda A: A.__setitem__((slice(0, 3), 1), A[:3, 1] + 0.01 * np.linalg.norm(A[:3, 1])
                                      * A[:3, 0] / np.linalg.norm(A[:3, 0])), "columns 0 and 1"),
}


# Feature: camrie-v2, Property 7: Affine validation
@SETTINGS
@given(case=valid_affines(), names=st.lists(st.sampled_from(sorted(MUTATIONS)), min_size=1, max_size=3, unique=True))
def test_every_failed_check_is_reported_with_its_column_or_entry(case, names):
    A, dx, dy, s = case
    # a shear and a column change interact (the column norm moves), so the check list is evaluated per mutation
    mutated = A.copy()
    for name in names:
        MUTATIONS[name][0](mutated)
    problems = " | ".join(geo.affine_problems(mutated, dx, dy, s))
    if "non_finite" in names:
        assert "affine[1][2]" in problems
        return
    for name in names:
        if name in ("shear", "column_1_short") and ("shear" in names and "column_1_short" in names):
            continue  # the second change can undo the first one's effect on the column length
        assert MUTATIONS[name][1] in problems, (name, problems)


def test_singular_and_wrong_shape_inputs_are_rejected():
    A = np.eye(4)
    A[:3, 2] = A[:3, 0]  # two equal columns: singular and not orthogonal
    problems = " | ".join(geo.affine_problems(A, 1.0, 1.0, 1.0))
    assert "singular" in problems and "columns 0 and 2" in problems
    assert "4x4" in geo.affine_problems(np.eye(3), 1, 1, 1)[0]
    assert geo.affine_problems("abc", 1, 1, 1)


def test_tolerance_edges():
    A = np.diag([2.0, 2.0, 5.0, 1.0])
    A[:3, 0] *= 1.0009  # inside 0.1 %
    assert geo.affine_problems(A, 2.0, 2.0, 5.0) == []
    A[:3, 0] *= 1.0011 / 1.0009  # outside
    assert geo.affine_problems(A, 2.0, 2.0, 5.0)


def test_affine_with_normal_and_isocenter_must_agree():
    nx, ny, n = 8, 6, 3
    A = geo.normal_prescription_affine([0, 0, 1], [1, 2, 3], nx, ny, n, 2.0, 2.0, 5.0)
    assert geo.prescription_consistency_problems(A, [0, 0, 1], [1, 2, 3], nx, ny, n) == []
    wrong_normal = geo.prescription_consistency_problems(A, [0, np.sin(np.radians(0.2)), 1], None, nx, ny, n)
    assert wrong_normal and "deg" in wrong_normal[0]
    assert geo.prescription_consistency_problems(A, [0, 0, -1], None, nx, ny, n)  # anti-parallel fails (signed)
    wrong_center = geo.prescription_consistency_problems(A, None, [1.2, 2, 3], nx, ny, n)
    assert wrong_center and "mm" in wrong_center[0]
    assert geo.prescription_consistency_problems(A, None, [1.05, 2, 3], nx, ny, n) == []


# ═══════════════════════════════════════════════════════════════════════════════
# Property 9
# ═══════════════════════════════════════════════════════════════════════════════

def v1_axes(normal):
    """Verbatim copy of the pre-v2 in-plane axis choice (F4)."""
    z_seq = normal / np.linalg.norm(normal)
    for c in [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])]:
        if abs(np.dot(c, z_seq)) < 0.99:
            x_candidate = c
            break
    x_seq = x_candidate - np.dot(x_candidate, z_seq) * z_seq
    x_seq = x_seq / np.linalg.norm(x_seq)
    y_seq = np.cross(z_seq, x_seq)
    y_seq = y_seq / np.linalg.norm(y_seq)
    return x_seq, y_seq, z_seq


def v1_voxel_position(iso, normal, k, n_slices, i, j, nx, ny, dx, dy, spacing_mm):
    """The pre-v2 lattice: slice center along the normal, voxels at +-(n-1)/2 steps along the F4 axes."""
    x_seq, y_seq, z_seq = v1_axes(normal)
    center = iso + (k - (n_slices - 1) / 2.0) * spacing_mm * z_seq
    return center + (i - (nx - 1) / 2.0) * dx * x_seq + (j - (ny - 1) / 2.0) * dy * y_seq


# Feature: camrie-v2, Property 9: Normal prescription matches the pre-v2 convention
@SETTINGS
@given(normal=st.lists(st.floats(-1, 1, **finite), min_size=3, max_size=3).filter(lambda v: np.linalg.norm(v) > 1e-2),
       iso=st.lists(st.floats(-200, 200, **finite), min_size=3, max_size=3),
       nx=st.integers(1, 64), ny=st.integers(1, 64), n=st.integers(1, 9),
       dx=spacing, dy=spacing, s=spacing, data=st.data())
def test_normal_prescription_matches_the_v1_lattice(normal, iso, nx, ny, n, dx, dy, s, data):
    normal, iso = np.array(normal), np.array(iso)
    A = geo.normal_prescription_affine(normal, iso, nx, ny, n, dx, dy, s)
    assert geo.affine_problems(A, dx, dy, s) == []
    for _ in range(5):
        i, j, k = data.draw(st.integers(0, nx - 1)), data.draw(st.integers(0, ny - 1)), data.draw(st.integers(0, n - 1))
        expected = v1_voxel_position(iso, normal, k, n, i, j, nx, ny, dx, dy, s)
        measured = (A @ np.array([i, j, k, 1.0]))[:3]
        np.testing.assert_allclose(measured, expected, atol=1e-6, rtol=0,
                                   err_msg=f"voxel ({i},{j},{k}): measured vs expected, tolerance 1e-6 mm")


def test_acquisition_geometry_slices_axes_and_transforms():
    g = geo.build_acquisition_geometry(matrix=(6, 8), fov_mm=(16.0, 12.0), slice_thickness_mm=4.0, slice_gap_mm=1.0,
                                       num_slices=3, normal=[0, 1, 0], isocenter=[10.0, 20.0, 30.0])
    assert g.voxel_mm == (2.0, 2.0) and g.slice_spacing_mm == 5.0
    np.testing.assert_allclose(g.slice_center(1), [10.0, 20.0, 30.0], atol=1e-9)
    np.testing.assert_allclose(g.slice_center(2) - g.slice_center(1), 5.0 * g.axes()[2], atol=1e-9)
    np.testing.assert_allclose(g.slice_affine(2)[:3, 3], (g.affine @ [0, 0, 2, 1])[:3], atol=1e-12)
    point = np.array([3.0, -4.0, 1.5])
    np.testing.assert_allclose(g.world_to_acquisition(g.acquisition_to_world(point, 2), 2), point, atol=1e-9)
    np.testing.assert_allclose(g.world_to_acquisition(g.slice_center(0), 0), 0.0, atol=1e-9)


def test_rotated_prescription_affine_preserves_center_and_spacing(files):
    base = geo.normal_prescription_affine([0, 0, 1], [10, 20, 30], 8, 6, 3, 2, 2, 5)
    unchanged = geo.rotated_prescription_affine(
        [0, 0, 1], [10, 20, 30], [0, 0, 0], [0, 0, 0], 8, 6, 3, 2, 2, 5)
    np.testing.assert_allclose(unchanged, base, atol=1e-12)
    rotated = geo.rotated_prescription_affine(
        [0, 0, 1], [10, 20, 30], [1, -2, 3], [15, 20, 35], 8, 6, 3, 2, 2, 5)
    assert geo.affine_problems(rotated, 2, 2, 5) == []
    center_index = np.array([(8 - 1) / 2, (6 - 1) / 2, (3 - 1) / 2, 1])
    np.testing.assert_allclose((rotated @ center_index)[:3], [11, 18, 33], atol=1e-12)

    from camrie_tools import pipeline
    from camrie_tools.sequence import read_sequence_params

    raw = cfg.raw_from_api(
        rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"],
        sequence_file=files["seq"], output_dir=files["out"], seed=1,
        slice_normal=[0, 0, 1], isocenter_mm=[10, 20, 30],
        rotation_deg=[15, 20, 35], translation_mm=[1, -2, 3],
    )
    resolved = cfg.resolve(raw)
    geometry = pipeline._acquisition_geometry(
        resolved, read_sequence_params(files["seq"]), type("Body", (), {"center": lambda self: [0, 0, 0]})())
    np.testing.assert_allclose(geometry.slice_center(0), [11, 18, 33], atol=1e-12)


def test_build_acquisition_geometry_defaults_and_errors():
    g = geo.build_acquisition_geometry(matrix=(4, 4), fov_mm=(8.0, 8.0), slice_thickness_mm=2.0, slice_gap_mm=0.0,
                                       num_slices=1, body_center=[1.0, 2.0, 3.0])
    np.testing.assert_allclose(g.slice_center(0), [1.0, 2.0, 3.0], atol=1e-9)
    np.testing.assert_allclose(g.axes()[2], [0, 0, 1], atol=1e-12)
    with pytest.raises(ConfigurationError):
        geo.build_acquisition_geometry(matrix=(4, 4), fov_mm=(8.0, 8.0), slice_thickness_mm=2.0, slice_gap_mm=0.0,
                                       num_slices=1)
    bad = np.eye(4)
    with pytest.raises(ConfigurationError, match="column 0"):
        geo.build_acquisition_geometry(matrix=(4, 4), fov_mm=(8.0, 8.0), slice_thickness_mm=2.0, slice_gap_mm=0.0,
                                       num_slices=1, affine=bad)


def test_simulation_domain_extents_containment_and_clipping():
    g = geo.build_acquisition_geometry(matrix=(4, 4), fov_mm=(8.0, 8.0), slice_thickness_mm=2.0, slice_gap_mm=0.0,
                                       num_slices=1, body_center=[0, 0, 0])
    d = geo.SimulationDomain.for_slice(g, 0, margin_mm=(1.0, 2.0, 0.5))
    assert d.half_extents == (5.0, 6.0, 1.5) and d.volume == pytest.approx(8 * 5.0 * 6.0 * 1.5)
    inside = d.contains([[5.0, 6.0, 1.5], [-5.0, -6.0, -1.5], [5.0 + 1e-10, 0, 0]])
    assert inside.tolist() == [True, True, True]  # inclusive boundary, 1e-9 mm tolerance
    assert not d.contains([5.0 + 1e-6, 0, 0])
    lo, hi = d.clip([-10, -1, -1], [3, 10, 1])
    assert lo.tolist() == [-5.0, -1.0, -1.0] and hi.tolist() == [3.0, 6.0, 1.0]
    assert d.clip([6, 0, 0], [7, 1, 1]) is None


def test_configuration_hook_rejects_a_bad_affine_and_accepts_a_good_one(files):
    base = dict(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"], sequence_file=files["seq"],
                output_dir=files["out"], isochromat_method="regular", seed=1)
    good = geo.normal_prescription_affine([0, 0, 1], [0, 0, 0], 128, 128, 2, 300 / 128, 300 / 128, 5.0)
    assert cfg.resolve(cfg.raw_from_api(**base, affine=good.tolist()), "api").prescription.affine is not None
    bad = good.copy()
    bad[:3, 0] *= 1.5
    with pytest.raises(ConfigurationError, match="affine column 0"):
        cfg.resolve(cfg.raw_from_api(**base, affine=bad.tolist(), num_slices=2), "api")
    with pytest.raises(ConfigurationError, match="slice_normal"):
        cfg.resolve(cfg.raw_from_api(**base, affine=good.tolist(), num_slices=2, slice_normal=[0, 1, 0]), "api")


# Feature: camrie-v2, Property 11: Matrix order converted exactly once
@SETTINGS
@given(ny=st.integers(1, 40), nx=st.integers(1, 40), n=st.integers(1, 5), fr=st.floats(10, 400, **finite),
       fp=st.floats(10, 400, **finite))
def test_matrix_is_ny_nx_everywhere_in_the_tools(ny, nx, n, fr, fp, tmp_path):
    g = geo.build_acquisition_geometry(matrix=(ny, nx), fov_mm=(fr, fp), slice_thickness_mm=2.0, slice_gap_mm=0.0,
                                       num_slices=n, body_center=[0, 0, 0])
    assert g.matrix == (ny, nx)
    assert g.voxel_mm == (fr / nx, fp / ny)  # readout / Nx, phase / Ny
    path = geo.write_nifti(np.zeros((n, ny, nx), dtype=np.float32), g, tmp_path / "m.nii.gz")
    assert sitk.ReadImage(path).GetSize() == (nx, ny, n)  # ITK size is (Nx, Ny, slices); the array is [N, Ny, Nx]
    assert sitk.ReadImage(path).GetSpacing()[:2] == pytest.approx((fr / nx, fp / ny))
