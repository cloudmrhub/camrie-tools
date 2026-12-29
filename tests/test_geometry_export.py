"""Export, stacking and orientation tests: Properties 6, 10 and 30 and the R19.6 orientation examples.

Positions: absolute tolerance 1e-6 mm for computed coordinates, 1e-3 mm for values read back from NIfTI (R7.11, R8.x).
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from test_geometry_prescription import valid_affines

from camrie_tools import geometry as geo
from camrie_tools.errors import ExportError

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
finite = dict(allow_nan=False, allow_infinity=False)


def geometry_from_affine(case, nx, ny, n):
    A, dx, dy, s = case
    return geo.AcquisitionGeometry((ny, nx), (nx * dx, ny * dy), s * 0.8, s, n, A)


def header(path):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def meta_row(reader, key):
    return np.array([float(v) for v in reader.GetMetaData(key).split()])


# Feature: camrie-v2, Property 6: LPS/RAS and NIfTI round trip
@SETTINGS
@given(case=valid_affines(), nx=st.integers(1, 6), ny=st.integers(1, 6), n=st.integers(1, 4),
       point=st.lists(st.floats(-1e3, 1e3, **finite), min_size=3, max_size=3))
def test_nifti_round_trip_reproduces_the_lps_affine(case, nx, ny, n, point, tmp_path):
    g = geometry_from_affine(case, nx, ny, n)
    volume = np.random.default_rng(0).random((n, ny, nx)).astype(np.float32)
    path = geo.write_nifti(volume, g, tmp_path / "r.nii.gz")
    image = sitk.ReadImage(path)
    A = g.affine
    direction = np.array(image.GetDirection()).reshape(3, 3)
    rebuilt = np.eye(4)
    rebuilt[:3, :3] = direction * np.array(image.GetSpacing())
    rebuilt[:3, 3] = image.GetOrigin()
    np.testing.assert_allclose(rebuilt[:3, :3], A[:3, :3], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(rebuilt[:3, 3], A[:3, 3], atol=1e-3)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), volume)
    # raw header: the sform is RAS, i.e. rows 0 and 1 of the LPS affine negated; qoffset is the RAS origin
    raw = header(path)
    ras = geo.lps_to_ras(A)
    for row, key in enumerate(("srow_x", "srow_y", "srow_z")):
        np.testing.assert_allclose(meta_row(raw, key), ras[row], atol=1e-3, rtol=1e-5)
    np.testing.assert_allclose([float(raw.GetMetaData(k)) for k in ("qoffset_x", "qoffset_y", "qoffset_z")],
                               ras[:3, 3], atol=1e-3)
    # the pure conversion negates exactly x and y and is its own inverse
    p = np.array(point)
    np.testing.assert_array_equal(geo.ras_to_lps(geo.lps_to_ras(p)), p)
    np.testing.assert_array_equal(geo.lps_to_ras(p), [-p[0], -p[1], p[2]])
    np.testing.assert_allclose(geo.lps_to_ras(geo.lps_to_ras(A)), A, atol=0)


def test_qform_and_sform_agree_for_a_right_handed_affine(tmp_path):
    R = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    A = np.eye(4)
    A[:3, :3] = R @ np.diag([2.0, 3.0, 5.0])
    A[:3, 3] = [10.0, -20.0, 30.0]
    g = geo.AcquisitionGeometry((4, 5), (10.0, 12.0), 5.0, 5.0, 2, A)
    raw = header(geo.write_nifti(np.zeros((2, 4, 5), dtype=np.float32), g, tmp_path / "q.nii.gz"))
    b, c, d = (float(raw.GetMetaData(k)) for k in ("quatern_b", "quatern_c", "quatern_d"))
    a = np.sqrt(max(0.0, 1.0 - b * b - c * c - d * d))
    qrot = np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b]])
    sform_rot = geo.lps_to_ras(A)[:3, :3] / np.array([2.0, 3.0, 5.0])
    np.testing.assert_allclose(qrot, sform_rot, atol=1e-5)


# ═══════════════════════════════════════════════════════════════════════════════
# Property 10
# ═══════════════════════════════════════════════════════════════════════════════

# Feature: camrie-v2, Property 10: Slice stacking and order
@SETTINGS
@given(case=valid_affines(), nx=st.integers(1, 5), ny=st.integers(1, 5), n=st.integers(1, 6),
       thickness_fraction=st.sampled_from([1.0, 0.8, 0.5]))
def test_exported_slice_k_is_prescribed_slice_k(case, nx, ny, n, thickness_fraction, tmp_path):
    A, dx, dy, s = case
    t = s * thickness_fraction  # g = s - t, including g = 0
    g = geo.AcquisitionGeometry((ny, nx), (nx * dx, ny * dy), t, s, n, A)
    path = geo.write_nifti(np.zeros((n, ny, nx), dtype=np.float32), g, os.path.join(tmp_path, "s.nii.gz"))
    image = sitk.ReadImage(path)
    centers = [np.array(image.TransformContinuousIndexToPhysicalPoint(((nx - 1) / 2.0, (ny - 1) / 2.0, float(k))))
               for k in range(n)]
    for k in range(n):
        np.testing.assert_allclose(centers[k], g.slice_center(k), atol=1e-3, rtol=0)
    for k in range(n - 1):
        assert abs(np.linalg.norm(centers[k + 1] - centers[k]) - s) < 1e-3
    assert abs(np.linalg.norm(A[:3, 2]) - g.slice_spacing_mm) < 1e-9
    spec = geo.series_spec_dict(g)
    assert spec["slice_thickness_mm"] == pytest.approx(t) and spec["slice_spacing_mm"] == pytest.approx(s)
    assert len(spec["slices"]) == n and spec["n_slices"] == n
    np.testing.assert_allclose(spec["slice_centers_mm"], [c.tolist() for c in centers], atol=1e-3)
    assert {"isocenter_mm", "slice_normal", "R_body_to_seq", "fov_mm", "slice_thickness_mm", "n_slices",
            "slices"} <= set(spec)


# ═══════════════════════════════════════════════════════════════════════════════
# Property 30
# ═══════════════════════════════════════════════════════════════════════════════

def landmark_volume(nx, ny, n):
    """Three asymmetric landmark voxels (values 1, 2, 3) at corner-ish indices (i, j, k)."""
    spots = {1.0: (0, 0, 0), 2.0: (nx - 1, 0, 0), 3.0: (0, ny - 1, n - 1)}
    volume = np.zeros((n, ny, nx), dtype=np.float32)
    for value, (i, j, k) in spots.items():
        volume[k, j, i] = value
    return volume, spots


def export_failures(path, g, spots, tolerance_mm=1e-3):
    """Landmark, slice-center and spacing checks of an exported file against the prescription."""
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    failures = []
    for value, (i, j, k) in spots.items():
        where = np.argwhere(array == value)
        if len(where) != 1:
            failures.append(f"landmark {value}: found {len(where)} times")
            continue
        kk, jj, ii = where[0]
        world = np.array(image.TransformIndexToPhysicalPoint((int(ii), int(jj), int(kk))))
        expected = (g.affine @ np.array([i, j, k, 1.0]))[:3]
        if np.linalg.norm(world - expected) > tolerance_mm:
            failures.append(f"landmark {value}: at {world.round(3).tolist()}, expected {expected.round(3).tolist()}")
    for k in range(g.num_slices):
        center = np.array(image.TransformContinuousIndexToPhysicalPoint(
            ((g.matrix[1] - 1) / 2.0, (g.matrix[0] - 1) / 2.0, float(k))))
        if np.linalg.norm(center - g.slice_center(k)) > tolerance_mm:
            failures.append(f"slice {k} center")
    if abs(image.GetSpacing()[2] - g.slice_spacing_mm) > tolerance_mm:
        failures.append("slice spacing")
    return failures


DISTORTIONS = {
    "flip_readout": lambda a: a[:, :, ::-1],
    "flip_phase": lambda a: a[:, ::-1, :],
    "flip_slice": lambda a: a[::-1, :, :],
    "transpose_in_plane": lambda a: np.transpose(a, (0, 2, 1)),
    "shift_one_voxel": lambda a: np.roll(a, 1, axis=2),
}


# Feature: camrie-v2, Property 30: Export guards and distortion detection
@SETTINGS
@given(case=valid_affines(), size=st.integers(2, 5), n=st.integers(2, 4), name=st.sampled_from(sorted(DISTORTIONS)))
def test_every_distortion_of_a_correct_export_is_detected(case, size, n, name, tmp_path):
    g = geometry_from_affine(case, size, size, n)
    volume, spots = landmark_volume(size, size, n)
    good = geo.write_nifti(volume, g, os.path.join(tmp_path, "good.nii.gz"))
    assert export_failures(good, g, spots) == []
    distorted = geo.write_nifti(np.ascontiguousarray(DISTORTIONS[name](volume)), g,
                                os.path.join(tmp_path, f"{name}.nii.gz"))
    assert export_failures(distorted, g, spots), f"{name} was not detected"


def test_shape_mismatch_aborts_naming_the_quantity_and_leaves_no_file(tmp_path):
    g = geo.AcquisitionGeometry((4, 5), (10.0, 12.0), 5.0, 5.0, 2, np.diag([2.0, 3.0, 5.0, 1.0]))
    target = tmp_path / "bad.nii.gz"
    with pytest.raises(ExportError, match=r"volume shape: expected \(2, 4, 5\).*got \(2, 5, 4\)"):
        geo.write_nifti(np.zeros((2, 5, 4), dtype=np.float32), g, target)
    assert os.listdir(tmp_path) == []


def test_affine_mismatch_aborts_naming_the_column_and_leaves_no_file(tmp_path):
    bad = np.diag([2.0, 3.0, 5.0, 1.0])
    bad[:3, 0] *= 1.5
    g = geo.AcquisitionGeometry((4, 5), (10.0, 12.0), 5.0, 5.0, 2, bad)
    with pytest.raises(ExportError, match="affine column 0"):
        geo.write_nifti(np.zeros((2, 4, 5), dtype=np.float32), g, tmp_path / "bad.nii.gz")
    assert os.listdir(tmp_path) == []


def test_failed_write_removes_the_temporary_file(tmp_path, monkeypatch):
    g = geo.AcquisitionGeometry((4, 5), (10.0, 12.0), 5.0, 5.0, 2, np.diag([2.0, 3.0, 5.0, 1.0]))
    monkeypatch.setattr(geo, "_export_mismatches", lambda *a: ["origin: forced mismatch"])
    with pytest.raises(ExportError, match="forced mismatch"):
        geo.write_nifti(np.zeros((2, 4, 5), dtype=np.float32), g, tmp_path / "x.nii.gz")
    assert os.listdir(tmp_path) == []


# ═══════════════════════════════════════════════════════════════════════════════
# R19.6 orientation examples (explicit, hand-computed axes; absolute tolerance 1e-6 mm)
# ═══════════════════════════════════════════════════════════════════════════════

NX, NY, N, DX, DY, S = 6, 4, 3, 2.0, 3.0, 5.0
ISO = np.array([10.0, -20.0, 30.0])


def expected_positions(readout, phase, normal, iso=ISO):
    out = {}
    for k in range(N):
        for j in range(NY):
            for i in range(NX):
                out[(i, j, k)] = (iso + (i - (NX - 1) / 2) * DX * readout + (j - (NY - 1) / 2) * DY * phase
                                  + (k - (N - 1) / 2) * S * normal)
    return out


def assert_positions(affine, expected):
    for (i, j, k), position in expected.items():
        np.testing.assert_allclose((affine @ np.array([i, j, k, 1.0]))[:3], position, atol=1e-6, rtol=0,
                                   err_msg=f"voxel ({i},{j},{k}): measured vs expected, tolerance 1e-6 mm")


c30, s30 = np.cos(np.radians(30)), np.sin(np.radians(30))
PLANES = {
    # normal, readout, phase (LPS; the convention F4 picks the first basis vector not parallel to the normal)
    "axial": ([0, 0, 1], [1, 0, 0], [0, 1, 0]),
    "sagittal": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
    "coronal": ([0, 1, 0], [1, 0, 0], [0, 0, -1]),
    "oblique_30_about_readout": ([0, -s30, c30], [1, 0, 0], [0, c30, s30]),
}


@pytest.mark.parametrize("plane", sorted(PLANES))
def test_voxel_world_positions_equal_independent_coordinates(plane):
    normal, readout, phase = (np.array(v, dtype=float) for v in PLANES[plane])
    A = geo.normal_prescription_affine(normal, ISO, NX, NY, N, DX, DY, S)
    assert_positions(A, expected_positions(readout, phase, normal))


def test_in_plane_rotation_rotates_readout_and_phase_about_the_normal():
    base = np.array(PLANES["axial"][1:], dtype=float)
    for degrees in (0.0, 37.0, -112.5):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        readout = c * base[0] + s * base[1]
        phase = -s * base[0] + c * base[1]
        A = np.eye(4)
        A[:3, :3] = np.stack([DX * readout, DY * phase, S * np.array([0.0, 0.0, 1.0])], axis=1)
        A[:3, 3] = ISO - A[:3, :3] @ np.array([(NX - 1) / 2, (NY - 1) / 2, (N - 1) / 2])
        g = geo.AcquisitionGeometry((NY, NX), (NX * DX, NY * DY), S, S, N, A)
        assert geo.affine_problems(A, DX, DY, S) == []
        np.testing.assert_allclose(g.axes()[0], readout, atol=1e-12)
        np.testing.assert_allclose(g.axes()[1], phase, atol=1e-12)
        np.testing.assert_allclose(g.axes()[2], [0, 0, 1], atol=1e-12)
        assert_positions(g.affine, expected_positions(readout, phase, np.array([0.0, 0.0, 1.0])))


def test_isocenter_offset_shifts_every_voxel_by_exactly_that_offset():
    offset = np.array([3.25, -7.5, 11.125])
    for normal in (PLANES["axial"][0], PLANES["oblique_30_about_readout"][0]):
        a = geo.normal_prescription_affine(normal, ISO, NX, NY, N, DX, DY, S)
        b = geo.normal_prescription_affine(normal, ISO + offset, NX, NY, N, DX, DY, S)
        for k in range(N):
            for j in range(NY):
                for i in range(NX):
                    v = np.array([i, j, k, 1.0])
                    np.testing.assert_allclose((b @ v)[:3] - (a @ v)[:3], offset, atol=1e-6, rtol=0)
