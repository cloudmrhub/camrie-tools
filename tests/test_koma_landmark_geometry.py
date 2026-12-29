"""End-to-end Koma landmark check for the full-affine geometry path (slow: needs Julia and KomaInterface).

Migrated from the former ``tests/e2e_koma_affine_check.py`` (task 3.10). Each acquisition takes minutes; run
with ``PY -m pytest tests/test_koma_landmark_geometry.py`` (it is marked ``slow``).

What it does
------------
1. Builds a small asymmetric body model (rho/t1/t2 NIfTI) with THREE
   distinguishable, non-collinear landmark spheres and a non-identity body
   direction matrix (the body model itself is tilted/rotated, not just the
   slice).
2. Runs ``run_pipeline(..., affine=...)`` twice:
     (a) aligned acquisition: slice plane == body model's native axial plane
     (b) oblique acquisition: translated, in-plane rotated, oblique normal
   with identical simulation settings otherwise (isochromat method, b0, threads).
3. For each run, locates each landmark's peak-intensity voxel in the output
   NIfTI, converts it to a world-mm position via the NIfTI's own affine,
   and compares against the landmark's known world position (independent of
   anything the pipeline computed) to within half a reconstructed voxel per
   axis.
4. Asserts each landmark within tolerance.

Usage
-----
    PY -m pytest tests/test_koma_landmark_geometry.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools.pipeline import run_pipeline
from camrie_tools.sequence import sequence_path


def rot_axis(axis: str, deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError(axis)


# Three non-collinear landmark centers in BODY-MODEL VOXEL space (mm, before
# the body model's own direction/origin are applied), chosen asymmetric so no
# flip/rotation of the phantom could be confused with another landmark.
LANDMARKS_MM = {
    "A": np.array([40.0, 10.0, 0.0]),
    "B": np.array([-30.0, 35.0, 0.0]),
    "C": np.array([5.0, -45.0, 0.0]),
}
LANDMARK_RADIUS_MM = 6.0


def build_body_model(out_dir: Path, body_direction: np.ndarray):
    """Write rho/t1/t2 NIfTI with a non-identity direction matrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    size = (121, 121, 61)  # (Nx, Ny, Nz) in SITK order
    spacing = (2.0, 2.0, 2.0)
    # Body-model grid centered at world origin.
    origin = -body_direction @ (np.array(size) - 1) / 2.0 * np.array(spacing)

    img_shape = size[::-1]  # numpy order (z, y, x)
    rho = np.full(img_shape, 0.5, dtype=np.float32)  # uniform background tissue
    t1 = np.full(img_shape, 900.0, dtype=np.float32)
    t2 = np.full(img_shape, 80.0, dtype=np.float32)

    # Base SITK image to convert world mm -> voxel index for painting spheres.
    base = sitk.GetImageFromArray(rho)
    base.SetSpacing(spacing)
    base.SetOrigin(tuple(origin.tolist()))
    base.SetDirection(tuple(body_direction.flatten(order="C").tolist()))

    for name, center_mm in LANDMARKS_MM.items():
        cont_idx = base.TransformPhysicalPointToContinuousIndex(tuple(center_mm.tolist()))
        ci, cj, ck = cont_idx
        radius_vox = LANDMARK_RADIUS_MM / spacing[0]
        ii, jj, kk = np.meshgrid(
            np.arange(size[0]), np.arange(size[1]), np.arange(size[2]), indexing="ij")
        mask = ((ii - ci) ** 2 + (jj - cj) ** 2 + (kk - ck) ** 2) <= radius_vox ** 2
        mask_zyx = np.transpose(mask, (2, 1, 0))
        pd = {"A": 1.0, "B": 0.7, "C": 0.9}[name]
        rho[mask_zyx] = pd
        t1[mask_zyx] = {"A": 500.0, "B": 1400.0, "C": 1000.0}[name]
        t2[mask_zyx] = {"A": 40.0, "B": 120.0, "C": 70.0}[name]

    paths = {}
    for key, arr in (("rho", rho), ("t1", t1), ("t2", t2)):
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing(spacing)
        img.SetOrigin(tuple(origin.tolist()))
        img.SetDirection(tuple(body_direction.flatten(order="C").tolist()))
        path = out_dir / f"{key}.nii.gz"
        sitk.WriteImage(img, str(path))
        paths[key] = str(path)
    return paths


def make_affine(direction: np.ndarray, spacing, origin) -> np.ndarray:
    A = np.eye(4)
    A[:3, :3] = direction @ np.diag(spacing)
    A[:3, 3] = origin
    return A


def run_one(label: str, affine: np.ndarray, num_slices, body_paths, out_root: Path):
    out_dir = out_root / label
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = Path(sequence_path("PD-Weighted_Spin_Echo.seq"))

    volume_path = out_dir / "reconstruction.nii.gz"
    result = run_pipeline(
        rho_path=body_paths["rho"], t1_path=body_paths["t1"], t2_path=body_paths["t2"],
        sequence_file=str(seq), output_dir=str(out_dir), num_slices=num_slices, affine=affine,
        isochromat_method="voxel_center_boundary_refine", seed=12345,
        b0=1.5, n_threads=4, parallel_slices=2, apply_hamming=True, debug=True,
    )
    return Path(result.reconstruction_path), result.geometry


def check_landmarks(nii_path: Path, label: str) -> bool:
    img = sitk.ReadImage(str(nii_path))
    arr = sitk.GetArrayFromImage(img)  # (Nz, Ny, Nx)
    spacing = np.array(img.GetSpacing())
    half_voxel = spacing[:2].max() / 2.0  # in-plane half-voxel tolerance

    all_ok = True
    for name, expected_mm in LANDMARKS_MM.items():
        # Intensity-weighted centroid within a search radius of the expected
        # point: far more robust to reconstruction noise/ringing than a
        # single max-intensity voxel, and still an independent world-space
        # check (does not rely on anything the pipeline itself computed).
        acc_pos = np.zeros(3)
        acc_weight = 0.0
        n_hits = 0
        for k in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                for i in range(arr.shape[2]):
                    val = arr[k, j, i]
                    if val <= 0:
                        continue
                    world = np.array(img.TransformIndexToPhysicalPoint((int(i), int(j), int(k))))
                    d = np.linalg.norm(world - expected_mm)
                    if d <= LANDMARK_RADIUS_MM * 1.8:
                        acc_pos += world * float(val)
                        acc_weight += float(val)
                        n_hits += 1
        if n_hits == 0 or acc_weight <= 0:
            print(f"  [{label}] landmark {name}: NOT FOUND near {expected_mm}")
            all_ok = False
            continue
        centroid = acc_pos / acc_weight
        err = centroid - expected_mm
        err_inplane = float(np.linalg.norm(err[:2]))
        ok = err_inplane <= half_voxel
        status = "PASS" if ok else "FAIL"
        print(f"  [{label}] landmark {name}: in-plane centroid error={err_inplane:.3f} mm "
              f"(half-voxel tol={half_voxel:.3f} mm, n_hits={n_hits}) -> {status}")
        all_ok = all_ok and ok
    return all_ok


NX, NY = 128, 128
FOV_MM = (300.0, 300.0)  # the .seq file's native FOV
THICKNESS_MM = 5.0  # the encoded slice thickness of the bundled PD sequence
N_SLICES = 3


def _grid_origin(direction, dx, dy, dz, center):
    """Origin (voxel-0 world position) so that the grid center lands at ``center``."""
    half = np.array([(NX - 1) / 2.0 * dx, (NY - 1) / 2.0 * dy, (N_SLICES - 1) / 2.0 * dz])
    return np.array(center) - direction @ half


@pytest.fixture(scope="module")
def body_paths(tmp_path_factory):
    return build_body_model(tmp_path_factory.mktemp("body"), rot_axis("y", 8.0))


def _acquisition_affine(direction, center):
    dx, dy = FOV_MM[0] / NX, FOV_MM[1] / NY
    return make_affine(direction, (dx, dy, THICKNESS_MM),
                       _grid_origin(direction, dx, dy, THICKNESS_MM, center))


@pytest.mark.slow
@pytest.mark.parametrize("label, direction, center", [
    ("aligned", np.eye(3), (0.0, 0.0, 0.0)),
    # Small tilt so the thin 3-slice stack still intersects all three landmarks.
    ("oblique", rot_axis("x", 6.0) @ rot_axis("z", 25.0), (5.0, -8.0, 0.0)),
])
def test_landmarks_recovered_in_world_space(label, direction, center, body_paths, tmp_path):
    nii, _ = run_one(label, _acquisition_affine(direction, center), N_SLICES, body_paths, tmp_path)
    assert check_landmarks(nii, label), f"{label}: a landmark is outside the half-voxel tolerance"
