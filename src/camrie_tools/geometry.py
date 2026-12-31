"""Geometry: slice/series placement, full-affine path, native-grid volume assembly.

Acquisition geometry uses LPS millimetres; integer voxel indices identify centers.
This module owns affine validation, normal prescriptions, acquisition geometry and simulation domains.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk

from camrie_tools.errors import ConfigurationError, ExportError


# ═══════════════════════════════════════════════════════════════════════════════
# Geometry
# ═══════════════════════════════════════════════════════════════════════════════

def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("Cannot normalize zero vector")
    return v / norm


def build_rotation_matrix(slice_normal: np.ndarray) -> np.ndarray:
    z_seq = normalize(slice_normal.astype(np.float64))
    for c in [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])]:
        if abs(np.dot(c, z_seq)) < 0.99:
            x_candidate = c
            break
    x_seq = normalize(x_candidate - np.dot(x_candidate, z_seq) * z_seq)
    y_seq = normalize(np.cross(z_seq, x_seq))
    return np.stack([x_seq, y_seq, z_seq], axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# v2 prescription geometry (task 6.1): Affine validation, Normal_Prescription -> Affine, AcquisitionGeometry,
# SimulationDomain and the world <-> acquisition transform. All positions are LPS millimetres; an integer index is a
# voxel center; arrays are [slice, Ny, Nx].
# ═══════════════════════════════════════════════════════════════════════════════

AFFINE_COLUMN_RELATIVE_TOLERANCE = 1e-3     # |column norm - expected spacing| <= 0.1 % of the expected spacing
AFFINE_ORTHOGONALITY_TOLERANCE = 1e-3       # |cos(angle between two columns)|
AFFINE_DETERMINANT_FLOOR = 1e-6             # |det A3| >= 1e-6 * dx * dy * s
NORMAL_AGREEMENT_DEGREES = 0.1              # affine slice column vs an explicit normal (signed)
CENTER_AGREEMENT_MM = 0.1                   # affine stack center vs an explicit isocenter
DOMAIN_TOLERANCE_MM = 1e-9                  # inclusive domain boundary


def affine_problems(affine, dx: float, dy: float, slice_spacing: float) -> List[str]:
    """Every failed R7.7 check on ``affine`` (empty list: valid). Both handednesses are accepted.

    ``dx``, ``dy`` are the in-plane voxel sizes (FOV / matrix) and ``slice_spacing`` is thickness + gap.
    """
    try:
        A = np.asarray(affine, dtype=np.float64)
    except (TypeError, ValueError):
        return ["affine: not a numeric 4x4 matrix"]
    if A.shape != (4, 4):
        return [f"affine: must be 4x4, got shape {A.shape}"]
    problems: List[str] = []
    bad = np.argwhere(~np.isfinite(A))
    if len(bad):
        return [f"affine[{i}][{j}]: not finite ({A[i, j]})" for i, j in bad]
    if not np.array_equal(A[3], [0.0, 0.0, 0.0, 1.0]):
        problems.append(f"affine row 3: must be exactly [0, 0, 0, 1], got {A[3].tolist()}")
    linear = A[:3, :3]
    norms = np.linalg.norm(linear, axis=0)
    for column, (name, expected) in enumerate((("dx (readout)", dx), ("dy (phase)", dy),
                                               ("slice spacing", slice_spacing))):
        if abs(norms[column] - expected) > AFFINE_COLUMN_RELATIVE_TOLERANCE * expected:
            problems.append(f"affine column {column}: length {norms[column]:.6g} differs from {name} {expected:.6g} "
                            f"by more than {AFFINE_COLUMN_RELATIVE_TOLERANCE:.1%}")
    if abs(np.linalg.det(linear)) < AFFINE_DETERMINANT_FLOOR * dx * dy * slice_spacing:
        problems.append(f"affine: |det| of the 3x3 part is {abs(np.linalg.det(linear)):.3g}, below "
                        f"{AFFINE_DETERMINANT_FLOOR:g} * dx * dy * s (singular)")
    if np.all(norms > 0):
        unit = linear / norms
        for i, j in ((0, 1), (0, 2), (1, 2)):
            cosine = float(unit[:, i] @ unit[:, j])
            if abs(cosine) > AFFINE_ORTHOGONALITY_TOLERANCE:
                problems.append(f"affine columns {i} and {j}: not orthogonal (cosine {cosine:.3g}, "
                                f"limit {AFFINE_ORTHOGONALITY_TOLERANCE:g})")
    return problems


def normal_prescription_affine(normal, isocenter, nx: int, ny: int, num_slices: int, dx: float, dy: float,
                               slice_spacing: float) -> np.ndarray:
    """The Affine of a Normal_Prescription (the pre-v2 convention F4 for the in-plane axes).

    Columns are ``[dx*r | dy*p | s*n]`` and the origin puts the center of the stack at ``isocenter``:
    slice k is centered at ``iso + (k - (N-1)/2) * s * n`` and voxel (i, j) sits at
    ``(i - (Nx-1)/2) * dx * r + (j - (Ny-1)/2) * dy * p`` from the slice center.
    """
    n = normalize(np.asarray(normal, dtype=np.float64))
    r, p, _ = build_rotation_matrix(n)  # rows are the readout, phase and slice axes
    linear = np.stack([dx * r, dy * p, slice_spacing * n], axis=1)
    A = np.eye(4)
    A[:3, :3] = linear
    A[:3, 3] = np.asarray(isocenter, dtype=np.float64) - linear @ np.array(
        [(nx - 1) / 2.0, (ny - 1) / 2.0, (num_slices - 1) / 2.0])
    return A


def rotated_prescription_affine(normal, isocenter, translation_mm, rotation_deg, nx: int, ny: int,
                                num_slices: int, dx: float, dy: float, slice_spacing: float) -> np.ndarray:
    """Build the normal prescription affine with in-plane, LPS-X, then LPS-Y rotations.

    ``rotation_deg`` is ordered ``(LPS-X, LPS-Y, in-plane)``. Translation is added to the
    requested stack center in LPS millimetres. Integer voxel indices remain voxel centers.
    """
    base = normal_prescription_affine(normal, isocenter, nx, ny, num_slices, dx, dy, slice_spacing)
    axes = [normalize(base[:3, index]) for index in range(3)]
    angle_x, angle_y, angle_in_plane = np.deg2rad(np.asarray(rotation_deg, dtype=np.float64))
    cosine, sine = np.cos(angle_in_plane), np.sin(angle_in_plane)
    readout = cosine * axes[0] + sine * axes[1]
    phase = -sine * axes[0] + cosine * axes[1]
    rotation_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(angle_x), -np.sin(angle_x)],
        [0.0, np.sin(angle_x), np.cos(angle_x)],
    ])
    rotation_y = np.array([
        [np.cos(angle_y), 0.0, np.sin(angle_y)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle_y), 0.0, np.cos(angle_y)],
    ])
    axes = [rotation_y @ rotation_x @ axis for axis in (readout, phase, axes[2])]
    linear = np.column_stack((dx * axes[0], dy * axes[1], slice_spacing * axes[2]))
    center = np.asarray(isocenter, dtype=np.float64) + np.asarray(translation_mm, dtype=np.float64)
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = center - linear @ np.array(
        [(nx - 1) / 2.0, (ny - 1) / 2.0, (num_slices - 1) / 2.0])
    return affine


def prescription_consistency_problems(affine, normal, isocenter, nx: int, ny: int, num_slices: int) -> List[str]:
    """R7.8: an Affine given together with a normal and/or isocenter must agree with them (both values named)."""
    A = np.asarray(affine, dtype=np.float64)
    problems: List[str] = []
    if normal is not None:
        column = A[:3, 2] / np.linalg.norm(A[:3, 2])
        wanted = normalize(np.asarray(normal, dtype=np.float64))
        angle = float(np.degrees(np.arccos(np.clip(column @ wanted, -1.0, 1.0))))  # signed: anti-parallel fails
        if angle > NORMAL_AGREEMENT_DEGREES:
            problems.append(f"slice_normal {wanted.round(6).tolist()} differs from the affine slice axis "
                            f"{column.round(6).tolist()} by {angle:.4g} deg (limit {NORMAL_AGREEMENT_DEGREES} deg)")
    if isocenter is not None:
        center = (A @ np.array([(nx - 1) / 2.0, (ny - 1) / 2.0, (num_slices - 1) / 2.0, 1.0]))[:3]
        distance = float(np.linalg.norm(center - np.asarray(isocenter, dtype=np.float64)))
        if distance > CENTER_AGREEMENT_MM:
            problems.append(f"isocenter {list(map(float, isocenter))} differs from the affine stack center "
                            f"{center.round(6).tolist()} by {distance:.4g} mm (limit {CENTER_AGREEMENT_MM} mm)")
    return problems


@dataclass(frozen=True, eq=False)
class AcquisitionGeometry:
    """The prescribed acquisition: matrix (Ny, Nx), FOV (readout, phase), slice stack and the LPS Affine."""

    matrix: Tuple[int, int]
    fov_mm: Tuple[float, float]
    slice_thickness_mm: float
    slice_spacing_mm: float
    num_slices: int
    affine: np.ndarray

    @property
    def voxel_mm(self) -> Tuple[float, float]:
        return (self.fov_mm[0] / self.matrix[1], self.fov_mm[1] / self.matrix[0])

    def slice_affine(self, k: int) -> np.ndarray:
        """The Affine with its origin moved to slice ``k`` (index k becomes 0)."""
        A = np.array(self.affine, dtype=np.float64)
        A[:3, 3] = (self.affine @ np.array([0.0, 0.0, float(k), 1.0]))[:3]
        return A

    def slice_center(self, k: int) -> np.ndarray:
        nx, ny = self.matrix[1], self.matrix[0]
        return (self.affine @ np.array([(nx - 1) / 2.0, (ny - 1) / 2.0, float(k), 1.0]))[:3]

    def axes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit readout, phase and slice axes (the normalised Affine columns)."""
        linear = self.affine[:3, :3]
        unit = linear / np.linalg.norm(linear, axis=0)
        return unit[:, 0], unit[:, 1], unit[:, 2]

    def rotation(self) -> np.ndarray:
        """``R = [r p n]``; Koma coordinates are ``q = R.T @ (w - c_k)``."""
        return np.stack(self.axes(), axis=1)

    def world_to_acquisition(self, points_world, k: int) -> np.ndarray:
        return (np.asarray(points_world, dtype=np.float64) - self.slice_center(k)) @ self.rotation()

    def acquisition_to_world(self, points_acq, k: int) -> np.ndarray:
        return np.asarray(points_acq, dtype=np.float64) @ self.rotation().T + self.slice_center(k)

    def to_dict(self) -> Dict:
        return {"matrix": list(self.matrix), "fov_mm": list(self.fov_mm),
                "slice_thickness_mm": self.slice_thickness_mm, "slice_spacing_mm": self.slice_spacing_mm,
                "num_slices": self.num_slices, "affine": np.asarray(self.affine).tolist(),
                "slice_centers_mm": [self.slice_center(k).tolist() for k in range(self.num_slices)]}


def resized_readout_geometry(geometry: AcquisitionGeometry, nx: int) -> AcquisitionGeometry:
    """Resize only the reconstructed readout grid, preserving voxel spacing, center and slice locations."""
    if isinstance(nx, bool) or not isinstance(nx, (int, np.integer)) or nx < 1:
        raise ConfigurationError(f"reconstruction readout matrix must be a positive integer, got {nx!r}")
    ny, old_nx = geometry.matrix
    if int(nx) == old_nx:
        return geometry
    dx = geometry.voxel_mm[0]
    center_index = np.array([(old_nx - 1) / 2.0, (ny - 1) / 2.0,
                             (geometry.num_slices - 1) / 2.0, 1.0])
    center = (geometry.affine @ center_index)[:3]
    affine = np.array(geometry.affine, dtype=np.float64, copy=True)
    affine[:3, 3] = (center - affine[:3, 0] * (nx - 1) / 2.0
                     - affine[:3, 1] * (ny - 1) / 2.0
                     - affine[:3, 2] * (geometry.num_slices - 1) / 2.0)
    return AcquisitionGeometry(
        matrix=(ny, int(nx)),
        fov_mm=(dx * int(nx), geometry.fov_mm[1]),
        slice_thickness_mm=geometry.slice_thickness_mm,
        slice_spacing_mm=geometry.slice_spacing_mm,
        num_slices=geometry.num_slices,
        affine=affine,
    )


def sequence_stack_geometry(geometry: AcquisitionGeometry, num_slices: int, slice_spacing_mm: float) -> AcquisitionGeometry:
    """The slice stack a multislice sequence plays, centered and oriented like the prescribed one."""
    axes = geometry.axes()
    center = geometry.slice_center((geometry.num_slices - 1) / 2.0)
    dx, dy = geometry.voxel_mm
    linear = np.column_stack((dx * axes[0], dy * axes[1], slice_spacing_mm * axes[2]))
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = center - linear @ np.array(
        [(geometry.matrix[1] - 1) / 2.0, (geometry.matrix[0] - 1) / 2.0, (num_slices - 1) / 2.0])
    return AcquisitionGeometry(geometry.matrix, geometry.fov_mm, geometry.slice_thickness_mm, float(slice_spacing_mm),
                               int(num_slices), affine)


def build_acquisition_geometry(*, matrix, fov_mm, slice_thickness_mm, slice_gap_mm, num_slices, affine=None,
                               normal=None, isocenter=None, body_center=None) -> AcquisitionGeometry:
    """Resolve the prescription into an AcquisitionGeometry or raise ConfigurationError naming every problem.

    With an ``affine`` it is authoritative (an explicit normal/isocenter must agree, R7.8). Without one the
    Normal_Prescription is used: ``normal`` defaults to [0, 0, 1] and ``isocenter`` to ``body_center``.
    """
    ny, nx = int(matrix[0]), int(matrix[1])
    dx, dy = fov_mm[0] / nx, fov_mm[1] / ny
    spacing = slice_thickness_mm + slice_gap_mm
    if affine is not None:
        A = np.asarray(affine, dtype=np.float64)
        problems = affine_problems(A, dx, dy, spacing)
        if not problems:
            problems = prescription_consistency_problems(A, normal, isocenter, nx, ny, num_slices)
    else:
        if isocenter is None:
            isocenter = body_center
        if isocenter is None:
            raise ConfigurationError("prescription.isocenter_mm: no isocenter and no body center to default to")
        A = normal_prescription_affine([0.0, 0.0, 1.0] if normal is None else normal, isocenter, nx, ny,
                                       num_slices, dx, dy, spacing)
        problems = []
    if problems:
        raise ConfigurationError("prescription: " + "; ".join(problems))
    return AcquisitionGeometry((ny, nx), (float(fov_mm[0]), float(fov_mm[1])), float(slice_thickness_mm),
                               float(spacing), int(num_slices), A)


@dataclass(frozen=True)
class SimulationDomain:
    """The box of the acquisition frame that is simulated: the slice plus margins, centered on a slice center."""

    center: np.ndarray
    axes: Tuple[np.ndarray, np.ndarray, np.ndarray]
    half_extents: Tuple[float, float, float]

    @classmethod
    def for_slice(cls, geometry: AcquisitionGeometry, k: int, margin_mm=(0.0, 0.0, 0.0)) -> "SimulationDomain":
        half = ((geometry.fov_mm[0] + 2 * margin_mm[0]) / 2.0, (geometry.fov_mm[1] + 2 * margin_mm[1]) / 2.0,
                (geometry.slice_thickness_mm + 2 * margin_mm[2]) / 2.0)
        return cls(geometry.slice_center(k), geometry.axes(), half)

    @property
    def volume(self) -> float:
        return 8.0 * float(np.prod(self.half_extents))

    def contains(self, points_acq) -> np.ndarray:
        """Boolean mask of acquisition-frame points inside the domain (boundary inclusive, 1e-9 mm)."""
        pts = np.asarray(points_acq, dtype=np.float64)
        return np.all(np.abs(pts) <= np.asarray(self.half_extents) + DOMAIN_TOLERANCE_MM, axis=-1)

    def clip(self, lo, hi):
        """Intersection of an axis-aligned acquisition-frame box ``[lo, hi]`` with the domain, or None if empty."""
        half = np.asarray(self.half_extents)
        new_lo, new_hi = np.maximum(np.asarray(lo, dtype=np.float64), -half), np.minimum(
            np.asarray(hi, dtype=np.float64), half)
        return None if np.any(new_hi <= new_lo) else (new_lo, new_hi)


# ═══════════════════════════════════════════════════════════════════════════════
# v2 export (task 6.2): the reconstruction is written on the native acquisition grid, atomically, and read back.
# ═══════════════════════════════════════════════════════════════════════════════

EXPORT_ROTATION_TOLERANCE = 1e-6    # direction and spacing (relative) on read-back
EXPORT_TRANSLATION_TOLERANCE_MM = 1e-3


def lps_to_ras(value) -> np.ndarray:
    """LPS -> RAS: negate x and y. A 4x4 Affine becomes ``diag(-1, -1, 1, 1) @ A``; points negate x and y."""
    arr = np.asarray(value, dtype=np.float64)
    flip = np.array([-1.0, -1.0, 1.0, 1.0])
    return flip[:, None] * arr if arr.shape == (4, 4) else arr * flip[:3]


ras_to_lps = lps_to_ras  # the conversion is its own inverse


def _image_for(volume: np.ndarray, geometry: AcquisitionGeometry) -> "sitk.Image":
    """A SimpleITK image whose spacing, direction and origin are the Affine (LPS). ITK's NIfTI writer converts LPS
    to the RAS qform/sform (``diag(-1, -1, 1, 1) @ A``, R7.11)."""
    linear = np.asarray(geometry.affine, dtype=np.float64)[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(tuple(float(v) for v in spacing))
    image.SetDirection(tuple(float(v) for v in (linear / spacing).flatten(order="C")))
    image.SetOrigin(tuple(float(v) for v in (np.asarray(geometry.affine) @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]))
    return image


def _export_mismatches(image: "sitk.Image", expected: "sitk.Image", volume: np.ndarray) -> List[str]:
    out: List[str] = []
    if image.GetSize() != expected.GetSize():
        out.append(f"size: expected {expected.GetSize()}, got {image.GetSize()}")
    d = float(np.max(np.abs(np.array(image.GetDirection()) - np.array(expected.GetDirection()))))
    if d > EXPORT_ROTATION_TOLERANCE:
        out.append(f"direction: expected {expected.GetDirection()}, got {image.GetDirection()} "
                   f"(max difference {d:.3g}, tolerance {EXPORT_ROTATION_TOLERANCE:g})")
    s = float(np.max(np.abs(np.array(image.GetSpacing()) / np.array(expected.GetSpacing()) - 1.0)))
    if s > EXPORT_ROTATION_TOLERANCE:
        out.append(f"spacing: expected {expected.GetSpacing()}, got {image.GetSpacing()} (relative {s:.3g})")
    o = float(np.max(np.abs(np.array(image.GetOrigin()) - np.array(expected.GetOrigin()))))
    if o > EXPORT_TRANSLATION_TOLERANCE_MM:
        out.append(f"origin: expected {expected.GetOrigin()}, got {image.GetOrigin()} "
                   f"(max difference {o:.3g} mm, tolerance {EXPORT_TRANSLATION_TOLERANCE_MM:g} mm)")
    if not np.array_equal(sitk.GetArrayFromImage(image), volume):
        out.append("voxel data: the file content differs from the exported array")
    return out


def replace_file(source, path) -> None:
    """``os.replace``, tried again for a moment while Windows denies it."""
    # Windows can briefly deny replacement while an external reader holds the file.
    # Keep the validated file intact and atomic; persistent failures still propagate.
    for attempt in range(6):
        try:
            os.replace(source, path)
            break
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.01 * 2**attempt)


def write_nifti(volume, geometry: AcquisitionGeometry, path) -> str:
    """Write ``volume`` ([num_slices, Ny, Nx]) on the acquisition grid of ``geometry`` and verify it by reading back.

    Raises ExportError naming each quantity with its expected and actual values. The file appears atomically
    (``<name>.tmp.nii.gz`` then ``os.replace``) and the temporary file is removed on any error.
    """
    vol = np.ascontiguousarray(volume)
    expected_shape = (geometry.num_slices, geometry.matrix[0], geometry.matrix[1])
    if vol.shape != expected_shape:
        raise ExportError(f"volume shape: expected {expected_shape} (slices, Ny, Nx), got {vol.shape}")
    dx, dy = geometry.voxel_mm
    problems = affine_problems(geometry.affine, dx, dy, geometry.slice_spacing_mm)
    if problems:
        raise ExportError("affine: " + "; ".join(problems))
    path = os.fspath(path)
    stem = path[:-len(".nii.gz")] if path.endswith(".nii.gz") else os.path.splitext(path)[0]
    tmp = f"{stem}.tmp.nii.gz"
    expected = _image_for(vol, geometry)
    try:
        sitk.WriteImage(expected, tmp)
        mismatches = _export_mismatches(sitk.ReadImage(tmp), expected, vol)
        if mismatches:
            raise ExportError("exported file does not match the prescription: " + "; ".join(mismatches))
        replace_file(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def series_spec_dict(geometry: AcquisitionGeometry) -> Dict:
    """The ``series_spec.json`` content: the v1 keys, plus the thickness/spacing split, the Affine and the centers."""
    axes = geometry.axes()
    rotation_rows = np.stack(axes, axis=0)
    n_slices = geometry.num_slices
    isocenter = geometry.slice_center((n_slices - 1) / 2.0)
    slices = []
    for k in range(n_slices):
        center = geometry.slice_center(k)
        slices.append({"normal": axes[2].tolist(), "center_mm": center.tolist(),
                       "position_along_normal": float(center @ axes[2]),
                       "R_body_to_seq": rotation_rows.tolist(), "index": k})
    return {"isocenter_mm": isocenter.tolist(), "slice_normal": axes[2].tolist(),
            "R_body_to_seq": rotation_rows.tolist(), "fov_mm": list(geometry.fov_mm),
            "slice_thickness_mm": geometry.slice_thickness_mm, "slice_spacing_mm": geometry.slice_spacing_mm,
            "n_slices": n_slices, "matrix": list(geometry.matrix),
            "affine": np.asarray(geometry.affine).tolist(),
            "slice_centers_mm": [s["center_mm"] for s in slices], "slices": slices}
