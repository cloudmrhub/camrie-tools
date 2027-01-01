"""Body model (v2): tissue maps read as LPS, unit conversion, trilinear evaluation at world points (R10, R13).

The meter heuristic ``_normalise_sitk_to_mm`` lives here only. Depends on numpy, SimpleITK, errors only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

from camrie_tools.errors import ConfigurationError, SimulationError


def _normalise_sitk_to_mm(img):
    """Return a copy of img with spacing/origin scaled to mm (handles meter-unit NIfTIs)."""
    import numpy as _np
    spacing = _np.array(img.GetSpacing())
    if _np.max(_np.abs(spacing)) < 0.1:
        img = sitk.Image(img)
        img.SetSpacing((spacing * 1000.0).tolist())
        img.SetOrigin((_np.array(img.GetOrigin()) * 1000.0).tolist())
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# v2 body model (task 7.1)
#
# Units: every map is converted to internal units when it is evaluated: rho as a fraction, T1/T2 in seconds, delta-w in
# rad/s with the KomaMRI sign (an isochromat with delta-w > 0 accumulates transverse phase -delta_w * t; values pass
# through unchanged). Meter-unit headers (max |spacing| < 0.1) are read as meters and converted to mm: a documented
# rule that lives only here because CAMRIE body models rely on it.
#
# Tissue rules (evaluation at the isochromat's own position):
#   * outside the extent of a map: rho, T1, T2 and delta-w are 0, so the isochromat is dropped (rho <= 0);
#   * partial volume: an isochromat is kept iff its own interpolated rho > 0 (no voxel-level masking);
#   * clipping: rho < 0 becomes 0 and the isochromat is dropped; T1 and T2 are not clipped, and a kept isochromat with
#     T1 <= 0, T2 <= 0 or a non-finite value is an error naming the map.
# ═══════════════════════════════════════════════════════════════════════════════

PROTON_GAMMA_HZ_PER_T = 42.577478e6  # 1H gyromagnetic ratio / 2*pi, Hz per tesla (ppm of the Larmor frequency)

UNIT_FACTORS: Mapping[str, Mapping[str, float]] = {
    "rho": {"percent": 0.01, "fraction": 1.0},
    "t1": {"ms": 1e-3, "s": 1.0},
    "t2": {"ms": 1e-3, "s": 1.0},
}
DELTA_W_UNITS = ("rad/s", "Hz", "ppm")
SUPPORTED_UNITS: Mapping[str, Tuple[str, ...]] = {
    "rho": ("percent", "fraction"), "t1": ("ms", "s"), "t2": ("ms", "s"), "delta_w": DELTA_W_UNITS}
DEFAULT_UNITS: Mapping[str, str] = {"rho": "percent", "t1": "ms", "t2": "ms", "delta_w": "rad/s"}  # reproduces v1
MAP_NAMES = ("rho", "t1", "t2", "delta_w")


def unit_factor(name: str, unit: str, b0: Optional[float] = None) -> float:
    """Multiplier from the stated unit to the internal unit (fraction, s, rad/s)."""
    if name == "delta_w":
        if unit == "rad/s":
            return 1.0
        if unit == "Hz":
            return 2.0 * np.pi
        if unit == "ppm":
            if b0 is None or not np.isfinite(b0) or b0 <= 0:
                raise ConfigurationError("body_model.units.delta_w: unit ppm needs a positive b0")
            return 2.0 * np.pi * PROTON_GAMMA_HZ_PER_T * b0 * 1e-6
        raise ConfigurationError(f"body_model.units.delta_w: unsupported unit {unit!r}; supported: "
                                 + ", ".join(DELTA_W_UNITS))
    table = UNIT_FACTORS.get(name)
    if table is None:
        raise ConfigurationError(f"body_model.units.{name}: unknown map; use rho, t1, t2 or delta_w")
    if unit not in table:
        raise ConfigurationError(f"body_model.units.{name}: unsupported unit {unit!r}; supported: "
                                 + ", ".join(table))
    return table[unit]


@dataclass(frozen=True, eq=False)
class TissueMap:
    """One map: values ``[k, j, i]`` (float64, in ``unit``) and the LPS-mm Affine of its voxel centers."""

    name: str
    data: np.ndarray
    affine_lps: np.ndarray
    unit: str

    def evaluate(self, points_world, factor: float) -> np.ndarray:
        """Trilinear value at world points (n, 3), times ``factor``; 0 outside the extent of the map.

        An integer index is a voxel center and the extent reaches half a voxel beyond the outermost centers; indices
        between the outermost center and the extent edge take the edge value.
        """
        pts = np.atleast_2d(np.asarray(points_world, dtype=np.float64))
        homogeneous = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
        index = (np.linalg.inv(self.affine_lps) @ homogeneous.T).T[:, :3]  # continuous (i, j, k)
        shape_ijk = np.array(self.data.shape[::-1], dtype=np.float64)
        inside = np.all((index >= -0.5) & (index <= shape_ijk - 0.5), axis=1)
        clamped = np.clip(index, 0.0, shape_ijk - 1.0)
        lower = np.minimum(np.floor(clamped).astype(np.intp), (shape_ijk - 2).clip(0).astype(np.intp))
        frac = clamped - lower
        upper = np.minimum(lower + 1, (shape_ijk - 1).astype(np.intp))
        i0, j0, k0 = lower.T
        i1, j1, k1 = upper.T
        fx, fy, fz = frac.T
        d = self.data
        c00 = d[k0, j0, i0] * (1 - fx) + d[k0, j0, i1] * fx
        c01 = d[k0, j1, i0] * (1 - fx) + d[k0, j1, i1] * fx
        c10 = d[k1, j0, i0] * (1 - fx) + d[k1, j0, i1] * fx
        c11 = d[k1, j1, i0] * (1 - fx) + d[k1, j1, i1] * fx
        value = ((c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz) * factor
        return np.where(inside, value, 0.0)


def load_tissue_map(path, name: str, unit: str, dtype=np.float64) -> TissueMap:
    """Read a NIfTI map with SimpleITK (RAS file header -> LPS physical space) as a TissueMap."""
    try:
        image = _normalise_sitk_to_mm(sitk.ReadImage(str(path)))
    except Exception as exc:  # noqa: BLE001 - SimpleITK raises RuntimeError with the reason
        raise ConfigurationError(f"body_model.{name}: cannot read {path}: {str(exc).strip().splitlines()[0]}") from exc
    if image.GetDimension() != 3:
        raise ConfigurationError(f"body_model.{name}: {path} must be a 3-D image, got {image.GetDimension()}-D")
    direction = np.array(image.GetDirection()).reshape(3, 3)
    affine = np.eye(4)
    affine[:3, :3] = direction * np.array(image.GetSpacing())
    affine[:3, 3] = image.GetOrigin()
    return TissueMap(name, sitk.GetArrayFromImage(image).astype(dtype), affine, unit)


RECEIVE_EDGE_VOXELS = 3


class ReceiveCoils:
    """Receive sensitivity maps B1- of several coils, one complex NIfTI for each coil.

    Coil ``c`` receives ``sum over the isochromats of C_c(r) * Mxy(r, t)``, where C_c is the map as it is stored: MARIE writes
    ``mu0 * (Hx - i Hy)`` for fields which vary as exp(+i w t), which is the receive sensitivity itself (no conjugate).

    The maps are usually zero outside the body. An isochromat at the surface would then get a part of its sensitivity, so
    the values are first continued ``RECEIVE_EDGE_VOXELS`` voxels outwards (nearest value). All the coils are divided by one
    common number, ``scale``: the largest root sum of squares of the maps. Their ratios do not change.
    """

    def __init__(self, maps: Sequence[TissueMap]):
        first = maps[0]
        for item in maps[1:]:
            if item.data.shape != first.data.shape or not np.allclose(item.affine_lps, first.affine_lps, atol=1e-3):
                raise ConfigurationError("body_model.b1_minus: the maps of the coils do not have the same grid")
        for index, item in enumerate(maps):
            if not np.isfinite(item.data).all():
                raise ConfigurationError(f"body_model.b1_minus: map {index + 1} has values which are not finite")
        power = sum(np.abs(item.data) ** 2 for item in maps)
        support = power > 0
        if not support.any():
            raise ConfigurationError("body_model.b1_minus: all the maps are zero")
        self.scale = float(np.sqrt(power.max()))
        where = np.nonzero(support)
        box = tuple(slice(max(int(w.min()) - RECEIVE_EDGE_VOXELS, 0), int(w.max()) + RECEIVE_EDGE_VOXELS + 1) for w in where)
        support = support[box]
        nearest = None
        if not support.all():
            from scipy.ndimage import distance_transform_edt

            distance, nearest = distance_transform_edt(~support, return_indices=True)
            near = distance <= RECEIVE_EDGE_VOXELS
        affine = first.affine_lps.copy()
        affine[:3, 3] = (first.affine_lps @ np.array([box[2].start, box[1].start, box[0].start, 1.0]))[:3]
        self.maps = []
        for item in maps:
            data = item.data[box] / self.scale
            if nearest is not None:
                data = np.where(near, data[tuple(nearest)], 0)
            self.maps.append(TissueMap(item.name, data.astype(np.complex64), affine, item.unit))

    @classmethod
    def from_files(cls, paths):
        return cls([load_tissue_map(path, "b1_minus", "", np.complex64) for path in paths])

    def __len__(self) -> int:
        return len(self.maps)

    @property
    def spacing_mm(self) -> float:
        return float(np.linalg.norm(self.maps[0].affine_lps[:3, :3], axis=0).min())

    def evaluate(self, points_world) -> np.ndarray:
        """Sensitivity of every coil at world points: complex [n, coils]; 0 outside the maps."""
        return np.stack([item.evaluate(points_world, 1.0) for item in self.maps], axis=1)


class BodyModel:
    """rho, T1, T2 and an optional delta-w map, each evaluated through its own Affine."""

    def __init__(self, rho: TissueMap, t1: TissueMap, t2: TissueMap, delta_w: Optional[TissueMap] = None,
                 b0: float = 3.0):
        self.rho, self.t1, self.t2, self.delta_w, self.b0 = rho, t1, t2, delta_w, float(b0)
        self._factors = {m.name: unit_factor(m.name, m.unit, self.b0) for m in (rho, t1, t2)}
        if delta_w is not None:
            self._factors["delta_w"] = unit_factor("delta_w", delta_w.unit, self.b0)

    @classmethod
    def from_files(cls, rho, t1, t2, delta_w=None, units: Optional[Mapping[str, str]] = None, b0: float = 3.0):
        u = {**DEFAULT_UNITS, **dict(units or {})}
        maps = {"rho": rho, "t1": t1, "t2": t2}
        missing = [f"body_model.{n}: required" for n, p in maps.items() if not p]
        if missing:
            raise ConfigurationError("; ".join(missing))
        return cls(*(load_tissue_map(p, n, u[n]) for n, p in maps.items()),
                   delta_w=load_tissue_map(delta_w, "delta_w", u["delta_w"]) if delta_w else None, b0=b0)

    def center(self) -> np.ndarray:
        """LPS position of the rho map's center voxel ``((Ni-1)/2, (Nj-1)/2, (Nk-1)/2)``."""
        nk, nj, ni = self.rho.data.shape
        return (self.rho.affine_lps @ np.array([(ni - 1) / 2.0, (nj - 1) / 2.0, (nk - 1) / 2.0, 1.0]))[:3]

    def evaluate(self, points_world) -> Dict[str, np.ndarray]:
        """Tissue at world points in internal units: ``rho`` (fraction, clipped at 0), ``t1``, ``t2`` (s), ``dw`` (rad/s).

        ``dw`` is exactly 0 when no delta-w map was given. No masking is applied here; see ``kept``.
        """
        pts = np.atleast_2d(np.asarray(points_world, dtype=np.float64))
        out = {"rho": np.maximum(self.rho.evaluate(pts, self._factors["rho"]), 0.0),
               "t1": self.t1.evaluate(pts, self._factors["t1"]),
               "t2": self.t2.evaluate(pts, self._factors["t2"]),
               "dw": (self.delta_w.evaluate(pts, self._factors["delta_w"]) if self.delta_w is not None
                      else np.zeros(len(pts)))}
        return out

    @staticmethod
    def kept(values: Mapping[str, np.ndarray]) -> np.ndarray:
        """Keep positive rho; reject nonfinite rho before masking and invalid tissue values among kept samples."""
        bad_rho = ~np.isfinite(values["rho"])
        if bad_rho.any():
            raise SimulationError(f"body model map rho: {int(bad_rho.sum())} candidate isochromat(s) are not finite")
        keep = values["rho"] > 0
        for name in ("t1", "t2", "dw", "rho"):
            bad = keep & ~np.isfinite(values[name])
            if bad.any():
                raise SimulationError(f"body model map {name}: {int(bad.sum())} kept isochromat(s) are not finite")
        for name in ("t1", "t2"):
            bad = keep & ~(values[name] > 0)
            if bad.any():
                raise SimulationError(f"body model map {name}: {int(bad.sum())} kept isochromat(s) have {name} <= 0 "
                                      f"(minimum {float(values[name][keep].min()):.6g} s)")
        return keep
