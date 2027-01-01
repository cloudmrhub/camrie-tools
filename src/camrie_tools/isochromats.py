"""Isochromat generation (v2): references, margins, the 12 Sampling_Methods, tissue values and Integration_Weights.

Conventions (DESIGN_V2.md sections 2, 4, 5):

* Positions are in millimetres. ``pos_acq_mm`` is the acquisition frame of a slice (readout, phase, slice) relative to the
  slice center; ``pos_world_mm`` is LPS. They are related by ``q = Rᵀ(w − c_k)`` (``AcquisitionGeometry``).
* A Reference_Voxel is an acquisition voxel (``sequence`` reference, clipped to the Simulation_Domain) or a body voxel
  (``body`` reference). Every per-voxel method draws points ``u`` in the unit cube of the voxel and maps them with the
  voxel's affine map ``p = origin + M u``; the Integration_Weight of a point is the volume of the region it represents.
* Weights are never renormalised: tissue masking removes isochromats (own interpolated rho <= 0) and their weight with them.
* ``rng = default_rng([seed, slice_index, method_index])`` makes the result independent of threads and ``parallel_slices``.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from camrie_tools.body_model import BodyModel, TissueMap
from camrie_tools.configuration import SAMPLING_METHODS
from camrie_tools.errors import ConfigurationError, SimulationError
from camrie_tools.geometry import AcquisitionGeometry, SimulationDomain

METHOD_IDS: Mapping[str, int] = {name: i for i, name in enumerate(SAMPLING_METHODS)}
POISSON_CANDIDATES = 30          # Bridson's k
VORONOI_RESOLUTIONS = (16, 24, 32, 48, 64)


# ═══════════════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True, eq=False)
class IsochromatSet:
    """The isochromats of one slice, after tissue masking.

    ``rho`` is the evaluated proton density (fraction), stored unchanged by the weight. ``weight_mm3`` is the Integration_Weight.
    The initial magnetization M0 of the backend phantom is ``rho * weight_mm3``, applied exactly once (``m0``).
    """

    pos_acq_mm: np.ndarray
    pos_world_mm: np.ndarray
    rho: np.ndarray
    t1_s: np.ndarray
    t2_s: np.ndarray
    dw_rad_s: np.ndarray
    weight_mm3: np.ndarray
    method_id: np.ndarray
    cell_id: np.ndarray
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rho)

    @property
    def m0(self) -> np.ndarray:
        return self.rho * self.weight_mm3

    def with_scaled_weights(self, factor: float) -> "IsochromatSet":
        return IsochromatSet(self.pos_acq_mm, self.pos_world_mm, self.rho, self.t1_s, self.t2_s, self.dw_rad_s,
                             self.weight_mm3 * factor, self.method_id, self.cell_id, self.provenance)

    def save(self, path) -> str:
        arrays = {name: getattr(self, name) for name in (
            "pos_acq_mm", "pos_world_mm", "rho", "t1_s", "t2_s", "dw_rad_s", "weight_mm3", "method_id", "cell_id")}
        np.savez(path, **arrays, **{f"provenance_{k}": np.array(str(v)) for k, v in self.provenance.items()})
        return str(path)


@dataclass
class _Candidates:
    """Positions (acquisition frame), weights and cell ids before tissue masking."""

    pos: np.ndarray
    weight: np.ndarray
    cell: np.ndarray


@dataclass
class _Voxels:
    """Reference voxels: unit-cube point ``u`` maps to ``origin + M @ u`` (acquisition frame)."""

    origin: np.ndarray          # (n, 3)
    M: np.ndarray               # (n, 3, 3)
    volume: np.ndarray          # (n,) mm^3 (clipped volume for the sequence reference)
    test_domain: bool           # body reference: keep or discard every point individually

    def __len__(self) -> int:
        return len(self.origin)

    def map(self, vi: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.origin[vi] + np.einsum("mij,mj->mi", self.M[vi], u)


@dataclass
class _Context:
    body: BodyModel
    geometry: AcquisitionGeometry
    k: int
    domain: SimulationDomain
    reference: str
    params: Mapping[str, Any]
    margin_mm: Tuple[float, float, float]
    _max_cache: Dict[str, float] = field(default_factory=dict)

    @property
    def center(self) -> np.ndarray:
        return self.geometry.slice_center(self.k)

    def to_world(self, acq: np.ndarray) -> np.ndarray:
        return self.geometry.acquisition_to_world(acq, self.k)

    def to_acq(self, world: np.ndarray) -> np.ndarray:
        return self.geometry.world_to_acquisition(world, self.k)

    def tissue(self, acq: np.ndarray) -> Dict[str, np.ndarray]:
        return self.body.evaluate(self.to_world(np.asarray(acq).reshape(-1, 3)))


# ═══════════════════════════════════════════════════════════════════════════════
# Reference voxels
# ═══════════════════════════════════════════════════════════════════════════════

def _sequence_voxels(ctx: _Context) -> _Voxels:
    """Acquisition lattice extended by ceil(margin/d) voxels per side; every voxel clipped to the Simulation_Domain."""
    g = ctx.geometry
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    nx, ny = g.matrix[1], g.matrix[0]
    half = np.asarray(ctx.domain.half_extents)
    axes = []
    for count, size, margin in ((nx, dx, ctx.margin_mm[0]), (ny, dy, ctx.margin_mm[1]), (1, t, ctx.margin_mm[2])):
        extra = math.ceil(margin / size - 1e-12)
        centers = (np.arange(-extra, count + extra) - (count - 1) / 2.0) * size
        axes.append((centers - size / 2.0, centers + size / 2.0))
    lo = np.stack(np.meshgrid(*[a[0] for a in axes], indexing="ij"), axis=-1).reshape(-1, 3)
    hi = np.stack(np.meshgrid(*[a[1] for a in axes], indexing="ij"), axis=-1).reshape(-1, 3)
    # id order: readout fastest would be i-major here; keep (readout, phase, slice) lexicographic
    lo, hi = np.maximum(lo, -half), np.minimum(hi, half)
    keep = np.all(hi > lo, axis=1)
    lo, hi = lo[keep], hi[keep]
    size = hi - lo
    M = np.zeros((len(lo), 3, 3))
    M[:, [0, 1, 2], [0, 1, 2]] = size
    return _Voxels(lo, M, np.prod(size, axis=1), test_domain=False)


def _body_voxels(ctx: _Context) -> _Voxels:
    """Body voxels (rho grid) whose parallelepiped may meet the domain. Centers do not depend on the acquisition rotation."""
    A = ctx.body.rho.affine_lps
    nk, nj, ni = ctx.body.rho.data.shape
    half = np.asarray(ctx.domain.half_extents)
    corners = np.array(list(itertools.product(*[(-h, h) for h in half])))
    index = (np.linalg.inv(A) @ np.c_[ctx.to_world(corners), np.ones(8)].T).T[:, :3]
    lo = np.maximum(np.floor(index.min(axis=0) - 1.0), 0).astype(int)
    hi = np.minimum(np.ceil(index.max(axis=0) + 1.0), [ni - 1, nj - 1, nk - 1]).astype(int)
    if np.any(hi < lo):
        return _Voxels(np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0), True)
    grids = np.meshgrid(*[np.arange(l, h + 1) for l, h in zip(lo, hi)], indexing="ij")
    idx = np.stack(grids, axis=-1).reshape(-1, 3).astype(float)          # (i, j, k)
    R = ctx.geometry.rotation()
    M = R.T @ A[:3, :3]
    corner_world = (A @ np.c_[idx - 0.5, np.ones(len(idx))].T).T[:, :3]  # voxel corner at index - 1/2
    origin = ctx.to_acq(corner_world)
    return _Voxels(origin, np.broadcast_to(M, (len(idx), 3, 3)), np.full(len(idx), abs(np.linalg.det(M))), True)


def _voxels(ctx: _Context) -> _Voxels:
    return _sequence_voxels(ctx) if ctx.reference == "sequence" else _body_voxels(ctx)


def _emit(ctx: _Context, vox: _Voxels, vi: np.ndarray, u: np.ndarray, wfrac: np.ndarray) -> _Candidates:
    """Map unit-cube points of voxels ``vi`` into the acquisition frame; body points are kept individually."""
    pos = vox.map(vi, u)
    weight = vox.volume[vi] * wfrac
    if vox.test_domain:
        keep = ctx.domain.contains(pos)
        pos, weight, vi = pos[keep], weight[keep], vi[keep]
    return _Candidates(pos, weight, vi.astype(np.int64))


def _concat(parts: Sequence[_Candidates]) -> _Candidates:
    parts = [p for p in parts if len(p.weight)]
    if not parts:
        return _Candidates(np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64))
    return _Candidates(np.concatenate([p.pos for p in parts]), np.concatenate([p.weight for p in parts]),
                       np.concatenate([p.cell for p in parts]))


# ═══════════════════════════════════════════════════════════════════════════════
# Unit-cube patterns
# ═══════════════════════════════════════════════════════════════════════════════

def _regular_pattern(sub: Sequence[int]) -> np.ndarray:
    a, b, c = (int(s) for s in sub)
    grid = np.stack(np.meshgrid(np.arange(a), np.arange(b), np.arange(c), indexing="ij"), axis=-1).reshape(-1, 3)
    return (grid + 0.5) / np.array([a, b, c])


def _radical_inverse(index: np.ndarray, base: int) -> np.ndarray:
    result, f, i = np.zeros(len(index)), 1.0 / base, index.astype(np.int64).copy()
    while np.any(i > 0):
        result += f * (i % base)
        i //= base
        f /= base
    return result


def halton_235(n: int) -> np.ndarray:
    """The first ``n`` points (index 1..n) of the unscrambled Halton sequence in bases 2, 3, 5."""
    index = np.arange(1, n + 1)
    return np.stack([_radical_inverse(index, b) for b in (2, 3, 5)], axis=1)


_CORNER_OFFSETS = np.array(list(itertools.product((-0.25, 0.25), repeat=3)))


def boundary_pattern(n: int) -> np.ndarray:
    """Center, then the 6 face, 12 edge and 8 corner points at ±1/4 from the center, then deterministic Halton points."""
    face = [np.eye(3)[a] * s * 0.25 for a in range(3) for s in (-1, 1)]
    edge = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                v = np.zeros(3)
                v[a], v[b] = s1 * 0.25, s2 * 0.25
                edge.append(v)
    ordered = [np.zeros(3)] + face + edge + list(_CORNER_OFFSETS)
    base = 0.5 + np.array(ordered)
    if n <= len(base):
        return base[:n]
    return np.vstack([base, halton_235(n - len(base))])


_VORONOI_CACHE: Dict[Tuple[int, bytes], np.ndarray] = {}


def voronoi_fractions(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Volume fractions of the unit cube owned by each point (discrete Voronoi in the physical metric ``M``).

    The cube is sampled on an m^3 lattice (m grows until every point owns a sub-cell); the fractions sum to exactly 1.
    """
    n = len(points)
    if n == 1:
        return np.ones(1)
    key = (n, np.round(np.asarray(M, dtype=float), 9).tobytes() + points.tobytes())
    if key in _VORONOI_CACHE:
        return _VORONOI_CACHE[key]
    tree = cKDTree(points @ M.T)
    counts = np.zeros(n)
    for m in VORONOI_RESOLUTIONS:
        axis = (np.arange(m) + 0.5) / m
        cells = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        counts = np.bincount(tree.query(cells @ M.T)[1], minlength=n).astype(float)
        if np.all(counts > 0):
            break
    counts = np.where(counts > 0, counts, 0.5)  # a point that owns no sub-cell still has a small positive volume
    fractions = counts / counts.sum()
    _VORONOI_CACHE[key] = fractions
    return fractions


def _cube_rotations() -> np.ndarray:
    """The 24 proper rotations of the cube as signed permutation matrices (determinant +1)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, s) in enumerate(zip(perm, signs)):
                m[row, col] = s
            if np.linalg.det(m) > 0:
                out.append(m)
    return np.array(out)


CUBE_ROTATIONS = _cube_rotations()
_BELOW_ONE = np.nextafter(1.0, 0.0)


def _qmc_points(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """One scrambled Halton or Sobol set of ``n`` points shared by all voxels (``random_base2`` when n = 2^m)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "halton":
            return qmc.Halton(d=3, scramble=True, seed=rng).random(n)
        engine = qmc.Sobol(d=3, scramble=True, seed=rng)
        m = int(round(math.log2(n)))
        return engine.random_base2(m) if 2 ** m == n else engine.random(n)


# ═══════════════════════════════════════════════════════════════════════════════
# Criteria and domain maxima
# ═══════════════════════════════════════════════════════════════════════════════

def _domain_max(ctx: _Context, name: str) -> float:
    """Maximum of a map over the Simulation_Domain: over its own voxel centers inside the domain and the domain corners."""
    if name in ctx._max_cache:
        return ctx._max_cache[name]
    m: TissueMap = getattr(ctx.body, name)
    factor = ctx.body._factors[name]
    half = np.asarray(ctx.domain.half_extents)
    corners = np.array(list(itertools.product(*[(-h, h) for h in half])))
    best = float(np.max(m.evaluate(ctx.to_world(corners), factor)))
    index = (np.linalg.inv(m.affine_lps) @ np.c_[ctx.to_world(corners), np.ones(8)].T).T[:, :3]
    shape = np.array(m.data.shape[::-1])
    lo = np.maximum(np.floor(index.min(axis=0)), 0).astype(int)
    hi = np.minimum(np.ceil(index.max(axis=0)), shape - 1).astype(int)
    if np.all(hi >= lo):
        grids = np.meshgrid(*[np.arange(l, h + 1) for l, h in zip(lo, hi)], indexing="ij")
        idx = np.stack(grids, axis=-1).reshape(-1, 3)
        world = (m.affine_lps @ np.c_[idx, np.ones(len(idx))].T).T[:, :3]
        inside = ctx.domain.contains(ctx.to_acq(world))
        if inside.any():
            sel = idx[inside]
            best = max(best, float(np.max(m.data[sel[:, 2], sel[:, 1], sel[:, 0]] * factor)))
    if name == "rho":
        best = max(best, 0.0)
    ctx._max_cache[name] = best
    return best


def _contrast(values: np.ndarray, maximum: float) -> np.ndarray:
    """(max - min over the last axis) / maximum; 0 where the map is identically zero over the domain."""
    return (values.max(axis=-1) - values.min(axis=-1)) / maximum if maximum > 0 else np.zeros(values.shape[:-1])


def _corner_tissue(ctx: _Context, origin: np.ndarray, M: np.ndarray) -> Dict[str, np.ndarray]:
    """Tissue at the 8 corners (and nothing else) of voxels given by ``origin`` and ``M``: arrays (n, 8)."""
    corners = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
    pts = origin[:, None, :] + np.einsum("nij,cj->nci", M, corners)
    values = ctx.tissue(pts.reshape(-1, 3))
    return {k: v.reshape(len(origin), 8) for k, v in values.items()}


def edge_criterion(ctx: _Context, origin: np.ndarray, M: np.ndarray, maps: Sequence[str] = ("rho", "t1", "t2"),
                   extra_center: bool = False) -> np.ndarray:
    """``max over maps of (max - min of the map at the 8 corners [and the center]) / max over the domain``."""
    values = _corner_tissue(ctx, origin, M)
    out = np.zeros(len(origin))
    for name in maps:
        v = values[name]
        if extra_center:
            center = origin + np.einsum("nij,j->ni", M, np.full(3, 0.5))
            v = np.concatenate([v, ctx.tissue(center)[name][:, None]], axis=1)
        out = np.maximum(out, _contrast(v, _domain_max(ctx, name)))
    return out


def gradient_criterion(ctx: _Context, origin: np.ndarray, M: np.ndarray) -> np.ndarray:
    """``||grad rho(center)|| * ||voxel diagonal|| / max rho``, central differences with half-voxel steps along the axes."""
    maximum = _domain_max(ctx, "rho")
    if maximum <= 0:
        return np.zeros(len(origin))
    grad_sq = np.zeros(len(origin))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = 0.5
        plus = origin + np.einsum("nij,j->ni", M, 0.5 + step)
        minus = origin + np.einsum("nij,j->ni", M, 0.5 - step)
        h = np.linalg.norm(M[:, :, axis], axis=1)
        grad_sq += ((ctx.tissue(plus)["rho"] - ctx.tissue(minus)["rho"]) / h) ** 2
    diagonal = np.linalg.norm(np.einsum("nij,j->ni", M, np.ones(3)), axis=1)
    return np.sqrt(grad_sq) * diagonal / maximum


# ═══════════════════════════════════════════════════════════════════════════════
# Methods: per reference voxel
# ═══════════════════════════════════════════════════════════════════════════════

def _equal_count(vox: _Voxels, patterns: np.ndarray, wfrac: float, per_voxel_u: Optional[np.ndarray] = None):
    n, m = len(vox), len(patterns)
    vi = np.repeat(np.arange(n), m)
    u = np.tile(patterns, (n, 1)) if per_voxel_u is None else per_voxel_u.reshape(-1, 3)
    return vi, u, np.full(len(vi), wfrac)


def _cells_spec(p: Mapping[str, Any]):
    return ("spacing", tuple(p["spacing_mm"])) if "spacing_mm" in p else ("subdivisions", tuple(p["subdivisions"]))


def _per_voxel(ctx: _Context, name: str, rng: np.random.Generator) -> _Candidates:
    vox = _voxels(ctx)
    n = len(vox)
    p = ctx.params
    if n == 0:
        return _concat([])
    if name in ("regular", "stratified"):
        a, b, c = p["subdivisions"]
        cells = _regular_pattern((a, b, c))
        if name == "regular":
            vi, u, w = _equal_count(vox, cells, 1.0 / len(cells))
        else:
            jitter = float(p.get("jitter", 1.0))
            sub = np.array([a, b, c])
            lower = np.floor(cells * sub)                      # cell indices
            r = rng.random((n, len(cells), 3)) - 0.5
            u = (lower[None] + 0.5 + jitter * r) / sub
            u = np.minimum(u, _BELOW_ONE)
            vi, u, w = _equal_count(vox, cells, 1.0 / len(cells), u)
        return _emit(ctx, vox, vi, u, w)
    if name in ("random", "halton", "sobol", "sobol_rotated"):
        count = int(p["samples_per_voxel"])
        if name == "random":
            u = rng.random((n, count, 3))
            vi, u, w = _equal_count(vox, np.zeros((count, 3)), 1.0 / count, u)
        else:
            base = _qmc_points("halton" if name == "halton" else "sobol", count, rng)
            if name == "sobol_rotated":
                rot = CUBE_ROTATIONS[rng.integers(0, len(CUBE_ROTATIONS), size=n)]
                u = np.einsum("nij,cj->nci", rot, base - 0.5) + 0.5
                u = np.clip(u, 0.0, _BELOW_ONE)              # half-open: stay inside the generating cell
                vi, u, w = _equal_count(vox, base, 1.0 / count, u)
            else:
                vi, u, w = _equal_count(vox, base, 1.0 / count)
        return _emit(ctx, vox, vi, u, w)
    # data-dependent counts
    if name == "voxel_center_boundary_refine":
        corners = _corner_tissue(ctx, vox.origin, vox.M)["rho"]
        boundary = (corners <= 0).any(axis=1) & (corners > 0).any(axis=1)
        parts = []
        interior = np.flatnonzero(~boundary)
        parts.append(_emit(ctx, vox, interior, np.full((len(interior), 3), 0.5), np.ones(len(interior))))
        bidx = np.flatnonzero(boundary)
        count = int(p["boundary_samples"])
        pattern = boundary_pattern(count)
        if len(bidx):
            keys = np.round(vox.M[bidx].reshape(len(bidx), 9), 9)
            _, inverse = np.unique(keys, axis=0, return_inverse=True)
            for group in np.unique(inverse):
                members = bidx[inverse.ravel() == group]
                frac = voronoi_fractions(pattern, vox.M[members[0]])
                parts.append(_emit(ctx, vox, np.repeat(members, count), np.tile(pattern, (len(members), 1)),
                                   np.tile(frac, len(members))))
        return _concat(parts)
    # adaptive_edge, adaptive_rho, importance_grad
    if name == "adaptive_edge":
        crit = edge_criterion(ctx, vox.origin, vox.M)
    elif name == "adaptive_rho":
        crit = edge_criterion(ctx, vox.origin, vox.M, maps=("rho",))
    else:
        crit = gradient_criterion(ctx, vox.origin, vox.M)
    refined = crit > float(p["refine_threshold"])
    parts = []
    for mask, count in ((~refined, int(p["base_samples"])), (refined, int(p["refined_samples"]))):
        members = np.flatnonzero(mask)
        if not len(members):
            continue
        pattern = np.full((1, 3), 0.5) if count == 1 else halton_235(count)
        parts.append(_emit(ctx, vox, np.repeat(members, count), np.tile(pattern, (len(members), 1)),
                           np.full(len(members) * count, 1.0 / count)))
    return _concat(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# Methods: spacing_mm lattices (regular, stratified)
# ═══════════════════════════════════════════════════════════════════════════════

def _lattice_axis(length: float, spacing: float, lo: float, hi: float):
    """Lattice of ``n = ceil(L/s)`` points at ``(i - (n-1)/2) s`` over an extent ``[-L/2, L/2]``; the points whose
    cell may meet ``[lo, hi]``. Returns centers and the cell extents clipped to ``[-L/2, L/2]``."""
    n = max(int(math.ceil(length / spacing - 1e-12)), 1)
    centers = (np.arange(n) - (n - 1) / 2.0) * spacing
    keep = (centers + spacing / 2 > lo) & (centers - spacing / 2 < hi)
    centers = centers[keep]
    return centers, np.maximum(centers - spacing / 2, -length / 2), np.minimum(centers + spacing / 2, length / 2)


def _spacing_lattice(ctx: _Context, name: str, rng: np.random.Generator) -> _Candidates:
    s = np.asarray(ctx.params["spacing_mm"], dtype=float)
    jitter = float(ctx.params.get("jitter", 1.0))
    if ctx.reference == "sequence":
        half = np.asarray(ctx.domain.half_extents)
        axes = [_lattice_axis(2 * h, sp, -h, h) for h, sp in zip(half, s)]
        factor = 1.0
    else:
        A = ctx.body.rho.affine_lps
        nk, nj, ni = ctx.body.rho.data.shape
        d = np.linalg.norm(A[:3, :3], axis=0)
        length = np.array([ni, nj, nk]) * d
        center_index = (np.array([ni, nj, nk]) - 1) / 2.0
        half = np.asarray(ctx.domain.half_extents)
        corners = np.array(list(itertools.product(*[(-h, h) for h in half])))
        index = (np.linalg.inv(A) @ np.c_[ctx.to_world(corners), np.ones(8)].T).T[:, :3]
        coord = (index - center_index) * d
        axes = [_lattice_axis(length[a], s[a], coord[:, a].min() - s[a], coord[:, a].max() + s[a]) for a in range(3)]
        factor = abs(np.linalg.det(A[:3, :3])) / float(np.prod(d))
    grids = [np.meshgrid(*[ax[i] for ax in axes], indexing="ij") for i in range(3)]
    centers = np.stack([g.reshape(-1) for g in grids[0]], axis=1)
    lo = np.stack([g.reshape(-1) for g in grids[1]], axis=1)
    hi = np.stack([g.reshape(-1) for g in grids[2]], axis=1)
    size = hi - lo
    ok = np.all(size > 0, axis=1)
    centers, lo, hi, size = centers[ok], lo[ok], hi[ok], size[ok]
    if name == "stratified":
        pos = (lo + hi) / 2.0 + jitter * (rng.random(centers.shape) - 0.5) * size
    else:
        pos = centers                     # the lattice point stays fixed even when its cell is clipped
    weight = np.prod(size, axis=1) * factor
    if ctx.reference == "body":
        index = center_index + pos / d
        pos = ctx.to_acq((A @ np.c_[index, np.ones(len(index))].T).T[:, :3])
        keep = ctx.domain.contains(pos)
        pos, weight = pos[keep], weight[keep]
    return _Candidates(pos, weight, np.arange(len(weight), dtype=np.int64))


# ═══════════════════════════════════════════════════════════════════════════════
# Methods: domain level (poisson_disk, octree_adaptive)
# ═══════════════════════════════════════════════════════════════════════════════

def poisson_points(rng: np.random.Generator, half: np.ndarray, r: float) -> np.ndarray:
    """Bridson (k = 30) over the box ``[-half, half]``, then a fill pass over a lattice of spacing <= r that adds every
    probe at distance >= r from all samples. Every pair is >= r apart and every location is within 2r of a sample."""
    extent = 2 * half
    cell = r / math.sqrt(3.0)
    dims = np.maximum(np.ceil(extent / cell).astype(int), 1)
    grid = -np.ones(dims, dtype=np.int64)
    pts: List[np.ndarray] = []

    def cell_of(p):
        return np.minimum(((p + half) / cell).astype(int), dims - 1)

    def far_enough(p):
        c = cell_of(p)
        lo, hi = np.maximum(c - 2, 0), np.minimum(c + 3, dims)
        near = grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].ravel()
        near = near[near >= 0]
        if not len(near):
            return True
        return bool(np.all(np.linalg.norm(np.asarray(pts)[near] - p, axis=1) >= r))

    def add(p):
        pts.append(p)
        grid[tuple(cell_of(p))] = len(pts) - 1

    first = rng.random(3) * extent - half
    add(first)
    active = [0]
    while active:
        at = int(rng.integers(len(active)))
        origin = pts[active[at]]
        found = False
        for _ in range(POISSON_CANDIDATES):
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            cand = origin + direction * r * (1.0 + rng.random())
            if np.all(np.abs(cand) <= half) and far_enough(cand):
                add(cand)
                active.append(len(pts) - 1)
                found = True
                break
        if not found:
            active[at] = active[-1]
            active.pop()
    n_probe = np.maximum(np.ceil(extent / r - 1e-12).astype(int), 1)
    axes = [(np.arange(n) + 0.5) / n * e - h for n, e, h in zip(n_probe, extent, half)]
    probes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    for p in probes[rng.permutation(len(probes))]:
        if far_enough(p):
            add(p)
    return np.asarray(pts)


def poisson_weights(samples: np.ndarray, half: np.ndarray, r: float) -> np.ndarray:
    """Volume of the discrete Voronoi region of each sample on a lattice of spacing <= r/2 that tiles the domain."""
    extent = 2 * half
    n = np.maximum(np.ceil(extent / (r / 2.0) - 1e-12).astype(int), 1)
    size = extent / n
    axes = [(np.arange(c) + 0.5) * s - h for c, s, h in zip(n, size, half)]
    cells = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    owner = cKDTree(samples).query(cells)[1]
    return np.bincount(owner, minlength=len(samples)) * float(np.prod(size))


def _poisson(ctx: _Context, rng: np.random.Generator) -> _Candidates:
    r = float(ctx.params["min_distance_mm"])
    half = np.asarray(ctx.domain.half_extents)
    pts = poisson_points(rng, half, r)
    return _Candidates(pts, poisson_weights(pts, half, r), np.arange(len(pts), dtype=np.int64))


def octree_leaves(ctx: _Context) -> _Candidates:
    """Cubic root cells of ``max_cell_mm`` tile the domain (symmetric, clipped); a cell splits into 8 while its criterion
    exceeds the threshold and its child edge stays >= ``min_cell_mm``. One point per leaf at the clipped centroid, w = V_c."""
    p = ctx.params
    e0, e_min, tau = float(p["max_cell_mm"]), float(p["min_cell_mm"]), float(p["refine_threshold"])
    half = np.asarray(ctx.domain.half_extents)
    axes = []
    for h in half:
        n = max(int(math.ceil(2 * h / e0 - 1e-12)), 1)
        axes.append((np.arange(n) - (n - 1) / 2.0) * e0)
    centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    edge, depth = e0, 0
    leaves_pos, leaves_w, leaves_depth, leaves_edge = [], [], [], []
    while len(centers):
        lo, hi = np.maximum(centers - edge / 2, -half), np.minimum(centers + edge / 2, half)
        ok = np.all(hi > lo, axis=1)
        centers, lo, hi = centers[ok], lo[ok], hi[ok]
        if not len(centers):
            break
        M = np.zeros((len(lo), 3, 3))
        M[:, [0, 1, 2], [0, 1, 2]] = hi - lo
        criterion = edge_criterion(ctx, lo, M, extra_center=True)
        split = (criterion > tau) & (edge / 2.0 >= e_min - 1e-12)
        keep = ~split
        leaves_pos.append((lo[keep] + hi[keep]) / 2.0)
        leaves_w.append(np.prod(hi[keep] - lo[keep], axis=1))
        leaves_depth.append(np.full(int(keep.sum()), depth))
        leaves_edge.append(np.full(int(keep.sum()), edge))
        offsets = np.array(list(itertools.product((-0.25, 0.25), repeat=3))) * edge
        centers = (centers[split][:, None, :] + offsets[None]).reshape(-1, 3)
        edge, depth = edge / 2.0, depth + 1
    pos, w = np.concatenate(leaves_pos), np.concatenate(leaves_w)
    cand = _Candidates(pos, w, np.concatenate(leaves_depth).astype(np.int64))
    cand.leaf_edge = np.concatenate(leaves_edge)  # type: ignore[attr-defined]
    return cand


def _octree(ctx: _Context, rng: np.random.Generator) -> _Candidates:
    return octree_leaves(ctx)


# ═══════════════════════════════════════════════════════════════════════════════
# Generation
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_candidates(ctx: _Context, name: str, rng: np.random.Generator) -> _Candidates:
    if name == "poisson_disk":
        return _poisson(ctx, rng)
    if name == "octree_adaptive":
        return _octree(ctx, rng)
    if name in ("regular", "stratified") and "spacing_mm" in ctx.params:
        return _spacing_lattice(ctx, name, rng)
    return _per_voxel(ctx, name, rng)


AUTO = "auto"


def resolve_margin_mm(margin_mm, slice_thickness_mm: float) -> Tuple[float, float, float]:
    """The margin in mm along readout, phase, slice. ``auto`` is half a slice thickness on each side of the slice.

    A real pulse also excites some tissue just outside the nominal slice. With ``auto`` the simulated slab reaches one
    slice thickness to both sides of the slice center, as in the reference simulations of the mtrk sequences.
    """
    if isinstance(margin_mm, str) and margin_mm == AUTO:
        return (0.0, 0.0, 0.5 * float(slice_thickness_mm))
    return tuple(float(m) for m in margin_mm)
MAX_PHASE_CYCLES_PER_STEP = 0.5   # a lattice with k·d above this aliases (at k·d = 1 every point has the same phase)
MIN_AUTO_SPACING_MM = 0.05        # floor of the automatic spacing: finer lattices are not practical
SPOILED_T2_MS = 100.0             # typical tissue; fluid keeps its signal longer and may still show faint copies
MAX_RETURNING_SIGNAL = 0.01       # part of the spoiled signal the automatic spacing accepts
WARN_RETURNING_SIGNAL = 0.10
_AXES = ("readout", "phase", "slice")


def auto_spacing_mm(k_extent_per_m: Sequence[float], voxel_mm: Sequence[float],
                    scale: Sequence[float] = (1.0, 1.0, 1.0)) -> List[float]:
    """Spacing (mm) per axis (readout, phase, slice) for ``spacing_mm: auto``.

    ``d = min(0.5 / k_max, cap)``: the phase ``2π·k·d`` advanced between neighbouring points stays below half a cycle at
    the largest gradient moment ``k_max`` of the sequence on that axis, and the points still resolve the voxel (at least
    two per in-plane voxel, four per slice thickness). ``voxel_mm`` is (dx, dy, slice thickness). ``scale`` multiplies
    the result per axis (``auto_scale``): above 1 gives fewer points and may alias again.
    """
    caps = (voxel_mm[0] / 2.0, voxel_mm[1] / 2.0, voxel_mm[2] / 4.0)
    out = []
    for k, cap, factor in zip(k_extent_per_m, caps, scale):
        wanted = MAX_PHASE_CYCLES_PER_STEP / (k * 1e-3) if k > 0 else cap
        out.append(max(min(wanted, cap), MIN_AUTO_SPACING_MM) * float(factor))
    return out


def returning_signal(spacing_mm: Sequence[float], voxel_mm: Sequence[float], repetition: Mapping[str, Any]) -> float:
    """Largest part of the spoiled signal which a lattice wrongly brings back after some repetitions (0 to 1).

    A repetition leaves ``moment_per_m`` on the isochromats. After n repetitions the points of a lattice are in phase
    again when n·k·d is a whole number on all three axes together. Close to that, the distance from the whole number is
    a remaining moment, which a voxel with soft edges (a Gaussian as wide as the voxel at half height) averages out. The
    signal decays with T2 (SPOILED_T2_MS) in the meantime.
    """
    interval = float(repetition["interval_ms"])
    n = np.arange(1, max(int(4.0 * SPOILED_T2_MS / interval), 1) + 1)
    exponent, false = n * interval / SPOILED_T2_MS, np.zeros(n.size, dtype=bool)
    for d, extent, k in zip(spacing_mm, voxel_mm, repetition["moment_per_m"]):
        turns = n * k * 1e-3 * d
        whole = np.rint(turns)
        exponent = exponent + (np.pi * extent * (turns - whole) / d) ** 2 / (4.0 * math.log(2.0))
        false |= whole != 0                                     # without a whole turn the signal is not an error of the grid
    return float(np.max(np.where(false, np.exp(-exponent), 0.0)))


def spoiling_spacing_mm(spacing_mm: Sequence[float], voxel_mm: Sequence[float], repetition: Mapping[str, Any]) -> List[float]:
    """The lattice with the fewest points, not coarser than ``spacing_mm``, which keeps spoiled signal away."""
    steps = [np.arange(1.0, 0.09, -0.03) if abs(k) > 0 else np.ones(1) for k in repetition["moment_per_m"]]
    scales = np.stack(np.meshgrid(*steps, indexing="ij"), -1).reshape(-1, 3)
    for scale in scales[np.argsort(-scales.prod(1), kind="stable")]:
        candidate = [max(float(d * s), MIN_AUTO_SPACING_MM) for d, s in zip(spacing_mm, scale)]
        if returning_signal(candidate, voxel_mm, repetition) <= MAX_RETURNING_SIGNAL:
            return candidate
    return [max(0.1 * float(d), MIN_AUTO_SPACING_MM) if abs(k) > 0 else float(d)
            for d, k in zip(spacing_mm, repetition["moment_per_m"])]


def lattice_spacing_mm(methods: Sequence[str], parameters: Mapping[str, Any], voxel_mm: Sequence[float]) -> Optional[List[float]]:
    """Spacing of the coherent lattice the methods produce, or None when they produce none (random methods, a jittered
    ``stratified`` lattice, adaptive methods). ``regular`` and a ``stratified`` lattice with little jitter are coherent."""
    coherent = "regular" in methods or ("stratified" in methods and float(parameters.get("jitter", 1.0)) < 0.25)
    if not coherent:
        return None
    if "spacing_mm" in parameters and parameters["spacing_mm"] != AUTO:
        return [float(v) for v in parameters["spacing_mm"]]
    if "subdivisions" in parameters:
        return [v / float(n) for v, n in zip(voxel_mm, parameters["subdivisions"])]
    return None


def aliasing_warnings(methods: Sequence[str], parameters: Mapping[str, Any], k_extent_per_m: Sequence[float],
                      voxel_mm: Sequence[float], repetition: Optional[Mapping[str, Any]] = None) -> List[str]:
    """One message per axis whose lattice spacing is too coarse for the sequence's largest gradient moment, and one if the
    lattice falls back in phase after some repetitions (``returning_signal``)."""
    spacing = lattice_spacing_mm(methods, parameters, voxel_mm)
    if spacing is None:
        return []
    messages = []
    for axis, d, k in zip(_AXES, spacing, k_extent_per_m):
        cycles = k * d * 1e-3
        if cycles > MAX_PHASE_CYCLES_PER_STEP + 1e-9:
            messages.append(
                f"{axis} axis: the {d:.3g} mm point spacing advances the phase by {cycles:.2f} cycles per point at the "
                f"sequence's largest gradient moment ({k:.0f} 1/m); above {MAX_PHASE_CYCLES_PER_STEP} the lattice aliases, "
                f"dephased (spoiled) signal re-appears and shows as ghosting. Use spacing_mm 'auto' "
                f"(about {max(MAX_PHASE_CYCLES_PER_STEP / (k * 1e-3), MIN_AUTO_SPACING_MM):.3g} mm here), a finer spacing, "
                f"or a jittered/random method.")
    returning = returning_signal(spacing, voxel_mm, repetition) if repetition else 0.0
    if returning > WARN_RETURNING_SIGNAL:
        messages.append(
            f"up to {100 * returning:.0f} % of the spoiled signal comes back after some repetitions, because the points of "
            f"this grid turn by whole cycles together; it shows as copies of the object. Use spacing_mm 'auto' or a finer spacing.")
    return messages


def resolve_auto_spacing(parameters: Mapping[str, Any], k_extent_per_m: Sequence[float], voxel_mm: Sequence[float],
                         repetition: Optional[Mapping[str, Any]] = None):
    """Replace ``spacing_mm: auto`` by the numbers; returns ``(parameters, report)`` (``report`` is None without auto)."""
    if parameters.get("spacing_mm") != AUTO:
        return parameters, None
    scale = tuple(parameters.get("auto_scale", (1.0, 1.0, 1.0)))
    spacing = auto_spacing_mm(k_extent_per_m, voxel_mm)
    if repetition:
        spacing = spoiling_spacing_mm(spacing, voxel_mm, repetition)
    spacing = [d * float(factor) for d, factor in zip(spacing, scale)]
    report = {"spacing_mm": spacing, "k_max_per_m": [float(k) for k in k_extent_per_m], "axes": list(_AXES),
              "auto_scale": list(scale),
              "rule": f"d = min({MAX_PHASE_CYCLES_PER_STEP} / k_max, readout/phase voxel / 2, slice thickness / 4), "
                      f"at least {MIN_AUTO_SPACING_MM} mm, times auto_scale; finer if a repetition leaves a moment on the "
                      f"isochromats, so that at most {MAX_RETURNING_SIGNAL:.0%} of the spoiled signal comes back"}
    if repetition:
        report["repetition"] = dict(repetition)
        report["returning_signal"] = returning_signal(spacing, voxel_mm, repetition)
    resolved = {key: value for key, value in parameters.items() if key != "auto_scale"}
    return {**resolved, "spacing_mm": tuple(spacing)}, report


def check_parameters_fit(parameters: Mapping[str, Any], domain_extents: Sequence[float]) -> None:
    """Parameter ranges that depend on the Simulation_Domain (``spacing_mm`` <= extent, ``min_distance_mm`` <= min extent)."""
    problems = []
    if "spacing_mm" in parameters and parameters["spacing_mm"] != AUTO:
        for axis, (s, e) in enumerate(zip(parameters["spacing_mm"], domain_extents)):
            if s > e:
                problems.append(f"isochromats.parameters.spacing_mm[{axis}]: {s} exceeds the domain extent {e:.6g} mm")
    if "min_distance_mm" in parameters and parameters["min_distance_mm"] > min(domain_extents):
        problems.append(f"isochromats.parameters.min_distance_mm: {parameters['min_distance_mm']} exceeds the smallest "
                        f"domain extent {min(domain_extents):.6g} mm")
    if problems:
        raise ConfigurationError("; ".join(problems))


def generate_isochromats(body: BodyModel, geometry: AcquisitionGeometry, k: int, *, reference: str,
                         methods: Sequence[str], parameters: Mapping[str, Any],
                         margin_mm: Sequence[float] = (0.0, 0.0, 0.0), seed: int = 0) -> IsochromatSet:
    """Isochromats of slice ``k``: candidates of every method, tissue evaluated at each own position, own rho > 0 kept.

    A list of K >= 2 methods concatenates the K sets with every weight multiplied by 1/K, so the total volume and the total
    magnetization are conserved. Raises SimulationError (before any simulation) for non-finite or non-positive tissue.
    """
    if reference == "body" and any(m in ("poisson_disk", "octree_adaptive") for m in methods):
        raise ConfigurationError("poisson_disk and octree_adaptive support only reference 'sequence'")
    domain = SimulationDomain.for_slice(geometry, k, tuple(margin_mm))
    ctx = _Context(body, geometry, k, domain, reference, parameters, tuple(float(m) for m in margin_mm))
    check_parameters_fit(parameters, [2 * h for h in domain.half_extents])
    parts = []
    candidate_count, candidate_weight = 0, 0.0
    for method_index, name in enumerate(methods):
        rng = np.random.default_rng([int(seed), int(k), method_index])
        cand = _generate_candidates(ctx, name, rng)
        if not (np.all(np.isfinite(cand.weight)) and np.all(cand.weight > 0)):
            raise SimulationError(f"{name}: an Integration_Weight is not finite and positive")
        candidate_count += len(cand.weight)
        candidate_weight += float(cand.weight.sum()) / len(methods)
        world = ctx.to_world(cand.pos)
        values = body.evaluate(world)
        keep = body.kept(values)
        weight = cand.weight[keep] / (len(methods) if len(methods) > 1 else 1)
        parts.append((cand.pos[keep], world[keep], values["rho"][keep], values["t1"][keep], values["t2"][keep],
                      values["dw"][keep], weight, np.full(int(keep.sum()), METHOD_IDS[name], dtype=np.uint8),
                      cand.cell[keep]))
    cat = [np.concatenate([p[i] for p in parts]) if parts else np.zeros(0) for i in range(9)]
    return IsochromatSet(cat[0].reshape(-1, 3), cat[1].reshape(-1, 3), cat[2], cat[3], cat[4], cat[5], cat[6],
                         cat[7].astype(np.uint8), cat[8].astype(np.int64),
                         {"reference": reference, "methods": list(methods), "parameters": dict(parameters),
                          "seed": int(seed), "slice_index": int(k), "margin_mm": list(margin_mm),
                          "candidate_count": candidate_count, "candidate_weight_mm3": candidate_weight})


def estimate_candidates(body: BodyModel, geometry: AcquisitionGeometry, *, reference: str, methods: Sequence[str],
                        parameters: Mapping[str, Any], margin_mm: Sequence[float] = (0.0, 0.0, 0.0)) -> Optional[int]:
    """Approximate number of candidates one slice generates before tissue masking (used to plan memory).

    Known for the regular and stratified lattices and the per-voxel methods; ``None`` for the adaptive ones, whose
    count depends on the tissue.
    """
    if parameters.get("spacing_mm") == AUTO:
        return None                       # the spacing is chosen from the sequence by resolve_auto_spacing
    domain = SimulationDomain.for_slice(geometry, 0, tuple(float(m) for m in margin_mm))
    extent = np.array([2.0 * h for h in domain.half_extents])
    if reference == "sequence":
        voxel = np.array([geometry.fov_mm[0] / geometry.matrix[1], geometry.fov_mm[1] / geometry.matrix[0],
                          geometry.slice_thickness_mm])
        voxels = float(np.prod(np.ceil(extent / voxel - 1e-9)))
    else:
        voxels = domain.volume / abs(float(np.linalg.det(body.rho.affine_lps[:3, :3])))
    total = 0.0
    for name in methods:
        if name in ("regular", "stratified") and "spacing_mm" in parameters:
            total += float(np.prod(np.ceil(extent / np.asarray(parameters["spacing_mm"], dtype=float) - 1e-9)))
        elif name in ("regular", "stratified"):
            total += voxels * float(np.prod(parameters.get("subdivisions", (1, 1, 1))))
        elif name in ("random", "halton", "sobol", "sobol_rotated"):
            total += voxels * float(parameters.get("samples_per_voxel", 8))
        else:
            return None
    return int(total)


def generate_candidates(body: BodyModel, geometry: AcquisitionGeometry, k: int, *, reference: str, method: str,
                        parameters: Mapping[str, Any], margin_mm: Sequence[float] = (0.0, 0.0, 0.0), seed: int = 0,
                        method_index: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidates of one method before tissue masking: ``(pos_acq_mm, weight_mm3, cell_id)`` (used by tests and tools)."""
    domain = SimulationDomain.for_slice(geometry, k, tuple(margin_mm))
    ctx = _Context(body, geometry, k, domain, reference, parameters, tuple(float(m) for m in margin_mm))
    cand = _generate_candidates(ctx, method, np.random.default_rng([int(seed), int(k), method_index]))
    return cand.pos, cand.weight, cand.cell


def write_phantom_arrays(iso: IsochromatSet) -> Dict[str, np.ndarray]:
    """The backend phantom fields: ``x, y, z`` (m, acquisition frame), ``rho`` = M0 = rho * w (applied once), ``t1``, ``t2`` (s),
    ``dw`` (rad/s)."""
    return {"x": iso.pos_acq_mm[:, 0] * 1e-3, "y": iso.pos_acq_mm[:, 1] * 1e-3, "z": iso.pos_acq_mm[:, 2] * 1e-3,
            "rho": iso.m0, "t1": iso.t1_s, "t2": iso.t2_s, "dw": iso.dw_rad_s}
