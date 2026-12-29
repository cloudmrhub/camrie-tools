"""Shared builders for the isochromat property tests: bodies, prescriptions and point-set comparison."""
from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from camrie_tools import body_model as bm
from camrie_tools import geometry as geo
from test_geometry_prescription import angle, finite, rotation

SETTINGS = settings(max_examples=100, deadline=None,
                    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
HEAVY = settings(max_examples=25, deadline=None,
                 suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
TOL = 1e-9

# A cheap valid setting for every method, and the methods whose output follows the seed
LOW_COST = {"regular": {"subdivisions": (2, 2, 1)}, "stratified": {"subdivisions": (2, 1, 2), "jitter": 1.0},
            "random": {"samples_per_voxel": 6}, "halton": {"samples_per_voxel": 6},
            "sobol": {"samples_per_voxel": 8}, "sobol_rotated": {"samples_per_voxel": 8},
            "poisson_disk": {"min_distance_mm": 1.5}, "voxel_center_boundary_refine": {"boundary_samples": 8},
            "adaptive_edge": {"base_samples": 1, "refined_samples": 6, "refine_threshold": 0.05},
            "adaptive_rho": {"base_samples": 1, "refined_samples": 6, "refine_threshold": 0.05},
            "importance_grad": {"base_samples": 1, "refined_samples": 6, "refine_threshold": 0.05},
            "octree_adaptive": {"max_cell_mm": 2.0, "min_cell_mm": 0.5, "refine_threshold": 0.05}}
STOCHASTIC = {"stratified", "random", "halton", "sobol", "sobol_rotated", "poisson_disk"}


def make_body(rho=None, shape=(22, 22, 22), spacing=3.0, R=None, center=(0.0, 0.0, 0.0), t1=1.0, t2=0.1):
    """A body whose maps share one Affine. ``shape`` is (k, j, i); the grid center sits at ``center`` (LPS mm)."""
    R = np.eye(3) if R is None else R
    A = np.eye(4)
    A[:3, :3] = R @ np.diag(np.broadcast_to(np.asarray(spacing, dtype=float), 3))
    A[:3, 3] = np.asarray(center, dtype=float) - A[:3, :3] @ ((np.array(shape[::-1]) - 1) / 2.0)
    rho = np.ones(shape) if rho is None else rho

    def tissue_map(name, values, unit):
        return bm.TissueMap(name, np.asarray(values, dtype=float), A, unit)

    return bm.BodyModel(tissue_map("rho", rho, "fraction"), tissue_map("t1", np.full(shape, t1), "s"),
                        tissue_map("t2", np.full(shape, t2), "s"))


def ball_body(radius_mm, shape=(22, 22, 22), spacing=3.0, center=(0.0, 0.0, 0.0), rho=1.0):
    """rho = ``rho`` inside a ball about the grid center and 0 outside (T1 and T2 uniform and positive)."""
    idx = np.indices(shape).astype(float)
    c = (np.array(shape) - 1) / 2.0
    dist = np.sqrt(sum(((idx[a] - c[a]) * spacing) ** 2 for a in range(3)))
    return make_body(np.where(dist <= radius_mm, rho, 0.0), shape=shape, spacing=spacing, center=center)


def make_geometry(nx, ny, dx, dy, thickness, normal=(0.0, 0.0, 1.0), iso=(0.0, 0.0, 0.0), num_slices=1, gap=0.0):
    return geo.build_acquisition_geometry(matrix=(ny, nx), fov_mm=(nx * dx, ny * dy), slice_thickness_mm=thickness,
                                          slice_gap_mm=gap, num_slices=num_slices, normal=list(normal),
                                          isocenter=list(iso))


@st.composite
def prescriptions(draw, max_n=6, max_slices=2, oblique=True):
    """(AcquisitionGeometry, stack isocenter) with an arbitrary slice normal, a small matrix and sub-voxel margins."""
    nx, ny = draw(st.integers(1, max_n)), draw(st.integers(1, max_n))
    dx, dy = draw(st.floats(0.5, 3.0, **finite)), draw(st.floats(0.5, 3.0, **finite))
    thickness = draw(st.floats(0.5, 6.0, **finite))
    n = draw(st.integers(1, max_slices))
    gap = draw(st.floats(0.0, 2.0, **finite)) if n > 1 else 0.0
    R = rotation(*(draw(angle) for _ in range(3))) if oblique else np.eye(3)
    iso = tuple(draw(st.floats(-20.0, 20.0, **finite)) for _ in range(3))
    return make_geometry(nx, ny, dx, dy, thickness, R[:, 2], iso, n, gap), iso


def assert_same_points(a, b, tol=1e-7):
    """The two (n, 3) point sets are identical up to order and ``tol`` (a bijection of nearest neighbors)."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 3), np.asarray(b, dtype=float).reshape(-1, 3)
    assert a.shape == b.shape, f"{len(a)} points against {len(b)}"
    if len(b) == 0:
        return
    distance, index = cKDTree(b).query(a)
    assert distance.max() < tol, f"unmatched point at distance {distance.max():.3g}"
    assert len(set(index.tolist())) == len(b), "two points match the same expected point"


def local_coordinates(positions, cells, g):
    """Position inside the generating voxel of the sequence lattice (margin 0), in [0, 1]^3, and the voxel id's (ix, iy).

    Cell ids of the sequence reference enumerate the voxels readout-major: ``id = ix * Ny + iy`` (one slice layer).
    """
    nx, ny = g.matrix[1], g.matrix[0]
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    ix, iy = np.divmod(np.asarray(cells), ny)
    lo = np.stack([(ix - nx / 2.0) * dx, (iy - ny / 2.0) * dy, np.full(len(ix), -t / 2.0)], axis=1)
    return (np.asarray(positions) - lo) / np.array([dx, dy, t]), ix, iy
