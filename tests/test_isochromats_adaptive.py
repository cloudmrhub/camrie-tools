"""Domain-level and data-dependent sampling and volume conservation: Properties 15, 16, 17 and 18."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from camrie_tools import configuration as cfg
from camrie_tools import isochromats as iso
from isochromat_support import (HEAVY, LOW_COST, SETTINGS, TOL, assert_same_points, ball_body, local_coordinates,
                                make_body, make_geometry, prescriptions)
from test_geometry_prescription import angle, finite, rotation
from test_isochromats import vdc

CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))


# Feature: camrie-v2, Property 16: Poisson-disk separation, coverage and Voronoi weights
@HEAVY
@given(half=st.tuples(*[st.floats(1.0, 4.0, **finite)] * 3), r=st.floats(0.8, 2.5, **finite),
       seed=st.integers(0, 2 ** 31))
def test_poisson_disk_is_separated_covering_and_weighted_by_voronoi_volume(half, r, seed):
    half = np.array(half)
    pts = iso.poisson_points(np.random.default_rng(seed), half, r)
    assert np.all(np.abs(pts) <= half + TOL)
    if len(pts) > 1:
        assert cKDTree(pts).query(pts, k=2)[0][:, 1].min() >= r - 1e-9          # pairwise distance >= r
    axes = [np.linspace(-h, h, max(int(math.ceil(2 * h / (r / 2))) + 1, 2)) for h in half]
    probes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    assert cKDTree(pts).query(probes)[0].max() <= 2 * r + 1e-9                  # coverage: no hole larger than 2 r
    # independent Voronoi quadrature: every lattice cell (spacing <= r/2) belongs to its nearest sample
    n = np.maximum(np.ceil(2 * half / (r / 2) - 1e-12).astype(int), 1)
    size = 2 * half / n
    cells = np.stack(np.meshgrid(*[(np.arange(c) + 0.5) * s - h for c, s, h in zip(n, size, half)], indexing="ij"),
                     axis=-1).reshape(-1, 3)
    owner = np.argmin(np.linalg.norm(cells[:, None, :] - pts[None, :, :], axis=2), axis=1)
    expected = np.bincount(owner, minlength=len(pts)) * size.prod()
    weights = iso.poisson_weights(pts, half, r)
    np.testing.assert_allclose(weights, expected, rtol=1e-12)
    assert np.all(weights > 0) and weights.sum() == pytest.approx(8 * half.prod(), rel=1e-12)


def test_poisson_weights_of_two_points_split_the_domain_at_the_bisector():
    half = np.array([2.0, 2.0, 2.0])
    weights = iso.poisson_weights(np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), half, 2.0)
    np.testing.assert_allclose(weights, [32.0, 32.0], rtol=1e-12)                # the plane x = 0 halves the box
    weights = iso.poisson_weights(np.array([[-2.0, 0, 0], [0.5, 0, 0]]), half, 2.0)   # bisector x = -0.75: 1 / 3 slabs
    np.testing.assert_allclose(weights, [16.0, 48.0], rtol=1e-12)


# Feature: camrie-v2, Property 16: Poisson-disk separation, coverage and Voronoi weights
@HEAVY
@given(case=prescriptions(max_n=3, max_slices=1), r=st.floats(1.0, 2.5, **finite), seed=st.integers(0, 1000))
def test_poisson_disk_through_the_framework_tiles_the_domain_with_its_weights(case, r, seed):
    g, center = case
    pos, weight, cell = iso.generate_candidates(make_body(center=center), g, 0, reference="sequence",
                                                method="poisson_disk", parameters={"min_distance_mm": r}, seed=seed)
    assert weight.sum() == pytest.approx(
        g.matrix[1] * g.matrix[0] * g.voxel_mm[0] * g.voxel_mm[1] * g.slice_thickness_mm, rel=1e-9)
    assert len(set(cell.tolist())) == len(cell)
    if len(pos) > 1:
        assert cKDTree(pos).query(pos, k=2)[0][:, 1].min() >= r - 1e-9


def test_voronoi_fractions_of_the_unit_cube_follow_the_bisector_in_any_metric():
    points = np.array([[0.1, 0.5, 0.5], [0.5, 0.5, 0.5]])
    for M in (np.eye(3), np.diag([2.0, 1.0, 3.0]), np.diag([0.5, 4.0, 1.0])):    # an axis-aligned metric keeps the bisector
        f = iso.voronoi_fractions(points, M)
        assert f.sum() == pytest.approx(1.0) and abs(f[0] - 0.3) <= 1 / 16
    assert iso.voronoi_fractions(np.array([[0.5, 0.5, 0.5]]), np.eye(3)).tolist() == [1.0]
    symmetric = iso.voronoi_fractions(np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]), np.eye(3))
    np.testing.assert_allclose(symmetric, [0.5, 0.5])


def test_boundary_pattern_is_center_faces_edges_corners_then_halton():
    full = iso.boundary_pattern(27)
    offsets = np.array(list(itertools.product((0.25, 0.5, 0.75), repeat=3)))
    assert_same_points(full, offsets)                                            # the 3 x 3 x 3 stencil at +-1/4
    np.testing.assert_allclose(full[0], [0.5, 0.5, 0.5])
    assert all(np.count_nonzero(np.abs(p - 0.5) > 1e-12) == 1 for p in full[1:7])    # 6 face points
    assert all(np.count_nonzero(np.abs(p - 0.5) > 1e-12) == 2 for p in full[7:19])   # 12 edge points
    assert all(np.count_nonzero(np.abs(p - 0.5) > 1e-12) == 3 for p in full[19:27])  # 8 corner points
    np.testing.assert_allclose(iso.boundary_pattern(2), full[:2])
    extra = iso.boundary_pattern(30)
    np.testing.assert_allclose(extra[27:], iso.halton_235(3))                    # deterministic Halton beyond 27
    assert np.all((extra > 0) & (extra < 1))


# ---------------------------------------------------------------------------------------------------------------------
# Adaptive methods (Property 18)
# ---------------------------------------------------------------------------------------------------------------------

def adaptive_setup(radius, seed_shift=0.0):
    g = make_geometry(4, 4, 2.0, 2.0, 2.0)                                       # domain 8 x 8 x 2 mm, axes (r, p, n)
    return g, ball_body(radius, shape=(24, 24, 24), spacing=1.0)


def corner_rho(body, g, lo, hi):
    """rho at the 8 corners of an acquisition-frame box (independent of the sampler's corner code)."""
    center, edge = (lo + hi) / 2.0, hi - lo
    acq = center[:, None, :] + CORNERS[None] * edge[:, None, :]
    world = g.acquisition_to_world(acq.reshape(-1, 3), 0)
    return body.evaluate(world)["rho"].reshape(len(lo), 8)


def voxel_boxes(g):
    nx, ny = g.matrix[1], g.matrix[0]
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    ix, iy = np.divmod(np.arange(nx * ny), ny)
    lo = np.stack([(ix - nx / 2.0) * dx, (iy - ny / 2.0) * dy, np.full(len(ix), -t / 2.0)], axis=1)
    return lo, lo + np.array([dx, dy, t])


# Feature: camrie-v2, Property 18: Adaptive refinement rule
@SETTINGS
@given(radius=st.floats(1.5, 6.0, **finite), threshold=st.floats(0.02, 0.95, **finite),
       base=st.integers(1, 3), refined=st.integers(2, 9),
       method=st.sampled_from(["adaptive_edge", "adaptive_rho", "importance_grad"]), seed=st.integers(0, 100))
def test_a_voxel_is_refined_exactly_when_its_criterion_exceeds_the_threshold(radius, threshold, base, refined, method,
                                                                            seed):
    g, body = adaptive_setup(radius)
    parameters = {"base_samples": base, "refined_samples": refined, "refine_threshold": threshold}
    pos, weight, cell = iso.generate_candidates(body, g, 0, reference="sequence", method=method, parameters=parameters,
                                                seed=seed)
    lo, hi = voxel_boxes(g)
    if method == "importance_grad":
        center, edge = (lo + hi) / 2.0, hi - lo
        grad = np.zeros((len(lo), 3))
        for a in range(3):
            step = np.zeros(3)
            step[a] = 1.0
            plus = body.evaluate(g.acquisition_to_world(center + step * edge[:, [a]] / 2.0, 0))["rho"]
            minus = body.evaluate(g.acquisition_to_world(center - step * edge[:, [a]] / 2.0, 0))["rho"]
            grad[:, a] = (plus - minus) / edge[:, a]
        criterion = np.linalg.norm(grad, axis=1) * np.linalg.norm(edge, axis=1)     # max rho over the domain is 1
    else:
        values = corner_rho(body, g, lo, hi)
        criterion = values.max(axis=1) - values.min(axis=1)
    is_refined = criterion > threshold
    counts = np.bincount(cell, minlength=len(lo))
    np.testing.assert_array_equal(counts, np.where(is_refined, refined, base))
    volume = np.prod(hi - lo, axis=1)
    np.testing.assert_allclose(np.bincount(cell, weights=weight, minlength=len(lo)), volume, rtol=1e-12)
    u, _, _ = local_coordinates(pos, cell, g)
    for v in range(len(lo)):                                                     # placement: center, else Halton (2,3,5)
        n = counts[v]
        wanted = (np.full((1, 3), 0.5) if n == 1
                  else np.array([[vdc(i, b) for b in (2, 3, 5)] for i in range(1, n + 1)]))
        assert_same_points(u[cell == v], wanted, tol=1e-9)
    np.testing.assert_allclose(weight, (volume / counts)[cell], rtol=1e-12)


# Feature: camrie-v2, Property 18: Adaptive refinement rule
@SETTINGS
@given(rho0=st.floats(0.1, 1.0, **finite), base=st.integers(1, 4), refined=st.integers(2, 9),
       method=st.sampled_from(["adaptive_edge", "adaptive_rho", "importance_grad", "octree_adaptive"]))
def test_a_uniform_body_is_never_refined(rho0, base, refined, method):
    g = make_geometry(4, 3, 2.0, 2.0, 2.0)
    body = make_body(np.full((22, 22, 22), rho0))
    parameters = (cfg.default_method_parameters((method,)) | {"base_samples": base, "refined_samples": refined}
                  if method != "octree_adaptive" else {"max_cell_mm": 2.0, "min_cell_mm": 0.25, "refine_threshold": 0.01})
    pos, weight, cell = iso.generate_candidates(body, g, 0, reference="sequence", method=method, parameters=parameters)
    expected = 12 * base if method != "octree_adaptive" else 12                  # one leaf per 2 mm root cell
    assert len(pos) == expected                                                  # no forced increase of the count


# Feature: camrie-v2, Property 18: Adaptive refinement rule
@SETTINGS
@given(radius=st.floats(1.5, 6.0, **finite), n=st.integers(2, 40))
def test_boundary_voxels_get_the_stencil_and_keep_their_volume(radius, n):
    g, body = adaptive_setup(radius)
    pos, weight, cell = iso.generate_candidates(body, g, 0, reference="sequence",
                                                method="voxel_center_boundary_refine",
                                                parameters={"boundary_samples": n})
    lo, hi = voxel_boxes(g)
    values = corner_rho(body, g, lo, hi)
    boundary = (values <= 0).any(axis=1) & (values > 0).any(axis=1)             # corners contain both 0 and > 0
    counts = np.bincount(cell, minlength=len(lo))
    np.testing.assert_array_equal(counts, np.where(boundary, n, 1))
    volume = np.prod(hi - lo, axis=1)
    np.testing.assert_allclose(np.bincount(cell, weights=weight, minlength=len(lo)), volume, rtol=1e-9)
    assert np.all(weight > 0)
    u, _, _ = local_coordinates(pos, cell, g)
    for v in np.flatnonzero(~boundary):
        np.testing.assert_allclose(u[cell == v], [[0.5, 0.5, 0.5]], atol=1e-12)    # interior voxel: its center only
    if n >= 7:
        for v in np.flatnonzero(boundary):
            wanted = [[0.5, 0.5, 0.5]] + [list(0.5 + 0.25 * s * np.eye(3)[a]) for a in range(3) for s in (-1, 1)]
            have = u[cell == v]
            for w in wanted:
                assert np.abs(have - w).max(axis=1).min() < 1e-12


# ---------------------------------------------------------------------------------------------------------------------
# Octree (Property 17)
# ---------------------------------------------------------------------------------------------------------------------

def criterion_rho(body, g, center, edge):
    """(max - min of rho at the 8 corners and the center) of a cube; the maximum of rho over the domain is 1."""
    acq = center + np.vstack([CORNERS * edge, np.zeros((1, 3))])
    values = body.evaluate(g.acquisition_to_world(acq, 0))["rho"]
    return float(values.max() - values.min())


# Feature: camrie-v2, Property 17: Octree structure
@HEAVY
@given(e0=st.sampled_from([2.0, 4.0]), nxy=st.tuples(st.integers(1, 3), st.integers(1, 3)), nz=st.integers(1, 2),
       min_ratio=st.sampled_from([1, 2, 4, 8]), threshold=st.floats(0.02, 0.9, **finite),
       radius=st.floats(1.5, 6.0, **finite), seed=st.integers(0, 1000))
def test_octree_leaves_tile_the_domain_and_obey_the_split_rule(e0, nxy, nz, min_ratio, threshold, radius, seed):
    g = make_geometry(nxy[0], nxy[1], e0, e0, nz * e0)                           # domain = whole root cells
    body = ball_body(radius, shape=(40, 40, 40), spacing=0.5)
    e_min = e0 / min_ratio
    pos, weight, depth = iso.generate_candidates(
        body, g, 0, reference="sequence", method="octree_adaptive",
        parameters={"max_cell_mm": e0, "min_cell_mm": e_min, "refine_threshold": threshold})
    edge = e0 / 2.0 ** depth
    half = np.array([nxy[0] * e0, nxy[1] * e0, nz * e0]) / 2
    np.testing.assert_allclose(weight, edge ** 3, rtol=1e-12)                    # w = V_c of a full cube
    assert weight.sum() == pytest.approx(8 * half.prod(), rel=1e-12)
    assert np.all(edge >= e_min - 1e-12)                                         # never below the minimum cell
    rng = np.random.default_rng(seed)
    for p in rng.uniform(-half, half, size=(30, 3)):                             # a partition: exactly one leaf holds p
        inside = np.all(np.abs(pos - p) <= edge[:, None] / 2 + 1e-12, axis=1)
        assert inside.sum() == 1
    lower = -half
    for c, e, d in zip(pos, edge, depth):
        if e / 2 >= e_min - 1e-12:                                               # could split, so it was not above tau
            assert criterion_rho(body, g, c, e) <= threshold + 1e-12
        if d > 0:                                                                # its parent was above tau
            parent_lo = lower + np.floor((c - e / 2 - lower + 1e-9) / (2 * e)) * 2 * e
            assert criterion_rho(body, g, parent_lo + e, 2 * e) > threshold - 1e-12


# Feature: camrie-v2, Property 17: Octree structure
@SETTINGS
@given(radius=st.floats(1.5, 6.0, **finite), e0=st.floats(2.0, 3.7, **finite), threshold=st.floats(0.05, 0.9, **finite))
def test_octree_clips_root_cells_that_do_not_fit_the_domain(radius, e0, threshold):
    g = make_geometry(3, 2, 2.5, 2.5, 3.0)                                       # 7.5 x 5 x 3 mm: not multiples of e0
    pos, weight, depth = iso.generate_candidates(
        ball_body(radius, shape=(40, 40, 40), spacing=0.5), g, 0, reference="sequence", method="octree_adaptive",
        parameters={"max_cell_mm": e0, "min_cell_mm": 0.5, "refine_threshold": threshold})
    assert np.all(weight > 0) and weight.sum() == pytest.approx(7.5 * 5.0 * 3.0, rel=1e-9)
    assert np.all(np.abs(pos) <= np.array([3.75, 2.5, 1.5]) + TOL)               # clipped centroids stay inside
    assert depth.min() >= 0


# ---------------------------------------------------------------------------------------------------------------------
# Conservation (Property 15)
# ---------------------------------------------------------------------------------------------------------------------

THREE_SETTINGS = {
    "regular": [{"subdivisions": (1, 1, 1)}, {"subdivisions": (2, 1, 3)}, {"spacing_mm": (1.7, 2.3, 1.1)}],
    "stratified": [{"subdivisions": (1, 1, 1), "jitter": 1.0}, {"subdivisions": (2, 2, 1), "jitter": 0.5},
                   {"spacing_mm": (2.1, 1.3, 1.6), "jitter": 1.0}],
    "random": [{"samples_per_voxel": n} for n in (1, 5, 16)],
    "halton": [{"samples_per_voxel": n} for n in (1, 5, 16)],
    "sobol": [{"samples_per_voxel": n} for n in (1, 5, 16)],
    "sobol_rotated": [{"samples_per_voxel": n} for n in (1, 5, 16)],
    "poisson_disk": [{"min_distance_mm": r} for r in (3.0, 2.0, 1.5)],
    "voxel_center_boundary_refine": [{"boundary_samples": n} for n in (2, 8, 27)],
    "adaptive_edge": [{"base_samples": 1, "refined_samples": 4, "refine_threshold": 0.1},
                      {"base_samples": 2, "refined_samples": 8, "refine_threshold": 0.05},
                      {"base_samples": 1, "refined_samples": 27, "refine_threshold": 0.5}],
    "octree_adaptive": [{"max_cell_mm": 4.0, "min_cell_mm": 1.0, "refine_threshold": 0.1},
                        {"max_cell_mm": 2.0, "min_cell_mm": 0.5, "refine_threshold": 0.01},
                        {"max_cell_mm": 3.0, "min_cell_mm": 3.0, "refine_threshold": 0.5}],
}
THREE_SETTINGS["adaptive_rho"] = THREE_SETTINGS["adaptive_edge"]
THREE_SETTINGS["importance_grad"] = THREE_SETTINGS["adaptive_edge"]


def domain_extents(g, margin=(0.0, 0.0, 0.0)):
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    return np.array([g.matrix[1] * dx + 2 * margin[0], g.matrix[0] * dy + 2 * margin[1], t + 2 * margin[2]])


def fitted(parameters, g, margin=(0.0, 0.0, 0.0)):
    """The parameters with ``spacing_mm`` and ``min_distance_mm`` clamped to the domain (their range depends on it)."""
    extent, out = domain_extents(g, margin), dict(parameters)
    if "spacing_mm" in out:
        out["spacing_mm"] = tuple(min(s, e) for s, e in zip(out["spacing_mm"], extent))
    if "min_distance_mm" in out:
        out["min_distance_mm"] = min(out["min_distance_mm"], 0.9 * extent.min())
    return out


def domain_volume(g, margin=(0.0, 0.0, 0.0)):
    return float(domain_extents(g, margin).prod())


def test_every_method_has_three_settings_that_pass_validation():
    assert set(THREE_SETTINGS) == set(cfg.SAMPLING_METHODS)
    assert all(len(v) == 3 for v in THREE_SETTINGS.values())


# Feature: camrie-v2, Property 15: Weights are positive volumes that conserve volume and magnetization
@HEAVY
@given(case=prescriptions(max_n=4), rho0=st.floats(0.05, 1.0, **finite), method=st.sampled_from(cfg.SAMPLING_METHODS),
       setting=st.integers(0, 2), margin=st.tuples(*[st.floats(0.0, 1.5, **finite)] * 3), seed=st.integers(0, 99))
def test_every_method_conserves_the_domain_volume_and_the_magnetization(case, rho0, method, setting, margin, seed):
    g, center = case
    body = make_body(np.full((22, 22, 22), rho0), center=center)                # positive, uniform, covering the domain
    s = iso.generate_isochromats(body, g, 0, reference="sequence", methods=[method],
                                 parameters=fitted(THREE_SETTINGS[method][setting], g, margin), margin_mm=margin,
                                 seed=seed)
    volume = domain_volume(g, margin)
    assert np.all(s.weight_mm3 > 0)
    assert s.weight_mm3.sum() == pytest.approx(volume, rel=1e-9)               # sum of weights = domain volume
    assert s.m0.sum() == pytest.approx(rho0 * volume, rel=1e-6)                # sum of M0 = rho * volume
    if method in ("adaptive_edge", "adaptive_rho", "importance_grad"):
        base = THREE_SETTINGS[method][setting]["base_samples"]                  # nothing is refined: counts stay at base
        (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
        cells = ((g.matrix[1] + 2 * math.ceil(margin[0] / dx - 1e-12)) * (g.matrix[0] + 2 * math.ceil(margin[1] / dy - 1e-12))
                 * (1 + 2 * math.ceil(margin[2] / t - 1e-12)))
        assert len(s) == base * cells


# Feature: camrie-v2, Property 15: Weights are positive volumes that conserve volume and magnetization
@HEAVY
@given(case=prescriptions(max_n=3), rho0=st.floats(0.05, 1.0, **finite), data=st.data())
def test_a_method_list_conserves_volume_with_every_weight_divided_by_k(case, rho0, data):
    g, center = case
    methods = data.draw(st.lists(st.sampled_from(cfg.SAMPLING_METHODS), min_size=2, max_size=4, unique=True))
    parameters = {}
    for m in methods:
        parameters.update(THREE_SETTINGS[m][1])
    parameters.pop("spacing_mm", None)
    body = make_body(np.full((22, 22, 22), rho0), center=center)
    s = iso.generate_isochromats(body, g, 0, reference="sequence", methods=methods, parameters=fitted(parameters, g),
                                 seed=3)
    volume = domain_volume(g)
    assert s.weight_mm3.sum() == pytest.approx(volume, rel=1e-9)
    assert s.m0.sum() == pytest.approx(rho0 * volume, rel=1e-6)
    for m in methods:                                                           # each method carries 1 / K of the volume
        assert s.weight_mm3[s.method_id == iso.METHOD_IDS[m]].sum() == pytest.approx(volume / len(methods), rel=1e-9)


# Feature: camrie-v2, Property 15: Weights are positive volumes that conserve volume and magnetization
@HEAVY
@given(case=prescriptions(max_n=4), radius=st.floats(2.0, 9.0, **finite), method=st.sampled_from(cfg.SAMPLING_METHODS))
def test_masking_removes_volume_but_never_rescales_what_is_kept(case, radius, method):
    g, center = case
    body = ball_body(radius, center=center)
    parameters = fitted(LOW_COST[method], g)
    pos, weight, cell = iso.generate_candidates(body, g, 0, reference="sequence", method=method, parameters=parameters,
                                                seed=1)
    kept = iso.generate_isochromats(body, g, 0, reference="sequence", methods=[method], parameters=parameters, seed=1)
    assert weight.sum() == pytest.approx(domain_volume(g), rel=1e-9)
    assert kept.weight_mm3.sum() <= weight.sum() * (1 + 1e-12)                  # volume only leaves with the masked points
    inside = body.evaluate(g.acquisition_to_world(pos, 0))["rho"] > 0
    np.testing.assert_allclose(np.sort(kept.weight_mm3), np.sort(weight[inside]), rtol=1e-12)   # unchanged, not renormalised


# Feature: camrie-v2, Property 15: Weights are positive volumes that conserve volume and magnetization
@HEAVY
@given(angles=st.tuples(*[angle] * 3), body_angles=st.tuples(*[angle] * 3), level=st.integers(0, 2))
def test_body_reference_volume_converges_at_an_oblique_boundary(angles, body_angles, level):
    d = 1.0 / 2 ** level                                                       # native body voxel 1, 1/2, 1/4 mm
    a, b, c = 4.0, 4.0, 2.0
    g = make_geometry(2, 2, 2.0, 2.0, c, rotation(*angles)[:, 2])
    n = int(math.ceil(12.0 / d))
    body = make_body(shape=(n, n, n), spacing=d, R=rotation(*body_angles))
    pos, weight, _ = iso.generate_candidates(body, g, 0, reference="body", method="regular",
                                             parameters={"subdivisions": (1, 1, 1)})
    r = math.sqrt(3.0) * d / 2.0                                               # circumradius of a native voxel
    surface, edges = 2 * (a * b + b * c + a * c), a + b + c
    bound = surface * r + math.pi * edges * r ** 2 + 4 * math.pi / 3 * r ** 3  # Steiner bound for |sum w - V|
    assert abs(weight.sum() - a * b * c) <= bound + 1e-9
    assert np.allclose(weight, d ** 3)
    if level == 2:
        assert abs(weight.sum() - a * b * c) / (a * b * c) < 0.2               # the error shrinks with the voxel size


# Feature: camrie-v2, Property 15: Weights are positive volumes that conserve volume and magnetization
@HEAVY
@given(method=st.sampled_from(["regular", "stratified", "random", "halton", "sobol", "sobol_rotated",
                               "voxel_center_boundary_refine", "adaptive_edge", "adaptive_rho", "importance_grad"]),
       angles=st.tuples(*[angle] * 3), seed=st.integers(0, 50))
def test_body_reference_methods_never_exceed_the_volume_of_a_body_voxel(method, angles, seed):
    g = make_geometry(2, 2, 2.0, 2.0, 2.0, rotation(*angles)[:, 2])
    body = ball_body(3.0, shape=(10, 10, 10), spacing=1.0)
    parameters = {k: v for k, v in LOW_COST[method].items()}
    pos, weight, cell = iso.generate_candidates(body, g, 0, reference="body", method=method, parameters=parameters,
                                                seed=seed)
    assert np.all(weight > 0)
    per_voxel = np.bincount(cell, weights=weight)
    assert per_voxel.max() <= 1.0 + 1e-9                                       # a 1 mm^3 body voxel is never over-counted
    assert np.all(np.abs(pos) <= np.array([2.0, 2.0, 1.0]) + TOL)
