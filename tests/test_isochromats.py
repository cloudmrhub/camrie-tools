"""Isochromat sampling on the sequence and body references: Properties 8, 12, 13, 14, 19, 22 and 23.

Every test compares the sampler with the mathematical definition of the method, written independently here.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from camrie_tools import configuration as cfg
from camrie_tools import isochromats as iso
from camrie_tools.errors import ConfigurationError, SimulationError
from isochromat_support import (HEAVY, LOW_COST, SETTINGS, STOCHASTIC, TOL, assert_same_points, ball_body,
                                local_coordinates, make_body, make_geometry, prescriptions)
from test_geometry_prescription import angle, finite, rotation

REGULAR = {"subdivisions": (1, 1, 1)}


def seq_candidates(body, g, method, parameters, margin=(0.0, 0.0, 0.0), seed=0, k=0):
    return iso.generate_candidates(body, g, k, reference="sequence", method=method, parameters=parameters,
                                   margin_mm=margin, seed=seed)


# Feature: camrie-v2, Property 8: Voxel-center placement
@SETTINGS
@given(case=prescriptions(), data=st.data())
def test_regular_one_isochromat_sits_at_every_voxel_center(case, data):
    g, center = case
    k = data.draw(st.integers(0, g.num_slices - 1))
    nx, ny = g.matrix[1], g.matrix[0]
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    s = iso.generate_isochromats(make_body(center=center), g, k, reference="sequence", methods=["regular"],
                                 parameters=REGULAR)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    world = (g.slice_affine(k) @ np.c_[i.ravel(), j.ravel(), np.zeros(nx * ny), np.ones(nx * ny)].T).T[:, :3]
    assert len(s) == nx * ny
    assert_same_points(s.pos_world_mm, world)
    assert_same_points(s.pos_acq_mm, g.world_to_acquisition(world, k))
    assert np.abs(s.pos_acq_mm[:, 2]).max() < TOL            # on the slice plane
    np.testing.assert_allclose(s.weight_mm3, dx * dy * t, rtol=1e-12)


# Feature: camrie-v2, Property 12: Domain extents, containment and margin invariance
@SETTINGS
@given(case=prescriptions(), margin=st.tuples(*[st.floats(0.0, 3.0, **finite)] * 3),
       method=st.sampled_from(cfg.SAMPLING_METHODS), seed=st.integers(0, 2 ** 31))
def test_candidates_fill_the_domain_exactly_for_every_method(case, margin, method, seed):
    g, center = case
    parameters = cfg.default_method_parameters((method,))
    body = ball_body(14.0, center=center)
    pos, weight, _ = seq_candidates(body, g, method, parameters, margin, seed)
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    half = np.array([g.matrix[1] * dx / 2 + margin[0], g.matrix[0] * dy / 2 + margin[1], t / 2 + margin[2]])
    assert np.all(np.abs(pos) <= half + TOL)                  # containment
    assert np.all(weight > 0)
    assert weight.sum() == pytest.approx(8 * half.prod(), rel=1e-9)   # the weights tile the domain exactly


# Feature: camrie-v2, Property 12: Domain extents, containment and margin invariance
@SETTINGS
@given(case=prescriptions(), margin=st.tuples(*[st.floats(0.0, 3.0, **finite)] * 3))
def test_a_margin_adds_samples_but_never_moves_the_slice_samples(case, margin):
    g, center = case
    body = make_body(center=center)
    base_pos, base_w, _ = seq_candidates(body, g, "regular", REGULAR)
    pos, w, _ = seq_candidates(body, g, "regular", REGULAR, margin)
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    assert len(pos) >= len(base_pos)
    distance, index = cKDTree(pos).query(base_pos)
    assert distance.max() < 1e-7                              # every slice sample is still present, unmoved
    np.testing.assert_allclose(w[index], base_w, rtol=1e-9)   # with an unchanged integration weight
    extra = np.ones(len(pos), dtype=bool)
    extra[index] = False
    expected_extra = ((g.matrix[1] * dx + 2 * margin[0]) * (g.matrix[0] * dy + 2 * margin[1]) * (t + 2 * margin[2])
                      - g.matrix[1] * g.matrix[0] * dx * dy * t)
    assert w[extra].sum() == pytest.approx(expected_extra, rel=1e-9, abs=1e-9)


def expected_axis(extent, spacing):
    """Lattice of n = ceil(L/s) points at (i - (n-1)/2) s with the cells clipped to [-L/2, L/2]."""
    n = max(math.ceil(extent / spacing - 1e-12), 1)
    centers = (np.arange(n) - (n - 1) / 2.0) * spacing
    lo, hi = np.maximum(centers - spacing / 2, -extent / 2), np.minimum(centers + spacing / 2, extent / 2)
    return centers, hi - lo


# Feature: camrie-v2, Property 13: Regular lattice counts, positions and spacing
@SETTINGS
@given(case=prescriptions(), sub=st.tuples(*[st.integers(1, 4)] * 3))
def test_regular_subdivisions_form_the_sub_cell_center_lattice(case, sub):
    g, center = case
    nx, ny = g.matrix[1], g.matrix[0]
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    pos, weight, _ = seq_candidates(make_body(center=center), g, "regular", {"subdivisions": sub})
    axes = [(np.arange(n * s) + 0.5) * (d / s) - n * d / 2 for n, d, s in zip((nx, ny, 1), (dx, dy, t), sub)]
    expected = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    assert len(pos) == nx * ny * sub[0] * sub[1] * sub[2]
    assert_same_points(pos, expected)
    np.testing.assert_allclose(weight, dx * dy * t / np.prod(sub), rtol=1e-12)
    for a in range(3):                                        # the spacing along an axis is d / s
        values = np.unique(np.round(pos[:, a], 9))
        if len(values) > 1:
            assert np.diff(values).min() == pytest.approx((dx, dy, t)[a] / sub[a], rel=1e-6)


# Feature: camrie-v2, Property 13: Regular lattice counts, positions and spacing
@SETTINGS
@given(case=prescriptions(), spacing=st.tuples(*[st.floats(1.0, 14.0, **finite)] * 3),
       margin=st.tuples(*[st.floats(0.0, 2.0, **finite)] * 3), method=st.sampled_from(["regular", "stratified"]),
       seed=st.integers(0, 1000))
def test_spacing_lattice_has_ceil_points_and_clips_cells_without_moving_points(case, spacing, margin, method, seed):
    g, center = case
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    extent = (g.matrix[1] * dx + 2 * margin[0], g.matrix[0] * dy + 2 * margin[1], t + 2 * margin[2])
    axes = [expected_axis(e, s) for e, s in zip(extent, spacing)]
    parameters = {"spacing_mm": spacing, "jitter": 1.0}
    pos, weight, _ = seq_candidates(make_body(center=center), g, method, parameters, margin, seed)
    assert len(pos) == np.prod([len(c) for c, _ in axes])
    widths = np.stack(np.meshgrid(*[w for _, w in axes], indexing="ij"), axis=-1).reshape(-1, 3)
    assert weight.sum() == pytest.approx(np.prod(extent), rel=1e-9)
    if method == "regular":
        lattice = np.stack(np.meshgrid(*[c for c, _ in axes], indexing="ij"), axis=-1).reshape(-1, 3)
        assert_same_points(pos, lattice, tol=1e-6)
        np.testing.assert_allclose(np.sort(weight), np.sort(widths.prod(axis=1)), rtol=1e-9)
    else:                                                     # one jittered point inside every clipped cell
        assert np.all(np.abs(pos) <= np.array(extent) / 2 + TOL)


# Feature: camrie-v2, Property 23: Body reference keeps native centers
@HEAVY
@given(angles=st.tuples(*[angle] * 3), body_angles=st.tuples(*[angle] * 3),
       spacing=st.tuples(*[st.floats(1.0, 3.0, **finite)] * 3), shape=st.tuples(*[st.integers(3, 7)] * 3),
       case=prescriptions(max_n=4, max_slices=1), shift=st.tuples(*[st.floats(-3.0, 3.0, **finite)] * 3),
       margin=st.tuples(*[st.floats(0.0, 2.0, **finite)] * 3))
def test_body_reference_samples_exactly_the_native_voxel_centers_inside_the_domain(
        angles, body_angles, spacing, shape, case, shift, margin):
    g, center = case
    body = make_body(shape=shape, spacing=spacing, R=rotation(*body_angles), center=np.array(center) + shift)
    pos, weight, _ = iso.generate_candidates(body, g, 0, reference="body", method="regular", parameters=REGULAR,
                                             margin_mm=margin)
    A = body.rho.affine_lps
    ii = np.stack(np.meshgrid(*[np.arange(n) for n in shape[::-1]], indexing="ij"), axis=-1).reshape(-1, 3)
    world = (A @ np.c_[ii, np.ones(len(ii))].T).T[:, :3]
    acq = g.world_to_acquisition(world, 0)
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    half = np.array([g.matrix[1] * dx / 2 + margin[0], g.matrix[0] * dy / 2 + margin[1], t / 2 + margin[2]])
    assert_same_points(pos, acq[np.all(np.abs(acq) <= half + TOL, axis=1)])
    np.testing.assert_allclose(weight, abs(np.linalg.det(A[:3, :3])), rtol=1e-9)
    # the world position of every sample is a native voxel center, whatever the acquisition rotation is
    index = (np.linalg.inv(A) @ np.c_[g.acquisition_to_world(pos, 0), np.ones(len(pos))].T).T[:, :3]
    assert np.abs(index - np.round(index)).max(initial=0.0) < 1e-6


# Feature: camrie-v2, Property 23: Body reference keeps native centers
@HEAVY
@given(angles=st.tuples(*[st.floats(5.0, 40.0, **finite)] * 3))
def test_body_reference_sub_positions_are_tested_individually_against_the_domain(angles):
    g = make_geometry(4, 4, 1.0, 1.0, 2.0, rotation(*angles)[:, 2])
    body = make_body(shape=(8, 8, 8), spacing=1.0, center=(0, 0, 0))
    pos, weight, cell = iso.generate_candidates(body, g, 0, reference="body", method="regular",
                                                parameters={"subdivisions": (3, 3, 3)})
    np.testing.assert_allclose(weight, 1.0 / 27)               # a body voxel is split into 27 equal parts
    assert np.all(np.abs(pos) <= np.array([2.0, 2.0, 1.0]) + TOL)
    counts = np.bincount(cell)
    assert counts.max() <= 27 and set(np.unique(counts[counts > 0])) <= set(range(1, 28))


# Feature: camrie-v2, Property 22: Weight applied exactly once
@SETTINGS
@given(case=prescriptions(), rho0=st.floats(0.05, 1.0, **finite), factor=st.floats(0.1, 10.0, **finite),
       method=st.sampled_from(["regular", "random", "halton", "stratified"]))
def test_the_phantom_magnetization_is_rho_times_weight_once(case, rho0, factor, method):
    g, center = case
    s = iso.generate_isochromats(make_body(np.full((22, 22, 22), rho0), center=center), g, 0, reference="sequence",
                                 methods=[method], parameters=cfg.default_method_parameters((method,)), seed=5)
    volume = g.matrix[1] * g.matrix[0] * g.voxel_mm[0] * g.voxel_mm[1] * g.slice_thickness_mm
    arrays = iso.write_phantom_arrays(s)
    np.testing.assert_allclose(s.rho, rho0, rtol=1e-6)         # the stored rho is the fraction, not scaled
    np.testing.assert_allclose(arrays["rho"], s.rho * s.weight_mm3, rtol=1e-12)
    assert arrays["rho"].sum() == pytest.approx(rho0 * volume, rel=1e-6)   # sum M0 = rho * V: applied once
    scaled = iso.write_phantom_arrays(s.with_scaled_weights(factor))
    np.testing.assert_allclose(scaled["rho"], arrays["rho"] * factor, rtol=1e-12)
    np.testing.assert_allclose(arrays["x"], s.pos_acq_mm[:, 0] * 1e-3)   # meters in the acquisition frame
    np.testing.assert_allclose(arrays["z"], s.pos_acq_mm[:, 2] * 1e-3)
    assert set(arrays) == {"x", "y", "z", "rho", "t1", "t2", "dw"}


def test_invalid_tissue_in_a_kept_isochromat_stops_before_the_simulation():
    g = make_geometry(2, 2, 2.0, 2.0, 2.0)
    for name, kwargs in (("t2", {"t2": 0.0}), ("t1", {"t1": -1.0})):
        with pytest.raises(SimulationError, match=name):
            iso.generate_isochromats(make_body(**kwargs), g, 0, reference="sequence", methods=["regular"],
                                     parameters=REGULAR)
    # outside the object (rho = 0) the T1/T2 values are irrelevant
    empty = make_body(np.zeros((22, 22, 22)), t2=0.0)
    assert len(iso.generate_isochromats(empty, g, 0, reference="sequence", methods=["regular"], parameters=REGULAR)) == 0


def test_domain_level_methods_reject_the_body_reference_and_parameters_must_fit():
    g = make_geometry(2, 2, 2.0, 2.0, 2.0)
    for method in ("poisson_disk", "octree_adaptive"):
        with pytest.raises(ConfigurationError, match="sequence"):
            iso.generate_isochromats(make_body(), g, 0, reference="body", methods=[method],
                                     parameters=cfg.default_method_parameters((method,)))
    with pytest.raises(ConfigurationError, match="spacing_mm"):
        iso.generate_isochromats(make_body(), g, 0, reference="sequence", methods=["regular"],
                                 parameters={"spacing_mm": (1.0, 1.0, 9.0)})
    with pytest.raises(ConfigurationError, match="min_distance_mm"):
        iso.generate_isochromats(make_body(), g, 0, reference="sequence", methods=["poisson_disk"],
                                 parameters={"min_distance_mm": 3.0})


# ---------------------------------------------------------------------------------------------------------------------
# Per-voxel methods against their definitions (Property 14)
# ---------------------------------------------------------------------------------------------------------------------

def vdc(index, base):
    """Van der Corput radical inverse of an integer (independent of the implementation)."""
    value, f = 0.0, 1.0 / base
    while index:
        value += f * (index % base)
        index //= base
        f /= base
    return value


def test_halton_235_is_the_radical_inverse_sequence_from_index_one():
    points = iso.halton_235(40)
    expected = np.array([[vdc(i, b) for b in (2, 3, 5)] for i in range(1, 41)])
    np.testing.assert_allclose(points, expected, atol=1e-15)
    np.testing.assert_allclose(points[:4, 0], [0.5, 0.25, 0.75, 0.125])
    np.testing.assert_allclose(points[:3, 1], [1 / 3, 2 / 3, 1 / 9])
    np.testing.assert_allclose(points[:4, 2], [0.2, 0.4, 0.6, 0.8])


def one_per_stratum(values, bins):
    return np.array_equal(np.bincount(np.minimum(np.floor(np.asarray(values) * bins).astype(int), bins - 1),
                                      minlength=bins), np.ones(bins, dtype=int))


# Feature: camrie-v2, Property 14: Per-voxel sample counts and containment
@SETTINGS
@given(case=prescriptions(max_n=4, max_slices=1), method=st.sampled_from(["stratified", "random", "halton", "sobol",
                                                                          "sobol_rotated", "regular"]),
       count=st.integers(1, 24), sub=st.tuples(*[st.integers(1, 3)] * 3), seed=st.integers(0, 2 ** 31))
def test_every_voxel_gets_its_count_inside_its_own_cell(case, method, count, sub, seed):
    g, center = case
    parameters = ({"subdivisions": sub, "jitter": 1.0} if method in ("stratified", "regular")
                  else {"samples_per_voxel": count})
    n = int(np.prod(sub)) if method in ("stratified", "regular") else count
    pos, weight, cell = seq_candidates(make_body(center=center), g, method, parameters, seed=seed)
    u, ix, iy = local_coordinates(pos, cell, g)
    nx, ny = g.matrix[1], g.matrix[0]
    assert len(pos) == nx * ny * n
    assert np.all(np.bincount(cell, minlength=nx * ny) == n)   # N samples in every voxel
    assert u.min() >= -TOL and u.max() <= 1 + TOL              # inside the generating voxel
    volume = g.voxel_mm[0] * g.voxel_mm[1] * g.slice_thickness_mm
    np.testing.assert_allclose(weight, volume / n, rtol=1e-12)  # w = V_c / N_v


# Feature: camrie-v2, Property 14: Per-voxel sample counts and containment
@SETTINGS
@given(sub=st.tuples(*[st.integers(1, 4)] * 3), jitter=st.floats(0.0, 0.99, **finite), seed=st.integers(0, 2 ** 31))
def test_stratified_places_one_point_per_sub_cell_within_the_jitter_window(sub, jitter, seed):
    g = make_geometry(2, 3, 2.0, 2.0, 2.0)
    pos, _, cell = seq_candidates(make_body(), g, "stratified", {"subdivisions": sub, "jitter": jitter}, seed=seed)
    u, _, _ = local_coordinates(pos, cell, g)
    sub = np.array(sub)
    sub_index = np.floor(u * sub + 1e-12).astype(int)
    flat = np.ravel_multi_index(sub_index.T, tuple(sub)) + cell * int(sub.prod())
    assert np.array_equal(np.bincount(flat, minlength=6 * int(sub.prod())), np.ones(6 * int(sub.prod()), dtype=int))
    centers = (sub_index + 0.5) / sub
    assert np.all(np.abs(u - centers) <= jitter / (2 * sub) + 1e-9)     # within the jitter window of the sub-cell
    if jitter == 0.0:
        np.testing.assert_allclose(u, centers, atol=1e-9)               # jitter 0 is the regular lattice


# Feature: camrie-v2, Property 14: Per-voxel sample counts and containment
@SETTINGS
@given(method=st.sampled_from(["halton", "sobol", "sobol_rotated"]), m=st.integers(1, 6), seed=st.integers(0, 2 ** 31))
def test_low_discrepancy_sets_are_stratified_along_every_axis(method, m, seed):
    n = 2 ** m
    g = make_geometry(3, 2, 2.0, 2.0, 2.0)
    pos, _, cell = seq_candidates(make_body(), g, method, {"samples_per_voxel": n}, seed=seed)
    u, _, _ = local_coordinates(pos, cell, g)
    assert u.min() >= -TOL and u.max() <= 1 + TOL
    for voxel in range(6):
        points = u[cell == voxel]
        if method == "halton":                                # base 2 on the readout axis: one point per 1/2^m interval
            assert one_per_stratum(points[:, 0], n)
        else:                                                 # a Sobol 2^m set is a (0, m, 1) net on every axis (a cube
            for axis in range(3):                             # symmetry only permutes or flips the axes)
                assert one_per_stratum(points[:, axis], n)
    if method != "sobol_rotated":                             # one set is shared by all voxels
        for voxel in range(1, 6):
            np.testing.assert_allclose(u[cell == voxel], u[cell == 0], atol=1e-9)


# Feature: camrie-v2, Property 14: Per-voxel sample counts and containment
@SETTINGS
@given(seed=st.integers(0, 2 ** 31), method=st.sampled_from(["halton", "sobol"]))
def test_halton_bases_two_three_five_are_stratified_in_their_own_base(seed, method):
    g = make_geometry(1, 1, 2.0, 2.0, 2.0)
    for axis, n in ((1, 9), (2, 25)) if method == "halton" else ():
        pos, _, cell = seq_candidates(make_body(), g, "halton", {"samples_per_voxel": n}, seed=seed)
        u, _, _ = local_coordinates(pos, cell, g)
        assert one_per_stratum(u[:, axis], n)                 # n = 3^2 or 5^2 points: one per 1/n


def test_random_points_are_uniform_in_the_cell():
    g = make_geometry(1, 1, 2.0, 2.0, 2.0)
    pos, _, cell = seq_candidates(make_body(), g, "random", {"samples_per_voxel": 4096}, seed=11)
    u, _, _ = local_coordinates(pos, cell, g)
    assert np.abs(u.mean(axis=0) - 0.5).max() < 6 * math.sqrt(1 / 12 / 4096)     # mean of U(0,1), six sigma
    assert np.abs(u.var(axis=0) - 1 / 12).max() < 0.01
    assert np.all((u >= 0) & (u < 1 + TOL))


def test_sobol_rotated_uses_several_cube_rotations_and_stays_in_its_cell():
    g = make_geometry(8, 8, 2.0, 2.0, 2.0)
    pos, _, cell = seq_candidates(make_body(), g, "sobol_rotated", {"samples_per_voxel": 8}, seed=3)
    u, _, _ = local_coordinates(pos, cell, g)
    assert u.min() >= -TOL and u.max() <= 1 + TOL
    patterns = {tuple(np.round(u[cell == v], 9).ravel()) for v in range(64)}
    assert len(patterns) > 1                                   # not one shared pattern
    assert len(iso.CUBE_ROTATIONS) == 24
    for r in iso.CUBE_ROTATIONS:
        assert np.linalg.det(r) == pytest.approx(1.0) and np.abs(r).sum() == 3 and set(np.unique(np.abs(r))) == {0, 1}


# Feature: camrie-v2, Property 19: Seed determinism and recording
@HEAVY
@given(case=prescriptions(max_n=3, max_slices=2), method=st.sampled_from(cfg.SAMPLING_METHODS),
       seed=st.integers(0, 2 ** 31 - 2), data=st.data())
def test_a_seed_reproduces_the_isochromats_bit_for_bit(case, method, seed, data):
    g, center = case
    k = data.draw(st.integers(0, g.num_slices - 1))
    body = ball_body(12.0, center=center)
    parameters = dict(LOW_COST[method])
    if method == "poisson_disk":                              # the separation must fit the domain
        parameters["min_distance_mm"] = min(1.5, 0.9 * min(g.voxel_mm[0] * g.matrix[1], g.voxel_mm[1] * g.matrix[0],
                                                           g.slice_thickness_mm))

    def run(s):
        return iso.generate_isochromats(body, g, k, reference="sequence", methods=[method], parameters=parameters,
                                        seed=s)

    a, b, c = run(seed), run(seed), run(seed + 1)
    fields = ("pos_acq_mm", "pos_world_mm", "rho", "t1_s", "t2_s", "dw_rad_s", "weight_mm3", "method_id", "cell_id")
    for name in fields:
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert a.provenance["seed"] == seed and a.provenance["methods"] == [method] and a.provenance["slice_index"] == k
    assert a.provenance["parameters"] == parameters and a.provenance["reference"] == "sequence"
    assert len(a) > 0
    same = len(a) == len(c) and np.array_equal(a.pos_acq_mm, c.pos_acq_mm)
    assert same != (method in STOCHASTIC)                       # stochastic methods follow the seed, the others do not


def test_streams_depend_on_slice_and_method_index_only_not_on_generation_order():
    g = make_geometry(3, 3, 2.0, 2.0, 2.0, num_slices=3, gap=1.0)
    body = ball_body(12.0)
    kwargs = dict(reference="sequence", parameters={"samples_per_voxel": 4}, seed=9)
    first = iso.generate_isochromats(body, g, 2, methods=["random"], **kwargs)
    iso.generate_isochromats(body, g, 0, methods=["random"], **kwargs)
    again = iso.generate_isochromats(body, g, 2, methods=["random"], **kwargs)       # after another slice was drawn
    assert np.array_equal(first.pos_acq_mm, again.pos_acq_mm)
    other = iso.generate_isochromats(body, g, 1, methods=["random"], **kwargs)
    assert not np.array_equal(first.pos_acq_mm, other.pos_acq_mm)
    both = iso.generate_isochromats(body, g, 2, methods=["random", "random"], **kwargs)
    half = len(both) // 2
    assert not np.array_equal(both.pos_acq_mm[:half], both.pos_acq_mm[half:])   # a repeated method gets its own stream
