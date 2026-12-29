"""Exact DFT core and Cartesian assembly on synthetic k-space: Properties 25 and 26 (tasks 12.2, 12.3).

The forward model is written independently here as Koma's ``S(k) = sum_x rho(x) exp(-i 2 pi k.x)``. These tests validate the
DFT and the assembly only; the same inversion with real Koma signals and trajectories is the M2T gate (tasks 13.x).
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from camrie_tools.errors import ReconstructionError, UnsupportedAcquisitionError
from camrie_tools.reconstruction import cartesian2d as rec
from isochromat_support import make_geometry, prescriptions
from test_geometry_prescription import finite

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def forward(image, nx, ny, dx, dy, kx, ky):
    """Koma's forward model on the voxel centers: S[l, m] = sum_{q,n} I[q, n] exp(-i 2 pi (kx_m x_n + ky_l y_q))."""
    x, y = (np.arange(nx)-(nx-1)/2)*dx, (np.arange(ny)-(ny-1)/2)*dy
    e_x = np.exp(-2j * np.pi * np.outer(kx, x))          # [Nx_raw, Nx]
    e_y = np.exp(-2j * np.pi * np.outer(ky, y))          # [Ny_lines, Ny]
    return e_y @ image @ e_x.T


def cartesian_k(nx, ny, dx, dy, os, readout_sign, phase_sign, kx_offset=0, ky_offset=0):
    n_raw = os * nx
    kx = readout_sign * (np.arange(n_raw) - n_raw // 2 + kx_offset) / (n_raw * dx)
    ky = phase_sign * (np.arange(ny) - ny // 2 + ky_offset) / (ny * dy)
    return kx, ky


def acquisition_order(S, kx, ky, rng, reverse_readout):
    """Signal and trajectory in profile-major acquisition order: shuffled lines, optionally reversed readout."""
    lines = rng.permutation(len(ky))
    sample_order = np.arange(len(kx))[::-1] if reverse_readout else np.arange(len(kx))
    signal = S[lines][:, sample_order]
    k = np.zeros(signal.shape + (3,))
    k[:, :, 0] = kx[sample_order][None, :]
    k[:, :, 1] = ky[lines][:, None]
    return signal, k


# Feature: camrie-v2, Property 25: Reconstruction inverts the forward model
@SETTINGS
@given(nx=st.integers(1, 9), ny=st.integers(1, 9), os=st.sampled_from([1, 2]), readout_sign=st.sampled_from([-1, 1]),
       phase_sign=st.sampled_from([-1, 1]), reverse=st.booleans(), kx_offset=st.integers(-3, 3),
       ky_offset=st.integers(-3, 3), dx=st.floats(0.0005, 0.004, **finite), dy=st.floats(0.0005, 0.004, **finite),
       seed=st.integers(0, 2 ** 31))
def test_reconstruction_inverts_the_forward_model(nx, ny, os, readout_sign, phase_sign, reverse, kx_offset, ky_offset,
                                                  dx, dy, seed):
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(ny, nx)) + 1j * rng.normal(size=(ny, nx))
    kx, ky = cartesian_k(nx, ny, dx, dy, os, readout_sign, phase_sign, kx_offset, ky_offset)
    signal, k = acquisition_order(forward(image, nx, ny, dx, dy, kx, ky), kx, ky, rng, reverse)
    K, kx_lines, ky_sorted = rec.assemble_cartesian(signal, k)
    assert np.all(np.diff(ky_sorted) > 0) and np.all(np.diff(kx_lines, axis=1) > 0)    # ascending, any input polarity
    recovered = rec.exact_dft_lines(K, kx_lines, ky_sorted, nx, ny, dx, dy)
    # independent evaluation: with one kx set shared by every line the sum is the matrix product (1/N) E_y K E_x^T
    e_x = np.exp(2j * np.pi * np.outer(rec.voxel_centers(nx, dx), kx_lines[0]))
    e_y = np.exp(2j * np.pi * np.outer(rec.voxel_centers(ny, dy), ky_sorted))
    np.testing.assert_allclose(e_y @ K @ e_x.T / K.size, recovered, atol=1e-9 * np.abs(recovered).max())
    scale = np.abs(image).max()
    assert recovered.shape == (ny, nx) and np.iscomplexobj(recovered)
    np.testing.assert_allclose(np.abs(recovered), np.abs(image), atol=1e-6 * scale)
    big = np.abs(image) > 1e-3 * scale
    assert np.abs(np.angle(recovered[big] * np.conj(image[big]))).max(initial=0.0) < 1e-6
    np.testing.assert_allclose(recovered, image, atol=1e-6 * scale)                       # complex values, magnitude = |complex|


def test_a_mirrored_trajectory_mirrors_the_image_so_polarity_is_never_guessed():
    nx = ny = 8
    rng = np.random.default_rng(0)
    image = rng.normal(size=(ny, nx)) + 0j
    kx, ky = cartesian_k(nx, ny, 0.002, 0.002, 1, 1, 1)
    K, kxs, kys = rec.assemble_cartesian(*acquisition_order(forward(image, nx, ny, .002, .002, kx, ky), kx, ky, rng, False))
    right = rec.exact_dft_lines(K, kxs, kys, nx, ny, .002, .002)
    wrong = rec.exact_dft_lines(K, -kxs, kys, nx, ny, .002, .002)  # the sign of k enters the answer: a flipped readout axis
    np.testing.assert_allclose(right, image, atol=1e-9)
    np.testing.assert_allclose(wrong, image[:, ::-1], atol=1e-9)


# Feature: camrie-v2, Property 25: Reconstruction inverts the forward model (kx grid shifted from line to line, as in the GRE files)
@SETTINGS
@given(nx=st.integers(2, 8), ny=st.integers(2, 8), os=st.sampled_from([1, 2]), seed=st.integers(0, 2 ** 31),
       shifts=st.lists(st.floats(-1.5, 1.5, **finite), min_size=8, max_size=8))
def test_a_kx_grid_that_shifts_from_line_to_line_is_reconstructed_from_the_actual_k(nx, ny, os, seed, shifts):
    rng = np.random.default_rng(seed)
    dx = dy = 0.002
    image = rng.normal(size=(ny, nx)) + 1j * rng.normal(size=(ny, nx))
    kx, ky = cartesian_k(nx, ny, dx, dy, os, 1, 1)
    KX = np.stack([kx + shifts[line] / (os * nx * dx) for line in range(ny)])             # a different kx set in every line
    S = np.stack([np.exp(-2j * np.pi * np.outer(KX[l], rec.voxel_centers(nx, dx))) @ image[:, :].T @
                  np.exp(-2j * np.pi * ky[l] * rec.voxel_centers(ny, dy)) for l in range(ny)])
    k = np.zeros(S.shape + (3,))
    k[:, :, 0], k[:, :, 1] = KX, ky[:, None]
    K, KXs, kys = rec.assemble_cartesian(S, k)
    recovered = rec.exact_dft_lines(K, KXs, kys, nx, ny, dx, dy)
    # a per-line shift of the kx grid is a constant phase per line in the orthogonality sum: the inversion stays exact
    np.testing.assert_allclose(recovered, image, atol=1e-6 * np.abs(image).max())


# Feature: camrie-v2, Property 26: Point source lands in its voxel
@SETTINGS
@given(case=prescriptions(max_n=8, max_slices=3, oblique=True), os=st.sampled_from([1, 2]),
       fx=st.floats(-0.49, 0.49, **finite), fy=st.floats(-0.49, 0.49, **finite), fz=st.floats(-0.5, 0.5, **finite),
       readout_sign=st.sampled_from([-1, 1]), phase_sign=st.sampled_from([-1, 1]), data=st.data())
def test_a_point_source_lands_in_the_voxel_whose_center_is_nearest(case, os, fx, fy, fz, readout_sign, phase_sign, data):
    g, _ = case
    nx, ny = g.matrix[1], g.matrix[0]
    (dx, dy), t = g.voxel_mm, g.slice_thickness_mm
    k_slice = data.draw(st.integers(0, g.num_slices - 1))
    acq = np.array([fx * nx * dx, fy * ny * dy, fz * t])                              # inside the FOV and the slab (mm)
    u = acq[:2] / np.array([dx, dy]) + (np.array([nx, ny]) - 1) / 2.0                 # fractional (i, j) index
    if np.any(np.abs(u % 1.0 - 0.5) < 0.02):                                          # nearly on a voxel border: ambiguous
        return
    world = g.acquisition_to_world(acq[None], k_slice)[0]
    acq_back = g.world_to_acquisition(world[None], k_slice)[0]                        # the independent route
    np.testing.assert_allclose(acq_back, acq, atol=1e-9)
    kx, ky = cartesian_k(nx, ny, dx * 1e-3, dy * 1e-3, os, readout_sign, phase_sign)
    kx_signal = np.exp(-2j * np.pi * kx * acq[0] * 1e-3)
    ky_signal = np.exp(-2j * np.pi * ky * acq[1] * 1e-3)
    S = np.outer(ky_signal, kx_signal)                                                # a unit point source (separable)
    image = rec.exact_dft_lines(S, np.tile(kx, (ny, 1)), ky, nx, ny, dx * 1e-3, dy * 1e-3)
    j, i = np.unravel_index(np.argmax(np.abs(image)), image.shape)
    centers = (g.slice_affine(k_slice) @ np.array([[a, b, 0, 1] for b in range(ny) for a in range(nx)]).T).T[:, :3]
    nearest = int(np.argmin(np.linalg.norm(centers - world, axis=1)))                 # nearest voxel center in world space
    assert (j, i) == divmod(nearest, nx)


# ---------------------------------------------------------------------------------------------------------------------
# Assembly checks
# ---------------------------------------------------------------------------------------------------------------------

def good(ny=6, nx=8, os=1):
    kx, ky = cartesian_k(nx, ny, 0.002, 0.002, os, 1, 1)
    S = np.ones((ny, nx * os), dtype=complex)
    return acquisition_order(S, kx, ky, np.random.default_rng(1), False)


def test_a_valid_trajectory_assembles_and_a_single_profile_is_a_line():
    K, KX, ky = rec.assemble_cartesian(*good())
    assert K.shape == (6, 8) and KX.shape == (6, 8) and ky.size == 6
    one = rec.assemble_cartesian(np.ones((1, 4), complex), np.stack([np.arange(4.0), np.zeros(4), np.zeros(4)], axis=1)[None])
    assert one[0].shape == (1, 4)


def test_density_defect_is_the_total_variation_distance_to_equal_weights():
    assert rec.density_defect(np.arange(50.0) * 3.7) == pytest.approx(0.0, abs=1e-12)
    n = 256
    last_step_short = np.concatenate([np.arange(n - 1.0), [n - 2.0 + 15 / 16]])      # the measured -1/16 of the last step
    # Two endpoint cells shrink by 1/32 and 1/16. The other n-2 normalized weights increase.
    assert rec.density_defect(last_step_short) == pytest.approx((n-2)*(3/32)/(n*(n-3/32)), abs=1e-14)
    half_density = np.cumsum(np.concatenate([[0.0], np.ones(n // 2), 0.5 * np.ones(n // 2)]))   # half of the samples at half step
    assert rec.density_defect(half_density) > 0.1
    assert rec.density_defect(np.array([0.0, 1.0])) == 0.0                             # fewer than 3 points: nothing to weigh


def endpoint_case(fraction):
    signal, k = good()
    k[:, -1:, 0] -= fraction * (k[:, 1:2, 0] - k[:, 0:1, 0])               # the last ADC sample sits on the ramp
    return signal, k










@pytest.mark.parametrize("name, mutate, fragment", [
    ("epi_blips", lambda s, k: k.__setitem__((slice(None), slice(None), 1), k[:, :, 1] + np.linspace(0, 1, 8)[None] * 50), "ky is not constant"),
    ("radial", lambda s, k: k.__setitem__((slice(None), slice(None), slice(0, 2)), np.random.default_rng(0).normal(size=k[:, :, :2].shape) * 100), "non-Cartesian"),
    ("duplicate_line", lambda s, k: k.__setitem__((1, slice(None), 1), k[0, 0, 1]), "duplicate"),
    ("3d", lambda s, k: k.__setitem__((slice(None), slice(None), 2), np.arange(6)[:, None] * 500.0), "3D"),
    ("readout_with_kz", lambda s, k: k.__setitem__((slice(None), slice(None), 2), np.linspace(0, 280.0, 8)[None, :] * np.ones((6, 1))), "3D"),
])
def test_non_cartesian_and_malformed_trajectories_are_rejected_by_name(name, mutate, fragment):
    signal, k = good()
    mutate(signal, k)
    with pytest.raises(UnsupportedAcquisitionError, match=fragment):
        rec.assemble_cartesian(signal, k)


def test_shape_errors_name_the_shapes_and_exact_dft_checks_its_grid():
    with pytest.raises(ReconstructionError, match="do not have the shapes"):
        rec.assemble_cartesian(np.ones((3, 4)), np.zeros((3, 5, 3)))
    with pytest.raises(ReconstructionError, match="does not match"):
        rec.exact_dft_lines(np.ones((2, 3)), np.ones((2, 4)), np.arange(2.0), 3, 2, 1e-3, 1e-3)
