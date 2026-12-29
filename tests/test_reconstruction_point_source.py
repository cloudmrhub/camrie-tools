"""Analytical point-source check of the reconstruction pixel-center convention.

Builds an idealized point-source k-space directly (no Julia, no Bloch simulation) at a chosen position,
reconstructs it and checks that the recovered peak pixel is where the DFT predicts. Migrated from the former
``tests/e2e_koma_point_source_check.py`` (task 3.10).
"""
from __future__ import annotations

import numpy as np
import pytest

from camrie_tools.reconstruction.cartesian2d import reconstruct


def point_source_kspace(nP: int, nF: int, voxel_i: float, voxel_j: float) -> np.ndarray:
    """k-space of a unit point source at continuous image index (voxel_j, voxel_i) (row=phase, col=freq)."""
    ky = np.arange(nP) - nP // 2
    kx = np.arange(nF) - nF // 2
    KX, KY = np.meshgrid(kx, ky)
    # ifft2 applies exp(+2*pi*i*k*x/N), so energy at position x needs the opposite phase sign in k-space.
    phase = -2 * np.pi * (KX * voxel_i / nF + KY * voxel_j / nP)
    return np.exp(1j * phase).astype(np.complex128)


def peak_index(img: np.ndarray) -> tuple[float, float]:
    j, i = np.unravel_index(np.argmax(img), img.shape)
    return float(i), float(j)


def _reconstruct(ks, n_p, n_f, ro_sign=1):
    k = np.zeros(ks.shape + (3,))
    k[..., 0] = ro_sign * (np.arange(n_f) - n_f // 2) / n_f
    k[..., 1] = ((np.arange(n_p) - n_p // 2) / n_p)[:, None]
    return np.abs(reconstruct(ks, k, (n_p, n_f), (1., 1.), 'none').image)


@pytest.mark.parametrize("n, voxel_i, voxel_j", [
    (64, 0.0, 0.0), (64, 3.0, -5.0), (64, 0.5, 0.0), (65, 0.0, 0.0), (65, 2.0, -3.0)])
def test_point_source_peak_pixel(n, voxel_i, voxel_j):
    img = _reconstruct(point_source_kspace(n, n, voxel_i, voxel_j), n, n)
    got_i, got_j = peak_index(img)
    exp_i = round(voxel_i + n // 2)
    exp_j = round(voxel_j + n // 2)
    assert abs(got_i - exp_i) <= 1 and abs(got_j - exp_j) <= 1, (
        f"measured peak ({got_i}, {got_j}), expected ({exp_i}, {exp_j}), tolerance 1 pixel")


def test_negative_readout_polarity_mirrors_columns():
    n = 64
    ks = point_source_kspace(n, n, 10.0, 0.0)
    i_pos, _ = peak_index(_reconstruct(ks, n, n, ro_sign=1))
    i_neg, _ = peak_index(_reconstruct(ks, n, n, ro_sign=-1))
    assert abs((n - 1 - i_pos) - i_neg) <= 1, (
        f"measured peak columns {i_pos} / {i_neg}, expected mirrored about the center, tolerance 1 pixel")
