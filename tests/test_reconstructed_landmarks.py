"""Independent point Fourier signals through reconstruction and physical NIfTI export.

These are mathematical/export tests, not additional Bloch simulations. Real Koma
trajectory and two physical landmark prescriptions are checked separately.
"""
import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools.geometry import AcquisitionGeometry, write_nifti
from camrie_tools.reconstruction.cartesian2d import reconstruct


def rotations():
    a, b = np.deg2rad([37.0, 23.0])
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return [np.eye(3), np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
            np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), rz @ ry, rz]


@pytest.mark.parametrize('rotation', rotations(), ids=['axial', 'sagittal', 'coronal', 'oblique', 'in_plane'])
def test_independent_world_landmarks_survive_fourier_reconstruction_and_export(rotation, tmp_path):
    nx, ny, ns = 9, 7, 3
    dx, dy, dz = 1.3, 2.1, 4.0
    center = np.array([17.0, -31.0, 12.0])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([dx, dy, dz])
    affine[:3, 3] = center - rotation @ np.array([(nx-1)*dx/2, (ny-1)*dy/2, (ns-1)*dz/2])
    geometry = AcquisitionGeometry((ny, nx), (nx*dx, ny*dy), 3.0, dz, ns, affine)
    # Noncollinear asymmetric points; positions and expected world coordinates
    # are constructed without any production geometry conversion helper.
    indices = np.array([[1, 1], [6, 2], [3, 5]])
    local_xy = (indices - [(nx-1)/2, (ny-1)/2]) * [dx, dy]
    kx = (np.arange(nx)-nx//2)/(nx*dx*1e-3)
    ky = (np.arange(ny)-ny//2)/(ny*dy*1e-3)
    trajectory = np.zeros((ny, nx, 3))
    trajectory[..., 0], trajectory[..., 1] = kx[None, :], ky[:, None]
    volume, landmarks = [], []
    for s in range(ns):
        local = np.column_stack([local_xy, np.full(3, (s-(ns-1)/2)*dz)])
        world = center + local @ rotation.T
        slice_center = center + rotation[:, 2]*(s-(ns-1)/2)*dz
        projected = (world-slice_center) @ rotation[:, :2] * 1e-3
        strengths = np.array([1.0, 2.3, 4.1]) * (s+1) * np.exp(0.31j*(s+1))
        signal = np.sum(strengths * np.exp(-2j*np.pi*(
            trajectory[..., 0, None]*projected[:, 0] + trajectory[..., 1, None]*projected[:, 1])), axis=-1)
        volume.append(reconstruct(signal, trajectory, (ny, nx), (dx*1e-3, dy*1e-3), 'none').image)
        landmarks.append(world)
    volume = np.stack(volume)
    magnitude_path = write_nifti(np.abs(volume).astype(np.float32), geometry, tmp_path/'magnitude.nii.gz')
    complex_path = write_nifti(volume.astype(np.complex64), geometry, tmp_path/'complex.nii.gz')
    magnitude, complex_image = map(sitk.ReadImage, [magnitude_path, complex_path])
    for attribute in ('GetSize', 'GetOrigin', 'GetDirection', 'GetSpacing'):
        assert getattr(magnitude, attribute)() == getattr(complex_image, attribute)()
    np.testing.assert_allclose(sitk.GetArrayFromImage(magnitude), np.abs(sitk.GetArrayFromImage(complex_image)), atol=2e-6)
    values = sitk.GetArrayFromImage(magnitude)
    for s in range(ns):
        for p, (i, j) in enumerate(indices):
            # Local intensity-weighted centroid, including leakage if present.
            patch = values[s, j-1:j+2, i-1:i+2]
            jj, ii = np.mgrid[j-1:j+2, i-1:i+2]
            centroid = (float((ii*patch).sum()/patch.sum()), float((jj*patch).sum()/patch.sum()), float(s))
            world = magnitude.TransformContinuousIndexToPhysicalPoint(centroid)
            np.testing.assert_allclose(world, landmarks[s][p], atol=1e-3, rtol=0)
            assert values[s, j, i] == pytest.approx([1, 2.3, 4.1][p]*(s+1), rel=1e-6)
