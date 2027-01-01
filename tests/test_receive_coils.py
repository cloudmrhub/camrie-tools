"""Receive coils: B1- maps, one k-space per coil, root sum of squares (the Koma test is marked ``slow``)."""
import json
import shutil

import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools import configuration, pipeline, simulation
from camrie_tools.body_model import ReceiveCoils
from camrie_tools.errors import ConfigurationError
from camrie_tools.geometry import build_acquisition_geometry
from camrie_tools.reconstruction import raw

N = 16


def write_map(path, values, spacing=2.0, origin=(-15.0, -15.0, -15.0)):
    image = sitk.GetImageFromArray(np.asarray(values, np.complex128))
    image.SetSpacing((spacing,) * 3)
    image.SetOrigin(origin)
    sitk.WriteImage(image, str(path))
    return str(path)


def masked_maps(tmp_path):
    """Two coils, constant inside a cube and zero outside it, like the maps MARIE exports."""
    mask = np.zeros((N, N, N))
    mask[4:12, 4:12, 4:12] = 1
    return [write_map(tmp_path / "b1m_001.nii.gz", 3e-7 * mask), write_map(tmp_path / "b1m_002.nii.gz", 4e-7j * mask)]


def test_maps_keep_their_ratio_and_phase_up_to_the_surface(tmp_path):
    coils = ReceiveCoils.from_files(masked_maps(tmp_path))
    assert len(coils) == 2 and coils.scale == pytest.approx(5e-7)
    # the last point lies half a voxel beyond the last nonzero voxel centre
    values = coils.evaluate([[0, 0, 0], [-7, -7, -7], [8, 0, 0]])
    np.testing.assert_allclose(values, np.tile([0.6, 0.8j], (3, 1)), atol=1e-6)
    np.testing.assert_array_equal(coils.evaluate([[200, 0, 0]]), 0)


def test_maps_on_different_grids_and_empty_maps_are_refused(tmp_path):
    first, _ = masked_maps(tmp_path)
    other = write_map(tmp_path / "other.nii.gz", np.ones((N, N, N)), origin=(0, 0, 0))
    with pytest.raises(ConfigurationError, match="same grid"):
        ReceiveCoils.from_files([first, other])
    with pytest.raises(ConfigurationError, match="zero"):
        ReceiveCoils.from_files([write_map(tmp_path / "zero.nii.gz", np.zeros((N, N, N)))])


def test_missing_map_is_named_by_the_configuration():
    with pytest.raises(ConfigurationError, match=r"b1_minus\[0\]"):
        configuration.resolve(configuration.raw_from_api(b1_minus_paths=["missing.nii.gz"]))


def cartesian_acquisition():
    geometry = build_acquisition_geometry(matrix=(N, N), fov_mm=(32.0, 32.0), slice_thickness_mm=2.0, slice_gap_mm=0.0,
                                          num_slices=2, normal=(0, 0, 1), isocenter=(0, 0, 0))
    steps = (np.arange(N) - N // 2) / 0.032
    k = np.zeros((N, N, 3))
    k[:, :, 0], k[:, :, 1] = steps[None, :], steps[:, None]
    events = []
    for line in range(N):
        gradients = [{"peak_T_per_m": 0.0, "duration_s": 0.0, "delay": 0.0, "area_T_s_per_m": 0.0} for _ in range(3)]
        events += [{"block": 2 * line + 1, "start_s": 0.1 * line, "duration_s": 0.01, "gradients": gradients, "adc": None,
                    "rf": {"peak_T": 1e-6, "duration_s": 1e-3, "delay": 0.0, "center": 5e-4, "use": "Excitation",
                           "flip_deg": 90.0, "slice_gradient_T_per_m": 0.01, "freq_offset_Hz": 0.0}},
                   {"block": 2 * line + 2, "start_s": 0.1 * line + 0.01, "duration_s": 0.01, "gradients": gradients,
                    "rf": None, "adc": {"N": N, "T": 0.01, "delay": 0.0, "phase": 0.0}}]
    return geometry, k, events


def test_each_coil_gives_its_kspace_and_the_image_is_the_root_sum_of_squares(tmp_path):
    geometry, k, events = cartesian_acquisition()
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(3, 2, N, N)) + 1j * rng.normal(size=(3, 2, N, N))
    final, first_complex, findings = pipeline._reconstruct_outputs(
        signal, k, events, geometry, str(tmp_path / "all"), "cartesian2d", "none", True)

    def read(folder, name):
        return sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / folder / name)))

    power = 0
    for coil in range(3):
        np.testing.assert_allclose(read("all", f"kspace_coil_{coil:02d}.nii.gz"), signal[coil], rtol=1e-6)
        pipeline._reconstruct_outputs(signal[coil], k, events, geometry, str(tmp_path / f"one{coil}"), "cartesian2d",
                                      "none", True)
        alone = read(f"one{coil}", "reconstruction_complex.nii.gz")
        np.testing.assert_array_equal(read("all", f"reconstruction_complex_coil_{coil:02d}.nii.gz"), alone)
        power = power + np.abs(alone) ** 2
    image = read("all", "reconstruction.nii.gz")
    np.testing.assert_allclose(image, np.sqrt(power), rtol=1e-5)
    assert findings["receive_coils"]["number"] == 3 and first_complex.endswith("coil_00.nii.gz")
    assert not (tmp_path / "all" / "kspace.nii.gz").exists()

    # the same data through the class of cloudmr-tools, when it is installed
    cm2d = pytest.importorskip("cmtools.cm2D")
    cm = pytest.importorskip("cmtools.cm")
    volume = np.stack([read("all", f"reconstruction_complex_coil_{coil:02d}.nii.gz")[0] for coil in range(3)], axis=-1)
    rss = cm2d.cm2DReconRSS()
    kspace = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(volume, axes=(0, 1)), axes=(0, 1)), axes=(0, 1)) / N
    # MRifft of cloudmr-tools shifts the coil axis too, which does not change a sum over the coils
    rss.setPrewhitenedSignal(kspace)
    np.testing.assert_allclose(rss.getOutput(), image[0], rtol=1e-5)


def test_raw_data_of_several_coils_are_reconstructed_again(tmp_path):
    geometry, k, events = cartesian_acquisition()
    rng = np.random.default_rng(2)
    signal = rng.normal(size=(2, 2, N, N)) + 1j * rng.normal(size=(2, 2, N, N))
    final, *_ = pipeline._reconstruct_outputs(signal, k, events, geometry, str(tmp_path / "a"), "cartesian2d", "hamming", False)
    path = raw.save(tmp_path / "raw.npz", signal=signal, k=k, t_adc=np.arange(N * N) * 1e-5, geometry=geometry,
                    events=events, encoding={}, sequence_sha256="x", resolved={})
    again = pipeline.reconstruct_raw(path, str(tmp_path / "b"))
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk.ReadImage(again.reconstruction_path)),
                               sitk.GetArrayFromImage(sitk.ReadImage(final)), rtol=1e-6)


@pytest.mark.slow
def test_koma_weights_every_isochromat_with_the_sensitivity_at_its_position(tmp_path):
    """Signal of coil c == sum over the isochromats of C_c(r) times the signal of each isochromat on its own."""
    from camrie_tools.sequence import sequence_path

    name = "T1-Weighted_Spin_Echo.seq"
    shutil.copy(sequence_path(name), tmp_path / name)
    points = np.array([[-0.03, 0.01, 0.0], [0.02, -0.04, 0.001], [0.035, 0.03, -0.001]])

    def phantom(rows, label):
        ones = np.ones(len(rows))
        return simulation.save_phantom_hdf5(
            {"x": rows[:, 0], "y": rows[:, 1], "z": rows[:, 2], "rho": ones, "t1": ones, "t2": 0.1 * ones, "dw": 0 * ones},
            str(tmp_path / f"{label}.h5"))

    def sensitivity(x, y, z):                     # linear in x, y and z, so the interpolation is exact
        return np.stack([1 + 0 * x, 10 * x + 5j * y, 0.5 - 1j + 100 * z], axis=-1)

    axis, zaxis = np.linspace(-0.05, 0.05, 6), np.linspace(-0.002, 0.002, 3)
    grid = np.meshgrid(axis, axis, zaxis, indexing="ij")
    coils = simulation.save_coil_maps(str(tmp_path / "coils.npz"), axis, axis, zaxis, sensitivity(*grid))

    def run(phantoms, label, **kwargs):
        return simulation.run_slice_batch(str(tmp_path / name), phantoms,
                                          [str(tmp_path / f"{label}_{i}" / "out") for i in range(len(phantoms))],
                                          n_threads=4, **kwargs).kspace

    alone = run([phantom(points[i:i + 1], f"p{i}") for i in range(3)], "alone")
    together = phantom(points, "all")
    received = run([together], "coils", coil_paths=[coils])[0]
    split = run([together], "profiles", coil_paths=[coils], profiles=True)[0]
    expected = np.einsum("pc,pls->cls", sensitivity(*points.T), np.stack(alone))
    assert received.shape == expected.shape
    np.testing.assert_allclose(received, expected, atol=2e-4 * np.abs(expected).max())
    np.testing.assert_array_equal(np.stack([np.stack(lines) for lines in split]), received)
