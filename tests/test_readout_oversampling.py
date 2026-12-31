import hashlib
import json

import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools import geometry
from camrie_tools.pipeline import _reconstruct_outputs, reconstruct_raw
from camrie_tools.reconstruction import cartesian2d
from camrie_tools.reconstruction import raw as raw_data
from camrie_tools.reconstruction.readout import analyze_readout, remove_readout_oversampling


def acquisition(ny=5, nx=8, samples=None, dx_mm=1.5, dy_mm=2.0):
    samples = nx if samples is None else samples
    dx, dy = dx_mm * 1e-3, dy_mm * 1e-3
    kx = (np.arange(samples) - samples // 2) / (samples * dx)
    ky = (np.arange(ny) - ny // 2) / (ny * dy)
    k = np.zeros((ny, samples, 3), dtype=np.float64)
    k[:, :, 0] = kx
    k[:, :, 1] = ky[:, None]
    events = []
    for _ in range(ny):
        events.extend(({"rf": {"use": "Excitation"}, "adc": None},
                       {"rf": None, "adc": {"N": samples}}))
    return k, events, dx, dy


def geometry_for(ny, nx, dx, dy, slices=2):
    return geometry.build_acquisition_geometry(
        matrix=(ny, nx), fov_mm=(nx * dx * 1e3, ny * dy * 1e3),
        slice_thickness_mm=2.0, slice_gap_mm=0.7, num_slices=slices,
        normal=(0.23, -0.31, 1.0), isocenter=(17.0, -8.0, 29.0),
    )


def synthetic_image(ny, nx):
    y, x = np.mgrid[:ny, :nx]
    magnitude = 0.3 + 0.07 * x + 0.11 * y + 0.013 * x * y
    phase = 0.17 * x - 0.23 * y + 0.019 * x * y
    return magnitude * np.exp(1j * phase)


def signal_from_image(image, k, dx, dy):
    ny, nx = image.shape
    result = np.empty(k.shape[:2], dtype=np.complex128)
    x = (np.arange(nx) - (nx - 1) / 2) * dx
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    for line in range(ny):
        for sample in range(k.shape[1]):
            phase = np.exp(-2j * np.pi * (k[line, sample, 0] * x[None, :]
                                            + k[line, sample, 1] * y[:, None]))
            result[line, sample] = np.sum(image * phase)
    return result


def test_readout_classifier_requires_measured_fov_and_resolution():
    k, _, dx, _ = acquisition()
    _, kx, _ = cartesian2d.assemble_cartesian(np.ones(k.shape[:2], complex), k)
    assert analyze_readout(kx, 8, dx)["state"] == "none"

    oversampled, _, _, _ = acquisition(samples=16)
    _, kx_os, _ = cartesian2d.assemble_cartesian(np.ones(oversampled.shape[:2], complex), oversampled)
    info = analyze_readout(kx_os, 8, dx)
    assert info["state"] == "uniform_oversampling"
    assert info["effective_oversampling"] == pytest.approx(2)
    assert info["sample_count_ratio"] == pytest.approx(2)

    fractional, _, _, _ = acquisition(samples=10)
    _, fractional_kx, _ = cartesian2d.assemble_cartesian(np.ones(fractional.shape[:2], complex), fractional)
    assert analyze_readout(fractional_kx, 8, dx)["effective_oversampling"] == pytest.approx(1.25)

    nonuniform = kx.copy()
    nonuniform[1, 5:] += .17 * (nonuniform[1, 1] - nonuniform[1, 0])
    assert analyze_readout(nonuniform, 8, dx)["state"] == "nonuniform"

    inconsistent, _, _, _ = acquisition(samples=16)
    inconsistent[:, :, 0] = (np.arange(16) - 8) / (8 * dx)
    _, kx_bad, _ = cartesian2d.assemble_cartesian(np.ones(inconsistent.shape[:2], complex), inconsistent)
    assert analyze_readout(kx_bad, 8, dx)["state"] == "none"


@pytest.mark.parametrize("ny,nx,samples", [(7, 11, 22), (9, 9, 18)])
def test_square_and_rectangular_readout_use_the_declared_readout_axis(ny, nx, samples):
    k, _, dx, _ = acquisition(ny, nx, samples)
    _, kx, _ = cartesian2d.assemble_cartesian(np.ones(k.shape[:2], complex), k)
    readout = analyze_readout(kx, nx, dx)
    assert readout["state"] == "uniform_oversampling"
    assert readout["physical_oversampling"] is True
    result, output_kx, status = remove_readout_oversampling(np.ones(k.shape[:2], complex), kx, nx, dx)
    assert result.shape == output_kx.shape == (ny, nx)
    assert status["supported"] is True and status["requested"] == "remove"


def test_spatial_crop_matches_independent_mapvbvd_style_fft_reference():
    ny, nx, samples = 5, 8, 16
    k, _, dx, _ = acquisition(ny, nx, samples)
    _, kx, _ = cartesian2d.assemble_cartesian(np.ones(k.shape[:2], complex), k)
    rng = np.random.default_rng(907)
    acquired = rng.normal(size=(ny, samples)) + 1j * rng.normal(size=(ny, samples))

    actual, output_kx, status = remove_readout_oversampling(acquired, kx, nx, dx)
    assert status["processed"] is True
    assert actual.shape == output_kx.shape == (ny, nx)

    # Independent mapVBVD-style inverse-transform, central spatial crop, and
    # forward-transform. Half-voxel phase factors keep the physical pixel centers.
    centered_input = acquired * np.exp(2j * np.pi * kx * dx / 2)
    image = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(centered_input, axes=1), axis=1), axes=1)
    start = (samples - nx) // 2
    cropped = image[:, start:start + nx]
    expected = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(cropped, axes=1), axis=1), axes=1)
    expected *= np.exp(-2j * np.pi * output_kx * dx / 2)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_processed_kspace_preserves_complex_image_phase_magnitude_and_intensity():
    ny, nx = 5, 8
    k, events, dx, dy = acquisition(ny, nx, samples=16)
    source = synthetic_image(ny, nx)
    acquired = signal_from_image(source, k, dx, dy)
    processed, processed_kx, status = remove_readout_oversampling(
        acquired, k[:, :, 0], nx, dx)
    assert status["processed"]
    out_k = k[:, :nx].copy()
    out_k[:, :, 0] = processed_kx
    original = cartesian2d.reconstruct(acquired, k, (ny, nx), (dx, dy), "none").image
    restored = cartesian2d.reconstruct(processed, out_k, (ny, nx), (dx, dy), "none").image
    np.testing.assert_allclose(original, source, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(restored, source, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(np.abs(restored), np.abs(source), rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(np.angle(restored), np.angle(source), rtol=2e-12, atol=2e-12)


def test_image_oversampling_removal_reconstructs_from_spatially_cropped_kspace(tmp_path, monkeypatch):
    ny, nx, samples = 5, 8, 16
    k, events, dx, dy = acquisition(ny, nx, samples)
    geometry_in = geometry_for(ny, nx, dx, dy, slices=1)
    rng = np.random.default_rng(132)
    signal = rng.normal(size=(1, ny, samples)) + 1j * rng.normal(size=(1, ny, samples))

    acquired, acquired_kx, acquired_ky = cartesian2d.assemble_cartesian(signal[0], k)
    processed, processed_kx, status = remove_readout_oversampling(
        acquired, acquired_kx, nx, dx)
    assert status["processed"]
    processed_trajectory = np.zeros((ny, nx, 3), dtype=np.float64)
    processed_trajectory[:, :, 0] = processed_kx
    processed_trajectory[:, :, 1] = acquired_ky[:, None]
    expected = cartesian2d.reconstruct(
        processed, processed_trajectory, (ny, nx), (dx, dy), "none").image

    reconstruction_inputs = []
    reconstruct = cartesian2d.reconstruct

    def capture_reconstruction(input_signal, input_k, matrix, spacing, filter, lines=None):
        reconstruction_inputs.append((np.shape(input_signal), np.shape(input_k)))
        return reconstruct(input_signal, input_k, matrix, spacing, filter, lines)

    monkeypatch.setattr(cartesian2d, "reconstruct", capture_reconstruction)
    out = tmp_path / "image-oversampling-removed"
    _, _, findings = _reconstruct_outputs(
        signal, k, events, geometry_in, out, "cartesian2d", "none", True, "remove", "retain")

    actual = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "reconstruction_complex.nii.gz")))
    np.testing.assert_allclose(actual[0], expected.astype(np.complex64), rtol=1e-6, atol=1e-6)
    assert reconstruction_inputs == [((ny, nx), (ny, nx, 3))]
    assert findings["image_oversampling"]["removal"]["processed"] is True
    assert findings["image_oversampling"]["note"] == (
        "Reconstruction used spatially cropped and re-encoded readout k-space."
    )
    acquired_output = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace_acquired.nii.gz")))
    np.testing.assert_allclose(acquired_output[0], acquired, rtol=1e-6, atol=1e-6)
    selected_output = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace.nii.gz")))
    np.testing.assert_array_equal(selected_output, acquired_output)


@pytest.mark.parametrize("image_choice,kspace_choice", [
    ("remove", "retain"), ("remove", "remove"), ("retain", "retain"), ("retain", "remove"),
])
def test_independent_output_choices_keep_acquired_data_and_geometry(tmp_path, image_choice, kspace_choice):
    ny, nx, samples = 5, 8, 16
    k, events, dx, dy = acquisition(ny, nx, samples)
    geometry_in = geometry_for(ny, nx, dx, dy)
    rng = np.random.default_rng(41)
    signal = rng.normal(size=(2, ny, samples)) + 1j * rng.normal(size=(2, ny, samples))
    out = tmp_path / (image_choice + "-" + kspace_choice)
    _, _, findings = _reconstruct_outputs(
        signal, k, events, geometry_in, out, "cartesian2d", "none", True, image_choice, kspace_choice)

    image = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "reconstruction_complex.nii.gz")))
    expected_nx = samples if image_choice == "retain" else nx
    assert image.shape == (2, ny, expected_nx)
    assert findings["image_oversampling"]["applied"] is (image_choice == "retain")

    acquired_k = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace_acquired.nii.gz")))
    selected_k = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace.nii.gz")))
    assert acquired_k.shape == (2, ny, samples)
    if kspace_choice == "retain":
        np.testing.assert_array_equal(selected_k, acquired_k)
        assert findings["kspace_oversampling"]["processed"] is False
    else:
        assert selected_k.shape == (2, ny, nx)
        assert findings["kspace_oversampling"]["processed"] is True
        assert (out / "kspace_processed.nii.gz").is_file()
    axes = json.loads((out / "kspace_axes.json").read_text())
    assert axes["representation"] == ("acquired" if kspace_choice == "retain" else "derived")
    report = json.loads((out / "reconstruction_report.json").read_text())
    assert report["image_oversampling"]["requested"] == image_choice
    assert report["kspace_oversampling"]["requested"] == kspace_choice

    output_geometry = geometry.resized_readout_geometry(geometry_in, expected_nx)
    assert output_geometry.voxel_mm[0] == pytest.approx(geometry_in.voxel_mm[0])
    assert output_geometry.fov_mm[0] == pytest.approx(expected_nx * dx * 1e3)
    np.testing.assert_allclose(output_geometry.affine[:3, 0], geometry_in.affine[:3, 0], atol=1e-12)
    np.testing.assert_allclose(output_geometry.affine[:3, 1:3], geometry_in.affine[:3, 1:3], atol=1e-12)
    image_obj = sitk.ReadImage(str(out / "reconstruction_complex.nii.gz"))
    np.testing.assert_allclose(image_obj.GetSpacing()[0], dx * 1e3, atol=1e-12)
    for slice_index in range(geometry_in.num_slices):
        np.testing.assert_allclose(output_geometry.slice_center(slice_index),
                                   geometry_in.slice_center(slice_index), atol=1e-12)


def test_no_oversampling_is_numerically_unchanged_and_raw_settings_are_inherited(tmp_path):
    ny, nx = 5, 8
    k, events, dx, dy = acquisition(ny, nx)
    geometry_in = geometry_for(ny, nx, dx, dy, slices=1)
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(1, ny, nx)) + 1j * rng.normal(size=(1, ny, nx))
    out = tmp_path / "no-os"
    _, _, findings = _reconstruct_outputs(
        signal, k, events, geometry_in, out, "cartesian2d", "none", True, "retain", "remove")
    expected = cartesian2d.reconstruct(signal[0], k, (ny, nx), (dx, dy), "none").image
    actual = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "reconstruction_complex.nii.gz")))
    np.testing.assert_array_equal(actual[0], expected.astype(np.complex64))
    acquired = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace_acquired.nii.gz")))
    selected = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace.nii.gz")))
    np.testing.assert_array_equal(selected, acquired)
    assert findings["readout"]["state"] == "none"
    assert findings["kspace_oversampling"]["supported"] is True
    assert not findings["image_oversampling"]["applied"]
    assert not findings["kspace_oversampling"]["processed"]

    raw_path = tmp_path / "raw.npz"
    raw_data.save(raw_path, signal=signal, k=k, t_adc=np.arange(ny * nx) * 1e-5,
                  geometry=geometry_in, events=events, encoding={}, sequence_sha256="b" * 64,
                  resolved={"reconstruction": {"module": "cartesian2d", "filter": "none",
                                                "image_oversampling": "retain", "kspace_oversampling": "remove"},
                            "output": {"save_complex": True}}, empty_slices=())
    before = hashlib.sha256(raw_path.read_bytes()).digest()
    replay = reconstruct_raw(raw_path, tmp_path / "replayed")
    replay_image = sitk.GetArrayFromImage(sitk.ReadImage(replay.complex_path))
    np.testing.assert_array_equal(replay_image, actual)
    replay_axes = json.loads((tmp_path / "replayed" / "kspace_axes.json").read_text())
    assert replay_axes["representation"] == "acquired"
    assert hashlib.sha256(raw_path.read_bytes()).digest() == before


def test_nonuniform_oversampled_image_uses_native_coordinates_and_kspace_remove_is_explicitly_unsupported(tmp_path):
    ny, nx, samples = 5, 8, 16
    k, events, dx, dy = acquisition(ny, nx, samples)
    step = k[0, 1, 0] - k[0, 0, 0]
    k[:, 5:, 0] += 0.17 * step
    geometry_in = geometry_for(ny, nx, dx, dy, slices=1)
    rng = np.random.default_rng(2026)
    signal = rng.normal(size=(1, ny, samples)) + 1j * rng.normal(size=(1, ny, samples))

    output = tmp_path / "nonuniform-retained"
    _, _, findings = _reconstruct_outputs(
        signal, k, events, geometry_in, output, "cartesian2d", "none", True, "retain", "remove")

    image = sitk.GetArrayFromImage(sitk.ReadImage(str(output / "reconstruction_complex.nii.gz")))
    assert image.shape == (1, ny, samples)
    assert findings["readout"]["state"] == "nonuniform"
    assert findings["readout"]["physical_oversampling"] is True
    assert findings["image_oversampling"]["applied"] is True
    assert findings["kspace_oversampling"]["requested"] == "remove"
    assert findings["kspace_oversampling"]["supported"] is False
    assert findings["kspace_oversampling"]["processed"] is False
    assert "unsupported" in findings["kspace_oversampling"]["note"]
    acquired = sitk.GetArrayFromImage(sitk.ReadImage(str(output / "kspace_acquired.nii.gz")))
    selected = sitk.GetArrayFromImage(sitk.ReadImage(str(output / "kspace.nii.gz")))
    np.testing.assert_array_equal(selected, acquired)
    assert json.loads((output / "kspace_axes.json").read_text())["representation"] == "acquired"


@pytest.mark.parametrize("image_choice,kspace_choice", [
    ("remove", "retain"), ("remove", "remove"), ("retain", "retain"), ("retain", "remove"),
])
def test_raw_reconstruction_supports_independent_oversampling_choices_without_mutation(
        tmp_path, image_choice, kspace_choice):
    ny, nx, samples = 5, 8, 16
    k, events, dx, dy = acquisition(ny, nx, samples)
    geometry_in = geometry_for(ny, nx, dx, dy, slices=1)
    rng = np.random.default_rng(814)
    signal = rng.normal(size=(1, ny, samples)) + 1j * rng.normal(size=(1, ny, samples))
    raw_path = tmp_path / "oversampled-raw.npz"
    raw_data.save(
        raw_path, signal=signal, k=k, t_adc=np.arange(ny * samples) * 1e-5,
        geometry=geometry_in, events=events, encoding={}, sequence_sha256="c" * 64,
        resolved={"reconstruction": {"module": "cartesian2d", "filter": "none",
                                      "image_oversampling": "remove", "kspace_oversampling": "retain"},
                  "output": {"save_complex": True}}, empty_slices=(),
    )
    before = hashlib.sha256(raw_path.read_bytes()).digest()

    output = tmp_path / f"raw-{image_choice}-{kspace_choice}"
    result = reconstruct_raw(raw_path, output, filter="none", save_complex=True,
                             image_oversampling=image_choice, kspace_oversampling=kspace_choice)
    assert result.complex_path
    image = sitk.GetArrayFromImage(sitk.ReadImage(result.complex_path))
    assert image.shape == (1, ny, samples if image_choice == "retain" else nx)
    report = json.loads((output / "reconstruction_report.json").read_text())
    assert report["image_oversampling"]["requested"] == image_choice
    assert report["kspace_oversampling"]["requested"] == kspace_choice
    stored, _, _ = raw_data.load(raw_path)
    np.testing.assert_array_equal(stored["signal"], signal)
    np.testing.assert_array_equal(stored["k"], k)
    assert hashlib.sha256(raw_path.read_bytes()).digest() == before


def test_gradient_shape_ending_on_zero_does_not_fake_a_cross_axis_ramp():
    """Pulseq 1.4 stores no edge values; pypulseq's guess for a shape ending on zero drew a ky ramp under the readout."""
    import numpy as np
    import pypulseq as pp

    from camrie_tools import sequence

    system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s")
    seq = pp.Sequence(system)
    nx, fov = 32, 0.256
    readout = pp.make_trapezoid("x", flat_area=nx / fov, flat_time=3.2e-3, system=system)
    adc = pp.make_adc(num_samples=2 * nx, duration=readout.flat_time, delay=readout.rise_time, system=system)
    ramp = np.concatenate([np.linspace(0, 1, 20), np.ones(20), np.linspace(1, 0, 20)])
    for line in range(4):
        waveform = (line + 1) * 4e5 * ramp
        seq.add_block(pp.make_arbitrary_grad("y", waveform, first=0, last=0, system=system))
        seq.add_block(readout, adc)
        seq.add_block(pp.make_arbitrary_grad("y", -waveform, first=0, last=0, system=system))

    # what pypulseq's reader stores for these shapes in a 1.4 file: last = (3 * w[-1] - w[-2]) / 2, with w[-1] = 0
    library = seq.grad_library
    for key, data in list(library.data.items()):
        if library.type[key] == "g":
            library.data[key] = (*data[:2], -data[0] * ramp[-2] / 2, *data[3:])
    seq.block_cache.clear()
    samples = [2 * nx] * 4
    analysis, _, _ = sequence._infer_cartesian_readout(seq, samples, [256.0, 256.0], None)
    assert analysis["status"] == "non_cartesian_readout"

    sequence._clamp_overshooting_edges(seq)
    analysis, inferred_nx, oversampling = sequence._infer_cartesian_readout(seq, samples, [256.0, 256.0], None)
    assert analysis["status"] == "inferred", analysis["reason"]
    assert (inferred_nx, oversampling) == (nx, 2.0)
    assert analysis["max_cross_axis_step_m_inv"] < 1e-6
