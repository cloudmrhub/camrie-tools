"""Independent Fourier sums, filtering, validation, phase and portable raw round trips."""
import hashlib
import numpy as np
import pytest
import SimpleITK as sitk
from camrie_tools.reconstruction import cartesian2d as rec, raw
from camrie_tools.pipeline import reconstruct_raw
from camrie_tools.geometry import build_acquisition_geometry
from camrie_tools.errors import ReconstructionError, UnsupportedAcquisitionError


def acquisition(ny=5, nx=7):
    k = np.zeros((ny, nx, 3))
    k[..., 0] = (np.arange(nx)-nx//2)/(nx*.002)
    k[..., 1] = ((np.arange(ny)-ny//2)/(ny*.003))[:, None]
    events = []
    for _ in range(ny):
        events.extend([{'rf': {'use': 'Excitation'}, 'adc': None}, {'rf': None, 'adc': {'N': nx}}])
    return k, events


@pytest.mark.parametrize('filter', ['none', 'hamming'])
def test_nonuniform_coordinates_equal_literal_complex_sum(filter):
    k, events = acquisition()
    k[:, -1, 0] -= 0.19*(k[:, 1, 0]-k[:, 0, 0])
    k[2, :, 0] += 3.3
    k[3, :, 1] += .3
    signal = np.random.default_rng(3).normal(size=(5,7)) + 1j*np.random.default_rng(5).normal(size=(5,7))
    saved = k.copy()
    rec.check_supported(events, k, (5,7))
    out = rec.reconstruct(signal, k, (5,7), (.002,.003), filter)
    weights = np.outer(np.hamming(5), np.hamming(7)) if filter == 'hamming' else np.ones((5,7))
    expected = np.zeros((5,7), complex)
    for j in range(5):
        for i in range(7):
            expected[j,i] = np.sum(signal*weights*np.exp(2j*np.pi*(k[...,0]*(i-3)*.002+k[...,1]*(j-2)*.003)))/35
    np.testing.assert_allclose(out.image, expected, atol=1e-12)
    np.testing.assert_array_equal(k, saved)
    np.testing.assert_array_equal(out.kspace, signal)


@pytest.mark.parametrize('shape', [(1,1),(1,7),(5,1)])
def test_degenerate_axes(shape):
    k, events = acquisition(*shape)
    rec.check_supported(events, k, shape)
    result = rec.reconstruct(np.ones(shape, complex), k, shape, (.002,.003), 'none')
    assert result.image.shape == shape and np.isfinite(result.image).all()


def test_unsupported_structure_and_invalid_values():
    k, events = acquisition()
    with pytest.raises(UnsupportedAcquisitionError, match='Excitation'):
        rec.check_supported([{'rf': {'use':'Refocusing'}, 'adc':None}, events[1]], k, (5,7))
    with pytest.raises(UnsupportedAcquisitionError, match='EPI-like'):
        rec.check_event_structure([events[0], events[1], events[1]])
    with pytest.raises(ReconstructionError, match='matrix'):
        rec.reconstruct(np.ones((5,7)), k, (0,7), (.002,.003))
    with pytest.raises(ReconstructionError, match='finite'):
        rec.reconstruct(np.full((5,7), np.nan), k, (5,7), (.002,.003))
    with pytest.raises(ReconstructionError, match='sample count'):
        rec.reconstruct(np.ones((5,7)), k, (6,7), (.002,.003))


def archive(tmp_path, resolved=None):
    k, events = acquisition()
    g = build_acquisition_geometry(matrix=(5,7), fov_mm=(14,15), slice_thickness_mm=2,
             slice_gap_mm=1, num_slices=2, normal=(.1,.2,1), isocenter=(13,-8,27))
    signal = np.random.default_rng(2).normal(size=(2,5,7)) + 1j*np.random.default_rng(8).normal(size=(2,5,7))
    path = tmp_path/'raw.npz'
    raw.save(path, signal=signal, k=k, t_adc=np.arange(35)*1e-5, geometry=g, events=events,
             encoding={}, sequence_sha256='a'*64, resolved=resolved or {}, empty_slices=())
    return path, signal, k, g


def test_raw_inherits_settings_and_explicit_overrides_win(tmp_path):
    path, signal, k, g = archive(tmp_path, {'reconstruction': {'module': 'cartesian2d', 'filter': 'none'},
                                          'output': {'save_complex': True}})
    inherited = reconstruct_raw(path, tmp_path/'inherited')
    expected = np.stack([rec.reconstruct(s, k, g.matrix, (.002,.003), 'none').image for s in signal]).astype(np.complex64)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(inherited.complex_path)), expected)
    override = reconstruct_raw(path, tmp_path/'override', filter='hamming', save_complex=False)
    assert override.complex_path is None
    assert not np.allclose(sitk.GetArrayFromImage(sitk.ReadImage(override.reconstruction_path)), abs(expected))


def test_genuinely_nonuniform_adjoint_matches_independent_dense_operator():
    rng = np.random.default_rng(714)
    ny, nx, ns = 6, 7, 14
    k = np.zeros((ny, ns, 3))
    k[..., 0] = np.cumsum(rng.uniform(17, 83, (ny, ns)), axis=1) - 350
    k[..., 1] = (np.cumsum(rng.uniform(24, 91, ny))-200)[:, None]
    # Every readout spacing and every phase-encode spacing varies independently.
    x, y = np.meshgrid((np.arange(nx)-(nx-1)/2)*.002, (np.arange(ny)-(ny-1)/2)*.003)
    locations = np.column_stack((x.ravel(), y.ravel()))
    forward = np.exp(-2j*np.pi*(k[..., :2].reshape(-1, 2) @ locations.T))
    image = rng.normal(size=nx*ny) + 1j*rng.normal(size=nx*ny)
    signal = rng.normal(size=(ny, ns)) + 1j*rng.normal(size=(ny, ns))
    actual = rec.reconstruct(signal, k, (ny,nx), (.002,.003), 'none').image.ravel()
    expected = forward.conj().T @ signal.ravel() / (ny*ns)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(np.vdot(forward @ image, signal.ravel())/(ny*ns), np.vdot(image, actual),
                               rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize('filter', ['hamming','none'])
def test_raw_round_trip_without_sequence_or_body_and_complex_export(tmp_path, filter):
    path, signal, k, g = archive(tmp_path)
    before = hashlib.sha256(path.read_bytes()).digest()
    result = reconstruct_raw(path, tmp_path/'out', filter=filter, save_complex=True)
    expected = np.stack([rec.reconstruct(s,k,g.matrix,(.002,.003),filter).image for s in signal]).astype(np.complex64)
    actual = sitk.GetArrayFromImage(sitk.ReadImage(result.complex_path))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(result.reconstruction_path)), abs(expected))
    assert hashlib.sha256(path.read_bytes()).digest() == before
    assert np.iscomplexobj(sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path/'out/kspace.nii.gz'))))
    np.testing.assert_allclose(result.geometry.affine, g.affine, atol=1e-12)


@pytest.mark.parametrize('field', ['signal','metadata','affines','k','profile_index','format_version'])
def test_invalid_raw_rejected_without_output_or_input_changes(tmp_path, field):
    path, _, _, _ = archive(tmp_path)
    with np.load(path) as a:
        data = {key:a[key] for key in a.files if key != field}
    np.savez(path, **data)
    before = path.read_bytes()
    with pytest.raises(ReconstructionError, match=field):
        reconstruct_raw(path, tmp_path/'out')
    assert not (tmp_path/'out').exists() and path.read_bytes() == before
