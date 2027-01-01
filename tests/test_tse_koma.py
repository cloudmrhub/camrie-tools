"""Real native Cartesian TSE through the public pipeline, with echo-dependent signal retained.

Set CAMRIE_TSE_FIXTURES to the simulationbodymodels directory when it is not a sibling checkout.
The original sequence files are read only. No sequence generator or backend patch is used.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools.pipeline import run_pipeline, reconstruct_raw
from camrie_tools.reconstruction import raw

pytestmark = pytest.mark.slow


@pytest.mark.parametrize('contrast', ['T1', 'T2'])
def test_native_tse_keeps_echo_signal_and_reconstructs_physical_landmarks(contrast, tmp_path):
    fixtures = Path(os.environ.get('CAMRIE_TSE_FIXTURES', Path(__file__).resolve().parents[2]/'simulationbodymodels'))
    sequence = fixtures/'IXI_sequences'/f'IXIguy_{contrast}_TSE.seq'
    if not sequence.is_file():
        pytest.skip(f'Native TSE fixture unavailable: {sequence}; set CAMRIE_TSE_FIXTURES')
    checksum = hashlib.sha256(sequence.read_bytes()).hexdigest()
    nx = ny = 192
    spacing = (1.25, 1.25, 3.0)
    origin = (-119.375, -119.375, 0.0)
    points = [(39, 63), (143, 109), (102, 154)]  # (readout, phase), asymmetric and noncollinear
    rho = np.zeros((1, ny, nx), dtype=np.float32)
    for (i, j), amplitude in zip(points, (1.0, .6, .35)):
        rho[0, j, i] = amplitude
    paths = {}
    for name, values in [('rho', rho), ('t1', np.full_like(rho, .05)), ('t2', np.full_like(rho, .08))]:
        image = sitk.GetImageFromArray(values)
        image.SetSpacing(spacing); image.SetOrigin(origin)
        path = tmp_path/f'{name}.nii.gz'
        sitk.WriteImage(image, str(path)); paths[name] = str(path)
    affine = np.diag([*spacing, 1.0]); affine[:3, 3] = origin
    result = run_pipeline(rho_path=paths['rho'], t1_path=paths['t1'], t2_path=paths['t2'],
                          units={'rho': 'fraction', 't1': 's', 't2': 's'}, sequence_file=str(sequence),
                          output_dir=str(tmp_path/'simulation'), affine=affine,
                          isochromat_method='regular', method_parameters={'subdivisions': (1, 1, 1)},
                          margin_mm=(0, 0, 0), n_threads=4, apply_hamming=False,
                          save_raw=True, save_complex=True, debug=True)
    assert hashlib.sha256(sequence.read_bytes()).hexdigest() == checksum
    arrays, metadata, geometry = raw.load(result.raw_path)
    signal, k = arrays['signal'][0], arrays['k']
    assert signal.shape == (192, 192)
    events = metadata['events']
    starts = [i for i, e in enumerate(events) if e.get('rf') and str(e['rf']['use']).split('.')[-1] == 'Excitation']
    trains = [[e for e in events[a:b] if e.get('adc')]
              for a, b in zip(starts, starts[1:] + [len(events)])]
    assert set(map(len, trains)) == {0, 4}  # original dummy excitation plus 48 acquired trains
    power = np.linalg.norm(signal, axis=1).reshape(-1, 4)
    envelope = np.median(power, axis=0)
    assert envelope[0] > 1.1*envelope[-1], envelope  # physical T2 modulation was not normalized away
    complex_image = sitk.ReadImage(result.complex_path)
    actual = sitk.GetArrayFromImage(complex_image)[0]
    magnitude = sitk.GetArrayFromImage(sitk.ReadImage(result.reconstruction_path))[0]
    assert np.isfinite(actual).all() and magnitude.max() > 0
    np.testing.assert_allclose(magnitude, np.abs(actual), rtol=1e-6, atol=1e-6)
    assert np.unravel_index(magnitude.argmax(), magnitude.shape) == points[0][::-1]
    for i, j in points:
        patch = magnitude[j-1:j+2, i-1:i+2]
        assert np.unravel_index(patch.argmax(), patch.shape) == (1, 1)
        world = complex_image.TransformIndexToPhysicalPoint((i, j, 0))
        np.testing.assert_allclose(world, [origin[0]+i*spacing[0], origin[1]+j*spacing[1], 0], atol=1e-3)
    # Independent literal Fourier sum at landmarks and unrelated image locations.
    max_error = 0.0
    for i, j in points + [(0, 0), (95, 95), (57, 131), (191, 191)]:
        x, y = (i-95.5)*.00125, (j-95.5)*.00125
        expected = np.sum(signal*np.exp(2j*np.pi*(k[..., 0]*x+k[..., 1]*y)))/signal.size
        max_error = max(max_error, float(abs(actual[j, i]-expected)))
        np.testing.assert_allclose(actual[j, i], expected, rtol=1e-5, atol=1e-6)
    replay = reconstruct_raw(result.raw_path, str(tmp_path/'independent_raw'))
    for first, second in [(result.reconstruction_path, replay.reconstruction_path), (result.complex_path, replay.complex_path)]:
        np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(first)), sitk.GetArrayFromImage(sitk.ReadImage(second)))
    (tmp_path/'tse_validation.json').write_text(json.dumps(dict(
        sequence=str(sequence), sha256=checksum, native_echo_train_length=4,
        median_echo_signal_norm=envelope.tolist(), literal_fourier_max_error=max_error,
        landmarks=points, raw_round_trip='bit-identical', input_unchanged=True), indent=2))
