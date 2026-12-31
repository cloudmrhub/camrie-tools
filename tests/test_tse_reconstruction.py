"""Conventional Cartesian echo trains preserve measured echo-dependent complex data."""
import copy

import numpy as np
import pytest

from camrie_tools.errors import UnsupportedAcquisitionError
from camrie_tools.reconstruction import cartesian2d as rec


def tse_acquisition():
    nx, ny = 7, 6
    dx, dy = .002, .003
    # Acquisition order differs from phase order; alternating readout polarity.
    ky = (np.array([3, 0, 4, 1, 5, 2])-ny//2)/(ny*dy)
    k = np.zeros((ny, nx, 3))
    k[..., 0] = (np.arange(nx)-nx//2)/(nx*dx)
    k[1::2, :, 0] = k[1::2, ::-1, 0]
    k[..., 1] = ky[:, None]
    events = []
    for _ in range(2):
        events.append({'rf': {'use': 'Excitation', 'freq_offset_Hz': 0}, 'adc': None})
        for echo in range(3):
            events.extend([
                {'rf': {'use': 'Refocusing', 'flip_deg': [180, 150, 120][echo]}, 'adc': None},
                {'rf': None, 'adc': {'N': nx}},
            ])
    return k, events, (ny, nx), (dx, dy)


@pytest.mark.parametrize('filter', ['none', 'hamming'])
def test_tse_preserves_echo_amplitudes_phase_and_native_trajectory(filter):
    k, events, (ny, nx), (dx, dy) = tse_acquisition()
    events_before, k_before = copy.deepcopy(events), k.copy()
    points = np.array([[-.004, -.0045], [.002, .0015], [.006, .0075]])
    strengths = np.array([1+.2j, .4-.3j, .7+.1j])
    t2 = np.array([.04, .09, .16])
    echo_times = np.tile([.012, .024, .036], 2)
    echo_phases = np.tile([.3, -.6, .7], 2)
    # Independent forward signal: each tissue has its own physical T2 decay;
    # retain an additional measured echo-dependent complex phase.
    signal = np.sum(strengths[None, None, :] * np.exp(-echo_times[:, None, None]/t2) *
                    np.exp(1j*echo_phases[:, None, None]) *
                    np.exp(-2j*np.pi*np.einsum('lmc,pc->lmp', k[..., :2], points)), axis=-1)
    original = signal.copy()
    findings = rec.check_supported(events, k, (ny, nx))
    assert findings['readouts_per_excitation'] == [3]
    result = rec.reconstruct(signal, k, (ny, nx), (dx, dy), filter)
    # Explicit sample-wise sum; no production Fourier helper or amplitude correction.
    line_order = np.argsort(ky := k[:, 0, 1])
    windows = np.ones((ny, nx))
    if filter == 'hamming':
        for rank, line in enumerate(line_order):
            windows[line, np.argsort(k[line, :, 0])] = np.hamming(ny)[rank]*np.hamming(nx)
    expected = np.empty((ny, nx), complex)
    for j in range(ny):
        for i in range(nx):
            position = np.array([(i-(nx-1)/2)*dx, (j-(ny-1)/2)*dy])
            expected[j, i] = np.sum(signal*windows*np.exp(2j*np.pi*(k[..., :2] @ position)))/signal.size
    np.testing.assert_allclose(result.image, expected, atol=1e-12, rtol=1e-12)
    for rank, line in enumerate(line_order):
        np.testing.assert_array_equal(result.kspace[rank], original[line, np.argsort(k[line, :, 0])])
    np.testing.assert_array_equal(signal, original)
    np.testing.assert_array_equal(k, k_before)
    assert events == events_before


@pytest.mark.parametrize('missing_refocusing', [1, 3, 5])
def test_multi_readout_train_requires_native_refocusing_before_each_echo(missing_refocusing):
    k, events, matrix, _ = tse_acquisition()
    events[missing_refocusing]['rf'] = None
    with pytest.raises(UnsupportedAcquisitionError, match='refocusing|EPI-like'):
        rec.check_supported(events, k, matrix)


@pytest.mark.parametrize('pulse_first', [True, False])
def test_refocusing_pulse_and_readout_may_share_a_block(pulse_first):
    k, events, matrix, _ = tse_acquisition()
    shared = []
    for event in events:
        if event['adc']:                        # merge the readout with the pulse in front of it
            shared[-1] = {'rf': {**shared[-1]['rf'], 'delay': 0.0 if pulse_first else 2e-3}, 'adc': {**event['adc'], 'delay': 1e-3}}
        else:
            shared.append(event)
    if pulse_first:
        rec.check_supported(shared, k, matrix)
    else:                                       # the pulse only comes after the first echo
        with pytest.raises(UnsupportedAcquisitionError, match='refocusing'):
            rec.check_supported(shared, k, matrix)


@pytest.mark.parametrize('defect,reason', [
    ('nonconstant_ky', 'ky is not constant'), ('duplicate_ky', 'duplicate ky'),
    ('through_plane', 'kz is not constant'), ('reversal', 'monotonic'),
])
def test_tse_does_not_relax_trajectory_validation(defect, reason):
    k, events, matrix, _ = tse_acquisition()
    if defect == 'nonconstant_ky': k[0, 1, 1] += 1
    elif defect == 'duplicate_ky': k[1, :, 1] = k[0, :, 1]
    elif defect == 'through_plane': k[0, :, 2] = 0.1 * abs(k[1, 0, 1] - k[0, 0, 1])   # a tenth of a line step
    else: k[0, 2, 0] = k[0, 0, 0]-1
    with pytest.raises(UnsupportedAcquisitionError, match=reason):
        rec.check_supported(events, k, matrix)
