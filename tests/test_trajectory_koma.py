"""Real backend trajectory and receiver-phase validation without RF-role guesses."""
import json
import numpy as np
import pytest
import pypulseq as pp
from camrie_tools import simulation
from camrie_tools.reconstruction import cartesian2d as rec
from camrie_tools.sequence import sequence_path
import trajectory_support as ts

pytestmark = pytest.mark.slow

@pytest.fixture(scope='module')
def spin_echo(tmp_path_factory):
    work = tmp_path_factory.mktemp('real_spin_echo')
    case = ts.describe('pd_seq', sequence_path('PD-Weighted_Spin_Echo.seq'))
    result = ts.run_case(work, case)
    analysis = ts.analyse(case, result)
    (work/'validation.json').write_text(json.dumps(analysis, indent=2))
    return case, result, analysis

def test_real_spin_echo_trajectory_units_polarity_refocusing_and_voxels(spin_echo):
    case, result, analysis = spin_echo
    info = analysis['k']
    assert rec.TRAJECTORY_SOURCE == 'k'
    fits = info['fit_residuals']
    assert fits['+kx+ky'] < .1, fits
    assert min(fits[v] for v in ('-kx+ky','+kx-ky','-kx-ky')) > max(.3, 3*fits['+kx+ky']), fits
    assert 'assembly_error' not in info, info
    assert info['peak_voxel_error'] == [(0,0)]*3
    assert info['peak_to_noise'] > 20
    assert info['dky_times_fov'] == pytest.approx(1, abs=.03)
    with np.load(result.trajectory_path) as data:
        signal = result.kspace[0]
        k = data['k'].reshape(signal.shape+(3,))
        assert data['t'].shape == (signal.size,)
        assert np.all(np.diff(data['t']) > 0)
        assert set(data.files) == {'k','t','phase_compensation'}
    with open(result.events_path) as handle:
        events = json.load(handle)
    rec.check_supported(events, k, (case.ny, info['nx']))
    assert result.report['sequence_loads'] == 1 and result.report['sequence_unchanged']

def test_real_receiver_phase_is_applied_exactly_once(tmp_path):
    # One on-resonance point, one hard excitation, no gradients, known ADC phases.
    # Unlike the trajectory fit, this analytic test has no fitted phase factors.
    # Each readout has the phase as written, once; its sign is that of the rotation sense of the backend (KomaMRI turns
    # the other way than Pulseq), which must be the same for pulses and readouts: see the next test.
    phases = np.array([0., .37, 1.13])
    seq = pp.Sequence()
    seq.add_block(pp.make_block_pulse(flip_angle=np.pi/2, duration=1e-3, use='excitation'))
    for phase in phases:
        seq.add_block(pp.make_adc(num_samples=8, duration=8e-4, phase_offset=float(phase)))
    path = tmp_path/'receiver_phase.seq'
    seq.write(str(path))
    phantom = simulation.save_phantom_hdf5({'x':[0.], 'y':[0.], 'z':[0.], 'rho':[1.],
                                            't1':[1e6], 't2':[1e6], 'dw':[0.]}, str(tmp_path/'point.h5'))
    result = simulation.run_slice_batch(path, [phantom], [str(tmp_path/'sim')], n_threads=1)
    signal = result.kspace[0]
    assert signal.shape == (3,8) and np.abs(signal[0,0]) > .99
    sense = np.sign(np.angle(signal[1,0]/signal[0,0]))
    expected = np.broadcast_to(np.exp(1j*sense*phases[:,None]), signal.shape)
    np.testing.assert_allclose(signal/signal[0,0], expected, rtol=2e-5, atol=2e-5)
    with np.load(result.trajectory_path) as data:
        np.testing.assert_allclose(data['phase_compensation'].reshape(signal.shape), expected, atol=1e-7)
        np.testing.assert_allclose(data['k'], 0, atol=1e-12)
    (tmp_path/'receiver_validation.json').write_text(json.dumps({
        'phases_rad': phases.tolist(), 'max_complex_error': float(np.max(abs(signal/signal[0,0]-expected))),
        'versions': result.report['koma_versions'], 'receiver_phase_applications': 1}, indent=2))


def test_pulse_and_receiver_phases_have_the_same_sense(tmp_path):
    """A readout with the phase of its excitation gives the signal of phase 0 (RF spoiling depends on it)."""
    phantom = simulation.save_phantom_hdf5({'x':[0.], 'y':[0.], 'z':[0.], 'rho':[1.],
                                            't1':[1e6], 't2':[1e6], 'dw':[0.]}, str(tmp_path/'point.h5'))
    signals = []
    for n, phase in enumerate((0., .9)):
        seq = pp.Sequence()
        seq.add_block(pp.make_block_pulse(flip_angle=np.pi/2, duration=1e-3, phase_offset=phase, use='excitation'))
        seq.add_block(pp.make_adc(num_samples=8, duration=8e-4, phase_offset=phase))
        path = tmp_path/f'phase_{n}.seq'
        seq.write(str(path))
        signals.append(simulation.run_slice_batch(path, [phantom], [str(tmp_path/f'sim_{n}')], n_threads=1).kspace[0])
    np.testing.assert_allclose(signals[1], signals[0], atol=2e-5)
