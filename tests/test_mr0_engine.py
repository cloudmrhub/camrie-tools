"""MR-zero as a second engine. The comparison with KomaMRI is marked ``slow``; tests that need MR-zero are skipped without it."""
import json

import numpy as np
import pytest

from camrie_tools import cli, configuration, mr0_engine, simulation
from camrie_tools.errors import ConfigurationError

GAMMA = 42.577e6


def resolve_errors(**settings):
    with pytest.raises(ConfigurationError) as caught:
        configuration.resolve(configuration.raw_from_api(**settings))
    return str(caught.value)


def test_engine_is_one_setting_of_the_api_and_the_command_line():
    assert configuration.ExecutionConfig("cpu").engine == "koma"
    assert configuration.raw_from_api(engine="mr0")["execution"] == {"engine": "mr0"}
    namespace = cli.build_parser().parse_args(["run", "--engine", "mr0"])
    assert cli.raw_from_namespace(namespace)["execution"] == {"engine": "mr0"}
    assert "execution.engine" in resolve_errors(engine="jemris")
    assert "regular grid" in resolve_errors(engine="mr0", isochromat_method="sobol")
    assert "regular grid" not in resolve_errors(engine="mr0", isochromat_method="regular")
    assert "regular grid" not in resolve_errors(engine="koma", isochromat_method="sobol")


def test_julia_only_reads_the_sequence():
    backend = simulation.JuliaBackend("julia", "P")
    arguments = dict(sequence_file="s", manifest_path="m", out_dir="o", b0=3.0, n_threads=2, use_gpu=False)
    assert "--sequence-only" not in simulation.build_batch_command(backend, **arguments)
    assert simulation.build_batch_command(backend, **arguments, sequence_only=True)[-1] == "--sequence-only"


def test_missing_package_is_reported_with_the_command_to_install_it(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "MRzeroCore", None)
    with pytest.raises(ConfigurationError, match=r"camrie-tools\[mr0\]"):
        mr0_engine.check_available()


def test_voxel_spacing():
    parameters, report = mr0_engine.voxel_spacing({"spacing_mm": "auto", "auto_scale": (1, 1, 2)}, (2.0, 3.0, 5.0))
    assert parameters == {"spacing_mm": (1.0, 1.5, 1.25)} and report["spacing_mm"] == [1.0, 1.5, 1.25]
    assert mr0_engine.voxel_spacing({"subdivisions": (2, 4, 5)}, (2.0, 2.0, 5.0)) == ({"spacing_mm": (1.0, 0.5, 1.0)}, None)
    with pytest.raises(ConfigurationError, match="two points per image voxel"):
        mr0_engine.voxel_spacing({"subdivisions": (1, 2, 1)}, (2.0, 2.0, 5.0))


def test_gradient_moment_is_exact_on_ramps():
    moment = mr0_engine._Moment([1, 1, 2, 4, 5, 5], [0, 0, 3, 3, 0, 0], 2.0)
    np.testing.assert_allclose(moment([0, 1, 1.5, 2, 3, 5, 9]), [0, 0, 0.75, 3, 9, 18, 18])


def bloch(t, b1, offset, center, gradient, z, start):
    """Independent small-step Bloch rotation, dM/dt = gamma M x B, then the precession from the end back to the center."""
    m = np.array(start, float)
    for t0, t1, a, b in zip(t, t[1:], b1, b1[1:]):
        for part in range(20):
            middle, dt = t0 + (t1 - t0) * (part + 0.5) / 20, (t1 - t0) / 20
            value = np.interp(middle, [t0, t1], [0, 1]) * (b - a) + a
            value = value * np.exp(-2j * np.pi * offset * (middle - center))
            field = np.array([value.real, value.imag, gradient * z])
            size = np.linalg.norm(field)
            if size:
                axis, angle = field / size, -2 * np.pi * GAMMA * size * dt
                m = m * np.cos(angle) + np.cross(axis, m) * np.sin(angle) + axis * (axis @ m) * (1 - np.cos(angle))
    back = np.exp(2j * np.pi * GAMMA * gradient * z * (t[-1] - center))
    return (m[0] + 1j * m[1]) * back, m[2]


@pytest.mark.parametrize("offset", [0.0, 1500.0])
def test_slice_profile_of_an_excitation_agrees_with_the_bloch_equation(offset):
    t = 0.01 + np.linspace(0, 2e-3, 81)
    center = 0.011
    shape = np.sinc((t - center) / 5e-4) * np.hanning(81)
    b1 = shape * np.radians(60) / (2 * np.pi * GAMMA * np.sum((shape[1:] + shape[:-1]) / 2 * np.diff(t))) * np.exp(0.7j)
    gradient, z = 8e-3, np.linspace(-6e-3, 8e-3, 8)
    moment = mr0_engine._Moment([t[0], t[0], t[-1], t[-1]], [0, gradient, gradient, 0], GAMMA)
    angle, phase = mr0_engine.pulse_rotation(t, b1, offset, center, moment, z, GAMMA, excitation=True)
    for position, turn, direction in zip(z, angle, phase):
        plane, along = bloch(t, b1, offset, center, gradient, position, (0, 0, 1))
        assert np.cos(turn) == pytest.approx(along, abs=2e-3)
        assert abs(np.sin(turn) * np.exp(1j * direction) - plane) < 5e-3
    assert np.degrees(angle).max() > 45 and np.degrees(angle).min() < 5      # the slice and what lies outside it
    assert abs(z[np.argmax(angle)] - offset / (GAMMA * gradient)) < 1.5e-3   # where the frequency offset points


def write_plan(folder, flips_deg, phases_deg, te=5e-3, tr=20e-3, n=4):
    """Short block pulses, no slice gradient, one readout of ``n`` samples around each echo time."""
    width, t, b1, centers, t_adc, events = 1e-5, [], [], [], [], []
    for i, (flip, phase) in enumerate(zip(flips_deg, phases_deg)):
        start = i * tr
        t += [start, start, start + width, start + width]
        b1 += [0, *(2 * [np.radians(flip) / (2 * np.pi * GAMMA * width) * np.exp(1j * np.radians(phase))]), 0]
        centers.append(start + width / 2)
        t_adc += list(start + te + 1e-5 * np.arange(n))
        events += [{"rf": {"use": "Excitation"}, "adc": None}, {"rf": None, "adc": {"N": n}}]
    gradient = {"gx_t": [], "gx_a": [], "gy_t": [], "gy_a": [], "gz_t": [], "gz_a": []}
    np.savez(folder / "sequence_waveforms.npz", rf_t=t, rf_b1=b1, rf_df=np.zeros(len(t)), rf_center=centers,
             rf_lengths=np.full(len(flips_deg), 4), gamma_Hz_per_T=[GAMMA], **{k: np.array(v, float) for k, v in gradient.items()})
    np.savez(folder / "trajectory.npz", t=t_adc, k=np.zeros((len(t_adc), 3)),
             phase_compensation=np.repeat(np.exp(-1j * np.radians(phases_deg)), n))
    (folder / "sequence_events.json").write_text(json.dumps(events))


def phantom_file(folder, **values):
    data = dict(x=[0.0, 0.01], y=[0.0, 0.0], z=[0.0, 0.0], rho=[1.0, 2.0], t1=[1.0, 0.5], t2=[0.1, 0.05], dw=[0.0, 100.0])
    return simulation.save_phantom_hdf5({**data, **values}, str(folder / "phantom.h5"))


def test_free_decay_has_the_amplitude_phase_and_coils_of_the_bloch_equation(tmp_path):
    pytest.importorskip("MRzeroCore")
    write_plan(tmp_path, [90], [30])
    coils = simulation.save_coil_maps(str(tmp_path / "c.npz"), [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1],
                                      np.tile(np.array([1.0, 0.5j]), (2, 2, 2, 1)))
    signals, infos = mr0_engine.simulate(str(tmp_path), [phantom_file(tmp_path)], spacing_mm=(1, 1, 1), coil_paths=[coils])
    times = 5e-3 - 5e-6 + 1e-5 * np.arange(4)
    expected = 1j * (np.exp(-times / 0.1) + 2 * np.exp(-times / 0.05) * np.exp(-100j * times))   # KomaMRI: -dw t
    np.testing.assert_allclose(signals[0], [expected, 0.5j * expected], rtol=2e-3)
    assert infos[0]["profile_lengths"] == [4] and infos[0]["n_coils"] == 2


@pytest.mark.slow
@pytest.mark.parametrize("name, limit", [("gre", 0.05), ("se", 0.05), ("tse", 0.05)])
def test_both_engines_give_the_same_kspace(tmp_path, name, limit):
    """A small disc: MR-zero with few voxels against KomaMRI with a fine grid (a spoiled GRE, a spin echo
    and a turbo spin echo with two slices)."""
    pytest.importorskip("MRzeroCore")
    import SimpleITK as sitk

    from camrie_tools.pipeline import run_pipeline
    from small_sequences import write_body_model, write_sequence

    maps = write_body_model(tmp_path)
    sequence = write_sequence(tmp_path / f"{name}.seq", name)
    kspace = {}
    for engine, spacing in (("mr0", "auto"), ("koma", [0.8, 0.8, 0.2])):
        out = tmp_path / engine
        run_pipeline(**maps, sequence_file=sequence, output_dir=str(out), engine=engine, isochromat_method="regular",
                     method_parameters={"spacing_mm": spacing}, seed=1, apply_hamming=False)
        kspace[engine] = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "kspace.nii.gz")))
    factor = np.vdot(kspace["mr0"], kspace["koma"]) / np.vdot(kspace["mr0"], kspace["mr0"])
    assert abs(factor) == pytest.approx(1, abs=0.05) and abs(np.degrees(np.angle(factor))) < 8
    assert np.linalg.norm(kspace["koma"] - factor * kspace["mr0"]) < limit * np.linalg.norm(kspace["koma"])
