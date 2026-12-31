"""spacing_mm 'auto': the gradient moments of a sequence decide the isochromat lattice spacing."""

import json

import numpy as np
import pytest

from camrie_tools import cli, configuration, isochromats, slice_layout
from camrie_tools.errors import ConfigurationError, SequenceError
from camrie_tools.sequence import sequence_k_extent
from test_slice_layout import spin_echo_mtrk

VOXEL = (3.90625, 3.90625, 2.98)


def test_auto_spacing_follows_the_gradient_moments_and_voxel_caps():
    spacing = isochromats.auto_spacing_mm([640.0, 128.0, 1333.0], VOXEL)
    assert spacing[0] == pytest.approx(0.5 / 0.640)           # k·d = 0.5 on the readout axis
    assert spacing[1] == pytest.approx(VOXEL[1] / 2)          # small k: the voxel cap decides
    assert spacing[2] == pytest.approx(0.5 / 1.333)           # spoiler along the slice
    assert isochromats.auto_spacing_mm([0.0, 0.0, 1e9], VOXEL)[2] == isochromats.MIN_AUTO_SPACING_MM


def test_a_coarse_regular_lattice_is_flagged_and_auto_is_not():
    k = [640.0, 128.0, 1333.0]
    coarse = {"spacing_mm": (0.75, 0.75, 0.75)}                # k·d = 1.0 along the slice: no spoiling at all
    messages = isochromats.aliasing_warnings(["regular"], coarse, k, VOXEL)
    assert len(messages) == 1 and messages[0].startswith("slice axis") and "1.00 cycles" in messages[0]
    resolved, report = isochromats.resolve_auto_spacing({"spacing_mm": "auto"}, k, VOXEL)
    assert report["spacing_mm"] == list(resolved["spacing_mm"])
    assert isochromats.aliasing_warnings(["regular"], resolved, k, VOXEL) == []


def test_only_coherent_lattices_are_flagged():
    k, coarse = [640.0, 128.0, 1333.0], {"spacing_mm": (2.0, 2.0, 2.0)}
    assert isochromats.aliasing_warnings(["stratified"], {**coarse, "jitter": 1.0}, k, VOXEL) == []
    assert isochromats.aliasing_warnings(["stratified"], {**coarse, "jitter": 0.0}, k, VOXEL)
    assert isochromats.aliasing_warnings(["halton"], {"samples_per_voxel": 8}, k, VOXEL) == []
    # subdivisions are a lattice too: voxel / subdivisions
    assert isochromats.aliasing_warnings(["regular"], {"subdivisions": (1, 1, 1)}, k, VOXEL)


def test_configuration_accepts_auto_and_rejects_other_words():
    raw = {"isochromats": {"methods": ["regular"], "parameters": {"spacing_mm": "AUTO"}}}
    parameters = configuration._parameters(raw["isochromats"]["parameters"], ("regular",), "sequence", [])
    assert parameters["spacing_mm"] == "auto"
    errors = []
    configuration._parameters({"spacing_mm": "fine"}, ("regular",), "sequence", errors)
    assert errors and "auto" in errors[0]


def test_auto_scale_coarsens_the_automatic_spacing_and_needs_auto():
    k = [640.0, 128.0, 1333.0]
    base = isochromats.auto_spacing_mm(k, VOXEL)
    resolved, report = isochromats.resolve_auto_spacing({"spacing_mm": "auto", "auto_scale": (1.0, 1.0, 2.0)}, k, VOXEL)
    assert resolved["spacing_mm"] == pytest.approx((base[0], base[1], 2 * base[2]))
    assert "auto_scale" not in resolved and report["auto_scale"] == [1.0, 1.0, 2.0]
    assert isochromats.aliasing_warnings(["regular"], resolved, k, VOXEL)           # k·d = 1 along the slice
    assert isochromats.aliasing_warnings(["stratified"], {**resolved, "jitter": 1.0}, k, VOXEL) == []
    ok = configuration._parameters({"spacing_mm": "auto", "auto_scale": [1, 1, 2]}, ("stratified",), "sequence", [])
    assert ok["auto_scale"] == (1.0, 1.0, 2.0)
    errors = []
    configuration._parameters({"auto_scale": [1, 1, 2]}, ("regular",), "sequence", errors)
    assert errors and "auto" in errors[0]


def test_cli_spacing_option():
    assert cli._spacing_option(["auto"]) == "auto"
    assert cli._spacing_option(["1", "2", "3"]) == [1.0, 2.0, 3.0]
    for bad in (["1", "2"], ["fast"]):
        with pytest.raises(ConfigurationError):
            cli._spacing_option(bad)


def _write_sequence(path, gz_spoiler_area, refocus):
    pp = pytest.importorskip("pypulseq")
    system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s", rf_dead_time=100e-6)
    seq = pp.Sequence(system)
    seq.set_definition("FOV", [0.25, 0.25, 0.005])
    rf, gz, gz_reph = pp.make_sinc_pulse(flip_angle=np.pi / 2, duration=1e-3, slice_thickness=5e-3, apodization=0.5,
                                         time_bw_product=4, system=system, return_gz=True, use="excitation")
    seq.add_block(rf, gz)
    seq.add_block(gz_reph)
    seq.add_block(pp.make_trapezoid("x", area=-300.0, duration=1e-3, system=system))
    if refocus:
        rf180, gz180, _ = pp.make_sinc_pulse(flip_angle=np.pi, duration=1e-3, slice_thickness=5e-3, apodization=0.5,
                                             time_bw_product=4, system=system, return_gz=True, use="refocusing")
        seq.add_block(rf180, gz180)
    seq.add_block(pp.make_trapezoid("z", area=gz_spoiler_area, duration=2e-3, system=system))
    seq.write(str(path))
    return path


def test_k_extent_resets_at_excitation_and_follows_the_spoiler(tmp_path):
    k = sequence_k_extent(_write_sequence(tmp_path / "gre.seq", 1500.0, refocus=False))
    assert k[0] == pytest.approx(300.0, rel=1e-3)             # the prephaser
    assert k[2] == pytest.approx(1500.0, rel=1e-3)            # the spoiler after the slice-select rephasing
    assert k[1] == 0.0


def test_k_extent_flips_at_a_refocusing_pulse(tmp_path):
    k = sequence_k_extent(_write_sequence(tmp_path / "se.seq", 1500.0, refocus=True))
    assert k[0] == pytest.approx(300.0, rel=1e-3)             # still the prephaser; the sign flip does not add


def test_auto_spacing_of_a_spoiled_gradient_echo_does_not_fall_back_in_phase():
    # gre2d: 0.5 / k_max gives half a turn per repetition on readout and slice, so everything is in phase after two
    k, voxel = [742.3, 246.2, 423.4], [260 / 128, 260 / 128, 5.0]
    half_turns = {"interval_ms": 20.0, "moment_per_m": [742.3, 0.0, 423.4]}
    old = isochromats.auto_spacing_mm(k, voxel)
    assert isochromats.returning_signal(old, voxel, half_turns) > 0.6
    assert "comes back" in isochromats.aliasing_warnings(["regular"], {"spacing_mm": old}, k, voxel, half_turns)[0]

    resolved, report = isochromats.resolve_auto_spacing({"spacing_mm": "auto"}, k, voxel, half_turns)
    new = resolved["spacing_mm"]
    assert report["returning_signal"] <= isochromats.MAX_RETURNING_SIGNAL
    assert all(a <= b for a, b in zip(new, old)) and new[1] == old[1] and np.prod(old) / np.prod(new) < 6
    # at a long repetition time the signal has decayed: nothing changes
    slow = {**half_turns, "interval_ms": 1000.0}
    assert list(isochromats.resolve_auto_spacing({"spacing_mm": "auto"}, k, voxel, slow)[0]["spacing_mm"]) == old


def test_moment_left_by_a_repetition():
    moment = slice_layout.repetition_moment
    same = [(0.01 * i, 0.0, (700.0, 5.0 * i, 400.0)) for i in range(6)]
    assert moment(same)["moment_per_m"] == [700.0, 0.0, 400.0]       # the phase encoding is not rewound: it never adds up
    assert moment(same)["interval_ms"] == pytest.approx(10.0)
    assert moment([(t, 500.0 * (i % 2), k) for i, (t, _, k) in enumerate(same)]) is None      # two slices
    assert moment(same[:1]) is None


def test_k_extent_of_an_mtrk_file_follows_the_declared_pulses(tmp_path):
    data = spin_echo_mtrk("ctr(1)")                             # 8 lines of 5 1/m; slice gradient of 1 ms under each pulse
    path = tmp_path / "se.mtrk"
    path.write_text(json.dumps(data))
    half_slab = 0.5 * 0.01 * slice_layout.GAMMA_HZ_PER_T * 1e-3
    np.testing.assert_allclose(sequence_k_extent(path), [0.0, 20.0, half_slab], rtol=1e-6)
    # an excitation instead of the refocusing pulse starts again: only its own half lobe is left
    data["objects"]["re"]["purpose"] = "excitation"
    data["instructions"]["tr"]["steps"][3]["time"] = 2500       # the gradient now starts at the center of the pulse
    path.write_text(json.dumps(data))
    np.testing.assert_allclose(sequence_k_extent(path), [0.0, 20.0, 2 * half_slab], rtol=1e-6)


def test_k_extent_of_a_missing_or_unsupported_file(tmp_path):
    with pytest.raises(SequenceError):
        sequence_k_extent(tmp_path / "sequence.mtrk")
