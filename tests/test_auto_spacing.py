"""spacing_mm 'auto': the gradient moments of a sequence decide the isochromat lattice spacing."""

import numpy as np
import pytest

from camrie_tools import cli, configuration, isochromats
from camrie_tools.errors import ConfigurationError, SequenceError
from camrie_tools.sequence import sequence_k_extent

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


def test_k_extent_of_a_missing_or_unsupported_file(tmp_path):
    with pytest.raises(SequenceError):
        sequence_k_extent(tmp_path / "sequence.mtrk")
