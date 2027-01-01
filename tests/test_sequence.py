"""Sequence interpretation (v2): values equal the file, missing quantities are None, files are never modified.

Covers R9.1, R9.3, R9.5, R9.6, R9.8, R9.9, R9.10, R9.12, R9.13, R6.3 and R19.5 (tasks 10.2-10.5).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from sequence_fixtures import QUANTITY_NAMES, variant_name, write_mtrk

from camrie_tools import cli, pipeline
from camrie_tools import configuration as cfg
from camrie_tools.errors import ConfigurationError, SequenceError
from camrie_tools.sequence import (QUANTITIES, read_sequence_params, sequence_path, sequence_report, sequence_sha256)

BUNDLED_SEQ = sequence_path("PD-Weighted_Spin_Echo.seq")
BUNDLED_MTRK = sequence_path("PD-Weighted_Spin_Echo.mtrk")
SUBSETS = [frozenset(c) for n in (1, 2, 3) for c in itertools.combinations(QUANTITY_NAMES, n)]


def raw_pulseq_facts(path):
    """FOV, ADC counts, TR and duration read from the raw text of a .seq (no pypulseq, no shared code)."""
    sections, current = {}, None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = line.strip("[]")
            sections[current] = []
        elif current:
            sections[current].append(line.split())
    definitions = {row[0]: [float(v) for v in row[1:]] if row[0] != "Name" else row[1:] for row in sections["DEFINITIONS"]}
    raster = definitions["BlockDurationRaster"][0]
    blocks = [[int(v) for v in row] for row in sections["BLOCKS"]]          # num dur rf gx gy gz adc ext
    adc_samples = {int(row[0]): int(row[1]) for row in sections["ADC"]}
    adc_blocks = [b for b in blocks if b[6] > 0]
    starts = np.concatenate([[0.0], np.cumsum([b[1] * raster for b in blocks])])
    first_rf = next(b[2] for b in blocks if b[2] > 0)
    excitation_starts = [starts[i] for i, b in enumerate(blocks) if b[2] == first_rf]
    return {"fov_mm": [definitions["FOV"][0] * 1e3, definitions["FOV"][1] * 1e3],
            "slice_thickness_mm": definitions["FOV"][2] * 1e3, "nP": len(adc_blocks),
            "nF_raw": max(adc_samples[b[6]] for b in adc_blocks), "n_adc": sum(adc_samples[b[6]] for b in adc_blocks),
            "tr_s": excitation_starts[1] - excitation_starts[0], "duration_s": float(starts[-1])}


def test_bundled_pulseq_values_equal_the_file():
    expected = raw_pulseq_facts(BUNDLED_SEQ)
    p = read_sequence_params(BUNDLED_SEQ)
    for name in ("nP", "nF_raw", "n_adc"):
        assert p[name] == expected[name]                              # exact for integers
    for name in ("slice_thickness_mm", "duration_s"):
        assert p[name] == pytest.approx(expected[name], rel=1e-9)
    np.testing.assert_allclose(p["fov_mm"], expected["fov_mm"], rtol=1e-9)
    # This older file has no declared RF purposes or explicit TR/TE definitions.
    # The former assertion guessed excitation from pulse amplitude; D54 forbids that inference.
    assert p["tr_s"] is None and p["te_s"] is None
    # readout oversampling is not written in this Pulseq file; it is inferred from the physical ADC trajectory (D61)
    # and labelled as such. The last sample of each profile sits off the uniform grid and lies outside the plateau.
    assert p["nF"] == 128 and p["oversampling"] == pytest.approx(2.0, rel=1e-3)
    assert p["missing"] == ["readout_os_requested", "readout_os_effective", "tr_s", "te_s"]
    assert p["source"]["nF"] == p["source"]["oversampling"] == "trajectory"
    assert {p["source"][q] for q in QUANTITIES if p[q] is not None} <= {"file", "derived", "trajectory"}
    assert p["source"]["fov_mm"] == "file" and p["source"]["nP"] == "derived"
    analysis = p["readout_analysis"]
    assert analysis["status"] == "inferred"
    assert analysis["nonuniform_edge_steps"] == 1 and analysis["plateau_fraction"] > 0.99
    assert set(p) == set(QUANTITIES) | {"source", "missing", "readout_analysis", "slice_layout"}
    assert p["slice_layout"]["problems"] == [] and p["slice_layout"]["slice_offsets_mm"] == [0.0]


def test_bundled_mtrk_values_equal_the_file():
    raw = json.loads(Path(BUNDLED_MTRK).read_text())
    adc = next(o for o in raw["objects"].values() if o.get("type") == "adc")
    rf = next(o for o in raw["objects"].values() if o.get("purpose") == "excitation")
    p = read_sequence_params(BUNDLED_MTRK)
    assert (p["nP"], p["nF"], p["oversampling"]) == (raw["infos"]["pelines"], adc["samples"], 2)
    # The request is preserved, while KomaInterface's emitted ADC count is reported separately.
    assert raw["settings"]["readout_os"] == 2
    assert p["readout_os_requested"] == 2 and p["readout_os_effective"] == 2
    assert p["source"]["readout_os_requested"] == "file"
    assert p["source"]["readout_os_effective"] == "backend"
    assert p["source"]["oversampling"] == "backend"
    assert p["nF_raw"] == 2 * adc["samples"] and p["source"]["nF_raw"] == "file"
    assert p["n_adc"] == raw["infos"]["pelines"] * 2 * adc["samples"]
    assert p["fov_mm"] == [float(raw["infos"]["fov"])] * 2 and p["slice_thickness_mm"] == float(rf["thickness"])
    # an MTRK file that writes no timing definition leaves TR, TE and the duration missing
    assert p["missing"] == ["duration_s", "tr_s", "te_s"]
    assert p["source"]["fov_mm"] == "file"


def test_explicit_mtrk_times_carry_their_unit_in_the_key_and_ambiguous_keys_are_ignored(tmp_path):
    p = read_sequence_params(write_mtrk(tmp_path / "t.mtrk", times={"tr_ms": 500.0, "te_us": 12000.0}))
    assert p["tr_s"] == pytest.approx(0.5, rel=1e-12) and p["te_s"] == pytest.approx(0.012, rel=1e-12)
    assert p["source"]["tr_s"] == p["source"]["te_s"] == "file"
    q = read_sequence_params(write_mtrk(tmp_path / "u.mtrk", times={"TR": 500.0, "te": 12}))
    assert q["tr_s"] is None and q["te_s"] is None                      # no unit is ever assumed


def build_pulseq(path, *, fov=True, te_gap=4e-3, repetitions=3, definitions=None):
    """A small excitation + delay + ADC sequence whose TE and TR follow from the construction."""
    import pypulseq as pp

    system = pp.Opts(max_grad=28, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s", rf_ringdown_time=20e-6,
                     rf_dead_time=100e-6, adc_dead_time=10e-6)
    seq = pp.Sequence(system)
    rf = pp.make_sinc_pulse(flip_angle=math.pi / 2, duration=1e-3, system=system, time_bw_product=4, apodization=0.5,
                            use='excitation')
    adc = pp.make_adc(num_samples=64, duration=6.4e-3, delay=2e-4, system=system)
    for _ in range(repetitions):
        seq.add_block(rf)
        seq.add_block(pp.make_delay(te_gap))
        seq.add_block(adc)
        seq.add_block(pp.make_delay(20e-3))
    if fov:
        seq.set_definition("FOV", [0.2, 0.2, 0.005])
    for key, value in (definitions or {}).items():
        seq.set_definition(key, value)
    seq.write(str(path))
    first = pp.calc_duration(rf)
    return {"te": (first + te_gap + adc.delay + 64 * adc.dwell / 2) - (rf.delay + rf.center),
            "tr": first + te_gap + pp.calc_duration(adc) + 20e-3, "n_adc": 64 * repetitions, "nP": repetitions}


def build_cartesian_readout(path, samples=16, profiles=3, kx_step=2.5):
    """Write a small Pulseq acquisition with a known physical kx step per sample (m^-1).

    With the 200 mm FOV, ``kx_step`` 2.5 gives 2x readout coverage and 5.0 gives exactly 1x.
    """
    import pypulseq as pp

    system = pp.Opts(max_grad=1e6, grad_unit="Hz/m", max_slew=1e9, slew_unit="Hz/m/s",
                     rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=10e-6)
    seq = pp.Sequence(system)
    seq.set_definition("FOV", [0.2, 0.2, 0.005])
    dwell = 1e-3
    adc = pp.make_adc(num_samples=samples, duration=samples * dwell, delay=1e-3, system=system)
    gradient = pp.make_trapezoid(
        channel="x", amplitude=kx_step / dwell, flat_time=samples * dwell,
        rise_time=1e-3, fall_time=1e-3, system=system
    )
    for _ in range(profiles):
        seq.add_block(gradient, adc)
    seq.write(str(path))
    return path


def test_pulseq_cartesian_trajectory_resolves_nominal_readout_and_oversampling(tmp_path):
    path = build_cartesian_readout(tmp_path / "cartesian.seq")
    p = read_sequence_params(path)

    assert (p["nP"], p["nF_raw"], p["nF"]) == (3, 16, 8)
    assert p["fov_mm"] == pytest.approx([200.0, 200.0])
    assert p["readout_os_requested"] is None and p["readout_os_effective"] is None
    assert p["oversampling"] == pytest.approx(2.0)
    assert p["source"]["nF"] == p["source"]["oversampling"] == "trajectory"
    assert p["readout_analysis"]["status"] == "inferred"
    assert p["readout_analysis"]["median_delta_kx_m_inv"] == pytest.approx(2.5)
    assert p["readout_analysis"]["acquired_fov_readout_mm"] == pytest.approx(400.0)


def test_pulseq_without_adc_reports_unavailable_trajectory_analysis(tmp_path):
    import pypulseq as pp

    seq = pp.Sequence()
    seq.set_definition("FOV", [0.2, 0.2, 0.005])
    seq.add_block(pp.make_delay(1e-3))
    path = tmp_path / "no-adc.seq"
    seq.write(str(path))

    p = read_sequence_params(path)

    assert p["readout_analysis"]["status"] == "not_attempted"
    assert "no ADC profiles" in p["readout_analysis"]["reason"]


@pytest.mark.parametrize(
    ("axis", "index", "expected_status"),
    [(0, 7, "nonuniform_readout"), (1, 7, "non_cartesian_readout")],
)
def test_incompatible_adc_trajectories_do_not_resolve_readout_matrix(
        tmp_path, monkeypatch, axis, index, expected_status):
    import pypulseq as pp

    path = build_cartesian_readout(tmp_path / "incompatible.seq")
    original = pp.Sequence.calculate_kspace

    def altered_trajectory(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        trajectory = result[0].copy()
        trajectory[axis, index] += 1.0
        return (trajectory, *result[1:])

    monkeypatch.setattr(pp.Sequence, "calculate_kspace", altered_trajectory)
    p = read_sequence_params(path)

    assert p["nF"] is None and p["oversampling"] is None
    assert p["source"]["nF"] == p["source"]["oversampling"] == "missing"
    assert p["readout_analysis"]["status"] == expected_status


def _shift_trajectory(monkeypatch, shifts):
    """Make calculate_kspace report a trajectory with ``{(axis, stacked sample index): offset}`` added."""
    import pypulseq as pp

    original = pp.Sequence.calculate_kspace

    def altered_trajectory(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        trajectory = result[0].copy()
        for (axis, index), offset in shifts.items():
            trajectory[axis, index] += offset
        return (trajectory, *result[1:])

    monkeypatch.setattr(pp.Sequence, "calculate_kspace", altered_trajectory)


@pytest.mark.parametrize(
    ("shifts", "edge_steps"),
    [
        ({(0, 15): 1.0, (0, 31): 1.0, (0, 47): 1.0}, 1),            # the last sample of every profile is off the grid
        ({(0, 0): -0.5, (0, 16): -0.5, (0, 32): -0.5, (0, 15): 0.5, (0, 31): 0.5, (0, 47): 0.5}, 2),
        ({(0, 15): 1.0, (1, 15): 1.0, (0, 31): 1.0, (1, 31): 1.0, (0, 47): 1.0, (1, 47): 1.0}, 1),
    ],
    ids=["last-sample", "both-ends", "last-sample-leaves-the-readout-line"],
)
def test_off_grid_end_samples_do_not_prevent_inferring_the_readout(tmp_path, monkeypatch, shifts, edge_steps):
    _shift_trajectory(monkeypatch, shifts)
    p = read_sequence_params(build_cartesian_readout(tmp_path / "plateau.seq"))

    assert (p["nP"], p["nF"]) == (3, 8)
    assert p["oversampling"] == pytest.approx(2.0)
    assert p["source"]["nF"] == p["source"]["oversampling"] == "trajectory"
    analysis = p["readout_analysis"]
    assert analysis["status"] == "inferred" and analysis["nonuniform_edge_steps"] == edge_steps
    assert "off-grid" in analysis["reason"]


def test_a_readout_without_a_dominant_uniform_plateau_is_not_inferred(tmp_path, monkeypatch):
    # Five of the fifteen steps of the first profile are stretched, so no uniform plateau covers 75% of it.
    _shift_trajectory(monkeypatch, {(0, index): 0.5 * min(index, 5) for index in range(1, 16)})
    p = read_sequence_params(build_cartesian_readout(tmp_path / "ragged.seq"))

    assert p["nF"] is None and p["oversampling"] is None
    assert p["readout_analysis"]["status"] == "nonuniform_readout"
    assert "plateau" in p["readout_analysis"]["reason"]


def test_a_tilted_readout_line_is_still_cartesian(tmp_path, monkeypatch):
    # The same ky step per sample in every profile is a tilt of the readout line, not a different trajectory.
    _shift_trajectory(monkeypatch, {(1, profile * 16 + sample): 0.3 * sample
                                    for profile in range(3) for sample in range(16)})
    p = read_sequence_params(build_cartesian_readout(tmp_path / "tilted.seq"))

    assert (p["nP"], p["nF"]) == (3, 8) and p["readout_analysis"]["status"] == "inferred"


def test_a_readout_that_changes_direction_between_profiles_is_not_cartesian(tmp_path, monkeypatch):
    _shift_trajectory(monkeypatch, {(1, 16 + sample): 1.0 * sample for sample in range(16)})   # only profile 1 tilts
    p = read_sequence_params(build_cartesian_readout(tmp_path / "radial.seq"))

    assert p["nF"] is None and p["readout_analysis"]["status"] == "non_cartesian_readout"


@pytest.mark.parametrize("kx_step", [5.0, 5.0 * 1.004, 5.0 / 1.004])
def test_a_readout_covering_the_nominal_fov_once_has_no_oversampling(tmp_path, kx_step):
    # Rounded gradient amplitudes and dwell times measure 1.00x, never a fractional nominal matrix.
    p = read_sequence_params(build_cartesian_readout(tmp_path / "unity.seq", kx_step=kx_step))

    assert (p["nP"], p["nF"], p["nF_raw"]) == (3, 16, 16)
    assert p["oversampling"] == 1.0 and p["source"]["nF"] == p["source"]["oversampling"] == "trajectory"
    assert p["readout_analysis"]["status"] == "inferred"


def test_a_readout_covering_less_than_the_nominal_fov_is_not_inferred(tmp_path):
    p = read_sequence_params(build_cartesian_readout(tmp_path / "under.seq", kx_step=6.0))

    assert p["nF"] is None and p["readout_analysis"]["status"] == "undersampled_readout"


def test_pulseq_te_and_tr_follow_the_block_timing(tmp_path):
    expected = build_pulseq(tmp_path / "t.seq")
    p = read_sequence_params(tmp_path / "t.seq")
    assert p["te_s"] == pytest.approx(expected["te"], rel=1e-9, abs=1e-9)
    assert p["tr_s"] == pytest.approx(expected["tr"], rel=1e-9, abs=1e-9)
    assert (p["nP"], p["n_adc"], p["nF_raw"]) == (expected["nP"], expected["n_adc"], 64)
    assert p["source"]["te_s"] == p["source"]["tr_s"] == "derived"
    np.testing.assert_allclose(p["fov_mm"], [200.0, 200.0], rtol=1e-9)
    assert p["slice_thickness_mm"] == pytest.approx(5.0, rel=1e-9)


def test_timing_written_in_the_definitions_is_read_as_file_values(tmp_path):
    build_pulseq(tmp_path / "t.seq", definitions={"TR": 0.25, "TE": 0.0123})
    p = read_sequence_params(tmp_path / "t.seq")
    assert (p["tr_s"], p["te_s"]) == (pytest.approx(0.25), pytest.approx(0.0123))
    assert p["source"]["tr_s"] == p["source"]["te_s"] == "file"


# ---------------------------------------------------------------------------------------------------------------------
# Missing quantities and errors (R9.9, R9.10, R9.12)
# ---------------------------------------------------------------------------------------------------------------------

def test_quantities_the_file_does_not_encode_are_none_with_source_missing(tmp_path):
    p = read_sequence_params(write_mtrk(tmp_path / "bare.mtrk"))
    assert all(p[q] is None for q in QUANTITIES) and p["missing"] == list(QUANTITIES)
    assert set(p["source"].values()) == {"missing"}
    build_pulseq(tmp_path / "nofov.seq", fov=False)
    q = read_sequence_params(tmp_path / "nofov.seq")
    assert q["fov_mm"] is None and q["slice_thickness_mm"] is None and q["source"]["fov_mm"] == "missing"
    assert {"fov_mm", "slice_thickness_mm"} <= set(q["missing"]) and q["nP"] == 3


@pytest.mark.parametrize("subset", SUBSETS, ids=lambda s: "+".join(sorted(s)))
def test_each_encoded_quantity_is_reported_independently(subset, tmp_path):
    p = read_sequence_params(write_mtrk(tmp_path / "s.mtrk", matrix="matrix" in subset, fov="fov_mm" in subset,
                                        thickness="slice_thickness_mm" in subset))
    assert (p["fov_mm"] is not None) == ("fov_mm" in subset)
    assert (p["slice_thickness_mm"] is not None) == ("slice_thickness_mm" in subset)
    assert (p["nP"] is not None and p["nF"] is not None) == ("matrix" in subset)


def test_unreadable_files_raise_a_sequence_error_naming_the_file(tmp_path):
    cases = {"wrong.txt": b"not a sequence", "broken.mtrk": b"{ not json", "empty.mtrk": b"{}", "broken.seq": b"garbage",
             "list.mtrk": b"[1, 2]"}
    for name, content in cases.items():
        (tmp_path / name).write_bytes(content)
        with pytest.raises(SequenceError) as info:
            read_sequence_params(tmp_path / name)
        assert str(tmp_path / name) in str(info.value), name
    with pytest.raises(SequenceError, match="not found"):
        read_sequence_params(tmp_path / "missing.seq")
    with pytest.raises(SequenceError, match="extension"):
        read_sequence_params(tmp_path / "wrong.txt")


# ---------------------------------------------------------------------------------------------------------------------
# Immutability and the absence of rewriting code (R9.3, R9.8)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", [BUNDLED_SEQ, BUNDLED_MTRK], ids=["seq", "mtrk"])
def test_reading_and_reporting_never_modify_the_sequence_file(source, tmp_path):
    copy = tmp_path / os.path.basename(source)
    shutil.copy(source, copy)
    before = hashlib.sha256(copy.read_bytes()).hexdigest()
    mtime = copy.stat().st_mtime_ns
    read_sequence_params(copy)
    report = sequence_report(copy)
    assert hashlib.sha256(copy.read_bytes()).hexdigest() == before == sequence_sha256(copy) == report["sha256"]
    assert copy.stat().st_mtime_ns == mtime
    assert report["mode"] == "native" and report["file"] == str(copy)
    assert {"nF", "nP", "oversampling", "fov_mm", "slice_thickness_mm", "n_adc"} <= set(report["encoding"])
    assert {"nF_raw", "readout_os_requested", "readout_os_effective"} <= set(report["encoding"])
    assert all(set(v) == {"value", "source"} for v in report["encoding"].values())
    assert sorted(p.name for p in tmp_path.iterdir()) == [copy.name]      # no sidecar or rewritten sequence appeared


def test_no_code_path_rewrites_or_rescales_a_sequence():
    root = Path(pipeline.__file__).parent
    forbidden = re.compile(r"rebuild_pulseq_matrix|configured_sequence|fov_rescale|SequenceRebuildError|write_seq\(|"
                           r"seq\.write\(|\.write_seq")
    hits = {p.name: m.group(0) for p in root.rglob("*.py") for m in [forbidden.search(p.read_text(encoding="utf-8"))] if m}
    assert not hits, hits
    assert not (root / "sequence_matrix.py").exists()
    assert not hasattr(pipeline, "_configure_sequence")
    from camrie_tools import geometry
    assert not hasattr(geometry, "_affine_for_matrix")


# ---------------------------------------------------------------------------------------------------------------------
# configuration.resolve: conflicts and missing quantities (R9.5, R9.6, R9.10, R9.13; Property 4)
# ---------------------------------------------------------------------------------------------------------------------

def base_kwargs(files, sequence, **extra):
    return dict(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"], sequence_file=sequence,
                output_dir=files["out"], **extra)


def resolve_errors(files, sequence, **extra):
    with pytest.raises(ConfigurationError) as info:
        cfg.resolve(cfg.raw_from_api(**base_kwargs(files, sequence, **extra)), "api")
    return str(info.value)


def sibling(files, encoded):
    return os.path.join(os.path.dirname(files["rho"]), variant_name(encoded))


@pytest.mark.parametrize(("name", "value", "message"), [
    ("matrix", [128, 128], "'matrix' was removed in CAMRIE v2"),
    ("matrix", [96, 128], "'matrix' was removed in CAMRIE v2"),
    ("fov_mm", [300.0, 300.0], "'fov_mm' was removed in CAMRIE v2"),
    ("slice_thickness_mm", 5.0, "'slice_thickness_mm' was removed in CAMRIE v2"),
])
def test_the_matrix_fov_and_slice_thickness_cannot_be_supplied(files, name, value, message):
    text = resolve_errors(files, files["seq"], **{name: value})
    assert message in text and "read from the Sequence_File" in text
    assert not os.path.exists(files["out"])


def test_values_equal_to_the_encoded_ones_are_read_from_the_file(files):
    rc = cfg.resolve(cfg.raw_from_api(**base_kwargs(files, files["seq"])), "api")
    geometry = rc.resolved["sequence_resolution"]["acquisition_geometry"]
    assert geometry == {"matrix": [128, 128], "fov_mm": [300.0, 300.0], "slice_thickness_mm": 5.0}
    sources = rc.resolved["sequence_resolution"]["acquisition_geometry_sources"]
    assert sources["fov_mm"]["source"] == sources["slice_thickness_mm"]["source"] == "sequence"
    assert set(rc.to_dict()["acquisition"]) == {"sequence", "b0"}


def test_a_pulseq_file_without_the_readout_oversampling_resolves_its_matrix_from_the_trajectory(files):
    rc = cfg.resolve(cfg.raw_from_api(**base_kwargs(files, BUNDLED_SEQ)), "api")
    resolution = rc.resolved["sequence_resolution"]
    assert resolution["acquisition_geometry"]["matrix"] == [128, 128]
    assert resolution["acquisition_geometry_sources"]["matrix"]["readout_matrix"] == "trajectory"
    assert resolution["readout_oversampling"]["oversampling"]["value"] == pytest.approx(2.0, rel=1e-3)


def test_a_sequence_that_encodes_nothing_names_every_missing_quantity_and_offers_no_override(files):
    message = resolve_errors(files, files["bare_seq"])
    assert "the matrix cannot be read from the Sequence_File" in message
    assert "does not encode fov_mm" in message and "does not encode slice_thickness_mm" in message
    assert "cannot be supplied" in message and "give acquisition." not in message


def test_configuration_exposes_physical_sequence_resolution(files, tmp_path):
    sequence = build_cartesian_readout(tmp_path / "resolved.seq")
    rc = cfg.resolve(cfg.raw_from_api(**base_kwargs(files, sequence)), "api")

    sequence_resolution = rc.resolved["sequence_resolution"]
    assert sequence_resolution["acquisition_geometry"]["matrix"] == [3, 8]
    assert sequence_resolution["acquisition_geometry_sources"]["matrix"]["readout_matrix"] == "trajectory"
    assert sequence_resolution["readout_oversampling"]["oversampling"] == {
        "value": pytest.approx(2.0), "source": "trajectory"
    }
    assert "matrix" not in rc.to_dict()["acquisition"]
    config_path = tmp_path / "resolved.yaml"
    cfg.save_yaml(rc, config_path)
    restored = cfg.resolve(cfg.load_yaml(config_path), "yaml")                 # the saved provenance re-validates
    assert restored.resolved["sequence_resolution"]["readout_oversampling"] == \
        sequence_resolution["readout_oversampling"]


def mentioned(message):
    """The quantities an error message reports as unreadable from the Sequence_File."""
    return {name for name in QUANTITY_NAMES
            if (name == "matrix" and "the matrix cannot be read" in message) or f"does not encode {name}" in message}


# Feature: camrie-v2, Property 4: Invalid inputs are rejected before simulation (missing quantities)
@pytest.mark.parametrize("missing", SUBSETS, ids=lambda s: "+".join(sorted(s)))
def test_missing_quantities_are_rejected_naming_exactly_that_subset(missing, files, tmp_path, monkeypatch, capsys):
    import subprocess

    def forbidden(*args, **kwargs):
        raise AssertionError("a simulation process was started")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    sequence = sibling(files, frozenset(QUANTITY_NAMES) - missing)       # encodes everything except `missing`
    out = os.path.join(str(tmp_path), "out")
    kwargs = dict(base_kwargs(files, sequence), output_dir=out)
    with pytest.raises(ConfigurationError) as api_error:                 # API route (through run_pipeline)
        pipeline.run_pipeline(**kwargs)
    assert mentioned(str(api_error.value)) == missing, str(api_error.value)
    raw = cfg.raw_from_api(**kwargs)                                      # YAML route
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(json.loads(json.dumps(raw))))
    with pytest.raises(ConfigurationError) as yaml_error:
        cfg.resolve(cfg.load_yaml(str(path)), "yaml")
    assert mentioned(str(yaml_error.value)) == missing
    status = cli.main(["run", "--rho", files["rho"], "--t1", files["t1"], "--t2", files["t2"], "--sequence", sequence,
                       "--output-dir", out])                              # CLI route
    assert status == 2 and mentioned(capsys.readouterr().err) == missing
    assert not os.path.exists(out)


def test_derived_echo_time_is_counted_from_the_pulse_of_the_readout_not_from_the_first_dummy(tmp_path):
    import pypulseq as pp

    seq = pp.Sequence()
    rf = pp.make_block_pulse(flip_angle=0.2, duration=1e-3, use="excitation")
    gx = pp.make_trapezoid("x", flat_area=250.0, flat_time=3.2e-3)
    adc = pp.make_adc(64, duration=3.2e-3, delay=gx.rise_time)
    for repetition in range(5):                                  # three dummy pulses, two readouts
        seq.add_block(rf)
        seq.add_block(gx, adc) if repetition >= 3 else seq.add_block(gx)
        seq.add_block(pp.make_delay(5e-3))
    path = tmp_path / "dummies.seq"
    seq.write(str(path))
    params = read_sequence_params(str(path))
    assert 0 < params["te_s"] < params["tr_s"]
    assert params["te_s"] == pytest.approx(0.5e-3 + gx.rise_time + 1.6e-3, abs=2e-4)
