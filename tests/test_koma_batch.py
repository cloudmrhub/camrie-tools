"""Real-Koma Slice_Batch tests (tasks 11.5-11.7, marker ``slow``, no mocks): batching, sequence immutability, delta-w phase.

Each Julia process takes about a minute to start; the module-scoped fixtures run three of them (a 3-slice batch on a Pulseq
file, a batch on an MTRK file, a free-induction-decay batch with and without delta-w) plus one independent trajectory
computation.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from camrie_tools import _julia, simulation
from camrie_tools.sequence import read_sequence_params, sequence_path
from test_sequence import build_pulseq

pytestmark = pytest.mark.slow

GAMMA = 42.5774688e6        # Hz/T, KomaMRIBase
SEQ_NAME, MTRK_NAME = "T1-Weighted_Spin_Echo.seq", "T1-Weighted_Spin_Echo.mtrk"


def point_phantom(path, *, n=15, extent=0.04, dw=0.0, t2=0.1):
    """A small square grid of isochromats in the slice plane (m, acquisition frame): enough to produce signal."""
    axis = np.linspace(-extent, extent, n)
    x, y = np.meshgrid(axis, axis)
    ones = np.ones(x.size)
    return simulation.save_phantom_hdf5(
        {"x": x.ravel(), "y": y.ravel(), "z": 0 * ones, "rho": 0.01 * ones, "t1": ones, "t2": t2 * ones, "dw": dw * ones},
        str(path))


def run_batch(workdir: Path, sequence: Path, phantoms, **kwargs):
    outs = [str(workdir / f"sim_{i}") for i in range(len(phantoms))]
    return simulation.run_slice_batch(str(sequence), [str(p) for p in phantoms], outs, n_threads=4, b0=3.0, **kwargs), outs


@pytest.fixture(scope="module")
def pulseq_batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("batch_seq")
    seq = root / SEQ_NAME
    shutil.copy(sequence_path(SEQ_NAME), seq)
    before = hashlib.sha256(seq.read_bytes()).hexdigest()
    phantoms = [point_phantom(root / f"p{i}.h5", dw=0.0) for i in range(3)]
    result, outs = run_batch(root, seq, phantoms)
    return {"root": root, "seq": seq, "before": before, "result": result, "outs": outs}


@pytest.fixture(scope="module")
def mtrk_batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("batch_mtrk")
    seq = root / MTRK_NAME
    shutil.copy(sequence_path(MTRK_NAME), seq)
    before = hashlib.sha256(seq.read_bytes()).hexdigest()
    result, outs = run_batch(root, seq, [point_phantom(root / "p0.h5")])
    return {"root": root, "seq": seq, "before": before, "result": result, "outs": outs}


# ---------------------------------------------------------------------------------------------------------------------
# 11.5 batching
# ---------------------------------------------------------------------------------------------------------------------

def test_three_slices_in_one_batch_load_the_sequence_exactly_once(pulseq_batch):
    result = pulseq_batch["result"]
    assert result.report["sequence_loads"] == 1                       # == the number of Slice_Batches (one)
    assert len(result.kspace) == 3 and all(k.shape == (128, 256) for k in result.kspace)
    assert result.report["n_entries"] == 3 and result.backend == "cpu"
    assert result.report["sequence_unchanged"] is True and result.report["threads"] == 4
    versions = result.report["koma_versions"]
    assert versions["KomaMRI"] == _julia.KOMA_VERSION and versions["KomaInterface"] == _julia.INTERFACE_VERSION and versions["KomaMRICore"]
    # identical phantoms through the same unmodified sequence give identical signals (no state leaks between slices)
    np.testing.assert_array_equal(result.kspace[0], result.kspace[1])
    np.testing.assert_array_equal(result.kspace[0], result.kspace[2])
    assert np.abs(result.kspace[0]).max() > 0


# ---------------------------------------------------------------------------------------------------------------------
# 11.6 sequence immutability and event fidelity
# ---------------------------------------------------------------------------------------------------------------------

def pypulseq_blocks(path):
    import pypulseq as pp

    seq = pp.Sequence()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        seq.read(str(path))
    rows = []
    for index in sorted(seq.block_events):
        block = seq.get_block(index)
        rf, adc = getattr(block, "rf", None), getattr(block, "adc", None)
        rows.append({
            "duration_s": float(seq.block_durations[index]),
            "area_per_m": [float(getattr(getattr(block, g, None), "area", 0.0) or 0.0) if getattr(block, g, None) is not None
                           else 0.0 for g in ("gx", "gy", "gz")],
            "rf": None if rf is None else {"delay": float(rf.delay), "center": float(rf.center),
                                           "duration_s": float(rf.shape_dur), "peak_hz": float(np.max(np.abs(rf.signal)))},
            "adc": None if adc is None else {"N": int(adc.num_samples), "delay": float(adc.delay),
                                             "T": float(adc.num_samples * adc.dwell)}})
    return rows


def test_pulseq_events_passed_to_koma_equal_the_events_in_the_file(pulseq_batch):
    events = json.load(open(pulseq_batch["root"] / "sequence_events.json"))
    expected = pypulseq_blocks(pulseq_batch["seq"])
    assert len(events) == len(expected)
    for ev, ex in zip(events, expected):
        assert ev["duration_s"] == pytest.approx(ex["duration_s"], rel=1e-9, abs=1e-12)
        for axis in range(3):
            area = ev["gradients"][axis]["area_T_s_per_m"] * GAMMA
            assert area == pytest.approx(ex["area_per_m"][axis], rel=2e-3, abs=1e-3 * max(abs(a) for a in ex["area_per_m"]) + 1e-6)
        assert (ev["rf"] is None) == (ex["rf"] is None) and (ev["adc"] is None) == (ex["adc"] is None)
        if ex["rf"]:                                    # Koma's delay includes the RF shape's first-sample offset and its center
            # is its own estimate: compare the absolute time of the RF center in the block within one gradient raster
            assert ev["rf"]["delay"] + ev["rf"]["center"] == pytest.approx(
                ex["rf"]["delay"] + ex["rf"]["center"], rel=0, abs=1e-5)
            assert ev["rf"]["delay"] + ev["rf"]["duration_s"] == pytest.approx(     # same end of the RF waveform
                ex["rf"]["delay"] + ex["rf"]["duration_s"], rel=0, abs=2e-6)
            assert ev["rf"]["peak_T"] * GAMMA == pytest.approx(ex["rf"]["peak_hz"], rel=1e-6)    # waveform amplitude
        if ex["adc"]:
            assert ev["adc"]["N"] == ex["adc"]["N"]
    assert sum(1 for e in events if e["adc"]) == read_sequence_params(pulseq_batch["seq"])["nP"]
    # ADC sample instants: Pulseq places sample n at block start + delay + (n + 1/2) dwell
    expected_times, start = [], 0.0
    for ex in expected:
        if ex["adc"]:
            dwell = ex["adc"]["T"] / ex["adc"]["N"]
            expected_times.extend(start + ex["adc"]["delay"] + (np.arange(ex["adc"]["N"]) + 0.5) * dwell)
        start += ex["duration_s"]
    produced = np.load(pulseq_batch["root"] / "trajectory.npz")["t"]
    assert produced.shape == (len(expected_times),)
    np.testing.assert_allclose(produced, expected_times, rtol=0, atol=1e-9)


def test_mtrk_events_passed_to_koma_equal_the_events_in_the_file(mtrk_batch):
    raw = json.loads(Path(mtrk_batch["seq"]).read_text())
    adc_object = next(o for o in raw["objects"].values() if o.get("type") == "adc")
    rf_objects = [o for o in raw["objects"].values() if o.get("type") == "rf"]
    events = json.load(open(mtrk_batch["root"] / "sequence_events.json"))
    params = read_sequence_params(mtrk_batch["seq"])
    adcs = [e["adc"] for e in events if e["adc"]]
    assert len(adcs) == params["nP"] == raw["infos"]["pelines"]
    assert {a["N"] for a in adcs} == {params["nF_raw"]}                         # samples per ADC event, oversampling included
    # T runs from the first to the last sample, which lie in the middle of their dwell times
    dwell = adc_object["duration"] / params["nF_raw"]
    assert {round(a["T"] * 1e6, 6) for a in adcs} == {round(adc_object["duration"] - dwell, 6)}
    assert sum(a["N"] for a in adcs) == params["n_adc"]
    rfs = [e["rf"] for e in events if e["rf"]]
    assert len(rfs) == 2 * raw["infos"]["pelines"]                              # excitation + refocusing per TR
    def first_to_last(pulse):                                                   # magnitude and phase alternate in the array
        samples = len(raw["arrays"][pulse["array"]]["data"]) // 2
        return round(pulse["duration"] * (samples - 1) / samples)
    assert sorted({round(r["duration_s"] * 1e6) for r in rfs}) == sorted({first_to_last(o) for o in rf_objects})
    # the RF `use` labels Koma infers from its computed flip angle are recorded for the M2T gate, not asserted here


INDEPENDENT_TRAJECTORY = r'''
import KomaInterface
const Koma = KomaInterface.KomaMRI
for (path, out) in zip(ARGS[1:2:end], ARGS[2:2:end])
    seq = KomaInterface.read_seq(path)
    _, k = Koma.get_kspace(seq)
    KomaInterface.NPZ.npzwrite(out, Dict("k" => Float64.(k), "t" => Float64.(Koma.get_adc_sampling_times(seq))))
end
'''


@pytest.fixture(scope="module")
def independent_trajectories(pulseq_batch, mtrk_batch, tmp_path_factory):
    root = tmp_path_factory.mktemp("traj")
    script = root / "trajectory.jl"
    script.write_text(INDEPENDENT_TRAJECTORY)
    backend = simulation.resolve_julia_backend()
    outs = {"seq": root / "seq.npz", "mtrk": root / "mtrk.npz"}
    subprocess.run([backend.executable, f"--project={backend.project}", "--startup-file=no", str(script),
                    str(pulseq_batch["seq"]), str(outs["seq"]), str(mtrk_batch["seq"]), str(outs["mtrk"])], check=True)
    return outs


@pytest.mark.parametrize("kind", ["seq", "mtrk"])
def test_trajectory_equals_get_kspace_of_the_unmodified_file_and_files_are_untouched(
        kind, pulseq_batch, mtrk_batch, independent_trajectories):
    batch = pulseq_batch if kind == "seq" else mtrk_batch
    assert hashlib.sha256(batch["seq"].read_bytes()).hexdigest() == batch["before"]        # byte-identical after the run
    assert batch["result"].report["sequence_sha256"] == batch["before"]
    assert [p.name for p in batch["seq"].parent.glob("*.seq")] + [p.name for p in batch["seq"].parent.glob("*.mtrk")] == [
        batch["seq"].name]                                                                  # no rewritten sequence appeared
    produced = np.load(batch["root"] / "trajectory.npz")
    reference = np.load(independent_trajectories[kind])
    np.testing.assert_array_equal(produced["k"], reference["k"])
    np.testing.assert_array_equal(produced["t"], reference["t"])
    assert produced["k"].shape == (read_sequence_params(batch["seq"])["n_adc"], 3)
    assert batch["result"].report["n_adc"] == produced["k"].shape[0]


# ---------------------------------------------------------------------------------------------------------------------
# 11.7 delta-w phase slope
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dw_batch(tmp_path_factory):
    """Free induction decay (one excitation, one ADC) of the same isochromat with and without delta-w in one batch."""
    root = tmp_path_factory.mktemp("batch_dw")
    seq = root / "fid.seq"
    build_pulseq(seq, repetitions=1)
    dw = 2 * np.pi * 50.0                                                     # rad/s
    phantoms = []
    for i, value in enumerate((0.0, dw)):
        axis = np.zeros(1)
        phantoms.append(simulation.save_phantom_hdf5(
            {"x": axis, "y": axis, "z": axis, "rho": np.ones(1), "t1": np.full(1, 10.0), "t2": np.full(1, 10.0),
             "dw": np.full(1, value)}, str(root / f"dw{i}.h5")))
    result, outs = run_batch(root, seq, phantoms)
    return {"root": root, "result": result, "dw": dw}


def test_delta_w_phase_slope_equals_minus_delta_w_times_time_since_excitation(dw_batch):
    events = json.load(open(dw_batch["root"] / "sequence_events.json"))
    rf_block = next(e for e in events if e["rf"])
    t_excitation = rf_block["start_s"] + rf_block["rf"]["delay"] + rf_block["rf"]["center"]
    times = np.load(dw_batch["root"] / "trajectory.npz")["t"]
    reference, shifted = (np.asarray(k, dtype=np.complex128).ravel() for k in dw_batch["result"].kspace)
    assert np.abs(reference).min() > 0 and times.size == reference.size
    measured = np.unwrap(np.angle(shifted / reference))
    expected = -dw_batch["dw"] * (times - t_excitation)                       # KomaMRI sign: phase -dw * t (R19.3)
    # a constant offset would only be a transmit-phase convention; the slope and the absolute phase must both agree
    np.testing.assert_allclose(measured, expected, atol=0.01)
    assert abs(measured[-1] - measured[0]) > 1.0                              # the test is not trivially satisfied
