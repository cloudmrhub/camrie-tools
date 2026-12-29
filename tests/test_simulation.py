"""Slice_Batch execution (tasks 11.2-11.4): backend resolution, command layout, batching and failure handling.

The Julia process is replaced by a stub that writes the files ``simulate_batch.jl`` writes, so these tests exercise the
Python side only; the real-Koma behaviour is covered in ``test_koma_batch.py`` (marker ``slow``).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pytest
import SimpleITK as sitk
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from camrie_tools import pipeline, simulation
from camrie_tools.errors import GpuUnavailableError, SimulationError, UnsupportedAcquisitionError
from camrie_tools.sequence import sequence_path, sequence_sha256

MTRK = sequence_path("PD-Weighted_Spin_Echo.mtrk")           # encodes 128 x 128, FOV 300 mm, 5 mm, readout oversampling 2
SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


class StubJulia:
    """Replaces ``simulation._run_command``: records commands and writes the outputs a successful batch writes."""

    def __init__(self, returncode=0, tail="", loads=1, sha=None, backend=None, rectangular=True, shape=(128, 128)):
        self.commands, self.returncode, self.tail, self.loads = [], returncode, tail, loads
        self.sha, self.backend, self.rectangular, self.shape = sha, backend, rectangular, shape

    def __call__(self, command, env):
        self.commands.append(list(command))
        if self.returncode:
            return self.returncode, self.tail
        arg = lambda flag: command[command.index(flag) + 1]            # noqa: E731
        out_dir, batch = arg("--out"), json.load(open(arg("--batch")))
        for entry in batch:
            os.makedirs(entry["output"], exist_ok=True)
            ks = os.path.join(entry["output"], "k.npz")
            np.save(ks, np.zeros(self.shape, dtype=np.complex64))
            os.replace(ks + ".npy", ks)
            json.dump({"KS": ks, "rectangular": self.rectangular, "Np": self.shape[0], "Nf": self.shape[1]},
                      open(os.path.join(entry["output"], "info.json"), "w"))
        backend = self.backend or ("gpu" if "--gpu" in command else "cpu")
        json.dump({"sequence_loads": self.loads, "backend": backend, "sequence_sha256": self.sha or sequence_sha256(arg("--seq")),
                   "koma_versions": {"julia": "stub"}}, open(os.path.join(out_dir, "batch_report.json"), "w"))
        ny, nx = self.shape
        k = np.zeros((ny, nx, 3))
        k[..., 0] = (np.arange(nx) - nx//2) / .3
        k[..., 1] = ((np.arange(ny) - ny//2) / .3)[:, None]
        np.savez(os.path.join(out_dir, 'trajectory.npz'), k=k.reshape(-1, 3), t=np.arange(ny*nx)*1e-5)
        events = []
        for _ in range(ny):
            events.extend([{'rf': {'use': 'Excitation'}, 'adc': None}, {'rf': None, 'adc': {'N': nx}}])
        json.dump(events, open(os.path.join(out_dir, 'sequence_events.json'), 'w'))
        return 0, ""


@pytest.fixture
def stub(monkeypatch):
    def install(**kwargs):
        runner = StubJulia(**kwargs)
        monkeypatch.setattr(simulation, "_run_command", runner)
        return runner
    return install


@pytest.fixture(scope="module")
def body_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("body")
    paths = {}
    for name, value in (("rho", 100.0), ("t1", 1000.0), ("t2", 100.0)):
        image = sitk.Image(22, 22, 22, sitk.sitkFloat32)
        image = image + value
        image.SetSpacing((3.0, 3.0, 3.0))
        paths[name] = str(root / f"{name}.nii.gz")
        sitk.WriteImage(image, paths[name])
    return paths


def run(body_files, out, **kwargs):
    return pipeline.run_pipeline(rho_path=body_files["rho"], t1_path=body_files["t1"], t2_path=body_files["t2"],
                                 sequence_file=MTRK, output_dir=str(out), seed=1, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# Backend resolution and the command
# ---------------------------------------------------------------------------------------------------------------------

def test_backend_resolution_precedence(monkeypatch, tmp_path):
    monkeypatch.setattr(simulation.shutil, "which", lambda name: "/usr/bin/julia")
    home_project = str(Path.home() / ".camrie" / "julia")
    assert simulation.resolve_julia_backend({}) == simulation.JuliaBackend("/usr/bin/julia", home_project)
    assert simulation.resolve_julia_backend({"JULIA_PROJECT": "/p1"}).project == str(Path("/p1"))
    both = {"JULIA_PROJECT": "/p1", "CAMRIE_JULIA_PROJECT": "/p2", "CAMRIE_JULIA": "/opt/julia"}
    assert simulation.resolve_julia_backend(both) == simulation.JuliaBackend("/opt/julia", str(Path("/p2")))
    monkeypatch.setattr(simulation.shutil, "which", lambda name: None)
    assert simulation.resolve_julia_backend({}).executable == "julia"


@pytest.mark.parametrize("gpu", [False, True])
def test_command_layout(gpu):
    backend = simulation.JuliaBackend("julia", "/proj")
    cmd = simulation.build_batch_command(backend, sequence_file="s.seq", manifest_path="m.json", out_dir="o", b0=1.5,
                                         n_threads=3, use_gpu=gpu)
    assert cmd[:4] == ["julia", "--project=/proj", "--threads=3", "--startup-file=no"]
    assert "-O3" not in cmd                                                 # flags must match the precompiled warm-up cache
    assert cmd[4].endswith("simulate_batch.jl")
    assert cmd[5:] == ["--seq", "s.seq", "--batch", "m.json", "--B0", "1.5", "--out", "o"] + (["--gpu"] if gpu else [])
    assert not any(re.search(r"fov|rotation", c) for c in cmd)             # no FOV rescaling, no rotation (R14.12)


def test_phantom_file_has_exactly_the_documented_fields(tmp_path):
    n = 5
    phantom = {k: np.linspace(0.1, 1, n) for k in ("x", "y", "z", "rho", "t1", "t2", "dw")}
    phantom.update(t2s=np.ones(n), slice_geometry={"a": 1}, name="slice_0")
    path = simulation.save_phantom_hdf5(phantom, str(tmp_path / "p.h5"))
    with h5py.File(path) as handle:
        assert sorted(handle.keys()) == sorted(simulation.PHANTOM_FIELDS)       # no t2s, nothing else
        assert all(handle[k].dtype == np.float32 for k in handle)
        np.testing.assert_allclose(handle["rho"][:], phantom["rho"], rtol=1e-6)


# Feature: camrie-v2, Property 31: Batching
@SETTINGS
@given(num_slices=st.integers(1, 4), parallel=st.integers(1, 4), gap=st.sampled_from([0.0, 2.5]),
       gpu=st.just(False))
def test_every_slice_is_in_exactly_one_batch_and_parallel_slices_changes_nothing(
        num_slices, parallel, gap, gpu, body_files, stub, tmp_path_factory):
    reference = None
    for workers in sorted({1, parallel}):
        runner = stub()
        out = tmp_path_factory.mktemp("run")
        result = run(body_files, out / "o", num_slices=num_slices, slice_gap_mm=gap, parallel_slices=workers, debug=True,
                     n_threads=2)
        assert len(runner.commands) == 1                                    # one Julia command, hence one Slice_Batch
        manifest = json.load(open((out / "o" / "_work" / "batch_manifest.json")))
        assert len(manifest) == num_slices - len(result.empty_slices)
        phantoms = [e["phantom"] for e in manifest]
        assert len(set(phantoms)) == len(phantoms)                          # each slice appears exactly once
        slices = sorted(int(re.search(r"phantom_(\d+)", p).group(1)) for p in phantoms)
        assert slices == sorted(set(range(num_slices)) - set(result.empty_slices))
        layout = ([re.sub(r".*phantom_", "phantom_", p) for p in phantoms],
                  [c for c in runner.commands[0] if c.startswith("--")], result.execution_backend)
        reference = reference or layout
        assert layout == reference                                          # layout, command and backend independent of workers


def test_empty_slices_are_not_simulated_and_all_empty_raises(body_files, stub, tmp_path):
    runner = stub()
    far = [100000.0, 0.0, 0.0]                                              # isocenter far outside the body: no isochromat
    with pytest.raises(SimulationError, match="no isochromats in any slice"):
        run(body_files, tmp_path / "o", slice_normal=[0, 0, 1], isocenter_mm=far)
    assert runner.commands == []                                            # nothing was started


# ---------------------------------------------------------------------------------------------------------------------
# Failure handling (11.4): original text reaches the caller, no CPU rerun, nothing assembled
# ---------------------------------------------------------------------------------------------------------------------

def test_gpu_unavailable_text_reaches_the_caller_without_cpu_run(body_files, stub, tmp_path):
    text = "ERROR: GPU requested but unavailable: CUDA.functional() is false"
    runner = stub(returncode=1, tail="some log\n" + text)
    with pytest.raises(GpuUnavailableError) as info:
        run(body_files, tmp_path / "o", use_gpu=True)
    assert text in str(info.value) and len(runner.commands) == 1 and "--gpu" in runner.commands[0]   # no retry, no CPU
    assert not (tmp_path / "o" / "reconstruction.nii.gz").exists()


def test_failing_batch_raises_with_batch_id_and_stderr_and_assembles_nothing(body_files, stub, tmp_path):
    runner = stub(returncode=3, tail="line 1\nERROR: LoadError: BoundsError\nstacktrace…")
    with pytest.raises(SimulationError) as info:
        run(body_files, tmp_path / "o", num_slices=2)
    message = str(info.value)
    assert re.search(r"Slice_Batch [0-9a-f]{8}", message) and "exit status 3" in message and "BoundsError" in message
    assert len(runner.commands) == 1
    assert not any(p.name.endswith(".nii.gz") for p in (tmp_path / "o").rglob("*"))


@pytest.mark.parametrize("kwargs, fragment", [
    (dict(loads=2), "loaded 2 times"),
    (dict(loads=0), "loaded 0 times"),
    (dict(sha="0" * 64), "differs from the Sequence_File"),
    (dict(backend="gpu"), "backend"),
])
def test_batch_report_violations_are_errors(kwargs, fragment, body_files, stub, tmp_path):
    stub(**kwargs)
    with pytest.raises(SimulationError, match=fragment):
        run(body_files, tmp_path / "o")
    assert not (tmp_path / "o" / "reconstruction.nii.gz").exists()


def test_non_rectangular_profiles_are_rejected_as_unsupported(body_files, stub, tmp_path):
    stub(rectangular=False)
    with pytest.raises(UnsupportedAcquisitionError, match="different lengths"):
        run(body_files, tmp_path / "o")


def test_successful_batch_records_backend_and_versions(body_files, stub, tmp_path):
    stub()
    result = run(body_files, tmp_path / "o", num_slices=2)
    assert result.execution_backend == "cpu"
    assert result.resolved.run_record["koma_versions"] == {"julia": "stub"} and result.resolved.run_record["slice_batch_id"]
    assert (tmp_path / "o" / "reconstruction.nii.gz").exists() and (tmp_path / "o" / "sequence_report.json").exists()


def test_session_protocol_reads_until_the_job_marker_and_reports_a_dead_process():
    import collections
    from types import SimpleNamespace

    def pump(lines):
        process = SimpleNamespace(stdout=iter(lines))
        return simulation._pump(process, simulation._SimulationProgress(), collections.deque(maxlen=5),
                                marker=simulation.JOB_DONE_MARKER)

    assert pump(["working\n", f"{simulation.JOB_DONE_MARKER} ok\n", "later\n"]) == "ok"
    assert pump([f"{simulation.JOB_DONE_MARKER} error boom\n"]) == "error boom"
    assert pump(["output without a marker\n"]) is None


def test_slice_batches_share_the_active_julia_session(monkeypatch):
    jobs = []
    backend = simulation.JuliaBackend("julia", "project")

    class FakeSession:
        use_gpu = False

        def run(self, command):
            jobs.append(list(command))
            return 1, "stopped for the test"

    FakeSession.backend = backend
    monkeypatch.setattr(simulation, "_ACTIVE_SESSION", FakeSession())
    with pytest.raises(SimulationError, match="stopped for the test"):
        simulation.run_slice_batch("sequence.seq", ["p.h5"], ["out0"], b0=3.0, backend=backend)
    assert len(jobs) == 1 and "--seq" in jobs[0] and "--B0" in jobs[0]
