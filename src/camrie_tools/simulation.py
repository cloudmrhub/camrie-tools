"""Phantom writing and Julia/KomaMRI execution of one Slice_Batch (v2).

A Slice_Batch is one Julia process that reads the Sequence_File once and simulates every non-empty slice with the same
unmodified sequence (``simulate_batch.jl``). Nothing here retries, falls back to the CPU or assembles a partial result:
a failing batch raises ``SimulationError`` (or ``GpuUnavailableError``) with the batch id and the Julia error text.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from camrie_tools import progress
from camrie_tools.errors import GpuUnavailableError, SimulationError, UnsupportedAcquisitionError

try:
    import h5py
except ImportError:  # pragma: no cover - h5py is a declared dependency
    h5py = None

PHANTOM_FIELDS = ("x", "y", "z", "rho", "t1", "t2", "dw")   # m (acquisition frame), M0, s, s, rad/s
GPU_UNAVAILABLE_MARKER = "GPU requested but unavailable"
STDERR_TAIL_LINES = 40

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ENTRY_LINE = re.compile(r"^\s*entry (\d+)/(\d+):")
_KOMA_PERCENT = re.compile(r"Running simulation\.\.\.\s+(\d+)%")
_KOMA_COUNTER = re.compile(r"^\s*(simulated_blocks|rf_blocks|acq_samples):")


class _SimulationProgress:
    """Turns Koma's own progress output (several lines per update, piped) into one bar over the slices.

    ``entry i/n`` lines select the slice and ``Running simulation... 40%`` lines give the fraction of that slice. Lines
    that are not recognised (another Koma version, for example) are passed through unchanged, so nothing is lost."""

    def __init__(self) -> None:
        self.bar: Optional[progress.ProgressBar] = None
        self.entry = 0

    def consumed(self, raw_line: str) -> bool:
        """True when the line only carried progress information and must not be echoed."""
        line = _ANSI.sub("", raw_line).rstrip()
        entry = _ENTRY_LINE.match(line)
        if entry:
            self.entry, total = int(entry.group(1)) - 1, int(entry.group(2))
            if self.bar is None:
                self.bar = progress.ProgressBar(total, "Simulating", "slice")
            self.bar.set(self.entry, desc=f"Simulating slice {self.entry + 1}/{total}")
            return False                                    # the line names the phantom file; keep it
        if self.bar is None:
            return False
        percent = _KOMA_PERCENT.search(line)
        if percent:
            self.bar.set(self.entry + int(percent.group(1)) / 100)
            return True
        if " profiles" in line and "isochromats" in line:
            self.bar.set(self.entry + 1)                    # the slice is written: it counts as done
            return False
        return not line.strip() or bool(_KOMA_COUNTER.match(line))

    def say(self, text: str) -> None:
        if self.bar is not None:
            self.bar.say(text)
        else:
            sys.stdout.write(text + "\n")

    def close(self, completed: bool) -> None:
        if self.bar is not None:
            if completed:
                self.bar.set(self.bar.total)
            self.bar.close()


def simulate_batch_path() -> str:
    """Return the installed path to the bundled Julia batch script."""
    return str(resources.files("camrie_tools").joinpath("simulate_batch.jl"))


# ═══════════════════════════════════════════════════════════════════════════════
# Julia backend resolution
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class JuliaBackend:
    executable: str
    project: str


def resolve_julia_backend(environ: Optional[Mapping[str, str]] = None) -> JuliaBackend:
    """The one place that decides which Julia and which project run (also used by the Installer and the checks).

    Executable: ``$CAMRIE_JULIA``, else ``julia`` on PATH. Project: ``$CAMRIE_JULIA_PROJECT``, else ``$JULIA_PROJECT``, else
    ``~/.camrie/julia``. Every command passes the project explicitly with ``--project=``.
    """
    env = os.environ if environ is None else environ
    executable = env.get("CAMRIE_JULIA") or shutil.which("julia") or "julia"
    project = env.get("CAMRIE_JULIA_PROJECT") or env.get("JULIA_PROJECT") or str(Path.home() / ".camrie" / "julia")
    return JuliaBackend(str(executable), str(Path(project).expanduser()))


def build_batch_command(backend: JuliaBackend, *, sequence_file, manifest_path, out_dir, b0, n_threads, use_gpu,
                        parallel: int = 1, sequence_only: bool = False) -> List[str]:
    """``julia --project=P --threads=N --startup-file=no simulate_batch.jl --seq S --batch M --B0 b --out D [--gpu]``.

    No ``-O`` flag: the cached CamrieWarmup code is only reused when Julia runs with the flags it was precompiled with.
    ``parallel`` > 1 simulates that many slices of the batch at a time. ``sequence_only`` reads the sequence and writes what
    another engine needs; no slice is simulated.
    """
    command = [backend.executable, f"--project={backend.project}", f"--threads={int(n_threads)}", "--startup-file=no",
               simulate_batch_path(), "--seq", str(sequence_file), "--batch", str(manifest_path), "--B0", repr(float(b0)),
               "--out", str(out_dir)]
    if use_gpu:
        command.append("--gpu")
    if parallel and int(parallel) > 1:
        command += ["--parallel", str(int(parallel))]
    if sequence_only:
        command.append("--sequence-only")
    return command


# ═══════════════════════════════════════════════════════════════════════════════
# Phantom I/O
# ═══════════════════════════════════════════════════════════════════════════════

def save_phantom_hdf5(phantom: Mapping[str, Any], output_path: str) -> str:
    """Write the phantom fields (float32): ``x, y, z`` in m, ``rho`` (= M0), ``t1``, ``t2`` in s and ``dw`` in rad/s."""
    if h5py is None:
        raise ImportError("h5py is required to write phantom files")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with h5py.File(output_path, "w") as handle:
        for key in PHANTOM_FIELDS:
            data = phantom.get(key)
            if data is not None:
                handle.create_dataset(key, data=np.asarray(data, dtype=np.float32), compression="gzip",
                                      compression_opts=1, chunks=True)
        if "name" in phantom:
            handle.attrs["name"] = phantom["name"]
    return output_path


def save_coil_maps(path: str, x, y, z, sensitivity) -> str:
    """Write the receive sensitivity on a grid of the acquisition frame: ``x, y, z`` in m, ``sens`` [x, y, z, coil]."""
    np.savez(path, x=np.asarray(x, np.float32), y=np.asarray(y, np.float32), z=np.asarray(z, np.float32),
             sens=np.asarray(sensitivity, np.complex64))
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# One Slice_Batch
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class BatchResult:
    """What a Slice_Batch produced: per entry the complex signal (profiles x samples) and its info, and the batch files.

    With receive coils the signal of an entry has one more axis in front: the coils."""

    batch_id: str
    kspace: Tuple[np.ndarray, ...]
    infos: Tuple[Dict[str, Any], ...]
    report: Dict[str, Any]
    trajectory_path: str
    events_path: str
    backend: str


def _pump(process, view: "_SimulationProgress", tail: collections.deque, marker: Optional[str] = None) -> Optional[str]:
    """Echo the process output (Koma's progress lines become one bar) until it ends or a ``marker`` line arrives;
    returns what follows the marker, or None at the end of the output."""
    assert process.stdout is not None
    for line in process.stdout:
        text = line.rstrip("\n")
        if marker is not None and text.startswith(marker):
            return text[len(marker):].strip()
        if view.consumed(line):
            continue
        view.say(text)
        tail.append(text)
    return None


def _run_command(command: Sequence[str], env: Mapping[str, str]) -> Tuple[int, str]:
    """Run the command, echoing its output as it arrives; returns (returncode, last output lines)."""
    tail: collections.deque = collections.deque(maxlen=STDERR_TAIL_LINES)
    view = _SimulationProgress()
    returncode = -1
    try:
        with subprocess.Popen(list(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace", env=dict(env)) as process:
            _pump(process, view, tail)
            returncode = process.wait()
    finally:
        view.close(completed=returncode == 0)
    return returncode, "\n".join(tail)


JOB_DONE_MARKER = "@@CAMRIE_JOB_DONE@@"
SESSION_READY_MARKER = "CAMRIE v2 session ready"


class JuliaSession:
    """One Julia process for several Slice_Batches: Julia and the GPU kernels are compiled once, not once per run.

    ``simulate_batch.jl --serve`` reads one JSON job per line and answers with a marker line. The process starts with the
    first job and is restarted if it dies; ``close()`` ends it."""

    def __init__(self, backend: JuliaBackend, *, use_gpu: bool, n_threads: int):
        self.backend, self.use_gpu, self.n_threads = backend, use_gpu, int(n_threads)
        self._process: Optional[subprocess.Popen] = None

    def _start(self) -> Optional[str]:
        """Start Julia; returns None when it is ready or the last output if it stopped."""
        command = [self.backend.executable, f"--project={self.backend.project}", f"--threads={self.n_threads}",
                   "--startup-file=no", simulate_batch_path(), "--serve"] + (["--gpu"] if self.use_gpu else [])
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, errors="replace", env=dict(os.environ))
        tail: collections.deque = collections.deque(maxlen=STDERR_TAIL_LINES)
        view = _SimulationProgress()
        try:
            ready = _pump(self._process, view, tail, marker=SESSION_READY_MARKER)
        finally:
            view.close(completed=False)
        if ready is None:
            self.close()
            return "\n".join(tail)
        return None

    def run(self, command: Sequence[str]) -> Tuple[int, str]:
        """Run one job given as the arguments of ``simulate_batch.jl`` (--seq/--batch/--B0/--out); (returncode, output tail)."""
        if self._process is None or self._process.poll() is not None:
            failed = self._start()
            if failed is not None:
                return 1, failed
        arguments = list(command)
        job = {key: arguments[arguments.index(f"--{key}") + 1] for key in ("seq", "batch", "out")}
        job["B0"] = float(arguments[arguments.index("--B0") + 1])
        if "--parallel" in arguments:
            job["parallel"] = int(arguments[arguments.index("--parallel") + 1])
        job["sequence_only"] = "--sequence-only" in arguments
        tail: collections.deque = collections.deque(maxlen=STDERR_TAIL_LINES)
        view = _SimulationProgress()
        status: Optional[str] = None
        try:
            try:
                assert self._process is not None and self._process.stdin is not None
                self._process.stdin.write(json.dumps(job) + "\n")
                self._process.stdin.flush()
                status = _pump(self._process, view, tail, marker=JOB_DONE_MARKER)
            except OSError:
                status = None
        finally:
            view.close(completed=status == "ok")
        if status == "ok":
            return 0, ""
        if status is None:
            self.close()                                    # the process died; the next job starts a new one
        return 1, "\n".join(tail) + (f"\n{status}" if status else "")

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
            process.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
        finally:
            if process.stdout:
                process.stdout.close()


_ACTIVE_SESSION: Optional[JuliaSession] = None


@contextlib.contextmanager
def julia_session(*, use_gpu: bool, n_threads: Optional[int] = None, backend: Optional[JuliaBackend] = None):
    """Inside the block every ``run_slice_batch`` with the same device shares one Julia process."""
    global _ACTIVE_SESSION
    if n_threads is None:
        from camrie_tools.cpu import cpu_budget
        n_threads = cpu_budget()
    session = JuliaSession(backend or resolve_julia_backend(), use_gpu=use_gpu, n_threads=n_threads)
    previous, _ACTIVE_SESSION = _ACTIVE_SESSION, session
    try:
        yield session
    finally:
        _ACTIVE_SESSION = previous
        session.close()


def run_slice_batch(sequence_file, phantom_paths: Sequence[str], sim_output_dirs: Sequence[str], *, b0: float = 3.0,
                    use_gpu: bool = False, n_threads: Optional[int] = None, expected_sha256: Optional[str] = None,
                    backend: Optional[JuliaBackend] = None, batch_id: Optional[str] = None,
                    parallel: int = 1, profiles: bool = False,
                    coil_paths: Optional[Sequence[str]] = None, engine: str = "koma",
                    spacing_mm: Optional[Sequence[float]] = None) -> BatchResult:
    """Simulate every phantom in one Julia process; raises SimulationError/GpuUnavailableError, never retries or falling back.

    ``n_threads`` defaults to every core available to the process. ``parallel`` slices are simulated at the same time
    (the CPU threads are shared out between them). With ``profiles`` each signal is the list of its readouts, which may have
    different lengths (calibration scans). ``coil_paths`` names the sensitivity file of each phantom (see
    ``save_coil_maps``): the signal of every receive coil is then returned.

    With ``engine="mr0"`` Julia only reads the sequence and MR-zero calculates the signal of each phantom, whose points are
    voxels of ``spacing_mm`` (see ``mr0_engine``)."""
    if not phantom_paths or len(phantom_paths) != len(sim_output_dirs):
        raise SimulationError("a Slice_Batch needs one output directory for each phantom file and at least one phantom")
    if n_threads is None:
        from camrie_tools.cpu import cpu_budget
        n_threads = cpu_budget()
    if engine == "mr0":
        from camrie_tools import mr0_engine
        mr0_engine.check_available(use_gpu)                 # before the minutes that Julia may take
    batch_id = batch_id or uuid.uuid4().hex[:8]
    backend = backend or resolve_julia_backend()
    batch_dir = os.path.dirname(os.path.abspath(sim_output_dirs[0]))
    os.makedirs(batch_dir, exist_ok=True)
    manifest = os.path.join(batch_dir, "batch_manifest.json")
    with open(manifest, "w") as handle:
        entries = [{"phantom": str(p), "output": str(o)} for p, o in zip(phantom_paths, sim_output_dirs)]
        for entry, path in zip(entries, coil_paths or ()):
            entry["coils"] = str(path)
        json.dump(entries, handle, indent=2)
    command = build_batch_command(backend, sequence_file=sequence_file, manifest_path=manifest, out_dir=batch_dir, b0=b0,
                                  n_threads=n_threads, use_gpu=use_gpu and engine == "koma", parallel=parallel,
                                  sequence_only=engine != "koma")
    print(f"[Slice_Batch {batch_id}] {len(phantom_paths)} slice(s): {' '.join(command)}")
    session = _ACTIVE_SESSION
    if session is not None and (session.use_gpu == use_gpu or engine != "koma") and session.backend == backend:
        returncode, tail = session.run(command)
    else:
        returncode, tail = _run_command(command, os.environ)
    if returncode != 0:
        if GPU_UNAVAILABLE_MARKER in tail:
            raise GpuUnavailableError(f"Slice_Batch {batch_id}: {tail}")
        raise SimulationError(f"Slice_Batch {batch_id} failed with exit status {returncode}; last output:\n{tail}")

    report_path = os.path.join(batch_dir, "batch_report.json")
    try:
        with open(report_path) as handle:
            report = json.load(handle)
    except (OSError, ValueError) as exc:
        raise SimulationError(f"Slice_Batch {batch_id}: batch_report.json is missing or unreadable ({exc})") from exc
    if report.get("sequence_loads") != 1:
        raise SimulationError(f"Slice_Batch {batch_id}: the sequence was loaded {report.get('sequence_loads')} times; "
                              "exactly one load per Slice_Batch is required")
    if expected_sha256 is not None and report.get("sequence_sha256") != expected_sha256:
        raise SimulationError(f"Slice_Batch {batch_id}: the simulated sequence sha256 {report.get('sequence_sha256')} "
                              f"differs from the Sequence_File's {expected_sha256}")
    if engine == "mr0":
        signals, infos = mr0_engine.simulate(batch_dir, phantom_paths, coil_paths=coil_paths, spacing_mm=spacing_mm,
                                             use_gpu=use_gpu, n_threads=n_threads)
        report = {**report, "engine": mr0_engine.versions(), "backend": "gpu" if use_gpu else "cpu"}
        kspace = []
        for data, info in zip(signals, infos):              # [coil, sample]
            if profiles:
                cuts = np.cumsum(info["profile_lengths"])[:-1]
                coils = [np.split(coil, cuts) for coil in data]
            elif len(set(info["profile_lengths"])) == 1:
                coils = data.reshape(len(data), len(info["profile_lengths"]), -1)
            else:
                raise UnsupportedAcquisitionError(f"Slice_Batch {batch_id}: the profiles have different lengths")
            kspace.append(coils if coil_paths else coils[0])
        return BatchResult(batch_id, tuple(kspace), tuple(infos), report, os.path.join(batch_dir, "trajectory.npz"),
                           os.path.join(batch_dir, "sequence_events.json"), report["backend"])
    if report.get("backend") != ("gpu" if use_gpu else "cpu"):
        raise SimulationError(f"Slice_Batch {batch_id}: backend {report.get('backend')!r} differs from the requested one")

    kspace, infos = [], []
    for out in sim_output_dirs:
        with open(os.path.join(out, "info.json")) as handle:
            info = json.load(handle)
        if profiles:
            with np.load(info["signal_flat"], allow_pickle=False) as loaded:
                data, cuts = loaded["data"], np.cumsum(loaded["profile_lengths"])[:-1]
                kspace.append([np.split(coil, cuts) for coil in data.reshape(len(data), -1).T] if coil_paths
                              else np.split(data, cuts))
            infos.append(info)
            continue
        if not info.get("rectangular"):
            raise UnsupportedAcquisitionError(
                f"Slice_Batch {batch_id}: the profiles have different lengths (non-rectangular acquisition, e.g. EPI or "
                "radial); only Cartesian acquisitions with equal profiles are supported")
        if coil_paths:
            with np.load(info["signal_flat"], allow_pickle=False) as loaded:
                data = loaded["data"]
                kspace.append(data.reshape(len(data), -1).T.reshape(-1, info["Np"], info["Nf"]))
            infos.append(info)
            continue
        loaded = np.load(info["KS"], allow_pickle=False)
        try:
            kspace.append(np.asarray(loaded[list(loaded.keys())[0]] if hasattr(loaded, "keys") else loaded))
        finally:
            if hasattr(loaded, 'close'):
                loaded.close()
        infos.append(info)
    return BatchResult(batch_id, tuple(kspace), tuple(infos), report, os.path.join(batch_dir, "trajectory.npz"),
                       os.path.join(batch_dir, "sequence_events.json"), report["backend"])
