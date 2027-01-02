"""MR-zero as a second simulation engine (``engine="mr0"``), next to KomaMRI.

KomaMRI follows every isochromat, so a spoiled sequence needs tens of millions of them before the dephased signal cancels.
MR-zero (Endres et al., Magn Reson Med 2024, phase distribution graphs) calculates the dephasing inside a voxel, so a few
points per image voxel are enough.

Only the calculation of the signal differs. ``simulate_batch.jl --sequence-only`` reads the sequence with the same reader,
the points of the ``regular`` grid are the voxels, and the trajectory, the coils and the reconstruction are unchanged.

What is simplified compared with KomaMRI:

* A pulse acts at its center. Its flip angle and phase at every position along the slice come from a Bloch calculation of the
  real waveform with its slice gradient, so the slice profile is included. Relaxation and off-resonance (the fat shift)
  during the pulse are not.
* States weaker than ``MIN_SIGNAL`` of the strongest one are left out.

MR-zero is not installed with camrie-tools (``pip install "camrie-tools[mr0]"``). Its license is the AGPL-3.0.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from camrie_tools import progress
from camrie_tools.errors import ConfigurationError, GpuUnavailableError, SimulationError

MIN_SIGNAL = 1e-4                   # MR-zero leaves out states below this part of the strongest one (gre2d with 8 dummy pulses:
                                    # 1e-2, the default of MR-zero, gives an error of 25 %, 1e-3 10 %, 1e-4 2 %)
MAX_STATES = 1000                   # states kept after each pulse
MIN_STATE_MAGNETIZATION = 1e-5
PROBE_QUANTILES = (0.1, 0.5, 0.9, 0.99)   # of T2 in the phantom
NO_PULSE_DEG = 0.05                 # a pulse that turns no voxel by more than this (another slice) is left out
MAX_VALUES = 8_000_000              # samples of one readout x voxels calculated at a time (about 64 MB per array)
MAX_STEP_S = 4e-6                   # of the calculation of a pulse
NO_T2_PRIME_S = 1e6                 # the dephasing by delta-w is calculated, there is no T2' map


def check_available(use_gpu: bool = False) -> None:
    try:
        import MRzeroCore  # noqa: F401
        import torch
    except ImportError as exc:
        raise ConfigurationError(f'engine mr0 is not installed ({exc}); run: pip install "camrie-tools[mr0]"') from exc
    if use_gpu and not torch.cuda.is_available():
        raise GpuUnavailableError("GPU requested but unavailable: torch.cuda.is_available() is false")


def versions() -> Dict[str, str]:
    from importlib.metadata import version

    import torch
    return {"name": "mr0", "MRzeroCore": version("MRzeroCore"), "torch": str(torch.__version__)}


def voxel_spacing(parameters: Mapping[str, Any], voxel_mm: Sequence[float]) -> Tuple[Dict[str, Any], Optional[dict]]:
    """``(parameters with spacing_mm in numbers, report of the automatic choice or None)``.

    Automatic: two points per image voxel in the plane and eight per slice thickness. Four are too few for the edge of the
    slice with a large flip angle (70 degrees in a GRE: up to 16 % error in fluid, below 1 % with eight). The gradient moments
    of the sequence do not matter here, because the dephasing inside a point is calculated.
    """
    given = parameters.get("spacing_mm")
    others = {key: value for key, value in parameters.items() if key not in ("spacing_mm", "subdivisions", "auto_scale")}
    report = None
    if given == "auto":
        scale = tuple(parameters.get("auto_scale", (1.0, 1.0, 1.0)))
        spacing = [v / n * s for v, n, s in zip(voxel_mm, (2, 2, 8), scale)]
        report = {"spacing_mm": spacing, "auto_scale": list(scale), "axes": ["readout", "phase", "slice"], "warnings": [],
                  "rule": "engine mr0: image voxel / 2, slice thickness / 8, times auto_scale"}
    elif given is not None:
        spacing = [float(v) for v in given]
    else:
        spacing = [v / n for v, n in zip(voxel_mm, parameters["subdivisions"])]
    for name, d, v in zip(("readout", "phase"), spacing, voxel_mm):
        if d > 0.75 * v:                                    # the outer k-space lines would be cut off
            raise ConfigurationError(f"isochromats.parameters: engine mr0 needs at least two points per image voxel; the "
                                     f"{name} spacing is {d:.3g} mm for a voxel of {v:.3g} mm")
    return {**others, "spacing_mm": tuple(spacing)}, report


# ═══════════════════════════════════════════════════════════════════════════════
# The sequence
# ═══════════════════════════════════════════════════════════════════════════════

class _Moment:
    """Running area (1/m) of a gradient given by its corner points: exact for straight lines between them."""

    def __init__(self, t: np.ndarray, a: np.ndarray, gamma: float):
        self.t, self.a = np.asarray(t, float), np.asarray(a, float) * gamma
        self.sum = np.concatenate([[0.0], np.cumsum(0.5 * (self.a[1:] + self.a[:-1]) * np.diff(self.t))]) \
            if self.t.size else np.zeros(1)

    def __call__(self, at) -> np.ndarray:
        at = np.asarray(at, float)
        if not self.t.size:
            return np.zeros(at.shape)
        i = np.clip(np.searchsorted(self.t, at, side="right") - 1, 0, self.t.size - 2)
        width = self.t[i + 1] - self.t[i]
        slope = np.divide(self.a[i + 1] - self.a[i], width, out=np.zeros(at.shape), where=width > 0)
        step = np.clip(at - self.t[i], 0.0, width)
        return self.sum[i] + self.a[i] * step + 0.5 * slope * step ** 2


def pulse_rotation(t, b1, offset_hz: float, center: float, moment_z, z, gamma: float, excitation: bool):
    """Flip angle (rad) and phase (rad) of a pulse at the positions ``z`` (m), as a rotation at its center.

    The waveform (T) is calculated in steps of constant field with its slice gradient. The precession before and after the
    center is taken out again: the gradients of the sequence contain it.
    """
    z = np.asarray(z, float)
    middle, field, length = [], [], []
    for t0, t1, low, high in zip(t, t[1:], b1, b1[1:]):       # straight lines between the samples, in short steps
        parts = int(np.ceil((t1 - t0) / MAX_STEP_S - 1e-6))
        inside = (np.arange(parts) + 0.5) / max(parts, 1)
        middle.append(t0 + (t1 - t0) * inside)
        field.append(low + (high - low) * inside)
        length.append(np.full(parts, (t1 - t0) / max(parts, 1)))
    middle, field, dt = np.concatenate(middle), np.concatenate(field), np.concatenate(length)
    field = field * np.exp(-2j * np.pi * offset_hz * (middle - center))
    edges = moment_z(np.concatenate([t[:1], middle + dt / 2]))
    a, b = np.ones(z.shape, complex), np.zeros(z.shape, complex)
    for value, step, turn in zip(field, dt, np.diff(edges)):
        x, y, w = (np.pi * gamma * step * value.real, np.pi * gamma * step * value.imag, np.pi * turn * z)   # half angles
        half = np.sqrt(x * x + y * y + w * w)
        s, c = np.sinc(half / np.pi), np.cos(half)
        p, q = c + 1j * s * w, 1j * s * (x + 1j * y)
        a, b = p * a - np.conj(q) * b, q * a + np.conj(p) * b
    before, after = np.pi * (moment_z(center) - edges[0]) * z, np.pi * (edges[-1] - moment_z(center)) * z
    a, b = a * np.exp(-1j * (before + after)), b * np.exp(1j * (after - before))
    phase = np.angle(b) - (np.angle(a) if excitation else 0.0)
    return 2.0 * np.arctan2(np.abs(b), np.abs(a)), phase       # phase of the magnetization a pulse brings into the plane


class _Plan:
    """Pulses, gradient moments and readouts of the sequence ``simulate_batch.jl --sequence-only`` wrote."""

    def __init__(self, directory: str):
        with np.load(os.path.join(directory, "sequence_waveforms.npz"), allow_pickle=False) as data:
            wave = {key: data[key] for key in data.files}
        with np.load(os.path.join(directory, "trajectory.npz"), allow_pickle=False) as data:
            self.t_adc, self.compensation = np.ravel(data["t"]), np.ravel(data["phase_compensation"])
        with open(os.path.join(directory, "sequence_events.json"), encoding="utf-8") as handle:
            events = json.load(handle)
        self.lengths = [int(e["adc"]["N"]) for e in events if e.get("adc")]
        self.gamma = float(np.ravel(wave["gamma_Hz_per_T"])[0])
        self.moments = [_Moment(wave[f"g{axis}_t"], wave[f"g{axis}_a"], self.gamma) for axis in "xyz"]
        cuts = np.cumsum(wave["rf_lengths"])[:-1]
        self.center = np.ravel(wave["rf_center"])
        labels = [str(e["rf"]["use"]).rsplit(".", 1)[-1] for e in events if e.get("rf")]
        self.pulses = list(zip(np.split(wave["rf_t"], cuts), np.split(wave["rf_b1"], cuts),
                               [float(part[0]) for part in np.split(wave["rf_df"], cuts)], self.center,
                               [label == "Excitation" for label in labels]))

    def rotations(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(shape of each pulse, flip angles [shape, z], phases [shape, z])`` and the phase each pulse adds.

        Most pulses of a sequence are copies which differ in their phase only; each shape is calculated once.
        """
        found: Dict[Any, int] = {}
        index, own_phase, angles, phases = [], [], [], []
        for t, b1, offset, center, excitation in self.pulses:
            turn = np.angle(b1[np.argmax(np.abs(b1))])
            shape = b1 * np.exp(-1j * turn)
            slab = self.moments[2](t) - self.moments[2](center)
            key = (excitation, round(offset, 3), np.round(t - center, 9).tobytes(),
                   (np.round(shape / np.abs(b1).max(), 4) + 0.0).tobytes(), round(float(np.abs(b1).max()) * 1e6, 5),
                   (np.round(slab, 2) + 0.0).tobytes())
            if key not in found:
                found[key] = len(angles)
                angle, phase = pulse_rotation(t, shape, offset, center, self.moments[2], z, self.gamma, excitation)
                angles.append(angle)
                phases.append(phase)
            index.append(found[key])
            own_phase.append(turn)
        return np.array(index), np.array(angles), np.array(phases), np.array(own_phase)

    def repetitions(self, used: np.ndarray, angle_of: np.ndarray, own_phase: np.ndarray, index: np.ndarray):
        """The MR-zero sequence of the ``used`` pulses, with the largest flip angle of each."""
        import MRzeroCore as mr0
        import torch

        sequence = mr0.Sequence(normalized_grads=False)
        pulses = np.flatnonzero(used)
        if not pulses.size or self.t_adc.min() < self.center[pulses[0]]:
            raise SimulationError("engine mr0: a readout comes before the first pulse of its slice")
        for n, p in enumerate(pulses):
            start = self.center[p]
            stop = self.center[pulses[n + 1]] if n + 1 < pulses.size else max(self.t_adc.max(), start) + 1e-6
            samples = self.t_adc[(self.t_adc > start) & (self.t_adc < stop)]
            times = np.concatenate([[start], samples, [stop]])
            moments = np.stack([np.diff(moment(times)) for moment in self.moments], axis=1)
            usage = torch.ones(times.size - 1, dtype=torch.int32)
            usage[-1] = 0
            pulse = mr0.Pulse(mr0.PulseUsage.UNDEF, torch.tensor(float(angle_of[index[p]])),
                              torch.tensor(float(np.angle(np.exp(1j * (own_phase[p] + np.pi / 2))))),   # MR-zero: M = -i exp(i phase)
                              torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0), torch.zeros(3), False, torch.tensor([[1.0, 0.0]]), False)
            sequence.append(mr0.Repetition(pulse, torch.tensor(np.diff(times), dtype=torch.float32),
                                           torch.tensor(moments, dtype=torch.float32), torch.zeros(times.size - 1), usage))
        return sequence


# ═══════════════════════════════════════════════════════════════════════════════
# One phantom
# ═══════════════════════════════════════════════════════════════════════════════

def _sensitivity(path: Optional[str], points: np.ndarray) -> np.ndarray:
    """Receive sensitivity [coil, voxel] from the file of ``simulation.save_coil_maps``; one ideal coil without a file."""
    if path is None:
        return np.ones((1, len(points)), np.complex64)
    from scipy.interpolate import RegularGridInterpolator

    with np.load(path, allow_pickle=False) as maps:
        inside = [np.clip(points[:, i], maps[axis][0], maps[axis][-1]) for i, axis in enumerate("xyz")]
        return RegularGridInterpolator([maps[axis] for axis in "xyz"], maps["sens"])(np.stack(inside, axis=1)).T


def _probe_tissues(t1, t2) -> Dict[str, Dict[str, float]]:
    """A few of the tissues in the phantom, from short to long T2: MR-zero keeps every state that matters for one of them.

    With the mean tissue alone it drops states that fluid keeps, which matters while the signal is not settled.
    """
    order = np.argsort(t2, kind="stable")
    picked = order[np.round(np.array(PROBE_QUANTILES) * (len(order) - 1)).astype(int)]
    return {str(n): {"T1": float(t1[i]), "T2": float(t2[i]), "T2dash": NO_T2_PRIME_S, "D": 0.0} for n, i in enumerate(picked)}


def _signal(graph, sequence, voxel: Mapping[str, Any], turns: Sequence[Tuple[Any, Any]], shape_of: Sequence[int], spacing_mm):
    """Signal [sample, coil] of some voxels: the states MR-zero selected, followed with the extended phase graph equations.

    ``mr0.execute_graph`` gives the same numbers, but it calculates diffusion for every sample of every state, also of those
    which are never measured. Here only the measured states are evaluated at the samples, which is many times faster.
    ``turns`` holds the flip angle and the phase of every pulse shape in each voxel.
    """
    import torch

    device = voxel["rho"].device
    limit = 500.0 / np.asarray(spacing_mm, float) + 0.5         # |k| beyond this has no signal: a voxel resolves no more
    shapes = {}
    for number in set(shape_of):
        angle, phase = turns[number]
        shapes[number] = (torch.cos(angle), torch.cos(angle / 2) ** 2, torch.sin(angle) * np.sqrt(0.5) * torch.exp(1j * phase),
                          torch.sin(angle / 2) ** 2 * torch.exp(2j * phase))
    graph[0][0].mag, graph[0][0].kt_vec = torch.ones_like(voxel["rho"], dtype=torch.complex64), torch.zeros(4).double()
    weight = voxel["coils"].T * voxel["rho"][:, None] * np.sqrt(2.0)
    signal, previous = [], graph[0]
    for states, repetition, number in zip(graph[1:], sequence, shape_of):
        cosine, stay, excite, flip = shapes[number]
        turn = np.exp(1j * float(repetition.pulse.phase))
        moment = np.cumsum(repetition.gradm.double().cpu().numpy(), axis=0)
        since = np.cumsum(repetition.event_time.double().cpu().numpy())
        measured = repetition.adc_usage.cpu().numpy() > 0
        duration = float(since[-1])
        decay1, decay2 = torch.exp(-duration / voxel["t1"]), torch.exp(-duration / voxel["t2"])
        output = torch.zeros((int(measured.sum()), weight.shape[1]), dtype=torch.complex64, device=device)
        for state in states:
            state.mag = None
            sources = [(edge[0], edge[1]) for edge in state.ancestors if edge[1].mag is not None]
            longitudinal = state.dist_type in ("z", "z0")
            if state.dist_type != "z0" and (not sources or state.latent_signal < MIN_SIGNAL):
                continue
            total = 0.0
            for kind, source in sources:
                if kind == "zz":
                    part = source.mag * cosine
                elif kind == "++":
                    part = source.mag * stay
                elif kind == "z+":
                    part = source.mag * excite * (-1j * turn)
                elif kind == "+z":
                    part = source.mag * excite.conj() * (-1j * np.conj(turn))
                elif kind == "-z":
                    part = source.mag.conj() * excite * (1j * turn)
                else:                                           # "-+": a pulse refocuses a part of the signal
                    part = source.mag.conj() * flip * turn ** 2
                total = total + part
            kind, source = sources[0] if sources else ("zz", None)
            k = np.zeros(4) if source is None or state.dist_type == "z0" else \
                -source.kt_vec.numpy() if kind in ("-z", "-+") else source.kt_vec.numpy()
            if state.dist_type == "z0":
                total = total * decay1 + (1 - decay1)
            elif longitudinal:
                total = total * decay1
            else:
                if state.emitted_signal >= MIN_SIGNAL and output.shape[0]:
                    at = k[None, :3] + moment[measured]
                    inside = np.flatnonzero((np.abs(at) < limit).all(axis=1))
                    if inside.size:
                        times = since[measured][inside]
                        cycles = torch.tensor(at[inside], dtype=torch.float32, device=device) @ voxel["position"].T \
                            + torch.tensor(k[3] + times, dtype=torch.float32, device=device)[:, None] * voxel["b0"]
                        loss = torch.exp(-torch.tensor(times, dtype=torch.float32, device=device)[:, None] / voxel["t2"])
                        output[inside] += (torch.polar(loss, -2 * np.pi * cycles) * total) @ weight
                k = k + np.append(moment[-1], duration)
                total = total * decay2
            state.mag, state.kt_vec = total, torch.from_numpy(k)     # k (1/m) and the time for delta-w
        signal.append(output)
        for state in previous:
            state.mag = None                                    # no longer needed
        previous = states
    return torch.cat(signal)


def _simulate_phantom(plan: _Plan, phantom: Mapping[str, np.ndarray], coils: np.ndarray, spacing_mm, device, update):
    import MRzeroCore as mr0
    import torch
    from MRzeroCore.phantom.voxel_grid_phantom import sigmoid

    points = np.stack([phantom[axis] for axis in "xyz"], axis=1).astype(float)
    planes, plane_of = np.unique(np.round(points[:, 2], 8), return_inverse=True)
    index, angles, phases, own_phase = plan.rotations(planes)
    nominal = angles.max(axis=1)
    used = np.degrees(nominal)[index] > NO_PULSE_DEG
    nominal = np.where(nominal > 0, nominal, 1.0)
    sequence = plan.repetitions(used, nominal, own_phase, index)

    def tensor(values, kind=torch.float32):
        return torch.tensor(np.asarray(values), dtype=kind, device=device)

    density = np.asarray(phantom["rho"], float)
    scale = density.max()
    nyquist = tensor([500.0 / d for d in spacing_mm])

    def voxels(part):
        return {"rho": tensor(density[part] / scale), "t1": tensor(phantom["t1"][part]), "t2": tensor(phantom["t2"][part]),
                "b0": tensor(np.asarray(phantom["dw"][part], float) / (2 * np.pi)), "position": tensor(points[part]),
                "coils": tensor(coils[:, part], torch.complex64)}

    # Which states matter is decided once, for a few of the tissues and the mean of the real flip angles of each pulse.
    whole = mr0.SimData(*(tensor(v) for v in (density / scale, phantom["t1"], phantom["t2"])),
                        torch.full((len(density),), NO_T2_PRIME_S, device=device), torch.zeros(len(density), device=device),
                        torch.zeros(len(density), device=device), torch.ones((1, len(density)), device=device),
                        torch.ones((1, len(density)), device=device), tensor(np.ptp(points, axis=0) * 1e3), torch.eye(4)[:3],
                        tensor(points), nyquist, sigmoid)
    weight = density / density.sum()
    table = whole.avg_B1_trig.clone()
    for shape in np.unique(index[used]):
        flip = angles[shape][np.ravel(plane_of)]
        row = np.degrees(nominal[shape])
        for entry in {int(np.floor(row)) % 361, int(np.ceil(row)) % 361}:
            table[entry] = tensor([(weight * np.sin(flip)).sum(), (weight * np.cos(flip)).sum(),
                                   (weight * np.sin(flip / 2) ** 2).sum()])
    whole.avg_B1_trig = table.cpu()
    graph = mr0.compute_graph(sequence, whole, MAX_STATES, MIN_STATE_MAGNETIZATION,
                              tissues=_probe_tissues(phantom["t1"], phantom["t2"]))

    step = max(1, MAX_VALUES // max(max(plan.lengths), 1))
    signal = 0.0
    for start in range(0, len(density), step):
        part = slice(start, min(start + step, len(density)))
        with torch.no_grad():
            plane = np.ravel(plane_of)[part]
            turns = [(tensor(angle[plane]), tensor(phase[plane])) for angle, phase in zip(angles, phases)]
            signal = signal + _signal(graph, sequence, voxels(part), turns, index[used], spacing_mm) \
                .cpu().numpy().astype(np.complex128)
        update((part.stop - part.start) / len(density))
    signal = signal.reshape(len(plan.t_adc), -1).T * scale * plan.compensation[None]
    if not np.isfinite(signal).all():
        raise SimulationError("engine mr0: the signal is not finite")
    return signal


def simulate(batch_dir: str, phantom_paths: Sequence[str], *, spacing_mm: Sequence[float],
             coil_paths: Optional[Sequence[str]] = None, use_gpu: bool = False,
             n_threads: Optional[int] = None) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """``([coil, sample] signal of each phantom, infos)`` for the sequence that Julia read into ``batch_dir``."""
    import h5py
    import torch

    check_available(use_gpu)
    if n_threads:
        torch.set_num_threads(int(n_threads))
    device = torch.device("cuda" if use_gpu else "cpu")
    plan = _Plan(batch_dir)
    signals, infos = [], []
    with progress.ProgressBar(len(phantom_paths), "Simulating (MR-zero)", "slice") as bar:
        for i, path in enumerate(phantom_paths):
            with h5py.File(path, "r") as handle:
                phantom = {name: handle[name][()] for name in ("x", "y", "z", "rho", "t1", "t2", "dw")}
            points = np.stack([phantom[axis] for axis in "xyz"], axis=1)
            coils = _sensitivity(coil_paths[i] if coil_paths else None, points)
            done = [float(i)]

            def update(part, done=done):
                done[0] += part
                bar.set(done[0])

            signals.append(_simulate_phantom(plan, phantom, coils, spacing_mm, device, update))
            infos.append({"version": "camrie_v2_mr0", "n_coils": len(coils), "n_spins": len(points),
                          "n_samples": len(plan.t_adc), "profile_lengths": plan.lengths})
            bar.set(i + 1)
    return signals, infos
