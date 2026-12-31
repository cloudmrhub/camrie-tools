"""Slice positions and phase-encoding lines a sequence plays, read from its events as written.

A sequence decides itself which slices it excites (RF frequency offset over the slice gradient) and which line each readout
encodes. This module follows the pulses, the gradients and the readouts of a Pulseq or MTRK file and reports the result.
Nothing is repaired: an inconsistency is listed in ``problems`` so that it can be reported to the author of the sequence.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from camrie_tools.errors import SequenceError

GAMMA_HZ_PER_T = 42.577e6           # as the simulation backend
EXCITATION_LIMIT_DEG = 91.0         # purpose of an RF pulse whose file does not state it (Pulseq < 1.5), as KomaInterface
POSITION_TOLERANCE_MM = 0.05        # frequency offsets are written in whole Hz
TIMING_TOLERANCE_US = 0.5
BLOCK_END_TOLERANCE_US = 10.5         # one gradient raster step: some files end a ramp just after their mark
LINE_TOLERANCE = 0.05               # fraction of a k-space line


class Track:
    """The events of a sequence: pulses, readouts and the running area of the phase-encoding gradient (1/m)."""

    def __init__(self) -> None:
        self.pulses: List[Tuple[float, str, float, float]] = []   # center (s), purpose, offset (Hz), slice gradient (Hz/m)
        self.readouts: List[Tuple[float, int]] = []               # middle (s), samples
        self._phase: List[Tuple[float, np.ndarray, np.ndarray]] = []

    def phase_gradient(self, start: float, times: np.ndarray, area: np.ndarray) -> None:
        self._phase.append((start, times, area))

    def layout(self) -> Dict[str, Any]:
        return describe(self.pulses, self.readouts, self._area)

    def _area(self, at: np.ndarray) -> np.ndarray:
        times, areas, total = [np.array([-1.0])], [np.array([0.0])], 0.0
        for start, t, a in sorted(self._phase, key=lambda item: item[0]):
            times.append(start + t)
            areas.append(total + a)
            total += float(a[-1])
        return np.interp(at, np.concatenate(times), np.concatenate(areas))


def cluster(values: Sequence[float], tolerance: float) -> List[List[int]]:
    """Indices of ``values`` grouped by value, ascending."""
    groups: List[List[int]] = []
    for index in np.argsort(values, kind="stable"):
        if groups and values[index] - values[groups[-1][-1]] <= tolerance:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return groups


def slice_position_mm(offset_hz: float, gradient_hz_per_m: float) -> float:
    """Where a pulse with this frequency offset excites; 0 without a slice gradient."""
    return 1e3 * offset_hz / gradient_hz_per_m if abs(gradient_hz_per_m) > 1.0 else 0.0


def imaging_samples(samples: Sequence[int]) -> int:
    """Length of the imaging readouts: the one most samples belong to. Shorter trains are calibration scans."""
    totals: Dict[int, int] = {}
    for n in samples:
        totals[n] = totals.get(n, 0) + n
    return max(totals, key=lambda n: (totals[n], n))


def describe(pulses, readouts, area) -> Dict[str, Any]:
    layout: Dict[str, Any] = {"slice_offsets_mm": [], "profiles_per_slice": [], "calibration_profiles": 0,
                              "imaging_samples": None, "slice_spacing_mm": None, "ky_per_m": None, "problems": []}
    if not readouts:
        return layout
    pulses, readouts = sorted(pulses), sorted(readouts)
    wanted = imaging_samples([n for _, n in readouts])
    events = sorted([(p[0], 0, p) for p in pulses] + [(r[0], 1, r) for r in readouts], key=lambda e: e[:2])
    moments = np.diff(area(np.array([events[0][0]] + [e[0] for e in events])))
    ky, position = 0.0, None
    lines: List[float] = []
    positions: List[float] = []
    excited = False
    for (_, kind, event), moment in zip(events, moments):
        ky += moment
        if kind == 0:
            if event[1] == "excitation":
                ky, position, excited = 0.0, slice_position_mm(event[2], event[3]), True
            elif event[1] == "refocusing":
                ky = -ky
        elif event[1] == wanted:
            lines.append(ky)
            positions.append(0.0 if position is None else position)
        else:
            layout["calibration_profiles"] += 1
    groups = cluster(positions, POSITION_TOLERANCE_MM)
    layout["imaging_samples"] = int(wanted)
    layout["slice_offsets_mm"] = [float(np.mean([positions[i] for i in g])) for g in groups]
    layout["profiles_per_slice"] = [len(g) for g in groups]
    if not excited:                       # e.g. a readout-only test file: positions and lines are unknown
        return layout
    if len(groups) > 1:
        steps = np.diff(layout["slice_offsets_mm"])
        layout["slice_spacing_mm"] = float(np.mean(steps))
        if np.ptp(steps) > 2 * POSITION_TOLERANCE_MM:
            layout["problems"].append("the slice positions are not evenly spaced: "
                                      + ", ".join(f"{z:.2f}" for z in layout["slice_offsets_mm"]) + " mm")
        if len(set(layout["profiles_per_slice"])) > 1:
            layout["problems"].append("the slices do not have the same number of readouts: " + ", ".join(
                f"{n} at {z:.2f} mm" for z, n in zip(layout["slice_offsets_mm"], layout["profiles_per_slice"])))
    layout["ky_per_m"] = [sorted(float(lines[i]) for i in g) for g in groups]
    return layout


def line_problems(layout: Dict[str, Any], phase_fov_mm: Optional[float]) -> List[str]:
    """Lines acquired twice, for a sequence which otherwise steps through k-space in units of 1/FOV."""
    if not layout["ky_per_m"] or not phase_fov_mm:
        return []
    out = []
    for z, ky in zip(layout["slice_offsets_mm"], layout["ky_per_m"]):
        index = np.asarray(ky) * phase_fov_mm * 1e-3
        index = index - index[0]
        rounded = np.rint(index)
        distinct = np.unique(rounded)
        if len(ky) < 3 or len(distinct) < len(ky) / 2 or np.abs(index - rounded).max() > LINE_TOLERANCE:
            continue                      # no phase encoding, averages, or another kind of trajectory: checked later
        repeated = len(ky) - len(distinct)
        if repeated:
            step = int(np.gcd.reduce(np.diff(distinct).astype(int)))
            missing = int(distinct[-1] // step + 1 - len(distinct))
            out.append(f"slice at {z:.2f} mm: {repeated} of {len(ky)} readouts repeat a phase-encoding line that is already "
                       f"acquired and {missing} line(s) in between are never acquired")
    return out


def acceleration(layout: Dict[str, Any], phase_fov_mm: Optional[float]) -> Tuple[int, Optional[int]]:
    """(Factor, full line count) of a scan that skips lines regularly; (1, None) for a fully sampled one."""
    if not layout["ky_per_m"] or not phase_fov_mm:
        return 1, None
    index = np.asarray(layout["ky_per_m"][0]) * phase_fov_mm * 1e-3
    if len(index) < 8:
        return 1, None
    steps = np.diff(index)
    factor = int(round(float(np.median(steps))))
    if factor < 2 or np.abs(steps - factor).max() > LINE_TOLERANCE:
        return 1, None
    return factor, int(round(float(index[-1] - index[0]))) + 1


# ─────────────────────────────────────────────────────────────────────────────
# Pulseq
# ─────────────────────────────────────────────────────────────────────────────

def _knots(grad) -> Tuple[np.ndarray, np.ndarray]:
    if grad.type == "trap":
        t = np.cumsum([0.0, grad.rise_time, grad.flat_time, grad.fall_time])
        return grad.delay + t, np.array([0.0, grad.amplitude, grad.amplitude, 0.0])
    t = np.concatenate([[0.0], np.asarray(grad.tt, dtype=float), [float(grad.shape_dur)]])
    a = np.concatenate([[float(grad.first)], np.asarray(grad.waveform, dtype=float), [float(grad.last)]])
    keep = np.concatenate([[True], np.diff(t) > 1e-12])
    return grad.delay + t[keep], a[keep]


def add_pulseq_block(track: Track, block, start: float) -> None:
    rf, adc = getattr(block, "rf", None), getattr(block, "adc", None)
    if rf is not None:
        signal, times = np.asarray(rf.signal), np.asarray(rf.t, dtype=float)
        purpose = str(getattr(rf, "use", "undefined")).lower()
        if purpose in ("undefined", "u", ""):
            flip = 360.0 * abs(np.sum(0.5 * (signal[1:] + signal[:-1]) * np.diff(times))) if times.size > 1 else 0.0
            purpose = "excitation" if flip <= EXCITATION_LIMIT_DEG else "refocusing"
        center = float(rf.delay) + float(getattr(rf, "shape_dur", times[-1])) / 2.0
        gz = getattr(block, "gz", None)
        gradient = float(np.interp(center, *_knots(gz), left=0.0, right=0.0)) if gz is not None else 0.0
        track.pulses.append((start + center, purpose, float(rf.freq_offset), gradient))
    gy = getattr(block, "gy", None)
    if gy is not None:
        t, a = _knots(gy)
        track.phase_gradient(start, t, np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))]))
    if adc is not None:
        n = int(adc.num_samples)
        track.readouts.append((start + float(adc.delay) + n * float(adc.dwell) / 2.0, n))


# ─────────────────────────────────────────────────────────────────────────────
# MTRK
# ─────────────────────────────────────────────────────────────────────────────

def _scanner_int(x: float) -> float:
    """int() of the scanner's equation parser (fparser): the nearest integer, half away from zero."""
    return float(math.ceil(x - 0.5) if x < 0 else math.floor(x + 0.5))


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.Mod: math.fmod, ast.Pow: operator.pow}
_FUNCTIONS = {"int": _scanner_int, "abs": abs, "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "sin": math.sin,
              "cos": math.cos, "tan": math.tan, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil,
              "trunc": math.trunc}


class MtrkPlayer:
    """Walks the instructions of an MTRK file with their loop counters, as the scanner does."""

    def __init__(self, data: Dict[str, Any], record: bool = False) -> None:
        self.data, self.track = data, Track()
        # with ``record``: (start in us, step, gradient amplitude in mT/m) of every event, for plotting
        self.events: Optional[List[Tuple[float, dict, float]]] = [] if record else None
        self.timing_problems: List[str] = []                 # TR or TE too short for the events of the file
        self.counters: Dict[int, int] = {}
        self.floats: Dict[int, float] = {}
        self.offset = 0.0                                   # start of the current block (us)
        self._parsed: Dict[str, ast.AST] = {}
        self._shapes: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def play(self) -> Track:
        self._walk(self.data["instructions"]["main"]["steps"])
        return self.track

    def equation(self, name: str) -> float:
        text = str(self.data["equations"][name]["equation"])
        if text not in self._parsed:
            self._parsed[text] = ast.parse(text.replace("^", "**").strip(), mode="eval").body
        return float(self._evaluate(self._parsed[text], text))

    def _evaluate(self, node: ast.AST, text: str) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = self._evaluate(node.operand, text)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](self._evaluate(node.left, text), self._evaluate(node.right, text))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "set" and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                return float(self.data["settings"][node.args[0].id])
            arguments = [self._evaluate(a, text) for a in node.args]
            if node.func.id == "ctr":
                return float(self.counters.get(int(arguments[0]), 0))
            if node.func.id == "float":
                return self.floats.get(int(arguments[0]), 0.0)
            if node.func.id in _FUNCTIONS:
                return float(_FUNCTIONS[node.func.id](*arguments))
        raise SequenceError(f"equation {text!r} is not supported")

    def value(self, entry: Any) -> float:
        if entry is None or entry == "":
            return 0.0
        if isinstance(entry, dict):
            if "equation" in entry:
                return self.equation(entry["equation"])
            if entry.get("type") == "float":
                return self.floats.get(int(entry["float"]), 0.0)
            if entry.get("type") == "counter":
                return float(self.counters.get(int(entry["counter"]), 0))
            raise SequenceError(f"unsupported dynamic value {entry}")
        return float(entry)

    def _shape(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample edges (us), running area (unit amplitude, us) and the samples of a gradient object."""
        if name not in self._shapes:
            item = self.data["objects"][name]
            a = np.asarray(self.data["arrays"][item["array"]]["data"], dtype=float)
            step = float(item["duration"]) / a.size
            self._shapes[name] = (np.arange(a.size + 1) * step, np.concatenate([[0.0], np.cumsum(a) * step]), a)
        return self._shapes[name]

    def _amplitude(self, step: dict) -> float:
        """Amplitude of a gradient step (mT/m)."""
        amplitude, own = step.get("amplitude"), float(self.data["objects"][step["object"]]["amplitude"])
        return own if amplitude is None else -own if amplitude == "flip" else self.value(amplitude)

    def _walk(self, steps: List[dict]) -> None:
        window: List[Tuple[float, dict]] = []
        for step in steps:
            action = step["action"]
            if action == "loop":
                for n in range(int(step["range"])):
                    self.counters[int(step["counter"])] = n
                    self._walk(step["steps"])
            elif action == "run_block":
                self._walk(self.data["instructions"][step["block"]]["steps"])
            elif action == "mark":
                length = round(self.value(step["time"]))
                self._check_timing(window, length)
                self._window(window)
                window = []
                self.offset += length
            elif action in ("rf", "grad", "adc"):
                window.append((self.value(step["time"]), step))
        if window:                                          # a block without a mark ends with its last event
            self._check_timing(window, None)
            self.offset += math.ceil(self._window(window))

    def _check_timing(self, window: List[Tuple[float, dict]], length: Optional[float]) -> None:
        """Events which start before their block, end after it, or overlap on one axis: the scanner cannot play them."""
        spans: Dict[str, List[Tuple[float, float, str]]] = {}
        for time, step in window:
            end = time + float(self.data["objects"][step["object"]]["duration"])
            # a pulse and a readout exclude each other
            spans.setdefault(f"{step['axis']} gradient" if step["action"] == "grad" else "RF/readout", []).append(
                (time, end, step["object"]))
        found = [f"a delay would be negative ({length:.0f} us)"] if length is not None and length < 0 else []
        for axis, events in spans.items():
            events.sort()
            if events[0][0] < -TIMING_TOLERANCE_US:
                found.append(f"{events[0][2]} would start {-events[0][0]:.0f} us before its block")
            for (_, end, first), (start, _, second) in zip(events, events[1:]):
                if start < end - TIMING_TOLERANCE_US:
                    found.append(f"{first} and {second} overlap by {end - start:.0f} us ({axis})")
            last = max(events, key=lambda e: e[1])
            if length is not None and last[1] > length + BLOCK_END_TOLERANCE_US:
                found.append(f"{last[2]} would end {last[1] - length:.0f} us after its block")
        self.timing_problems += [f for f in found if f not in self.timing_problems]

    def _window(self, window: List[Tuple[float, dict]]) -> float:
        end = 0.0
        slices = []
        for time, step in window:
            item = self.data["objects"][step["object"]]
            end = max(end, time + float(item["duration"]))
            start = 1e-6 * (self.offset + time)
            if self.events is not None:
                self.events.append((self.offset + time, step, self._amplitude(step) if step["action"] == "grad" else 0.0))
            if step["action"] == "adc":
                self.track.readouts.append((start + 0.5e-6 * float(item["duration"]), int(item["samples"])))
            elif step["action"] == "grad" and step["axis"] in ("phase", "slice"):
                scale = self._amplitude(step) * 1e-3 * GAMMA_HZ_PER_T   # Hz/m
                edges, area, samples = self._shape(step["object"])
                if step["axis"] == "phase":
                    self.track.phase_gradient(start, 1e-6 * edges, 1e-6 * scale * area)
                else:
                    slices.append((time, edges, scale, samples))
        for time, step in window:
            if step["action"] == "rf":
                item = self.data["objects"][step["object"]]
                center = time + float(item["duration"]) / 2.0
                gradient = sum(scale * float(samples[min(int((center - t) / edges[1]), samples.size - 1)])
                               for t, edges, scale, samples in slices if t <= center < t + edges[-1])
                self.track.pulses.append((1e-6 * (self.offset + center), str(item.get("purpose", "")).lower(),
                                          self.value(item.get("freq_offset", 0)), gradient))
        return end


# ─────────────────────────────────────────────────────────────────────────────
# Simulated profiles
# ─────────────────────────────────────────────────────────────────────────────

def repetition_moment(imaging: Sequence[Tuple[float, float, Sequence[float]]]) -> Optional[Dict[str, Any]]:
    """What a repetition leaves on the isochromats, from (time in s, frequency offset in Hz, k at the next excitation) of
    the excitations followed by a readout. None for a single one, or for several slices, whose pulses are not repetitions."""
    if len(imaging) < 3 or np.ptp([frequency for _, frequency, _ in imaging]) > 1.0:
        return None
    interval = 1e3 * float(np.median(np.diff([time for time, _, _ in imaging])))
    left = np.array([k for _, _, k in imaging[:-1]], dtype=float)
    steady = np.ptp(left, axis=0) < 1.0                       # a changing moment (no rewinder) never adds up to whole turns
    return {"interval_ms": interval, "moment_per_m": [float(v) for v in np.where(steady, np.median(left, axis=0), 0.0)]}


def mtrk_moments(data: Dict[str, Any]) -> Tuple[List[float], Optional[Dict[str, Any]]]:
    """Largest |k| (1/m) along readout, phase and slice at the end of any gradient of an MTRK file, and the
    ``repetition_moment``.

    Like the Pulseq version (``sequence.sequence_moments``): k restarts at the center of every pulse and changes sign
    at the center of a refocusing pulse.
    """
    player = MtrkPlayer(data, record=True)
    player.play()
    pulses = sorted((1e6 * time, purpose, frequency) for time, purpose, frequency, _ in player.track.pulses)
    centers = np.array([time for time, _, _ in pulses])
    extent, before = [], []                                   # before: k when each pulse is played
    for name in ("read", "phase", "slice"):
        edges, areas = [np.array([-1e-3])], [np.zeros(1)]     # the area played so far, over the time in us
        ends, total = [], 0.0
        for start, step, amplitude in sorted((e for e in player.events if e[1].get("axis") == name and
                                              e[1]["action"] == "grad"), key=lambda e: e[0]):
            grid, area, _ = player._shape(step["object"])
            area = total + area * amplitude * 1e-9 * GAMMA_HZ_PER_T
            edges.append(start + grid)
            areas.append(area)
            ends.append(start + grid[-1])
            total = float(area[-1])
        edges, areas = np.concatenate(edges), np.concatenate(areas)
        at_center, at_end = np.interp(centers, edges, areas), np.interp(ends, edges, areas)
        # k = area - origin; the origin changes at every pulse
        origins, origin = [0.0], 0.0
        before.append([])
        for area, (_, purpose, _) in zip(at_center, pulses):
            before[-1].append(area - origin)
            # after a refocusing pulse k(t) = area(t) - area(center) - k(center)
            origin = area + (area - origin) if purpose == "refocusing" else area
            origins.append(origin)
        index = np.searchsorted(centers, ends, side="right")
        offsets = np.array(origins)[index]
        extent.append(float(np.max(np.abs(at_end - offsets), initial=0.0)))
    readouts = np.sort([1e6 * time for time, _ in player.track.readouts])
    starts = [i for i, (_, purpose, _) in enumerate(pulses) if purpose == "excitation"]
    imaging = []
    for i, after in zip(starts, starts[1:] + [None]):
        end = centers[after] if after is not None else np.inf
        if np.searchsorted(readouts, end) > np.searchsorted(readouts, centers[i]):
            imaging.append((1e-6 * centers[i], pulses[i][2], [b[after] if after is not None else 0.0 for b in before]))
    return extent, repetition_moment(imaging)


def profiles_by_slice(events: List[dict], offsets_mm: Sequence[float]) -> List[List[int]]:
    """Indices (in acquisition order) of the imaging readouts of every slice, from the events the backend simulated."""
    wanted = imaging_samples([e["adc"]["N"] for e in events if e.get("adc")])
    found: List[List[int]] = [[] for _ in offsets_mm]
    position, index = 0.0, 0
    for event in events:
        rf, adc = event.get("rf"), event.get("adc")
        if rf and str(rf["use"]).rsplit(".", 1)[-1] == "Excitation":
            position = slice_position_mm(rf.get("freq_offset_Hz", 0.0),
                                         rf.get("slice_gradient_T_per_m", 0.0) * GAMMA_HZ_PER_T)
        if adc:
            if adc["N"] == wanted:
                distance = np.abs(np.asarray(offsets_mm) - position)
                if distance.min() > 4 * POSITION_TOLERANCE_MM:
                    raise SequenceError(f"the simulated sequence excites a slice at {position:.2f} mm, which is not one of the "
                                        f"slices read from the file ({', '.join(f'{z:.2f}' for z in offsets_mm)} mm)")
                found[int(distance.argmin())].append(index)
            index += 1
    return found


def events_of_profiles(events: List[dict], profiles: Sequence[int]) -> List[dict]:
    """The excitations (each with everything up to the next one) which contain the given readouts."""
    wanted, segments, index = set(profiles), [[False, []]], 0
    for event in events:
        rf = event.get("rf")
        if rf and str(rf["use"]).rsplit(".", 1)[-1] == "Excitation":
            segments.append([False, []])
        segments[-1][1].append(event)
        if event.get("adc"):
            segments[-1][0] |= index in wanted
            index += 1
    return [event for keep, part in segments if keep for event in part]


def int_equations(data: Dict[str, Any]) -> List[str]:
    """Names of the MTRK equations with a fraction inside int(), which scanner and Pulseq converter evaluate differently."""
    return [name for name, item in (data.get("equations") or {}).items()
            if re.search(r"int\([^()]*(ctr\(\d+\)|set\(\w+\))[^()]*/", str(item.get("equation", "")))]
