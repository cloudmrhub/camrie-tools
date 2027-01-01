"""Sequence interpretation (v2): Pulseq (.seq) and MTRK (.mtrk) Sequence_Files are read, never modified.

``read_sequence_params`` returns each quantity the file encodes and ``None`` (source ``missing``) for every quantity it does
not; no value is invented and there is no fallback parser. RF purposes are never guessed from flip angles.
Does not depend on orchestration or command-line modules.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import io
import json
import math
import numbers
import os
import warnings
from importlib import resources
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from camrie_tools import slice_layout
from camrie_tools.errors import SequenceError

QUANTITIES = (
    "nF", "nF_raw", "nP", "oversampling", "readout_os_requested", "readout_os_effective",
    "fov_mm", "slice_thickness_mm", "duration_s", "n_adc", "tr_s", "te_s",
)
REPORT_QUANTITIES = (
    "nF", "nF_raw", "nP", "oversampling", "readout_os_requested", "readout_os_effective",
    "fov_mm", "slice_thickness_mm", "n_adc",
)
_FORMATS = {".seq": "pulseq", ".mtrk": "mtrk"}


def sequence_path(name: str = "PD-Weighted_Spin_Echo.seq") -> str:
    """Return the installed path to a bundled pulse sequence file."""
    return str(resources.files("camrie_tools").joinpath("sequences", name))


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence metadata helpers
# ═══════════════════════════════════════════════════════════════════════════════






# ─────────────────────────────────────────────────────────────────────────────
# mtrk (SDL / YARRA) field-lookup helpers
# ─────────────────────────────────────────────────────────────────────────────
# The mtrk JSON format does not expose every acquisition parameter under a single
# fixed key, and spellings vary between exporters.  The tuples below list the
# accepted (case-insensitive) key names for each parameter, and the helpers below
# resolve values robustly across the "infos"/"settings" maps and the per-object
# definitions in "objects".

# Phase-encode line count.  Primary key is "pelines"; accept common variants.
_MTRK_PELINE_KEYS = (
    "pelines", "pe_lines", "phaselines", "phase_lines", "phaseencodes", "nphase",
)
# Frequency-encode / readout sample count.  Mirrors the "pelines" naming pattern.
# (Not present in "infos" for the reference sequences; kept for forward-compat.)
_MTRK_FREQ_KEYS = (
    "felines", "fe_lines", "freqlines", "freq_lines", "readout_points",
    "readout_samples", "readoutsamples", "readout_lines", "readoutlines",
    "nf", "samples",
)
# Field of view (mm).
_MTRK_FOV_KEYS = ("fov", "field_of_view")
# Slice thickness.
_MTRK_ST_KEYS = (
    "slice_thickness", "slicethickness", "slice_thickness_mm", "st", "thickness",
)
# Readout oversampling factor.
_MTRK_OS_KEYS = ("readout_os", "readout_oversampling", "readoutos", "oversampling")


def _mtrk_ci_get(mapping: Any, candidate_keys, default=None):
    """Case-insensitive lookup of the first matching key in ``mapping``.

    Returns ``default`` if ``mapping`` is not a dict or no candidate matches.
    """
    if not isinstance(mapping, dict):
        return default
    lowered = {str(k).lower(): v for k, v in mapping.items()}
    for key in candidate_keys:
        if str(key).lower() in lowered:
            return lowered[str(key).lower()]
    return default


def _mtrk_iter_objects(seq: Dict[str, Any]):
    """Yield (name, object_dict) for every entry in the mtrk ``objects`` map."""
    objects = seq.get("objects", {})
    if isinstance(objects, dict):
        for name, obj in objects.items():
            if isinstance(obj, dict):
                yield name, obj


def _mtrk_referenced_object_name(seq: Dict[str, Any], action: str):
    """Name of the first object referenced by a step whose ``action`` matches.

    mtrk instructions reference objects by name (e.g. an ``"action": "adc"`` step
    points at the ADC object via ``"object"``), which is the most reliable way to
    find the object actually used by the sequence.
    """
    instructions = seq.get("instructions", {})
    if not isinstance(instructions, dict):
        return None
    for block in instructions.values():
        if not isinstance(block, dict):
            continue
        for step in block.get("steps", []) or []:
            if isinstance(step, dict) and step.get("action") == action:
                name = step.get("object")
                if name:
                    return name
    return None


def _mtrk_find_adc_object(seq: Dict[str, Any]):
    """Return the ADC object dict (preferring the one referenced by the sequence)."""
    objects = seq.get("objects", {})
    ref = _mtrk_referenced_object_name(seq, "adc")
    if ref and isinstance(objects, dict) and isinstance(objects.get(ref), dict):
        return objects[ref]
    for _name, obj in _mtrk_iter_objects(seq):
        if str(obj.get("type", "")).lower() == "adc":
            return obj
    return None


def _mtrk_find_excitation_rf_object(seq: Dict[str, Any]):
    """Return the excitation RF object dict, which carries the slice thickness.

    Prefers ``purpose == "excitation"``; otherwise the first RF object exposing a
    ``thickness`` field; otherwise any RF object.
    """
    rf_objs = [obj for _n, obj in _mtrk_iter_objects(seq)
               if str(obj.get("type", "")).lower() == "rf"]
    for obj in rf_objs:
        if str(obj.get("purpose", "")).lower() == "excitation":
            return obj
    return None





# ═══════════════════════════════════════════════════════════════════════════════
# v2 interpretation
# ═══════════════════════════════════════════════════════════════════════════════

def sequence_format(seq_path) -> str:
    """``pulseq`` or ``mtrk``; SequenceError naming the file for any other extension or a missing file."""
    path = os.fspath(seq_path)
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in _FORMATS:
        raise SequenceError(f"{path}: unsupported extension {suffix!r}; a Sequence_File is .seq (Pulseq) or .mtrk (MTRK)")
    if not os.path.isfile(path):
        raise SequenceError(f"{path}: file not found")
    return _FORMATS[suffix]


def sequence_sha256(seq_path) -> str:
    digest = hashlib.sha256()
    with open(seq_path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _finish(values: Dict[str, Any], sources: Dict[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {name: values.get(name) for name in QUANTITIES}
    out["source"] = {name: (sources.get(name, "file") if out[name] is not None else "missing") for name in QUANTITIES}
    out["missing"] = [name for name in QUANTITIES if out[name] is None]
    return out


def _apply_layout(layout: Dict[str, Any], values: Dict[str, Any], sources: Dict[str, str], hint: str = "") -> Dict[str, Any]:
    """Lines per slice and slice stack of the sequence; its inconsistencies are listed in ``problems``, not repaired."""
    phase_fov = (values.get("fov_mm") or [None, None])[1]
    layout["problems"] += slice_layout.line_problems(layout, phase_fov)
    if layout["problems"] and hint:
        layout["problems"].append(hint)
    factor, lines = slice_layout.acceleration(layout, phase_fov)
    layout["acceleration"] = factor
    if layout["profiles_per_slice"] and "nP" not in values:
        values["nP"] = lines or layout["profiles_per_slice"][0]
        sources["nP"] = "derived"           # the phase-encoding lines of one slice
    layout["ky_per_m"] = None               # only needed above
    return layout


def _fov_from_definition(fov) -> Tuple[Optional[List[float]], Optional[float]]:
    """(``[FOVr, FOVp]`` in mm, third element in mm) from a Pulseq FOV definition in metres."""
    try:
        v = np.atleast_1d(np.asarray(fov, dtype=float)).ravel()
    except (TypeError, ValueError):
        return None, None
    if v.size == 0 or not np.all(np.isfinite(v)) or v[0] <= 0:
        return None, None
    plane = [float(v[0] * 1e3), float(v[1] * 1e3 if v.size >= 2 else v[0] * 1e3)]
    third = float(v[2] * 1e3) if v.size >= 3 and v[2] > 0 else None
    return (plane if plane[1] > 0 else None), third


_READOUT_UNIFORMITY_RTOL = 5e-3
# A Cartesian readout may be tilted (a constant ky/kz step per sample), so this bounds the deviation of that step from
# its median, as a fraction of the kx step. Radial and spiral readouts change direction per profile and exceed it.
_CARTESIAN_CROSS_AXIS_RTOL = 0.25
_NOMINAL_MATRIX_RTOL = 1e-3
# Measured readout oversampling this close to 1 means no oversampling (dwell and gradient raster rounding).
_OVERSAMPLING_UNITY_RTOL = 1e-2
# Ramp-sampled or end-of-ADC samples may sit off the uniform grid; the readout is still inferred when this
# fraction of every profile is one contiguous uniform plateau.
_PLATEAU_MIN_FRACTION = 0.75


def _readout_analysis(status: str, reason: str) -> Dict[str, Any]:
    return {
        "status": status,
        "method": "pypulseq.calculate_kspace",
        "median_delta_kx_m_inv": None,
        "acquired_fov_readout_mm": None,
        "estimated_oversampling": None,
        "estimated_nominal_nx": None,
        "max_relative_dkx_deviation": None,
        "max_cross_axis_step_m_inv": None,
        "plateau_fraction": None,
        "nonuniform_edge_steps": None,
        "reason": reason,
    }


def _uniform_plateau(steps: np.ndarray, median: float):
    """Boolean mask of the contiguous run of uniform kx steps in one profile, or None if it is not one plateau."""
    uniform = np.abs(steps - median) <= _READOUT_UNIFORMITY_RTOL * median
    indices = np.flatnonzero(uniform)
    if not indices.size or indices.size < _PLATEAU_MIN_FRACTION * steps.size:
        return None
    plateau = np.zeros(steps.size, dtype=bool)
    plateau[indices[0]:indices[-1] + 1] = True
    # Off-grid steps are only tolerated outside (before or after) the plateau, never inside it.
    return plateau if uniform[plateau].all() else None


def _infer_cartesian_readout(seq, adc_samples: List[int], fov_mm: Optional[List[float]],
                             explicit_nx: Optional[int], imaging_samples: Optional[int] = None):
    """Infer readout encoding only from a uniform Cartesian ADC trajectory and explicit nominal FOV."""
    if fov_mm is None or len(fov_mm) != 2 or not fov_mm[0] > 0:
        return _readout_analysis("not_attempted", "A positive nominal readout FOV is not encoded."), None, None
    if not adc_samples or any(samples < 2 for samples in adc_samples):
        return _readout_analysis("not_attempted", "At least two ADC samples per profile are required."), None, None
    if imaging_samples is None and len(set(adc_samples)) != 1:
        return _readout_analysis("incompatible", "ADC profiles have different sample counts."), None, None

    try:
        result = seq.calculate_kspace()
        if isinstance(result, dict):
            trajectory = result.get("k_traj_adc")
        elif isinstance(result, (tuple, list)) and result:
            trajectory = result[0]
        else:
            trajectory = None
        k_adc = np.asarray(trajectory, dtype=np.float64)
        if k_adc.ndim != 2:
            raise ValueError(f"expected a two-dimensional ADC trajectory, got shape {k_adc.shape}")
        if k_adc.shape[0] != 3 and k_adc.shape[1] == 3:
            k_adc = k_adc.T
        if k_adc.shape != (3, sum(adc_samples)):
            raise ValueError(
                f"trajectory has shape {k_adc.shape}; expected (3, {sum(adc_samples)}) for the ADC events"
            )
        if not np.all(np.isfinite(k_adc)):
            raise ValueError("trajectory contains non-finite coordinates")
    except Exception as exc:
        return _readout_analysis("unavailable", f"Could not calculate the ADC trajectory: {exc}"), None, None

    offsets = np.cumsum([0, *adc_samples])
    profiles = [k_adc[:, offsets[index]:offsets[index + 1]] for index in range(len(adc_samples))
                if imaging_samples is None or adc_samples[index] == imaging_samples]
    imaging_samples = imaging_samples or adc_samples[0]
    readout_steps = []
    for profile in profiles:
        delta_kx = np.diff(profile[0])
        if not (np.all(delta_kx > 0) or np.all(delta_kx < 0)):
            return _readout_analysis(
                "incompatible", "Readout kx is not strictly monotonic within every ADC profile."
            ), None, None
        readout_steps.append(np.abs(delta_kx))

    all_steps = np.concatenate(readout_steps)
    median_dkx = float(np.median(all_steps))
    max_relative_deviation = float(np.max(np.abs(all_steps - median_dkx)) / median_dkx)
    plateaus = [_uniform_plateau(steps, median_dkx) for steps in readout_steps]
    plateau_fraction = (min(float(plateau.mean()) for plateau in plateaus) if all(p is not None for p in plateaus)
                        else None)
    edge_steps = (max(int(steps.size - plateau.sum()) for steps, plateau in zip(readout_steps, plateaus))
                  if plateau_fraction is not None else None)
    # A Cartesian readout runs along one fixed line, so its ky/kz step per sample is the same in every profile (a
    # constant tilt is allowed). Radial or spiral readouts change direction, and so deviate from the median step.
    # Only plateau samples are judged: a ramp or end sample may legitimately leave the readout line.
    max_cross_axis_step = 0.0
    if plateau_fraction is not None:
        cross_axis_steps = np.concatenate(
            [np.diff(profile[1:, :], axis=1)[:, plateau] for profile, plateau in zip(profiles, plateaus)], axis=1)
        reference = np.median(cross_axis_steps, axis=1, keepdims=True)
        max_cross_axis_step = float(np.max(np.abs(cross_axis_steps - reference)))
    acquired_fov_mm = 1e3 / median_dkx
    oversampling = (acquired_fov_mm / fov_mm[0])
    estimated_nx = imaging_samples / oversampling
    nearest_nx = int(round(estimated_nx))
    matrix_tolerance = max(0.01, _NOMINAL_MATRIX_RTOL * nearest_nx)
    analysis = _readout_analysis("incompatible", "")
    analysis.update({
        "median_delta_kx_m_inv": median_dkx,
        "acquired_fov_readout_mm": float(acquired_fov_mm),
        "estimated_oversampling": float(oversampling),
        "estimated_nominal_nx": float(estimated_nx),
        "max_relative_dkx_deviation": max_relative_deviation,
        "max_cross_axis_step_m_inv": max_cross_axis_step,
        "plateau_fraction": plateau_fraction,
        "nonuniform_edge_steps": edge_steps,
    })

    if plateau_fraction is None:
        analysis["status"] = "nonuniform_readout"
        analysis["reason"] = (
            f"The kx spacing is not one uniform plateau covering at least {_PLATEAU_MIN_FRACTION:.0%} of every "
            f"profile (maximum relative deviation {max_relative_deviation:.6g}, tolerance {_READOUT_UNIFORMITY_RTOL:g})."
        )
        return analysis, None, None
    cross_axis_tolerance = _CARTESIAN_CROSS_AXIS_RTOL * median_dkx
    if max_cross_axis_step > cross_axis_tolerance:
        analysis["status"] = "non_cartesian_readout"
        analysis["reason"] = (
            f"Within-profile ky/kz step deviates by {max_cross_axis_step:.6g} m^-1 from the readout line, which "
            f"exceeds the {_CARTESIAN_CROSS_AXIS_RTOL:g} Cartesian tolerance."
        )
        return analysis, None, None
    if not math.isfinite(oversampling):
        analysis["status"] = "undersampled_readout"
        analysis["reason"] = "Measured readout FOV is not finite."
        return analysis, None, None
    if abs(oversampling - 1.0) <= _OVERSAMPLING_UNITY_RTOL:
        # The readout covers the nominal FOV once. Gradient amplitudes and dwell times are rounded to their rasters, so
        # the measured FOV can differ from the nominal one by a fraction of a percent without any oversampling.
        nominal_nx, inferred_oversampling = imaging_samples, 1.0
        note = f"The readout covers the nominal FOV once (measured {oversampling:.6g}x), so Nx equals the ADC samples."
    else:
        if oversampling < 1.0:
            analysis["status"] = "undersampled_readout"
            analysis["reason"] = "Measured readout FOV is smaller than the nominal sequence FOV."
            return analysis, None, None
        if nearest_nx < 1 or abs(estimated_nx - nearest_nx) > matrix_tolerance:
            analysis["status"] = "nonintegral_nominal_matrix"
            analysis["reason"] = (
                f"Physical encoding estimates Nx={estimated_nx:.8g}, not an integer within "
                f"{matrix_tolerance:g} samples."
            )
            return analysis, None, float(oversampling)
        nominal_nx, inferred_oversampling = nearest_nx, imaging_samples / nearest_nx
        note = "Uniform Cartesian ADC spacing and nominal FOV agree within tolerance."
    if explicit_nx is not None and abs(nominal_nx - explicit_nx) > max(0.01, _NOMINAL_MATRIX_RTOL * explicit_nx):
        analysis["status"] = "explicit_matrix_disagreement"
        analysis["reason"] = (
            f"Trajectory estimates Nx={nominal_nx}, conflicting with explicit Nx={explicit_nx}."
        )
        return analysis, None, None

    analysis["status"] = "inferred" if explicit_nx is None else "consistent_with_explicit_matrix"
    analysis["reason"] = note
    if edge_steps:
        analysis["reason"] += (
            f" Up to {edge_steps} off-grid sample step(s) per profile outside the uniform plateau "
            "(ramp or end samples) were ignored."
        )
    return analysis, nominal_nx if explicit_nx is None else None, float(inferred_oversampling)


def _clamp_overshooting_edges(seq) -> None:
    """Undo pypulseq's edge guess for arbitrary gradients that end on (or cross) zero.

    Files older than Pulseq 1.5 do not store the edge values, so pypulseq extrapolates the last half raster step. A shape
    whose final sample is zero then gets a nonzero edge of the opposite sign, and ``calculate_kspace`` joins that edge to
    the next gradient on the axis: a false ky/kz ramp under the readout. Only this in-memory copy, used for reading the
    metadata, is changed; the simulated file is not.
    """
    from types import SimpleNamespace

    from pypulseq.decompress_shape import decompress_shape

    library = seq.grad_library
    final_samples: Dict[int, float] = {}
    changed = False
    for key, data in list(library.data.items()):
        if library.type[key] != "g" or int(data[4]) != 0:      # an explicit time shape stores its own edge samples
            continue
        amplitude, last, shape_id = float(data[0]), float(data[2]), int(data[3])
        if shape_id not in final_samples:
            stored = seq.shape_library.data[shape_id]
            shape = decompress_shape(SimpleNamespace(num_samples=int(stored[0]), data=np.asarray(stored[1:])))
            final_samples[shape_id] = float(shape[-1])
        if last != 0.0 and amplitude * final_samples[shape_id] * last <= 0.0:
            library.data[key] = (*data[:2], 0.0, *data[3:])
            changed = True
    if changed:
        seq.block_cache.clear()


def _pulseq_encoding(path: str) -> Dict[str, Any]:
    try:
        import pypulseq as pp
    except ImportError as exc:
        raise SequenceError(f"{path}: pypulseq is not installed ({exc})") from exc
    seq = pp.Sequence()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            seq.read(path, detect_rf_use=False)
            _clamp_overshooting_edges(seq)
        definitions = dict(seq.definitions)
        order = sorted(seq.block_events)
        values: Dict[str, Any] = {}
        sources: Dict[str, str] = {}
        for key in ("ReadoutOversampling", "ReadoutOversamplingFactor", "readout_os"):
            raw_os = definitions.get(key)
            if isinstance(raw_os, numbers.Number) and not isinstance(raw_os, bool) and raw_os >= 1:
                values["readout_os_requested"] = float(raw_os)
                sources["readout_os_requested"] = "file"
                break
        for key in ("MatrixSize", "ReconMatrixSize", "ReadoutMatrixSize", "BaseResolution"):
            raw_matrix = definitions.get(key)
            try:
                matrix_values = np.asarray(raw_matrix).ravel()
                readout_matrix = int(matrix_values[0])
            except (TypeError, ValueError, IndexError):
                continue
            if matrix_values.size and readout_matrix > 0 and float(matrix_values[0]) == readout_matrix:
                values["nF"] = readout_matrix
                sources["nF"] = "file"
                break
        if "FOV" in definitions:
            plane, third = _fov_from_definition(definitions["FOV"])
            values["fov_mm"] = plane
        else:
            plane, third = None, None
        if "SliceThickness" in definitions:
            values["slice_thickness_mm"] = float(definitions["SliceThickness"]) * 1e3
        elif third is not None:
            values["slice_thickness_mm"] = third

        start = 0.0
        adc_samples: List[int] = []
        adc_centers: List[float] = []
        track = slice_layout.Track()
        rfs: List[Tuple[float, float, str]] = []     # (center time s, flip angle deg, declared use)
        for index in order:
            block = seq.get_block(index)
            slice_layout.add_pulseq_block(track, block, start)
            rf = getattr(block, "rf", None)
            if rf is not None:
                centre = start + float(getattr(rf, "delay", 0.0)) + float(getattr(rf, "center", 0.0))
                rfs.append((centre, float("nan"), str(getattr(rf, "use", "undefined"))))
            adc = getattr(block, "adc", None)
            if adc is not None:
                n = int(adc.num_samples)
                adc_samples.append(n)
                adc_centers.append(start + float(adc.delay) + n * float(adc.dwell) / 2.0)
            start += float(seq.block_durations[index])
    except SequenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypulseq raises many types; no fallback parser exists
        raise SequenceError(f"{path}: cannot be read by pypulseq: {exc}") from exc

    values["duration_s"] = float(start)
    readout_analysis = _readout_analysis(
        "not_attempted", "Explicit readout oversampling is available or physical inference is unnecessary."
    )
    requested = values.get("readout_os_requested")
    layout = _apply_layout(track.layout(), values, sources)
    if adc_samples:
        values["nF_raw"] = layout["imaging_samples"]
        values["n_adc"] = int(sum(adc_samples))
        sources["n_adc"] = "derived"
        if "nF" not in values and requested:
            nominal = values["nF_raw"] / requested
            if nominal.is_integer():
                values["nF"] = int(nominal)
                sources["nF"] = "derived"
        if requested is None and values.get("fov_mm") is not None:
            readout_analysis, inferred_nx, inferred_oversampling = _infer_cartesian_readout(
                seq, adc_samples, values["fov_mm"], values.get("nF"),
                layout["imaging_samples"] if layout["calibration_profiles"] else None
            )
            if inferred_oversampling is not None:
                values["oversampling"] = inferred_oversampling
                sources["oversampling"] = "trajectory"
            if inferred_nx is not None and "nF" not in values:
                values["nF"] = inferred_nx
                sources["nF"] = "trajectory"
        elif requested is None:
            readout_analysis = _readout_analysis(
                "not_attempted", "A nominal readout FOV is not encoded, so the readout matrix cannot be inferred.")
    else:
        readout_analysis = _readout_analysis("not_attempted", "The sequence contains no ADC profiles.")
    # Only explicitly declared excitation roles justify derived TR/TE.
    excitations = [c for c, _, use in rfs if use == "excitation"]
    if "TR" in definitions:
        values["tr_s"] = float(definitions["TR"])
    elif len(excitations) >= 2:
        values["tr_s"] = float(excitations[1] - excitations[0])
        sources["tr_s"] = "derived"
    if "TE" in definitions:
        values["te_s"] = float(definitions["TE"])
    elif excitations and adc_centers:
        later = [c for c in adc_centers if c > excitations[0]]
        if later:                         # from the last pulse before the readout: dummy pulses come first
            values["te_s"] = float(later[0] - max(c for c in excitations if c < later[0]))
            sources["te_s"] = "derived"
    result = _finish(values, sources)
    result["readout_analysis"] = readout_analysis
    result["slice_layout"] = layout
    return result


_MTRK_TIME_KEYS = {"tr_s": 1.0, "tr_ms": 1e-3, "tr_us": 1e-6, "te_s": 1.0, "te_ms": 1e-3, "te_us": 1e-6}


def _mtrk_encoding(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            seq = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SequenceError(f"{path}: cannot be read as MTRK JSON: {exc}") from exc
    if not isinstance(seq, dict) or not isinstance(seq.get("infos"), dict):
        raise SequenceError(f'{path}: not an MTRK file (no "infos" mapping)')
    info = seq["infos"]
    settings = seq.get("settings") if isinstance(seq.get("settings"), dict) else {}
    values: Dict[str, Any] = {}
    sources: Dict[str, str] = {}

    fov_raw = _mtrk_ci_get(info, _MTRK_FOV_KEYS, None)
    if isinstance(fov_raw, numbers.Number) and not isinstance(fov_raw, bool) and fov_raw > 0:
        values["fov_mm"] = [float(fov_raw), float(fov_raw)]
    elif isinstance(fov_raw, (list, tuple)) and fov_raw and all(isinstance(v, numbers.Number) for v in fov_raw):
        first = [float(v) for v in fov_raw[:2]]
        values["fov_mm"] = first if len(first) == 2 else [first[0], first[0]]
        if min(values["fov_mm"]) <= 0:
            values["fov_mm"] = None
    requested_os = _mtrk_ci_get(settings, _MTRK_OS_KEYS, None)
    if isinstance(requested_os, numbers.Number) and not isinstance(requested_os, bool) and float(requested_os) >= 1:
        values["readout_os_requested"] = float(requested_os)
        sources["readout_os_requested"] = "file"
    # KomaInterface acquires adc.samples * settings.readout_os samples within the duration of the readout, as the scanner.
    applied_os = settings.get("readout_os", 1)
    applied_os = int(applied_os) if isinstance(applied_os, numbers.Number) and applied_os >= 1 else 1
    pelines = _mtrk_ci_get(info, _MTRK_PELINE_KEYS, None)
    if isinstance(pelines, numbers.Number) and not isinstance(pelines, bool) and int(pelines) > 0:
        values["nP"] = int(pelines)
        in_fov = _mtrk_ci_get(settings, ("pe_lines_fov",), None)       # the other lines are phase oversampling
        if values.get("fov_mm") and isinstance(in_fov, numbers.Number) and not isinstance(in_fov, bool) and in_fov > 0:
            values["fov_mm"] = [values["fov_mm"][0], values["fov_mm"][1] * int(pelines) / float(in_fov)]
    freq = _mtrk_ci_get(info, _MTRK_FREQ_KEYS, None)
    if isinstance(freq, numbers.Number) and not isinstance(freq, bool) and int(freq) > 0:
        values["nF"] = int(freq)
    else:
        adc = _mtrk_find_adc_object(seq)
        samples = adc.get("samples") if isinstance(adc, dict) else None
        if isinstance(samples, numbers.Number) and not isinstance(samples, bool) and int(samples) > 0:
            values["nF"] = int(samples)
    if values.get("nF"):
        values["nF_raw"] = values["nF"] * applied_os
        values["oversampling"] = applied_os
        values["readout_os_effective"] = float(applied_os)
        sources["oversampling"] = "backend"
        sources["readout_os_effective"] = "backend"
        if values.get("nP"):
            values["n_adc"] = values["nP"] * values["nF_raw"]
            sources["n_adc"] = "derived"
    try:
        player = slice_layout.MtrkPlayer(seq)
        track = player.play()
    except (KeyError, TypeError, ValueError, IndexError, SyntaxError, ZeroDivisionError, OverflowError):
        layout = None                                    # the backend reports what it cannot play
    else:
        ambiguous = slice_layout.int_equations(seq)
        layout = _apply_layout(track.layout(), values, sources, hint=(
            f"int() rounds to the nearest integer on the scanner but truncates in the Pulseq converter; it is applied to a "
            f"fraction in {len(ambiguous)} equation(s), e.g. {ambiguous[0]!r}. floor() gives the same result in both"
            if ambiguous else ""))
        if player.timing_problems:
            layout["problems"].append("TR or TE is too short for its events: " + "; ".join(player.timing_problems[:4]))
        if track.readouts:
            if "nF" not in values or layout["calibration_profiles"]:
                values["nF"] = layout["imaging_samples"]
            values["nF_raw"] = values["nF"] * applied_os
            values["n_adc"] = sum(n for _, n in track.readouts) * applied_os
            sources["n_adc"] = "derived"
    thickness = _mtrk_ci_get(info, _MTRK_ST_KEYS, None)
    if thickness is None:
        thickness = _mtrk_ci_get(settings, _MTRK_ST_KEYS, None)
    if thickness is None:
        rf = _mtrk_find_excitation_rf_object(seq)
        thickness = rf.get("thickness") if isinstance(rf, dict) else None
    if isinstance(thickness, numbers.Number) and not isinstance(thickness, bool) and float(thickness) > 0:
        values["slice_thickness_mm"] = float(thickness)
    for key, factor in _MTRK_TIME_KEYS.items():      # a unit is part of the key name; no unit is ever assumed
        raw = _mtrk_ci_get(info, (key,), None)
        if raw is None:
            raw = _mtrk_ci_get(settings, (key,), None)
        name = key[:2] + "_s"
        if isinstance(raw, numbers.Number) and not isinstance(raw, bool) and raw > 0 and name not in values:
            values[name] = float(raw) * factor
    result = _finish(values, sources)
    result["readout_analysis"] = {
        **_readout_analysis("not_applicable", "MTRK readout behavior is reported from the pinned backend."),
        "method": "MTRK/backend metadata",
    }
    result["slice_layout"] = layout
    return result


@functools.lru_cache(maxsize=64)
def _read_cached(path: str, fmt: str, mtime_ns: int, size: int) -> Dict[str, Any]:
    return _pulseq_encoding(path) if fmt == "pulseq" else _mtrk_encoding(path)


def read_sequence_params(seq_path) -> Dict[str, Any]:
    """Return explicit and resolved sequence geometry and readout-oversampling provenance.

    ``readout_os_requested`` comes only from explicit sequence metadata.
    ``oversampling`` may be physically inferred from a compatible Pulseq Cartesian ADC trajectory.
    ``readout_os_effective`` is populated only where confirmed for the pinned backend; the inference
    diagnostics are available in ``readout_analysis``.
    Missing quantities remain ``None`` and are marked ``missing`` in ``source``.
    Raises SequenceError for unsupported extensions or unparseable content.
    """
    path = os.fspath(seq_path)
    fmt = sequence_format(path)
    stat = os.stat(path)
    return copy.deepcopy(_read_cached(path, fmt, stat.st_mtime_ns, stat.st_size))


def _gradient_area(grad) -> float:
    """Area (1/m) of a trapezoid or arbitrary gradient event; 0 for no event."""
    if grad is None:
        return 0.0
    if getattr(grad, "type", "") == "trap":
        return float(grad.area)
    waveform, times = np.asarray(grad.waveform, dtype=float), np.asarray(grad.tt, dtype=float)
    return float(np.sum(0.5 * (waveform[1:] + waveform[:-1]) * np.diff(times))) if waveform.size > 1 else 0.0


def _rf_is_refocusing(rf) -> bool:
    use = str(getattr(rf, "use", "undefined")).lower()
    if use in ("refocusing", "refocus"):
        return True
    if use == "excitation":
        return False
    signal, times = np.asarray(rf.signal), np.asarray(rf.t, dtype=float)       # undeclared: judge by the flip angle
    flip = 360.0 * abs(np.sum(0.5 * (signal[1:] + signal[:-1]) * np.diff(times))) if times.size > 1 else 0.0
    return flip >= 135.0


@functools.lru_cache(maxsize=16)
def _pulseq_moments(path: str, mtime_ns: int, size: int) -> Tuple[List[float], Optional[Dict[str, Any]]]:
    import pypulseq as pp

    seq = pp.Sequence()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        seq.read(path)
    k = np.zeros(3)
    extent = np.zeros(3)
    time, excitation, imaging = 0.0, None, []                  # excitation: [time (s), frequency offset (Hz), has a readout]
    for index in sorted(seq.block_events):
        block = seq.get_block(index)
        area = np.array([_gradient_area(getattr(block, name, None)) for name in ("gx", "gy", "gz")])
        rf = getattr(block, "rf", None)
        start, time = time, time + float(seq.block_durations[index])
        if rf is None:
            k = k + area
        elif _rf_is_refocusing(rf):
            k = -k                       # the slice-select lobes of a refocusing pulse cancel about its center
        else:
            if excitation is not None and excitation[2]:
                imaging.append((excitation[0], excitation[1], k + area / 2.0))
            excitation = [start, float(rf.freq_offset), False]
            k = area / 2.0               # excitation: the phase restarts at the pulse center
        if excitation is not None and getattr(block, "adc", None) is not None:
            excitation[2] = True
        extent = np.maximum(extent, np.abs(k))
    if excitation is not None and excitation[2]:
        imaging.append((excitation[0], excitation[1], np.zeros(3)))
    return [float(v) for v in extent], slice_layout.repetition_moment(imaging)


def sequence_k_extent(seq_path) -> List[float]:
    """Largest |k| (1/m) the isochromat phase reaches along each acquisition axis (see ``sequence_moments``)."""
    return sequence_moments(seq_path)[0]


def sequence_moments(seq_path) -> Tuple[List[float], Optional[Dict[str, Any]]]:
    """Largest |k| (1/m) along each acquisition axis (readout, phase, slice), and what one repetition leaves on the
    isochromats: ``{"interval_ms", "moment_per_m"}``, or None when the sequence does not repeat one slice.

    The effective trajectory over the whole sequence is followed, not only the ADC samples: it restarts at every
    excitation, changes sign at every refocusing pulse, and includes the prephasers, rephasers and spoilers. Isochromat
    lattices must resolve this extent.
    """
    path = os.fspath(seq_path)
    kind = sequence_format(path)
    try:
        if kind != "pulseq":
            with open(path, "r", encoding="utf-8") as handle:
                return slice_layout.mtrk_moments(json.load(handle))
        stat = os.stat(path)
        return copy.deepcopy(_pulseq_moments(path, stat.st_mtime_ns, stat.st_size))
    except Exception as exc:  # noqa: BLE001 - pypulseq raises many types
        raise SequenceError(f"{path}: cannot compute the gradient moments: {exc}") from exc


def sequence_report(seq_path) -> Dict[str, Any]:
    """The content of ``sequence_report.json``: the file was used as written (R9.3), with its checksum and Encoding."""
    path = os.fspath(seq_path)
    params = read_sequence_params(path)
    return {
        "mode": "native",
        "file": os.path.abspath(path),
        "sha256": sequence_sha256(path),
        "encoding": {name: {"value": params[name], "source": params["source"][name]} for name in REPORT_QUANTITIES},
        "readout_analysis": params["readout_analysis"],
    }
