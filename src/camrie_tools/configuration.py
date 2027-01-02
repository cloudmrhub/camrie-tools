"""Configuration_Schema: one validated, serialisable description of a CAMRIE run (R6, R11, R12, R16).

The Pipeline_API, ``load_yaml`` and the CLI each build the same nested raw mapping and call :func:`resolve`, so equal
inputs give equal :class:`ResolvedConfiguration` objects. Every problem found is reported in one
:class:`ConfigurationError` that names each offending item; nothing is written when validation fails.

Checks that need other modules are hooked in later: Affine checks (geometry), unit conversion (body_model), method
extents (isochromats) and encoded-geometry comparison (sequence).
"""

from __future__ import annotations

import math
import numbers
import os
import secrets
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional, Tuple

from camrie_tools import geometry
from camrie_tools.body_model import DEFAULT_UNITS, SUPPORTED_UNITS
from camrie_tools.errors import ConfigurationError, SequenceError
from camrie_tools.sequence import read_sequence_params

# ═══════════════════════════════════════════════════════════════════════════════
# Vocabulary
# ═══════════════════════════════════════════════════════════════════════════════

SAMPLING_METHODS = (
    "regular", "stratified", "random", "halton", "sobol", "sobol_rotated", "poisson_disk",
    "voxel_center_boundary_refine", "adaptive_edge", "adaptive_rho", "importance_grad", "octree_adaptive",
)

DEFAULT_SAMPLING_METHOD = "regular"

FILTERS = ("hamming", "none")
OVERSAMPLING_CHOICES = ("retain", "remove")
DEVICES = ("cpu", "gpu")
ENGINES = ("koma", "mr0")           # who calculates the signal: KomaMRI, or MR-zero (camrie_tools/mr0_engine.py)
RECONSTRUCTIONS = ("cartesian2d",)
SEQUENCE_SUFFIXES = (".seq", ".mtrk")

# Removed in v2 -> name of the replacement (None: no replacement). Matching is case-insensitive.
LEGACY_PARAMETERS: Mapping[str, Optional[str]] = {
    "spin_factor": "isochromat_method with method_parameters.subdivisions or spacing_mm",
    "spin_axes": "isochromat_method with method_parameters.subdivisions or spacing_mm",
    "isotropic_spin_mm": "isochromat_method with method_parameters.subdivisions or spacing_mm",
    "spins_per_voxel": "method_parameters.samples_per_voxel (not additive; there is no equivalence)",
    "spin_method": "isochromat_method",
    "spin_methods": "isochromat_method",
    "source_voxel_sampling": "isochromat_method",
    "slice_padding": "margin_mm",
    "matrix": "the matrix read from the Sequence_File (Ny from its ADC lines, Nx from its encoded or trajectory-inferred readout); it cannot be supplied",
    "fov_mm": "the field of view read from the Sequence_File; it cannot be supplied",
    "slice_thickness_mm": "the slice thickness read from the Sequence_File; it cannot be supplied",
    "thickness_mm": "the slice thickness read from the Sequence_File; it cannot be supplied",
    "t2star_factor": None,
    "simt2s": None,
    "t2s_path": None,
    "t2star_path": None,
    "b1_path": None,
    "b1_map": None,
    "configure_sequence": None,
    "output_grid": None,
    "seq_fov_mm": None,
    "rho_scale": "units",
    "t1_scale": "units",
    "t2_scale": "units",
    "remove_os": None,
    "dc_correction": None,
    "flip_phase_override": None,
    "phase_reorder_override": None,
    "export_dicom": None,
    "use_hdf5": None,
    "final_nifti_path": "output_dir",
}

# method -> parameters it uses; shared parameter defaults
_COUNT = ("samples_per_voxel",)
_ADAPTIVE = ("base_samples", "refined_samples", "refine_threshold")
METHOD_PARAMETERS: Mapping[str, Tuple[str, ...]] = {
    "regular": ("subdivisions", "spacing_mm", "auto_scale"),
    "stratified": ("subdivisions", "spacing_mm", "auto_scale", "jitter"),
    "random": _COUNT,
    "halton": _COUNT,
    "sobol": _COUNT,
    "sobol_rotated": _COUNT,
    "poisson_disk": ("min_distance_mm",),
    "voxel_center_boundary_refine": ("boundary_samples",),
    "adaptive_edge": _ADAPTIVE,
    "adaptive_rho": _ADAPTIVE,
    "importance_grad": _ADAPTIVE,
    "octree_adaptive": ("max_cell_mm", "min_cell_mm", "refine_threshold"),
}
PARAMETER_DEFAULTS: Mapping[str, Any] = {
    "subdivisions": (1, 1, 1),
    "jitter": 1.0,
    "samples_per_voxel": 8,
    "min_distance_mm": 1.0,
    "boundary_samples": 8,
    "base_samples": 1,
    "refined_samples": 8,
    "refine_threshold": 0.1,
    "max_cell_mm": 4.0,
    "min_cell_mm": 0.5,
}
# name -> (kind, minimum, maximum, minimum inclusive)
_PARAMETER_RANGES: Mapping[str, Tuple[str, float, float, bool]] = {
    "subdivisions": ("int3", 1, 64, True),
    "spacing_mm": ("float3", 1e-3, math.inf, True),
    "auto_scale": ("float3", 0.1, 16.0, True),   # multiplies the automatic spacing per axis (spacing_mm: auto only)
    "jitter": ("float", 0.0, 1.0, True),
    "samples_per_voxel": ("int", 1, 4096, True),
    "min_distance_mm": ("float", 1e-3, math.inf, True),
    "boundary_samples": ("int", 2, 4096, True),
    "base_samples": ("int", 1, 4096, True),
    "refined_samples": ("int", 1, 4096, True),
    "refine_threshold": ("float", 0.0, 1.0, True),
    "max_cell_mm": ("float", 0.0, 64.0, False),
    "min_cell_mm": ("float", 0.0, 64.0, False),
}


# ═══════════════════════════════════════════════════════════════════════════════
# Dataclasses
# ═══════════════════════════════════════════════════════════════════════════════

def _plain(value: Any) -> Any:
    """Tuples become lists, recursively, so ``to_dict`` output is plain YAML/JSON data."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


@dataclass(frozen=True)
class BodyModelConfig:
    rho: str
    t1: str
    t2: str
    delta_w: Optional[str]
    units: Mapping[str, str]
    b1_minus: Tuple[str, ...] = ()      # receive sensitivity maps, one for each coil


@dataclass(frozen=True)
class AcquisitionConfig:
    sequence: str
    b0: float


@dataclass(frozen=True)
class PrescriptionConfig:
    affine: Optional[Tuple[Tuple[float, ...], ...]]
    slice_normal: Optional[Tuple[float, float, float]]
    isocenter_mm: Optional[Tuple[float, float, float]]
    rotation_deg: Optional[Tuple[float, float, float]]
    translation_mm: Optional[Tuple[float, float, float]]
    num_slices: int
    slice_gap_mm: float


@dataclass(frozen=True)
class IsochromatsConfig:
    methods: Tuple[str, ...]
    parameters: Mapping[str, Any]
    margin_mm: Any                          # (readout, phase, slice) in mm, or "auto" until the sequence is read
    seed: int


@dataclass(frozen=True)
class ExecutionConfig:
    device: str
    n_threads: Optional[int] = None         # explicit Julia thread count; None = follow cpu_percent
    parallel_slices: Optional[int] = None   # explicit slice-preparation workers; None = follow cpu_percent
    cpu_percent: float = 100.0              # share of the available CPU cores a run may use
    gpu_slices: int = 1                     # slices simulated at the same time on the GPU (GPU runs only)
    engine: str = "koma"


@dataclass(frozen=True)
class ReconstructionConfig:
    module: str
    filter: str
    image_oversampling: str = "remove"
    kspace_oversampling: str = "retain"


@dataclass(frozen=True)
class OutputConfig:
    dir: str
    save_complex: bool
    save_raw: bool
    save_isochromats: bool
    debug: bool


@dataclass(frozen=True)
class ResolvedConfiguration:
    body_model: BodyModelConfig
    acquisition: AcquisitionConfig
    prescription: PrescriptionConfig
    isochromats: IsochromatsConfig
    execution: ExecutionConfig
    reconstruction: ReconstructionConfig
    output: OutputConfig
    resolved: Optional[Mapping[str, Any]] = None   # derived geometry, written by the pipeline
    run_record: Optional[Mapping[str, Any]] = None  # camrie_version, sequence_sha256, execution_backend, ...

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None:
                continue
            if hasattr(value, "__dataclass_fields__"):
                out[f.name] = {g.name: _plain(getattr(value, g.name)) for g in fields(value)}
            else:
                out[f.name] = _plain(value)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], source: str = "yaml") -> "ResolvedConfiguration":
        return resolve(data, source)


_SECTIONS: Mapping[str, Tuple[str, ...]] = {
    section: tuple(f.name for f in fields(cls))
    for section, cls in (
        ("body_model", BodyModelConfig), ("acquisition", AcquisitionConfig),
        ("prescription", PrescriptionConfig), ("isochromats", IsochromatsConfig),
        ("execution", ExecutionConfig), ("reconstruction", ReconstructionConfig), ("output", OutputConfig))
}
_OUTPUT_ONLY = ("resolved", "run_record")


# ═══════════════════════════════════════════════════════════════════════════════
# Legacy parameters, method normalisation
# ═══════════════════════════════════════════════════════════════════════════════

def legacy_message(name: str) -> str:
    replacement = LEGACY_PARAMETERS[name.lower()]
    text = f"'{name}' was removed in CAMRIE v2"
    return text + (f"; use {replacement}" if replacement else "; it has no replacement")


def find_legacy_parameters(data: Any, path: str = "") -> List[str]:
    """Messages for every Legacy_Parameter key at any nesting level (case-insensitive)."""
    found: List[str] = []
    if isinstance(data, Mapping):
        for key, value in data.items():
            where = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and key.lower() in LEGACY_PARAMETERS:
                found.append(f"{where}: {legacy_message(key)}")
            found.extend(find_legacy_parameters(value, where))
    elif isinstance(data, (list, tuple)):
        for i, value in enumerate(data):
            found.extend(find_legacy_parameters(value, f"{path}[{i}]"))
    return found


def normalize_isochromat_methods(methods: Any) -> Tuple[str, ...]:
    """A string or a sequence of strings -> lower-cased names in input order (no comma splitting).

    Duplicates, empty lists and every unsupported entry are rejected together in one error.
    """
    if isinstance(methods, str):
        items: List[Any] = [methods]
    elif isinstance(methods, (list, tuple)):
        items = list(methods)
    else:
        raise ConfigurationError(
            f"isochromat_method must be a name or a list of names, got {type(methods).__name__}")
    if not items:
        raise ConfigurationError("isochromat_method is empty; give at least one of: " + ", ".join(SAMPLING_METHODS))
    problems: List[str] = []
    names: List[str] = []
    for item in items:
        if not isinstance(item, str):
            problems.append(f"{item!r} is not a string")
            continue
        name = item.strip().lower()
        if name in LEGACY_PARAMETERS:
            problems.append(legacy_message(name))
        elif name not in SAMPLING_METHODS:
            problems.append(f"unsupported method {item!r}")
        elif name in names:
            problems.append(f"duplicate method {name!r}")
        names.append(name)
    if problems:
        raise ConfigurationError(
            "invalid isochromat_method: " + "; ".join(problems) + ". Supported: " + ", ".join(SAMPLING_METHODS))
    return tuple(names)


# ═══════════════════════════════════════════════════════════════════════════════
# Field validators (each appends to ``errors`` and returns None on failure)
# ═══════════════════════════════════════════════════════════════════════════════

def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and type(value).__name__ != "bool_"


def _is_np_bool(value: Any) -> bool:
    return type(value).__name__ == "bool_"


def _number(value: Any, name: str, errors: List[str], *, minimum: Optional[float] = None,
            maximum: Optional[float] = None, inclusive_min: bool = True, integer: bool = False,
            positive: bool = False) -> Optional[float]:
    if integer:
        ok = isinstance(value, numbers.Integral) and not isinstance(value, bool) and not _is_np_bool(value)
        if not ok:
            errors.append(f"{name}: must be an integer, got {value!r}")
            return None
    elif not _is_number(value):
        errors.append(f"{name}: must be a number (bool is not accepted), got {value!r}")
        return None
    number = int(value) if integer else float(value)
    if not math.isfinite(number):
        errors.append(f"{name}: must be finite, got {value!r}")
        return None
    if positive and not number > 0:
        errors.append(f"{name}: must be > 0, got {number}")
        return None
    if minimum is not None and (number < minimum or (not inclusive_min and number == minimum)):
        errors.append(f"{name}: must be {'>=' if inclusive_min else '>'} {minimum}, got {number}")
        return None
    if maximum is not None and number > maximum:
        errors.append(f"{name}: must be <= {maximum}, got {number}")
        return None
    return number


def _vector(value: Any, name: str, errors: List[str], length: int = 3, **kwargs: Any) -> Optional[Tuple[float, ...]]:
    try:
        items = list(value)
    except TypeError:
        errors.append(f"{name}: must be a list of {length} numbers, got {value!r}")
        return None
    if isinstance(value, (str, bytes, Mapping)) or len(items) != length:
        errors.append(f"{name}: must be a list of {length} numbers, got {value!r}")
        return None
    out = [_number(v, f"{name}[{i}]", errors, **kwargs) for i, v in enumerate(items)]
    return None if any(v is None for v in out) else tuple(out)


def _bool(value: Any, name: str, errors: List[str]) -> Optional[bool]:
    if isinstance(value, bool) or _is_np_bool(value):
        return bool(value)
    errors.append(f"{name}: must be true or false, got {value!r}")
    return None


def _choice(value: Any, name: str, allowed: Tuple[str, ...], errors: List[str]) -> Optional[str]:
    if isinstance(value, str) and value.strip().lower() in allowed:
        return value.strip().lower()
    errors.append(f"{name}: must be one of {', '.join(allowed)}, got {value!r}")
    return None


def _path(value: Any, name: str, errors: List[str], *, must_exist: bool) -> Optional[str]:
    if not isinstance(value, (str, os.PathLike)) or not str(value):
        errors.append(f"{name}: must be a path, got {value!r}")
        return None
    path = os.path.abspath(os.fspath(value))
    if must_exist:
        if not os.path.isfile(path):
            errors.append(f"{name}: file not found: {path}")
            return None
        if not os.access(path, os.R_OK):
            errors.append(f"{name}: file is not readable: {path}")
            return None
    return path


def _image_path(value: Any, name: str, errors: List[str]) -> Optional[str]:
    path = _path(value, name, errors, must_exist=True)
    if path is None:
        return None
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    try:
        reader.ReadImageInformation()
    except Exception as exc:  # noqa: BLE001 - SimpleITK raises RuntimeError with the reason
        errors.append(f"{name}: cannot read as an image ({path}): {str(exc).strip().splitlines()[0]}")
        return None
    return path


def _sequence_path(value: Any, name: str, errors: List[str]) -> Optional[str]:
    path = _path(value, name, errors, must_exist=True)
    if path is not None and os.path.splitext(path)[1].lower() not in SEQUENCE_SUFFIXES:
        errors.append(f"{name}: suffix must be one of {', '.join(SEQUENCE_SUFFIXES)}: {path}")
        return None
    return path


def _affine(value: Any, errors: List[str]) -> Optional[Tuple[Tuple[float, ...], ...]]:
    name = "prescription.affine"
    try:
        rows = [list(r) for r in value]
    except TypeError:
        errors.append(f"{name}: must be a 4x4 matrix, got {value!r}")
        return None
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        errors.append(f"{name}: must be a 4x4 matrix")
        return None
    out = [[_number(v, f"{name}[{i}][{j}]", errors) for j, v in enumerate(r)] for i, r in enumerate(rows)]
    if any(v is None for r in out for v in r):
        return None
    return tuple(tuple(r) for r in out)


def _units(value: Any, errors: List[str]) -> Dict[str, str]:
    units = dict(DEFAULT_UNITS)
    if value is None:
        return units
    if not isinstance(value, Mapping):
        errors.append(f"body_model.units: must be a mapping of {', '.join(DEFAULT_UNITS)} to units")
        return units
    for key, unit in value.items():
        if key not in DEFAULT_UNITS:
            errors.append(f"body_model.units.{key}: unknown map; use {', '.join(DEFAULT_UNITS)}")
            continue
        canonical = {u.lower(): u for u in SUPPORTED_UNITS[key]}
        if not isinstance(unit, str) or unit.strip().lower() not in canonical:
            errors.append(f"body_model.units.{key}: unsupported unit {unit!r}; supported: "
                          + ", ".join(SUPPORTED_UNITS[key]))
            continue
        units[key] = canonical[unit.strip().lower()]
    return units


def _parameters(raw: Any, methods: Tuple[str, ...], errors: List[str]) -> Dict[str, Any]:
    name = "isochromats.parameters"
    given: Dict[str, Any] = {}
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        errors.append(f"{name}: must be a mapping of method parameters")
        return {}
    used = {p for m in methods for p in METHOD_PARAMETERS[m]}
    for key, value in raw.items():
        if key not in _PARAMETER_RANGES:
            errors.append(f"{name}.{key}: unknown method parameter; known: {', '.join(_PARAMETER_RANGES)}")
            continue
        if key not in used:
            errors.append(f"{name}.{key}: not used by the selected methods ({', '.join(methods)})")
            continue
        kind, low, high, inclusive = _PARAMETER_RANGES[key]
        where = f"{name}.{key}"
        if key == "spacing_mm" and isinstance(value, str):
            if value.strip().lower() == "auto":
                given[key] = "auto"
            else:
                errors.append(f"{where}: must be three numbers or the word auto, got {value!r}")
            continue
        if kind == "int3":
            vec = _vector(value, where, errors, integer=True, minimum=low, maximum=high)
            if vec is not None:
                given[key] = tuple(int(v) for v in vec)
        elif kind == "float3":
            vec = _vector(value, where, errors, minimum=low, maximum=high if math.isfinite(high) else None)
            if vec is not None:
                given[key] = vec
        else:
            num = _number(value, where, errors, integer=(kind == "int"), minimum=low,
                          maximum=high if math.isfinite(high) else None, inclusive_min=inclusive)
            if num is not None:
                given[key] = num
    if "spacing_mm" in raw and "subdivisions" in raw:
        errors.append(f"{name}: spacing_mm and subdivisions cannot be given together")
    if "auto_scale" in given and given.get("spacing_mm") != "auto":
        errors.append(f"{name}.auto_scale: only applies with spacing_mm 'auto'")
    resolved: Dict[str, Any] = {}
    for key in _PARAMETER_RANGES:  # fixed order
        if key not in used:
            continue
        if key == "subdivisions" and "spacing_mm" in given:
            continue
        if key in ("spacing_mm", "auto_scale") and key not in given:
            continue
        if key in given:
            resolved[key] = given[key]
        elif key in PARAMETER_DEFAULTS:
            resolved[key] = PARAMETER_DEFAULTS[key]
    # relations between parameters are checked on the resolved values, so a default takes part
    if "refined_samples" in resolved and "base_samples" in resolved and resolved["refined_samples"] < resolved["base_samples"]:
        errors.append(f"{name}.refined_samples: must be >= base_samples ({resolved['base_samples']})")
    if "min_cell_mm" in resolved and "max_cell_mm" in resolved and resolved["min_cell_mm"] > resolved["max_cell_mm"]:
        errors.append(f"{name}.min_cell_mm: must be <= max_cell_mm ({resolved['max_cell_mm']})")
    return resolved


def _default_sampling(iso: Mapping[str, Any]) -> Any:
    """The method parameters to use; without a method and a spacing, ``spacing_mm: auto``."""
    parameters = iso.get("parameters")
    if "methods" in iso or not isinstance(parameters, (Mapping, type(None))):
        return parameters
    parameters = dict(parameters or {})
    if "spacing_mm" not in parameters and "subdivisions" not in parameters:
        parameters["spacing_mm"] = "auto"
    return parameters


def default_method_parameters(methods: Tuple[str, ...]) -> Dict[str, Any]:
    """The parameter defaults of the given (already normalised) methods."""
    return _parameters({}, tuple(methods), [])


def _sequence_checks(sequence, errors: List[str]) -> Optional[Dict[str, Any]]:
    """R9.5, R9.10, R9.13: every Reconstructor-required quantity must be read from the Sequence_File.

    The matrix (Ny phase lines, Nx readout), the FOV and the slice thickness are never supplied. A file whose matrix
    cannot be read or inferred from its ADC trajectory, or which does not encode its FOV or slice thickness, is
    reported here, naming each missing quantity. Returns the encoded quantities, or None if the file is unreadable.
    """
    try:
        encoded = read_sequence_params(sequence)
    except SequenceError as exc:
        errors.append(f"acquisition.sequence: {exc}")
        return None
    ny, nx = encoded["nP"], encoded["nF"]
    if ny is None or nx is None:
        missing = ("the matrix" if ny is None and nx is None else
                   "the readout matrix size (oversampling is not in the file)" if nx is None else
                   "the number of phase lines")
        analysis = encoded.get("readout_analysis", {})
        reason = analysis.get("reason") if isinstance(analysis, Mapping) else None
        detail = f" Physical inference unavailable: {reason}" if reason and nx is None else ""
        errors.append(
            "acquisition.sequence: the matrix cannot be read from the Sequence_File, which does not encode "
            + missing + " and whose ADC trajectory does not establish it." + detail
        )
    for name, label in (("fov_mm", "the field of view"), ("slice_thickness_mm", "the slice thickness")):
        if encoded[name] is None:
            errors.append(f"acquisition.sequence: the Sequence_File does not encode {name} ({label}), "
                          "which is read from the sequence and cannot be supplied")
    return encoded


def _affine_checks(affine, normal, isocenter, gap, num_slices, encoded, errors: List[str]) -> None:
    """R7.7/R7.8 on a supplied Affine, using the matrix, FOV and slice thickness read from the sequence."""
    if encoded is None:
        errors.append("prescription.affine: cannot check it, acquisition.sequence is unreadable")
        return
    ny, nx = encoded["nP"], encoded["nF"]
    fov_mm, t = encoded["fov_mm"], encoded["slice_thickness_mm"]
    if ny is None or nx is None or fov_mm is None or t is None:
        return                                    # already reported as not encoded in the sequence
    problems = geometry.affine_problems(affine, fov_mm[0] / nx, fov_mm[1] / ny, t + gap)
    if not problems:
        problems = geometry.prescription_consistency_problems(affine, normal, isocenter, nx, ny, num_slices)
    errors.extend(f"prescription.affine: {p}" if not p.startswith(("slice_normal", "isocenter")) else
                  f"prescription: {p}" for p in problems)


# ═══════════════════════════════════════════════════════════════════════════════
# resolve
# ═══════════════════════════════════════════════════════════════════════════════

def _section(raw: Mapping[str, Any], name: str, errors: List[str]) -> Mapping[str, Any]:
    value = raw.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        errors.append(f"{name}: must be a mapping")
        return {}
    for key in value:
        if key not in _SECTIONS[name]:
            errors.append(f"{name}.{key}: unknown key; known: {', '.join(_SECTIONS[name])}")
    return value


def resolve(raw: Mapping[str, Any], source: str = "api") -> ResolvedConfiguration:
    """Validate a nested raw mapping and return the ResolvedConfiguration, or raise ConfigurationError."""
    if source not in ("api", "yaml", "cli"):
        raise ValueError(f"source must be api, yaml or cli, got {source!r}")
    if not isinstance(raw, Mapping):
        raise ConfigurationError("the configuration must be a mapping of sections")
    # Provenance sections of an earlier run are output-only, so their removed names are not re-validated.
    errors: List[str] = list(find_legacy_parameters({k: v for k, v in raw.items() if k not in _OUTPUT_ONLY}))
    for key in raw:
        if key not in _SECTIONS and key not in _OUTPUT_ONLY:
            if not (isinstance(key, str) and key.lower() in LEGACY_PARAMETERS):
                errors.append(f"{key}: unknown section; known: {', '.join(list(_SECTIONS) + list(_OUTPUT_ONLY))}")

    body = _section(raw, "body_model", errors)
    acq = _section(raw, "acquisition", errors)
    pres = _section(raw, "prescription", errors)
    iso = _section(raw, "isochromats", errors)
    exe = _section(raw, "execution", errors)
    rec = _section(raw, "reconstruction", errors)
    out = _section(raw, "output", errors)
    if source == "yaml" and "apply_hamming" in rec:
        errors.append("reconstruction.apply_hamming: not a YAML key; use 'filter: hamming' or 'filter: none'")

    for required, section, label in (
            ("rho", body, "body_model.rho"), ("t1", body, "body_model.t1"), ("t2", body, "body_model.t2"),
            ("sequence", acq, "acquisition.sequence"), ("dir", out, "output.dir")):
        if section.get(required) is None:
            errors.append(f"{label}: required")

    rho = _image_path(body["rho"], "body_model.rho", errors) if body.get("rho") is not None else None
    t1 = _image_path(body["t1"], "body_model.t1", errors) if body.get("t1") is not None else None
    t2 = _image_path(body["t2"], "body_model.t2", errors) if body.get("t2") is not None else None
    delta_w = (_image_path(body["delta_w"], "body_model.delta_w", errors)
               if body.get("delta_w") is not None else None)
    units = _units(body.get("units"), errors)
    b1_minus = body.get("b1_minus") or ()
    if isinstance(b1_minus, (str, os.PathLike)):
        b1_minus = (b1_minus,)
    if not isinstance(b1_minus, (list, tuple)):
        errors.append("body_model.b1_minus: must be a list of files, one for each receive coil")
        b1_minus = ()
    b1_minus = tuple(_image_path(p, f"body_model.b1_minus[{i}]", errors) for i, p in enumerate(b1_minus))

    sequence = (_sequence_path(acq["sequence"], "acquisition.sequence", errors)
                if acq.get("sequence") is not None else None)
    b0 = _number(acq.get("b0", 3.0), "acquisition.b0", errors, positive=True)
    matrix = fov = thickness = None

    affine = _affine(pres["affine"], errors) if pres.get("affine") is not None else None
    normal = None
    if pres.get("slice_normal") is not None:
        normal = _vector(pres["slice_normal"], "prescription.slice_normal", errors)
        if normal is not None and math.sqrt(sum(v * v for v in normal)) < 1e-6:
            errors.append("prescription.slice_normal: norm must be >= 1e-6")
            normal = None
    isocenter = (_vector(pres["isocenter_mm"], "prescription.isocenter_mm", errors)
                 if pres.get("isocenter_mm") is not None else None)
    rotation = (_vector(pres["rotation_deg"], "prescription.rotation_deg", errors)
                if pres.get("rotation_deg") is not None else None)
    translation = (_vector(pres["translation_mm"], "prescription.translation_mm", errors)
                   if pres.get("translation_mm") is not None else None)
    if affine is not None and (rotation is not None or translation is not None):
        errors.append("prescription.affine cannot be combined with rotation_deg or translation_mm")
    if affine is None and pres.get("slice_normal") is None:
        normal = (0.0, 0.0, 1.0)
    if (isocenter is not None and affine is None and pres.get("slice_normal") is None
            and rotation is None and translation is None):
        errors.append("prescription.isocenter_mm: requires slice_normal or affine")
    num_slices = _number(pres.get("num_slices", 1), "prescription.num_slices", errors, integer=True, minimum=1)
    gap = _number(pres.get("slice_gap_mm", 0.0), "prescription.slice_gap_mm", errors, minimum=0.0)
    encoded = _sequence_checks(sequence, errors) if sequence is not None else None
    if encoded is not None:
        if encoded["nP"] is not None and encoded["nF"] is not None:
            matrix = (int(encoded["nP"]), int(encoded["nF"]))
        if encoded["fov_mm"] is not None:
            fov = tuple(float(value) for value in encoded["fov_mm"])
        if encoded["slice_thickness_mm"] is not None:
            thickness = float(encoded["slice_thickness_mm"])

    resolved_raw = raw.get("resolved")
    resolved_output = _plain(resolved_raw) if isinstance(resolved_raw, Mapping) else {}
    if encoded is not None:
        geometry_values = {
            "matrix": list(matrix) if matrix is not None else None,
            "fov_mm": list(fov) if fov is not None else None,
            "slice_thickness_mm": thickness,
        }
        geometry_sources = {
            "matrix": {
                "source": "sequence",
                "phase_profiles": encoded["source"]["nP"],
                "readout_matrix": encoded["source"]["nF"],
            },
            "fov_mm": {
                "source": "sequence",
                "sequence": encoded["source"]["fov_mm"],
            },
            "slice_thickness_mm": {
                "source": "sequence",
                "sequence": encoded["source"]["slice_thickness_mm"],
            },
        }
        oversampling_sources = {
            name: {"value": encoded[name], "source": encoded["source"][name]}
            for name in ("readout_os_requested", "oversampling", "readout_os_effective")
        }
        sequence_resolution = {
            "sequence": sequence,
            "acquisition_geometry": geometry_values,
            "acquisition_geometry_sources": geometry_sources,
            "readout_oversampling": oversampling_sources,
            "readout_analysis": encoded.get("readout_analysis"),
            "sequence_metadata": encoded,
        }
        previous = resolved_output.get("sequence_resolution")
        if (isinstance(previous, Mapping) and previous.get("sequence") == sequence and
                previous.get("sequence_metadata") == encoded and
                previous.get("acquisition_geometry") == geometry_values):
            sequence_resolution = dict(previous)
        resolved_output["sequence_resolution"] = sequence_resolution

    if affine is not None and sequence is not None and num_slices is not None and gap is not None:
        _affine_checks(affine, normal, isocenter, gap, num_slices, encoded, errors)

    methods: Tuple[str, ...] = ()
    try:
        methods = normalize_isochromat_methods(iso.get("methods", DEFAULT_SAMPLING_METHOD))
    except ConfigurationError as exc:
        errors.append(f"isochromats.methods: {exc}")
    parameters = (_parameters(_default_sampling(iso), methods, errors) if methods else {})
    margin_raw = iso.get("margin_mm")
    if margin_raw is None or (isinstance(margin_raw, str) and margin_raw.strip().lower() == "auto"):
        margin = "auto"     # the slice thickness comes from the sequence; isochromats.resolve_margin_mm
    else:
        margin = _vector(margin_raw, "isochromats.margin_mm", errors, minimum=0.0)
    seed_raw = iso.get("seed")
    seed = (secrets.randbits(32) if seed_raw is None else
            _number(seed_raw, "isochromats.seed", errors, integer=True, minimum=0, maximum=2 ** 32 - 1))

    device = _choice(exe.get("device", "cpu"), "execution.device", DEVICES, errors)
    engine = _choice(exe.get("engine") if exe.get("engine") is not None else "koma", "execution.engine", ENGINES, errors)
    if engine == "mr0" and methods and methods != ("regular",):
        errors.append("isochromats.methods: engine mr0 calculates voxels on a regular grid; use the method regular")
    n_threads = (_number(exe["n_threads"], "execution.n_threads", errors, integer=True, minimum=1)
                 if exe.get("n_threads") is not None else None)
    parallel = (_number(exe["parallel_slices"], "execution.parallel_slices", errors, integer=True, minimum=1)
                if exe.get("parallel_slices") is not None else None)
    gpu_slices = (_number(exe["gpu_slices"], "execution.gpu_slices", errors, integer=True, minimum=1)
                  if exe.get("gpu_slices") is not None else 1)
    if exe.get("gpu_slices") not in (None, 1) and device == "cpu":
        errors.append("execution.gpu_slices: only applies with execution.device 'gpu' (the CPU follows cpu_percent)")
    cpu_percent = _number(exe.get("cpu_percent") if exe.get("cpu_percent") is not None else 100.0,
                          "execution.cpu_percent", errors, minimum=0.0, inclusive_min=False, maximum=100.0)

    module = _choice(rec.get("module", "cartesian2d"), "reconstruction.module", RECONSTRUCTIONS, errors)
    filt = _choice(rec.get("filter", "hamming"), "reconstruction.filter", FILTERS, errors)
    image_oversampling = _choice(rec.get("image_oversampling", "remove"),
                                 "reconstruction.image_oversampling", OVERSAMPLING_CHOICES, errors)
    kspace_oversampling = _choice(rec.get("kspace_oversampling", "retain"),
                                  "reconstruction.kspace_oversampling", OVERSAMPLING_CHOICES, errors)

    out_dir = _path(out["dir"], "output.dir", errors, must_exist=False) if out.get("dir") is not None else None
    flags = {k: _bool(out.get(k, False), f"output.{k}", errors)
             for k in ("save_complex", "save_raw", "save_isochromats", "debug")}

    for name in _OUTPUT_ONLY:
        if raw.get(name) is not None and not isinstance(raw[name], Mapping):
            errors.append(f"{name}: must be a mapping")

    if errors:
        raise ConfigurationError(
            f"{len(errors)} problem(s) in the configuration:\n  - " + "\n  - ".join(errors))

    return ResolvedConfiguration(
        body_model=BodyModelConfig(rho, t1, t2, delta_w, units, b1_minus),
        acquisition=AcquisitionConfig(sequence, b0),
        prescription=PrescriptionConfig(affine, normal, isocenter, rotation, translation, num_slices, gap),
        isochromats=IsochromatsConfig(methods, parameters, margin, seed),
        execution=ExecutionConfig(device, n_threads, parallel, cpu_percent, gpu_slices, engine),
        reconstruction=ReconstructionConfig(module, filt, image_oversampling, kspace_oversampling),
        output=OutputConfig(out_dir, **flags),
        resolved=resolved_output or None,
        run_record=_plain(raw["run_record"]) if raw.get("run_record") is not None else None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# API kwargs and YAML
# ═══════════════════════════════════════════════════════════════════════════════

# API keyword -> (section, key)
API_KEYWORDS: Mapping[str, Tuple[str, str]] = {
    "rho_path": ("body_model", "rho"), "t1_path": ("body_model", "t1"), "t2_path": ("body_model", "t2"),
    "delta_w_path": ("body_model", "delta_w"), "units": ("body_model", "units"),
    "b1_minus_paths": ("body_model", "b1_minus"),
    "sequence_file": ("acquisition", "sequence"), "b0": ("acquisition", "b0"),
    "affine": ("prescription", "affine"), "isocenter_mm": ("prescription", "isocenter_mm"),
    "slice_normal": ("prescription", "slice_normal"), "rotation_deg": ("prescription", "rotation_deg"),
    "translation_mm": ("prescription", "translation_mm"), "num_slices": ("prescription", "num_slices"),
    "slice_gap_mm": ("prescription", "slice_gap_mm"),
    "isochromat_method": ("isochromats", "methods"),
    "method_parameters": ("isochromats", "parameters"), "margin_mm": ("isochromats", "margin_mm"),
    "seed": ("isochromats", "seed"),
    "n_threads": ("execution", "n_threads"), "parallel_slices": ("execution", "parallel_slices"),
    "cpu_percent": ("execution", "cpu_percent"), "gpu_slices": ("execution", "gpu_slices"),
    "engine": ("execution", "engine"),
    "reconstruction": ("reconstruction", "module"),
    "image_oversampling": ("reconstruction", "image_oversampling"),
    "kspace_oversampling": ("reconstruction", "kspace_oversampling"),
    "output_dir": ("output", "dir"), "save_complex": ("output", "save_complex"),
    "save_raw": ("output", "save_raw"), "save_isochromats": ("output", "save_isochromats"),
    "debug": ("output", "debug"),
}


def raw_from_api(**kwargs: Any) -> Dict[str, Dict[str, Any]]:
    """Map Pipeline_API keyword arguments onto the nested raw mapping. ``None`` means "not given".

    ``use_gpu`` becomes ``execution.device`` and ``apply_hamming`` becomes ``reconstruction.filter`` (C4).
    Unknown or removed arguments raise one ConfigurationError naming each of them.
    """
    raw: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for key, value in kwargs.items():
        if key.lower() in LEGACY_PARAMETERS:
            problems.append(legacy_message(key))
        elif key == "use_gpu":
            if value is not None:
                ok = _bool(value, "use_gpu", problems)
                if ok is not None:
                    raw.setdefault("execution", {})["device"] = "gpu" if ok else "cpu"
        elif key == "apply_hamming":
            if value is not None:
                ok = _bool(value, "apply_hamming", problems)
                if ok is not None:
                    raw.setdefault("reconstruction", {})["filter"] = "hamming" if ok else "none"
        elif key in API_KEYWORDS:
            if value is not None:
                section, name = API_KEYWORDS[key]
                raw.setdefault(section, {})[name] = value
        else:
            problems.append(f"unknown argument {key!r}")
    if problems:
        raise ConfigurationError("; ".join(problems))
    return raw


def load_yaml(path: Any) -> Dict[str, Any]:
    """Read a YAML configuration file into a raw mapping (``yaml.safe_load``)."""
    import yaml

    errors: List[str] = []
    resolved_path = _path(path, "config", errors, must_exist=True)
    if errors:
        raise ConfigurationError("; ".join(errors))
    with open(resolved_path, encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"{resolved_path}: invalid YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ConfigurationError(f"{resolved_path}: the top level must be a mapping of sections")
    return dict(data)


def save_yaml(config: ResolvedConfiguration, path: Any) -> str:
    """Write the configuration with ``yaml.safe_dump`` (floats keep ``repr`` precision)."""
    import yaml

    target = os.path.abspath(os.fspath(path))
    with open(target, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False, default_flow_style=None)
    return target
