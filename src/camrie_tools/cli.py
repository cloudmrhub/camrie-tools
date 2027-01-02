"""``camrie`` command line (R16): argparse -> nested raw mapping -> ``configuration.resolve`` -> pipeline.

Every option defaults to ``argparse.SUPPRESS``, so explicit use is detectable. Precedence is: explicit CLI option,
then the YAML ``--config`` value, then the schema default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence

from camrie_tools import configuration
from camrie_tools.body_model import DEFAULT_UNITS, SUPPORTED_UNITS
from camrie_tools.errors import CamrieError, ConfigurationError

EXIT_RUNTIME = 1
EXIT_USAGE = 2
S = argparse.SUPPRESS

# argparse destination -> (section, key). Method flags are under isochromats.parameters.
_OPTION_FIELDS: Mapping[str, Any] = {
    "rho": ("body_model", "rho"), "t1": ("body_model", "t1"), "t2": ("body_model", "t2"),
    "delta_w": ("body_model", "delta_w"), "b1_minus": ("body_model", "b1_minus"),
    "sequence": ("acquisition", "sequence"), "b0": ("acquisition", "b0"),
    "normal": ("prescription", "slice_normal"), "isocenter": ("prescription", "isocenter_mm"),
    "rotation_deg": ("prescription", "rotation_deg"),
    "translation_mm": ("prescription", "translation_mm"),
    "num_slices": ("prescription", "num_slices"), "slice_gap_mm": ("prescription", "slice_gap_mm"),
    "margin_mm": ("isochromats", "margin_mm"),
    "method": ("isochromats", "methods"), "seed": ("isochromats", "seed"),
    "threads": ("execution", "n_threads"), "parallel_slices": ("execution", "parallel_slices"),
    "cpu_percent": ("execution", "cpu_percent"), "gpu_slices": ("execution", "gpu_slices"),
    "engine": ("execution", "engine"),
    "reconstruction": ("reconstruction", "module"), "filter": ("reconstruction", "filter"),
    "image_oversampling": ("reconstruction", "image_oversampling"),
    "kspace_oversampling": ("reconstruction", "kspace_oversampling"),
    "output_dir": ("output", "dir"), "save_complex": ("output", "save_complex"),
    "save_raw": ("output", "save_raw"), "save_isochromats": ("output", "save_isochromats"),
    "debug": ("output", "debug"),
}
_PARAMETER_OPTIONS = {
    "subdivisions": "subdivisions", "spacing_mm": "spacing_mm", "auto_scale": "auto_scale", "jitter": "jitter",
    "samples_per_voxel": "samples_per_voxel", "min_distance_mm": "min_distance_mm",
    "boundary_samples": "boundary_samples", "base_samples": "base_samples", "refined_samples": "refined_samples",
    "refine_threshold": "refine_threshold", "max_cell_mm": "max_cell_mm", "min_cell_mm": "min_cell_mm",
}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # exit status 2, one line naming the option
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _build_run_parser(sub: Any) -> None:
    run = sub.add_parser(
        "run", help="simulate and reconstruct an acquisition",
        description="Simulate an MRI acquisition of a body model and reconstruct it. Precedence of settings: an "
                    "explicit command-line option, then the --config YAML value, then the default.")
    a = run.add_argument
    a("--config", metavar="FILE", default=S, help="YAML configuration file (see resolved_config.yaml of a run)")
    a("--rho", metavar="FILE", default=S, help="proton density NIfTI")
    a("--t1", metavar="FILE", default=S, help="T1 NIfTI")
    a("--t2", metavar="FILE", default=S, help="T2 NIfTI")
    a("--delta-w", dest="delta_w", metavar="FILE", default=S, help="optional off-resonance NIfTI")
    a("--b1-minus", dest="b1_minus", nargs="+", metavar="FILE", default=S,
      help="optional complex receive sensitivity (B1-) NIfTI of each coil: one k-space per coil, combined by root sum of squares")
    a("--units-config", dest="units_config", metavar="FILE", default=S,
      help="optional YAML unit mapping; direct --rho-unit/--t1-unit/--t2-unit/--delta-w-unit options are also available")
    for name in ("rho", "t1", "t2", "delta_w"):
        a(f"--{name.replace('_', '-')}-unit", dest=f"{name}_unit", choices=SUPPORTED_UNITS[name], default=S,
          help=f"unit for --{name.replace('_', '-')}; default {DEFAULT_UNITS[name]}")
    a("--sequence", metavar="FILE", default=S,
      help="Pulseq .seq or MTRK .mtrk file (used unchanged); its matrix, oversampling, FOV and slice thickness are read from it")
    a("--b0", type=float, metavar="T", default=S, help="main field strength in tesla (default 3.0)")
    a("--affine", metavar="JSON_OR_FILE", default=S,
      help="4x4 voxel-index to LPS-mm matrix as JSON text or a file (excludes normal/rotation options)")
    a("--normal", "-n", type=float, nargs=3, metavar=("X", "Y", "Z"), default=S,
      help="slice normal in LPS (default 0 0 1 without --affine)")
    a("--isocenter", type=float, nargs=3, metavar=("X", "Y", "Z"), default=S,
      help="base slice-stack center in LPS mm (default: body-model center); needs --normal or a rotation option")
    a("--rotation-deg", dest="rotation_deg", type=float, nargs=3, metavar=("LPS_X", "LPS_Y", "IN_PLANE"), default=S,
      help="rotations in degrees: fixed LPS X, then LPS Y, with in-plane rotation about the base normal")
    a("--translation-mm", dest="translation_mm", type=float, nargs=3, metavar=("X", "Y", "Z"), default=S,
      help="translation added to the base stack center in LPS millimetres")
    a("--num-slices", dest="num_slices", type=int, metavar="N", default=S, help="number of slices (default 1)")
    a("--slice-gap-mm", dest="slice_gap_mm", type=float, metavar="MM", default=S,
      help="gap between slices in mm (default 0.0)")
    a("--margin-mm", dest="margin_mm", type=float, nargs=3, metavar=("R", "P", "S"), default=S,
      help="isochromat margin around the slice in mm along readout, phase, slice (default: 0 0 and half the slice thickness)")
    a("--method", nargs="+", metavar="NAME", default=S,
      help="sampling method(s), one of: " + ", ".join(configuration.SAMPLING_METHODS) + " (default regular)")
    a("--subdivisions", type=int, nargs=3, metavar=("A", "B", "C"), default=S,
      help="points per voxel along readout, phase, slice, each 1-64 (default 1 1 1); excludes --spacing-mm")
    a("--spacing-mm", dest="spacing_mm", nargs="+", metavar="X|auto", default=S,
      help="point spacing in mm (X Y Z) instead of --subdivisions, or the word auto: the spacing is chosen from the "
           "sequence's gradient moments so that the lattice does not cause ghosting (see README, 'Isochromat spacing')")
    a("--auto-scale", dest="auto_scale", type=float, nargs=3, metavar=("X", "Y", "Z"), default=S,
      help="with --spacing-mm auto: multiply the automatic spacing per axis (0.1-16, default 1 1 1). Above 1 uses "
           "fewer points but can bring ghosting back unless the lattice is jittered (stratified)")
    a("--jitter", type=float, metavar="F", default=S, help="stratified jitter fraction in [0, 1] (default 1.0)")
    a("--samples-per-voxel", dest="samples_per_voxel", type=int, metavar="N", default=S,
      help="points per voxel for random, halton, sobol, sobol_rotated, 1-4096 (default 8)")
    a("--min-distance-mm", dest="min_distance_mm", type=float, metavar="MM", default=S,
      help="poisson_disk minimum distance in mm (default 1.0)")
    a("--boundary-samples", dest="boundary_samples", type=int, metavar="N", default=S,
      help="points in a boundary voxel for voxel_center_boundary_refine, 2-4096 (default 8)")
    a("--base-samples", dest="base_samples", type=int, metavar="N", default=S,
      help="points in a low-contrast voxel for the adaptive methods (default 1)")
    a("--refined-samples", dest="refined_samples", type=int, metavar="N", default=S,
      help="points in a high-contrast voxel for the adaptive methods, >= base (default 8)")
    a("--refine-threshold", dest="refine_threshold", type=float, metavar="F", default=S,
      help="contrast threshold in [0, 1] above which a voxel or cell is refined (default 0.1)")
    a("--max-cell-mm", dest="max_cell_mm", type=float, metavar="MM", default=S,
      help="octree_adaptive root cell edge in mm, (0, 64] (default 4.0)")
    a("--min-cell-mm", dest="min_cell_mm", type=float, metavar="MM", default=S,
      help="octree_adaptive smallest cell edge in mm (default 0.5)")
    a("--seed", type=int, metavar="N", default=S, help="random seed, 0 to 2^32-1 (default: drawn and recorded)")
    a("--device", choices=configuration.DEVICES, default=S, help="simulation device (default cpu)")
    a("--engine", choices=configuration.ENGINES, default=S,
      help="who calculates the signal: koma (KomaMRI, every isochromat, default) or mr0 (MR-zero, a formula for the "
           "dephasing inside each voxel: faster for spoiled sequences; needs pip install camrie-tools[mr0])")
    a("--cpu-percent", dest="cpu_percent", type=float, metavar="PCT", default=S,
      help="share of the available CPU cores to use, (0, 100] (default 100: all of them)")
    a("--threads", type=int, metavar="N", default=S,
      help="Julia threads (default: all allowed by --cpu-percent)")
    a("--parallel-slices", dest="parallel_slices", type=int, metavar="N", default=S,
      help="workers that prepare slice phantoms (default: as many as allowed by --cpu-percent, up to the slice count)")
    a("--gpu-slices", dest="gpu_slices", type=int, metavar="N", default=S,
      help="slices simulated at the same time on the GPU (default 1; GPU runs only, the CPU follows --cpu-percent)")
    a("--reconstruction", choices=configuration.RECONSTRUCTIONS, default=S, help="reconstruction module")
    a("--filter", choices=configuration.FILTERS, default=S, help="k-space filter (default hamming)")
    a("--image-oversampling", dest="image_oversampling", choices=configuration.OVERSAMPLING_CHOICES, default=S,
      help="retain acquired readout oversampling in the image or crop to nominal geometry (default remove)")
    a("--kspace-oversampling", dest="kspace_oversampling", choices=configuration.OVERSAMPLING_CHOICES, default=S,
      help="retain acquired k-space or export its nominal-FOV cropped representation (default retain)")
    a("--output-dir", dest="output_dir", metavar="DIR", default=S, help="output directory")
    a("--save-complex", dest="save_complex", action="store_true", default=S, help="also write the complex image")
    a("--save-raw", dest="save_raw", action="store_true", default=S, help="also write raw_data.npz")
    a("--save-isochromats", dest="save_isochromats", action="store_true", default=S,
      help="also write the isochromats of every slice")
    a("--debug", action="store_true", default=S, help="keep intermediate files and print tracebacks")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="camrie", description="CAMRIE MRI simulation")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    _build_run_parser(sub)
    experiment = sub.add_parser(
        "experiment", help="run a sequential sampling comparison from a JSON experiment file",
        description="Run isochromat sampling variants sequentially and update an experiment_results.json report.")
    experiment.add_argument("--config", required=True, metavar="FILE", help="playground experiment JSON")
    experiment.add_argument("--resume", action="store_true",
                            help="continue an existing output directory: completed runs are kept, the others are run again")
    doctor = sub.add_parser("doctor", help="check the hardware, the Julia backend and the start-up cache",
                            description="Report the detected hardware, Julia/Koma/CUDA versions and whether the warm-up cache is current.")
    doctor.add_argument("--fix", action="store_true", help="install or rebuild the warm-up cache when it is missing or stale")
    doctor.add_argument("--project-dir", default=None, help="Julia project (default: shared backend environment selection)")
    reconstruct = sub.add_parser('reconstruct', help='reconstruct a portable raw_data.npz without Julia or input maps')
    reconstruct.add_argument('--raw', required=True, help='raw acquisition NPZ file')
    reconstruct.add_argument('--output-dir', required=True, help='output directory')
    reconstruct.add_argument('--reconstruction', choices=['cartesian2d'], default=None, help='module (default: inherit raw file)')
    reconstruct.add_argument('--filter', choices=['hamming', 'none'], default=None, help='window (default: inherit raw file)')
    reconstruct.add_argument('--image-oversampling', choices=configuration.OVERSAMPLING_CHOICES, default=None,
                             help='output image readout oversampling (default: inherit raw file)')
    reconstruct.add_argument('--kspace-oversampling', choices=configuration.OVERSAMPLING_CHOICES, default=None,
                             help='output k-space readout oversampling (default: inherit raw file)')
    reconstruct.add_argument('--save-complex', action=argparse.BooleanOptionalAction, default=None,
                             help='save complex NIfTI (default: inherit raw file)')
    return parser


# ═══════════════════════════════════════════════════════════════════════════════
# Arguments -> raw mapping
# ═══════════════════════════════════════════════════════════════════════════════

def _read_structured(path: str, option: str) -> Any:
    if not os.path.isfile(path):
        raise ConfigurationError(f"{option}: file not found: {path}")
    import yaml

    try:
        with open(path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)  # JSON is a subset of YAML
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"{option}: cannot read {path}: {exc}") from exc


def _read_affine(path: str) -> List[List[float]]:
    try:
        is_file = os.path.isfile(path)
    except OSError:
        is_file = False
    if is_file:
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            raise ConfigurationError(f"--affine: cannot read {path}: {exc}") from exc
    else:
        text = path
    try:
        data = json.loads(text)
    except ValueError:
        try:
            data = [[float(v) for v in line.replace(",", " ").split()] for line in text.splitlines() if line.strip()]
        except ValueError as exc:
            raise ConfigurationError("--affine: expected a JSON 4x4 matrix or a readable file containing one") from exc
    return data


def _check_cli_conflicts(given: Mapping[str, Any]) -> None:
    problems = []
    rotations = "rotation_deg" in given or "translation_mm" in given
    if "affine" in given and ("normal" in given or "isocenter" in given or rotations):
        problems.append("--affine cannot be combined with normal, isocenter, rotation or translation options")
    if "isocenter" in given and "normal" not in given and not rotations:
        problems.append("--isocenter needs --normal or a rotation/translation option")
    if "subdivisions" in given and "spacing_mm" in given:
        problems.append("--subdivisions cannot be combined with --spacing-mm")
    if problems:
        raise ConfigurationError("; ".join(problems))


def _spacing_option(values):
    """``--spacing-mm auto`` or ``--spacing-mm X Y Z``."""
    if len(values) == 1 and values[0].lower() == "auto":
        return "auto"
    try:
        numbers = [float(v) for v in values]
    except ValueError:
        numbers = []
    if len(numbers) != 3:
        raise ConfigurationError("--spacing-mm: expected the word auto or three numbers X Y Z")
    return numbers


def raw_from_namespace(ns: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    """The nested raw mapping of the options given explicitly on the command line."""
    given = {k: v for k, v in vars(ns).items() if k not in ("command", "config")}
    _check_cli_conflicts(given)
    raw: Dict[str, Dict[str, Any]] = {}

    def put(section: str, key: str, value: Any) -> None:
        raw.setdefault(section, {})[key] = value

    for dest, (section, key) in _OPTION_FIELDS.items():
        if dest in given:
            put(section, key, given[dest])
    if "device" in given:
        put("execution", "device", given["device"])
    for dest, key in _PARAMETER_OPTIONS.items():
        if dest in given:
            value = given[dest]
            if dest == "spacing_mm":
                value = _spacing_option(value)
            raw.setdefault("isochromats", {}).setdefault("parameters", {})[key] = value
    if "units_config" in given:
        units = _read_structured(given["units_config"], "--units-config")
        if not isinstance(units, Mapping):
            raise ConfigurationError(f"--units-config: {given['units_config']} must be a mapping")
        units = dict(units)
    else:
        units = {}
    for name in ("rho", "t1", "t2", "delta_w"):
        dest = f"{name}_unit"
        if dest in given:
            units[name] = given[dest]
    if units:
        put("body_model", "units", units)
    if "affine" in given:
        put("prescription", "affine", _read_affine(given["affine"]))
    return raw


def merge_raw(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """``override`` wins key by key; ``isochromats.parameters`` and ``body_model.units`` merge key by key too."""
    merged: Dict[str, Any] = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in base.items()}
    for section, values in override.items():
        target = merged.setdefault(section, {})
        if not isinstance(target, dict):
            merged[section] = target = {}
        for key, value in values.items():
            if isinstance(value, Mapping) and isinstance(target.get(key), Mapping):
                target[key] = {**target[key], **value}
            else:
                target[key] = value
        # subdivisions and spacing_mm are alternative cell-size controls: the explicit one replaces the other
        parameters, replaced = target.get("parameters"), values.get("parameters", {}) if section == "isochromats" else {}
        if isinstance(parameters, dict):
            for given, other in (("subdivisions", "spacing_mm"), ("spacing_mm", "subdivisions")):
                if given in replaced:
                    parameters.pop(other, None)
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════════

def _run(ns: argparse.Namespace) -> int:
    cli_raw = raw_from_namespace(ns)
    if hasattr(ns, "config"):
        raw = merge_raw(configuration.load_yaml(ns.config), cli_raw)
        source = "yaml"
    else:
        raw, source = cli_raw, "cli"
    resolved = configuration.resolve(raw, source)
    from camrie_tools import pipeline

    result = pipeline.run_resolved(resolved)
    print(result.reconstruction_path)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    debug = getattr(ns, "debug", False)
    try:
        import faulthandler
        faulthandler.enable()          # a native crash (for example out of memory) then prints where it happened
    except (RuntimeError, ValueError, OSError):
        pass                           # no usable stderr; nothing to enable
    try:
        if ns.command == 'reconstruct':
            from camrie_tools.pipeline import reconstruct_raw
            result = reconstruct_raw(ns.raw, ns.output_dir, reconstruction=ns.reconstruction,
                                     filter=ns.filter, save_complex=ns.save_complex,
                                     image_oversampling=ns.image_oversampling,
                                     kspace_oversampling=ns.kspace_oversampling)
            print(result.reconstruction_path)
            return 0
        if ns.command == 'experiment':
            from camrie_tools.experiments import run_experiment
            result = run_experiment(ns.config, resume=ns.resume)
            return EXIT_RUNTIME if result["failed_runs"] else 0
        if ns.command == 'doctor':
            from camrie_tools._julia import doctor
            return doctor(ns.project_dir, fix=ns.fix)
        return _run(ns)
    except CamrieError as exc:
        if debug:
            traceback.print_exc()
        print(f"camrie: error: {exc}", file=sys.stderr)
        return EXIT_USAGE if isinstance(exc, ConfigurationError) else EXIT_RUNTIME


if __name__ == "__main__":
    raise SystemExit(main())
