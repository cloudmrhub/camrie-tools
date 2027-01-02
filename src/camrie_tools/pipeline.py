"""CAMRIE pipeline orchestration (v2): resolve -> geometry -> isochromats -> Koma simulation -> reconstruction -> NIfTI.

The backend signal already includes the receiver-phase convention. Reconstruction never reapplies it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from camrie_tools import configuration
from camrie_tools import cpu as cpu_module
from camrie_tools import geometry as geometry_module
from camrie_tools import isochromats as isochromats_module
from camrie_tools import progress
from camrie_tools import sampling_diagnostics as sampling_diagnostics_module
from camrie_tools import slice_layout
from camrie_tools.body_model import BodyModel, ReceiveCoils
from camrie_tools.configuration import (  # noqa: F401  (re-exported public API)
    LEGACY_PARAMETERS,
    ResolvedConfiguration,
    normalize_isochromat_methods,
)
from camrie_tools.errors import (  # noqa: F401  (re-exported public API)
    CamrieError,
    ConfigurationError,
    ExportError,
    GpuUnavailableError,
    SequenceError,
    SimulationError,
    UnsupportedAcquisitionError,
)
from camrie_tools.reconstruction import get_reconstructor
from camrie_tools.reconstruction import raw as raw_data
from camrie_tools.reconstruction.readout import analyze_readout, remove_readout_oversampling
from camrie_tools.sequence import (  # noqa: F401  (read_sequence_params is re-exported public API)
    read_sequence_params,
    sequence_moments,
    sequence_report,
    sequence_sha256,
)
from camrie_tools.simulation import run_slice_batch, save_coil_maps, save_phantom_hdf5


BYTES_PER_CANDIDATE = 500          # peak memory while a slice is prepared (measured about 300 B; the rest is the file write)
BYTES_PER_ISOCHROMAT = 220         # of these, for a spacing_mm lattice beyond one slab (every point counted as tissue)
_OUT_OF_MEMORY = "out of memory"
_SLICE_CONTEXT: dict = {}


def _slice_bytes(candidates: int, iso_cfg) -> int:
    """Peak memory to prepare one slice. A spacing_mm lattice is filled in slabs and keeps only the points in tissue."""
    if "spacing_mm" not in iso_cfg.parameters or not set(iso_cfg.methods) <= {"regular", "stratified"}:
        return candidates * BYTES_PER_CANDIDATE
    slab = isochromats_module.LATTICE_SLAB_POINTS
    return min(candidates, slab) * BYTES_PER_CANDIDATE + max(candidates - slab, 0) * BYTES_PER_ISOCHROMAT


def _set_slice_context(context: dict) -> None:
    _SLICE_CONTEXT.clear()
    _SLICE_CONTEXT.update(context)


def _coil_file(work, k: int) -> str:
    return os.path.join(work, f"coils_{k:03d}.npz")


def _save_slice_coils(receive, acquisition, k: int, positions_mm, offset_mm: float, path: str) -> str:
    """The coil sensitivities around the isochromats of slice ``k``, on a grid along the acquisition axes.

    The maps are smooth; the grid has half their spacing and reaches one step beyond the isochromats."""
    step = receive.spacing_mm / 2.0
    low, high = positions_mm.min(axis=0) - step, positions_mm.max(axis=0) + step
    axes = [np.linspace(a, b, int(np.ceil((b - a) / step)) + 1) for a, b in zip(low, high)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    values = receive.evaluate(acquisition.acquisition_to_world(points.reshape(-1, 3), k))
    return save_coil_maps(path, axes[0] * 1e-3, axes[1] * 1e-3, (axes[2] + offset_mm) * 1e-3,
                          values.reshape(points.shape[:3] + (len(receive),)))


def _prepare_slice(k: int) -> dict:
    """Isochromats, diagnostics and phantom file of slice ``k``.

    Runs in a worker process (numpy sampling holds the GIL, so threads would not use the cores); the randomness of a
    slice depends only on seed and indices, so the result does not depend on the number of workers.
    """
    c = _SLICE_CONTEXT
    iso_cfg = c["iso_cfg"]
    try:
        iso = isochromats_module.generate_isochromats(
            c["body"], c["acquisition"], k, methods=iso_cfg.methods,
            parameters=iso_cfg.parameters, margin_mm=iso_cfg.margin_mm, seed=iso_cfg.seed)
        sampling = sampling_diagnostics_module.slice_diagnostics(
            iso, c["acquisition"], k, margin_mm=iso_cfg.margin_mm)
        if c["save_isochromats"]:
            iso.save(os.path.join(c["out"], f"isochromats_{k:03d}.npz"))
        if len(iso) == 0:
            return {"k": k, "path": None, "sampling": sampling, "message": None}
        phantom = isochromats_module.write_phantom_arrays(iso)
        # the sequence excites this slice where its frequency offset points
        phantom["z"] = phantom["z"] + c["slice_offsets_mm"][k] * 1e-3
        paths = []
        for band, (low, high) in enumerate(c["bands_m"]):
            keep = slice(None) if low is None else (phantom["y"] >= low) & (phantom["y"] < high)
            part = {name: values[keep] for name, values in phantom.items()}
            if not part["x"].size:
                continue
            part["name"] = f"slice_{k}" if low is None else f"slice_{k}_band_{band}"
            suffix = "" if low is None else f"_{band:02d}"
            paths.append((band, save_phantom_hdf5(part, os.path.join(c["work"], f"phantom_{k:03d}{suffix}.h5"))))
        if c.get("receive") is not None:
            _save_slice_coils(c["receive"], c["acquisition"], k, iso.pos_acq_mm, c["slice_offsets_mm"][k],
                              _coil_file(c["work"], k))
        return {"k": k, "path": paths, "sampling": sampling,
                "message": f"  slice {k}: {len(iso)} isochromats, total volume {iso.weight_mm3.sum():.6g} mm^3"}
    except MemoryError:
        return {"k": k, "path": _OUT_OF_MEMORY, "sampling": None, "message": None}


@dataclass(frozen=True)
class PipelineResult:
    output_dir: str
    reconstruction_path: str
    complex_path: Optional[str]
    raw_path: Optional[str]
    resolved: Union[ResolvedConfiguration, dict]
    geometry: Any
    execution_backend: str
    empty_slices: Tuple[int, ...]


def run_pipeline(
    *, rho_path=None, t1_path=None, t2_path=None, sequence_file=None, output_dir=None,
    delta_w_path=None, b1_minus_paths=None, units=None, b0=3.0, affine=None, isocenter_mm=None, slice_normal=None,
    rotation_deg=None, translation_mm=None, num_slices=1, slice_gap_mm=0.0,
    isochromat_method=None, method_parameters=None,
    margin_mm="auto", seed=None, use_gpu=False, n_threads=None, parallel_slices=None, cpu_percent=100.0,
        gpu_slices=None, reconstruction="cartesian2d", apply_hamming=True, image_oversampling="remove", kspace_oversampling="retain",
    save_complex=False, save_raw=False,
    save_isochromats=False, debug=False, engine="koma", **unexpected,
) -> PipelineResult:
    """Simulate and reconstruct one acquisition (v2). Raises ConfigurationError, writing nothing, on any bad input.

    ``**unexpected`` exists only so that removed (Legacy_Parameter) and unknown arguments are reported by name.
    """
    named = dict(
        rho_path=rho_path, t1_path=t1_path, t2_path=t2_path, sequence_file=sequence_file, output_dir=output_dir,
        delta_w_path=delta_w_path, b1_minus_paths=b1_minus_paths, units=units, b0=b0, affine=affine, isocenter_mm=isocenter_mm,
        slice_normal=slice_normal, rotation_deg=rotation_deg, translation_mm=translation_mm,
        num_slices=num_slices,
        slice_gap_mm=slice_gap_mm,
        isochromat_method=isochromat_method, method_parameters=method_parameters, margin_mm=margin_mm, seed=seed,
        use_gpu=use_gpu, n_threads=n_threads, parallel_slices=parallel_slices, cpu_percent=cpu_percent,
                gpu_slices=gpu_slices, reconstruction=reconstruction,
        apply_hamming=apply_hamming, image_oversampling=image_oversampling, kspace_oversampling=kspace_oversampling,
        save_complex=save_complex, save_raw=save_raw,
        save_isochromats=save_isochromats, debug=debug, engine=engine)
    raw = configuration.raw_from_api(**named, **unexpected)
    return run_resolved(configuration.resolve(raw, "api"))


def _acquisition_geometry(rc, seq_params, body):
    """The prescribed AcquisitionGeometry: the matrix, FOV and slice thickness are all read from the sequence."""
    pres = rc.prescription
    matrix = (int(seq_params["nP"]), int(seq_params["nF"]))
    fov = tuple(float(v) for v in seq_params["fov_mm"])
    thickness = float(seq_params["slice_thickness_mm"])
    affine = pres.affine
    normal, isocenter = pres.slice_normal, pres.isocenter_mm
    if pres.rotation_deg is not None or pres.translation_mm is not None:
        isocenter = body.center() if isocenter is None else isocenter
        affine = geometry_module.rotated_prescription_affine(
            normal=(0.0, 0.0, 1.0) if normal is None else normal,
            isocenter=isocenter,
            translation_mm=(0.0, 0.0, 0.0) if pres.translation_mm is None else pres.translation_mm,
            rotation_deg=(0.0, 0.0, 0.0) if pres.rotation_deg is None else pres.rotation_deg,
            nx=matrix[1], ny=matrix[0], num_slices=pres.num_slices,
            dx=fov[0] / matrix[1], dy=fov[1] / matrix[0],
            slice_spacing=thickness + pres.slice_gap_mm,
        )
        normal, isocenter = None, None
    return geometry_module.build_acquisition_geometry(
        matrix=matrix, fov_mm=fov, slice_thickness_mm=thickness, slice_gap_mm=pres.slice_gap_mm,
        num_slices=pres.num_slices, affine=affine, normal=normal, isocenter=isocenter,
        body_center=body.center() if affine is None else None)


def _sequence_stack(acquisition, layout, sequence_file):
    """(Geometry, position of every slice in the sequence (mm)). The slices of a multislice sequence come from its file."""
    offsets = (layout or {}).get("slice_offsets_mm") or [0.0]
    if len(offsets) == 1:
        return acquisition, offsets * acquisition.num_slices
    spacing = layout["slice_spacing_mm"]
    if acquisition.num_slices != len(offsets) or abs(acquisition.slice_spacing_mm - spacing) > 0.05:
        print(f"  Slices: {os.path.basename(sequence_file)} excites {len(offsets)} slices every {spacing:.4g} mm; they replace the "
              f"requested {acquisition.num_slices} slice(s) every {acquisition.slice_spacing_mm:.4g} mm. The center and the "
              "orientation are kept.")
    return geometry_module.sequence_stack_geometry(acquisition, len(offsets), spacing), offsets


def _bands_m(acquisition, factor):
    """Parts of the object along the phase direction which are simulated separately, or [(None, None)] for all of it.

    A scan that skips lines (factor R) has a field of view R times smaller and needs several receive coils to undo the
    aliasing. There is one ideal coil here, so the object is simulated in 2R bands, each of which fits in the small field
    of view: this is an ideal parallel imaging reconstruction, without noise amplification or calibration errors.
    """
    if factor == 1:
        return [(None, None)]
    fov = acquisition.fov_mm[1] * 1e-3
    edges = np.linspace(-fov / 2.0, fov / 2.0, 2 * factor + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    return list(zip(edges[:-1], edges[1:]))


def _collect_profiles(kspace, k, t_adc, lengths, events, offsets_mm, order):
    """Imaging readouts of every slice, in the acquisition order of the first one: (signals, k, t, events).

    ``order[i]`` is the slice of simulation ``i``. The readouts of the other slices and calibration scans are left out.
    """
    distinct = list(dict.fromkeys(offsets_mm))
    groups = dict(zip(distinct, slice_layout.profiles_by_slice(events, distinct)))
    start = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)

    def rows(profiles):
        return np.stack([k[start[p]:start[p] + lengths[p]] for p in profiles])

    first = groups[offsets_mm[0]]
    reference = rows(first)
    rank = np.argsort(np.argsort(reference[:, :, 1].mean(axis=1), kind="stable"), kind="stable")
    line_step = np.ptp(reference[:, :, 1]) / max(len(first) - 1, 1)
    arranged = {}
    for offset, profiles in groups.items():
        if len(profiles) != len(first):
            raise UnsupportedAcquisitionError("the slices do not have the same number of readouts")
        own = rows(profiles)
        sorted_profiles = np.asarray(profiles)[np.argsort(own[:, :, 1].mean(axis=1), kind="stable")]
        arranged[offset] = sorted_profiles[rank]
        difference = np.abs(rows(arranged[offset])[:, :, :2] - reference[:, :, :2]).max()
        if line_step > 0 and difference > 0.01 * line_step:
            raise UnsupportedAcquisitionError(
                f"the slices do not acquire the same k-space lines (difference {difference:.3g} 1/m)")
    signals = [np.stack([data[p] for p in arranged[offsets_mm[s]]]) for data, s in zip(kspace, order)]
    times = np.concatenate([t_adc[start[p]:start[p] + lengths[p]] for p in first])
    return signals, reference, times, slice_layout.events_of_profiles(events, first)


def _readout_report(k, acquisition, requested_os):
    kx = np.asarray(k, dtype=np.float64)[:, :, 0]
    order = np.argsort(kx, axis=1, kind="stable")
    kx = np.take_along_axis(kx, order, axis=1)
    profile = analyze_readout(kx, acquisition.matrix[1], acquisition.voxel_mm[0] * 1e-3)
    effective_os = profile["effective_oversampling"]
    return {
        **profile,
        "nominal_matrix_Ny_Nx": list(acquisition.matrix),
        "acquired_adc_samples_per_readout": int(kx.shape[1]),
        "nominal_fov_readout_phase_mm": list(acquisition.fov_mm),
        "effective_acquisition_fov_readout_mm": (
            float(profile["effective_fov_m"]) * 1e3 if profile["effective_fov_m"] is not None else None
        ),
        "requested_sequence_oversampling": requested_os,
        "effective_backend_oversampling": effective_os,
        "backend_request_discrepancy": (
            None if requested_os is None or effective_os is None or np.isclose(requested_os, effective_os, rtol=1e-4)
            else f"Sequence requests {requested_os:g}x readout oversampling; trajectory measures {effective_os:g}x."
        ),
    }


def _preview(path, image):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.flipud(image), cmap="gray")  # display-only flip (radiological convention)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _resolve_margin(rc, acquisition):
    """``rc`` with ``margin_mm: auto`` replaced by millimetres, so that the saved configuration states what was used."""
    margin = isochromats_module.resolve_margin_mm(rc.isochromats.margin_mm, acquisition.slice_thickness_mm)
    return dataclasses.replace(rc, isochromats=dataclasses.replace(rc.isochromats, margin_mm=margin))


def _resolve_spacing(rc, iso_cfg, acquisition, verbose=True):
    """Resolve ``spacing_mm: auto`` and warn about a coherent lattice that is too coarse for the sequence.

    Returns the IsochromatsConfig to use, the auto-spacing report (or None) and the warnings (printed and written to
    ``sampling_report.json``). The warning needs the gradient moments of a Pulseq file; without them it is skipped.
    """
    parameters = iso_cfg.parameters
    voxel_mm = (acquisition.voxel_mm[0], acquisition.voxel_mm[1], acquisition.slice_thickness_mm)
    auto = parameters.get("spacing_mm") == isochromats_module.AUTO
    if rc.execution.engine == "mr0":
        from camrie_tools import mr0_engine
        parameters, report = mr0_engine.voxel_spacing(parameters, voxel_mm)
        if verbose:
            print("  MR-zero voxels: " + " x ".join(f"{d:.3g}" for d in parameters["spacing_mm"])
                  + " mm (readout, phase, slice)")
        return dataclasses.replace(iso_cfg, parameters=parameters), report, []
    if not auto and isochromats_module.lattice_spacing_mm(iso_cfg.methods, parameters, voxel_mm) is None:
        return iso_cfg, None, []
    try:
        k_extent, repetition = sequence_moments(rc.acquisition.sequence)
    except SequenceError:
        if auto:
            raise
        return iso_cfg, None, []
    parameters, report = isochromats_module.resolve_auto_spacing(parameters, k_extent, voxel_mm, repetition)
    warnings_ = isochromats_module.aliasing_warnings(iso_cfg.methods, parameters, k_extent, voxel_mm, repetition)
    if report:
        report["warnings"] = warnings_
    if verbose and report:
        print("  Auto spacing: " + " x ".join(f"{d:.3g}" for d in report["spacing_mm"]) + " mm (readout, phase, slice) from "
              "the largest gradient moments " + ", ".join(f"{k:.0f}" for k in k_extent) + " 1/m")
    for message in warnings_ if verbose else ():
        print(f"  WARNING: {message}", file=sys.stderr)
    return dataclasses.replace(iso_cfg, parameters=parameters), report, warnings_


def run_resolved(rc: ResolvedConfiguration) -> PipelineResult:
    """Run a ResolvedConfiguration (shared by the API and the CLI)."""
    seq_params = read_sequence_params(rc.acquisition.sequence)     # SequenceError names the file and the reason
    bm = rc.body_model
    body = BodyModel.from_files(bm.rho, bm.t1, bm.t2, bm.delta_w, units=bm.units, b0=rc.acquisition.b0)
    receive = ReceiveCoils.from_files(bm.b1_minus) if bm.b1_minus else None
    if receive is not None:
        print(f"  Receive coils: {len(receive)}; one k-space per coil, images combined by root sum of squares")
    acquisition = _acquisition_geometry(rc, seq_params, body)
    layout = seq_params.get("slice_layout")
    if layout and layout["problems"]:
        raise SequenceError(f"{rc.acquisition.sequence}: the sequence is inconsistent as written, so no image can be "
                            "reconstructed: " + "; ".join(layout["problems"]))
    acquisition, offsets_mm = _sequence_stack(acquisition, layout, rc.acquisition.sequence)
    factor = layout["acceleration"] if layout else 1
    bands = _bands_m(acquisition, factor)
    if factor > 1:
        print(f"  Parallel imaging: the sequence acquires every {factor}. line; the image is unfolded ideally ("
              f"{layout['calibration_profiles']} calibration readouts not used)")
    default_geometry_sources = {"matrix": "sequence", "fov_mm": "sequence", "slice_thickness_mm": "sequence"}
    resolved_details = dict(rc.resolved or {})
    rc = _resolve_margin(rc, acquisition)
    iso_cfg = rc.isochromats
    iso_cfg, auto_spacing, spacing_warnings = _resolve_spacing(rc, iso_cfg, acquisition)
    resolved_details["isochromat_spacing_auto"] = auto_spacing
    # How much memory preparing one slice needs decides how many slices are prepared at the same time.
    estimate = isochromats_module.estimate_candidates(
        acquisition, methods=iso_cfg.methods, parameters=iso_cfg.parameters,
        margin_mm=iso_cfg.margin_mm)
    slice_bytes = _slice_bytes(estimate, iso_cfg) if estimate else None
    workers = cpu_module.resolve_workers(rc.execution, acquisition.num_slices, slice_bytes=slice_bytes)
    print(f"  CPU: {workers['threads']} simulation thread(s) and {workers['prepare_workers']} preparation worker(s) "
          f"({workers['cpus_available']} core(s) available, {workers['cpu_percent']:g}% allowed)")
    if estimate:
        print(f"  Sampling: about {estimate:,} candidate isochromats per slice (up to "
              f"{slice_bytes / 1e9:.1f} GB of memory per slice while it is prepared)")
        memory = workers["memory_available_bytes"]
        if workers["prepare_workers_source"] == "memory":
            print(f"  Memory: {memory / 1e9:.1f} GB available, so {workers['prepare_workers']} slice(s) are prepared "
                  f"at a time")
        if memory and slice_bytes > 0.9 * memory:
            print(f"  WARNING: one slice may not fit in the {memory / 1e9:.1f} GB of available memory; use a larger "
                  f"spacing, fewer samples per voxel or a smaller margin", file=sys.stderr)
    sequence_resolution = resolved_details.get("sequence_resolution", {})
    geometry_sources = (
        sequence_resolution.get("acquisition_geometry_sources", default_geometry_sources)
        if isinstance(sequence_resolution, dict) else default_geometry_sources
    )
    resolved_details.update({
        "acquisition_geometry": acquisition.to_dict(),
        "acquisition_geometry_sources": geometry_sources,
        "sequence_metadata": seq_params,
        "execution_workers": workers,
    })
    rc = dataclasses.replace(rc, resolved=resolved_details)
    domain_extent = [acquisition.fov_mm[0] + 2 * iso_cfg.margin_mm[0], acquisition.fov_mm[1] + 2 * iso_cfg.margin_mm[1],
                     acquisition.slice_thickness_mm + 2 * iso_cfg.margin_mm[2]]
    isochromats_module.check_parameters_fit(iso_cfg.parameters, domain_extent)

    out = rc.output.dir
    try:
        os.makedirs(out, exist_ok=True)
        configuration.save_yaml(rc, os.path.join(out, "resolved_config.yaml"))
        with open(os.path.join(out, "sequence_report.json"), "w") as handle:
            json.dump(sequence_report(rc.acquisition.sequence), handle, indent=2)
    except OSError as exc:
        raise CamrieError(f"cannot write the run files in {out}: {exc}") from exc
    work = os.path.join(out, "_work")
    os.makedirs(work, exist_ok=True)
    n_slices = acquisition.num_slices

    sampling_by_slice = {}
    prepare_bar = progress.ProgressBar(n_slices, "Preparing slices", "slice")

    _set_slice_context({"body": body, "acquisition": acquisition, "iso_cfg": iso_cfg, "out": out, "work": work,
                        "save_isochromats": rc.output.save_isochromats, "slice_offsets_mm": offsets_mm,
                        "receive": receive,
                        "bands_m": bands})

    def collect(result):
        if result["path"] is not _OUT_OF_MEMORY:
            sampling_by_slice[result["k"]] = result["sampling"]
            if result["message"]:
                prepare_bar.say(result["message"])
            prepare_bar.update()
        return result["k"], result["path"]

    with prepare_bar:
        results = {}
        if workers["prepare_workers"] <= 1:
            for k in range(n_slices):
                results[k] = _prepare_slice(k)
                collect(results[k])
        else:
            try:
                with ProcessPoolExecutor(max_workers=workers["prepare_workers"], initializer=_set_slice_context,
                                         initargs=(dict(_SLICE_CONTEXT),)) as pool:
                    for result in pool.map(_prepare_slice, range(n_slices)):
                        results[result["k"]] = result
                        collect(result)
            except BrokenProcessPool:
                # A worker was killed (usually out of memory): the slices not finished are redone one at a time.
                for k in range(n_slices):
                    if k not in results or results[k]["path"] is _OUT_OF_MEMORY:
                        results[k] = {"k": k, "path": _OUT_OF_MEMORY, "sampling": None, "message": None}
        prepared = [(k, results[k]["path"]) for k in range(n_slices)]
        retry = [k for k, path in prepared if path is _OUT_OF_MEMORY]
        if retry:
            # Slices that did not fit next to the others are tried again one at a time.
            prepare_bar.say(f"  Not enough memory to prepare slice(s) {retry} in parallel; preparing them one at a time")
            redone = {}
            for k in retry:
                result = _prepare_slice(k)
                if result["path"] is _OUT_OF_MEMORY:
                    raise SimulationError(
                        f"not enough memory to prepare slice {k}"
                        + (f" (about {estimate:,} candidate isochromats)" if estimate else "")
                        + ": use a larger isochromat spacing, fewer samples per voxel or a smaller margin, or free memory"
                    )
                redone[k] = collect(result)
            prepared = [redone.get(k, (k, path)) if path is _OUT_OF_MEMORY else (k, path) for k, path in prepared]
    sampling_slices = [sampling_by_slice[k] for k in sorted(sampling_by_slice)]
    with open(os.path.join(out, "sampling_report.json"), "w") as handle:
        json.dump({"methods": list(iso_cfg.methods),
                   "parameters": dict(iso_cfg.parameters), "seed": iso_cfg.seed, "margin_mm": list(iso_cfg.margin_mm),
                   "spacing_auto": auto_spacing, "warnings": spacing_warnings,
                   "slices": sampling_slices, "summary": sampling_diagnostics_module.summarize(sampling_slices)},
                  handle, indent=2)
    valid = [(k, path) for k, path in prepared if path is not None]
    empty = tuple(k for k, path in prepared if path is None)
    if not valid:
        raise SimulationError("no isochromats in any slice")

    entries = [(k, band, path) for k, paths in valid for band, path in paths]
    sim_dirs = [os.path.join(work, f"sim_{k:03d}" + (f"_{band:02d}" if factor > 1 else "")) for k, band, _ in entries]
    select = bool(layout) and (len(layout["slice_offsets_mm"]) > 1 or layout["calibration_profiles"] > 0)
    batch = run_slice_batch(
        rc.acquisition.sequence, [path for *_, path in entries], sim_dirs, b0=rc.acquisition.b0,
        use_gpu=rc.execution.device == "gpu", n_threads=workers["threads"],
        parallel=rc.execution.gpu_slices if rc.execution.device == "gpu" else 1,
        expected_sha256=sequence_sha256(rc.acquisition.sequence), profiles=select,
        coil_paths=[_coil_file(work, k) for k, *_ in entries] if receive is not None else None,
        engine=rc.execution.engine, spacing_mm=iso_cfg.parameters.get("spacing_mm"))

    backend = batch.backend
    from camrie_tools import __version__

    rc = dataclasses.replace(rc, run_record={
        "camrie_version": __version__, "sequence_sha256": sequence_sha256(rc.acquisition.sequence),
        "execution_backend": backend, "empty_slices": list(empty), "slice_batch_id": batch.batch_id,
        "koma_versions": batch.report["koma_versions"],
        **({"engine": batch.report["engine"]} if "engine" in batch.report else {})})
    configuration.save_yaml(rc, os.path.join(out, "resolved_config.yaml"))
    try:
        with np.load(batch.trajectory_path, allow_pickle=False) as trajectory:
            k, t_adc = trajectory['k'], trajectory['t']
        with open(batch.events_path, encoding='utf-8') as handle:
            events = json.load(handle)
        coil_kspace = [batch.kspace] if receive is None else \
            [[entry[coil] for entry in batch.kspace] for coil in range(len(receive))]
        if select:
            collected = [_collect_profiles(data, k, t_adc, [len(p) for p in data[0]], events, offsets_mm,
                                           [index for index, *_ in entries]) for data in coil_kspace]
            coil_kspace = [item[0] for item in collected]
            _, k, t_adc, events = collected[0]
        shape = coil_kspace[0][0].shape
        k = k.reshape(shape + (3,))
    except (OSError, ValueError, KeyError) as exc:
        raise SimulationError(f"missing or inconsistent trajectory/events: {exc}") from exc
    band_signal = np.zeros((len(coil_kspace), n_slices, len(bands)) + shape, dtype=np.complex128)
    for coil, kspace in enumerate(coil_kspace):
        for (index, band, _), data in zip(entries, kspace):
            if data.shape != shape:
                raise SimulationError("slice signals have inconsistent acquisition shapes")
            band_signal[coil, index, band] = data
    if receive is None:
        band_signal = band_signal[0]
    signal = band_signal.sum(axis=-3)                      # the parts add up to the signal of the whole slice
    report = sequence_report(rc.acquisition.sequence)
    requested_os = report["encoding"]["readout_os_requested"]["value"]
    readout_report = _readout_report(k, acquisition, requested_os)
    if readout_report["effective_backend_oversampling"] is not None:
        report["encoding"]["readout_os_effective"] = {
            "value": readout_report["effective_backend_oversampling"], "source": "derived"
        }
    report["readout"] = readout_report
    raw_path = None
    if rc.output.save_raw:
        raw_path = raw_data.save(os.path.join(out, 'raw_data.npz'), signal=signal, k=k, t_adc=t_adc,
                    geometry=acquisition, events=events, encoding=report['encoding'],
                    sequence_sha256=report['sha256'], resolved=rc.to_dict(), empty_slices=empty,
                    readout=readout_report)
    final, complex_path, findings = _reconstruct_outputs(
        signal, k, events, acquisition, out, rc.reconstruction.module, rc.reconstruction.filter,
        rc.output.save_complex, rc.reconstruction.image_oversampling, rc.reconstruction.kspace_oversampling,
        band_signal=band_signal if factor > 1 else None)
    if receive is not None:
        findings["receive_coils"].update(maps=list(bm.b1_minus), maps_divided_by=receive.scale)
        with open(os.path.join(out, 'reconstruction_report.json'), 'w') as handle:
            json.dump(findings, handle, indent=2)
    report['reconstruction'] = findings
    report["readout"]["image_oversampling_choice"] = rc.reconstruction.image_oversampling
    report["readout"]["kspace_oversampling_choice"] = rc.reconstruction.kspace_oversampling
    with open(os.path.join(out, 'sequence_report.json'), 'w') as handle:
        json.dump(report, handle, indent=2)
    if not rc.output.debug:
        try:
            shutil.rmtree(work)
        except OSError as exc:
            warnings.warn(f"Outputs are complete; intermediate cleanup failed at {work}: {exc}", RuntimeWarning)
    return PipelineResult(out, final, complex_path, raw_path, rc, acquisition, backend, empty)


def root_sum_of_squares(images):
    """sqrt(sum over the coils of |image|^2): what cm2DReconRSS of cloudmr-tools computes, without noise prewhitening."""
    return np.sqrt(sum(np.abs(image) ** 2 for image in images))


def _coil_suffixes(multi_coil, number):
    return [f"_coil_{index:02d}" for index in range(number)] if multi_coil else [""]


def _reconstruct_outputs(signal, k, events, acquisition, out, module, filter, save_complex,
                         image_oversampling="remove", kspace_oversampling="retain", band_signal=None):
    """Validate and calculate every slice before writing any reconstruction output.

    ``signal`` is [slice, profile, sample], or [coil, slice, profile, sample] with receive coils. Each coil is then
    reconstructed on its own, the image is their root sum of squares (without noise: no prewhitening) and the k-space of
    coil c is written as ``kspace_coil_<c>.nii.gz``.
    """
    import SimpleITK as sitk
    if image_oversampling not in configuration.OVERSAMPLING_CHOICES:
        raise ConfigurationError(f"image_oversampling: expected one of {configuration.OVERSAMPLING_CHOICES}")
    if kspace_oversampling not in configuration.OVERSAMPLING_CHOICES:
        raise ConfigurationError(f"kspace_oversampling: expected one of {configuration.OVERSAMPLING_CHOICES}")
    rec = get_reconstructor(module)
    multi_coil = np.ndim(signal) == 4
    coil_signals = signal if multi_coil else signal[None]
    coil_bands = None if band_signal is None else band_signal if multi_coil else band_signal[None]
    signal = coil_signals[0]
    band_signal = None if coil_bands is None else coil_bands[0]
    lines = None
    if band_signal is not None:
        lines, factor = signal.shape[1], band_signal.shape[1] // 2
    elif signal.shape[1] < acquisition.matrix[0]:
        raise UnsupportedAcquisitionError(
            f"the data have {signal.shape[1]} of {acquisition.matrix[0]} lines (parallel imaging); they can only be unfolded "
            "during the simulation, not from the raw data")
    findings = rec.check_supported(events, k, acquisition.matrix, lines)
    if lines is not None:
        findings["parallel_imaging"] = {"factor": factor, "acquired_lines": lines, "lines": acquisition.matrix[0],
                                        "unfolding": "ideal: the object is simulated in bands which do not alias"}
    spacing = tuple(v * 1e-3 for v in acquisition.voxel_mm)
    acquired_data = [rec.assemble_cartesian(item, k) for item in signal]
    _raw_k, raw_kx, _raw_ky = acquired_data[0]
    readout = analyze_readout(raw_kx, acquisition.matrix[1], spacing[0])
    ny, nominal_nx = acquisition.matrix
    acquired_nx = signal.shape[-1]
    retained = image_oversampling == "retain" and readout["physical_oversampling"]
    output_nx = acquired_nx if retained else nominal_nx
    output_matrix = (ny, output_nx)

    def unfold(reconstruct_item, band_signal):
        """Sum over the bands of the object, each within the reduced field of view around it."""
        volume = []
        centers = (np.arange(ny) - (ny - 1) / 2.0) / ny       # of the lines, in units of the phase FOV
        for parts in band_signal:
            image = 0.0
            for band, item in enumerate(parts):
                if not item.any():
                    continue
                middle = (band + 0.5) / (2 * factor) - 0.5
                inside = np.abs(centers - middle) <= 0.5 / factor
                image = image + reconstruct_item(item).image * inside[:, None]
            volume.append(image if np.ndim(image) else np.zeros((ny, output_nx), dtype=np.complex128))
        return volume

    def coil_volume(signal, band_signal):
        """(complex images of every slice, removal status of the readout oversampling) of one coil."""
        if image_oversampling == "remove":
            def one(item):
                return rec.reconstruct_without_readout_oversampling(item, k, output_matrix, spacing, filter, lines)
        else:
            def one(item):
                return rec.reconstruct(item, k, output_matrix, spacing, filter, lines), None
        results = [one(item) for item in signal]
        if any(status != results[0][1] for _, status in results[1:]):
            raise SimulationError("readout oversampling removal status differs between slices")
        images = [result.image for result, _ in results] if band_signal is None \
            else unfold(lambda item: one(item)[0], band_signal)
        return np.stack(images).astype(np.complex64), results[0][1]

    coil_volumes = []
    for index, data in enumerate(coil_signals):
        images, image_removal = coil_volume(data, None if coil_bands is None else coil_bands[index])
        coil_volumes.append(images)
    volume = root_sum_of_squares(coil_volumes) if multi_coil else coil_volumes[0]
    if multi_coil:
        findings["receive_coils"] = {"number": len(coil_volumes), "combination": "root sum of squares, without noise"}
    output_geometry = geometry_module.resized_readout_geometry(acquisition, output_nx)
    findings["readout"] = readout
    findings["image_oversampling"] = {
        "requested": image_oversampling, "applied": bool(retained),
        "output_matrix_Ny_Nx": list(output_matrix),
        "output_fov_readout_phase_mm": list(output_geometry.fov_mm),
        "note": (
            "Measured readout oversampling retained at nominal voxel spacing using the native trajectory."
            if retained else
            image_removal["image_note"]
            if image_removal is not None else
            "Nominal image extent requested; acquired samples were reconstructed on the nominal grid."
            if readout["physical_oversampling"] else
            "Nominal image geometry used; no physically consistent readout oversampling was established."
        ),
    }
    if image_removal is not None:
        findings["image_oversampling"]["removal"] = image_removal
    os.makedirs(out, exist_ok=True)
    final = geometry_module.write_nifti(np.abs(volume), output_geometry, os.path.join(out, 'reconstruction.nii.gz'))
    complex_path = None
    if save_complex:                                        # a root sum of squares has no phase: one file for each coil
        for suffix, images in zip(_coil_suffixes(multi_coil, len(coil_volumes)), coil_volumes):
            written = geometry_module.write_nifti(images, output_geometry,
                                                  os.path.join(out, f'reconstruction_complex{suffix}.nii.gz'))
            complex_path = complex_path or written
    # Frequency-space output has index coordinates; never attach the patient-space image affine.
    acquired_axes = {'units': '1/m', 'representation': 'acquired', 'order': 'slice,ascending_ky,ascending_kx',
                     'kx': acquired_data[0][1].tolist(), 'ky': acquired_data[0][2].tolist()}
    with open(os.path.join(out, 'kspace_acquired_axes.json'), 'w') as handle:
        json.dump(acquired_axes, handle)
    for suffix, coil_signal in zip(_coil_suffixes(multi_coil, len(coil_signals)), coil_signals):
        def write_kspace(name, data):
            sitk.WriteImage(sitk.GetImageFromArray(data), os.path.join(out, f'{name}{suffix}.nii.gz'))

        acquired_data = [rec.assemble_cartesian(item, k) for item in coil_signal]
        acquired_kspace = np.stack([data[0] for data in acquired_data]).astype(np.complex64)
        write_kspace('kspace_acquired', acquired_kspace)
        if kspace_oversampling == "remove":
            processed = [remove_readout_oversampling(data[0], data[1], nominal_nx, spacing[0])
                         for data in acquired_data]
            selected_kspace = np.stack([item[0] for item in processed]).astype(np.complex64)
            selected_kx = processed[0][1]
            kspace_status = processed[0][2]
            representation = "derived" if kspace_status["processed"] else "acquired"
            if any(item[2] != kspace_status for item in processed[1:]):
                raise SimulationError("readout oversampling status differs between slices")
        else:
            selected_kspace = acquired_kspace
            selected_kx = acquired_data[0][1]
            representation = "acquired"
            kspace_status = {
                "state": readout["state"], "requested": "retain", "processed": False,
                "acquired_samples": int(acquired_nx), "output_samples": int(acquired_nx),
                "effective_oversampling": readout["effective_oversampling"],
            }
        if representation == "derived":
            write_kspace('kspace_processed', selected_kspace)
        write_kspace('kspace', selected_kspace)
    selected_axes = {'units': '1/m', 'representation': representation,
                     'order': 'slice,ascending_ky,ascending_kx', 'kx': selected_kx.tolist(),
                     'ky': acquired_data[0][2].tolist(), 'oversampling': kspace_status}
    with open(os.path.join(out, 'kspace_axes.json'), 'w') as handle:
        json.dump(selected_axes, handle)
    findings["kspace_oversampling"] = kspace_status
    for index, image in enumerate(volume):
        _preview(os.path.join(out, f'recon_{index:03d}.png'), np.abs(image))
    with open(os.path.join(out, 'series_spec.json'), 'w') as handle:
        json.dump(geometry_module.series_spec_dict(output_geometry), handle, indent=2)
    with open(os.path.join(out, 'acquisition_geometry.json'), 'w') as handle:
        json.dump(acquisition.to_dict(), handle, indent=2)
    with open(os.path.join(out, 'reconstruction_geometry.json'), 'w') as handle:
        json.dump(output_geometry.to_dict(), handle, indent=2)
    with open(os.path.join(out, 'reconstruction_report.json'), 'w') as handle:
        json.dump(findings, handle, indent=2)
    return final, complex_path, findings


def reconstruct_raw(raw, output_dir, *, reconstruction=None, filter=None, save_complex=None,
                    image_oversampling=None, kspace_oversampling=None):
    """Reconstruct without Julia; omitted options inherit the archived run settings."""
    arrays, metadata, acquisition = raw_data.load(raw)
    saved = metadata['resolved_configuration']
    reconstruction = saved.get('reconstruction', {}).get('module', 'cartesian2d') if reconstruction is None else reconstruction
    filter = saved.get('reconstruction', {}).get('filter', 'hamming') if filter is None else filter
    save_complex = saved.get('output', {}).get('save_complex', False) if save_complex is None else save_complex
    image_oversampling = saved.get('reconstruction', {}).get('image_oversampling', 'remove') \
        if image_oversampling is None else image_oversampling
    kspace_oversampling = saved.get('reconstruction', {}).get('kspace_oversampling', 'retain') \
        if kspace_oversampling is None else kspace_oversampling
    if filter not in ('none', 'hamming'):
        raise ConfigurationError(f"filter: {filter!r}; accepted values are hamming and none")
    final, complex_path, _ = _reconstruct_outputs(arrays['signal'], arrays['k'], metadata['events'], acquisition,
                                                 output_dir, reconstruction, filter, save_complex,
                                                 image_oversampling, kspace_oversampling)
    return PipelineResult(str(output_dir), final, complex_path, os.fspath(raw), metadata['resolved_configuration'],
                          acquisition, 'raw', tuple(metadata['empty_slices']))
