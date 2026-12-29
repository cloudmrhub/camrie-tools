"""Sequential execution and portable reports for playground batch experiments.

A batch is one shared configuration plus runs that each override part of it: the isochromat sampling, the
sequence, or the whole body model (``batch_type`` says which one varies: sampling, sequences or body_models).
"""

from __future__ import annotations

import base64
import contextlib
import copy
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

from camrie_tools import configuration, pipeline, progress, simulation
from camrie_tools.errors import CamrieError, ConfigurationError

SPEC_FORMAT = "camrie-playground-experiment"
REPORT_FORMAT = "camrie-playground-results"
FORMAT_VERSION = 1
BATCH_TYPES = ("sampling", "sequences", "body_models")
RUN_KEYS = {"name", "isochromats", "acquisition", "body_model"}
REPORT_NAME = "experiment_results.json"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timing(started: float, done: int, total: int) -> str:
    """`` (batch 12:05 elapsed, about 24:10 left)`` from the runs finished so far."""
    elapsed = time.monotonic() - started
    remaining = elapsed / done * (total - done) if done else None
    left = f", about {progress.format_duration(remaining)} left" if done < total else ""
    return f" (batch {progress.format_duration(elapsed)} elapsed{left})"


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    # On Windows a virus scanner or indexer can hold the new file for a moment, which makes the replace fail with
    # PermissionError; a short retry is enough.
    for attempt in range(40):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05 * (attempt + 1))


def _load_spec(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8-sig") as handle:      # utf-8-sig: Windows editors may write a BOM
            spec = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"experiment config {path}: cannot read JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise ConfigurationError("experiment config: expected a JSON object")
    if (spec.get("format") != SPEC_FORMAT or type(spec.get("version")) is not int
            or spec["version"] != FORMAT_VERSION):
        raise ConfigurationError(
            f"experiment config: expected format {SPEC_FORMAT!r}, version {FORMAT_VERSION}"
        )
    unknown = sorted(set(spec) - {"format", "version", "output_dir", "shared_config", "runs", "batch_type"})
    if unknown:
        raise ConfigurationError(f"experiment config: unknown key(s): {', '.join(unknown)}")
    if spec.get("batch_type") is not None and spec["batch_type"] not in BATCH_TYPES:
        raise ConfigurationError(f"experiment config: batch_type must be one of {', '.join(BATCH_TYPES)}")
    if not isinstance(spec.get("shared_config"), dict):
        raise ConfigurationError("experiment config: shared_config must be an object")
    if not isinstance(spec.get("output_dir"), str) or not spec["output_dir"].strip():
        raise ConfigurationError("experiment config: output_dir must be a non-empty path")
    runs = spec.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ConfigurationError("experiment config: runs must be a non-empty array")

    names = set()
    for index, run in enumerate(runs, 1):
        label = f"experiment config runs[{index - 1}]"
        if not isinstance(run, dict):
            raise ConfigurationError(f"{label}: expected an object")
        unknown = sorted(set(run) - RUN_KEYS)
        if unknown:
            raise ConfigurationError(f"{label}: unknown key(s): {', '.join(unknown)}")
        name = run.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError(f"{label}.name: expected a non-empty string")
        if name.casefold() in names:
            raise ConfigurationError(f"{label}.name: duplicate run name {name!r}")
        names.add(name.casefold())
        if not set(run) - {"name"}:
            raise ConfigurationError(f"{label}: give at least one of isochromats, acquisition, body_model")
        if "isochromats" in run:
            iso = run["isochromats"]
            if not isinstance(iso, dict):
                raise ConfigurationError(f"{label}.isochromats: expected an object")
            invalid_iso = sorted(set(iso) - {"reference", "methods", "parameters", "margin_mm", "seed"})
            if invalid_iso:
                raise ConfigurationError(
                    f"{label}.isochromats: unsupported key(s): {', '.join(invalid_iso)}"
                )
        if "acquisition" in run:
            acquisition = run["acquisition"]
            if (not isinstance(acquisition, dict) or set(acquisition) != {"sequence"}
                    or not isinstance(acquisition["sequence"], str) or not acquisition["sequence"].strip()):
                raise ConfigurationError(f"{label}.acquisition: expected an object with a sequence path")
        if "body_model" in run:
            body = run["body_model"]
            if not isinstance(body, dict):
                raise ConfigurationError(f"{label}.body_model: expected an object")
            invalid_body = sorted(set(body) - {"rho", "t1", "t2", "delta_w", "units"})
            missing = [key for key in ("rho", "t1", "t2") if not isinstance(body.get(key), str) or not body[key].strip()]
            if invalid_body or missing:
                raise ConfigurationError(
                    f"{label}.body_model: " + "; ".join(filter(None, [
                        f"unsupported key(s): {', '.join(invalid_body)}" if invalid_body else "",
                        f"needs rho, t1 and t2 paths (missing {', '.join(missing)})" if missing else ""])))
    return spec


def _run_directory_name(index: int, name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip(".-_")[:60]
    return f"run-{index:03d}-{slug or 'sampling'}"


def _resolved_config(result: Any, fallback: Mapping[str, Any]) -> Mapping[str, Any]:
    resolved = getattr(result, "resolved", None)
    if hasattr(resolved, "to_dict"):
        return resolved.to_dict()
    if isinstance(resolved, Mapping):
        return resolved
    return fallback


def _preview_data_uri(output_dir: Path, slice_index: int):
    preview = output_dir / f"recon_{slice_index:03d}.png"
    if not preview.is_file():
        return None, f"preview not found: {preview}"
    encoded = base64.b64encode(preview.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}", None


def _completed_runs(output_root: Path) -> Dict[str, Any]:
    """The completed runs of an earlier report in ``output_root``, by name (those whose output still exists)."""
    report_file = output_root / REPORT_NAME
    try:
        with report_file.open(encoding="utf-8") as handle:
            old = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"cannot resume: no readable {REPORT_NAME} in {output_root} ({exc})") from exc
    return {run["name"]: run for run in old.get("runs", [])
            if run.get("status") == "completed" and Path(run.get("output_dir", "")).is_dir()}


def run_experiment(config_path: str, resume: bool = False) -> Dict[str, Any]:
    """Run each variant serially and update a portable JSON report after every run.

    With ``resume`` an existing output directory is continued: runs already completed (same name) are kept."""
    spec = _load_spec(config_path)
    output_root = Path(spec["output_dir"]).expanduser()
    shared = copy.deepcopy(spec["shared_config"])
    prepared = []

    for index, run in enumerate(spec["runs"], 1):
        raw = copy.deepcopy(shared)
        if "isochromats" in run:
            raw.setdefault("isochromats", {}).update(run["isochromats"])
        if "acquisition" in run:
            raw.setdefault("acquisition", {}).update(run["acquisition"])
        if "body_model" in run:
            raw["body_model"] = copy.deepcopy(run["body_model"])     # a body model is replaced as a whole
        raw.setdefault("output", {})["dir"] = str(output_root / _run_directory_name(index, run["name"]))
        try:
            resolved = configuration.resolve(raw, "yaml")
        except CamrieError as exc:
            raise ConfigurationError(f"experiment run {run['name']!r}: {exc}") from exc
        prepared.append((run["name"].strip(), raw, resolved))

    previous: Dict[str, Any] = {}
    if output_root.exists():
        if not resume:
            raise ConfigurationError(
                f"experiment output directory already exists: {output_root}; choose a new directory "
                f"or add --resume to keep its completed runs and run the others"
            )
        previous = _completed_runs(output_root)
    else:
        try:
            output_root.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise ConfigurationError(f"cannot create experiment output directory {output_root}: {exc}") from exc

    report_path = output_root / REPORT_NAME
    report: Dict[str, Any] = {
        "format": REPORT_FORMAT,
        "version": FORMAT_VERSION,
        "batch_type": spec.get("batch_type") or "sampling",
        "status": "running",
        "started_at": _timestamp(),
        "updated_at": _timestamp(),
        "output_dir": str(output_root.resolve()),
        "shared_config": shared,
        "runs": [],
    }
    _write_report(report_path, report)
    failed = 0
    current_run = None
    all_runs_finished = False
    session = contextlib.ExitStack()      # one Julia process (one compilation) for every run of the batch
    if prepared:
        device = getattr(getattr(prepared[0][2], "execution", None), "device", "cpu")
        session.enter_context(simulation.julia_session(use_gpu=device == "gpu"))

    try:
        batch_started = time.monotonic()
        for index, (name, raw, resolved) in enumerate(prepared, 1):
            if name in previous:
                report["runs"].append(previous[name])
                print(f"[{index}/{len(prepared)}] Skipping {name} (already completed)", flush=True)
                continue
            if resume and Path(resolved.output.dir).exists():
                shutil.rmtree(resolved.output.dir, ignore_errors=True)    # leftovers of a failed or interrupted run
            current_run = {
                "name": name,
                "status": "running",
                "config": resolved.to_dict(),
                "output_dir": resolved.output.dir,
                "started_at": _timestamp(),
            }
            report["runs"].append(current_run)
            report["updated_at"] = _timestamp()
            _write_report(report_path, report)
            print(f"[{index}/{len(prepared)}] Starting {name}", flush=True)
            started = time.monotonic()
            try:
                result = pipeline.run_resolved(resolved)
            except (CamrieError, OSError, ValueError) as exc:
                current_run.update(
                    status="failed",
                    error=str(exc),
                    duration_seconds=round(time.monotonic() - started, 3),
                    finished_at=_timestamp(),
                )
                failed += 1
                print(f"[{index}/{len(prepared)}] Failed {name}: {exc}{_timing(batch_started, index, len(prepared))}",
                      file=sys.stderr, flush=True)
            else:
                run_output = Path(result.output_dir)
                config = _resolved_config(result, resolved.to_dict())
                slices = config.get("prescription", {}).get("num_slices", 1)
                preview_uri, preview_error = _preview_data_uri(run_output, int(slices) // 2)
                current_run.update(
                    status="completed",
                    config=config,
                    output_dir=str(run_output),
                    reconstruction_path=str(result.reconstruction_path),
                    preview_slice_index=int(slices) // 2,
                    preview_data_uri=preview_uri,
                    duration_seconds=round(time.monotonic() - started, 3),
                    finished_at=_timestamp(),
                )
                if preview_error:
                    current_run["preview_error"] = preview_error
                sampling_report = run_output / "sampling_report.json"
                if sampling_report.is_file():
                    with sampling_report.open(encoding="utf-8") as handle:
                        current_run["sampling_summary"] = json.load(handle).get("summary")
                print(f"[{index}/{len(prepared)}] Completed {name}{_timing(batch_started, index, len(prepared))}",
                      flush=True)
            report["updated_at"] = _timestamp()
            _write_report(report_path, report)
            current_run = None
        all_runs_finished = True
    finally:
        session.close()
        if current_run is not None:
            current_run.update(
                status="interrupted",
                error="run did not finish; see the terminal output",
                finished_at=_timestamp(),
            )
        report["status"] = "interrupted" if not all_runs_finished else (
            "completed_with_errors" if failed else "completed"
        )
        report["finished_at"] = _timestamp()
        report["updated_at"] = report["finished_at"]
        _write_report(report_path, report)

    print(f"Experiment report: {report_path} ({report['status']})", flush=True)
    return {"report_path": str(report_path), "status": report["status"], "failed_runs": failed}
