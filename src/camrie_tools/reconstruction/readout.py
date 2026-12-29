"""Independent readout-oversampling analysis and output-data processing."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

_RESOLUTION_TOLERANCE = 1e-3


def analyze_readout(kx, nominal_nx: int, nominal_dx_m: float, tolerance: float = 1e-5) -> Dict[str, object]:
    """Measure readout FOV from actual k coordinates and classify genuine oversampling."""
    coordinates = np.asarray(kx, dtype=np.float64)
    if coordinates.ndim != 2 or not coordinates.size or not np.isfinite(coordinates).all():
        raise ValueError(f"kx must be a finite [profile, sample] array, got {coordinates.shape}")
    if isinstance(nominal_nx, bool) or nominal_nx < 1 or not np.isfinite(nominal_dx_m) or nominal_dx_m <= 0:
        raise ValueError("nominal readout matrix and voxel spacing must be positive")

    sample_count = coordinates.shape[1]
    sample_ratio = sample_count / float(nominal_nx)
    if sample_count < 2:
        return {"state": "unknown", "uniform": False, "sample_count_ratio": sample_ratio,
                "effective_oversampling": None, "effective_fov_m": None, "physical_oversampling": False}
    steps = np.diff(coordinates, axis=1)
    if np.any(steps <= 0):
        return {"state": "nonuniform", "uniform": False, "sample_count_ratio": sample_ratio,
                "effective_oversampling": None, "effective_fov_m": None, "physical_oversampling": False}

    dk = float(np.median(steps))
    deviation = float(np.max(np.abs(steps / dk - 1.0)))
    effective_fov = 1.0 / dk
    ratio = effective_fov / (nominal_nx * nominal_dx_m)
    measured_dx = 1.0 / (dk * sample_count)
    resolution_deviation = abs(measured_dx / nominal_dx_m - 1.0)
    physical_oversampling = (
        sample_ratio > 1.0 + tolerance and ratio > 1.0 + tolerance
        and resolution_deviation <= _RESOLUTION_TOLERANCE
    )
    uniform = deviation <= tolerance
    resolution_matches = resolution_deviation <= tolerance
    if not uniform:
        state = "nonuniform"
    elif ratio <= 1.0 + tolerance:
        state = "none"
    elif resolution_matches and abs(ratio / sample_ratio - 1.0) <= tolerance:
        state = "uniform_oversampling"
    else:
        state = "inconsistent"
    return {
        "state": state,
        "uniform": uniform,
        "sample_count_ratio": sample_ratio,
        "effective_oversampling": ratio,
        "effective_fov_m": effective_fov,
        "readout_voxel_spacing_m": measured_dx,
        "physical_oversampling": physical_oversampling,
        "readout_resolution_relative_deviation": resolution_deviation,
        "maximum_k_step_relative_deviation": deviation,
    }


def remove_readout_oversampling(kspace, kx, nominal_nx: int, nominal_dx_m: float,
                                tolerance: float = 1e-5) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Spatially crop a uniform oversampled readout and Fourier-transform onto the nominal k grid.

    The operation evaluates both transforms using measured/native coordinates. It does
    not truncate high-frequency samples or invent ADC measurements. Data that do not
    establish uniform oversampling are returned unchanged with an explicit status.
    """
    signal = np.asarray(kspace, dtype=np.complex128)
    coordinates = np.asarray(kx, dtype=np.float64)
    if signal.ndim != 2 or signal.shape != coordinates.shape:
        raise ValueError(f"k-space {signal.shape} does not match readout coordinates {coordinates.shape}")
    measurement = analyze_readout(coordinates, nominal_nx, nominal_dx_m, tolerance)
    status: Dict[str, object] = {
        "state": measurement["state"], "requested": "remove", "processed": False,
        "supported": measurement["state"] in ("none", "uniform_oversampling"),
        "acquired_samples": int(signal.shape[1]), "output_samples": int(signal.shape[1]),
        "effective_oversampling": measurement["effective_oversampling"],
    }
    if measurement["state"] != "uniform_oversampling":
        status["note"] = (
            "No readout oversampling was measured; acquired k-space is unchanged."
            if measurement["state"] == "none" else
            "Requested k-space oversampling removal is unsupported for this trajectory; native acquired k-space is retained."
        )
        return signal.copy(), coordinates.copy(), status

    n_profiles, n_samples = signal.shape
    x = (np.arange(nominal_nx, dtype=np.float64) - (nominal_nx - 1) / 2.0) * nominal_dx_m
    output = np.empty((n_profiles, nominal_nx), dtype=np.complex128)
    output_kx = np.empty((n_profiles, nominal_nx), dtype=np.float64)
    nominal_fov_m = nominal_nx * nominal_dx_m
    for profile in range(n_profiles):
        image = np.exp(2j * np.pi * np.outer(x, coordinates[profile])) @ signal[profile] / n_samples
        center = coordinates[profile, n_samples // 2]
        output_kx[profile] = center + (np.arange(nominal_nx) - nominal_nx // 2) / nominal_fov_m
        output[profile] = np.exp(-2j * np.pi * np.outer(output_kx[profile], x)) @ image
    status.update(processed=True, supported=True, output_samples=int(nominal_nx),
                  note="Uniform readout cropped in spatial domain and transformed to the nominal k grid.")
    return output, output_kx, status
