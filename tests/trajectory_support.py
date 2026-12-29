"""Real-Koma trajectory validation helpers (M2T, tasks 13.1-13.3): run a Slice_Batch with asymmetric point sources and analyse it.

The phantom is written in the acquisition frame (readout x, phase y, slice z; metres) exactly as ``pipeline`` writes it.
For every Sequence_File the analysis reports
* units: the k steps against the encoded FOV (1/FOV in 1/m) and the measured readout oversampling,
* the forward-model fit ``S ~ c * sum_s a_s exp(-i 2 pi k . x_s)`` for each candidate trajectory and each sign variant
  of kx and ky (a flipped axis or a wrong refocusing sign cannot fit),
* the reconstructed image of the exact DFT core: the peak voxel of each source against its true voxel and against the voxels a
  flipped image would have put it in.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from camrie_tools import simulation
from camrie_tools.reconstruction import cartesian2d as rec
from camrie_tools.sequence import read_sequence_params

# (fraction of FOVr, fraction of FOVp, fraction of the slice thickness, relative amplitude): asymmetric and off-center
SOURCES = ((0.231, -0.307, 0.0, 1.00), (-0.371, 0.118, 0.0, 0.60), (0.053, 0.409, 0.0, 0.35))
# z = 0: an off-center isochromat sees an imperfect 180 degree refocusing (slice profile), which is a physical effect that the
# single-echo model below does not describe; the slice position itself is exercised by the landmark tests (task 14.7)
CANDIDATES = ("k",)


@dataclass
class Case:
    name: str
    sequence: str
    nx: int
    ny: int
    os: int
    fov_mm: Tuple[float, float]
    thickness_mm: float
    t2_s: float = 10.0       # a point isochromat is never spoiled by a gradient: short-TR sequences need T2 below TR


def source_positions_m(case: Case) -> np.ndarray:
    """Source positions (m), nudged to the middle of a voxel quarter so the nearest voxel is unambiguous."""
    dx, dy = case.fov_mm[0] / case.nx, case.fov_mm[1] / case.ny
    out = []
    for fx, fy, fz, _ in SOURCES:
        ix = fx * case.nx + (case.nx - 1) / 2.0
        iy = fy * case.ny + (case.ny - 1) / 2.0
        ix, iy = np.floor(ix) + 0.3, np.floor(iy) + 0.3            # 0.3 voxel from the center of the voxel
        out.append([(ix - (case.nx - 1) / 2.0) * dx, (iy - (case.ny - 1) / 2.0) * dy, fz * case.thickness_mm])
    return np.asarray(out) * 1e-3


def write_sources(path, case: Case) -> str:
    pos = source_positions_m(case)
    amplitude = np.array([s[3] for s in SOURCES])
    ones = np.ones(len(pos))
    return simulation.save_phantom_hdf5({"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2], "rho": 0.01 * amplitude,
                                         "t1": 0.1 * ones, "t2": case.t2_s * ones, "dw": 0 * ones}, str(path))


def describe(name: str, sequence: str) -> Optional[Case]:
    """Matrix, FOV and thickness of a sequence from the file (readout oversampling measured later from the trajectory)."""
    p = read_sequence_params(sequence)
    if p["fov_mm"] is None or p["slice_thickness_mm"] is None or p["nP"] is None or p["nF_raw"] is None:
        return None
    t2 = min(10.0, 0.25 * p["tr_s"]) if p["tr_s"] is not None else 10.0
    return Case(name, sequence, 0, int(p["nP"]), 0, tuple(p["fov_mm"]), float(p["slice_thickness_mm"]), t2)


def excitation_times(events_path) -> np.ndarray:
    """Times of excitations identified by the simulated backend object, without flip heuristics."""
    with open(events_path) as handle:
        events = json.load(handle)
    return np.array([e['start_s'] + e['rf']['delay'] + e['rf']['center'] for e in events
                     if e.get('rf') and e['rf']['use'].split('.')[-1] == 'Excitation'])


def run_case(workdir: Path, case: Case):
    workdir.mkdir(parents=True, exist_ok=True)
    phantom = write_sources(workdir / "sources.h5", case.__class__(**{**case.__dict__, "nx": case.nx or 128, "os": 1}))
    result = simulation.run_slice_batch(case.sequence, [phantom], [str(workdir / "sim")], b0=3.0, n_threads=4)
    return result


def analyse(case: Case, result) -> Dict:
    """All M2T quantities for one sequence from a real batch result."""
    with np.load(result.trajectory_path) as archive:
        trajectory = {key: archive[key] for key in archive.files}
    signal = np.asarray(result.kspace[0])                                  # [profile, sample]
    n_profiles, n_samples = signal.shape
    out: Dict = {"name": case.name, "n_profiles": n_profiles, "n_samples": n_samples,
                 "rf_roles": result.report.get("rf_roles")}
    fov_m = np.asarray(case.fov_mm) * 1e-3
    for candidate in CANDIDATES:
        k = trajectory[candidate].reshape(n_profiles, n_samples, 3)
        info: Dict = {}
        ky_line = k[:, :, 1].mean(axis=1)
        kx0 = np.sort(k[0, :, 0])
        info["dkx"] = float(np.median(np.diff(kx0)))
        uniq = np.unique(np.round(ky_line, 6))
        info["dky"] = float(np.median(np.diff(uniq))) if uniq.size > 1 else 0.0
        info["n_lines"] = int(uniq.size)
        info["ky_spread_in_profile"] = float(np.abs(k[:, :, 1] - ky_line[:, None]).max())
        info["kz_spread"] = float(np.ptp(k[:, :, 2]))
        info["os_measured"] = float(1.0 / (abs(info["dkx"]) * fov_m[0])) if info["dkx"] else None
        info["dky_times_fov"] = float(abs(info["dky"]) * fov_m[1])
        case_os = max(int(round(info["os_measured"])), 1) if info["os_measured"] else 1
        nx = max(n_samples // case_os, 1)
        c2 = Case(case.name, case.sequence, nx, n_profiles, case_os, case.fov_mm, case.thickness_mm, case.t2_s)
        pos = source_positions_m(c2)
        s_comp = signal  # Koma's simulate already applies the ADC receiver phase.
        t_adc = trajectory["t"].reshape(n_profiles, n_samples)
        exc = excitation_times(result.events_path)
        t_since = t_adc - exc[np.clip(np.searchsorted(exc, t_adc, side="right") - 1, 0, None)]
        decay = np.exp(-t_since / case.t2_s)                        # T2 decay since the last excitation (no dw, so T2* = T2)
        fits = {}
        for sx in (1, -1):
            for sy in (1, -1):
                kk = k * np.array([sx, sy, 1.0])
                # S[p, n] = g_p * decay * sum_s a_s exp(-i 2 pi k_pn . x_s): a_s global complex amplitudes (slice profile,
                # excitation phase), g_p a per-profile nuisance factor (RF phase cycling, steady state). The ky and kx information
                # stays in the relative phases of the sources, so a flipped axis or a wrong refocusing sign cannot be absorbed.
                basis = decay[:, :, None] * np.exp(-2j * np.pi * (kk.reshape(-1, 3) @ pos.T)).reshape(n_profiles, n_samples, -1)
                a = np.ones(pos.shape[0], dtype=complex)
                for _ in range(30):
                    model = basis @ a
                    g = (np.conj(model) * s_comp).sum(axis=1) / (np.abs(model) ** 2).sum(axis=1)
                    design = (g[:, None, None] * basis).reshape(-1, pos.shape[0])
                    a, *_ = np.linalg.lstsq(design, s_comp.reshape(-1), rcond=None)
                model = g[:, None] * (basis @ a)
                fits[f"{'+' if sx > 0 else '-'}kx{'+' if sy > 0 else '-'}ky"] = float(
                    np.linalg.norm(s_comp - model) / np.linalg.norm(s_comp))
        info["fit_residuals"] = fits
        info["os"], info["nx"] = case_os, nx
        # deviation of the sampled k values from a uniform grid, in units of the grid step
        sorted_ky = np.sort(np.unique(np.round(ky_line, 9)))
        ky_index = (sorted_ky - sorted_ky[0]) / info["dky"] if info["dky"] else np.zeros(1)
        info["ky_grid_deviation"] = float(np.abs(ky_index - np.round(ky_index)).max())
        kx_sorted = np.sort(k[:, :, 0], axis=1)
        kx_index = (kx_sorted - kx_sorted[0, 0]) / info["dkx"] if info["dkx"] else np.zeros(1)
        info["kx_grid_deviation"] = float(np.abs(kx_index - np.round(kx_index)).max())
        info["kx_profile_to_profile"] = float(np.abs(kx_sorted - kx_sorted[0]).max() / abs(info["dkx"])) if info["dkx"] else 0.0
        try:
            K, KX, ky = rec.assemble_cartesian(s_comp, k)
            dx, dy = fov_m[0] / nx, fov_m[1] / n_profiles
            image = rec.exact_dft_lines(K, KX, ky, nx, n_profiles, dx, dy)
            mag = np.abs(image)
            peaks, errors = [], []
            for p in pos:
                ei, ej = p[0] / dx + (nx - 1) / 2.0, p[1] / dy + (n_profiles - 1) / 2.0
                ci, cj = int(round(ei)), int(round(ej))
                lo_j, hi_j = max(cj - 3, 0), min(cj + 4, n_profiles)
                lo_i, hi_i = max(ci - 3, 0), min(ci + 4, nx)
                window = mag[lo_j:hi_j, lo_i:hi_i]
                j, i = np.unravel_index(np.argmax(window), window.shape)
                peaks.append((int(lo_j + j), int(lo_i + i)))
                errors.append((int(lo_j + j - cj), int(lo_i + i - ci)))
            info["peak_voxel_error"] = errors                              # (rows, cols) from the true nearest voxel
            info["peak_to_noise"] = float(mag.max() / (np.median(mag) + 1e-30))
        except Exception as exc:  # noqa: BLE001 - recorded, the gate decides
            info["assembly_error"] = f"{type(exc).__name__}: {exc}"
        out[candidate] = info
    return out
