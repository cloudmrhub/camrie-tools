"""Cartesian 2D reconstruction (v2).

The image is the exact discrete Fourier sum of the acquired complex signal at the actual k of every sample, evaluated at the
prescribed voxel centers. Nothing is snapped to a grid, sorted by a heuristic, flipped, normalised or density-compensated:
polarity, line order and oversampling follow from the trajectory the backend reports. An acquisition this module cannot
reconstruct correctly is rejected with ``UnsupportedAcquisitionError`` naming the reason; it is never repaired.

Module interface (a Reconstructor, selected by name in ``reconstruction.get_reconstructor``):
``check_supported(events, k, matrix) -> findings`` and ``reconstruct(signal, k, matrix, spacing_m, filter) -> ReconResult``.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Tuple

import numpy as np

from camrie_tools.errors import ReconstructionError, UnsupportedAcquisitionError
from camrie_tools.reconstruction.readout import remove_readout_oversampling

NAME = "cartesian2d"
TRAJECTORY_SOURCE = "k"
K_NOISE = 1e-6
# ky (within a profile) and kz are constant by definition of a Cartesian 2D acquisition. They may differ only by floating-point
# noise of the backend, which is a fraction K_NOISE of the ky step (measured on the validated sequences: <= 1e-8 of the step).
# Nonuniform sampling retains its point-spread effects in the Fourier adjoint.
KZ_TOLERANCE = 0.05
# kz: the slice gradients of a 2D sequence are balanced up to the raster of their samples. The rest is far below one line
# (through-slice encoding steps by at least 1/(slab thickness)) and only adds a constant phase across the slice.
# A density threshold cannot guarantee relative image error for arbitrary complex signals.


class ReconResult(NamedTuple):
    image: np.ndarray          # complex128 [Ny, Nx] at the prescribed voxel centers
    kspace: np.ndarray         # complex128 [Ny, N_samples] sorted: ascending ky, ascending kx, as acquired (no window)
    kx: np.ndarray             # [Ny, N_samples] actual kx of every sorted sample (1/m)
    ky: np.ndarray             # [Ny] actual ky of every line (1/m)


def voxel_centers(n: int, spacing_m: float) -> np.ndarray:
    """``(i - (n-1)/2) * spacing`` (m): the voxel centers relative to the slice center, an integer index being a center."""
    return (np.arange(int(n), dtype=np.float64) - (int(n) - 1) / 2.0) * float(spacing_m)


def exact_dft_lines(K, KX, ky, nx: int, ny: int, dx_m: float, dy_m: float) -> np.ndarray:
    """Image at the prescribed voxel centers from the signal at the actual k of every sample (complex, no windowing).

    ``K[line, sample]`` was acquired at ``(KX[line, sample], ky[line])`` (1/m; ``KX`` may differ from line to line). Koma's
    forward model is ``S(k) = sum_x rho(x) exp(-i 2 pi k.x)``; this evaluates
    ``I[q, n] = 1/(N_lines N_samples) sum_{l,m} K[l, m] exp(+i 2 pi (KX[l, m] x_n + ky_l y_q))`` at ``x_n, y_q`` the voxel
    centers. This is an inverse only on an orthogonal Fourier grid; otherwise it is the normalized adjoint. Evaluating
    only the Nx prescribed centers of an oversampled readout is the oversampling crop. Returns ``I[Ny, Nx]``.
    """
    K = np.asarray(K, dtype=np.complex128)
    KX, ky = np.asarray(KX, dtype=np.float64), np.asarray(ky, dtype=np.float64)
    if K.ndim != 2 or K.shape != KX.shape or ky.ndim != 1 or K.shape[0] != ky.size or not K.size:
        raise ReconstructionError(f"k-space shape {K.shape} does not match KX {KX.shape} and ky ({ky.size})")
    _validate_grid((ny, nx), (dx_m, dy_m))
    if not all(np.isfinite(a).all() for a in (K, KX, ky)):
        raise ReconstructionError("signal and trajectory must contain only finite values")
    x = voxel_centers(nx, dx_m)
    rows = np.empty((ky.size, nx), dtype=np.complex128)                      # sum over the samples of each line
    for line in range(ky.size):
        rows[line] = np.exp(2j * np.pi * np.outer(x, KX[line])) @ K[line]
    e_y = np.exp(2j * np.pi * np.outer(voxel_centers(ny, dy_m), ky))        # [Ny, N_lines]
    return (e_y @ rows) / K.size


def density_defect(positions) -> float:
    """Total-variation distance between equal weights and the Riemann weights of ascending ``positions`` (0 = uniform).

    The weight of a point is the width of its cell (between the midpoints to its neighbours; an end cell has the width of its
    one step). 0.5 * sum |w_i / sum(w) - 1/n|.
    """
    p = np.sort(np.asarray(positions, dtype=np.float64))
    if p.size < 3:
        return 0.0
    step = np.diff(p)
    width = np.empty(p.size)
    width[1:-1] = (p[2:] - p[:-2]) / 2.0
    width[0], width[-1] = step[0], step[-1]
    return float(0.5 * np.abs(width / width.sum() - 1.0 / p.size).sum())


def _unsupported(kind: str, detail: str) -> UnsupportedAcquisitionError:
    return UnsupportedAcquisitionError(f"{kind}: {detail}")


def _use(label) -> str:
    return str(label).rsplit(".", 1)[-1]


def _refocusing_in_block(event: dict, before: bool) -> bool:
    """Whether the block of a readout also has a refocusing pulse, before (or after) that readout."""
    rf, adc = event.get("rf"), event["adc"]
    if not rf or _use(rf["use"]) != "Refocusing":
        return False
    return (rf.get("delay", 0.0) < adc.get("delay", 0.0)) == before


def check_event_structure(events: List[dict]) -> Dict[str, object]:
    """Acquisition structure from the events of the simulated sequence (RF ``use`` labels as the backend reports them).

    Supported: single readouts and conventional Cartesian TSE/FSE trains with a native refocusing event before every echo,
    at one excitation frequency. Labels are the backend's; nothing is re-classified here. Trajectory checks remain separate.
    """
    labels = [(_use(e["rf"]["use"]), e["rf"].get("freq_offset_Hz", 0.0)) if e.get("rf") else None for e in events]
    adc_blocks = [i for i, e in enumerate(events) if e.get("adc")]
    found = {"rf_labels": {}, "n_readouts": len(adc_blocks)}
    for item in labels:
        if item:
            found["rf_labels"][item[0]] = found["rf_labels"].get(item[0], 0) + 1
    excitations = [i for i, item in enumerate(labels) if item and item[0] == "Excitation"]
    found["n_excitations"] = len(excitations)
    if not adc_blocks:
        raise _unsupported("no readout", "the sequence has no ADC event")
    if not excitations or excitations[0] > adc_blocks[0]:
        raise UnsupportedAcquisitionError(
            f"BLOCKED: the backend labels no RF pulse as Excitation before the first ADC readout (labels {found['rf_labels']}); "
            "the reported k-space trajectory is not meaningful (suspected KomaInterface defect, KOMA_INTERFACE_ISSUES.md #1)")
    offsets = {labels[i][1] for i in excitations}
    if len(offsets) > 1:
        raise _unsupported("native multislice", f"{len(offsets)} different excitation frequency offsets ({found['n_excitations']} "
                           "excitations); only one slice position per acquisition is supported")
    per_excitation = []
    for n, start in enumerate(excitations):
        stop = excitations[n + 1] if n + 1 < len(excitations) else len(events)
        per_excitation.append([i for i in adc_blocks if start < i < stop])
    found["readouts_per_excitation"] = sorted({len(group) for group in per_excitation})
    for start, group in zip(excitations, per_excitation):
        if len(group) > 1:
            # Refocused echoes are legitimate Cartesian profiles. Keep their native complex
            # amplitudes/phases and trajectory; never normalize or infer RF purpose from flip angle.
            preceding = [start] + group[:-1]
            refocused = all(any(labels[j] and labels[j][0] == "Refocusing" for j in range(a + 1, b))
                            or _refocusing_in_block(events[b], before=True)
                            or (a != start and _refocusing_in_block(events[a], before=False))
                            for a, b in zip(preceding, group))
            if not refocused:
                raise _unsupported("multiple readouts per excitation",
                                   "readout train without a native refocusing event before every echo (EPI-like); "
                                   "this acquisition type is not validated in this release")
    return found


def _line_structure(k: np.ndarray):
    """Validate the trajectory ``k[profile, sample, 3]`` as one ky line per profile and return the sorting of the samples."""
    if k.ndim != 3 or k.shape[2] != 3 or min(k.shape[:2]) < 1 or not np.isfinite(k).all():
        raise ReconstructionError(f"trajectory must be finite, nonempty [profile, sample, 3]; got {k.shape}")
    n_profiles, n_samples = k.shape[:2]
    ky_profile = k[:, :, 1].mean(axis=1)
    ky_sorted = np.sort(ky_profile)
    dky = float(np.median(np.diff(ky_sorted))) if n_profiles > 1 else 1.0
    if dky <= 0.0:
        raise _unsupported("duplicate ky lines", "more than one profile per ky line")
    if np.abs(k[:, :, 1] - ky_profile[:, None]).max() > K_NOISE * dky:
        raise _unsupported("non-Cartesian", "ky is not constant within a profile")
    if np.ptp(k[:, :, 2]) > KZ_TOLERANCE * dky:
        raise _unsupported("3D", "kz is not constant over the acquisition (through-slice encoding or readout)")
    if n_profiles > 1 and np.any(np.diff(ky_sorted) <= K_NOISE * dky):
        raise _unsupported("duplicate ky lines", "more than one profile per ky line")
    line = np.argsort(np.argsort(ky_profile, kind="stable"), kind="stable")
    ky_defect = density_defect(ky_profile)
    if n_samples > 1:
        steps = np.diff(k[:, :, 0], axis=1)
        if np.any(steps == 0) or np.any(np.sign(steps) != np.sign(steps[:, :1])):
            raise _unsupported("non-Cartesian", "kx is not strictly monotonic along a profile")
    order = np.argsort(k[:, :, 0], axis=1, kind="stable")
    return line, order, ky_profile, ky_defect


def _readout_findings(kx_sorted: np.ndarray) -> Dict[str, object]:
    if kx_sorted.shape[1] == 1:
        return {"kx_density_defect": 0.0, "kx_step_max_relative_deviation": 0.0}
    steps = np.diff(kx_sorted, axis=1)
    deviation = steps / np.median(steps) - 1.0
    defect = max(density_defect(row) for row in kx_sorted)
    found: Dict[str, object] = {"kx_density_defect": defect, "kx_step_max_relative_deviation": float(np.abs(deviation).max())}
    return found


def assemble_cartesian(signal, k) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted k-space from profile-major signal and trajectory: ``(K[line, sample], KX[line, sample], ky[line])``.

    ``signal[profile, sample]`` (complex) and ``k[profile, sample, 3]`` (1/m). A profile is one ky line (ky and kz constant,
    kx strictly monotonic). Lines ascend in ky and samples in kx by permutation only, so
    polarity and acquisition order follow from the trajectory. Raises ``UnsupportedAcquisitionError`` for anything else.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    k = np.asarray(k, dtype=np.float64)
    if signal.ndim != 2 or k.shape != signal.shape + (3,):
        raise ReconstructionError(f"signal {signal.shape} and trajectory {k.shape} do not have the shapes "
                                  "[profile, sample] and [profile, sample, 3]")
    if not np.isfinite(signal).all():
        raise ReconstructionError("signal must contain only finite complex values")
    line, order, ky_profile, _ = _line_structure(k)
    K = np.empty(signal.shape, dtype=np.complex128)
    KX = np.empty(signal.shape)
    ky = np.empty(signal.shape[0])
    K[line] = np.take_along_axis(signal, order, axis=1)
    KX[line] = np.take_along_axis(k[:, :, 0], order, axis=1)
    ky[line] = ky_profile
    return K, KX, ky


def check_supported(events: List[dict], k, matrix: Tuple[int, int], acquired_lines: int = None) -> Dict[str, object]:
    """Reject what this module cannot reconstruct; return the structure findings for ``sequence_report.json``.

    ``k[profile, sample, 3]`` is the backend trajectory, ``matrix`` = (Ny, Nx). Checks the event structure, the count
    (one profile per ky line, at least Nx acquired readout samples) and the Cartesian structure of k.
    """
    k = np.asarray(k, dtype=np.float64)
    _validate_grid(matrix)
    _line_structure(k)
    ny, nx = matrix
    found = check_event_structure(events)
    n_profiles, n_samples = k.shape[:2]
    lines = ny if acquired_lines is None else acquired_lines
    if n_profiles != lines or n_samples < nx:
        raise ReconstructionError(
            f"the acquisition has {n_profiles} profiles of {n_samples} samples; the matrix {ny} x {nx} needs {lines} profiles "
            f"with at least {nx} readout samples")
    found["sample_count_ratio"] = n_samples / float(nx)
    _, order, _, ky_defect = _line_structure(k)
    found["ky_density_defect"] = ky_defect
    found.update(_readout_findings(np.take_along_axis(k[:, :, 0], order, axis=1)))
    return found


def _validate_grid(matrix, spacing=None):
    if len(matrix) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in matrix):
        raise ReconstructionError(f"matrix must be two positive integers (Ny, Nx), got {matrix}")
    if spacing is not None and (len(spacing) != 2 or not np.isfinite(spacing).all() or min(spacing) <= 0):
        raise ReconstructionError(f"spacing_m must be two positive finite values (dx, dy), got {spacing}")


def _window(n: int, kind: str) -> np.ndarray:
    return np.hamming(n) if kind == "hamming" else np.ones(n)


def reconstruct(signal, k, matrix: Tuple[int, int], spacing_m: Tuple[float, float], filter: str = "hamming",
                acquired_lines: int = None) -> ReconResult:
    """Complex image ``[Ny, Nx]`` of one slice from ``signal[profile, sample]`` and the trajectory ``k``.

    ``filter`` is ``hamming`` (a separable window over the sorted samples, as in design R15.6) or ``none``. ``spacing_m`` =
    (dx, dy) in m. ``acquired_lines`` is the number of profiles of a scan that skips lines (default: Ny); the image then
    contains the aliased copies.
    """
    if filter not in ("hamming", "none"):
        raise ReconstructionError(f"unknown filter {filter!r}; use 'hamming' or 'none'")
    _validate_grid(matrix, spacing_m)
    ny, nx = matrix
    K, KX, ky = assemble_cartesian(signal, k)
    lines = ny if acquired_lines is None else acquired_lines
    if K.shape[0] != lines or K.shape[1] < nx:
        raise ReconstructionError(f"sample count: matrix {matrix} requires {lines} profiles of at least {nx} samples; got {K.shape}")
    windowed = K * _window(K.shape[0], filter)[:, None] * _window(K.shape[1], filter)[None, :]
    image = exact_dft_lines(windowed, KX, ky, nx, ny, spacing_m[0], spacing_m[1])
    return ReconResult(image, K, KX, ky)


def reconstruct_without_readout_oversampling(
        signal, k, matrix: Tuple[int, int], spacing_m: Tuple[float, float],
        filter: str = "hamming", acquired_lines: int = None) -> Tuple[ReconResult, Dict[str, object]]:
    """Remove uniform readout oversampling before reconstructing the nominal image grid."""
    ny, nx = matrix
    acquired, acquired_kx, ky = assemble_cartesian(signal, k)
    processed, processed_kx, status = remove_readout_oversampling(
        acquired, acquired_kx, nx, spacing_m[0])
    if not status["processed"]:
        status["image_note"] = (
            "The requested spatial crop was not applied; reconstruction used the native trajectory on the nominal grid."
        )
        return reconstruct(signal, k, matrix, spacing_m, filter, acquired_lines), status

    processed_k = np.zeros((ky.size, nx, 3), dtype=np.float64)
    processed_k[:, :, 0] = processed_kx
    processed_k[:, :, 1] = ky[:, None]
    processed_k[:, :, 2] = float(np.mean(np.asarray(k, dtype=np.float64)[:, :, 2]))
    status["image_note"] = "Reconstruction used spatially cropped and re-encoded readout k-space."
    return reconstruct(processed, processed_k, matrix, spacing_m, filter, acquired_lines), status
