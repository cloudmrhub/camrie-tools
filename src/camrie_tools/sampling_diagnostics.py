"""Isochromat sampling diagnostics: what the integration grid is, before any Bloch simulation.

The simulated signal approximates S(t) = integral of Mxy over the simulation domain by sum_j w_j Mxy(r_j). These
diagnostics describe that sum: how dense it is in physical units, whether the weights add up to the domain volume,
how many distinct positions cover the slice thickness, and how much memory the set needs.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from camrie_tools import isochromats as isochromats_module
from camrie_tools.geometry import AcquisitionGeometry, SimulationDomain

THROUGH_PLANE_BINS = 10
POSITION_DECIMALS = 6
# Backend phantom: x, y, z, rho, t1, t2, dw as float64; Koma carries about three more float64 per spin as magnetization state.
PHANTOM_BYTES_PER_ISOCHROMAT = 7 * 8
BACKEND_STATE_BYTES_PER_ISOCHROMAT = 3 * 8


def reference_voxel_mm(body, geometry: AcquisitionGeometry, reference: str) -> list:
    """Edge lengths (mm) of one reference voxel: the acquisition voxel or the body-map voxel."""
    if reference == "sequence":
        (dx, dy), thickness = geometry.voxel_mm, geometry.slice_thickness_mm
        return [float(dx), float(dy), float(thickness)]
    return [float(v) for v in np.linalg.norm(body.rho.affine_lps[:3, :3], axis=0)]


def _through_plane(z: np.ndarray, weight: np.ndarray, half_thickness: float) -> Dict[str, Any]:
    if len(z) == 0:
        return {"distinct_positions": 0, "histogram_bins": THROUGH_PLANE_BINS, "weight_fraction_per_bin": []}
    edges = np.linspace(-half_thickness, half_thickness, THROUGH_PLANE_BINS + 1)
    histogram, _ = np.histogram(np.clip(z, -half_thickness, half_thickness), bins=edges, weights=weight)
    positions = np.unique(np.round(z, POSITION_DECIMALS))
    return {
        "distinct_positions": int(len(positions)),
        "min_position_mm": float(z.min()),
        "max_position_mm": float(z.max()),
        "histogram_bins": THROUGH_PLANE_BINS,
        "weight_fraction_per_bin": (histogram / histogram.sum()).tolist() if histogram.sum() > 0 else [],
    }


def body_grid_covers_domain(body, geometry: AcquisitionGeometry, k: int, margin_mm) -> bool:
    """True when the whole simulation domain of slice ``k`` lies inside the rho-map grid (all 8 corners, a convex test)."""
    domain = SimulationDomain.for_slice(geometry, k, tuple(margin_mm))
    corners = np.array(list(itertools.product(*[(-h, h) for h in domain.half_extents])))
    world = geometry.acquisition_to_world(corners, k)
    index = (np.linalg.inv(body.rho.affine_lps) @ np.c_[world, np.ones(8)].T).T[:, :3]
    nk, nj, ni = body.rho.data.shape
    upper = np.array([ni, nj, nk]) - 0.5
    return bool(np.all(index >= -0.5) and np.all(index <= upper))


def slice_diagnostics(iso, body, geometry: AcquisitionGeometry, k: int, *, reference: str,
                      margin_mm: Sequence[float] = (0.0, 0.0, 0.0)) -> Dict[str, Any]:
    """Diagnostics of the isochromat set of slice ``k`` (an ``IsochromatSet`` from ``generate_isochromats``)."""
    domain = SimulationDomain.for_slice(geometry, k, tuple(margin_mm))
    domain_volume = domain.volume
    voxel = reference_voxel_mm(body, geometry, reference)
    retained = len(iso)
    candidates = int(iso.provenance.get("candidate_count", retained))
    candidate_weight = float(iso.provenance.get("candidate_weight_mm3", float(iso.weight_mm3.sum())))
    total_weight = float(iso.weight_mm3.sum())
    covered = reference == "sequence" or body_grid_covers_domain(body, geometry, k, margin_mm)
    memory = retained * (PHANTOM_BYTES_PER_ISOCHROMAT + BACKEND_STATE_BYTES_PER_ISOCHROMAT)
    return {
        "slice": int(k),
        "reference": reference,
        "reference_voxel_mm": voxel,
        "reference_voxel_volume_mm3": float(np.prod(voxel)),
        "domain_extent_mm": [2.0 * h for h in domain.half_extents],
        "domain_volume_mm3": domain_volume,
        "candidate_isochromats": candidates,
        "retained_isochromats": retained,
        "candidate_density_per_mm3": candidates / domain_volume,
        "retained_density_per_mm3": retained / domain_volume,
        "isochromats_per_reference_voxel": candidates * float(np.prod(voxel)) / domain_volume,
        "candidate_weight_mm3": candidate_weight,
        "candidate_weight_error_fraction": candidate_weight / domain_volume - 1.0,
        "body_grid_covers_domain": covered,
        "boundary_weight_error_fraction": (candidate_weight / domain_volume - 1.0) if covered else None,
        "total_integration_weight_mm3": total_weight,
        "integrated_initial_magnetization": float(iso.m0.sum()),
        "through_plane": _through_plane(iso.pos_acq_mm[:, 2] if retained else np.zeros(0), iso.weight_mm3,
                                        domain.half_extents[2]),
        "estimated_memory_bytes": int(memory),
        "memory_note": "retained isochromats x (7 phantom + 3 backend-state float64); an estimate, not a measurement",
    }


def sampling_diagnostics(body, geometry: AcquisitionGeometry, *, reference: str, methods: Sequence[str],
                         parameters: Mapping[str, Any], margin_mm: Sequence[float] = (0.0, 0.0, 0.0), seed: int = 0,
                         slices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Generate the isochromats of the requested slices (default all) and report on them. Runs no simulation."""
    indices = list(range(geometry.num_slices)) if slices is None else [int(k) for k in slices]
    per_slice = []
    for k in indices:
        iso = isochromats_module.generate_isochromats(
            body, geometry, k, reference=reference, methods=methods, parameters=parameters, margin_mm=margin_mm, seed=seed)
        per_slice.append(slice_diagnostics(iso, body, geometry, k, reference=reference, margin_mm=margin_mm))
    return {"reference": reference, "methods": list(methods), "parameters": dict(parameters), "seed": int(seed),
            "margin_mm": list(margin_mm), "slices": per_slice, "summary": summarize(per_slice)}


def summarize(per_slice: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not per_slice:
        return {}
    errors = [s["boundary_weight_error_fraction"] for s in per_slice if s["boundary_weight_error_fraction"] is not None]
    return {
        "slices": len(per_slice),
        "retained_isochromats_total": int(sum(s["retained_isochromats"] for s in per_slice)),
        "candidate_isochromats_total": int(sum(s["candidate_isochromats"] for s in per_slice)),
        "max_abs_weight_error_fraction": float(max(abs(e) for e in errors)) if errors else None,
        "min_distinct_through_plane_positions": int(min(s["through_plane"]["distinct_positions"] for s in per_slice)),
        "estimated_memory_bytes_largest_slice": int(max(s["estimated_memory_bytes"] for s in per_slice)),
    }
