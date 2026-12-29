# Isochromat sampling audit

Scope: synthetic numerical-integration checks (no Bloch simulation) plus a re-analysis of the existing
`results/experiment-*` reconstructions of `se2d.seq` (FOV 260×260 mm, 128×128, five 5 mm slices).
The sampling algorithms are **unchanged**. Added: `sampling_diagnostics.py`, a `sampling_report.json` written by every
run, the configurator's *Sampling diagnostics* panel (`/api/sampling-diagnostics`), and `tests/test_sampling_diagnostics.py`.

## Findings

| # | Question | Result |
|---|---|---|
| 1 | Physical density | Samples per reference voxel are not a physical density: sequence voxels are 2.03×2.03×5 mm, body voxels 2×2×2 mm. Density per mm³ and the reference-voxel size are now reported. |
| 2 | Through-plane positions | Confirmed. Sequence regular 2×2×2 has 2 distinct z positions, sequence Halton 4 has 4 (pattern tiled over all voxels), body Halton 4 has 9–11. |
| 3 | Tiled Halton/Sobol | Confirmed: one pattern is repeated in every voxel (`_equal_count`). On a uniform object this gives a coherent through-plane error (see below). A per-voxel shifted Halton (experimental, not in the package) reduces it by ~15×. Not adopted. |
| 4 | Body boundary weights | Reproduced: uniform body, 2 mm voxels, 5 mm slices, Halton 4 → retained volume 0.90/1.10/1.00/0.90/1.00 of the domain (±10 %). Sequence reference is exact (1.000). Reported as `boundary_weight_error_fraction` (only when the rho grid covers the domain; otherwise `null`). |
| 5 | Convergence | Sequence regular 3×3×3 is within 1 % NRMSE of 5×5×5; 2×2×2 differs by 11 %, 4×4×4 by 4.7 % (CPU and GPU identical). Body Halton 8/16 are within 4.5–6 % of regular 5×5×5, body Halton 4 within 10 %, sequence Halton 4 and 8 differ by 24 % and 18 %. Oblique and non-aligned synthetic cases show the same ordering. |
| 6 | Other causes | Error images of sequence regular 2×2×2 and 4×4×4 carry 33–36 % of their (non-DC) spectral energy on the diagonal fy≈fx at ±8–9 cycles/FOV, while Halton errors are low-frequency. The sequence's Gz area (up to 1000 m⁻¹ = 1 cycle/mm) exceeds the 1/Δz = 0.2 cycle/mm of a 5 mm lattice, so through-plane aliasing of the slice dephasing is plausible but **not proven**: it needs a simulation of the identical sequence with a denser z lattice, which was out of scope. |

## Synthetic error spectrum (uniform object, 5 mm slice, normalized |S − S_exact| / V)

| Sampling | max kz error | rms kz error |
|---|---|---|
| sequence regular 2×2×2 | 1.0 (full alias at 0.4 cycles/mm) | 0.42 |
| sequence Halton 4 (tiled) | 0.26 | 0.19 |
| sequence Halton 11 (tiled) | 0.098 | |
| decorrelated Halton 4 (experiment) | 0.015 | 0.009 |
| body Halton 4 / 16 | 0.20 / 0.058 | |

Gaussian slice-profile integral: sequence Halton 4 +16.8 %, Halton 11 +6.7 %, regular 2×2×2 +0.36 %, decorrelated Halton 4
−0.38 %, body Halton 4 −3.4 %.

## Conclusion and recommendations (not implemented)

* The diagonal modulation is consistent with a lattice/aliasing effect of coarse, periodic sampling, not with a defect of
  the Bloch backend; the evidence is correlational. Isochromat placement is **not** established as the sole cause
  (ADC trajectory, slice profile and interpolation were not separately simulated).
* Before changing the algorithms, validate with simulation: more z samples (≥ 8 per slice), per-voxel decorrelated
  patterns, and weight renormalization for body-reference boundary voxels.
* Use `sampling_report.json` to compare runs: `max_abs_weight_error_fraction` and `min_distinct_through_plane_positions`.
