# CAMRIE v2 local milestone and compatibility notes

The local v2 development milestone was accepted on 2026-12-06. This branch is prepared for review;
publication, release tagging and deployment are separate actions. All scientific calculations and validation
belong to camrie-tools. CAMRIE-app and the frontend are consumers.

## Compatibility changes and known limitations

The preserved 107-case regression has 46 PASS and 61 named unsupported acquisitions. Of those 61,
**49 passed the historical v1 pipeline and are no longer reconstructable by v2 with the pinned native backend**.
This is a loss of support for affected inputs, not a claim that every historical acquisition remains supported.
All case IDs, original outcomes and reasons appear in [the regression report](REGRESSION_REPORT.md).

The main known KomaInterface limitations are missing/unreliable MTRK RF-purpose information, RF discretization,
ignored readout oversampling and restrictions on multiple same-channel events. Some native trajectories contain
through-plane encoding or varying ky that the Cartesian 2D model cannot reconstruct. See
[KOMA_INTERFACE_ISSUES.md](../KOMA_INTERFACE_ISSUES.md) for evidence and the distinction between established
reader issues and sequence/trajectory findings whose cause remains unresolved. No upstream patch, RF-purpose guess,
sequence repair, coordinate snapping or empirical image correction is included.

Conventional Cartesian TSE/FSE **is supported** when native RF events and trajectory are compatible. Multiple
refocusing pulses and ADCs are legitimate. Native T1/T2 ETL-4 simulations pass and preserve actual echo-dependent
complex signal without echo-amplitude normalization. Four additional inspected TSE files have incompatible native
kz; this is documented per input in [TSE_VALIDATION.md](TSE_VALIDATION.md), not a blanket exclusion of TSE.

## Validation and deployment boundary

- 274 fast tests passed; five gated tests skipped in that command. Twelve real Koma tests passed separately.
- 23 application tests passed; frontend TypeScript, Vite build and generated payload checks passed.
- Standalone scientific smoke passed in 201.10 seconds. An isolated wheel imports without app/AWS and reconstructs
  real exported raw data with bit-identical magnitude, complex data and geometry. Raw settings inherit by default.
- The normalized actual-coordinate Fourier adjoint is checked against an independent genuinely nonuniform
  mathematical reference. It is an exact inverse only on an orthogonal Fourier grid.
- **GPU execution, Docker image builds and AWS/cloud execution have not been validated for v2.** Existing
  infrastructure and routing declarations are not evidence of runtime success. Dockerfiles reference a future
  `v2.0.0` package ref that must exist before image builds; no tag or deployment is created by this preparation.

Detailed run history is in [TEST_RESULTS.md](../TEST_RESULTS.md). References to `WORK`, `APP`, `TOOLS`, `RL` and
external original sequence fixtures identify separately retained local evidence, not files bundled in a wheel
or this source publication. Generated images, raw NPZs, simulation folders, local credentials, agent work files
and draft playground pages are deliberately excluded. Original evidence remains preserved locally.

Historical flip labels in reports describe v1 behavior or diagnostic alternate orientations. They are not v2
settings or instructions to flip an image. The current engine consumes native coordinates and does no empirical
orientation correction.
