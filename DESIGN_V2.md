# CAMRIE v2 — Design conventions (DESIGN_V2.md)

## Recovery decisions (2026-12-05; supersede conflicting historical text)

Upstream evidence is recorded in `camrie-tools/KOMA_INTERFACE_ISSUES.md`. This recovery continues the approved product.

- D54: Sequence immutability and physical fidelity take priority over historical PASS counts. No KomaMRI or
  KomaInterface changes or CAMRIE-specific backend repairs. D53's flip-angle-based k_roles fallback is withdrawn.
  Use the unmodified backend trajectory for individually validated acquisitions; otherwise name the missing or
  inconsistent encoding. Preserve declared RF purposes; never infer general RF purpose from arbitrary flip thresholds.
- D55: The reconstruction is the normalized Fourier adjoint evaluated at acquisition voxel centers using actual
  complex samples and coordinates. It is an exact inverse on orthogonal Fourier grids, not for arbitrary nonuniform
  sampling. Nonuniformity retains its point-spread effects. No snapping, rescaling, interpolation, density compensation,
  amplitude normalization, empirical flips or phase repairs. D52's 5%/10% step gates and the candidate 1% density gate
  are withdrawn. Finite shapes, profile counts, unique phase lines, line-wise constant ky, constant kz and monotonic
  readout remain capability checks. Density variation is diagnostic, not a relative image-error guarantee.
- D56: Pinned KomaMRICore applies receiver phase in simulate. Consume its complex output unchanged, exactly once.
  Old M2T double compensation is not valid phase evidence. M2T must be rerun, distinguishing scientific validation
  passes from tests that only confirm known limitations. No format-wide rejection of MTRK or Pulseq.
- D57: Raw NPZ stores signal, k, ADC times, profile/sample order, per-slice affines, geometry, events, encoding,
  checksum and resolved settings. `reconstruction/raw.py` owns portable I/O and validation (imports geometry/errors
  only).   `pipeline.reconstruct_raw(raw, output_dir, *, reconstruction=None, filter=None,
  save_complex=None, image_oversampling=None, kspace_oversampling=None)` inherits archived settings unless explicitly
  overridden (D59), without sequence or body maps.
  Saving raw before capability rejection preserves
  Bloch simulation evidence even when image reconstruction is unavailable.
- D58: Historical heuristic tests are replaced, not treated as scientific acceptance criteria. Removed flip-flag,
  relative-flip classification, old oversampling-helper and 10%-endpoint assertions are replaced by independent
  complex Fourier inversion, literal nonuniform Fourier sums, polarity/point tests, receiver-phase and raw round-trip
  checks. Physical-landmark, weighting and historical scoring requirements remain. The incorrect density diagnostic
  expectation is replaced by the analytic endpoint-cell total-variation formula.
- D61 (2026-12-10): Pulseq readout matrix and oversampling may be inferred from ADC counts and the physical readout
  trajectory when that evidence is consistent; report the source as `trajectory`, never as file-encoded, and never
  assume a square matrix. Image and exported-k-space oversampling choices remain independent. For uniform Cartesian
  readout removal, transform along readout to spatial space, crop the centered nominal extent, and transform back.
  Reconstruct the remove-mode image from that derived k-space. Retain mode uses the acquired samples on an expanded
  readout grid at the nominal voxel spacing. The acquired signal, trajectory and timing remain unchanged in raw data.
  Nonuniform readout removal is unsupported unless a mathematically justified operation is available and is reported
  explicitly.
- D62 (2026-12-11; supersedes the explicit-matrix escape hatch of D46/R9.5 and the supplied-FOV/thickness checks of
  R9.6): the acquisition matrix `(Ny, Nx)`, the FOV and the slice thickness are never inputs. `matrix`/`--matrix`/
  `acquisition.matrix`/`geometry.matrix`, `fov_mm`/`--fov-mm`, `slice_thickness_mm`/`--slice-thickness-mm` and
  `--geometry` (the sidecar that carried them) are removed (rejected by name, also in the CAMRIE-app payload, together
  with `geometry.slice.thickness_mm`); every one of them is read from the Sequence_File, and a sequence that does
  not encode one fails with an error naming it. Every real imaging sequence checked (bundled SE/GRE/MTRK, all IXI
  files, the EPI and GRE fixtures) encodes FOV and thickness; only Pulseq unit-test fixtures (fid, seq1-4, pulse
  tests) do not, and those cannot run anyway. `Ny` is the ADC event
  count; `Nx` and the oversampling come from the file's definitions or, for Pulseq, from the ADC trajectory. Inference
  is accepted when (a) every profile's kx step is one contiguous uniform plateau covering at least 75% of the profile
  (off-grid ramp or end samples outside it are tolerated, counted and reported); (b) the readout is Cartesian, meaning
  the ky/kz step per sample is the same in every profile (a constant tilt is allowed; the deviation bound is 25% of the
  kx step), which separates it from radial and spiral readouts; and (c) the measured oversampling is within 1% of 1 (no
  oversampling; `Nx` is then the ADC sample count, since dwell and gradient rounding alone measure about 1.004x) or
  `Nx` is an integer within 0.1%. These tolerances were set from the bundled SE/GRE files (all kx steps uniform to
  1e-9 except the last sample of each profile, 2x, `Nx` 128.017) and the external IXI/TSE files (1.001x to 1.004x). A
  sequence that satisfies none is a ConfigurationError naming the reason; there is no value to type in. Saved
  `resolved_config.yaml` files keep the resolved matrix only under the output-only `resolved` section, which is not
  re-validated, so they remain reusable.

The 12 approved samplers, physical weights, LPS/RAS conventions and acquisition-native output grid remain unchanged.
EPI, 3D, radial and spiral reconstruction remain out of scope. Known backend limitations and sequence inconsistencies
must remain visible even for historical PASS cases. Final local validation is complete; current evidence is in camrie-tools/IMPLEMENTATION_STATUS.md and WORK/completion_report_v2.md. No deployment is implied.

Authoritative in-repo specification of the scientific and architectural conventions of camrie-tools v2 (R23.1).
Derived from the spec design `CAMRIE-app-1\.kiro\specs\camrie-v2\design.md` (sections Geometry, Body model units,
Isochromat sampling, Simulation, Reconstruction, Known limitations, Required KomaInterface.jl changes, Legacy table).
The design holds the rationale, module map, error table and correctness properties; this file states the single
convention adopted for each topic and is updated whenever a convention changes (R23.7). Created 2026-12-03 (task 1.9),
before any code implementing these conventions is edited (R22.5).

Status: v2 implementation with final regression/review in progress. Section 0 and the decision chronology preserve
historical conventions. Current reconstruction is defined in section 7; withdrawn reconstruction text is retained
in the explicitly historical appendix.

---

## 0. Existing conventions (pre-v2) and the tests that cover them (R22.5)

Recorded from v1.1 code (`src/camrie_tools/MRI_pipeline.py`, TOOLS `efbb618a`) and `APP\calculation\src\app.py`
(APP `3b3a77db`). Each is preserved by v2 unless a later section states a deliberate change.

| Convention | v1 rule (source) | Covering tests (existing) |
|---|---|---|
| F4 normal → in-plane axes | `n̂ = n/‖n‖`; `c` = first of `e_x, e_y, e_z` with `abs(c·n̂) < 0.99`; `r = normalize(c − (c·n̂)n̂)`; `p = n̂ × r`; rows `[r; p; n̂]` = `R_body_to_seq` (`build_rotation_matrix`, `MRI_pipeline.py:1034-1042`). Normal path slice centers `iso + (k − (N−1)/2)(t+g)n̂`; in-plane lattice `(i − (N−1)/2)·d`. | `test_affine_geometry.py::CompatibilityTests::test_compute_series_geometry_without_affine_matches_pre_change_output` (checks `compute_series_geometry` uses `build_rotation_matrix`; it does not compare against an independent copy of the formula), `::test_compute_series_geometry_signature_accepts_no_new_kwargs`, `OrientationPreservedTests::test_normal_only_path_cannot_represent_in_plane_rotation`. Independent verbatim-formula test: none (added as Property 9, task 6.5). |
| Matrix order | Frontend_Matrix `[Nx, Ny]` → API_Matrix `(Ny, Nx)` = `(nP, nF)`, converted once in `app.tools_matrix_from_frontend` (`app.py:539`). Arrays `[k, j, i]` = `[slice, Ny, Nx]`. | APP `test_app_geometry.py::MatrixSwapTests::test_frontend_nx_ny_converts_to_tools_ny_nx`, `::test_swap_is_not_applied_twice`, `RunPipelineCallSiteTests::test_affine_and_converted_matrix_reach_run_pipeline`; TOOLS `test_affine_geometry.py::NonSquareGeometryTests::test_anisotropic_matrix_and_fov_resolve_expected_spacing_and_shape`, `::test_mismatched_fov_matrix_and_affine_spacing_is_rejected`; `test_sequence_matrix.py::AffineForMatrixTests::test_keeps_centre_direction_and_sets_fov_over_matrix`. |
| Affine columns | Affine maps `(i, j, k, 1)` → LPS mm; columns readout (i), phase (j), slice (k), origin (`series_geometry_from_affine`, `:1158`). Slice k center `A·[(Nx−1)/2, (Ny−1)/2, k, 1]`. | `test_affine_geometry.py::OrientationPreservedTests::test_in_plane_rotation_changes_readout_phase_axes`, `PhysicalPlacementTests::test_slice_centers_and_corners_match_affine_within_1e_6_mm`, `::test_packed_volume_corner_voxels_match_affine_before_serialization`, `GeometryValidationTests::*` (9 tests), `EndToEndKomaAffineTests::test_landmarks_match_world_reference_within_half_voxel`; APP `RotationSurvivesNormalizationTests::test_35deg_in_plane_rotation_preserved_in_affine`, `PreservedGeometryFieldsTests::test_fov_gap_translation_affine_all_preserved`, `MultiSequenceGeometryTests::test_two_sequences_keep_independent_affines_and_matrices`, `ConflictingGeometryRejectedTests::*`. |
| LPS/RAS handling | Internal world frame LPS (SimpleITK). NIfTI read/write through SimpleITK, which converts the RAS header to/from LPS; no manual flip in code. | `test_affine_geometry.py::NiftiRoundTripTests::test_round_trip_preserves_values_and_physical_positions` (SimpleITK round trip; no check against raw header fields). Raw-header RAS check: none (added as Property 6, task 6.3). |
| Slice order | Exported slice k = prescribed slice k; center spacing `s = t + gap` along `+n̂` / `+A[:,2]`; thickness kept separately in `SeriesSpec`. | `test_affine_geometry.py::SliceGapTests::test_slice_center_spacing_equals_thickness_plus_gap`, `::test_thickness_without_gap_matches_affine_dz_directly`, `PackingIntegrityTests::test_exact_array_equality_after_assembly`, `::test_omitted_interior_slice_stays_zero_without_shifting_later_slices`, `::test_no_slice_is_dropped_as_a_resampling_side_effect`, `::test_mismatched_slice_shape_is_rejected_not_resized`. |
| Δω sign | v1 writes `dw = 0` for every spin (`MRI_pipeline.py:1619`); no Δω input. KomaMRI convention (source reading F9): Δω > 0 accumulates phase `−Δω·t`. | none. |
| Image polarity (v1 reconstruction) | Empirical: MTRK `flip_phase=True` → `flipud`; `fliplr` if `ro_sign < 0`; heuristic ky sort (`:610-645`, `:1724-1860`). Replaced in v2 (§7). | `test_orientation.py::MtrkFlipPhaseTests::test_spin_echo_mtrk_reports_flip_phase_true`, `::test_flip_phase_is_wired_through_not_hardcoded`, `PulseqKyTests::*`, `RemoveOversamplingTests::test_central_half_survives_round_trip`, `EndToEndOrientationTests::test_reconstruction_matches_input_orientation`, `ChiralPhantomTests::test_phantom_can_actually_discriminate_flips`; Orientation_Suite tiers A/B/C (Fresh_Baseline `runs_baseline_20261203-152121`). |

---

## 1. Coordinate conventions (LPS, RAS, Affine) — v2

- World frame: **LPS**, millimetres. All internal positions, affines and `series_spec.json` values are LPS.
- **Affine** `A` (4×4, LPS) maps voxel index `(i, j, k, 1)` to LPS mm. Column 0 = readout (i, Nx samples), column 1 =
  phase (j, Ny), column 2 = slice (k), column 3 = origin (center of voxel (0,0,0)). Arrays are numpy `[k, j, i]` =
  `[slice, Ny, Nx]`. With `dx = FOVr/Nx`, `dy = FOVp/Ny`, `s = t + gap`: `‖A[:,0]‖ = dx`, `‖A[:,1]‖ = dy`,
  `‖A[:,2]‖ = s`.
- **LPS ↔ RAS**: `A_RAS = diag(−1, −1, 1, 1) · A_LPS` (its own inverse). Applied only at the NIfTI boundary (via
  SimpleITK, equivalent to negating rows 0 and 1 of the sform), never elsewhere.
- **Affine validation** (one error naming every failing column/entry): 4×4 finite; row 3 = `[0,0,0,1]` exactly;
  `|det A₃| ≥ 1e-6·dx·dy·s`; `|‖A[:,0]‖ − dx| ≤ 1e-3·dx` (same for column 1 vs dy, column 2 vs s);
  `|ĉᵢ·ĉⱼ| ≤ 1e-3` for every column pair. Both handednesses accepted.
- **Normal_Prescription → Affine** (F4 kept verbatim): `(r, p, n̂)` from §0; `A[:3,:3] = [dx·r | dy·p | s·n̂]`,
  `A[:3,3] = iso − A[:3,:3]·((Nx−1)/2, (Ny−1)/2, (N−1)/2)`. Slice k center = `iso + (k − (N−1)/2)·s·n̂`. Default
  normal `[0,0,1]` when no affine; default isocenter = body center (rho voxel `((Ni−1)/2, (Nj−1)/2, (Nk−1)/2)` → LPS).
- **Affine + normal together**: rejected if `angle(ĉ₂, n̂) > 0.1°` (signed, anti-parallel fails) or
  `‖A·((Nx−1)/2, (Ny−1)/2, (N−1)/2, 1) − iso‖ > 0.1 mm`. The CLI rejects `--affine` with `--normal/--isocenter`
  outright (single documented exception to interface equivalence, C5).
- **Matrix order**: API_Matrix `(Ny, Nx)`; Frontend_Matrix `[Nx, Ny]` converted exactly once, in
  `app.tools_matrix_from_frontend`.
- **Slices**: exported slice k = prescribed slice k; center distance `s = t + g`; `series_spec.json` records
  `slice_thickness_mm = t` and `slice_spacing_mm = s` separately plus the full affine and per-slice centers, keeping
  the v1 keys `isocenter_mm, slice_normal, R_body_to_seq, fov_mm, slice_thickness_mm, n_slices, slices[]`.
- **Rigid placement**: isochromat world position `w` → Koma coordinates `q = Rᵀ(w − c_k)` with `R = [r p n̂]`
  (column-normalised affine) and `c_k` the slice center: `q_x` readout, `q_y` phase, `q_z` slice, in metres. The
  Sequence_File is passed unchanged; no gradient is rotated or scaled; no rotation JSON.
- **NIfTI export**: array `[N, Ny, Nx]` + affine; dimension check against `(num_slices, Ny, Nx)` and the validation
  above; SimpleITK spacing `(‖c₀‖, ‖c₁‖, ‖c₂‖)`, direction `[ĉ₀ ĉ₁ ĉ₂]`, origin `A[:3,3]` (qform and sform written as
  RAS); write `<name>.tmp.nii.gz` then `os.replace`, temp removed on error; read-back: rotation/scale within 1e-6,
  translation within 1e-3 mm. Output is always on the native acquisition grid (no body grid).

## 2. Voxel-center convention — v2

Integer index = voxel center; a voxel extends ±0.5 index along each axis. This holds for body maps, isochromats,
reconstruction and NIfTI (R7.10). Body-map interpolation is trilinear in index space with centers at integer indices;
a continuous index in `[−0.5, N−0.5]` is inside the extent (between the outermost center and the edge the edge value
is used); outside, rho/T1/T2/Δω = 0. Evaluation at native centers returns stored values exactly. Reconstruction
evaluates the image at `x_n = (n − (Nx−1)/2)·dx`, `y_q = (q − (Ny−1)/2)·dy`.

## 3. Units — v2

| Map | Supported | Default (= v1) | Internal |
|---|---|---|---|
| rho | `percent`, `fraction` | `percent` | `/100`, `×1` (v1 `rho_scale=100`) |
| T1, T2 | `ms`, `s` | `ms` | s (`×1e-3`, `×1`) |
| Δω | `rad/s`, `Hz`, `ppm` | `rad/s` | rad/s (`×1`, `×2π`, `×2π·42.577478e6·B0·1e-6`) |

Positions: mm in the API, metres in the phantom file. B0 in T. **Δω sign**: KomaMRI's — Δω > 0 accumulates transverse
phase `−Δω·t`; values pass through unchanged (measured by the R19.3 test, task 11.7). No T2* or B1 input exists. A
missing T2 is an error (no 1000 fill). Body-model meter heuristic kept (`max|spacing| < 0.1` → spacing and origin
×1000), only in `body_model.py`. `--units-config` YAML `{rho, t1, t2, delta_w}`, keys optional.
Tissue rules: outside extent → dropped (Δω 0); kept iff own interpolated rho > 0 (no voxel masking); rho < 0 → 0 and
dropped; T1/T2 not clipped; kept isochromat with T1 ≤ 0, T2 ≤ 0, NaN or Inf → error naming the map.

## 4. Isochromat methods and references — v2

References (`isochromats.reference`, default `sequence`):
- **sequence**: Reference_Voxel = acquisition voxel `(dx, dy, t)` in the acquisition frame (origin at the slice center,
  axes readout, phase, slice); with margins `margin_mm = [mr, mp, ms]` (default `auto` = `[0, 0, t/2]`) the lattice is extended by `⌈m/d⌉`
  voxels per side (`⌈m/t⌉` slice layers) and each voxel is clipped to the Simulation_Domain (half extents
  `((FOVr+2mr)/2, (FOVp+2mp)/2, (t+2ms)/2)`, inclusive boundary at 1e-9 mm). Voxels are numbered readout-major,
  then phase, then slice; the number is the `cell_id`. A voxel center of the unclipped lattice is
  `((i−(Nx−1)/2)dx, (j−(Ny−1)/2)dy, 0)`, so `regular [1,1,1]` with margin 0 places exactly `Nx·Ny` isochromats on the
  voxel centers.
- **body**: Reference_Voxel = native body voxel of the rho map (the parallelepiped of the body affine, `w = |det A₃|/N_v`
  per sub-position). Voxel centers come from the body affine, so they do not depend on the acquisition rotation;
  sub-positions are generated in body voxel space, mapped to the acquisition frame with `M = Rᵀ A₃` and each
  tested individually against the domain (kept iff inside, boundary inclusive). The retained volume is therefore the
  number of retained sub-positions times their volume, a discrete approximation of the domain volume with an error bounded
  by the Steiner volume of a shell of width √3 d/2 (tested, Property 15). `spacing_mm` uses a fixed lattice of the
  native axes anchored at the body grid center with cells clipped to the body extent. `poisson_disk` and `octree_adaptive`
  are rejected with `reference: body`.

Randomness: `rng = np.random.default_rng([seed, slice_index, method_index])`; qmc engines get `seed=rng`; seed default
`secrets.randbits(32)`, always recorded. Positions depend only on body model, geometry, method parameters and seed.
Methods (list allowed; samples concatenated, each with its own weights):

| Method | Parameters (default, range) | Rule |
|---|---|---|
| `regular` (default `[1,1,1]`) | `subdivisions` ([1,1,1], 1-64) ⊕ `spacing_mm` (1e-3 … extent) | points `((i+½)/a, (j+½)/b, (k+½)/c)` per voxel; with spacing `n = ⌈L/s⌉`, points `center + (i−(n−1)/2)s`, cells clipped, points not moved |
| `stratified` | as regular + `jitter` (1.0, [0,1]) | one point per cell at `cell_center + jitter·(u−½)·cell` |
| `random` | `samples_per_voxel` N (8, 1-4096) | `u ~ U[0,1)³`, N per voxel |
| `halton` | N | one digit-permutation-scrambled Halton(2,3,5) set shared by all voxels (one point per `1/b^m` interval along each axis when `N = b^m`) |
| `sobol` | N | one scrambled Sobol(3) set shared by all voxels (`random_base2` when N = 2^m: a (0,m,1)-net on every axis) |
| `sobol_rotated` | N | the Sobol set with a seeded per-voxel proper cube-symmetry rotation (24 signed permutations, det +1) about the unit-cell center; coordinates kept in `[0, 1)` so a point never leaves its voxel |
| `poisson_disk` | `min_distance_mm` r (1.0, ≤ smallest domain extent) | Bridson 3D (k=30) over the whole domain + fill pass on a lattice of spacing ≤ r: every pair ≥ r apart, every location within 2r of a sample; weights = Voronoi volumes |
| `voxel_center_boundary_refine` | `boundary_samples` n (8, 2-4096) | boundary voxel iff its 8 corner rho contain a value ≤ 0 and a value > 0; interior: center, `w = V`; boundary: center, 6 face, 12 edge, 8 corner points at ±¼ (27 stencil), then Halton(2,3,5); weights = discrete Voronoi fractions of `V` in the voxel metric |
| `adaptive_edge` | `base_samples` (1), `refined_samples` (8, ≥ base), `refine_threshold` τ (0.1, [0,1]) | `C_v = max_m (max−min at the 8 corners)/max_domain(m)`, m ∈ {ρ,T1,T2}, `max_domain(m)` = max over the map's voxel centers inside the domain and the 8 domain corners (0 if the map is 0); refined iff `C_v > τ` |
| `adaptive_rho` | same | `C_v` from ρ only |
| `importance_grad` | same | `C_v = ‖∇ρ(center)‖·‖diag‖/max_domain(ρ)`, central differences over one voxel edge along each voxel axis (`(ρ(c+e/2) − ρ(c−e/2))/e`), `diag` = voxel diagonal vector |
| `octree_adaptive` | `max_cell_mm` E (4.0), `min_cell_mm` e (0.5, ≤ E), τ (0.1) | cubic root cells of edge E tile the domain symmetrically (`n = ⌈L/E⌉` per axis), clipped; a cell splits into 8 while `C_cell > τ` (the edge criterion on 8 corners plus the center) and `edge/2 ≥ e`; one point per leaf at the clipped centroid, `w = V_c`, `cell_id` = depth |

Count-based deterministic methods: 1 sample → voxel center; N > 1 → Halton (2,3,5) indices 1…N with equal weights `V/N`
(index 0, the origin, is skipped). Unused parameters, out-of-range values, `refined_samples < base_samples`,
`min_cell_mm > max_cell_mm` (on the resolved values, so defaults take part) and `spacing_mm` with `subdivisions` are
rejected before any work; `spacing_mm` larger than a domain extent and `min_distance_mm` larger than the smallest extent
are rejected when the domain is known. A method list of K ≥ 2 entries concatenates the sets with every weight × 1/K.
The v2 default (`regular [1,1,1]`) is not numerically equal to v1 sampling.

## 5. Integration_Weight weighting — v2

- Every isochromat carries `weight_mm3 > 0`. Sequence per-voxel methods: `w = V_c/N_v` (clipped voxel volume over its
  sample count). Cell methods (`regular`/`stratified` with spacing, `octree_adaptive`): `w = V_c`. `poisson_disk`:
  discrete Voronoi volume (lattice r/2, cKDTree). `voxel_center_boundary_refine`: deterministic within-cell Voronoi
  quadrature summing to the cell volume. Body reference: `w = V_body/N_v`, no renormalisation.
- Before masking, sequence-reference weights sum to the domain volume (floating point, tested for all 12 methods, three
  settings each, with margins and method lists). After masking only retained tissue counts; surviving samples are never
  renormalised (the retained weights equal the unmasked weights of the retained points). Body-reference conservation is
  approximate at oblique or partial boundaries (the sampled volume is `N_retained · V_sub`, Steiner-bounded).
- **M0 = ρ·w is applied exactly once**, when the phantom HDF5 `rho` field is written (`write_phantom_arrays` in
  `isochromats.py`, stored by `simulation.save_phantom_hdf5`); `IsochromatSet.rho` stays the proton-density fraction.
  For a uniform body the phantom sums to `ρ·V`, so v2 images carry the factor of the reference voxel volume relative to
  v1 (`2.34375² · 5 = 27.466` in the four representative cases, measured). That is a deliberate scientific change.
- The Simulation_Domain and the Voronoi lattices use the same acquisition frame as the phantom (metres in the file).

## 6. Slice_Batch batching — v2

- One Slice_Batch holds every non-empty slice of a run → one Julia process per run. `parallel_slices` only sets the
  Python thread pool for phantom generation/writing.
- D63 (2026-12-11): a run uses every core available to the process unless the user limits them. `execution.cpu_percent`
  (default 100, `--cpu-percent`) is the share of `cpu.available_cpus()` (CPU affinity and container quota, so a 4 vCPU
  Fargate task counts 4, not the host); the Julia thread count and the preparation workers (at most one per slice)
  follow it. `n_threads` and `parallel_slices` stay as optional explicit overrides. The counts are recorded in
  `resolved.execution_workers`. The core count changes nothing scientific: the randomness of a slice depends only on the
  seed and indices, and the simulation differs only by float32 summation order (measured 2e-6 absolute for a peak of
  26.6 between 16 and 4 threads).
- Empty slices (no isochromat after masking) are not simulated; their raw signal is zeros of the encoded shape and they
  are listed in `empty_slices`. All empty → `SimulationError("no isochromats in any slice")`.
- Backend resolution (one function `resolve_julia_backend()`): executable `$CAMRIE_JULIA` else `julia` on PATH;
  project `$CAMRIE_JULIA_PROJECT` else `$JULIA_PROJECT` else `~/.camrie/julia`; every command passes `--project=`.
- Command: `julia --project=P --threads=N --startup-file=no simulate_batch.jl --seq S --batch M --B0 b --out DIR [--gpu]`
  (`simulation.build_batch_command`). No `--fov`, no `--rotation`.
- camrie-tools `simulate_batch.jl` uses public KomaMRI/KomaInterface APIs only (`KomaInterface.read_seq`/`load_phantom`,
  `simulate`, `Scanner`, `get_kspace`, `get_adc_sampling_times`, the Sequence fields; no package outside the Julia project):
  `--gpu` → `using CUDA`, `error("GPU requested but unavailable: …")` if not functional (no CPU fallback); sequence read
  **exactly once per batch** through a counting wrapper (`batch_report.json`: `sequence_loads`, `backend`, `koma_versions`,
  `sequence_sha256`, `threads`, `n_adc`, `sequence_unchanged`, checked by Python); writes `trajectory.npz` (`k` N_adc×3 in
  1/m exactly as `get_kspace` returns it, `t` s), `sequence_events.json` (per block start, duration, gradient peak/area/delay,
  RF peak/delay/center/use, ADC N/T/delay; durations exclude the event delay) and per entry `signal_flat.npz`, `k.npz`
  (profiles × samples, only when every profile has the same length) and `info.json`; the same unmodified `seq` simulates
  every slice and a before/after fingerprint of the object is checked. Phantom HDF5 fields `x,y,z` (m, acquisition frame,
  relative to slice center), `rho` = M0, `t1`, `t2` (s), `dw` (rad/s); no `t2s`. Python reads the report after each batch:
  `sequence_loads != 1`, a different sha256 or backend → `SimulationError`; a nonzero exit → `SimulationError(batch id, exit
  status, last 40 output lines)` or `GpuUnavailableError` with the original text; non-rectangular profiles →
  `UnsupportedAcquisitionError`; no retry, nothing assembled.
- Verified against real Koma (`tests/test_koma_batch.py`): one load per batch, file bytes unchanged, events equal to the
  pypulseq/MTRK content, `trajectory.npz` identical to `get_kspace` of the file in an independent process, ADC instants at
  `delay + (n+½)·dwell`, and the Δω phase `−Δω·(t − t_excitation)` to 0.01 rad (KomaMRI sign: R19.3 confirmed).

## 7. Current reconstruction conventions (D54-D60)

1. Consume the unmodified backend `k` in inverse metres, in acquisition coordinates, with profile-major samples.
   Koma applies receiver phase once before export. Python preserves that complex signal without another correction.
2. Validate finite shapes, exactly Ny profiles, a positive integer readout sample multiple of Nx, unique ky lines,
   constant ky within each profile and constant kz across the acquisition (floating-point tolerance 1e-6 times
   the median ky step). Readout coordinates must be strictly monotonic within each profile. RF/ADC event metadata
   must provide an excitation before the first readout and one excitation frequency. Conventional Cartesian TSE/FSE
   permits multiple readouts per excitation when a native Refocusing event occurs between excitation and first ADC,
   and between every consecutive ADC. No RF-purpose guessing, waveform changes or echo-amplitude normalization is used.
3. Sort lines by actual ky and samples by actual kx, by permutation only. No rounded grid indices, coordinate
   snapping, rescaling, density compensation, RF relabelling, empirical flips or amplitude normalization.
4. Hamming is a separable window in sorted sample order; `none` applies no window. API `apply_hamming` maps to this
   filter; YAML uses `filter`. Nonuniform sample spacing is accepted and reported diagnostically.
5. In `image_oversampling=remove` mode, uniform Cartesian readout oversampling is removed by the D61 spatial-domain
   crop and Fourier re-encoding before image reconstruction. The processed samples and nominal readout coordinates
   are the reconstruction input; the acquired signal and trajectory remain separately preserved. If the readout is
   nonuniform, no mapVBVD-style crop is applied: reconstruct on the requested grid from the actual native coordinates
   and report that removal was unsupported. `retain` uses the full acquired readout on the expanded output grid.
6. Otherwise, at voxel centers x[n], y[q], calculate the normalized Fourier adjoint:
   `I[q,n] = sum(l,m) signal[l,m] exp(+2*pi*i*(kx[l,m]*x[n] + ky[l]*y[q])) / (Nprofiles*Nsamples)`.
   kx may differ between lines. This is an exact inverse only on an orthogonal Fourier grid. Nonuniform sampling
   retains its point-spread effects.
7. Magnitude and optional complex NIfTI share the native acquisition geometry. K-space NIfTI has index geometry;
   `kspace_axes.json` preserves actual sorted coordinates. PNG previews do not alter scientific arrays.
8. Optional `raw_data.npz` uses integer `format_version=1`, complex `[slice,profile,sample]` signal, k, t_adc,
   profile/sample indices, per-slice affines, oversampling, sequence SHA256, encoding and metadata with events and
   resolved settings. It loads with `allow_pickle=False`. It is saved before reconstruction capability rejection.
   `reconstruct_raw` needs no original inputs or Julia and inherits module/filter/complex flags unless overridden.
8. Real validation: `real_direct_01.log` verifies spin-echo units/polarity/refocusing and analytic receiver phases;
   `real_final_01.log` verifies event fidelity, independent backend trajectory extraction and landmark placement.
   The dense genuinely nonuniform Fourier matrix and adjoint identity tests provide independent mathematical checks.
   Historical M2T role-corrected/double-phase results do not validate this implementation.

## 8. Known limitations — v2

- Reconstruction: only Cartesian 2D. Radial, spiral and EPI acquisitions stop with `UnsupportedAcquisitionError`; 3D
  (kz-encoded), native multislice and echo trains are rejected by the trajectory/event capability checks.
- Trajectory: taken from Koma's designed `get_kspace`; refocusing sign handling depends on Koma's RF-use
  classification. MTRK files the KomaInterface loader cannot read remain unrunnable (12 suite sequences).
- Body-reference isochromats: volume conservation is approximate at the domain boundary; `poisson_disk` and
  `octree_adaptive` support the sequence reference only.
- Body models: meter-unit detection is a heuristic kept for historical body models.

## 9. Required KomaInterface.jl changes (not made here, R15.13)

1. Exit non-zero when `--gpu` is requested without a functional backend (today `@warn` + CPU, `simulate.jl:160-167`);
   worked around by the camrie-tools `simulate_batch.jl`.
2. Remove or deprecate `--fov` gradient rescaling (`simulate.jl:46-58`).
3. Save the ADC trajectory (`get_kspace`) and ADC times with `k.npz`.
4. MTRK loader: several events of one action type per block (`mtrk.jl:241`, `only(...)`) and files without readout
   events.
5. Tag releases: local resolved `master` 0.1.6 (tree `ec5114ba…`), Dockerfiles used `v0.2.0`. Pinned to commit
   `778cee8d…` in task 1.11 (§10); a release tag on that commit would allow a version pin instead.
6. **MTRK reader, `readout_os` (found in 11.6, D49):** `mtrk.jl:203` uses `adc.samples` as written and ignores
   `settings.readout_os`; the bundled MTRK files deliver `nP × adc.samples` samples (16384 for 128 × 128), not
   `os · nF` (v1's reconstruction metadata assumed 2×). Camrie_Tools therefore reports `nF_raw = adc.samples` and the effective
   oversampling 1 for MTRK.
7. **MTRK reader, RF amplitude and `use` (found in 11.6, input to M2T):** `mtrk.jl:179-181` scales the RF with
   `dt = duration/N`, while Koma integrates `N − 1` intervals, so the nominal 90°/180° pulses come out at 90.708°/181.415°
   (factor `N/(N−1)` = 128/127). Koma infers `use` from the flip angle (`≤ 90.01°` → `Excitation`, else `Refocusing`), so
   **nominal excitation RF in the affected spin-echo MTRK inputs is labelled `Refocusing`** and `get_kspace` (excitation: reset; refocusing: negate) does
   not reset k at an excitation. The simulated signal is also computed with this flip angle. Camrie_Tools does not
   correct this (no modified sequence content, R9.3); the trajectory used for reconstruction is validated in M2T
   without CAMRIE RF-role classification or a repaired trajectory; inconsistent encoding is rejected explicitly.
8. **Event conventions (informational):** for Pulseq files Koma's RF `delay` includes the first-sample offset of the RF
   time shape (110 µs for a 100 µs delay), its `center` is its own estimate (4.9 µs from pypulseq's), and ADC samples are at
   `delay + (n + ½)·dwell` exactly as Pulseq defines (verified to 1e-9 s); gradient areas agree with pypulseq within 2e-3
   (4e-4 on the readout of the bundled files).

## 10. Backend pin record

Observed 2026-12-03 (`camrie-v2-work\state\environment_20261203-150745.json`): Julia 1.12.6,
KomaMRI 0.10.4, KomaMRICore/KomaMRIBase 0.11.3, KomaInterface 0.1.6 (commit `778cee8d`, tree `ec5114ba…`),
CUDA 6.2.0, in `~\.camrie\julia` and in the default env `~\.julia\environments\v1.12` used by v1 (v1 runs
`julia` without `--project`; the two envs differ in Adapt 4.6.1/4.7.0 and SciMLPublic 1.1.0/1.2.0, D17).

**Pin (task 1.11, R18.12, R18.13, R2.9; recorded 2026-12-03 17:15 before the change).**

| Item | Value |
|---|---|
| Component | KomaInterface.jl (`https://github.com/cloudmrhub/KomaInterface.jl.git`) |
| Reason | Symbolic references: the local project tracks branch `master` and the Dockerfiles track tag `v0.2.0` (a different commit), so the Julia_Backend, Installer and images are not guaranteed to run the same source. Selected candidate (a) in task 1.10 (D14). No error observed; KomaMRI stays 0.10.4. |
| Old: `~\.camrie\julia` Manifest | `repo-rev = "master"`, resolved to 0.1.6, commit `778cee8db4b67cb55d6c337627fb9e6d1ec1912e`, tree `ec5114babc5fd1248e416768070601abc414610c` |
| Old: Installer default (`_julia.py`) | `DEFAULT_BRANCH = "master"` → `Pkg.PackageSpec(url=…, rev="master")` |
| Old: `DockerfileFargate`, `DockerfileGpu` | `camrie-install-julia … --branch v0.2.0` (commit `f932f4f4…`, tree `6b26808b…`) |
| New (all four) | exact commit `778cee8db4b67cb55d6c337627fb9e6d1ec1912e` (KomaInterface 0.1.6, tree `ec5114ba…`) |
| Method (local) | Text edit of only the `[[deps.KomaInterface]]` `repo-rev` line, then `Pkg.instantiate()` without resolve (D15: `Pkg.add` with `PRESERVE_ALL` fails in the resolver). Backup `camrie-v2-work\backups\julia_camrie_pre_1.11\`. |
| Method (Installer, Docker) | Installer default rev = the commit; Dockerfiles pass `--branch <commit>` to the same installer (`Pkg.add(PackageSpec(url, rev=<commit>))`). Images not built in 1.11. |
| R18.13 class | `~\.camrie\julia`: symbolic → immutable reference to the identical source and graph (tree unchanged). Dockerfiles: source changes from v0.2.0 to 778cee8d (verified equivalent in 1.10 except `rescale_fov!`, D14). |
| Not changed | Default env `~\.julia\environments\v1.12` (v1 pipeline keeps using it until v2 `simulation.py` passes `--project`; transitional, D18). |

**New pin (2026-12-31).** KomaInterface 0.2.1, commit `af1084802c5a4afab3cae14ee8e15f23b6b9a3a6` (tree `7515702c…`, branch `dev-v2`, built on the `mtrkcorr` branch of the sequence developer); KomaMRI 0.15.0, KomaMRIBase 0.15.2, KomaMRICore 0.14.0, KomaMRIFiles 0.12.0, KomaMRIPlots 0.14.1, CUDA 6.2.0. The installer sets all of them in one step and switches off KomaMRI's precompile workload, which can crash the installation. The app images pin camrie-tools by commit and take the backend from it.

## 11. Legacy_Parameter table — v2

Matching is case-insensitive at any nesting level of API, YAML and CLI-derived input. Every match is rejected with an
error naming the parameter and its replacement; nothing is translated. `normalize_spin_methods` does not exist.

| Removed | Replacement named in the error |
|---|---|
| `spin_factor`, `spin_axes`, `isotropic_spin_mm` | `isochromat_method` + `method_parameters.subdivisions` / `spacing_mm` |
| `spins_per_voxel` (additive) | `method_parameters.samples_per_voxel` (not additive, no equivalence) |
| `spin_method`, `spin_methods`, method `source_voxel_sampling`, references `hybrid`/`uniform`/`uniform_grid` | `isochromat_method` / `isochromat_reference` |
| `slice_padding` | `margin_mm` |
| `t2star_factor`, `simT2s`, `t2s_path`, `t2star_path`, `b1_path`, `b1_map` | none |
| `configure_sequence`, `output_grid`, `seq_fov_mm` | none (`fov_mm` is descriptive only) |
| `rho_scale`, `t1_scale`, `t2_scale` | `units` |
| `remove_os`, `dc_correction`, `flip_phase_override`, `phase_reorder_override`, `export_dicom`, `use_hdf5` | none |
| `final_nifti_path` | `output_dir` |
| YAML key `apply_hamming` | `filter` |

**Spin-factor and extra-spin settings have no v2 equivalent.** `spin_factor`, `spins_per_voxel`, `spin_axes`,
`isotropic_spin_mm` and `slice_padding` controlled the v1 lattice and its extra spins; v2 samples with the Sampling_Methods
(section 4), whose subdivisions, sample counts and margins mean something different (a method `subdivisions` is not a
spin factor, `samples_per_voxel` is not additive, `margin_mm` is not a padding fraction). The Payload_Generator
(`SUITE\cases.py`) therefore no longer writes them (task 5.9) and the app rejects a payload that contains them.

## 12. Decisions under R22.12

- 2026-12-04 (D34): `errors.py` is a leaf module that every module may import, because `reconstruction/*` may import
  only `geometry` but its error must derive from `CamrieError`.
- 2026-12-04 (D35): until tasks 6.2, 8.x and 10.1 the public `run_pipeline` drove the retained Phase 1 internals through
  a staged bridge that rejected every v2 control without a Phase 1 equivalent. Temporary, not releasable.
  **Removed in task 8.1** (the `CAMRIE_STAGED_REFERENCE_RUN` mechanism no longer exists). **Removed in task 10.1:**
  `_configure_sequence`, `sequence_matrix.py` and `_affine_for_matrix`. The only retained v1 pieces are the Koma call
  (11.1) and the reconstruction with `sequence.staged_reconstruction_hints` (14.x).
- 2026-12-04 (D46; superseded by D61 for Pulseq readout inference): task 10.1 module-level decisions. (a)
  `read_sequence_params` returns `nF, nF_raw, nP, oversampling, fov_mm, slice_thickness_mm, duration_s, n_adc, tr_s,
  te_s, source, missing` and readout-analysis provenance; unencoded values are not reported as file-encoded.
  (b) The original decision treated Pulseq readout oversampling and `nF` as missing; D61 permits a trajectory-derived
  estimate only when ADC counts and physical readout evidence are consistent, and keeps the source marked `trajectory`.
  The former square-matrix heuristic remains prohibited. (c) `resolve` performs the conflict and missing-quantity checks for
  every route (API, YAML, CLI) and reads the file once (cached by path, mtime and size). (d) The v1 orientation
  readers survive only as `staged_reconstruction_hints` (orientation, ETL, oversampling heuristic) for the retained v1
  reconstruction and are deleted with it in 14.x; `sequence_report.json` is written as the native-mode record.
- 2026-12-04 (D47): R9.7 evaluation of the CAMRIE_App prototypes, no change adopted. (1) `camrie_patch` (a per-file
  table of `ro_sign`/`flip_phase` for 7 MTRK files plus a `sitecustomize` monkeypatch of `read_mtrk_params`): class
  *interpretation (orientation)*, but the values were chosen from the baseline labels of the same cases (in-sample, README
  and `check_rule.py`: no gradient-sign rule matches, 3/10) and no named passing test could justify them; not adopted.
  v2 takes orientation from the trajectory (M2T, 14.x). (2) `survey_mtrk.py`, `check_rule.py`,
  `mtrk_gradient_survey.md`: analysis only (information; they motivate including the gre2d, se2d and spoiled-GRE MTRK files
  in the M2T point-source checks). (3) The app's MTRK edit feature (`seq_edits`/`edited`, TR, TE and
  frequency-oversampling changes written to a *copy* of the uploaded file): class *physics* (it changes the protocol on
  explicit user request); it stays an app feature outside `camrie_tools`, which reads the resulting file as written and
  never writes one (tested: no sequence-writing code exists, bytes and mtime are unchanged).

## 13. Sequence interpretation — v2 (`sequence.py`)

| Quantity | Pulseq `.seq` | MTRK `.mtrk` |
|---|---|---|
| `fov_mm` | `[DEFINITIONS] FOV` (m → mm), scalar means square | `infos.fov` (mm), scalar means square |
| `slice_thickness_mm` | `SliceThickness`, else the third `FOV` element | `infos`/`settings` key, else the excitation RF `thickness` |
| `nF_raw` | largest ADC `num_samples` (file) | `adc.samples` (file): the samples per ADC event that Koma simulates |
| `nP` | number of ADC events (derived) | `infos.pelines` (file) |
| `nF`, `oversampling` | explicit matrix/oversampling definitions when present; otherwise trajectory-derived only when ADC and physical readout evidence are consistent | `nF = adc.samples`; effective `oversampling = 1` (backend): `settings.readout_os` is not applied by KomaInterface (§9 item 6) |
| `n_adc` | sum of the ADC `num_samples` (derived) | `nP · adc.samples` (derived) |
| `duration_s` | sum of the block durations | missing |
| `tr_s`, `te_s` | `TR`/`TE` definitions if present (file), else the first two excitation RF centers (TR) and the first following ADC center minus the first excitation center (TE) (derived) | only keys whose name carries the unit (`tr_ms`, `te_us`, `tr_s`, …); no unit is assumed |

An excitation is an RF with `use = excitation` when the file declares it. No flip-angle classification is performed
by this reader. Without declared purpose, derived TR/TE are unavailable unless explicitly encoded as definitions.
Unreadable input raises `SequenceError(file, reason)`; there is no fallback parser. `source` is `file`, `derived` (computed from
encoded values) or `missing`; `missing` lists the `None` quantities. A supplied matrix (exactly), FOV or thickness
(0.01 mm) that differs from an encoded value is rejected naming both values; a required quantity (matrix, `fov_mm`,
`slice_thickness_mm`) that is neither encoded nor supplied is rejected naming it; supplied descriptive metadata fills only
a missing quantity and never changes the Encoding. `sequence_report.json` = `{"mode": "native", "file", "sha256",
"encoding": {quantity: {"value", "source"}}}` for `nF, nP, oversampling, fov_mm, slice_thickness_mm, n_adc`.


### D59 ? Raw reconstruction defaults (2026-12-05)
Omitted reconstruction module, filter and complex-export options inherit the archived resolved configuration. Explicit API/CLI options take precedence; --no-save-complex explicitly disables complex output. Legacy archives lacking saved options retain cartesian2d/Hamming/magnitude defaults.


### Current module inventory (recovery, 2026-12-05)

| Module | Responsibility |
|---|---|
| `__init__` | installed version |
| `errors` | explicit scientific/configuration error types |
| `configuration` | one schema, precedence, units/options validation, resolved YAML |
| `body_model` | NIfTI maps, coordinate/unit conversion, tissue interpolation |
| `geometry` | LPS acquisition prescription, affine/slice centers, verified NIfTI export |
| `isochromats` | supported sampling methods and integration weights |
| `sequence` | unchanged sequence interpretation and provenance |
| `simulation` | shared backend selection, phantom serialization, one batch subprocess |
| `simulate_batch.jl` | unmodified Koma sequence, trajectory/events and receiver-demodulated samples |
| `reconstruction.__init__` | supported reconstructor registry |
| `reconstruction.cartesian2d` | acquisition validation and actual-coordinate normalized Fourier adjoint |
| `reconstruction.raw` | portable versioned NPZ serialization/validation |
| `pipeline` | composition of scientific modules and independent raw reconstruction |
| `cli` | run/reconstruct command-line interface |
| `_julia` | dependency query and pinned installer with no-op matching path |
| `_installation_check` | package/backend location, version and import diagnostics |
| `_reconstruction_smoke` | public-API standalone scientific smoke and independent raw round trip |

App retrieval, AWS and frontend code are not package dependencies. The wheel portability check rejects their imports.

## Historical reconstruction specification (withdrawn 2026-12-05)

The following text is retained as historical evidence only. D54-D60 and current section 7 supersede it.

### Historical section 7. Reconstruction conventions — v2 (`reconstruction/cartesian2d.py`)

1. Count check: `n_profiles·n_samples = oversampling·Nx·Ny` per slice (oversampling from the file, else measured as
   `1/(Δkx·FOVr)`, integer within 1e-3, source `trajectory`).
2. Cartesian check from the RF/ADC event structure and k: one profile per ky line, ky constant per profile
   (< 1e-3·Δky), kz constant, kx uniform within 1e-3, exactly Ny lines on a uniform Δky grid, same kx set per line;
   otherwise `UnsupportedAcquisitionError` (non-Cartesian / EPI / multi-echo line sharing / 3D).
3. Assembly by trajectory: line = `round((ky − ky_min)/Δky)`, samples by ascending kx → `K[Ny, Nx_raw]`. No polarity
   flags, no ky heuristics, no TSE normalisation.
4. Filter `hamming` (default; `K *= hamming(Ny)⊗hamming(Nx_raw)`) or `none`. API `apply_hamming: bool` maps to it;
   YAML key `filter`, `apply_hamming` in YAML rejected.
5. Exact DFT at voxel centers: `I = (1/(Ny·Nx_raw))·E_y K E_xᵀ`, `E_x[n,m] = exp(+i2π kx_m x_n)` (inverts Koma's
   `e^{−i2πk·x}`); evaluating only the Nx prescribed centers is the oversampling crop. Complex until export.
6. Outputs: `reconstruction.nii.gz` (float32 magnitude), `reconstruction_complex.nii.gz` (complex64, `save_complex`),
   `kspace.nii.gz` (complex64 `[N, Ny, Nx_raw]`, frequency data, k axes in metadata), `recon_{k:03d}.png` (`flipud`
   for display only), `raw_data.npz` (`camrie-raw/1`, self-contained; keys `signal, k, t_adc, profile_index,
   sample_index, affines, oversampling, sequence_sha256, encoding, metadata`). `reconstruct_raw` reproduces the image.
- **Trajectory gate (M2T, R15.17)**: `cartesian2d` uses Koma's `get_kspace` trajectory only after the M2T checks
  (units 1/m, acquisition frame, ADC alignment and dwell offset, polarity/refocusing with point sources, asymmetric
  phantom) pass; results are recorded here. Until then the trajectory source is not `koma`. On failure: k derived
  from gradient waveforms at the ADC times (no heuristics), recorded as `gradient_fallback`.
  M2T record (2026-12-04, TEST_RESULTS #115, `tests/test_trajectory_koma.py`, 47 passed): **source = `k_roles`**, not
  Koma's `k`. `k` is in 1/m (no 2π; a 2π or 1e-3 factor fails the point-source fit), frame = acquisition (readout x, phase
  y, slice z), ADC sample n at `delay + (n+½)·dwell`, trajectory rows profile-major in acquisition order, k reset at the
  excitation and negated at refocusing. With the true signs the forward-model residual is 0.001–0.040 for the 7 gating
  sequences (pd_seq, pd_mtrk, gre_seq, se2d_seq, gre2d_seq, spoiled_mtrk, ismrm_cart) and 0.54–0.61 for every flipped
  variant; each source peaks in its nearest voxel. Koma's own `get_kspace` fails for `pd_mtrk` (every MTRK RF is labelled
  Refocusing, §9 item 7), hence `k_roles` (flip-angle RF roles on a copy; sequence and KomaInterface unmodified). The
  gradient-integration fallback of the design was therefore not needed beyond this role correction.
- **Cartesian acceptance (R22.12, D51–D52)**: the actual per-sample kx and per-line ky are used (`exact_dft_lines`); nothing is
  snapped, dropped or modified. Support is decided by the structure, not by one tolerance: one ky line per profile on a
  uniform grid (5 % of the step), constant kz (0.05 1/m), strictly monotonic readout in acquisition order, interior kx
  steps within 5 % and equal across profiles, one readout per excitation (EPI is rejected from this event structure,
  because its ky lines alone form a valid grid). Only the first and last kx step may deviate, up to 10 % (internal
  constant): the pd_seq, gre_seq and gre2d_seq readouts have the last ADC sample about 1 µs on the gradient ramp (−1/16 of
  a step, every profile). A deviation above 1 % is reported in `sequence_report.json` (`readout_endpoint_deviation`) and
  warned (`AdcRampOverlapWarning`). se2d_mtrk (kz varies within a profile) and se2dms_mtrk (native multislice) are rejected.
- Sequence interpretation: no fallback parser; quantities not encoded return `None` with `source ∈ {file, derived,
  missing}`; matrix, `fov_mm`, `slice_thickness_mm` missing everywhere → rejection before simulation.
  `sequence_report.json` = `{"mode": "native", "file", "sha256", "encoding"}`; no code writes sequence files.


## D60: conventional Cartesian TSE/FSE and final local validation (2026-12-06)

The user's clarification supersedes any blanket one-ADC-per-excitation restriction. Multiple refocused echoes are
supported where the unmodified native trajectory meets the existing Cartesian 2D requirements. Each echo of a
multi-ADC train must have a preceding native Refocusing event. Preserve measured echo-dependent complex signal,
RF waveforms and trajectory; no empirical amplitude normalization or upstream/sequence repair.
Real T1/T2 ETL-4 tests pass, along with independent complex echo-dependent mathematical tests. Four additional
native TSE files fail unchanged kz checks and remain documented individually for separate investigation.
See camrie-tools/docs/TSE_VALIDATION.md and KOMA_INTERFACE_ISSUES.md. Original regression remains preserved.

Final task execution states are authoritative in camrie-tools/IMPLEMENTATION_STATUS.md; earlier planning checkboxes
remain historical. Final tests: 274 fast passed, 5 gated skips; all 12 real slow tests passed separately; 23 app tests
passed; frontend build/typecheck and isolated standalone wheel/raw replay passed. Full 107-case comparison retains
43 unchanged, 3 improved and 61 named unsupported outcomes, including every historical PASS. The original 21 sequence
acceptance states and numerical operator are unchanged by the TSE fix. No repeated full simulation was necessary.
All work remains uncommitted on dev-v2. GPU/container/cloud execution and publication are not claimed.
