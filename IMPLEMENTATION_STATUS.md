# IMPLEMENTATION_STATUS — CAMRIE v2

## Resume (post-delivery oversampling follow-up; read first)

- Updated 2026-12-06. Local approved v2 implementation and validation complete. All three repositories remain
  dev-v2; no commit, push, tag, publication or deployment. Final delivery report: WORK/completion_report_v2.md.
- Follow-up updated 2026-12-11: the acquisition matrix is no longer an input anywhere (D62); `Ny`/`Nx` and the
  readout oversampling are read from, or inferred from, the sequence. See the 2026-12-11 section below.
- Follow-up updated 2026-12-10: image readout-oversampling removal now reconstructs from the mapVBVD-style
  spatially cropped and re-encoded k-space; raw data and acquired/exported k-space remain unchanged. The
  focused oversampling suite passed (16 tests), sequence inference selectors passed (2), and the sequence
  configuration check passed (1). The full fast and slow suites have not been rerun after this follow-up.
- Final diff review removed a duplicate helper definition and made the image report note reflect the actual
  removal/fallback path. The oversampling suite passed again after review. Evidence logs:
  `WORK/logs/20261210_1157_image_os_path_repro.log`
  (expected pre-fix failure), `WORK/logs/20261210_1200_image_os_implementation.log`,
  `WORK/logs/20261210_1202_readout_oversampling.log`, `WORK/logs/20261210_1202_sequence_inference.log`,
  `WORK/logs/20261210_1212_sequence_configuration.log`, and final post-review
  `WORK/logs/20261210_1225_readout_oversampling_final.log`. No commit or push; CAMRIE-app was not modified.
- Conventional Cartesian TSE/FSE restored using native refocusing events and unchanged trajectory validation.
  Two real T1/T2 ETL-4 simulations pass; complex/magnitude raw replay bit-identical; echo-dependent signal preserved.
  Four additional TSE files have incompatible native kz and require separate investigation, not sequence repair.
- Final fast suite: 274 passed, 5 gated skips, 12 slow deselected, 3 property subtests. All 12 real slow tests passed
  separately. Application: 23 passed. Frontend typecheck/build/payload checks passed. Failures retained in TEST_RESULTS.
- Frozen full regression: 107 cases, 46 PASS / 61 named unsupported; comparison 43 unchanged / 3 improved /
  61 unsupported, zero supported regressions. All 49 historical PASS now unsupported remain visible. No conventional
  TSE exists among those 21 original sequence inputs; their native acceptance is unchanged after the TSE correction.
- Final standalone wheel build/install and raw reconstruction pass outside checkout with app/cloud imports and
  subprocesses forbidden. Source/resources match. Real standalone smoke previously passed in 201.10s, exit 0.
- Integrity: 1300 protected files, 52 external sequence entries and 30 inspected native inputs unchanged;
  original HEADs/protected branches unchanged. Final source/Git records and per-criterion index under WORK/state,
  WORK/review/criterion_review.json. Full deterministic HTML report under WORK/comparison_final_recovery_a.
- Known limits remain in KOMA_INTERFACE_ISSUES.md. No backend fixes, RF-purpose guessing, waveform changes,
  amplitude normalization or empirical reconstruction correction. CPU local validation only; GPU/container/cloud
  execution not claimed. Container declarations use the future unpublished v2.0.0 ref.
- WORK denotes the separately retained local camrie-v2-work evidence directory. Use existing conda koma environment.
- Julia 1.12.6; KomaMRI 0.10.4; KomaInterface 0.1.6 commit 778cee8db4b67cb55d6c337627fb9e6d1ec1912e.

---

## Task list

### Current release-blocker register (2026-12-05 recovery)

| Item | Current disposition | Evidence / remaining action |
|---|---|---|
| B1 installation and platform behavior | Resolved for local CPU installation | Pinned installer no-op, real installation check, standalone wheel imports and raw reconstruction. Container builds remain unexecuted; publication requires the future v2.0.0 ref. |
| B2 former grid mismatch | Explained; no sequence repair | Both 768-sample multislice cases in the fresh full run report actual nonconstant ky within a profile. The strict Cartesian capability check preserves the reason. |
| B3 errors hidden by application packaging | Resolved | App tests and real unsupported regression cases retain the specific UnsupportedAcquisitionError and failure manifests. |
| B4 legacy reconstruction hints | Resolved | D54-D58 remove k_roles, flip guesses and duplicate receiver-phase correction. Real trajectory/phase and independent Fourier tests pass. |
| B5 physical signal scaling | Resolved; all 46 image comparisons reviewed | Isochromat weights are physical mm^3; initial magnetization is rho times weight; reconstruction divides by acquired sample count. No empirical amplitude normalization. Comparison reports scale diagnostically. |
| B6 local/container configuration differences | Resolved for reviewed declarations | Local Python/Julia/pins verified. GPU builder uses python3; runtime package version asserted. GPU execution and cloud deployment have not been performed. |
| Final validation | Complete | Frozen 107-case suite, real TSE supplement, deterministic full comparison, final wheel and acceptance records. |
| Nonfinite rho input | Resolved; tests pass | Reject NaN before positive-density selection; full-regression body maps are finite and match baseline checksums. |

These entries replace obsolete blocker assumptions without deleting their historical evidence below.

Status ∈ {not started, in progress, blocked, done}. `*` = optional test task.

| ID | Task | Status |
|---|---|---|
| 1 | Phase 0 — Git safety, environment record and Fresh_Baseline | done (preserved Phase 0 evidence and recovery integrity checks) |
| 1.1 | Write the Starting_State_Record and Backups for all three repositories | done |
| 1.2 | Create or switch to `dev-v2` in each repository without changing local work | done |
| 1.3 | Record the environment and compare the installed package with the local repository | done |
| 1.4 | Add Run_Location separation to the orientation suite and create the WORK run tools | done |
| 1.5 | Run the Fresh_Baseline into `RL(baseline)` | done |
| 1.6 | Write the baseline provenance record and freeze the tier C case list | done |
| 1.7 | Make the historical baseline copy | done |
| 1.8 | Refresh the editable install and install only the missing dependencies | done |
| 1.9 | Create the Progress_Records in camrie-tools | done |
| 1.10 | Evaluate the KomaInterface.jl candidates in throwaway Julia projects | done |
| 1.11 | Pin the selected KomaInterface.jl version in the Julia project, Installer and both Dockerfiles | done |
| 1.12* | Write the pin-consistency test | done |
| 1.13* | Write unit tests for the Run_Location resolver and summarize.py | done |
| 1.14 | Verify the backend pin and conditionally rerun the full suite | done |
| 2 | Checkpoint — Phase 0 complete | done (checksums re-verified in 1.14, TEST_RESULTS #55; recovery check 2026-12-04: three repos on dev-v2, HEADs unchanged, nothing committed) |
| 3 | Phase 1 — Structural refactor without numerical change | done (preserved structural-equivalence records) |
| 3.1 | Build the structural-equivalence harness and capture the v1 outputs | done (D24; TEST_RESULTS #57–#60) |
| 3.2 | Move the sequence readers into `sequence.py` | done (D25; TEST_RESULTS #61–#64) |
| 3.3 | Move the geometry code into `geometry.py` | done (D26; TEST_RESULTS #65?#68) |
| 3.4 | Move tissue-map reading and interpolation into `body_model.py` | done (D27; TEST_RESULTS #69-#71) |
| 3.5 | Move lattice and sample extraction into `isochromats.py` | done (D28) |
| 3.6 | Move phantom writing and Julia execution into `simulation.py` | done (D29; TEST_RESULTS #76–#78) |
| 3.7 | Move reconstruction into `reconstruction/cartesian2d.py` | done (D30; TEST_RESULTS #79–#80) |
| 3.8 | Create `pipeline.py` and apply the v2 names and version | done (D31; TEST_RESULTS #81–#82) |
| 3.9 | Switch every importer to `camrie_tools.pipeline` | done (D32; TEST_RESULTS #83) |
| 3.10 | Delete the v1 files from camrie-tools | done (D33; TEST_RESULTS #84–#85) |
| 3.11* | Write the import-graph and removed-module tests | done (TEST_RESULTS #86) |
| 3.12 | Validate the end of Phase 1 | done (TEST_RESULTS #87–#88; `RL(v2_phase1)` identical to Fresh_Baseline) |
| 4 | Checkpoint — Phase 1 complete | done (harness identity recorded for 3.2–3.10, all repos on `dev-v2`, HEADs unchanged, nothing committed, 1300 protected files unchanged) |
| 5 | Phase 2.1 — Configuration schema, v2 API, CLI and app call site | done (D34–D36) |
| 5.1 | Implement the Configuration_Schema in `configuration.py` | done (D34; hooks pending: Affine checks 6.1, units 7.1, method extents 8.x, encoded geometry 10.1 — encoded-geometry equality is already enforced in the staged `run_resolved`) |
| 5.2* | Write property test for the resolved configuration round trip | done (TEST_RESULTS #89) |
| 5.3* | Write property test for legacy-parameter rejection | done (TEST_RESULTS #89; the app payload part is added in 16.4) |
| 5.4* | Write property test for method normalization | done (TEST_RESULTS #89) |
| 5.5 | Implement the v2 `run_pipeline` signature and orchestration order | done (D35; staged bridge, TEST_RESULTS #90; README signature section still to write in 5.10) |
| 5.6 | Implement `camrie run` in `cli.py` | done (D34; `camrie` entry point added, editable reinstall) |
| 5.7 | Write property test for interface equivalence and precedence | done (TEST_RESULTS #89) |
| 5.8 | Write property test for invalid-input rejection | done (TEST_RESULTS #89; unit, method-parameter and missing-quantity mutations are added in 7.3, 8.17 and 10.5) |
| 5.9 | Switch the CAMRIE-app call site and the Payload_Generator to v2 arguments | done (D36; TEST_RESULTS #91) |
| 5.10 | Verify step 2.1 | done (TEST_RESULTS #92; `RL(v2_2_1)` 4/4 PASS, bitwise identical to Fresh_Baseline) |
| 6 | Phase 2.2 — Geometry, Affine validation and NIfTI export | done (D37) |
| 6.1 | Implement Affine validation and prescription geometry in `geometry.py` | done (D37; TEST_RESULTS #93) |
| 6.2 | Implement atomic NIfTI export on the native acquisition grid | done (D37; TEST_RESULTS #94) |
| 6.3 | Write property test for LPS/RAS and NIfTI round trip | done (TEST_RESULTS #93) |
| 6.4 | Write property test for Affine validation | done (TEST_RESULTS #93) |
| 6.5 | Write property test for the normal prescription convention | done (TEST_RESULTS #93) |
| 6.6 | Write property test for slice stacking and order | done (TEST_RESULTS #93) |
| 6.7 | Write property test for matrix order | done (TEST_RESULTS #93; app part in `test_app_geometry.py`) |
| 6.8 | Write property test for export guards and distortion detection | done (TEST_RESULTS #93) |
| 6.9 | Write the R19.6 orientation example tests | done (TEST_RESULTS #93; the gated `EndToEndOrientationTests` is superseded, see D37) |
| 6.10 | Verify step 2.2 | done (TEST_RESULTS #94; `RL(v2_2_2)` 4/4 PASS, bitwise identical to Fresh_Baseline) |
| 7 | Phase 2.3 — Body model units, Δω and tissue rules | done (D38) |
| 7.1 | Implement units, Δω and tissue evaluation in `body_model.py` | done (D38) |
| 7.2 | Write property test for tissue evaluation at the isochromat position | done (TEST_RESULTS #95) |
| 7.3 | Write the tissue-rule, Δω-absent and unit-rejection tests | done (TEST_RESULTS #95) |
| 7.4* | Write property test for unit conversion | done (TEST_RESULTS #95) |
| 7.5 | Verify step 2.3 | done (TEST_RESULTS #96; `RL(v2_2_3)` 4/4 PASS, 1 bitwise identical, 3 changed by the intended smoothing removal) |
| 8 | Phase 2.4 — Isochromats: references, margins, weights and the 12 Sampling_Methods (ends with M2a) | done (8.18* optional, not written) |
| 8.1 | Implement the isochromat framework, both references and the `regular` method | done (D39–D41, TEST_RESULTS #97) |
| 8.2 | Write property test for voxel-center placement | done (TEST_RESULTS #98, Property 8) |
| 8.3 | Write property test for domain extents, containment and margin invariance | done (TEST_RESULTS #98, Property 12) |
| 8.4 | Write property test for the regular lattice | done (TEST_RESULTS #98, Property 13) |
| 8.5 | Write property test for the body reference | done (TEST_RESULTS #98, Property 23) |
| 8.6 | Write property test for single application of the weight | done (TEST_RESULTS #98, Property 22) |
| 8.7 | Implement `stratified`, `random`, `halton`, `sobol` and `sobol_rotated` with seeded randomness | done (D42, TEST_RESULTS #97) |
| 8.8 | Write property test for per-voxel sample counts and containment | done (TEST_RESULTS #98, Property 14) |
| 8.9 | Write property test for seed determinism and recording | done (TEST_RESULTS #98, Property 19) |
| 8.10 | Implement `poisson_disk` | done (D43, TEST_RESULTS #97) |
| 8.11 | Write property test for Poisson-disk sampling | done (TEST_RESULTS #99, Property 16) |
| 8.12 | Implement `voxel_center_boundary_refine`, `adaptive_edge`, `adaptive_rho` and `importance_grad` | done (D44, TEST_RESULTS #97) |
| 8.13 | Write property test for the adaptive refinement rule | done (TEST_RESULTS #99, Property 18) |
| 8.14 | Implement `octree_adaptive` | done (D44, TEST_RESULTS #97) |
| 8.15 | Write property test for the octree structure | done (TEST_RESULTS #99, Property 17) |
| 8.16 | Write property test for volume and magnetization conservation | done (TEST_RESULTS #99, Property 15) |
| 8.17 | Extend the Property 4 test with method-parameter mutations | done (TEST_RESULTS #100) |
| 8.18* | Write property test for independence from sequence timing | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 8.19 | Run milestone M2a | done (D45, TEST_RESULTS #102–#104) |
| 9 | Checkpoint — Milestone M2a complete | done (2026-12-04; fast suite 176/2/6, app 20, landmark 2/2; TOOLS `efbb618a`, APP `3b3a77db`, WEBGUI `8cb8c03b` on `dev-v2`, equal to `main`/`main`/`camrie-core`, 0 commits ahead) |
| 10 | Phase 2.5 — Sequence interpretation without defaults or rewriting | done (D46, D47) |
| 10.1 | Rewrite sequence interpretation in `sequence.py` | done (D46, D47, TEST_RESULTS #105) |
| 10.2 | Write the Pulseq and MTRK interpretation tests | done (TEST_RESULTS #106) |
| 10.3 | Write the `read_sequence_params` equivalence test against v1 | done (TEST_RESULTS #106) |
| 10.4 | Write the missing-quantity fixture tests | done (TEST_RESULTS #106) |
| 10.5 | Extend the Property 4 test with the missing-quantity mutation | done (TEST_RESULTS #106) |
| 10.6 | Verify step 2.5 | done (TEST_RESULTS #107; `RL(v2_2_5)` 4/4 PASS, bitwise identical to `RL(v2_8_1)`) |
| 11 | Phase 2.6 — Simulation: `simulate_batch.jl` wrapper and batching | done except optional 11.8* |
| 11.0 | Validation levels and Reduced_Suite_Manifest | done (D48, TEST_RESULTS #108) |
| 11.1 | Write the camrie-tools `simulate_batch.jl` | done (TEST_RESULTS #109, #111) |
| 11.2 | Rework `simulation.py` around the new wrapper | done (TEST_RESULTS #110, #112) |
| 11.3* | Write property test for batching | done (TEST_RESULTS #110) |
| 11.4* | Write stub-runner tests for GPU-unavailable and Julia-failure handling | done (TEST_RESULTS #110) |
| 11.5 | Write the real-Koma batching test | done (TEST_RESULTS #111) |
| 11.6 | Write the real-Koma sequence immutability tests | done (TEST_RESULTS #111; findings D49, D50) |
| 11.7 | Write the real-Koma Δω phase-slope test | done (TEST_RESULTS #111; sign −Δω·t confirmed) |
| 11.8* | Write the cross-interface raw-signal equality test | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 11.9 | Verify step 2.6 | done (TEST_RESULTS #112, `RL(v2_2_6)` 4/4 PASS) |
| 12 | Phase 2.6 (continued) — Exact DFT core on synthetic k-space | done (D55 supersedes D51/D52 restrictions; independent nonuniform adjoint verified) |
| 12.1 | Implement the DFT core in `reconstruction/cartesian2d.py` | done (actual-coordinate normalized adjoint; D55) |
| 12.2 | Write property test for reconstruction inversion | done (TEST_RESULTS #113) |
| 12.3 | Write property test for point-source placement | done (TEST_RESULTS #113) |
| 13 | Milestone M2T — Trajectory validation gate with real Koma | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 13.1 | Write the real-Koma trajectory validation tests | done (`tests\test_trajectory_koma.py`) |
| 13.2 | Run M2T and record the gate | done (2 real trajectory/receiver-phase tests; real_direct_01.log) |
| 13.3 | Implement the gradient-derived trajectory fallback if any M2T check failed | done (fallback withdrawn by D54; no RF-role repair; unsupported encoding rejected) |
| 13.4 | Write the trajectory-gate test | done (unmodified backend k and exactly-once receiver phase verified) |
| 14 | Phase 2.7 — Reconstruction rewrite and Raw_Data_File (ends with M2b) | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 14.1 | Rewrite `cartesian2d` as the trajectory-based Reconstructor | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 14.2 | Write property test for filter semantics | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 14.3 | Write property test for sample-count and Cartesian checks | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 14.4 | Implement the NPZ Raw_Data_File, `reconstruct_raw` and `camrie reconstruct` | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 14.5 | Write property test for the raw data round trip | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 14.6 | Write the real-Koma reconstruction-from-raw test | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 14.7 | Write the real-Koma landmark geometry tests | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 14.8 | Run milestone M2b | done (fast/real tests plus 16-case reduced regression; 7 PASS, 9 explicit unsupported) |
| 15 | Checkpoint — Phase 2 complete (M2a, M2T, M2b) | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 16 | Phase 3 — CAMRIE-app migration, Payload_Generator and frontend | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 16.1 | Complete the `app.py` migration | done (final_consumer_comparison.log and real application ZIP) |
| 16.2 | Delete the app's v1 copies and pin camrie-tools v2 in every dependency declaration | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 16.3 | Update the CAMRIE-app tests to the v2 API and run them | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 16.4* | Write new app tests for legacy rejection, missing T2, Δω and complex packaging | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 16.5 | Run `local_test.py` end to end | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 16.6 | Verify the Payload_Generator output and the Historical_Payloads | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 16.7 | Remove the legacy controls from CAMRIE_Webgui | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 16.8 | Verify the CAMRIE_Webgui type check, build and payload shape | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 16.9 | Verify Phase 3 | done (fast/app tests and fresh reduced regression) |
| 17 | Checkpoint — Phase 3 complete | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 18 | Phase 4 — Installer, Installation_Check, Smoke_Test and packaging | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 18.1 | Rewrite the Installer `camrie-install-julia` | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 18.2 | Implement the Installation_Check `camrie-test-installation` | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 18.3 | Implement the Smoke_Test `camrie-reconstruction-smoke` | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 18.4 | Finalize `pyproject.toml` and the repository cleanup | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 18.5* | Write the packaging and interface inventory tests | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 18.6 | Write README.md for v2 and verify its examples | done (README/help/config/raw examples; real simulation evidence reused per user instruction) |
| 18.7 | Run the Installer, Installation_Check and Smoke_Test | done (recovery evidence: TEST_RESULTS, 2026-12-05) |
| 19 | Checkpoint — Phase 4 complete | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 20 | Phase 5 — Final fresh suite, Comparison_Utility and Regression_Report | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 20.1 | Implement the Comparison_Utility `SUITE/compare_baseline.py` | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 20.2 | Write property test for comparison classification and determinism | done (test_regression_comparison.py; 8 passing cases) |
| 20.3 | Implement the HTML Regression_Report | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 20.4 | Run the final fresh full orientation suite | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 20.5 | Run the comparison and build the Regression_Report | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 20.6 | Investigate and fix regressions until none remain | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 21 | Checkpoint — Phase 5 complete | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 22 | Phase 6 — Independent review and delivery | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 22.1 | Run the independent per-criterion review | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 22.2 | Run the legacy-name search | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 22.3 | Verify documentation and Progress_Records accuracy | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 22.4 | Verify the completion conditions and record the final git state | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 22.5 | Generate the completion report | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |
| 23 | Final checkpoint — Ensure all tests pass | done (final evidence: TEST_RESULTS 2026-12-06 and WORK/completion_report_v2.md) |

## Milestones and full suite runs (R22.8)

### Current consumer field changes

| Removed field | Frontend locations (under `vendor-camrie-webgui/src`) | v2 field emitted | Reason |
|---|---|---|---|
| `spin_factor` / `spinFactor` | `app/setup/Setup.tsx`, `app/results/SetupInspection.tsx`, `app/results/retryCamrieJob.ts`, `common/utilities/sequenceGeometry.ts`, `common/utilities/camrieBackendPayload.ts`, `features/setup/setupSlice.ts` | none | Remove obsolete control, state, inspection, retry and payload paths; no equivalent v2 density conversion. |
| `slice_padding` / `slicePadding` | Same geometry/payload/state/retry files; unused setup restoration removed | none | Fractional v1 padding has no direct conversion to physical `margin_mm`; tools uses its documented default. |
| `seq_fov_mm` | `common/utilities/sequenceGeometry.ts` | none | Remove obsolete internal geometry field; explicit prescribed `fov_mm` remains. |

No new frontend controls or scientific calculations were added. T2*/spin-method/additive-spin controls were absent
from the current frontend source. TypeScript was updated to 5.8.3 because the existing 4.9 compiler rejects the
repository's bundler module-resolution setting; package/lock changes also restore missing platform build dependencies.
`tsc` and Vite production build passed; actual payload generation with cloud calls forbidden emitted no legacy keys.
Evidence: frontend_tsc_02.log, frontend_build_02.log, WORK/state/webgui_payload_v2.json.

The suite's field removal is recorded in historical D36 below; the final 107-payload audit confirms all sequence,
body-model and geometry inputs remain identical. `scripts/run_cloud_test.py` now accepts reference and physical
margin options plus an explicit matrix, without legacy density conversion. The prepared deployment helper requires
T2 and retains encoded slice thickness. Historical `dev/local_console.py`, `make_mtrk_edit_test.py` and
`t2_te_check.py` remain preserved, explicitly labelled v1/sequence-edit experiments in current local instructions.

### Recorded milestone runs

| Milestone | Definition | Full Orientation_Suite run | Status |
|---|---|---|---|
| Phase 0 | Fresh_Baseline (task 1.5) | `RL(baseline)` = runs_baseline_20261203-152121 | done |
| Pin | Backend pin, only if code/dependency graph changed (1.14) | `RL(v2_pin)` = runs_v2_pin_20261203-173206 (D23) | done |
| Phase 1 end | Structural refactor complete (3.12) | `runs_v2_phase1_20261204-111937`; TEST_RESULTS #87–88 | done (historical structural evidence) |
| M2a | Step 2.4 isochromats done (8.19) | `RL(v2_m2a)` = runs_v2_m2a_20261204-141636 (D45): tiers B and C verdicts equal to the Fresh_Baseline, tier A equal except the two baseline GRID-MISMATCH cases now NOT-RUN; all images = baseline × reference-voxel volume; source/Git provenance unchanged; 1300/1300 checksums | done |
| M2T | Trajectory validation gate passed (13.2) | real_direct_01.log, 2 passed; no extra full run required at this gate | done (recovery evidence supersedes D53) |
| M2b | Step 2.7 reconstruction done (14.8) | `runs_v2_recovery_reduced_20261205-143650`, 16 fresh cases plus fast/real tests | done (reduced milestone under current validation policy) |
| Final | Final fresh run (20.4) | `runs_v2_final_recovery_20261205-145045`, 107 cases, 46 PASS and 61 named rejections | done (full run plus real TSE supplement; D60) |

Fresh-execution mechanism (R20.4): every run uses a new Run_Location `SUITE\runs_<label>_<yyyymmdd-HHmmss>` created by
`WORK\tools\run_suite_at.ps1` with an empty `cases\`, so no case is skipped by the `status.json` cache. The runner
refuses an existing root, sets `SUITE_RUNS_DIR`, `SUITE_RESULTS_FILE`, `SUITE_REPORT_DIR`, `SUITE_PROGRESS_LOG`,
`SUITE_TIER_C_SOURCE` in the child process only, and for v2 runs aborts before tier C if the generated tier C list
differs from `RL(baseline)\provenance\tier_c_case_ids.json`. The historical `runs/` is never read as cache.

## Preservation records

- **Previous workflow ending (R3.2):** the previous workflow ended with the error "No valid token found".
- **Suite checksum manifest (R3.1, R3.6):** `WORK\state\suite_checksums_20261203-145821.json`, captured
  2026-12-03T14:58:22-05:00, before any Orientation_Suite file changed. Paths relative to `APP\dev\orientation_suite`;
  relative path, size and sha256 per file. 1300 protected files: runs 680, unverified_artifact 365, report 342,
  suite_log 192, payload 188, body_model 4, historical_results 3 (categories overlap, e.g. `results_patched.json`).
  Category rules: unverified_artifact = `report/in_scope_report.html`, `report/img_patched/`, `camrie_patch/`,
  `runs_patched/`, `results_patched.json`; historical_results = `results.json`, `results_before.json`,
  `results_patched.json` (and `baseline_results.json` once created); runs = `runs/`; suite_log = `*.log`; payload =
  `payload*.json`; report = `report/`; body_model = `bodymodel_rho_only/`. Re-verifications: 1300/1300 unchanged at
  15:16:42, 15:21:19 (pre-baseline), 16:10:41 (post-baseline, no new files in protected locations) and 16:20:08
  (after 1.6). Final audit at R3.7 (task 2 and Phase 5).
- **Unverified_Artifacts (R3.3):** `runs_patched/` (260 files), `report/` patched items (97), `camrie_patch/` (7),
  `results_patched.json` (1). Information only; no verdict, Baseline_Results entry, comparison input or report entry is
  derived from them. Any finding taken from them is labelled **unverified** here. Findings so far: none taken.
- **Historical_Results (information only, C8):** `results.json` (130 rows, sha256 8dc9e71b…) copied byte-identically
  to `SUITE\baseline_results.json` (did not exist before; `WORK\state\historical_copy_20261203-162342.json`).
  Provenance undetermined (commit, dirty state, sequence checksums): `WORK\state\provenance_20261203-161943.json`
  `historical_undetermined`.

## Decision log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-03 | D1 (R2.4): installed package == local TOOLS tree; no carried or not-carried changes; no installed copy saved. | Editable install, `installed_root_is_local_root` true, 13 files compared, "no differences" (`WORK\state\environment_20261203-150745.json`). |
| 2026-12-03 | D2: WEBGUI has no `main` branch (only `camrie-core`); every "main unchanged" check uses `camrie-core` 8cb8c03b for WEBGUI. | Starting_State_Record shows `recorded_main_branch: None`; `camrie-core` is the protected branch. |
| 2026-12-03 | D3 (finding, relevant to R14.8 and tasks 1.10/1.11): the v1 pipeline runs plain `julia` without `--project`, so with `JULIA_PROJECT` unset it resolves the default env `~\.julia\environments\v1.12`, not `~\.camrie\julia`. Both resolve identical versions: KomaMRI 0.10.4, KomaMRICore/KomaMRIBase 0.11.3, KomaInterface 0.1.6 (commit 778cee8d, tree ec5114ba…), CUDA 6.2.0. The pin evaluation must cover the project actually used, and v2 passes `--project` explicitly. (Correction in D17: the two envs differ in Adapt and SciMLPublic.) | Environment record `julia.pipeline_context_query` vs `camrie_project_query`; dumps `WORK\logs\20261203-150745_julia_deps_*.json`. |
| 2026-12-03 | D4: Suite Run_Location separation via `SUITE_RUNS_DIR`, `SUITE_RESULTS_FILE`, `SUITE_REPORT_DIR`, `SUITE_PROGRESS_LOG`, `SUITE_TIER_C_SOURCE`, all defaulting to today's paths; `SUITE_RUNS_DIR`-only use keeps writing `results_patched.json`. Behaviour change: `report_enabled()` is now also true when `SUITE_REPORT_DIR` is set (before, any non-default runs folder skipped the report). | C1; an RL run needs its report inside RL. Details `WORK\state\task_1.4_notes_20261203-151800.md`, diff `suite_runlocation_diff_20261203-151128.patch`; verified 33/0. |
| 2026-12-03 | D5: Fresh_Baseline = `RL(baseline)` = `SUITE\runs_baseline_20261203-152121`; its `results.json` is the Baseline_Results. 107 cases; A: PASS 12, NON-CARTESIAN 4, ORIENT 3, GRID-MISMATCH 2; B: PASS 60; C: PASS 20, ORIENT 6; 2885 s; `camrie_tools` inside TOOLS. | R3.12/C6; historical provenance undetermined. |
| 2026-12-03 | D6 (information only): all 107 IDs common to the Fresh_Baseline and the Historical_Results have the same verdict; 23 IDs exist only in the historical `results.json` (130 rows); 6 historical run folders have no row. | `baseline_provenance.py` summary; not used as a verdict source (R3.3, C8). |
| 2026-12-03 | D7: Tier C frozen from the Fresh_Baseline: `RL(baseline)\provenance\tier_c_case_ids.json`, 26 IDs (equals the generated scoped list; the historical file had 34 tier C rows from an older scope). | C2/R20.10; `run_suite_at.ps1` compares and aborts on difference. |
| 2026-12-03 | D8: `read_sequence_params_v1.json` labels every quantity `file`, `derived`, `v1-default` or `absent`; 52 Sequence_Files, 0 reader errors, 9 files with a v1-default geometry quantity. Input for C3/R6.3 (task 10.3). | C3; `RL(baseline)\provenance\read_sequence_params_v1.json`. |
| 2026-12-03 | D9: All 107 Fresh_Baseline cases passed the original Sequence_File unchanged (`sequence_report` mode native); no generated/edited sequence capture needed. | Provenance `effective_sequence_summary`. |
| 2026-12-03 | D10: Historical copy `baseline_results.json` made after the Fresh_Baseline, labelled information only. | C8, R3.4. |
| 2026-12-03 | D11 (R2.12): installed only the missing PyYAML 6.0.4 and hypothesis 6.170.27 (+ dependency sortedcontainers 2.4.0); `pip install --no-deps -e TOOLS` refreshed metadata (still 1.1); `pip check` clean; Julia/CUDA untouched; env not recreated. `camrie_tools` resolves inside TOOLS for the app.py, local_test.py and test contexts. | F20; `WORK\state\pip_changes_20261203-162642.json`. |
| 2026-12-03 | D12: App context note: `APP\calculation\src\MRI_pipeline.py` (gitignored v1 copy) shadows a top-level `MRI_pipeline` module, but `app.py` imports `camrie_tools.MRI_pipeline`, which resolves inside TOOLS. The copy is deleted in task 16.2. | `pip_changes_*.json` `note_top_level_MRI_pipeline`; F21. |
| 2026-12-03 | D13: DESIGN_V2.md created from the design convention sections plus §0 recording the pre-v2 conventions and covering tests. No independent test exists for the F4 formula, the raw NIfTI RAS header or the Δω sign; these are covered by Properties 9 and 6 (tasks 6.5, 6.3) and test 11.7. | R22.5. |
| 2026-12-03 | D14 (1.10, R18.12, R2.11): **selected KomaInterface.jl candidate (a): 0.1.6, commit `778cee8db4b67cb55d6c337627fb9e6d1ec1912e`, tree `ec5114babc5fd1248e416768070601abc414610c`** (the source the Fresh_Baseline ran). Not pinned yet (1.11). Reason: both candidates passed every design criterion; the design prefers (a), and `v0.2.0` brings no required feature. v0.2.0 = lightweight tag on commit `f932f4f46f03348317d4bc64b544abd83a5aa931` (tree `6b26808b…`); `git diff 778cee8d v0.2.0` changes only the version line and one line in `rescale_fov!` (5-arg `typeof(g)(…)` → 7-arg `Grad(…, g.first, g.last)`). `rescale_fov!` is reached only through the `--fov` option, which no Fresh_Baseline case used (0/107 run.logs) and which v2 removes (R14.12); `mtrk.jl`, the CUDA/Metal extensions and `[deps]`/`[compat]` are identical, so GPU and MTRK support are the same. Because (a) is the identical source and dependency graph as the Fresh_Baseline, 1.11 is a symbolic→immutable reference change (R18.13 second sentence): identity proof + installation/representative checks, no extra full suite. | Evidence per candidate (logs `WORK\logs\pin_<name>_<ts>_*.log`): only KomaInterface changed in the 282-package dependency dump (a: `git_revision` only; b: version, tree, rev); installed sources equal the commits blob-for-blob after CRLF→LF (`pin_verify_source_20261203.log`); existing tests 46 pass / 2 fail (same pre-existing failures) / 7 skip for both; Installation_Check passed (KomaInterface OK, CUDA functional) for both; 21/21 Fresh_Baseline Sequence_Files load for both with identical block count, duration, ADC samples, gradient and RF sums; 4 representative cases A-52836e35 (PD mtrk axial), B-e0d18c39 (PD seq oblique axial), C-02790d4e (T1 mtrk tilted sagittal, shift sd), B-dc165e4a (PD mtrk oblique axial, shift sz, multislice reference tier B) PASS = baseline with bitwise-identical reconstructions (size, origin, spacing, direction equal; max abs diff 0) for both; working env sha256 identical before/after. RLs: `SUITE\runs_pin_a_0.1.6_778cee8d_20261203-164606`, `SUITE\runs_pin_b_v0.2.0_20261203-165847`. |
| 2026-12-03 | D15 (finding for 1.11/18.1): `Pkg.add(PackageSpec(url, rev=…); preserve=PRESERVE_ALL)` on a copy of the working manifest fails: `Unsatisfiable requirements detected for package CUDA_Driver_jll` (13.3.0 pinned; CUDA_Runtime_jll 0.23.0 now needs 13.3.1 under the registry Pkg updated during the call). Any looser preserve level would change other packages. Candidates were therefore made by a text edit of only the `[[deps.KomaInterface]]` manifest entry (`pin_edit_manifest.py`: `repo-rev`, and for (b) `git-tree-sha1`/`version`) followed by `Pkg.instantiate()` without resolve. The Installer (`Pkg.add` with url/rev, 18.1) must check `Pkg.dependencies()` first and report "no installation needed" when the pin already matches (R18.10); 1.11 must choose how to pin the existing project without a resolve (e.g. the same entry edit) and record it. | Attempt 1 log `WORK\logs\pin_a_0.1.6_778cee8d_20261203-164318_setup.log`; TEST_RESULTS #25. |
| 2026-12-03 | D16: On Windows, Pkg's LibGit2 checkout writes CRLF line endings (git `core.autocrlf`), so `Pkg.GitTools.tree_hash` of an installed package dir differs from the manifest tree hash. Source identity is proven by comparing each installed file with the commit's blob after CRLF→LF (`pin_verify_source.py`), not by the tree hash of the installed dir. | `pin_verify_source_20261203.log`: 12/12 blobs equal for both commits, 0 raw-equal. |
| 2026-12-03 | D17 (correction to D3): `~\.camrie\julia` and the default env `~\.julia\environments\v1.12` resolve the same KomaMRI/KomaMRICore/KomaMRIBase/KomaInterface/CUDA versions but differ in Adapt (4.6.1 default env vs 4.7.0 `.camrie`) and SciMLPublic (1.1.0 vs 1.2.0), and in which packages are direct deps (default env: NPZ, LinearAlgebra, JSON, KomaMRI, HDF5 direct). The Fresh_Baseline and the 1.10 evaluation used the default env. 1.11 pins `~\.camrie\julia`; if v2 runs use that project, its Adapt/SciMLPublic versions differ from the Fresh_Baseline graph, which R18.13 treats as a dependency change (1.14 decides the full-suite rerun). | `WORK\logs\pin_deps_diff_default_env_vs_camrie_project.json` (from the 1.3 dumps). |
| 2026-12-03 | D18 (1.11 pre-change record, R2.9, R18.13; written 17:15 before any change): component KomaInterface.jl. Reason: symbolic references (local `master`, Docker tag `v0.2.0` = other commit) do not guarantee the same source in Julia_Backend, Installer and images; no error observed. Old: `~\.camrie\julia` Manifest `repo-rev = "master"` → 0.1.6 commit `778cee8d…` tree `ec5114ba…`; `_julia.py` `DEFAULT_BRANCH = "master"`; both Dockerfiles `--branch v0.2.0`. New: commit `778cee8db4b67cb55d6c337627fb9e6d1ec1912e` in all four. Only this component changes; KomaMRI stays 0.10.4. Method for `~\.camrie\julia`: edit only the KomaInterface `repo-rev` line (`pin_edit_manifest.py`), `Pkg.instantiate()` without resolve (D15). **Known transitional state:** the default env `~\.julia\environments\v1.12` is not modified; the v1 pipeline (plain `julia`) keeps using it until v2 `simulation.py` passes `--project` explicitly (Phase 2). | DESIGN_V2.md §10; D14, D15, D17. |
| 2026-12-03 | D19 (env for Phase 1, R14.8): the v1 pipeline honours `JULIA_PROJECT`. The v1 harness capture (3.1), every Phase 1 harness/compare run and the 1.14 checks set `JULIA_PROJECT=~/.camrie/julia` in the child process, so pre- and post-refactor outputs use the same pinned Julia_Backend that v2 will pass via `--project`. The Fresh_Baseline used the default env (Adapt 4.6.1, SciMLPublic 1.1.0); 1.14 decides whether this graph difference needs the conditional full suite. | D3, D17; R14.8. |
| 2026-12-03 | D20 (1.11 result, R18.12): **pinned KomaInterface.jl commit `778cee8db4b67cb55d6c337627fb9e6d1ec1912e` in all four places.** `~\.camrie\julia`: Manifest 1 line changed (`repo-rev`), Project.toml unchanged, `Pkg.instantiate()` without resolve, resolves to 0.1.6 tree `ec5114ba…` from `packages\KomaInterface\DCYDC` (same source dir as the Fresh_Baseline), KomaMRI 0.10.4; KomaInterface entry equals the reference (a) Manifest; other entries unchanged (vs reference only the pre-existing Adapt/SciMLPublic difference, D17). Default env sha256 unchanged. `_julia.py` `DEFAULT_BRANCH` = the commit (only change in that file); the two installer tests asserting the old default `rev="master"` literal were updated to the commit (they still fail on the pre-existing POSIX-path assertion). Both Dockerfiles: `--branch v0.2.0` → `--branch 778cee8d…` (same installer call, which passes it as `rev`); images not built. Images install `camrie-tools@main` (`CAMRIE_TOOLS_REF=main`), whose installer also passes `--branch` as `rev`, so the pin holds; `CAMRIE_TOOLS_REF=v2.0.0` follows in 16.2. TOOLS `README.md:68` still shows `--branch master` as an example (README rewritten in 18.6). | TEST_RESULTS #40–#45; DESIGN_V2.md §10; backup `WORK\backups\julia_camrie_pre_1.11\`. |
| 2026-12-03 | D21 (1.12, R18.12): `TOOLS\tests\test_pin_consistency.py` asserts the KomaInterface pin is the full 40-hex commit `778cee8db4b67cb55d6c337627fb9e6d1ec1912e` in the Installer default (`DEFAULT_BRANCH`, read by AST from `_julia.py` so the TOOLS source is checked, not the imported package), every `camrie-install-julia … --branch` in `APP\calculation\src\Dockerfile{Fargate,Gpu}` (APP = `CAMRIE_APP_DIR` or sibling `CAMRIE-app-1`; skip with reason if absent) and the `[[deps.KomaInterface]]` `repo-rev` of `$CAMRIE_JULIA_PROJECT` or `~\.camrie\julia` Manifest (tomllib; skip with reason if absent). Branch/tag names fail. Logging note: PowerShell 5 `*>` writes UTF-16; future runs redirect with `2>&1 \| Out-File -Encoding utf8` or are re-encoded before `summarize.py`. | TEST_RESULTS #46. |
| 2026-12-03 | D22 (1.13, R3.14, R22.18): tests for the WORK tools live in `WORK\tools\tests\` (`test_run_location.py`, `test_summarize.py`), not in TOOLS (library tests only); run with `PY -m pytest tests -p no:cacheprovider` from `WORK\tools`. The RL name contains a timestamp, so the existing-root refusal is tested through a new test-only `run_suite_at.ps1 -RootOverride <path>`: it applies the same `Test-Path` refusal to that path and then exits (2 refused, 0 free) before creating anything, writing the pointer/status or running any step; without the parameter the runner behaves as before. Chosen over pre-creating timestamped roots in SUITE (race; on a miss the real suite would start) and over static inspection. Resolver tests use `resolve_suite_paths.py show` in a child (imports `cases`, `report`, `analyze`, `run_cases`) with expected defaults written independently in the test. | TEST_RESULTS #47. |
| 2026-12-03 | D23 (1.14, R18.13, R20.2, R20.3, R20.7, R22.10, R22.14): conditional full rerun was required and was run. Reason: the pin changed no simulation source (only `_julia.py` Installer default differs from the Fresh_Baseline provenance), but the graph the later runs use (`~\.camrie\julia`, D19) differs numerically from the Fresh_Baseline (default env) in Adapt 4.6.1 → 4.7.0 and SciMLPublic 1.1.0 → 1.2.0 (D17). `RL(v2_pin)` = `SUITE\runs_v2_pin_20261203-173206`, run with `run_suite_at.ps1 -JuliaProject ~\.camrie\julia` (new optional parameter, default off, recorded in `status.json` `runner_env`, `julia_project` step and `provenance\julia_deps.json`). Result: state completed, all steps exit 0, tier C frozen list matches, counts equal to `RL(baseline)`, 107/107 verdicts equal, reconstruction shape/affine equal, voxel arrays bitwise identical (max abs diff 0.0). Consequence: `RL(v2_pin)` is also a valid Fresh_Baseline-equivalent for the `~\.camrie\julia` graph; Phase 1 compares may use either. | TEST_RESULTS #48–#56; `WORK\logs\20261203-175000_pin_1.14_*`, `WORK\state\pin_1.14_identity_20261203-172805.json`. |
| 2026-12-03 | D24 (3.1, R22.1–R22.3, R22.10, R22.14): structural-equivalence harness in `WORK\harness\`. Inputs: pd_mtrk_axial = suite A-52836e35 (PD mtrk, axial a0 s0), pd_seq_oblique_a4 = B-e0d18c39 (PD .seq, axial a4 s0, in-plane rotated affine), t1_mtrk_sagittal = C-02790d4e (T1 mtrk, sagittal a4 sd). Kwargs are the exact `run_pipeline` arguments the app logged in the `RL(baseline)` run.log (bodymodel_rho_only rho/t1/t2, affine, output_grid=sequence, configure_sequence=true, spin_method list, b0 3, slice_padding 0.5, 2 slices, 128x128), changed only: n_threads 4→1, parallel_slices stays 1, debug False→True, sequence file copied to `harness\inputs\` (sha256 in `cases.json`), output to `harness\scratch\`. `JULIA_PROJECT=~\.camrie\julia` set in the harness process (D19). `compare.py` reruns via `adapter.json` (import path, kwarg_map, drop_kwargs, extra_kwargs, output file patterns; later steps edit only this file), compares per stored layout: positions (x,y,z), rho (+t1,t2,t2s,dw, slice_geometry), raw signal (`kspace_*.npy`), images + header, series_spec; pass = identical or relative (max abs diff / max abs of v1 array) ≤ 1e-10; writes `WORK\state\harness_compare_<ts>.json`, exit 1 on failure. Self-check: v1 vs v1 is bitwise identical (0.0 everywhere); CPU `n_threads=1`, `parallel_slices=1` is deterministic, so 1e-10 is kept. The harness seeds the global numpy RNG (12345) as a safeguard; an unseeded run was also identical for `voxel_center_boundary_refine`. Limitation: `kspace`/phantom files must still be produced by `debug=True` runs; if a later step renames them, change `outputs` in `adapter.json`. | TEST_RESULTS #57–#60. |
| 2026-12-03 | D25 (3.2, R22.1, R22.2, R22.17): moved verbatim (lines 332-1020 of v1 MRI_pipeline.py, 689 lines) into camrie_tools\sequence.py: _build_phase_reorder_from_ky, _rf_flip_angle_deg, _classify_rf_flip_angles, _MTRK_* key tuples, _mtrk_* helpers,
ead_mtrk_params,
ead_pulseq_params,
ead_pulseq_params_fallback,
ead_sequence_params; removed from MRI_pipeline.py, which now does
rom camrie_tools.sequence import read_sequence_params for its two internal calls (so MRI_pipeline.read_sequence_params still resolves for the app; no other readers are re-exported). sequence.py imports only math, typing, numpy (json/numbers/pypulseq locally as in v1); no pipeline/cli import. Updated imports in 	ests\test_orientation.py, 	est_sequence_matrix.py, 	est_installation_smoke.py, src\camrie_tools\_example.py, _reconstruction_smoke.py. Not changed (importers switched in 3.9): APP\calculation\src\geometry_align.py:34 (camrie_tools.MRI_pipeline.read_sequence_params, still works) and the app's pipeline.read_sequence_params use; APP\calculation\src\MRI_pipeline.py is the gitignored v1 copy (deleted in 16.2). src\MRI_pipeline_3d.py has its own
ead_pulseq_params_3d (untouched). | TEST_RESULTS #61-#64. |
| 2026-12-03 | D26 (3.3, R22.1, R22.2, R22.17): moved verbatim into `camrie_tools\geometry.py` (imports only numpy, SimpleITK, dataclasses, typing): `normalize`, `build_rotation_matrix`, `AffineGeometryError`, `decompose_affine`, `_affine_consistency_errors`, `series_geometry_from_affine`, `SliceSpec`, `SeriesSpec`, `compute_series_geometry` (slice centers, affine path), `_slice_image_native`, `place_slice_in_body`, `assemble_volume`, `SequenceGridAssemblyError`, `assemble_native_grid_volume` (SimpleITK direction/origin/spacing construction, lattice centering) and `_affine_for_matrix`; deleted from MRI_pipeline.py with no aliases, which imports `_affine_for_matrix, assemble_native_grid_volume, assemble_volume, build_rotation_matrix, compute_series_geometry, decompose_affine, normalize, place_slice_in_body` from `camrie_tools.geometry`. Kept in MRI_pipeline.py: `_normalise_sitk_to_mm` (meter heuristic, 3.4), `_apply_antialias_if_needed` (3.4/7.1, uses `normalize`/`build_rotation_matrix`), `extract_phantom_for_slice` (3.5), `reconstruct_from_kspace` and `remove_readout_oversampling_kspace` (3.7); no LPS/RAS or NIfTI-writer helper exists in v1 outside the moved code (NIfTI writing stays inline in `run_pipeline` until 3.8). Test imports updated: `test_affine_geometry.py`, `test_sequence_matrix.py`. Removed the now-unused `dataclass`, `Optional`, `Tuple` imports from MRI_pipeline.py. APP importers: none of the moved names are imported from `camrie_tools` by APP python code (`app.py` only mentions `compute_series_geometry` in a comment; the gitignored `APP\calculation\src\MRI_pipeline.py` v1 copy defines its own, deleted in 16.2); the top-level shim `TOOLS\src\MRI_pipeline.py` does `import *` (removed in 3.10). | Harness identity 3/3 (#67), pytest 51/2/7 (#66). |
| 2026-12-03 | D27 (3.4, R22.1, R22.2, R22.17): moved verbatim into `camrie_tools\body_model.py` (imports numpy, SimpleITK, `camrie_tools.geometry.{build_rotation_matrix, normalize}`): `_trilinear_interp_vectorised`, `_normalise_sitk_to_mm`, `_apply_antialias_if_needed` (unchanged; removed in 7.1); deleted from MRI_pipeline.py with no aliases, which imports the three names from `camrie_tools.body_model` and no longer imports `build_rotation_matrix`. **Boundary decisions:** (1) NIfTI map reading is three inline `sitk.ReadImage(...)` calls in `run_pipeline` (and one in `main`), not a separable helper: left in place until 3.8. (2) rho/rho_scale, T1/T2 scale and the missing-T2 fill (`np.full_like(rho_arr, 1000.0)`) are embedded in `extract_phantom_for_slice` and move with it in 3.5. (3) No ResampleImageFilter/map_coordinates/Interpolator use exists in v1. No test imported the moved names. APP importers: none (APP `calculation\src\MRI_pipeline.py` v1 copy defines its own `_trilinear_interp_vectorised`; `scripts\_patch_pipeline.py` is an old one-off patch script mentioning `_normalise_sitk_to_mm` as text). | Harness identity 3/3 (#71), pytest 51/2/7 (#70). |

## Remaining work

- Phase 0: checkpoint 2 (checksum re-verification, branch/HEAD/main checks).
- Phase 1: harness capture (3.1), structural moves 3.2-3.9, v1 deletion 3.10, 3.11*, Phase 1 validation and full suite.
- Phase 2: configuration/API/CLI/app call site (5.x), geometry (6.x), body model (7.x), isochromats + M2a (8.x),
  sequence (10.x), simulation (11.x), DFT core (12.x), M2T (13.x), reconstruction + raw + M2b (14.x).
- Phase 3: app migration, app tests, `local_test.py`, Payload_Generator, WEBGUI legacy removal (16.x).
- Phase 4: Installer, Installation_Check, Smoke_Test, packaging, README (18.x).
- Phase 5: Comparison_Utility, Regression_Report, final fresh suite, regression fixes (20.x).
- Phase 6: independent review, legacy-name search, records check, final git state, completion report (22.x).
| 2026-12-03 | D28 (3.5, R4.2, R22.1, R22.2, R22.6, R22.17): moved verbatim into `camrie_tools.isochromats` (imports only `body_model`): the spin-method constants, `generate_subvoxel_offsets`, `decorrelate_offsets_per_voxel`, `normalize_spin_methods`, `split_spin_count`, `robust_unit_interval` and `extract_phantom_for_slice` (incl. rho/T1/T2 scaling and the missing-T2 fill of 1000.0, D27). Deleted from MRI_pipeline.py, which imports `DEFAULT_SPIN_METHOD`, `extract_phantom_for_slice`, `normalize_spin_methods` from it (no alias). Legacy `spin_*` names unchanged; RNG order unchanged. | Structural step; renames are 3.8/8.x |
| 2026-12-04 | D29 (3.6, R4.2, R22.1, R22.2, R22.17): moved verbatim into `camrie_tools.simulation` (imports only numpy, json, os, subprocess, optional h5py): `HDF5_AVAILABLE`, `save_phantom_hdf5`, `save_phantom_json`, `load_phantom_auto`, `run_simulation_julia_batch` (Julia command construction, `batch_manifest.json`, `info.json`/k-space loading). `simulate_batch.jl` is still located next to the module (same directory as before). MRI_pipeline.py imports `HDF5_AVAILABLE`, `run_simulation_julia_batch`, `save_phantom_hdf5`, `save_phantom_json` from it (no alias); `_reconstruction_smoke.py` imports from `simulation`. `load_phantom_auto` has no caller in v1. Recovery note (new agent, 2026-12-04): `WORK\tools\run_step_checks.ps1 -Task <id>` runs pytest + harness compare + read_sequence_params compare into `WORK\logs\<ts>_task<id>_*.log`. | Structural step; harness identity 3/3 (#78), pytest 51/2/7 (#77). |
| 2026-12-04 | D30 (3.7, R4.2, R4.3, R15.1, R22.1, R22.17): moved verbatim into `camrie_tools.reconstruction.cartesian2d` (imports only numpy; scipy lazily as in v1): `remove_readout_oversampling_kspace`, `reconstruct_from_kspace`. New `reconstruction/__init__.py`: `UnsupportedAcquisitionError(RuntimeError)` and `get_reconstructor(name)` with a one-entry registry `{"cartesian2d": cartesian2d}`; an unknown name raises `ValueError` for now (becomes `ConfigurationError` with the error hierarchy in 5.5; `UnsupportedAcquisitionError` is re-parented to `CamrieError` there). The registry maps to the module until 14.1 introduces the `Cartesian2D` Reconstructor class. MRI_pipeline.py imports `reconstruct_from_kspace` only. Test/smoke imports updated (`test_orientation.py`, `_reconstruction_smoke.py`, `tests\e2e_koma_point_source_check.py`). **Lesson:** a hand transcription slip (`axes=1` vs `axis=1`) was caught by `test_orientation`, not by the harness (remove_os is outside its cases). New `WORK\tools\ast_verbatim.py` now verifies every moved name is source-identical to the v1 file (v1 reconstructed from git HEAD with CRLF; sha256 `23ce31506c43…` equals the Fresh_Baseline provenance); all moved code in 3.2–3.7 passes (50 names). Moves from here on use rename/`edit` rather than retyping. | TEST_RESULTS #79–#80. |
| 2026-12-04 | D31 (3.8, R4.1, R4.2, R4.3, R5.11, R5.13, R6.1, R6.4, R22.17): `src\camrie_tools\MRI_pipeline.py` moved to `pipeline.py` (file rename, then edits; the remaining orchestration is `run_pipeline`, `_extract_and_save_phantom`, `_configure_sequence`, `cleanup_intermediate_outputs`; it re-exports `read_sequence_params` by import). The argparse `main()` and the `__main__` guard are deleted (v2 CLI is `cli.py`, 5.6). `normalize_spin_methods` renamed `normalize_isochromat_methods` in `isochromats.py` and its two callers, no alias. `__init__.py` now only defines `__version__ = importlib.metadata.version("camrie-tools")`; the two bundled-path helpers it exported moved to their modules (`sequence.sequence_path`, `simulation.simulate_batch_path`; callers in `_installation_check.py`, `_reconstruction_smoke.py`, `_example.py` and tests updated). `pyproject.toml`: version 2.0.0, `py-modules` and the `camrie-koma-pipeline`/`camrie-example` script entries removed; package-data (`simulate_batch.jl`, `sequences/*`) was already present. Reinstalled with `--no-deps -e`. The top-level `src\MRI_pipeline.py` shim (imports the deleted module) is no longer installed and is deleted in 3.10; the APP importers (`app.py`, `geometry_align.py`, `dev\local_console.py`, `SUITE\*`) are switched in 3.9. The harness adapter import path is now `camrie_tools.pipeline.run_pipeline`. | TEST_RESULTS #81–#82. |
| 2026-12-04 | D32 (3.9, R17.1, R17.14, R5.4, R5.8, R22.17): importers switched to `from camrie_tools import pipeline` / `camrie_tools.pipeline`: `APP\calculation\src\app.py` (+ `normalize_isochromat_methods`), `geometry_align.py`, `dev\local_console.py` (generated run script), `dev\orientation_suite\probe_sequences.py`, `predict_from_conversion.py`, `calculation\run_local_test.sh` (import check), `test_app_geometry.py` docstring. `calculation\src\local_test.py` imports nothing from camrie_tools. **R5.4 record, `scripts\_patch_pipeline.py` deleted:** a one-off script that patched the v1 `MRI_pipeline.py` at a hard-coded `/mnt/c/...` path to insert `_normalise_sitk_to_mm`; its science (the meter heuristic) lives in `body_model._normalise_sitk_to_mm` (3.4); no tests, no references; tracked and unmodified (blob `031df931…` = HEAD, R5.8 satisfied by git history). **Not changed (left as-is, recorded):** `dev\orientation_suite\camrie_patch\sitecustomize.py` imports `camrie_tools.MRI_pipeline` — it is a documented Unverified_Artifact prototype (protected, R3.3), only active when `PYTHONPATH` points at it, and v2 removes `read_mtrk_params` patching by design; it prints `NOT active` if used. `calculation\src\MRI_pipeline.py` (gitignored v1 copy) and its `.dockerignore` entry are deleted/cleaned in 16.2; `calculation\local_out\**` are historical outputs. The suite's own source files that were edited are in the unprotected snapshot (suite checksum manifest `unprotected_suite_files_snapshot`), so the 1300 protected files are unaffected. | TEST_RESULTS #83. |
| 2026-12-04 | D33 (3.10, R5.1, R5.2, R5.4, R5.5, R5.7, R5.8; written before the deletions): one entry per file. **`src\MRI_pipeline.py`** — science/tests: none (a 439-byte wrapper that `import *`s `camrie_tools.MRI_pipeline`); destination none; reason: wrapper of a removed module, no importer (`py-modules` dropped in 3.8). **`src\MRI_pipeline_3d.py`** — science: an unused 3D prototype (`read_pulseq_params_3d`, `extract_phantom_3d`, `run_simulation_julia_3d`, `reconstruct_3d`, `run_pipeline_3d`; needs nibabel); tests: none, no importer; destination none (v2 reconstructs Cartesian 2D only; 3D is a stated limitation, design Known limitations); reason: unused. **`src\simulate_batch.jl`** — byte-identical to `src\camrie_tools\simulate_batch.jl` (sha256 `a663df1b…`); the packaged copy stays and is rewritten in 11.1; test `test_root_and_packaged_julia_entrypoints_match` (compared the two copies) deleted with it. **`src\inspect_kspace.py`** — a standalone k-space plot helper; no tests, not invoked by the Installer, Installation_Check, Smoke_Test or Unit_Test_Suite; destination none. **`src\camrie_tools\MRI_pipeline.py`** — all used content moved in 3.2–3.8 (sequence.py, geometry.py, body_model.py, isochromats.py, simulation.py, reconstruction/cartesian2d.py, pipeline.py; `ast_verbatim.py` source-identity check #80); the file was already removed by the 3.8 rename. **`src\camrie_tools\_example.py`** — a print-only example with an embedded text sequence; its only test (`test_packaged_example_sequence_is_parseable`) asserted substrings of the embedded constant, no science; destination none; the `camrie-example` script entry went in 3.8. **`camrie_tools.ipynb`** — a Colab guide that installs the v1 tag and runs `camrie-example`; no science or tests; README Colab and example sections removed with it (README rewrite in 18.x). **`src\camrie_tools.egg-info\`** — untracked, git-ignored build artifact regenerated by `pip install -e`; the original content is in `WORK\backups\TOOLS\worktree\src\camrie_tools.egg-info` and the current (regenerated, 2.0.0) content in `WORK\backups\TOOLS_egg_info_before_3.10` (R5.8). **`data\sequences\T1-Weighted_Spin_Echo.{seq,mtrk}`** — sha256 identical to the bundled copies in `src\camrie_tools\sequences\` (`ea3924ba7a72…`, `0eae7c4185ec…`; confirmed by `WORK\tools\task_3.10_facts.py`); duplicates removed so one copy remains (the T2 files in `data\sequences\` have no bundled twin and stay). **`tests\e2e_koma_point_source_check.py`** — migrated to `tests\test_reconstruction_point_source.py` (fast pytest, 5 parametrized peak-pixel cases + readout-polarity, same tolerances). **`tests\e2e_koma_affine_check.py`** — renamed to `tests\test_koma_landmark_geometry.py`, converted to two `slow` pytest cases (aligned, oblique) with the same landmarks and half-voxel tolerance; `[tool.pytest.ini_options] markers` registers `slow`. `sequence_matrix.py` and `tests\test_sequence_matrix.py` are kept until 10.1 (temporary active code). All deletions are uncommitted working-tree deletions; no `legacy`/`old`/`archive` directory is created. | TEST_RESULTS #84. |
| 2026-12-04 | D34 (5.1, 5.6, R6.4, R6.5, R6.11–R6.14, R7.13, R11.x, R12.7, R12.16, R16.x): new leaf module `errors.py` holds the whole error hierarchy (`CamrieError`; `ConfigurationError(ValueError)`, `SequenceError(ValueError)`, `SimulationError`, `GpuUnavailableError`, `UnsupportedAcquisitionError`, `ReconstructionError`, `ExportError`); **module-map change (R22.12):** it is not in the design's module map, but `reconstruction/*` may only import `geometry` while its error must derive from `CamrieError`, so every module may import `errors` (`test_import_graph.py` allows it). `configuration.py`: frozen dataclass sections, `resolve(raw, source)` collecting every problem in one `ConfigurationError`, `LEGACY_PARAMETERS` (case-insensitive, any nesting level, values never translated; removed *values* `source_voxel_sampling`, `hybrid`, `uniform`, `uniform_grid` handled in method/reference validation), `normalize_isochromat_methods`, full method-parameter table (names, ranges, defaults, unused-key and `spacing_mm`⊕`subdivisions` rejection, `poisson_disk`/`octree_adaptive` rejected with reference `body`), `raw_from_api` (`use_gpu` → `device`, `apply_hamming` → `filter`), `load_yaml`/`save_yaml`, `default_method_parameters`. **Not yet hooked in:** Affine validation (6.1), unit conversion (7.1), parameter extents against the domain (8.x), encoded geometry and missing-quantity checks inside `resolve` (10.1). `cli.py` (`camrie run`): every option `argparse.SUPPRESS`, `raw_from_namespace` builds the same nested mapping as the API, `merge_raw` applies CLI > YAML > default (mappings merge key by key; an explicit `--subdivisions` replaces a YAML `spacing_mm` and vice versa), conflicts `--affine` with `--normal`/`--isocenter`, `--isocenter` without `--normal`, `--subdivisions` with `--spacing-mm`; exit 2 for argument/configuration errors, 1 for other CamrieErrors, traceback only with `--debug`; `store_true` flags have no negative form. `PyYAML` added to `pyproject.toml` dependencies and the `camrie` script entry (reinstalled). `camrie reconstruct` comes with 14.4. | TEST_RESULTS #89. |
| 2026-12-04 | D35 (5.5, R6.1, R6.2, R6.12–R6.14, R22.4, R22.17): public `pipeline.run_pipeline(*, ...)` is the v2 signature (all inputs default `None` so a missing one is a `ConfigurationError` naming it) and builds the raw mapping with `raw_from_api(**named, **unexpected)`, then `resolve`, then `run_resolved(rc)` (shared with the CLI); it returns a `PipelineResult`. `pipeline` re-exports `LEGACY_PARAMETERS`, `normalize_isochromat_methods` (the configuration one), `read_sequence_params`, the error classes. **Staged bridge (explicitly temporary, removal points 6.2, 8.x, 10.1; not a releasable state):** the v1 function is kept as private `_run_pipeline_staged` (verbatim, the harness adapter now targets it) and `_staged_kwargs` maps a ResolvedConfiguration onto it: only the 11 methods v1 knows (`STAGED_METHODS`, i.e. all but `regular`), default method parameters only, reference `sequence` only, no in-plane margin (the slice margin becomes `slice_padding = 0.5 + margin_s/t`, so margin 0 is exactly the prescribed slab, which is what the app passed), units → `rho_scale`/`t1_scale`/`t2_scale`, `spin_factor=1`, `output_grid="sequence"`, `configure_sequence=False`, isocenter default = body center; `delta_w`, `save_complex/raw/isochromats`, any non-default method parameter and a matrix/FOV/thickness that differs from the Sequence_File (matrix exact, 0.01 mm) are rejected by schema name instead of being mapped onto old behaviour. Output: `resolved_config.yaml` (rewritten with `run_record` at the end), `reconstruction.nii.gz`, `_work/` removed unless `debug`. v1 never reads the new `margin_mm[0:2]`/`seed`; `seed` is recorded only. Documented gap: `PipelineResult.empty_slices` is `()` and `execution_backend` is the requested device until 11.x. The pre-v2 default of v1 `output_grid="body"` has no v2 equivalent. `reconstruction.get_reconstructor` now raises `ConfigurationError`; `UnsupportedAcquisitionError` is the `errors` class. Gated test `test_orientation::EndToEndOrientationTests` (env `CAMRIE_RUN_ORIENTATION`) still calls the v1 argument set and assumes the body grid; it is replaced by the R19.6 orientation tests in 6.9. The slow landmark test now calls the v2 API (encoded thickness 5.0). | TEST_RESULTS #90. |
| 2026-12-04 | D36 (5.9, R17.2, R17.3, R17.8, R17.9, R17.11, R17.14, R6.8, R7.3, R20.4, R20.6): `app.py`: `find_legacy_parameters(opts)` walks all of `task.options` (`sequences[*]`, `simulation`, `geometry`, `geometry.ui`, ...), matches `pipeline.LEGACY_PARAMETERS` case-insensitively, and `do_process` raises `LegacyParameterError` listing every path right after reading the payload, before `resolve_tissue_maps`/any download. `normalize_simulation` keeps only v2 keys (`b0`, `use_gpu`, `apply_hamming`, `n_threads`, `parallel_slices`, `isochromat_method`); absent keys are absent from the result and from the call (`n_threads`/`parallel_slices` keep their container-environment defaults, which are deployment settings). The call passes only v2 kwargs: `matrix=tools_matrix_from_frontend(...)` is the only reorder; with an affine the affine is the whole prescription (no `slice_normal`, no `isocenter_mm`, because v2 checks them against the affine, R7.8), otherwise `slice_normal` and `isocenter_mm` (payload or body center); `slice_thickness_mm`/`fov_mm` only when given; no `output_grid`, `configure_sequence`, `seq_fov_mm` or `spin_*`. The `info` block of the result no longer reports `spin_factor`, `spins_per_voxel` or `slice_padding`. **Payload_Generator field changes (`SUITE\cases.py`):** `sequences[].spin_factor` → none, `sequences[].slice_padding` → none (`margin_mm` has other semantics), `sequences[].spins_per_voxel` → none, `sequences[].spin_method` → none (default method), `geometry.ui.spin_factor` → none, `geometry.ui.slice_padding` → none, constant `SLICE_PADDING` removed; no v2 field added; `report.py` text no longer mentions the removed settings. Per case (130) the new payload equals the old minus exactly those fields (TEST_RESULTS #91). **Staged reference runs:** the suite's payloads carry no method, so the default `regular` would be rejected by the staged build; `CAMRIE_STAGED_REFERENCE_RUN=1` (set only by `WORK\tools\run_representative_cases.ps1 -StagedReference`) makes the staged build run its Phase 1 default sampler for exactly that default, recorded as `run_record.staged_reference_run: true`; deleted with task 8.1. **Residual v1 payload writers left for later tasks:** `dev\local_console.py` (form fields spin_factor/slice_padding/spin_method/spins_per_voxel), `calculation\src\make_mtrk_edit_test.py`, `t2_te_check.py`, `scripts\run_cloud_test.py`, `scripts\test_deployment.py` still build payloads with removed keys and will be rejected by the app; they are developer tools outside the task 5.9 list and are handled with 16.x/the Payload_Generator review. | TEST_RESULTS #91–#92. |
| 2026-12-04 | D37 (6.1–6.10, R7.1–R7.13, R8.1–R8.10, R11.11, R15.8, R19.6, R22.17): **Tolerances recorded (R7.7):** column length 0.1 % of the expected spacing, cosine between columns 1e-3, determinant floor 1e-6·dx·dy·s, last row exact `[0,0,0,1]`; R7.8: signed angle 0.1 deg (anti-parallel fails), stack center 0.1 mm; domain boundary inclusive at 1e-9 mm; export read-back 1e-6 (direction, relative spacing) and 1e-3 mm (origin). `geometry.py` (new section): `affine_problems`, `normal_prescription_affine` (F4 axes from the retained `build_rotation_matrix`, centered lattice, identical to the v1 formula), `prescription_consistency_problems`, `AcquisitionGeometry` (`slice_affine`, `slice_center`, `axes`, `rotation`, `world_to_acquisition` = `Rᵀ(w − c_k)`, `acquisition_to_world`), `build_acquisition_geometry` (affine authoritative; normal default [0,0,1]; isocenter default body center), `SimulationDomain` (`for_slice`, `contains`, `volume`, `clip`), `lps_to_ras`/`ras_to_lps`, `write_nifti` (shape and affine guards, `<name>.tmp.nii.gz` + `os.replace`, read-back check, `ExportError` naming each quantity, temp file removed on error), `series_spec_dict` (v1 keys kept, `slice_thickness_mm` and `slice_spacing_mm` separate, full affine, per-slice centers). `configuration.resolve` now runs the affine checks (supplied or encoded matrix/FOV/thickness; encoded values are read from the Sequence_File). **Staged pipeline:** `_run_pipeline_staged` lost `output_grid` and `final_nifti_path`, writes no reconstruction NIfTI and returns `(recon_by_index, series_spec)`; `run_resolved` builds the AcquisitionGeometry, checks that the sampled slice centers equal the prescribed ones (1e-6 mm, `ExportError` otherwise), fills empty slices with zeros (`PipelineResult.empty_slices`), calls `write_nifti`, writes `series_spec.json` and removes `_work/` unless `debug`. **Deleted (replaced v1 code, R22.17):** `_slice_image_native`, `place_slice_in_body`, `assemble_volume` (body-grid output), `assemble_native_grid_volume`, `SequenceGridAssemblyError`, the v1 tests of packing, body-grid default and NIfTI round trip, and the staged `output_grid` default test; their v2 replacements are `test_geometry_export.py`. Kept until the staged bridge goes (8.x/10.1): `build_rotation_matrix`, `decompose_affine`, `series_geometry_from_affine`, `compute_series_geometry`, `SliceSpec`, `SeriesSpec`, `_affine_for_matrix`. **Harness retired:** `WORK\harness` (Phase 1 structural identity) is no longer maintained after 6.2 (`series_spec.json` and the NIfTI path changed by design); later steps are verified by tests and by `RL(v2_2_x)` comparisons with the Fresh_Baseline (`run_representative_cases.ps1`). The gated `test_orientation::EndToEndOrientationTests` (body-grid assumption) is superseded by the R19.6 example tests and remains gated until the real-Koma orientation tests of 14.7/20.x replace it. A non-affine payload now exports on the native grid (the v1 body-grid result is gone); no suite case exercises that path. | TEST_RESULTS #93–#94. |
| 2026-12-04 | D38 (7.1–7.5, R10.1–R10.8, R10.10, R7.12, R13.1, R13.6, R13.7, R16.2, R22.17): `body_model.py` (v2): `TissueMap` (values `[k,j,i]`, LPS Affine of the voxel centers, unit), `load_tissue_map` (SimpleITK read: the NIfTI RAS header becomes LPS; the meter heuristic `_normalise_sitk_to_mm` stays here only; unreadable map named), `BodyModel` (`from_files`, `center()` = rho center voxel, `evaluate(points_world)`), `kept(values)` (own rho > 0; T1/T2 <= 0 or non-finite among kept isochromats raise `SimulationError` naming the map), `unit_factor`, `SUPPORTED_UNITS`/`DEFAULT_UNITS` (single source; `configuration` imports them: **module-map change, R22.12:** `configuration` may import `body_model`). Conversions to internal units: rho `percent`→×0.01, `fraction`→×1; T1/T2 `ms`→×1e-3, `s`→×1; Δω `rad/s`→×1, `Hz`→×2π, `ppm`→×2π·42.577478e6·B0·1e-6 (KomaMRI sign unchanged; no T2*/B1 input). Interpolation: trilinear in index space, integer index = voxel center, extent = [−0.5, N−0.5], edge value between the outermost center and the extent edge, 0 outside (Δω 0), each map through its own inverse Affine, rho clipped at 0 after interpolation. `evaluate` is not yet used by the sampler (8.x); the staged v1 extraction still interpolates the v1 way. **Removed (scientific change):** `_apply_antialias_if_needed` (Gaussian smoothing of the body model) and its call, and the missing-T2 default of 1000.0 in `extract_phantom_for_slice` (T2 is required, so a missing T2 is an error named `body_model.t2: required`). `--units-config`, `--delta-w` and `delta_w_path` were already wired through configuration, CLI and API; the staged build still rejects a Δω map (`body_model.delta_w`, until 8.x). Effect on the representative cases: see TEST_RESULTS #96 (only the three oblique cases change, by ≤ 0.26 % relative L2). | TEST_RESULTS #95–#96. |
| 2026-12-04 | D45 (8.19 / M2a, R20.2, R20.3, R20.7, R22.8, R22.10, R22.14): M2a run and outcome — see TEST_RESULTS #102–#104. (1) **Provenance method:** `WORK\tools\run_with_provenance.ps1` records the sha256 of every imported source file (`source_fingerprint.py`: TOOLS `src`, APP `calculation\src`, the suite scripts, `pyproject.toml`; 45 files) and the git HEAD/branch/status hash of the three repositories before and after the run; a run counts as regression evidence only if both are unchanged. Done for `RL(v2_m2a)`, for `RL(v2_8_1)` and for the slow landmark tests (all unchanged). No source edit was made while any run executed (records only). (2) **Result:** 105 of 107 verdicts equal the Fresh_Baseline; every image is the baseline times the reference-voxel volume (scale/volume 0.99995–1.00633, sizes/origins/directions identical); tier B/C residuals after scaling ≤ 3.2e-3 / 2.6e-2 (removed smoothing, `regular` replaces the old default sampler); metrics move by ≤ 0.002 (Dice) and 0.019 (corr). The M0 = ρ·w factor is therefore an intended global scale (the image intensity is now proportional to the voxel volume). (3) **Two baseline GRID-MISMATCH cases are now NOT-RUN** (A-a88674b8, A-adba1e55, `testData_se2dms_mtrk`): that MTRK delivers k-space of 768 readout samples for a prescribed matrix of 128, which v1 returned as a `[128, 768, 2]` image (verdict GRID-MISMATCH, never a PASS). The v2 pipeline now stops with `slice 0 reconstruction: shape (768, 128), expected the matrix (128, 128)` instead of returning a wrong-grid image. No scoring was changed; no PASS was lost. **To revisit in 14.x/M2b** (the trajectory-based reconstruction reads the encoded samples and may handle this file; if not, record the file as unsupported with a named error). **Finding for 16.x:** the app wraps this per-sequence failure into `All 1 sequence(s) produced 0 spins. The isocenter … is outside the body model`, hiding the real cause (reconstruction shape); the app must report the Camrie error text. (4) Tier C list equals the frozen 26 IDs after the run; 1300/1300 protected files unchanged. (5) The Julia process PID 158280 seen before the run is the VS Code editor's idle REPL (parent `Code.exe`), not a simulation. | TEST_RESULTS #102–#104. |
| 2026-12-04 | D46 (10.1, R9.1–R9.6, R9.9, R9.10, R9.12, R9.13, R6.3, R22.17): full text in DESIGN_V2.md §12–§13. `read_sequence_params` returns `nF, nF_raw, nP, oversampling, fov_mm, slice_thickness_mm, duration_s, n_adc, tr_s, te_s, source, missing` and invents nothing; for a Pulseq file `oversampling` and `nF` are `None` (the v1 rule "2 if nF_raw = 2·nP" is an inference); TR/TE come from `TR`/`TE` definitions or are derived from block timing (MTRK: only explicit-unit keys); conflicts and missing quantities are checked in `configuration.resolve` for every route; `sequence_report.json` always native; v1 orientation readers kept only as `staged_reconstruction_hints` (removal point 14.x); `_configure_sequence`, `sequence_matrix.py`, `_affine_for_matrix`, `test_sequence_matrix.py` deleted; the bundled MTRK is the default test sequence. **Module-map note:** `sequence.py` gained `sequence_format`, `sequence_sha256`, `sequence_report`, `staged_reconstruction_hints`. | TEST_RESULTS #105–#107. |
| 2026-12-04 | D48 (11.0, R22.8, R22.8a, R22.8b, R22.19): validation levels and the Reduced_Suite_Manifest. 16 existing case ids chosen by `WORK\tools\build_reduced_manifest.py` from `suite_case_features.py` (format, readout sign, ky order, oversampling, ETL read from each file; the 21 suite sequences; every case has 2 slices): A-52836e35, A-23143663, A-a10afacb, A-5785a9bb, A-c131522d, A-5a4588c2, A-9d0eee91, A-a88674b8, A-0e84e7e5, A-fddf22da, B-e0d18c39, B-dc165e4a, B-e92e31aa, B-c74b71a2, C-02790d4e, C-72943521; covers SE/GRE, seq/mtrk, ro±, ky ascending/descending, oversampling 1/2, axial/sagittal/coronal, in-plane and out-of-plane obliquity, shifts along (sz) and across the normal (sd), multislice, a former ORIENT (2), a former GRID-MISMATCH (1), EPI and radial (must be rejected). ~7 min at 4 workers (baseline seconds). A manifest change is allowed only by adding cases. Spec edits: requirements.md R22.8/8a/8b/19 and glossary, design.md validation-level section, tasks.md 11.0, 11.9, 14.8, 14.9, 16.9 and overview. Not repeated: Phase 0, Phase 1 end, M2a full runs. | `WORK\manifests\reduced_suite_v1.json`. |
| 2026-12-04 | D47 (10.1, R9.7): the CAMRIE_App prototypes were evaluated, nothing adopted: `camrie_patch` per-file `ro_sign`/`flip_phase` table (class interpretation, in-sample values from baseline labels, no general rule: `check_rule.py` 3/10, no named passing test), its survey scripts (information only), and the app's MTRK edit feature (class physics, user-requested protocol change on a copy, stays in the app). Orientation comes from the trajectory in v2 (M2T, 14.x). | DESIGN_V2.md §12. |
| 2026-12-04 | D49 (11.6, R9.1, R9.12, R19.5; scientific change to 10.1): **MTRK oversampling.** `settings.readout_os` is not applied by KomaInterface (`mtrk.jl:203`); the bundled MTRK delivers `nP × adc.samples` samples (16384 = 128 × 128, measured), and 128 samples × 30 µs under the 2.61 mT/m readout gradient give Δk = 1/(300 mm), so the acquired data has no oversampling. `sequence.py` therefore reports for MTRK `nF_raw = adc.samples` (file), effective `oversampling = 1` (derived), `n_adc = nP·adc.samples`; v1 reported `nF_raw = 2·nF` (settings × samples), which never matched the data. `test_sequence.py` (v1 equivalence) encodes this documented deviation. Consequence for the suite: PD MTRK images keep the 128×128 sample grid they always had; the v1 reconstruction hint `oversampling = 2` for MTRK is wrong and is removed with the v1 hints (14.1, blocker B4). | TEST_RESULTS #111; DESIGN_V2.md §9 item 6, §13. |
| 2026-12-04 | D50 (11.6, input to 13.x/M2T): **KomaInterface MTRK RF finding.** `mtrk.jl:179-181` normalises the RF with `dt = duration/N` while Koma integrates N−1 intervals: nominal 90°/180° become 90.708°/181.415° (×128/127), so Koma's `use` inference (`≤ 90.01°` → Excitation) labels **every MTRK RF `Refocusing`**; `get_kspace` then never resets k at an excitation. Pulseq files are labelled correctly (89.998°/179.996°). Not correctable without modifying sequence content or KomaInterface (both forbidden); M2T (13.1) measures the effect with point sources; the expected result is that the Koma trajectory fails for MTRK and 13.3 (gradient-derived k with the camrie-tools RF-role classification) is required. Also recorded (informational): Koma RF delay includes the first-sample offset, RF `center` differs from pypulseq by 4.9 µs, ADC instants are exactly `delay + (n+½)·dwell`. | TEST_RESULTS #111; DESIGN_V2.md §9 items 6–8. |
| 2026-12-04 | D51 (12.1–12.3, R22.12): **Exact DFT on the actual k.** `exact_dft_lines(K, KX, ky, nx, ny, dx, dy)` evaluates the image at the voxel centers `(i − (N−1)/2)·spacing` from the signal at the actual per-sample kx and per-line ky (complex, no window, no grid snapping); `exact_dft` is the shared-kx fast path; `assemble_cartesian(signal, k, tolerance=0.05, report=None)` sorts lines by `round((ky − ky_min)/dky)` and returns `(K, KX, ky)`, so readout and phase polarity and line order follow from the trajectory and need no flag. The design's 1e-3 grid tolerance is not met by real files (measured over the suite: ky grid deviation ≤ 0.003 step, kx offset between profiles up to 1.46 steps, Δky·FOV 0.984–1.022), hence 5 % of the step for the ky grid and interior kx steps, and `KZ_TOLERANCE_PER_M = 0.05`. Orthogonality (Property 25) holds with per-line kx shifts. | TEST_RESULTS #113. |
| 2026-12-04 | D52 (13.2, user decision, R22.12): **Localized readout endpoint deviation.** `pd_seq` (bundled), `gre_seq` (`data\sequences\T1-Weighted_Spoiled_GRE.seq`) and `gre2d_seq` (`mtrk_designer_api\testData\gre2d.seq`) share a readout of 256 samples at 15 µs whose last ADC sample lies about 1 µs on the gradient ramp-down: one kx step per profile, always the last (index 254), is exactly −1/16 (−6.25 %) of the others; the other sequences deviate by ≤ 0.003. Decision: accept these files unmodified; the first/last kx step may deviate by up to `KX_ENDPOINT_TOLERANCE = 0.10` (internal constant, no user-facing parameter) **provided** the rest is valid: kx strictly monotonic in acquisition order, interior steps within 5 % of their median and equal across profiles, ky grid with one profile per line, constant kz, one readout per excitation. The actual k is used (nothing snapped, dropped or modified). A deviation above 1 % is written to `report["readout_endpoint_deviation"]` (max deviation, first/last-step profile counts, step indices, cause, handling) and warned with `AdcRampOverlapWarning`; the pipeline copies it into `sequence_report.json` (wiring in 14.x). EPI, radial, strongly non-uniform and 3D acquisitions stay rejected (EPI from its event structure: more than one readout per excitation, because its ky lines alone form a valid grid). | TEST_RESULTS #115–#116. |
| 2026-12-04 | D53 (13.2–13.4): **Trajectory source.** Koma's `get_kspace` of the sequence as read passes for every Pulseq file but fails for `pd_mtrk` (point-source residual 0.606, all sign variants 0.6–1.0) because KomaInterface labels every MTRK RF Refocusing (D50). `simulate_batch.jl` therefore also returns `k_roles` (get_kspace of a deep copy whose RF roles follow the flip angle: smallest = excitation, more than 1.5× = refocusing); the sequence and KomaInterface are not modified. `cartesian2d.TRAJECTORY_SOURCE = "k_roles"` passes the gate for all 7 gating sequences (residual 0.001–0.040 against 0.54–0.61 for every flipped variant, source peaks on the nearest voxel). MTRK Δkx is 0.8 % above the nominal (os 0.992 = 127/128, ADC dwell T/(N−1), consistent with D49). se2d_mtrk (kz varies within a profile) and se2dms_mtrk (native multislice) are rejected by name; classification in 14.9. TSE: no TSE sequence is available, recorded as a limitation. | TEST_RESULTS #115; `WORK\state\m2t_final.json`. |
| 2026-12-04 | D39 (8.1, R11.2–R11.12, R12.2–R12.4, R12.6, R12.7, R13.1, R13.2, R13.5, R13.8, R6.5, R22.17): `isochromats.py` rewritten (the v1 extraction is deleted). `generate_isochromats(body, geometry, k, *, reference, methods, parameters, margin_mm, seed)` returns an `IsochromatSet` (`pos_acq_mm`, `pos_world_mm`, `rho` fraction, `t1_s`, `t2_s`, `dw_rad_s`, `weight_mm3`, `method_id`, `cell_id`, `provenance`; `m0 = rho·weight`; `save` → `isochromats_{k:03d}.npz`). Each method produces candidates (positions in the acquisition frame relative to the slice center, weights, cell ids) **before** masking; tissue is then evaluated at each isochromat's own world position with `BodyModel.evaluate`, `BodyModel.kept` keeps own rho > 0 and raises `SimulationError` (before Julia) for non-finite or T1/T2 ≤ 0 among the kept ones; kept weights are never renormalised. A method list of K ≥ 2 entries concatenates the sets with every weight × 1/K. RNG `default_rng([seed, slice_index, method_index])`, so `parallel_slices` cannot change a result. `check_parameters_fit` rejects `spacing_mm` larger than a domain extent and `min_distance_mm` larger than the smallest extent once the domain is known. `write_phantom_arrays` gives x, y, z (m, acquisition frame), `rho` = M0 = ρ·w (the only place the weight is applied), t1, t2, dw. **Conservation, stated precisely:** sequence reference — the unmasked weights sum to the domain volume for every method (tested for 12 methods × 3 settings, margins and method lists); body reference — each sub-position is kept or discarded individually, so the retained volume is `N·V_sub`, a discrete volume whose error to the domain volume is bounded by the Steiner volume of a shell of width √3d/2 (tested with oblique domains at three body resolutions). | TEST_RESULTS #97–#99. |
| 2026-12-04 | D40 (8.1): `pipeline.py` recreated without the staged bridge: `run_resolved` = sequence parameters → reject `save_complex`/`save_raw` and a supplied matrix/FOV/thickness that differs from the encoded one → `BodyModel.from_files` → `AcquisitionGeometry` → `check_parameters_fit` → `resolved_config.yaml` → per-slice `generate_isochromats` in a thread pool (optional `isochromats_{k:03d}.npz`, phantom HDF5) → `run_simulation_julia_batch` (no rotation, no fov) → the v1 reconstruction (until 14.x) → previews → `write_nifti` + `series_spec.json` → `_work` removed unless `debug` → `run_record`. Removed: `CAMRIE_STAGED_REFERENCE_RUN`, `_run_pipeline_staged`, `_staged_kwargs`, `STAGED_METHODS`, the v1 geometry classes and functions (`AffineGeometryError`, `decompose_affine`, `series_geometry_from_affine`, `SliceSpec`, `SeriesSpec`, `compute_series_geometry`) and `test_affine_geometry.py`; `_configure_sequence`, `sequence_matrix.py` and `_affine_for_matrix` stay until 10.1 (their tests need them). `body_model._trilinear_interp_vectorised` was deleted (the sampler uses `BodyModel.evaluate`). Import-graph map: `isochromats` may import `configuration` (for `SAMPLING_METHODS`). | `test_import_graph.py`. |
| 2026-12-04 | D41 (8.1, M0 factor): with the default `regular [1,1,1]` and a body that covers the slice, v2 places one isochromat of weight `dx·dy·t` at every voxel center, so the phantom carries M0 = ρ·w instead of v1's ρ. The four representative cases (`RL(v2_8_1)`, source fingerprint unchanged before and after the run) differ from the Fresh_Baseline by exactly that factor: per-case least-squares scale 27.466 (axial) … 27.486 (oblique) against the voxel volume 2.34375²·5 = 27.4658, residual after scaling 1.4e-5 (A-52836e35) and 2.2–2.6e-3 (the three oblique cases, from the removed smoothing, D38). All four keep verdict PASS. This is the intended scientific change of step 2.4; no scoring was changed. | TEST_RESULTS #97 (`WORK\scratch_v1\scale_check.py`). |
| 2026-12-04 | D42 (8.7, R12.1, R12.5, R12.8, R12.9, R12.14): per-voxel methods use unit-cube points mapped by the reference voxel (`origin + M u`). `stratified`: one point per sub-cell at `cell_center + jitter·(r−½)·cell` (the same code is the `regular` lattice for jitter 0). `random`: `u ~ U[0,1)³` per voxel. `halton`: one scrambled Halton(2,3,5) set (scipy `qmc.Halton`, seeded from the stream) shared by all voxels. `sobol`: one scrambled Sobol set shared by all voxels, `random_base2` when N = 2^m. `sobol_rotated`: that Sobol set rotated per voxel by one of the 24 proper cube symmetries (signed permutation matrices, det +1) about the cell center and kept in `[0, 1)` so a point never leaves its voxel; the optional Cranley-Patterson shift of the design is not implemented (the rotation already randomises each voxel; `[0,1)` containment is the stated requirement). Verified against the definitions: counts per voxel, containment, one point per stratum along every axis for 2^m Halton (base 2), 9 and 25 Halton points (bases 3 and 5) and for Sobol 2^m sets (also after rotation), uniform mean/variance of `random`, `halton_235` equals the radical inverse of indices 1…n. | TEST_RESULTS #98. |
| 2026-12-04 | D43 (8.10, R12.10): `poisson_disk` = Bridson (k = 30) over the whole domain, then a fill pass over a lattice of spacing ≤ r that adds every probe at distance ≥ r from all samples (so no location is farther than 2r from a sample); weights = discrete Voronoi volumes on a lattice of spacing ≤ r/2 (cKDTree), so every sample owns at least one cell and the weights sum to the domain volume exactly. Python Bridson is not fast for very large domains (a 300 × 300 × 5 mm slice at r = 1 mm is ~450 000 points); it is not a default. Tested: pairwise distance ≥ r, coverage ≤ 2r, weights equal an independent brute-force Voronoi quadrature, analytic two-point bisector weights. | TEST_RESULTS #99. |
| 2026-12-04 | D44 (8.12, 8.14, R12.11–R12.13, R12.18): `voxel_center_boundary_refine`: boundary iff the 8 corner rho contain a value ≤ 0 and a value > 0; interior → center with `w = V`; boundary → the center/6 face/12 edge/8 corner stencil at ±¼ then Halton(2,3,5), weights = discrete Voronoi fractions of V in the voxel metric (positivity guarded, sum exactly V). `adaptive_edge`, `adaptive_rho`, `importance_grad`: criterion exactly as in DESIGN_V2.md §4 (`max_domain(m)` = maximum of the map over its own voxel centers inside the domain and the 8 domain corners; 0 map → criterion 0); count N = 1 → center, N > 1 → Halton(2,3,5) indices 1…N, equal weights. `octree_adaptive`: cubic root cells of `max_cell_mm` tile the domain symmetrically (`n = ⌈L/E⌉` per axis, clipped), split into 8 while the edge criterion on 8 corners plus the center exceeds τ and `edge/2 ≥ min_cell_mm`; leaf point at the clipped centroid, `w = V_c`, `cell_id` = depth. Configuration now validates `refined_samples ≥ base_samples` and `min_cell_mm ≤ max_cell_mm` on the resolved values (defaults take part; before, only when both were given). | TEST_RESULTS #99–#100. |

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
  only). `pipeline.reconstruct_raw(raw, output_dir, *, reconstruction='cartesian2d', filter='hamming',
  save_complex=False)` needs neither the sequence nor body maps. Saving raw before capability rejection preserves
  Bloch simulation evidence even when image reconstruction is unavailable.
- D58: Historical heuristic tests are replaced, not treated as scientific acceptance criteria. Removed flip-flag,
  relative-flip classification, old oversampling-helper and 10%-endpoint assertions are replaced by independent
  complex Fourier inversion, literal nonuniform Fourier sums, polarity/point tests, receiver-phase and raw round-trip
  checks. Physical-landmark, weighting and historical scoring requirements remain. The incorrect density diagnostic
  expectation is replaced by the analytic endpoint-cell total-variation formula.

The 12 approved samplers, physical weights, LPS/RAS conventions and acquisition-native output grid remain unchanged.
EPI, 3D, radial and spiral reconstruction remain out of scope. Known backend limitations and sequence inconsistencies
must remain visible even for historical PASS cases. Final local validation is complete; see current Resume and delivery report. Deployment is not part of this delivery.


## D60 — Conventional Cartesian TSE/FSE (2026-12-06 user clarification)

The old blanket one-ADC-per-excitation rule was unnecessarily restrictive. Multiple refocused echoes are supported
using native RF purposes and native trajectory. Require a refocusing event before every echo in a multi-readout
train; EPI-like trains remain rejected. Preserve echo-dependent complex signals, RF waveforms and coordinates.
No v1 empirical echo normalization is restored. Native T1/T2 ETL-4 acquisitions passed real pipeline/export/raw
reconstruction tests. Historical 107/130-case inventories contain no conventional TSE; all 21 original sequence
acceptance states remain unchanged. The completed 107-case regression is retained, supplemented by these tests.
Evidence: WORK/state/tse_native_validation_before.json, tse_native_validation_after.json; logs/tse_contract_01.log,
tse_real_02.log; tests/test_tse_reconstruction.py and tests/test_tse_koma.py. D60 supersedes any historical blanket
TSE exclusion or one-readout requirement, without relaxing trajectory validation.

## Publication preparation (2026-12-06)

The user accepted the local milestone. Proposed commits are staged on dev-v2 for approval; nothing has been
committed, tagged, pushed or deployed. Scientific scope is unchanged. Local-only artifacts remain excluded,
personal paths in publication documents use evidence aliases, and regression flip descriptions are labelled
historical. See docs/V2_RELEASE_NOTES.md and docs/REGRESSION_REPORT.md for compatibility losses and the
unvalidated GPU/cloud boundary. Exact proposed file manifests and patches remain in the local publication review.

## 2026-12-07 readout oversampling and playground follow-up

- Kept the validated actual-coordinate Fourier reconstruction unchanged. `pipeline.py` now retains the expanded
  image grid when measured sample count, effective FOV and nominal resolution establish physical oversampling,
  even if the native trajectory remains nonuniform. The saved report keeps that nonuniform classification;
  k-space removal is still unsupported for it, with acquired coordinates and measurements retained.
- Added square/rectangular readout-axis coverage and explicit nonuniform k-space-removal reporting. The focused
  suite passed 121 tests. A real existing Pulseq raw archive replayed successfully through the browser-generated
  PowerShell CLI command   without rerunning Julia; the exact generated PowerShell command was executed with an isolated output directory.
  It reports 256 acquired samples, effective oversampling
  1.999732, a nonuniform trajectory, retained image matrix `[128,256]`, FOV `[600,300]` mm, 2.34375 mm
  readout spacing, and unchanged slice center. Requested k-space removal was correctly reported unsupported.
- Raw-reconstruction PowerShell, Git Bash and Python API commands now update with form edits. Browser verification
  exposed and fixed a Bash path conversion bug; `node --check` passes.
- One earlier GPU MTRK simulation job was still active in the existing playground server. Its job guard rejected
  another browser job; it was not cancelled or overlapped. The generated CLI raw replay completed independently.
- Updated README and playground guidance. CAMRIE-app, its frontend, upstream packages and protected branches
  were not modified. No commit or push was made.

## 2026-12-10 image readout-oversampling removal follow-up

- Connected image-mode removal to the existing Cartesian readout-removal operation: transform readout k-space
  into spatial space, center-crop to the nominal extent, transform back, then reconstruct the image. Acquired
  per-slice data remains separate, preserving raw-data and independent exported-k-space behavior.
- `tests/test_readout_oversampling.py`: 16 passed. The report note identifies whether the spatial crop was
  applied or fell back to the native trajectory. Focused `tests/test_sequence.py` inference/parity selectors:
  2 passed; `test_configuration_exposes_physical_sequence_resolution`: 1 passed. The pre-fix regression confirmed
  reconstruction received 16 oversampled samples instead of the processed 8-sample input. No full fast or slow
  suite rerun is claimed.
- Logs: `WORK/logs/20261210_1157_image_os_path_repro.log`,
  `WORK/logs/20261210_1200_image_os_implementation.log`,
  `WORK/logs/20261210_1202_readout_oversampling.log`,
  `WORK/logs/20261210_1202_sequence_inference.log`, and
  `WORK/logs/20261210_1212_sequence_configuration.log`. After final diff review,
  `tests/test_readout_oversampling.py` passed again (**16 passed, 8.14 s**;
  `WORK/logs/20261210_1220_readout_oversampling_final.log`). After the report-note correction, the suite
  passed again (**16 passed, 7.62 s**; `WORK/logs/20261210_1225_readout_oversampling_final.log`).
  No app edits, commit, or push.

## 2026-12-10 playground batch experiment feature

- Added `camrie experiment --config ...` to run multiple sampling configurations serially against shared
  body maps, sequence and prescription. Each run gets a separate output directory; an atomic JSON report
  records progress, resolved settings, sampling summaries and embedded preview images for loading into the
  playground. Expected per-run failures are recorded and later variants continue; unexpected exceptions and
  interruptions leave an explicit interrupted report.
- The playground now captures and removes sampling variants, downloads the experiment JSON plus a Python
  runner wrapper, and imports the resulting report for side-by-side review. The README documents this flow.
- Focused validation: `tests/test_experiments.py` **6 passed**; experiment CLI help, generated runner syntax,
  inline playground JavaScript syntax and browser smoke checks passed. No actual batch simulation was run.
- Evidence: `WORK/logs/20261210_1305_playground_experiments.log`. No commit, push, publication or deployment.

## 2026-12-10 sequence selection and plotting follow-up

- Added `playground_sequences/` for user-provided Pulseq `.seq` files. The playground lists files in that
  directory, selects and inspects a sequence using the server-side reader, and displays a pypulseq plot
  of RF, gradients and ADC. One selected sequence and its prescription (including rotation/translation)
  are shared across the sampling variants in a batch.
- The expected-output `.seq` fixtures in Pulseq's test repository are linked in the UI and folder
  instructions, not copied into CAMRIE-tools. Those fixtures are not guaranteed to be full imaging
  acquisitions; the existing geometry and reconstruction capability checks still apply.
- Browser smoke checks passed with the bundled sequence and a temporary upstream Pulseq `seq1.seq`;
  the sequence selector loaded, the plot rendered, and rotation/translation controls remained available.
  `tests/test_playground_server.py tests/test_experiments.py`: **9 passed**. No actual CAMRIE simulation.
- Evidence: `WORK/logs/20261210_playground_sequence_library.log`. No commit, push, publication or deployment.

## 2026-12-11 body-model library for the playground

- Section 2 (*Body model*) of the single-run and batch pages now has a library selector like the sequence
  one. `playground_bodymodels/<name>/` holds `rho`, `t1`, `t2` (optional `delta_w`) NIfTI maps and an optional
  `body_model.json` (units, description, maps kept elsewhere); the folder's `.gitignore` keeps the data out of
  Git. New module `camrie_tools/body_model_library.py` (listing, header summary, cached PNG preview, add, phantom
  creation) behind `GET/POST /api/body-models`, `GET /api/body-model-preview` and `POST /api/body-models/phantom`.
- Selecting an entry fills the map paths and units and shows axial/coronal/sagittal slices of every map; a pasted
  command that uses a listed model's maps selects it. Adding is by upload (file picker), by path (referenced, or
  copied), or by creating a phantom with the `camrie-phantom` generator. Names are validated, nothing is
  overwritten and a failed add leaves nothing behind. Unusable folders are reported with the reason.
- Validation: `tests/test_body_model_library.py` and `tests/test_playground_server.py` (**28 passed**); browser
  checks on both pages (create a phantom, add the CAMRIE-app phantom by path and by upload, duplicate-name
  conflict, selection and preview, batch spec built from a library model, command paste selects the entry). No
  simulation was run. No commit or push.

- Library page: *Add a body-model ZIP*, the ZIP that CAMRIE-app takes (`POST /api/body-models/zip`,
  `body_model_library.add_zip`). The maps are found anywhere in the ZIP from an `info.json` (role/type/name keys, as
  in the app) or by name (`rho`/`PD`/`density`, `T1`, `T2`, `dw`; exact names win over partial ones and the optional
  off-resonance map is only taken by an exact name), stored as `rho.nii.gz` ... in one library folder named after
  the ZIP. NIfTI, MHA, MHD and NRRD are read (the last three are stored as NIfTI). Extraction refuses paths that leave
  the folder, skips `__MACOSX` and hidden files, and limits the entry count and size; failures leave nothing behind.
- Batch page: the batch builder moved to the right. The form is the base configuration (paste a command or load a
  configuration to start from one); *What to vary* (sampling, body model, sequence) then *Append* variants. The base
  can be the first run (body-model and sequence batches), section 1 and 2 are never changed, and the base is a note
  at the top of the builder. Replaces the earlier tick-lists that overwrote the form.
- Validation: `tests/test_body_model_library.py` (**29 passed**, 7 new ZIP cases including zip-slip, MHA conversion,
  info.json and missing maps), `tests/test_playground_server.py`, `tests/test_experiments.py`,
  `tests/test_import_graph.py` (**77 passed** together, native Windows), browser checks of the ZIP upload (nested
  folder, `__MACOSX`, duplicate) and of a body-model batch started from a pasted command (base + appended model, the
  base refused as a variant, base unticked, removal, sequence batch). Not run: a real simulation of a body-model batch.

## 2026-12-11 progress bars

- New leaf module `progress.py` (tqdm-style `ProgressBar`, no dependency; a redrawn line with elapsed/ETA on a
  terminal, a line per 10 % when redirected; `say()` prints around an open bar). `pipeline.py`: *Preparing slices*
  bar. `simulation._run_command`: `_SimulationProgress` folds Koma's multi-line `Running simulation... NN%` output
  (blank lines, `simulated_blocks`/`rf_blocks`/`acq_samples`, ANSI codes) and the `entry i/n` lines into one
  *Simulating slice i/n* bar; unrecognised lines pass through untouched, and the error tail no longer fills with
  progress noise. `experiments.py`: `[i/n] Completed ... (batch elapsed, about X left)`.
- The playground commands now use `conda run --no-capture-output -n koma`: without it conda buffers the output until
  the end, so no bar could show during the run.
- Validation: `tests/test_progress.py` (9), import graph, simulation and experiment tests; fast suite 426 passed; a
  real 3-slice Koma run with redirected output (lines per step with ETA). Not seen live in an interactive terminal
  from here: check the in-place redraw in your PowerShell.

## 2026-12-11 off-resonance map made visible in the playground

- Finding: the Hugo birdcage `delta_w` is a uniform -2728.7 rad/s (about -434 Hz, the fat chemical shift at 3 T) on
  part of the tissue. A run without `--delta-w` leaves fat on resonance and changes the contrast.
- `camrie-playground.html`: the body-model description states whether `delta_w` is included; a library model used
  without its `delta_w` (e.g. a pasted command) shows a warning with a *Use the off-resonance map* button instead of the
  generic "not in the library" note; the output name carries `dw` or `nodw`; the batch base summary says whether
  off-resonance is used.
- Checked in the browser on the real Hugo model (notice hidden with `--delta-w`, shown without it, button fills the
  map and the name changes to `dw`; no page errors). No Python code changed.

## 2026-12-11 memory-aware slice preparation (crash with 0.25 mm spacing on 5 slices)

- Report: `camrie run ... --spacing-mm 0.25 0.25 0.25 --num-slices 5` on a 310x178x162 body failed with a
  `MemoryError` (5 preparation workers, 12 million candidates and about 5.4 million isochromats per slice) and
  another time ended with exit code `-1073741819` (a native access violation, no Python message). Consequence of D63:
  one preparation worker per slice multiplied the memory use.
- `isochromats.estimate_candidates` (regular/stratified lattices and per-voxel methods; `None` for adaptive ones,
  checked against the real counts) gives the candidates per slice; measured peak while preparing a slice is about
  310 B per candidate, planned with 500 B. `cpu.resolve_workers(..., slice_bytes=...)` limits the automatic
  preparation workers to `0.6 * available memory / slice bytes` (at least 1); explicit `parallel_slices` is respected.
  `cpu.available_memory_bytes` (psutil if installed, else Windows `GlobalMemoryStatusEx`, Linux `/proc/meminfo`,
  macOS half of the installed memory, and a container's cgroup limit); on Windows it is the smaller of free RAM and
  free commit (RAM plus pagefile), which was only 21 GB while 31 GB of RAM was free here, the likely cause of the
  silent crash.
- The run prints the estimate and the limit (`Sampling: about 12,000,000 candidate isochromats per slice ...`,
  `Memory: ... so 3 slice(s) are prepared at a time`), warns when one slice may not fit, retries a slice that raised
  `MemoryError` alone, and otherwise stops with a message naming the slice and what to change. The CLI enables
  `faulthandler`, so a native crash prints where it happened. The workers and estimate are recorded in
  `resolved.execution_workers`.
- Validation: `tests/test_cpu.py` (**21 passed**; with `test_cli_configuration.py` and `test_simulation.py` **104
  passed**); real runs of the same command: one slice and one worker prepared with a 3.8 GB peak; five slices with the
  limited workers prepared with a 10.1 GB peak and started the simulation (stopped by hand: five 5.4 million
  isochromat slices take a long time on CPU). The silent crash itself did not repeat, so the commit-limit cause is
  likely but not proven. The second pasted run (`--device gpu`, 0.5 mm) ended with the same exit code and was not
  reproduced; a 2 mm run with `--device gpu` completed.

## 2026-12-11 batch types: sampling, sequences, body models

- Experiment spec (still format version 1, older specs stay valid): optional top-level `batch_type`
  (`sampling` | `sequences` | `body_models`, recorded in the report) and runs that may override `isochromats`,
  `acquisition.sequence` and a whole `body_model` (replaced, not merged, so a shared `delta_w` or units cannot
  leak); at least one override per run; unknown keys and incomplete overrides are rejected before anything runs.
- Page: *What varies in this batch*. Sequence and body-model batches list the library entries as checkboxes;
  section 1 or 2 follows the first ticked item (the selector is disabled) and only provides the shared settings. A
  full affine is refused for a sequence batch. With the default spacing the shared sampling becomes
  `subdivisions 1 1 1` (one isochromat per voxel of each run's reference grid) so different resolutions are
  respected; an edited spacing is used for every run. Names like `batch-sequences__head-3mm__B0-3T__1sl__3seq`.
  The comparison view shows each run's sequence, body model and sampling.
- Fixed on Windows: `_write_report` could fail with `PermissionError` on `os.replace` (a scanner holding the new
  file), which also failed two existing experiment tests there; it now retries briefly.
- Validation: `tests/test_experiments.py` (**15 passed** on native Windows, new cases for sequence and body-model
  overrides, invalid overrides and unknown batch types), browser checks of all three batch types, and a real
  `camrie experiment` run of a two-sequence batch (PD and T1 spin echo, 24³ phantom) that completed with previews.
  Not run: a body-model batch with real Koma, and any of this on macOS.

## 2026-12-11 playground: load a command or configuration on the batch page

- The "Load an existing command" box is now on Single run and Batch experiments and also takes a configuration
  (JSON, or YAML such as `resolved_config.yaml`, parsed by the new `POST /api/parse-config`; a file input loads a file).
  `applyCommandText` was split into `applyRunFlags`; `flagsFromConfig` maps the sections to the same options as the CLI.
  On the batch page the sampling setup becomes the current one to add as a run (a configuration listing several
  methods loads the first, with a warning), and the batch output directory is regenerated instead of taking the
  loaded one. `n_threads`/`parallel_slices` in a configuration are ignored with a note (the form has the CPU limit).
- Validation: `tests/test_playground_server.py` (**20 passed**, also on native Windows Python), browser check on
  `/experiments` with a flow-style YAML configuration: library sequence and body model selected, B0, slices, gap,
  reference, method, spacing, jitter, seed, filter and CPU limit loaded, two runs added, invalid input reported.
  The WSL VM would not start during this check, so only native Windows was exercised.

## 2026-12-11 playground: library-only selection, sampling defaults, Reconstruction tab

- The *Advanced* sections of the run pages are gone: the sequence and map inputs are hidden state set by the library
  selectors (a pasted command still sets them, with a note when they are not library entries).
- Sampling: a method `<select>` replaces the radio list and its description sits under *Parameters for selected
  method*. The default is `regular` with `spacing_mm` equal to the reference-grid resolution: nominal sequence
  resolution (FOV/matrix, thickness) or the library body model's voxel size; the field follows it until edited
  (rounded up at 6 decimals so `ceil(L/s)` cannot add a lattice point). A pasted command without a sizing option keeps
  the package default (`subdivisions 1 1 1`). The output directory (and the batch directory) is generated from the
  features, e.g. `results/PD-Weighted-Spin-Echo__head-3mm__B0-3T__3sl__bodygrid-regular-sp3x3x3`. (Changed later the
  same day: the suggestion replaces the field whenever it changes, even if the user typed there; typing is kept until
  the next change, clearing the field brings the suggestion back, and a pasted `--output-dir` is kept the same way.)
- Independent raw reconstruction moved to its own page `/reconstruct`.
- Validation: `tests/test_playground_server.py` and `tests/test_experiments.py` (**25 passed**), browser checks of
  selecting both library entries (spacing 2.34375 2.34375 5 for the sequence, 3 3 3 for the body grid), editing and
  resetting the spacing, method descriptions, output-name regeneration, `/reconstruct` (only the raw section and its
  command) and `/experiments`. Not run: a real simulation with the spacing default. Restart the server on port 8765.

## 2026-12-11 Library page for sequences and body models

- New page `/library` in the playground: sequences (list, plot, *Add a sequence*, `POST /api/sequences`; an
  existing name is never overwritten, the file must contain a Pulseq `[BLOCKS]` section) and body models (library
  folder, list and preview, *Add existing maps*, *Create a virtual phantom* with preview). The Single run and
  Batch experiments pages only select from the two lists; their file pickers, map-adding and phantom forms are
  gone, and the phantom-by-command mode (a `camrie-phantom` command before the run) is removed (a pasted
  `camrie-phantom` command is ignored with a note). Maps or a sequence outside the library stay available under
  *Advanced*, and a note appears when the maps are not a library model. Missing selections now read "select a
  sequence/body model from the library".
- Page opened from disk: no routes, so the library-folder chooser appears in section 2 of the run page.
- Validation: `tests/test_playground_server.py` (**19 passed**, new cases for the three page routes and the
  sequence upload), browser checks on `/library` (add a sequence, duplicate refused, plot; preview and create a
  phantom; add maps by upload and by path), `/` (select both, command assembled, outside-library note, pasted
  command) and `/experiments` (select both, run added, batch command ready), and the file: page (chooser moved).
  Native Windows server not restarted; the server on port 8765 must be restarted to get `/library`.

## 2026-12-11 one Julia process for a whole batch

- `camrie experiment` starts one Julia session (`simulate_batch.jl --serve`, driven by `simulation.JuliaSession` /
  `julia_session`) and every run of the batch simulates in it, so Julia and the GPU kernels are compiled once
  (about 40-80 s) instead of once per run. Single `camrie run` is unchanged (one process per run). The session reads one
  JSON job per line and answers with a marker line; a failed job does not stop it, a dead process is restarted by the
  next job. Real GPU check: first run 84 s of Julia time (72 % compilation), second run 2.9 s.
- The experiment JSON may start with a BOM (Windows editors).

## 2026-12-12 precompiled Julia warm-up (`camrie-install-julia --warmup`)

- Measured on the RTX laptop GPU (PD spin echo, ~350k spins): first-run start-up 131 s → about 40-46 s; an end-to-end
  `camrie run --device gpu` took 60 s with compilation at 10 % of the Julia time. The simulation itself is unchanged.
- New Julia package `julia/CamrieWarmup` (PrecompileTools workload on the bundled PD spin-echo sequence). The installer
  copies it into the Julia project (lines tagged `# [cuda]` / `# [cpu]` select the variant), adds it with
  `PRESERVE_DIRECT` and precompiles. `simulate_batch.jl` loads it first when present.
- The `-O3` launch flag was removed: the cache is only used with the flags it was built with (`-O3` forced a
  recompilation, ~350 s).
- CUDA has to be a hard dependency of the warm-up package; a weak-dependency extension kept only ~half the gain.
- Not done: macOS/Metal variant, Linux check, Docker/Batch image integration (`camrie-install-julia --warmup` there).
- Automation: `camrie-install-julia --auto` picks CPU/GPU from `nvidia-smi`; a successful `--warmup` verifies that the
  package loads and writes `CamrieWarmup/.camrie_warmup.json` (variant, Julia/Koma/CUDA versions, package hash);
  `camrie doctor [--fix]` reports `missing` / `stale` / `ok` and rebuilds; `simulate_batch.jl` only warns if the cache
  cannot be loaded.

## 2026-12-11 slice preparation in separate processes

- Isochromat generation is numpy and Python code that holds the GIL, so the preparation workers (threads) did not use
  the cores. `pipeline.run_resolved` now prepares slices with a `ProcessPoolExecutor` (`_prepare_slice`); one worker
  runs in-process. Results are identical (the randomness depends only on seed and indices). A killed worker
  (`BrokenProcessPool`) or `MemoryError` sends the slice to the one-at-a-time retry. Process start-up costs a few seconds
  on Windows (spawn), so the gain is for large slices. A real 3-slice run was prepared in parallel and simulated.
  Simulation is still one Julia process, slices one after another.

## 2026-12-11 all available CPU cores by default (D63)

- `camrie_tools/cpu.py`: `available_cpus` (affinity and cgroup quota), `cpu_budget(percent)`, `resolve_workers`.
  `execution.cpu_percent` (default 100) replaces the fixed 4 Julia threads and 1 preparation worker; `n_threads` and
  `parallel_slices` are now optional explicit overrides (`null` = automatic). `camrie run --cpu-percent PCT`; the
  playground has one field, "CPU limit (% of available cores)", and the command only gets `--cpu-percent` below 100.
  `run_slice_batch` and the installation smoke test default to every core too.
- CAMRIE-app: `n_threads`, `parallel_slices` and the new `cpu_percent` are optional (also `CAMRIE_THREADS`,
  `CAMRIE_PARALLEL_SLICES`, `CAMRIE_CPU_PERCENT`); the job `info` reports the counts actually used. The payload guide
  tells the WebGUI to stop sending thread counts. `event_v2.json` no longer carries them.
- Validation: `tests/test_cpu.py` (budget, container quota, overrides, validation, YAML reload), CLI/YAML property
  tests extended, 25 app tests. Real native-Windows runs of the 32³ phantom with the PD spin echo, 2 slices: 16 threads at
  100 % and 4 at 25 % gave images equal to 2e-6 (peak 26.6). The WSL Julia is not installed, so only the worker counts
  (8 and 4) were checked there.

## 2026-12-11 body-model library: phantom preview, selectable folder, disk mode

- *Preview phantom* (`POST /api/body-models/phantom-preview`) renders a phantom's maps without saving anything;
  *Create in library* now takes an optional name (`two-layer-32x32x32-2mm`, with `-2`, `-3` if taken).
- The library folder is guessed (`playground_bodymodels/` next to the page) and changeable: *Library folder* on the
  page (`POST /api/body-model-directory`, remembered in `~/.camrie/playground_settings.json`), `camrie-playground
  --body-model-dir`, or `CAMRIE_BODY_MODEL_DIR` (option > environment > remembered > default).
- Portability (Windows, Linux, macOS): pathlib only; map names matched case-insensitively; `~` expanded; hidden
  names ignored; manifest paths with `\` or `/` resolve on any OS; a `C:\...` path given to a Linux/WSL server maps
  to `/mnt/c/...`. A page opened from disk guesses the toolbox folder from its `file:` URL (drive, UNC and POSIX
  forms) and lists a folder chosen with *Choose folder…* (previews, adding and creating need the server).
- Validation: `tests/test_body_model_library.py` and `tests/test_playground_server.py` (**41 passed**), browser
  checks in server mode (preview without saving, auto-named create, folder change through a `C:\...` path, bad
  folder, reset, upper-case map name) and in disk mode (guess, listing built from `File` objects carrying
  `webkitRelativePath`, corrected path, units from `body_model.json`). The native directory dialog could not be
  driven by the test browser. Only Linux/WSL and a native Windows server were exercised; macOS was not run.
## 2026-12-11 matrix read from the sequence, never supplied


- Decision D62 (DESIGN_V2.md): `(Ny, Nx)`, the readout oversampling, the FOV and the slice thickness always come from
  the Sequence_File. The `matrix`, `fov_mm` and `slice_thickness_mm` inputs and the `--geometry` sidecar are removed
  from the Python API (`run_pipeline`), the `acquisition` YAML keys, the CLI (`--matrix`, `--fov-mm`,
  `--slice-thickness-mm`, `--geometry`), the playground page (no manual metadata fields; pasted flags are ignored with
  a warning) and the CAMRIE-app payload (`matrix`, `fov_mm`, `slice_thickness_mm` and `geometry.slice.thickness_mm`
  fail the job before any download; `tools_matrix_from_frontend` is deleted and the app records the FOV and thickness
  camrie-tools used). Example payloads, `scripts/run_cloud_test.py` and `scripts/test_deployment.py` no longer send
  them. A sequence missing one of them fails with an error naming it.
- Pulseq readout inference now tolerates off-grid end/ramp samples outside one contiguous uniform kx plateau
  (>= 75% of each profile), accepts a constant tilt of the readout line, and treats a measured oversampling within 1%
  of 1 as no oversampling. Before: the bundled PD/T1/T2 SE and GRE files were rejected for a single off-grid last
  sample per profile (6.2%) or a tilted readout, and the IXI files wrongly inferred `Nx=191` instead of 192. Now
  (real files): bundled SE/GRE -> 128, 2x; IXI T1 TSE/GRE/SE, PD TSE, se_t1w -> 192, 1x; tse_ETL1_T1w -> 150, 1x.
  A radial or direction-changing readout is still refused (tests).
- Validation: fast suite **337 passed, 5 skipped, 1 failed** (`test_manifest_pin`: the local
  `~/.camrie/julia/Manifest.toml` pins `v0.2.0`, a pre-existing environment mismatch unrelated to this change);
  CAMRIE-app `test_app_geometry` **22 passed**; browser check of the playground page. The slow real-Koma suite
  was not rerun; `tests/test_tse_koma.py` and `tests/test_koma_landmark_geometry.py` no longer pass `matrix`.
  Log: `WORK/logs/20261211_fast_suite_matrix_removal.log`. No commit or push.

## Auto isochromat spacing (D63)

- spacing_mm: auto picks per-axis lattice spacing d = max(min(0.5/k_max, cap), 0.05 mm) from the sequence gradient moments (sequence_k_extent), preventing lattice-aliasing ghosts with far fewer isochromats. Coherent lattices that violate k*d <= 0.5 are warned. Pulseq only. Documented in README (Isochromat spacing and ghosting) and the playground guide box.


- Open item (D63): spacing auto is Pulseq-only. Supporting .mtrk needs an adapter from .mtrk events to per-block gradient areas (reset at excitation, flip at refocusing), validated against T1-Weighted_Spin_Echo .seq vs .mtrk (same k_max). Documented in README and the playground guide box.

