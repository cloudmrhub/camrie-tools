# TEST_RESULTS — CAMRIE v2

One entry per test, check or suite execution (R23.3). Full stdout/stderr of every run is in the referenced log
(`WORK` denotes the separately retained local evidence directory; suite runs: `RL\logs\<step>.log`). Results are read back only
through `WORK\tools\summarize.py`. `PY` = the Python executable in the `koma` environment.

## Tolerances

- **Structural equivalence (R22.2):** after each structural refactoring step, isochromat positions, Integration_Weights
  (ρ as written in Phase 1; v1 has no weights), simulated raw signal and reconstructed images must be identical to the
  pre-step outputs or equal within **relative 1e-10 for CPU runs with identical thread count** (n_threads 1, same seed
  and Slice_Batch layout). A difference beyond this is recorded with its maximum absolute difference and the step is
  failed (R22.3).
- Scientific tests state their own tolerance in the assertion and report measured value, expected value and
  tolerance on failure (R19.9, R19.11).

## Unit_Test_Suite runs

- 2026-12-03 16:47 and 17:00 (task 1.10, existing tests, `PY -m pytest TOOLS\tests -q` with `JULIA_PROJECT` = each
  KomaInterface candidate): 46 passed, 2 failed, 7 skipped both times. Pre-existing failures (Julia-independent):
  `test_installation_smoke::test_julia_installer_command_adds_expected_packages`,
  `test_package_installation::test_julia_installer_command_shape` (POSIX `/tmp` path expected, Windows path built).
  Entries #27, #33.
- 2026-12-03 17:18 (task 1.11, after the `_julia.py` default pin and the matching `rev` literal update in the same
  two tests; `JULIA_PROJECT=~\.camrie\julia`): 46 passed, 2 failed, 7 skipped. Same 2 failures; remaining cause only
  the POSIX `/tmp` path assertion (unresolved, pre-existing; installer tests are rewritten in 18.1). Entry #45.

## Entries

Counts are checks (c) or cases for non-pytest runs. All times 2026-12-03, local (-05:00).

| # | Time | Task | Command / run | Pass | Fail | Skip | Failing ids → resolution | Log |
|---|---|---|---|---|---|---|---|---|
| 1 | 14:58:21 | 1.1 | `PY WORK\tools\starting_state.py` — Starting_State_Record, Backups, backup sha256 verification, suite checksum manifest | 2000 files verified; 1300 suite files recorded | 0 | 0 | – | `WORK\logs\20261203-145821_starting_state.log` |
| 2 | 15:02:45 | 1.2 | `PY WORK\tools\dev_v2_branches.py` check-only pre-check (APP, TOOLS, WEBGUI) | 3 repos | 0 | 0 | – | `WORK\logs\20261203-150245_dev_v2_precheck.log` |
| 3 | 15:02:59 | 1.2 | `PY WORK\tools\dev_v2_branches.py` — `git switch -c dev-v2` + post-verify (status set, file sha256, index, stash, protected branch) | 3 repos, ALL_OK | 0 | 0 | – | `WORK\logs\20261203-150259_dev_v2_branches.log` |
| 4 | 15:07:45 | 1.3 | `PY WORK\tools\environment_record.py` (incl. `julia WORK\tools\julia_env_query.jl` for `~\.camrie\julia` and the pipeline context) | both Julia queries exit 0; installed vs local: no differences (13 files) | 0 | 0 | – | `WORK\logs\20261203-150745_environment_record.log`; dumps `20261203-150745_julia_deps_camrie_project.json`, `_pipeline_context.json` |
| 5 | 15:14:23 | 1.4 | `PY WORK\tools\resolve_suite_paths.py verify` (unset → today's paths; set → inside scratch RL) | 33 c | 0 | 0 | – | `WORK\logs\20261203-151423_resolve_suite_paths.log`; `WORK\state\resolve_suite_paths_20261203-151423.json` |
| 6 | 15:15:40 | 1.4 | `WORK\logs\20261203-151540_check_tools_1_4.ps1` — tier_c_ids unset/scratch, `--compare` (0 same / 3 altered), runner child-env/exit-code mechanism, summarize on synthetic inputs | 5 c | 0 | 0 | – (synthetic pytest log contains an intended failure) | `WORK\logs\20261203-151540_check_tools_1_4.log` |
| 7 | 15:16:24 | 1.4 | `PY WORK\tools\summarize.py suite/pytest` on a synthetic RL and two synthetic pytest logs (1 and 25 failures; 20-line cap, "… N more") | 3 inputs, output capped | 0 | 0 | – (failures listed are synthetic input) | `WORK\logs\20261203-151624_check_summarize_1_4.log` |
| 8 | 15:16:42 | 1.4 | `PY WORK\logs\20261203-151642_verify_suite_checksums.py` (protected suite files vs 1.1 manifest) | 1300 | 0 | 0 | – | `WORK\logs\20261203-151642_verify_suite_checksums.log` |
| 9 | 15:20:24 | 1.5 | `PY WORK\tools\baseline_precheck.py` | git/camrie_tools/julia ok | 1 c | 0 | `suite 1.4` (patch does not apply to pre-1.4 backups) → checker defect: patch saved with CRLF, suite files LF; fixed in the checker (see #11) | `WORK\logs\20261203-152024_baseline_precheck.log` |
| 10 | 15:20:44 | 1.5 | `PY WORK\tools\baseline_precheck.py` (rerun) | git/camrie_tools/julia ok | 1 c | 0 | `suite 1.4` (current != pre-1.4 + patch) → same checker defect; CRLF normalisation added | `WORK\logs\20261203-152044_baseline_precheck.log` |
| 11 | 15:21:05 | 1.5 | `PY WORK\tools\baseline_precheck.py` (rerun after checker fix) | all c, OVERALL ok (suite = pre-1.4 + 1.4 patch for 4 files; camrie_tools 13/13 inside TOOLS) | 0 | 0 | resolved | `WORK\logs\20261203-152105_baseline_precheck.log` |
| 12 | 15:21:19 | 1.5 | verify suite checksums before the Fresh_Baseline | 1300 | 0 | 0 | – | `WORK\logs\20261203-152119_verify_suite_checksums_pre_baseline.log` |
| 13 | 15:21:21–16:09:26 | 1.5 | **Fresh_Baseline** `WORK\tools\run_suite_at.ps1 -Label baseline` (locate, `run_suite.py --tiers AB`, tier C list, `--tiers C`, `--report`), 2885 s, all steps exit 0 | 107 cases run (A: PASS 12, NON-CARTESIAN 4, ORIENT 3, GRID-MISMATCH 2; B: PASS 60; C: PASS 20, ORIENT 6) | 0 runner errors | 0 | non-PASS verdicts are the baseline state, not failures of this run | `SUITE\runs_baseline_20261203-152121\logs\{locate,tiers_AB,tier_c_list,tiers_C,report}.log`; record `WORK\state\baseline_run_20261203-161041.json` |
| 14 | 16:10:41 | 1.5 | `PY WORK\tools\baseline_postcheck.py` (107 dirs/status/rows, 26 tier C, protected 1300/1300, no new protected files, camrie_tools inside TOOLS) | OVERALL ok | 0 | 0 | – | `WORK\logs\20261203-161041_baseline_postcheck.log` |
| 15 | 16:18:30 | 1.6 | `PY WORK\tools\baseline_provenance.py` (superseded by #16; same summary) | – | – | – | superseded | `WORK\logs\20261203-161830_baseline_provenance_superseded.log` |
| 16 | 16:19:43 | 1.6 | `PY WORK\tools\baseline_provenance.py` — provenance, R3.9 counts, tier C freeze, `read_sequence_params_v1` | cases 107 = folders 107; tier C 26 (rows == generated == regenerated); 52 sequence files, 0 reader errors; code same as 1.3; copies identical | 0 | 0 | – | `WORK\logs\20261203-161943_baseline_provenance.log`; `WORK\state\provenance_20261203-161943.json` |
| 17 | 16:20:08 | 1.6 | verify suite checksums after 1.6 | 1300 | 0 | 0 | – | `WORK\logs\20261203-162008_verify_suite_checksums_after_1_6.log` |
| 18 | 16:23:42 | 1.7 | copy `results.json` → `baseline_results.json`, sha256 compare | identical (8dc9e71b…) | 0 | 0 | – | record `WORK\state\historical_copy_20261203-162342.json` |
| 19 | 16:24:55 | 1.8 | `PY -m pip install --no-deps -e TOOLS` | installed camrie-tools-1.1 | 0 | 0 | – | `WORK\logs\20261203-162455_pip_install_editable.log` |
| 20 | 16:25:32 | 1.8 | `PY -m pip install --dry-run --report … PyYAML hypothesis` | would install PyYAML 6.0.4, hypothesis 6.170.27, sortedcontainers 2.4.0 | 0 | 0 | – | `WORK\logs\20261203-162532_pip_dryrun_pyyaml_hypothesis.log` |
| 21 | 16:25:40 | 1.8 | `PY -m pip install PyYAML hypothesis` | 3 packages installed | 0 | 0 | – | `WORK\logs\20261203-162540_pip_install_pyyaml_hypothesis.log` |
| 22 | 16:25:58 | 1.8 | `PY -m pip check` | "No broken requirements found." | 0 | 0 | – | `WORK\logs\20261203-162558_pip_check.log` |
| 23 | 16:26:42 | 1.8 | `PY WORK\tools\camrie_tools_location.py` for the app.py/local_test.py (`calculation\src`), TOOLS test and suite import contexts | 4 probes, `camrie_tools` inside TOOLS in all | 0 | 0 | – | `WORK\state\camrie_tools_locations_20261203-162642.jsonl`; `WORK\state\pip_changes_20261203-162642.json` |
| 24 | 16:41:11 | 1.10 | `PY WORK\tools\pin_env_hashes.py record` — sha256 of the working Julia env files before the evaluation (v1.12 Project fc21d8e3…, Manifest d8c4834e…, LocalPreferences 06a9c39e…; `.camrie\julia` Project df1f2562…, Manifest c90e33aa…) | 5 files | 0 | 0 | – | `WORK\state\pin_env_hashes_before_20261203-164111.json` |
| 25 | 16:43:18 | 1.10 | `WORK\tools\pin_evaluate.ps1 -Name a_0.1.6_778cee8d` attempt 1: setup by `Pkg.add(PackageSpec(url, rev=778cee8d…); preserve=PRESERVE_ALL)` in the candidate copy | env_hashes_pre ok, copy ok | setup exit 1 | rest not run | `Unsatisfiable requirements detected for package CUDA_Driver_jll [4ee394cb]` (pinned 13.3.0, CUDA_Runtime_jll 0.23.0 needs 13.3.1 under the registry updated by this call) → the copied working manifest cannot be re-resolved; setup changed to a text edit of only the KomaInterface manifest entry + `Pkg.instantiate()` (no resolve), `pin_edit_manifest.py`. Candidate Manifest was unchanged by the failed add (sha256 = working d8c4834e…); env_hashes_post IDENTICAL. Empty RL `runs_pin_a_0.1.6_778cee8d_20261203-164318` and the candidate dir were removed (status kept in WORK\logs) | `WORK\logs\pin_a_0.1.6_778cee8d_20261203-164318_{env_hashes_pre,setup,env_hashes_post}.log`, `…_status_attempt1.json` |
| 26 | 16:46:06–16:57:08 | 1.10 | `WORK\tools\pin_evaluate.ps1 -Name a_0.1.6_778cee8d -Rev 778cee8d… -Tree ec5114ba…` (candidate (a); `JULIA_PROJECT` = `WORK\julia_candidates\a_0.1.6_778cee8d` in each child only), all steps exit 0 except pytest | edit_manifest: 1 line (`repo-rev` master → 778cee8d…); deps 282 = 282, only change KomaInterface `git_revision`; setup tree ec5114ba, source `packages\KomaInterface\DCYDC` (same dir as Fresh_Baseline); env hashes pre/mid/post IDENTICAL | see #27–#30 | – | – | `WORK\logs\pin_a_0.1.6_778cee8d_20261203-164606_*.log`; RL `SUITE\runs_pin_a_0.1.6_778cee8d_20261203-164606` |
| 27 | 16:47:23 | 1.10 | (a) `PY -m pytest TOOLS\tests -q` (cwd TOOLS) — first Unit_Test_Suite run of this work | 46 | 2 | 7 | `test_installation_smoke::test_julia_installer_command_adds_expected_packages`, `test_package_installation::test_julia_installer_command_shape`: assert `'--project=/tmp/camrie-julia'` but the installer builds `--project=C:\tmp\camrie-julia` on Windows (POSIX path in the test) → pre-existing, Julia-independent; unresolved (installer/tests are reworked in Phase 4) | `…164606_pytest.log` |
| 28 | 16:47:5x | 1.10 | (a) `PY -m camrie_tools._installation_check --project-dir <cand>` | KomaInterface OK, CUDA.jl OK, CUDA functional true, "installation check passed" | 0 | 0 | – | `…164606_install_check.log` |
| 29 | 16:48:05 | 1.10 | (a) `julia WORK\tools\pin_load_sequences.jl` — `KomaInterface.read_seq` on the 21 unique Fresh_Baseline Sequence_Files (`WORK\state\pin_seq_list.json`, sha256 re-verified) | 21 | 0 | 0 | – | `…164606_load_seqs.log`, `…_load_seqs.json` |
| 30 | 16:55:5x | 1.10 | (a) `PY WORK\tools\run_cases_subset.py --case-ids A-52836e35,B-e0d18c39,C-02790d4e,B-dc165e4a` into RL(pin_a) (case definitions = baseline case.json; `camrie_tools` inside TOOLS), then `pin_compare_recon.py` vs RL(baseline) | 4 cases PASS = baseline; reconstructions bitwise identical (size, origin/spacing/direction equal, max abs diff 0) | 0 | 0 | – | `…164606_{locate,cases,compare}.log`, `…_compare.json` |
| 31 | 17:0x | 1.10 | (a) `julia WORK\tools\pin_probe.jl` with `JULIA_PROJECT=<cand>` (cwd `APP\calculation`, plain `julia` as the v1 pipeline) | active project = candidate, KomaInterface 0.1.6 tree ec5114ba rev 778cee8d | 0 | 0 | – | `…164606_probe.log` |
| 32 | 16:58:47–17:10:26 | 1.10 | `WORK\tools\pin_evaluate.ps1 -Name b_v0.2.0 -Rev f932f4f4… -Tree 6b26808b… -Version 0.2.0` (candidate (b), tag v0.2.0 as in both Dockerfiles; `JULIA_PROJECT` = `WORK\julia_candidates\b_v0.2.0` in each child only), all steps exit 0 except pytest | edit_manifest: 3 lines (tree, rev, version) inside the KomaInterface entry; deps 282 = 282, only KomaInterface changed (0.1.6→0.2.0, tree, rev); setup tree 6b26808b, source `packages\KomaInterface\dsteQ`; env hashes pre/mid/post IDENTICAL | see #33–#37 | – | – | `WORK\logs\pin_b_v0.2.0_20261203-165847_*.log`; RL `SUITE\runs_pin_b_v0.2.0_20261203-165847` |
| 33 | 17:00:1x | 1.10 | (b) `PY -m pytest TOOLS\tests -q` | 46 | 2 | 7 | same 2 failures as #27 (pre-existing, Windows path; also with (a)) → unresolved, Phase 4 | `…165847_pytest.log` |
| 34 | 17:00:2x | 1.10 | (b) `PY -m camrie_tools._installation_check --project-dir <cand>` | KomaInterface OK, CUDA.jl OK, CUDA functional true, passed | 0 | 0 | – | `…165847_install_check.log` |
| 35 | 17:00:32 | 1.10 | (b) `julia pin_load_sequences.jl` on the 21 Fresh_Baseline Sequence_Files | 21 (summaries equal to (a): blocks, duration, ADC samples, gradient/RF sums) | 0 | 0 | – | `…165847_load_seqs.log`, `…_load_seqs.json` |
| 36 | 17:08:2x | 1.10 | (b) `julia pin_probe.jl` (plain julia, child env) | active project = candidate, KomaInterface 0.2.0 tree 6b26808b from `dsteQ` | 0 | 0 | – | `…165847_probe.log` |
| 37 | 17:08:27 | 1.10 | (b) `run_cases_subset.py` (same 4 cases, `camrie_tools` inside TOOLS) + `pin_compare_recon.py` vs RL(baseline) | 4 PASS = baseline; reconstructions bitwise identical (max abs diff 0, affine equal) | 0 | 0 | – | `…165847_{locate,cases,compare}.log`, `…_compare.json` |
| 38 | 17:1x | 1.10 | `PY WORK\tools\pin_verify_source.py` for both installed KomaInterface dirs vs their commits | 12/12 blobs equal after CRLF→LF for 778cee8d (`DCYDC`) and f932f4f4 (`dsteQ`); 0 raw-equal (CRLF checkout, D16) | 0 | 0 | first version compared raw bytes only (all "different") → CRLF normalisation added | `WORK\logs\pin_verify_source_20261203.log` |
| 39 | 17:1x | 1.10 | `PY WORK\tools\pin_deps_diff.py` default env vs `~\.camrie\julia` (1.3 dumps) | 7 differences: Adapt 4.6.1/4.7.0, SciMLPublic 1.1.0/1.2.0, 5 direct-dep flags | – | – | finding D17 (corrects D3) | `WORK\logs\pin_deps_diff_default_env_vs_camrie_project.json` |
| 40 | 17:15:2x | 1.11 | Backup `~\.camrie\julia\{Project,Manifest}.toml` → `WORK\backups\julia_camrie_pre_1.11\` + `PY pin_env_hashes.py record` | 2/2 copies sha256-equal (Project df1f2562…, Manifest c90e33aa…) | 0 | 0 | – | `…\backups\julia_camrie_pre_1.11\backup_manifest.json`; `WORK\state\pin_env_hashes_before_1.11_20261203-171525.json` |
| 41 | 17:15:3x | 1.11 | `PY WORK\tools\pin_edit_manifest.py ~\.camrie\julia --rev 778cee8d…` | 1 line changed (`repo-rev` master → 778cee8d…), all inside `[[deps.KomaInterface]]` | 0 | 0 | – | `WORK\logs\20261203-171525_pin_1.11_edit_manifest.log` |
| 42 | 17:16 | 1.11 | `julia --project=~\.camrie\julia WORK\tools\pin_1.11_instantiate_verify.jl` (`Pkg.instantiate()` without resolve, `Pkg.dependencies`, `Pkg.status`) | PIN_CHECK OK: KomaInterface 0.1.6 tree ec5114ba… git_revision 778cee8d…, source `packages\KomaInterface\DCYDC`; KomaMRI 0.10.4; no download, 1 extension re-precompiled | 0 | 0 | – | `WORK\logs\20261203-171525_pin_1.11_instantiate.log` |
| 43 | 17:17 | 1.11 | Manifest diff (backup vs current, current vs reference (a)) + `julia --project=~\.camrie\julia -e 'using KomaInterface, KomaMRI; …'` | Project.toml 0 changed lines; Manifest 1 changed line (repo-rev); KomaInterface block = reference (a); vs reference only Adapt 4.7.0/4.6.1, SciMLPublic 1.2.0/1.1.0 (D17, pre-existing); load OK: KomaInterface 0.1.6, KomaMRI 0.10.4 | 0 | 0 | – | `…171525_pin_1.11_manifest_diff.log`, `…171525_pin_1.11_load_check.log` |
| 44 | 17:17 | 1.11 | `PY pin_env_hashes.py compare …before_1.11…json` | only `~\.camrie\julia\Manifest.toml` differs (expected); default env `~\.julia\environments\v1.12` identical | 0 | 0 | exit 1 = expected difference | `WORK\logs\20261203-171525_pin_1.11_env_hashes.log` |
| 45 | 17:18:27 | 1.11 | `PY -m pytest TOOLS\tests -q -rf` (`JULIA_PROJECT=~\.camrie\julia`) | 46 passed / 2 failed / 7 skipped | 46 | 2 | `test_installation_smoke::test_julia_installer_command_adds_expected_packages`, `test_package_installation::test_julia_installer_command_shape`: pre-existing POSIX-path assertion, unresolved (18.1); `rev` literal updated to the pin; `build_julia_command` contains the commit, not `master` | `WORK\logs\20261203-171827_pin_1.11_pytest.log` |
| 46 | 2026-12-03 17:21:47 | 1.12 | `PY -m pytest tests\test_pin_consistency.py -q -rs` (cwd TOOLS; new file) | 5 | 0 | 0 | – (Installer default via AST of `_julia.py`, `DockerfileFargate`/`DockerfileGpu` `--branch`, `~\.camrie\julia` Manifest `[[deps.KomaInterface]]` `repo-rev`: all = `778cee8d…` full 40-hex; no skips: APP and Manifest present). PowerShell `*>` wrote the log as UTF-16; re-encoded to UTF-8 in place (content unchanged) so `summarize.py` parses it | `WORK\logs\20261203-172147_pytest_pin_consistency.log` |
| 47 | 2026-12-03 17:25:07 | 1.13 | `PY -m pytest tests -p no:cacheprovider -q -rfs` (cwd `WORK\tools`; new `tests\test_run_location.py`, `tests\test_summarize.py`; WORK tools only, not part of the camrie-tools suite) | 9 | 0 | 0 | – (resolver: suite modules imported in a child with SUITE_* → scratch RL in tmp_path, all 8 output paths inside RL, tier C source = RL\results.json, SUITE top level/`__pycache__` unchanged; unset → today's paths; `run_suite_at.ps1 -RootOverride` existing root → exit 2 "refusing", free root → exit 0, nothing created, no pointer/RL; summarize pytest/suite/log on 5 302-line pytest log, 6 000-row results + 61 steps, 50 000-line log: ≤ 20 lines, "N more" exact). No suite case run; no `runs_t13*` in SUITE, no `run_location_t13*` in `WORK\state` | `WORK\logs\20261203-172507_pytest_work_tools_1.13.log` |
| 48 | 2026-12-03 17:28:05 | 1.14 | `julia WORK\tools\julia_env_query.jl` for the default env (`JULIA_PROJECT` unset) and `~\.camrie\julia` (`JULIA_PROJECT` set) + `pin_deps_diff.py` vs the 1.3 dumps | 3 | 0 | 0 | – (282 deps each; default env now = Fresh_Baseline graph, 0 changes; `~\.camrie\julia` 1.3 → now: only KomaInterface `git_revision` master → 778cee8d…; Fresh_Baseline graph vs `~\.camrie\julia` now: 8 entries differ, see #49) | `WORK\logs\20261203-172805_pin_1.14_deps.log`, `…172805_julia_deps_{default_env,camrie_project}_1.14.json`, `…172805_pin_1.14_diff_*.json` |
| 49 | 2026-12-03 17:29 | 1.14 | `PY -B WORK\tools\pin_1.14_identity.py` (new; source-tree sha256 vs `RL(baseline)\provenance\provenance.json`, numerical graph = name/version/tree_hash/source per entry) | 1 | 0 | 0 | – Source: only `camrie_tools/_julia.py` differs (1.11 Installer default, not on the simulation path); app.py, local_test.py, APP `MRI_pipeline.py`, top-level `MRI_pipeline.py`, other TOOLS\src files identical; no new files. Graph used by subsequent runs (`~\.camrie\julia`, D19) vs Fresh_Baseline (default env): numerical changes Adapt 4.6.1 → 4.7.0, SciMLPublic 1.1.0 → 1.2.0 (different tree hashes and package dirs); symbolic/flag only: KomaInterface `git_revision`, 5 direct-dep flags. `full_suite_required: True` (D23). First version listed `src\MRI_pipeline.py` as new (it is recorded under `top_level_MRI_pipeline`) → record matching fixed, rerun | `WORK\logs\20261203-172805_pin_1.14_identity.log`; `WORK\state\pin_1.14_identity_20261203-172805.json` |
| 50 | 2026-12-03 17:30:05 | 1.14 | `PY -B WORK\tools\camrie_tools_location.py TOOLS` from TOOLS, SUITE and `APP\calculation\src` (R22.10) | 3 | 0 | 0 | – all three resolve `TOOLS\src\camrie_tools`, `inside_tools` true (TOOLS on `dev-v2`) | `WORK\logs\20261203-173005_pin_1.14_locate.log` |
| 51 | 2026-12-03 17:30:05 | 1.14 | `PY -m pytest tests -q -rfs -p no:cacheprovider` (cwd TOOLS, `JULIA_PROJECT=~\.camrie\julia`) | 51 | 2 | 7 | `test_installation_smoke::test_julia_installer_command_adds_expected_packages`, `test_package_installation::test_julia_installer_command_shape`: pre-existing POSIX `/tmp` path assertion, unresolved (18.1); same as #45; +5 = `test_pin_consistency.py` | `WORK\logs\20261203-173005_pin_1.14_pytest_tools.log` |
| 52 | 2026-12-03 17:31:01 | 1.14 | `PY -m pytest tests -p no:cacheprovider -q -rfs` (cwd `WORK\tools`, after adding the optional `-JuliaProject` to `run_suite_at.ps1`) | 9 | 0 | 0 | – (backward compatibility: `-RootOverride` tests unchanged and passing) | `WORK\logs\20261203-173101_pin_1.14_pytest_work_tools.log` |
| 53 | 2026-12-03 17:32–18:17 | 1.14 | Full Orientation_Test_Suite via `WORK\tools\run_suite_at.ps1 -Label v2_pin -JuliaProject ~\.camrie\julia` (`JULIA_PROJECT` set in every child; all other steps as the Fresh_Baseline; `RL(v2_pin)` = `SUITE\runs_v2_pin_20261203-173206`) | 107 cases | 0 | 0 | – State `completed`, every step exit 0 (locate, julia_project, tiers_AB, tier_c_list, tiers_C, report); tier C list equals the frozen list (`tier_c_ids.py --compare`, exit 0). Counts: A PASS 12 / NON-CARTESIAN 4 / ORIENT 3 / GRID-MISMATCH 2; B PASS 60; C PASS 20 / ORIENT 6 = identical to `RL(baseline)`. `camrie_tools` inside TOOLS (`locate.log`). `-JuliaProject` is optional (absent: no env var, no julia_project step; #52 passes); the value is recorded in `RL\logs\status.json` `runner_env.JULIA_PROJECT` and `RL\provenance\julia_deps.json` | `RL(v2_pin)\logs\*.log`, `RL(v2_pin)\logs\status.json`, `WORK\state\run_location_v2_pin_20261203-173206.json` |
| 54 | 2026-12-03 17:50 | 1.14 | `PY WORK\tools\pin_compare_recon.py RL(baseline) RL(v2_pin) OUT` + `PY WORK\tools\pin_1.14_compare_verdicts.py … OUT RECON` (per-case verdict, `data/reconstruction.nii.gz` size, origin/spacing/direction, max abs diff, voxel-array identity) | 107 | 0 | 0 | – **No differences.** 107/107 verdicts equal (0 changes; both RLs have the same 107 case IDs), all four metrics (dice/corr as written/best) max abs diff 0.0, reconstruction shape and affine equal in 107/107, voxel arrays bitwise identical in 107/107 (max abs diff 0.0, relative max 0.0, relative L2 0.0). The Adapt 4.7.0 / SciMLPublic 1.2.0 difference has no numerical effect on the suite. First run of the verdict script hit `KeyError: 'dice_as_written'` (results rows lack that field for some verdicts); script fixed to skip missing metrics, rerun | `WORK\logs\20261203-175000_pin_1.14_recon_compare.{log,json}`, `…175000_pin_1.14_verdicts.{log,json}` |
| 55 | 2026-12-03 17:52 | 1.14 | Protected-file check: `PY WORK\logs\20261203-151642_verify_suite_checksums.py WORK\state\suite_checksums_20261203-145821.json` + `pin_env_hashes.py record/compare` + `git branch --show-current` | 1300 files + 7 env entries | 0 | 0 | – 1300 protected suite files (historical runs, report, results*.json, payloads, bodymodel, logs, source) unchanged, 0 differ/missing. Default env `~\.julia\environments\v1.12` (Project, Manifest, LocalPreferences): unchanged vs the pre-1.10 and pre-1.11 records. `~\.camrie\julia`: Project.toml unchanged, only Manifest.toml differs (the 1.11 `repo-rev` change). TOOLS and APP on `dev-v2`. `camrie_tools` location = TOOLS (#50, #53) | `WORK\logs\20261203-175200_pin_1.14_verify_suite_checksums.log`, `…175500_pin_1.14_env_hashes.log`, `WORK\state\pin_env_hashes_after_1.14_20261203-175500.json` |
| 56 | 2026-12-03 17:55 | 1.14 | Smoke_Test availability check (`pyproject.toml`, `src\camrie_tools`) | – | – | – | – Not run: the v2 Smoke_Test (`camrie-reconstruction-smoke`, task 18.3) is not implemented; only the v1 `_reconstruction_smoke` exists and is skipped by default in the unit suite (#51). The Smoke_Test runs in task 18.7 (R20.10) | – |
| 57 | 2026-12-03 18:23–18:29 | 3.1 | `PY WORK\harness\run_v1.py` (v1 `camrie_tools.MRI_pipeline.run_pipeline`, debug=True, n_threads=1, parallel_slices=1, seed 12345, `JULIA_PROJECT=~\.camrie\julia`; cases pd_mtrk_axial = suite A-52836e35, pd_seq_oblique_a4 = B-e0d18c39, t1_mtrk_sagittal = C-02790d4e; kwargs from the `RL(baseline)` run.log, bodymodel_rho_only rho/t1/t2) | 3 cases | 0 | 0 | – v1 outputs stored in `WORK\harness\v1\<case>\` (phantom_*.h5, k.npz, recon.npz, recon_header.json, series_spec.json, run_meta.json; 21 files, 2 MB). `camrie_tools` inside TOOLS (`camrie-tools\src`), TOOLS on `dev-v2`. Git status of TOOLS and APP identical before/after (`WORK\state\gitstatus_{before,after}_3.1_*.txt`) | `WORK\logs\20261203-182301_harness_run_v1.log` |
| 58 | 2026-12-03 18:29 | 3.1 | `PY WORK\harness\compare.py --tag selfcheck` (adapter = `camrie_tools.MRI_pipeline.run_pipeline`, i.e. a second independent v1 run vs the stored v1) | 3 cases | 0 | 0 | – **Identity: max abs diff 0.0 for positions, rho (and t1, t2, t2s, dw, slice_geometry), raw signal, images, image header and series_spec in all 3 cases (bitwise).** CPU, n_threads=1, parallel_slices=1: bitwise reproducible, so the relative 1e-10 criterion (R22.2) is not weakened | `WORK\logs\20261203-182925_harness_compare_selfcheck.log`, `WORK\state\harness_compare_20261203-182927_selfcheck.json` |
| 59 | 2026-12-03 18:35 | 3.1 | `PY WORK\harness\compare.py --seed none --cases pd_mtrk_axial --tag unseeded_probe` (global numpy RNG not seeded) | 1 case | 0 | 0 | – Also identical (0.0): spin placement for `voxel_center_boundary_refine` draws no random numbers in this case. The harness still seeds `np.random` (12345) as a safeguard for the `random*` spin methods | `WORK\logs\20261203-183545_harness_compare_unseeded_probe.log`, `WORK\state\harness_compare_20261203-183546_unseeded_probe.json` |
| 60 | 2026-12-03 18:37 | 3.1 | Negative check of `hcommon.compare_dirs` (stored `pd_mtrk_axial` copied to scratch; the image maximum changed by relative 1e-6) | 1 | 0 | 0 | – Detected: `images` ok=False, relative max diff 9.3e-07 (compare.py exits 1 when any quantity fails) | console only (scratch removed) |

| 61 | 2026-12-03 18:42 | 3.2 | pyflakes on sequence.py (clean) and MRI_pipeline.py (only the 5 warnings that existed before: unused datetime/Path/Union,
esolved_gap, an f-string without placeholders) | 2 files | 0 | 0 | – import check; no undefined names | console |
| 62 | 2026-12-03 18:43 | 3.2 | PY -m pytest tests -q -p no:cacheprovider (TOOLS) after the move and the test import updates | 53+7 | 2 | 7 | 51 passed / 2 failed (pre-existing installer POSIX-path tests) / 7 skipped = baseline; no new failure | `WORK\logs\20261203-184300_task3.2_pytest.log` |
| 63 | 2026-12-03 18:48 | 3.2 | `JULIA_PROJECT=~\.camrie\julia; PY WORK\harness\compare.py` (adapter unchanged: camrie_tools.MRI_pipeline.run_pipeline) | 3 cases | 0 | 0 | **Identity in all 3 cases: max abs diff 0.0 for positions, rho/t1/t2/t2s/dw/slice_geometry, raw signal, images, image header, series_spec** | `WORK\logs\20261203-184240_task3.2_harness.log`, `WORK\state\harness_compare_20261203-184243.json` |
| 64 | 2026-12-03 18:46 | 3.2 | `PY WORK\harness\compare_read_sequence_params.py` (new; camrie_tools.sequence.read_sequence_params for the 52 suite Sequence_Files vs RL(baseline)\provenance\read_sequence_params_v1.json: output, error and stdout) | 52 | 0 | 0 | 52 compared, 0 different | `WORK\logs\20261203-184322_task3.2_readseq.log` |
| 65 | 2026-12-03 18:51 | 3.3 | `python -m pyflakes` (geometry.py, MRI_pipeline.py, sequence.py, test_affine_geometry.py, test_sequence_matrix.py) | 5 files | 0 | 0 | no undefined names. Remaining warnings pre-existing: MRI_pipeline unused datetime/Path/Union and f-string without placeholders, geometry `resolved_gap` (moved unchanged), test_affine_geometry unused `sitk`. Unused `dataclass`/`Optional`/`Tuple` imports caused by the move were removed from MRI_pipeline.py | `WORK\logs\20261203-185102_3.3_pyflakes.log` |
| 66 | 2026-12-03 18:53 | 3.3 | `PY -m pytest TOOLS\tests -q -p no:cacheprovider` (`JULIA_PROJECT=~\.camrie\julia`) after the move and test import updates | 51+7 | 2 | 7 | 51 passed / 2 failed (pre-existing installer POSIX-path tests) / 7 skipped = baseline; no new failure | `WORK\logs\20261203-1853_3.3_pytest.log` |
| 67 | 2026-12-03 19:00-19:06 | 3.3 | `JULIA_PROJECT=~\.camrie\julia; PY WORK\harness\compare.py` (adapter unchanged) | 3 cases | 0 | 0 | **Identity in all 3 cases: max abs diff 0.0 for positions, rho/t1/t2/t2s/dw/slice_geometry, raw signal, images, image header, series_spec.** `camrie_tools` inside TOOLS (dev-v2) | `WORK\logs\20261203-1900_3.3_harness_compare.log`, `WORK\state\harness_compare_20261203-185155.json` |
| 68 | 2026-12-03 19:06 | 3.3 | `PY WORK\harness\compare_read_sequence_params.py` | 52 | 0 | 0 | 52 compared, 0 different | `WORK\logs\20261203-1900_3.3_params_compare.log` |
| 69 | 2026-12-03 19:00 | 3.4 | pyflakes substitute (`python -m pyflakes` not installed in koma; AST undefined-name/unused-import check) on body_model.py and MRI_pipeline.py | 2 files | 0 | 0 | body_model.py: no undefined names, no unused imports. MRI_pipeline.py: no undefined names; unused `datetime`/`Path`/`Union` are pre-existing; the `build_rotation_matrix` import that the move made unused was removed | console |
| 70 | 2026-12-03 19:01 | 3.4 | `PY -m pytest tests -q` (TOOLS) after the move | 51+7 | 2 | 7 | 51 passed / 2 failed (pre-existing installer POSIX-path tests) / 7 skipped = baseline | `WORK\logs\20261203-185937_task3.4_pytest.log` |
| 71 | 2026-12-03 19:05-19:15 | 3.4 | `JULIA_PROJECT=~\.camrie\julia; PY WORK\harness\compare.py` (adapter unchanged) then `PY WORK\harness\compare_read_sequence_params.py` (an earlier overlapping launch was killed and its logs deleted; this is the single clean run) | 3 cases + 52 files | 0 | 0 | **Identity in all 3 cases (every max abs diff 0.0: positions, rho/t1/t2/t2s/dw/slice_geometry, raw signal, images, header, series_spec); read_sequence_params 52 compared, 0 different** | `WORK\logs\20261203-190500_task3.4_compare.log`, `WORK\logs\20261203-190500_task3.4_rsp.log`, `WORK\state\harness_compare_20261203-190449.json` |
| 72 | 2026-12-03 19:20 | 3.5 | AST undefined-name/unused-import check (isochromats.py, MRI_pipeline.py) | 2 files | 0 | 0 | isochromats.py: no undefined names, no unused imports. MRI_pipeline.py: no new warnings (unused List/Path/Union/datetime pre-existing; `math` import removed as now unused) | console |
| 73 | 2026-12-03 19:15 | 3.5 | `PY -m pytest tests -q` (TOOLS) after the move | 51+7 | 2 | 7 | 51 passed / 2 failed (pre-existing installer POSIX-path tests) / 7 skipped = baseline. (log 191521; a duplicate overlapping launch caused by a tool glitch was killed) | `WORK\logs\20261203-191521_task3.5_pytest.log` |
| 74 | 2026-12-03 19:25-19:45 | 3.5 | `JULIA_PROJECT=~\.camrie\julia; PY WORK\harness\compare.py` (adapter unchanged), one clean run after killing two overlapping launches | 3 cases | 0 | 0 | **Identity in all 3 cases (PASS, max abs diff 0.0: positions, rho/t1/t2/t2s/dw, raw signal, images)** | `WORK\logs\20261203-task3.5_compare_final.log` |
| 75 | 2026-12-03 19:46 | 3.5 | `PY WORK\harness\compare_read_sequence_params.py` | 52 | 0 | 0 | 52 compared, 0 different | `WORK\logs\20261203-task3.5_rsp.log` |
| 76 | 2026-12-04 09:51 | 3.6 | AST undefined-name/unused-import check (simulation.py, MRI_pipeline.py) | 2 files | 0 | 0 | no undefined names; imports made unused by the move (`subprocess`, `Any`, `Dict`) removed | console |
| 77 | 2026-12-04 09:51 | 3.6 | `WORK\tools\run_step_checks.ps1 -Task 3.6`: `PY -m pytest tests -q -rfs` (TOOLS, `JULIA_PROJECT=~\.camrie\julia`) | 51+7 | 2 | 7 | 51 passed / 2 failed (pre-existing installer POSIX-path tests) / 7 skipped = baseline | `WORK\logs\20261204-095125_task3.6_pytest.log` |
| 79 | 2026-12-04 10:10 | 3.7 | `run_step_checks.ps1 -Task 3.7` (pytest, harness compare, read_sequence_params) | 3 cases + 52 files + 53 tests | 1 | 7 | Harness identity 3/3 (all 0.0), read_sequence_params 0 different. pytest 50/3/7: new failure `test_orientation::RemoveOversamplingTests::test_central_half_survives_round_trip` = **my transcription error** in `cartesian2d.remove_readout_oversampling_kspace` (`axes=1` instead of `axis=1` in `np.fft.fft`), not covered by the harness (remove_os unused in its cases). Fixed (#80) | `WORK\logs\20261204-101046_task3.7_pytest.log` (UTF-16), `…_task3.7_compare.log`, `…_task3.7_rsp.log`, `WORK\state\harness_compare_20261204-101129_task3.7.json` |
| 80 | 2026-12-04 10:23 | 3.7 | `PY -m pytest tests -q -rfs` after the fix; `PY WORK\tools\ast_verbatim.py` (new: reconstructs the v1 file from git HEAD with CRLF, sha256 23ce31506c43 = Fresh_Baseline provenance, compares source segments of every moved top-level name) | 53 tests + 50 moved names | 2 | 7 | pytest 51/2/7 = baseline (the 2 pre-existing installer POSIX-path failures). Verbatim check: sequence.py 17/17, geometry.py 15/15, body_model.py 3/3, isochromats.py 8/8, simulation.py 5/5, cartesian2d.py 2/2, MRI_pipeline.py 5/5 source-identical to v1 (comments included) | `WORK\logs\20261204-102303_task3.7_pytest_rerun.log` |
| 78 | 2026-12-04 09:52 | 3.6 | same script: `PY harness\compare.py --tag task3.6` and `compare_read_sequence_params.py` | 3 cases + 52 files | 0 | 0 | **Identity 3/3 (every max abs diff 0.0); read_sequence_params 52 compared, 0 different.** No Julia/simulation process was running before launch | `WORK\logs\20261204-095125_task3.6_compare.log`, `…_task3.6_rsp.log`, `WORK\state\harness_compare_20261204-095205_task3.6.json` |
| 81 | 2026-12-04 10:25–10:32 | 3.8 | `git mv`-equivalent `MRI_pipeline.py` → `pipeline.py` (Move-Item); `main()` and argparse removed; `normalize_spin_methods` → `normalize_isochromat_methods` (no alias); `__init__.py` exports only `__version__` (`importlib.metadata`); `simulate_batch_path` → `simulation.py`, `sequence_path` → `sequence.py`; `pyproject.toml` 2.0.0, `py-modules` and the `camrie-koma-pipeline`/`camrie-example` scripts removed; `PY -m pip install --no-deps -e TOOLS` + `pip check` | install | 0 | 0 | camrie-tools 2.0.0 installed; `camrie_tools.__file__` inside TOOLS, `__version__ == importlib.metadata.version == 2.0.0`; console scripts `camrie-install-julia`, `camrie-reconstruction-smoke`, `camrie-test-installation`; pip check clean | `WORK\logs\20261204-1029*_task3.8_pip_install_editable.log` |
| 83 | 2026-12-04 10:41 | 3.9 | `PY -m pytest test_app_geometry.py -q -rfs` (cwd `APP\calculation\src`, `JULIA_PROJECT=~\.camrie\julia`) after switching `app.py`, `geometry_align.py`, `dev\local_console.py`, `SUITE\probe_sequences.py`, `SUITE\predict_from_conversion.py`, `calculation\run_local_test.sh`, `test_app_geometry.py` (docstring) to `camrie_tools.pipeline` and `normalize_isochromat_methods`; `python -c "import app, geometry_align"` | 16 | 0 | 0 | 16 passed; `app.pipeline.__name__ == camrie_tools.pipeline`. No change to TOOLS source in 3.9, so the 3.8 harness identity (#82) applies unchanged | `WORK\logs\20261204-104126_task3.9_app_pytest.log` |
| 82 | 2026-12-04 10:31 | 3.8 | `run_step_checks.ps1 -Task 3.8` (harness adapter now `camrie_tools.pipeline.run_pipeline`) | 3 cases + 52 files + 53 tests | 2 | 7 | pytest 51/2/7 = baseline (pre-existing installer POSIX-path failures). **Harness identity 3/3 (all max abs diffs 0.0); read_sequence_params 52 compared, 0 different** | `WORK\logs\20261204-103130_task3.8_{pytest,compare,rsp}.log`, `WORK\state\harness_compare_20261204-103146_task3.8.json` |
| 84 | 2026-12-04 11:00 | 3.10 | v1 files deleted (D33); `run_step_checks.ps1 -Task 3.10` (now `pytest tests -m "not slow"`) | 57 tests + 3 harness cases + 52 files | 2 | 7 | pytest 55 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 7 skipped / 2 deselected (slow): 51 − 2 deleted tests (`test_root_and_packaged_julia_entrypoints_match`, `test_packaged_example_sequence_is_parseable`) + 6 new (`test_reconstruction_point_source.py`). **Harness identity 3/3 (0.0), read_sequence_params 0 different.** Reference search (TOOLS code/tests and APP code dirs) found no live reference to a deleted file | `WORK\logs\20261204-110042_task3.10_{pytest,compare,rsp}.log`, `WORK\state\harness_compare_*_task3.10.json` |
| 85 | 2026-12-04 11:11–11:17 | 3.10 | `WORK\tools\run_slow_tests.ps1 -Task 3.10` = `PY -m pytest tests -m slow` (`JULIA_PROJECT=~\.camrie\julia`; real Julia/KomaMRI) | 2 | 0 | 0 | 2 passed in 358 s: `test_landmarks_recovered_in_world_space[aligned]` and `[oblique]` (migrated `e2e_koma_affine_check.py`, in-plane centroid error ≤ half a voxel for all three landmarks). No Julia process was running before launch | `WORK\logs\20261204-111127_task3.10_pytest_slow.log` |
| 86 | 2026-12-04 11:20 | 3.11 | `PY -m pytest tests/test_import_graph.py -q` (new) | 9 | 0 | 0 | AST import rules for geometry, sequence, body_model, isochromats, simulation, reconstruction (configuration is added automatically when the module exists); no core module imports `pipeline`/`cli`; `camrie_tools.MRI_pipeline` → `ModuleNotFoundError`; no `normalize_spin_methods` in `isochromats`/`pipeline` | console |
| 87 | 2026-12-04 11:19–12:07 | 3.12 | Fast Unit_Test_Suite `PY -m pytest tests -m "not slow"` (cwd TOOLS) + app tests `pytest test_app_geometry.py`; `camrie_tools_location.py` from SUITE, `APP\calculation\src` and TOOLS (location tool updated to import `camrie_tools.pipeline`); full suite `WORK\tools\run_suite_at.ps1 -Label v2_phase1 -JuliaProject ~\.camrie\julia` (`RL(v2_phase1)` = `SUITE\runs_v2_phase1_20261204-111937`) | 66 + 16 tests, 107 cases | 2 | 7 | pytest 64 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 7 skipped / 2 deselected (slow); app tests 16 passed; all three locations inside TOOLS; suite state `completed`, every step exit 0 (locate, julia_project, tiers_AB, tier_c_list, tiers_C, report); tier C list equals the frozen list (`tier_c_ids.py --compare`: SAME) | `WORK\logs\20261204-111859_task3.12_{pytest,app_pytest}.log`, `RL(v2_phase1)\logs\*.log`, `WORK\state\run_location_v2_phase1_20261204-111937.json` |
| 88 | 2026-12-04 12:10–12:15 | 3.12 | Comparison with `RL(baseline)` by script: `pin_compare_recon.py`, `pin_1.14_compare_verdicts.py`; `verify_suite_checksums.py`; `pin_env_hashes.py compare` | 107 cases + 1300 files | 0 | 0 | **No differences:** per-tier counts equal (A PASS 12 / NON-CARTESIAN 4 / ORIENT 3 / GRID-MISMATCH 2; B PASS 60; C PASS 20 / ORIENT 6), 0 verdict changes, all four metrics max abs diff 0.0, 107/107 reconstructions bitwise identical (shape, affine equal), 1300 protected suite files unchanged, Julia env hashes identical to the post-1.14 record, TOOLS/APP on `dev-v2`. Phase 1 is a structural refactor with no numerical change | `WORK\logs\20261204-1210_phase1_{recon_compare,verdicts,verify_suite_checksums}.{log,json}` |
| 89 | 2026-12-04 11:30–12:30 | 5.1–5.4, 5.6–5.8 | New tests `tests\test_configuration.py` (Properties 1, 3, 5 + method-list errors + resolved/run_record round trip) and `tests\test_cli_configuration.py` (Property 2 API = YAML = CLI and CLI > YAML > default; Property 4 18 mutations through API, YAML and CLI, unknown YAML keys, `apply_hamming` in YAML, CLI conflicts, argparse errors), each property one `@given` with `max_examples=100` | 21 | 0 | 0 | All pass. Findings fixed on the way: (1) a CLI value `--subdivisions` over a YAML `spacing_mm` (or the reverse) now replaces it (they are alternative cell-size controls, `cli.merge_raw`), (2) `store_true` options (`--save-*`, `--debug`) have no negative form, so an absent flag is "not given" and the precedence property draws them only when true. Property 4 runs with `subprocess.run/Popen` patched to fail, and checks `output_dir` is not created | `PY -m pytest tests/test_configuration.py tests/test_cli_configuration.py` (console) |
| 90 | 2026-12-04 12:17–12:27 | 5.5 | `run_step_checks.ps1 -Task 5.5` (public `run_pipeline` is now v2; the v1 function is private `_run_pipeline_staged` and the harness adapter points at it) + rerun of the fast suite after one test update | 3 cases + 52 files + 83 tests | 2 | 7 | **Harness identity 3/3 (0.0), read_sequence_params 0 different.** pytest 81 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 7 skipped / 2 deselected. `test_affine_geometry::test_run_pipeline_output_grid_defaults_to_body` asserted a v1 default (`output_grid="body"`) on the public function; it now checks the retained internals (`test_staged_pipeline_output_grid_defaults_to_body`) until 6.2 replaces them | `WORK\logs\20261204-121724_task5.5_{pytest,compare,rsp}.log`, `WORK\logs\20261204-122621_task5.5_pytest_rerun.log` |
| 91 | 2026-12-04 13:05–13:10 | 5.9 | `PY WORK\tools\payload_diff_5.9.py` (new: every case of `all_cases` through the pre-1.4 backup of `cases.py` and through the new one; the old payload minus the removed fields must equal the new payload); `verify_suite_checksums.py` (Historical_Payloads and the other protected files); app tests `pytest test_app_geometry.py` | 130 cases + 1300 files + 18 tests | 0 | 0 | **0 payloads differ beyond the removed fields** (`sequences[].spin_factor/slice_padding/spins_per_voxel/spin_method`, `sequences[].geometry.ui.spin_factor/slice_padding`); 1300 protected files unchanged; app tests 18 passed. App test changes (R17.7): `test_affine_and_converted_matrix_reach_run_pipeline` no longer asserts `output_grid` (a removed argument) and now asserts that with an affine neither `slice_normal` nor `isocenter_mm` is passed and no legacy key is in the call; `test_legacy_payload_uses_body_grid_and_no_affine` → `test_normal_prescription_payload_passes_normal_and_isocenter_without_affine` (body grid is gone; it asserts normal and isocenter are passed, no affine, no legacy key); new `LegacyParameterTests` (case-insensitive path listing; the job fails with status 500 before `resolve_tissue_maps`/download) | `WORK\logs\20261204-130824_task5.9_app_pytest.log`, `WORK\logs\20261204-1308*_task5.9_payload_diff.log` |
| 92 | 2026-12-04 13:13–13:15 | 5.10 | `camrie_tools` location from SUITE, `APP\calculation\src`, TOOLS (all inside TOOLS); fast suite `PY -m pytest tests -m "not slow"`; `WORK\tools\run_representative_cases.ps1 -Label v2_2_1 -StagedReference` (4 representative cases via the real app path `local_test.py` → `app.py` → v2 `run_pipeline`, `CAMRIE_STAGED_REFERENCE_RUN=1`, `JULIA_PROJECT=~\.camrie\julia`; `RL(v2_2_1)` = `SUITE\runs_v2_2_1_20261204-131300`) | 83 tests + 4 cases | 2 | 7 | pytest 81 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 7 skipped / 2 deselected. Cases: A-52836e35, B-e0d18c39, C-02790d4e, B-dc165e4a all PASS->PASS, **reconstructions bitwise identical to the Fresh_Baseline** (max abs diff 0.0, shape and affine equal). This is a genuine equivalence, not an assumed one: the v2 call passes the same effective inputs as the v1 call (spin_factor 1 = no `spin_factor` field, margin 0 → `slice_padding` 0.5, method `voxel_center_boundary_refine`, `output_grid="sequence"`, no sequence rewriting, same affine and matrix). Numerical values before/after: identical | `WORK\logs\20261204-131450_task5.10_pytest.log`, `WORK\logs\20261204-131300_v2_2_1_{cases,compare}.{log,json}` |
| 93 | 2026-12-04 13:20–13:30 | 6.1–6.9 | New tests `tests\test_geometry_prescription.py` (Properties 7, 9, 11 tools part; R7.8 consistency; AcquisitionGeometry, SimulationDomain, configuration hook) and `tests\test_geometry_export.py` (Properties 6, 10, 30; qform/sform agreement; shape/affine guards leave no file; temp file removed; R19.6 orientation examples for axial, sagittal, coronal, oblique, in-plane rotation by 0/37/-112.5 deg, isocenter offset), app test class `MatrixOrderTests` (Property 11 app part); each property one `@given`, `max_examples=100` | 31 tools + 2 app | 0 | 0 | All pass. Measured, not assumed: NIfTI round trip max deviation within 1e-6 (rotation/scale) and 1e-3 mm (translation), raw header `srow_x/y/z` equal `diag(-1,-1,1,1) @ A` and `qoffset` = RAS origin (rows 0 and 1 negated), qform = sform rotation for right-handed affines (left-handed affines are carried by the sform, `write_nifti` accepts both handednesses); every one of 5 distortions (readout flip, phase flip, slice flip, in-plane transpose, 1-voxel shift) of a correct export fails at least one landmark check; positions agree with independently computed coordinates within 1e-6 mm | `PY -m pytest tests/test_geometry_prescription.py tests/test_geometry_export.py` (console) |
| 94 | 2026-12-04 13:27–13:35 | 6.10 | Fast suite `pytest -m "not slow"` + app tests; location check (SUITE, APP, TOOLS inside TOOLS); `run_representative_cases.ps1 -Label v2_2_2 -StagedReference` (`RL(v2_2_2)` = `SUITE\runs_v2_2_2_20261204-132919`); final fast suite after deleting `assemble_native_grid_volume`/`SequenceGridAssemblyError` and the v1 tests of the body-grid and v1 packing paths | 99 tests + 20 app tests + 4 cases | 2 | 7 | pytest 97 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 7 skipped / 2 deselected; app tests 20 passed; **4 cases PASS->PASS, reconstructions bitwise identical to the Fresh_Baseline with equal affines** with the new `write_nifti` export (all four payloads carry an affine, so they were already on the native grid; the body-grid output for non-affine payloads is removed, a scientific change with no suite case) | `WORK\logs\20261204-132726_task6.10_{pytest,app_pytest}.log`, `WORK\logs\20261204-132919_v2_2_2_{cases,compare}.{log,json}`, `WORK\logs\20261204-133236_task6.10_pytest_final.log` |
| 95 | 2026-12-04 13:36–13:38 | 7.1–7.4 | New `tests\test_body_model.py` (Property 21 against an independent scipy trilinear reference on random affines/grids, each map through its own affine, voxel centers return the stored value, extent boundary; one test per tissue rule: outside extent, partial volume, clipping, T1/T2 not clipped, non-finite; Δω absent = exactly 0; missing/unreadable map named; meter headers; LPS read and center; Property 24 units) and two new Property 4 mutations (`bad_delta_w_unit`, `missing_t2`) through API, YAML and CLI | 27 | 0 | 0 | All pass (25 body-model/import-graph + the extended Property 4 run) | `PY -m pytest tests/test_body_model.py tests/test_cli_configuration.py` (console) |
| 96 | 2026-12-04 13:37–13:42 | 7.5 | Fast suite + app tests + location check; `run_representative_cases.ps1 -Label v2_2_3 -StagedReference` (`RL(v2_2_3)` = `SUITE\runs_v2_2_3_20261204-133925`) after removing the anti-alias smoothing and the missing-T2 default from the staged path | 111+20 tests + 4 cases | 2 | 7 | pytest 111 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 7 skipped / 2 deselected; app tests 20 passed. **Before/after (vs Fresh_Baseline): A-52836e35 (axial, aligned with the body grid, no smoothing was applied) bitwise identical; the three oblique cases changed, all still PASS: B-dc165e4a max abs 0.0938 (rel. max 0.66 %, rel. L2 0.23 %), B-e0d18c39 0.1649 (1.12 %, 0.26 %), C-02790d4e 0.1230 (1.76 %, 0.26 %).** Classified as the intended scientific change (smoothing removed, R10.x), not a structural regression; verdicts unchanged | `WORK\logs\20261204-133925_v2_2_3_{cases,compare}.{log,json}`, `WORK\logs\*_task7.5_{pytest,app_pytest}.log` |
| 97 | 2026-12-04 13:40–13:55 | 8.1, 8.7, 8.10, 8.12, 8.14 | Smoke test of all 12 methods on a uniform body (sequence reference: weights sum to the domain volume 768 mm³ for all 12; body reference for the 10 non-domain-level methods); fast suite + app tests after the rewrite; `run_representative_cases.ps1 -Label v2_8_1` with `source_fingerprint.py` before/after (`RL(v2_8_1)` = `SUITE\runs_v2_8_1_20261204-135313`, 45 source files unchanged during the run); `scale_check.py` least-squares scale of each reconstruction against the Fresh_Baseline | 20 + 4 cases | 0 | 0 | 4 cases PASS. Plain comparison: bitwise = False, rel. L2 26.47–26.49 % in every case (a constant scale). **Scale fit: 27.4658 (A-52836e35), 27.4860 (B-e0d18c39), 27.4750 (C-02790d4e), 27.4803 (B-dc165e4a) = voxel volume 2.34375²·5 = 27.4658 mm³ (M0 = ρ·w); residual after scaling 1.4e-5 (axial) and 2.5e-3, 2.6e-3, 2.2e-3 (oblique, the removed smoothing, D38).** Fast suite before the new tests: 94 passed / 2 pre-existing failures / 6 skipped; app tests 20 passed | `WORK\logs\20261204-135313_v2_8_1_{cases,compare}.log`, `WORK\state\fingerprint_v2_8_1_20261204-135313_{before,after}.json`, `WORK\scratch_v1\scale_check.py` |
| 98 | 2026-12-04 14:05–14:30 | 8.2–8.6, 8.8, 8.9 | New `tests\test_isochromats.py` + `tests\isochromat_support.py`: Property 8 (one isochromat at every voxel center, world and acquisition positions against `slice_affine`), Property 12 (containment, weights tile the domain for every method, margin adds samples without moving slice samples), Property 13 (sub-cell centers, `spacing_mm` ceil lattice with clipped cells and fixed points), Property 23 (native body voxel centers vs brute force, oblique domain and body rotations; sub-positions tested individually), Property 22 (M0 = ρ·w once, phantom arrays), Property 14 (per-voxel counts and containment, stratified one point per sub-cell within the jitter window, Halton 2/3/5 and Sobol 1-D stratification, shared sets, random mean/variance, `sobol_rotated` stays in its cell with 24 proper rotations), Property 19 (bit-for-bit reproducibility per method, provenance, stochastic vs deterministic, streams independent of generation order), tissue errors and parameter-fit errors | 19 | 0 | 0 | All pass (5.9 s) | `PY -m pytest tests/test_isochromats.py` (console) |
| 99 | 2026-12-04 14:30–14:50 | 8.11, 8.13, 8.15, 8.16 | New `tests\test_isochromats_adaptive.py`: Property 16 (Poisson separation, coverage ≤ 2r, weights equal an independent brute-force Voronoi quadrature, analytic bisector weights, voronoi fractions, boundary stencil), Property 18 (refinement set equals the independently computed criterion for the three adaptive methods; uniform body never refined; boundary voxels get the 27 stencil and keep their volume), Property 17 (octree leaves tile the domain, split rule, minimum cell, clipped roots), Property 15 (12 methods × 3 settings with margins, method lists, masking never renormalises, Steiner-bounded body-reference convergence at three resolutions, per-body-voxel volume). **Mutation check** (`WORK\scratch_v1\mutation_check.py`): 6/6 deliberately wrong samplers (Halton index shift, `regular` at cell corners, unequal Poisson weights, weight applied twice, halved edge criterion, doubled gradient criterion) are detected | 16 + 6 mutations | 0 | 0 | All pass (12 s); 6/6 mutations DETECTED | `PY -m pytest tests/test_isochromats_adaptive.py`; `PY WORK\scratch_v1\mutation_check.py` |
| 100 | 2026-12-04 14:55–15:10 | 8.17 | Property 4 extended: 28 method-parameter mutations (every parameter below and above its range, wrong lengths and fractions, unknown parameter, parameter of another method, `refined_samples` below the base (also the default base), `min_cell_mm` above `max_cell_mm` (also the default max), the two domain-level methods with reference `body`) through the API, YAML and CLI; the test is now parametrized over every mutation (before: `sampled_from`, which would miss names). The configuration check of the two parameter relations now uses the resolved values | 57 | 0 | 0 | All pass (first run found `min_cell_mm` above the default maximum accepted: fixed in `configuration._parameters`; argparse rejects three malformed values itself with exit 2, which the test now accepts) | `PY -m pytest tests/test_cli_configuration.py` (console) |
| 101 | 2026-12-04 15:15–15:20 | 8.1–8.17 (pre-M2a) | Fast suite `pytest -m "not slow"` + app tests, after all 8.x changes (before the M2a full suite; no source edits follow) | 178 + 20 | 2 | 6 | pytest 176 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 6 skipped / 2 deselected; app tests 20 passed | `PY -m pytest tests -m "not slow"` (console) |
| 102 | 2026-12-04 14:16–14:58 | 8.19 | **M2a full suite** `RL(v2_m2a)` = `SUITE\runs_v2_m2a_20261204-141636` via `WORK\tools\run_with_provenance.ps1 -Label v2_m2a` (location check inside TOOLS; no simulation process of mine running before the start; `JULIA_PROJECT=~\.camrie\julia`; only other `julia.exe` was the idle VS Code editor process PID 158280). **Provenance bracket:** `source_fingerprint.py` sha256 of 45 imported source files before and after: *unchanged during the run*; git HEAD and branch of TOOLS `efbb618a`, APP `3b3a77db`, WEBGUI `8cb8c03b` all `dev-v2` and unchanged, `git status` hash unchanged in all three repositories. All steps exit 0 (tiers_AB 14:16–14:48, tiers_C 14:48–14:57, report) | 107 cases | 0 | 0 | **Verdicts per tier vs Fresh_Baseline: tier B PASS 60 = 60; tier C PASS 20, ORIENT 6 = baseline; tier A PASS 12, NON-CARTESIAN 4, ORIENT 3 = baseline, and the two baseline GRID-MISMATCH cases (A-a88674b8, A-adba1e55, `testData_se2dms_mtrk`) are now NOT-RUN (HTTP 500).** No PASS was lost or gained; 105/107 verdicts equal. The two 500s are the v2 reconstruction check `slice 0 reconstruction: shape (768, 128), expected the matrix (128, 128) (Ny, Nx)`: this MTRK encodes 768 ADC samples while its metadata gives nF = 128, OS 2 (a pre-existing inconsistency; v1 returned a [128, 768, 2] grid, verdict GRID-MISMATCH, see D45). Tier C list (generated from the new tier A verdicts) equals the frozen 26 ids (`tier_c_ids.py --compare`, SAME) | `WORK\logs\20261204-141633_v2_m2a_run.log`, `SUITE\runs_v2_m2a_20261204-141636\{results.json,logs,report}`, `WORK\state\provenance_run_v2_m2a_20261204-141634.json`, `WORK\state\m2a_verdict_compare.json` |
| 103 | 2026-12-04 14:58–15:00 | 8.19 | M2a image comparison and integrity checks: `WORK\tools\m2a_scale_compare.py` (scale-aware, `WORK\state\m2a_scale_compare.json`) on the 105 cases with a reconstruction in both runs; suite checksum re-verification | 105 cases | 0 | 0 | **Every v2 image equals the baseline times the reference voxel volume:** scale/voxel-volume 0.99995–1.00000 (tier A, n = 19), 1.00000–1.00094 (B, n = 60), 1.00022–1.00633 (C, n = 26); residual after scaling median 7.3e-6 (A, max 9.9e-5), 2.3e-3 (B, max 3.2e-3), 5.6e-3 (C, max 2.6e-2). Sizes, origins and directions are identical in all 105. The tier B/C residuals are the intended removal of the body smoothing (D38) plus the `regular` sampler replacing the v1 default sampler. Only outlier: C-10ac45e8 (2.6 %), verdict PASS both runs, Dice 0.969 → 0.971, corr 0.753 → 0.772. Largest verdict-metric change across the suite: Dice 0.002, corr 0.019. Checksums: **1300/1300 protected files unchanged** | `WORK\logs\20261204-1459_m2a_verify_suite_checksums.log` |
| 104 | 2026-12-04 14:59–15:03 | 8.19 | Slow real-Koma landmark tests on the v2 API (`run_slow_tests.ps1 -Task 8.19`, source fingerprint unchanged before/after: 45 files) | 2 | 0 | 184 deselected | `test_landmarks_recovered_in_world_space[aligned…]` and `[oblique…]` pass (170 s) | `WORK\logs\20261204-145951_task8.19_pytest_slow.log`, `WORK\state\fingerprint_slow_8.19_20261204-145949_{before,after}.json` |
| 105 | 2026-12-04 15:05–15:10 | 10.1 | Smoke test of the new reader on both bundled `.seq` and `.mtrk`; fast suite + app tests after the rewrite (reader, resolve checks, pipeline, geometry cleanup, deletion of `sequence_matrix.py`/`test_sequence_matrix.py`) | 208 + 20 | 2 | 5 | pytest 206 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 5 skipped / 2 deselected; app tests 20 passed. PD `.seq`: nP 128, nF_raw 256, n_adc 32768, FOV 300, TR 3.99998 s, TE 9.97 ms, nF and oversampling `None`; T1 `.seq` TR 0.59998 s | `PY -m pytest tests -m "not slow"` (console) |
| 106 | 2026-12-04 15:10–15:25 | 10.2–10.5 | New `tests\test_sequence.py` (+ `tests\sequence_fixtures.py`, fixture changes in `conftest.py`/`config_strategies.py`): values equal the raw `.seq` text and the MTRK JSON (exact for integers, 1e-9 for reals); TE/TR of a constructed Pulseq sequence; explicit-unit MTRK times; missing quantities and per-subset encodings; `SequenceError` naming the file (wrong extension, missing file, corrupt JSON/seq, non-MTRK); **R6.3 equivalence against `read_sequence_params_v1.json` for all 52 suite Sequence_Files** (≥ 100 file/derived quantity comparisons equal, v1 defaults and heuristics now `None`/missing); immutability (bytes and mtime, no sidecar) and absence of sequence-writing code; conflicts reported with both values and the 0.01 mm edge; metadata fills only missing quantities; **7 non-empty subsets of {matrix, fov_mm, slice_thickness_mm} × API/YAML/CLI: the error names exactly the missing subset, exit 2, output directory not created, no process started**; two new Property 4 mutations (`missing_geometry`, `conflicting_geometry`) | 31 + 2 | 0 | 0 | All pass | `PY -m pytest tests/test_sequence.py tests/test_cli_configuration.py` (console) |
| 107 | 2026-12-04 15:15–15:20 | 10.6 | `run_representative_cases.ps1 -Label v2_2_5` (`RL(v2_2_5)` = `SUITE\runs_v2_2_5_20261204-151533`, source fingerprint 44 files unchanged); `m2a_scale_compare.py` against `RL(v2_8_1)`; sha256 of every Sequence_File of the Phase 0 record; contents of the output ZIP | 4 cases | 0 | 0 | 4/4 PASS; **reconstructions bitwise identical to `RL(v2_8_1)` (scale 1, residual 0.0, equal size/origin/direction)**; 52/52 Sequence_Files have their recorded sha256 (0 changed, 0 missing); the ZIP carries `sequence_report.json` | `WORK\logs\20261204-151533_v2_2_5_{cases,compare}.log`, `WORK\state\v2_2_5_vs_8_1.json`, `WORK\state\fingerprint_v2_2_5_20261204-151533_{before,after}.json` |
| 108 | 2026-12-04 15:25–15:45 | 11.0 | Validation levels: `suite_case_features.py` (21 sequences, 107 cases), `build_reduced_manifest.py`, `reduced_suite_v1.json` (16 existing ids, sha256 `db984a03…`), new runner `run_representative_cases.ps1 -Manifest` (syntax check, provenance bracket) | – | 0 | 0 | 16 cases chosen; every coverage dimension of R22.8a has a case; estimated 7.0 min at 4 workers | `WORK\manifests\reduced_suite_v1.json`, `WORK\state\suite_case_features.json` |
| 109 | 2026-12-04 15:50–16:00 | 11.1, 11.2 | Standalone run of the new `simulate_batch.jl` (T1 `.seq`, 2 small phantoms, 4 threads) and inspection of its outputs | 1 batch | 0 | 0 | exit 0, 79 s (compile included), 1 sequence load, `trajectory.npz` (32768×3, k within ±221 1/m for FOV 300 mm), `sequence_events.json` (1024 blocks, durations equal to pypulseq), per-entry `k.npz`, `signal_flat.npz`, `info.json`; gradient areas equal pypulseq (readout 4e-4 relative) | `WORK\scratch_v1\sb_test` |
| 110 | 2026-12-04 16:00–16:05 | 11.2–11.4 | New `tests\test_simulation.py` (stub Julia): backend precedence, command layout (no fov/rotation), phantom file fields (no t2s), **Property 31** (1–4 slices × `parallel_slices` 1–4: one command, each slice in exactly one batch, layout/command/backend independent of workers), empty slices and all-empty, GPU-unavailable text without CPU rerun, failing batch (id, exit status, stderr tail, nothing assembled), report violations (loads 0/2, sha mismatch, backend), non-rectangular → unsupported | 14 | 0 | 0 | All pass (26 s) | `PY -m pytest tests/test_simulation.py` (console) |
| 111 | 2026-12-04 15:34–16:02 | 11.5–11.7 | New `tests\test_koma_batch.py` (slow, real Koma, no mocks; `run_slow_tests.ps1 -Task 11.5f`, fingerprint unchanged): 3-slice batch (loads == 1, versions, identical signals), Pulseq events vs pypulseq (durations 1e-9, gradient areas, RF delay+center within 10 µs, RF end, peak, ADC instants 1e-9 s), MTRK events vs the file (ADC N and window, RF count/durations), trajectory equals `get_kspace` of the unmodified file in an independent Julia process (both formats, exact), sha256 unchanged, delta-w phase | 6 | 0 | 0 | 6 passed in 254 s. Five earlier runs found and fixed: an RF-amplitude conversion bug in my script, the MTRK sample count, Koma's event-delay conventions (details D49/D50). **Δω: measured phase = −Δω·(t − t_exc) within 0.01 rad (R19.3 confirmed)** | `WORK\logs\20261204-160223_task11.5f_pytest_slow.log`, earlier `…_task11.5{,b,c,d,e}_…` |
| 112 | 2026-12-04 16:05–16:20 | 11.9 | Fast suite + app tests; `run_representative_cases.ps1 -Label v2_2_6` (`RL(v2_2_6)` = `SUITE\runs_v2_2_6_20261204-160918`, provenance valid: sources 44 files unchanged, HEADs/branches unchanged, Julia manifest unchanged) | 222 + 20 + 4 cases | 2 | 5 | pytest 220 passed / 2 failed (the 2 pre-existing installer POSIX-path failures) / 5 skipped / 8 deselected; app tests 20 passed. 4/4 PASS, verdict changes 0; scale/voxel-volume 1.0000 (A), 1.0005–1.0007 (B), 1.0003 (C); residuals 1.4e-5 / 2.4–2.5e-3 / 2.6e-3, equal to `RL(v2_8_1)`; sizes, origins, directions identical | `WORK\logs\20261204-160918_v2_2_6_{cases,compare}.log`, `WORK\state\provenance_v2_2_6_20261204-160918.json` |
| 113 | 2026-12-04 16:25–16:50 | 12.1–12.3 | New exact-DFT core in `reconstruction\cartesian2d.py` (`voxel_centers`, `exact_dft_lines`, `exact_dft`, `assemble_cartesian` → `(K, KX, ky)`) and `tests\test_reconstruction_dft.py`: **Property 25** (inversion of a synthetic complex image on voxel centers, odd/even N, oversampled readout, per-line kx offsets), **Property 26** (point source at a voxel center and at a half-voxel offset lands on its voxel, real and imaginary parts), assembly of ascending ky/kx, shape errors, and rejection by name of EPI blips, radial, duplicate/missing ky lines, 3D (kz varies), a readout with kz, irregular kx. Mutation checks (kx sign, ky sign, phase flip, 1-voxel shift) are all detected (`WORK\scratch_v1\mutation_dft.py`) | 18 | 0 | 0 | 18 passed | `tests\test_reconstruction_dft.py` |
| 114 | 2026-12-04 17:00–17:05 | B1 (R22.19) | Installer tests `test_package_installation.py` and `test_installation_smoke.py` now compare `--project=` with `Path('/tmp/camrie-julia').resolve()` (the platform's own form of the POSIX path) | 12 | 0 | 0 | 12 passed (the 2 former Windows failures are fixed; the assertion is not weakened: the project path of the command is still checked exactly) | `tests\test_package_installation.py`, `tests\test_installation_smoke.py` |
| 115 | 2026-12-04 17:18–17:37 | 13.1, 13.2 | **M2T**: `tests\test_trajectory_koma.py` (slow, no mocks; `run_slow_tests.ps1 -Task 13.2`, 11 sequences through `run_slice_batch`, three asymmetric point sources at 0.3 voxel from a voxel center, 2 slices, nuisance-factor forward-model fit per candidate trajectory and sign variant, exact-DFT peaks). Gating sequences: pd_seq, pd_mtrk, gre_seq, se2d_seq, gre2d_seq, spoiled_mtrk, ismrm_cart. Non-gating, rejected by name: se2d_mtrk (kz varies in a profile), se2dms_mtrk (native multislice), radial (ky not constant), EPI (more than one readout per excitation; its ky lines alone look Cartesian, R22.12) | 47 + 42 skipped | 0 | 42 | **47 passed.** Role-classified trajectory (`k_roles`): true-sign fit residual 0.001–0.040 (pd_seq 0.004, pd_mtrk 0.033, gre_seq 0.014, se2d_seq 0.001, gre2d_seq 0.009, spoiled_mtrk 0.040, ismrm_cart 0.001), every flipped variant 0.54–0.61; every source peak at its nearest voxel (error 0,0); one readout per excitation for every gating sequence; Δky·FOV 0.984–1.022, readout oversampling 2.000 (Pulseq), 1.000 (ismrm), 0.992 (MTRK: ADC dwell T/(N−1), D49). **Koma's own `k` with its RF labels fails for `pd_mtrk`** (residual 0.606, assembly rejected) and passes for the Pulseq files, so `TRAJECTORY_SOURCE = "k_roles"`; a second run of the identical source (after the kx endpoint decision, D52) is this record | `WORK\logs\20261204-171853_task13.2_pytest_slow.log`, `WORK\state\m2t_final.json` |
| 116 | 2026-12-04 17:40–17:45 | 13.4, D52 | Endpoint decision (see D52): `tests\test_reconstruction_dft.py` extended with a last-sample-on-the-ramp case (−1/16 accepted, reported, warned, actual k used and returned unchanged), a clean readout (no warning, empty report), an endpoint beyond 10 % (rejected), non-monotonic kx, a step that differs between profiles, an interior sample off by 20 % (all rejected) | 18 | 0 | 0 | 18 passed | `tests\test_reconstruction_dft.py` |
| 117 | 2026-12-04 17:50–17:55 | 12–13 | Fast suite + app tests after Tasks 12–13 and B1 | 245 + 20 | 0 | 5 | pytest 240 passed / 0 failed / 5 skipped / 97 deselected; app tests 20 passed | – |

## Recovery executions — 2026-12-05

Affected-test rerun recovery_fix_01: **58 passed, 0 failed**, 129.60 s. Command: existing koma Python,
pytest tests/test_sequence.py tests/test_geometry_export.py tests/test_simulation.py -q -p no:cacheprovider,
fresh WORK/scratch_v1/recovery_fix_01 basetemp. Log: WORK/logs/recovery_fix_01.log.
The geometry assertion and tolerances were unchanged; the previous replacement error did not recur.
Simulation NPZ handles are now closed; optional cleanup errors warn without discarding verified output.
The older Pulseq fixture now explicitly asserts missing TR/TE when RF purpose is undeclared; the constructed
explicit-purpose timing test retains independent timing validation.

Full fast suite recovery_fast_01: 240 passed, 3 failed, 5 skipped, 97 deselected (203 s).
Failures: test_exported_slice_k_is_prescribed_slice_k (intermittent Windows export failure; unresolved),
test_bundled_pulseq_values_equal_the_file (obsolete inferred TR/TE expectation; being replaced with explicit missing-data checks),
test_successful_batch_records_backend_and_versions (Windows file lock during intermediate cleanup; being fixed).
Log: WORK/logs/recovery_fast_01.log. Frontend npm ci failed because the existing lock omits optional-platform packages;
log WORK/logs/recovery_frontend_install.log. No dependency installation succeeded.

| Run | Result | Evidence (WORK/logs) |
|---|---|---|
| Collection only, existing koma Python, pytest tests -m "not slow" --collect-only | Six collection errors: removed reconstruct_from_kspace import; 135 selected tests collected. Reconciled by new pipeline interface. | recovery_collection.log |
| Targeted DFT/point/contract tests, first run | 23 passed, 1 failed diagnostic expectation, 8 tmp-directory permission errors. Analytic expectation corrected; tests requiring temporary paths not executed. | recovery_reconstruction.log |
| Same tests, workspace basetemp | 24 tests reached passing dots; 8 permission errors and pytest cleanup error. Not a passing run. | recovery_reconstruction_02.log |
| Same tests, normal Windows permissions, fresh basetemp | 32 passed, 0 failed, 0 skipped, 10.97 s. Complex NIfTI and portable raw round trips verified. | recovery_reconstruction_03.log |
| Julia installed-dependency query | 282 dependencies; pinned versions/source paths verified. First sandbox call failed on Julia manifest-usage lock; authorized normal-permissions query succeeded without installation/update. | ../state/recovery_environment.json |

Replaced implementation tests: MtrkFlipPhaseTests, PulseqKyTests, RemoveOversamplingTests and D52 endpoint tolerance tests
asserted removed heuristics/helpers. Replacement evidence: test_reconstruction_dft, test_reconstruction_point_source,
test_reconstruction_contract (complex inversion, polarity, actual-coordinate sum, filters, degenerate axes, raw portability).
Historical test entries above are retained unchanged. Real M2T and phase reassessment are pending.

## 2026-12-05 raw inheritance and nonuniform adjoint
16 passed in 9.12s (WORK/logs/inherit_01.log). Independent dense nonuniform forward matrix verifies its normalized adjoint and inner-product identity. Raw settings inherit with explicit overrides. No source edits during the test run.


## 2026-12-05 real backend trajectory and receiver phase
2 passed in 232.91s (WORK/logs/real_direct_01.log). Spin echo: residual .028714 vs flipped alternatives >=.53577, all three source voxels exact; dky*FOV=.998976; original backend k only. Analytic receiver phases 0,.37,1.13 rad verify exp(-i phase) exactly once, without fitted phase nuisance factors. Full artifacts preserved under WORK/scratch_v1/real_direct_01. No source edits during validation.


## 2026-12-05 standalone export and application integration
Standalone three-slice real Koma batch completed (192/221/227 spins); magnitude/complex/raw exported. The first smoke harness stopped on an overly broad subprocess guard during NumPy's Windows platform query. Corrected the guard placement and independently reconstructed the existing raw file, with original-input reads and external processes denied: magnitude and complex arrays and geometry bit-identical; inherited filter=none and save_complex=true. Evidence: WORK/scratch_v1/standalone_smoke_01/sequence_oblique/raw_round_trip_validation.json. Source fingerprint matched (45 files); no repeat simulation. Complete two-reference smoke still pending.
Installer/package/app integration: 35 passed, 4 intentionally gated skips in 11.77s (WORK/logs/integration_01.log). Editable 2.0.0 reinstall succeeded without dependency changes. Frontend dependencies installed; type check exposed pre-existing TypeScript4 vs bundler-resolution mismatch, correcting compiler version.


## 2026-12-05 final fast checks and installation
240 passed, 5 intentionally gated skips, 10 slow deselected, 3 property subtests in 120.07s (fast_final_01.log). A Windows intermediate cleanup warning left completed outputs intact; no scientific failure. Installer reported no installation needed (installer_v2.log). Installation check passed with real backend import (installation_check_v2.log). TypeScript check passed (frontend_tsc_02.log); Vite production build passed in 48.21s (frontend_build_02.log). Earlier compiler/sandbox failures retained.

## 2026-12-05 standalone final smoke and wheel portability
Full standalone smoke passed in 201.10s (standalone_smoke_final.log), below the 600s budget: sequence reference, three oblique slices; body reference, one axial slice; finite magnitude/complex data, prescribed affine and slice centers; separate-process raw reconstructions bit-identical in both cases. No original input reads or child processes allowed during reconstruction.
Wheel build succeeded (wheel_build_v2_02.log); installed into WORK/wheel_site_v2, separate from the editable checkout. All 21 source/resource files matched; exactly four entry points; app/cloud imports forbidden; exported raw reconstruction bit-identical. Evidence: WORK/state/wheel_validation_v2.json. Initial sandbox access failure was detected by the package-origin assertion and retried with normal permissions, not counted as a pass.
Frontend actual payload generator bundled and executed with cloud client methods forbidden; generated payload has no legacy parameters and preserves geometry (WORK/state/webgui_payload_v2.json). All 1300 protected historical files retain their hashes (protected_files_recovery_check.json).

## 2026-12-05 final real tests and application ZIP
Real batch/event/trajectory/delta_w and landmark tests: 8 passed in 615.04s (WORK/logs/real_final_01.log).
Final scientific source fingerprints matched. Landmark errors were below 0.301mm, within the unchanged 1.172mm limit.
Application/comparison/pin tests: 36 passed (integration_final_01.log). Local real application simulation returned
HTTP 200 (app_final.log); all 15 ZIP files decoded successfully (NIfTI, JSON, PNG, YAML, NPZ, MATLAB).
Magnitude and complex images reconstructed from its exported raw file are bit-identical in data and geometry:
WORK/scratch_v1/app_final/validation.json. Complex download is complex64, id 2.
Final removal of obsolete seq_fov_mm output metadata exposed an obsolete preservation assertion (22 passed/1 failed,
app_metadata_final.log); replaced with absence assertion, 23 passed (app_metadata_final_02.log). No tolerance change.
The cloud test helper now emits v2 reference/margin options. Historical sequence-editing experiments remain preserved
and are explicitly excluded from current launch/validation instructions in the local agent index.

## 2026-12-05 reduced final regression and consumer checks
RL(v2_recovery_reduced_20261205-143650): 16 fresh cases, 7 PASS and 9 NOT-RUN with named
UnsupportedAcquisitionError, in 10.5 minutes. All 44 imported source fingerprints, branches/HEADs and Julia manifest
matched before/after. Comparison: 6 unchanged passes, 1 improvement, 9 unsupported, no supported PASS-to-FAIL regressions.
Five previously passing MTRK cases are now explicitly unsupported; they remain counted, not silently excluded.
The 768-sample case A-a88674b8 completed Bloch simulation, then rejected nonconstant ky within a profile.
Evidence: WORK/logs/20261205-143650_v2_recovery_reduced_cases.log,
WORK/state/provenance_v2_recovery_reduced_20261205-143650.json, WORK/comparison_reduced_recovery/comparison.json.
The 91 missing rows in that comparison are deliberately outside the 16-case subset; full regression is still required.
Comparison now includes physical-space numerical errors, contrast-by-rho diagnostics and explicit pre-existing,
regression, no-baseline and previously-passing-unsupported lists. Original scoring is unchanged.
Consumer/comparison checks after output=null handling: 31 passed (final_consumer_comparison.log).
Cloud helper matrix and v2 payload validated with network calls mocked; no cloud job submitted.
Both README raw CLI examples passed against the existing real application raw file (readme_raw_default.log,
readme_raw_override.log); no repeated simulation. Module inventory: 16 Python modules, no app/cloud imports
(WORK/state/module_inventory_final.json).

## 2026-12-05 prepared final review checks
Seven tests passed in 2.16s (WORK/logs/draft_review_checks_01.log), run from WORK/review with the
ongoing regression's scientific source unchanged. Five independent point-Fourier cases reconstruct and export
asymmetric landmarks in axial, sagittal, coronal, oblique and in-plane-rotated acquisitions, including three
slices, anisotropic voxels and complex/magnitude geometry agreement. These are mathematical/export tests,
not new Bloch simulations. Two report tests check physical overlap/scale, original-prescription geometry,
nonfinite diagnostics and exact differing input fields. Prepared files will be installed after the source freeze.

Prepared deployment-helper payload check failed before any mock submission: its pre-existing handwritten
NIfTI header uses a single-float packing format with four values (`struct.error`). Evidence:
WORK/logs/deployment_helper_payload_v2.log. No network calls or regression-source edits occurred.
After correcting the header format and its intercept offset, payload construction and map decoding passed;
the validation harness then exposed its own set-versus-dict comparison error
(deployment_helper_payload_v2_02.log). Corrected the harness to compare key sets.
Final prepared-helper validation passed (deployment_helper_payload_v2_03.log): all three required maps decode,
the explicit matrix is forwarded, native thickness is retained and no legacy field is emitted. All service
operations used an injected mock session; no AWS session or network request was made.
Prepared report checks: 12 passed in 2.43s (draft_report_checks_02.log), including rejection of unsupported
labels without a named reason, deterministic output, input preservation and physical diagnostics.
Prepared report applied read-only to real reduced artifacts (comparison_reduced_review.log): unchanged
classification totals; all seven reconstructed outputs match the original dimensions, affine, thickness and
spacing, with maximum affine element error 0.000005mm. All images finite and nonzero. Six contrast-order
diagnostics remain visible: the PD pair rho=911/1027 swaps near-equal means; spoiled-GRE MTRK also changes
orientation from its historical wrong variant to a passing result. These are diagnostics of changed sampling/
reconstruction, not adjustments to scores or image amplitudes. Full comparison still pending.
Prepared rho-selection guard: 4 tests passed in 1.48s (draft_rho_guard.log). NaN and both infinities fail by
map name; 10,000 finite candidates retain exactly the original selection and unchanged tissue arrays.
The live scientific source remains frozen until final regression completes.

The five gated fast-suite skips are the standalone reconstruction smoke wrapper, the additional end-to-end
orientation wrapper, and three optional installation-data/parser/sequence-builder checks under
`MAKEITKOMA_SMOKE_FULL`. The real standalone smoke was executed separately; physical orientation is covered by
the real landmark tests and full suite. No skipped test is represented as passed. Slow real tests were separately
executed (2 trajectory/phase and 8 batch/landmark tests), avoiding redundant simulations.
Final consumer audit found legacy density multipliers in the operational router and legacy fields in the Mode 2
smoke payload. Prepared changes passed routing_consumers_v2.log: seven valid v2 events have identical estimates
and queue choices; worker payload forwards its explicit matrix without legacy options. No service calls.
The router remains a coarse voxel-count routing estimate; scientific isochromat generation stays in tools.

## 2026-12-06 continuation: completed run and TSE clarification
The frozen 107-case run completed on the host at 2026-12-05 15:53:11: 46 PASS, 61 named unsupported outcomes.
All run steps exited zero; before/after scientific fingerprints, Git HEADs/branches and backend manifest matched.
The prepared final changes were subsequently applied. Fast checks stopped with 260 passed, 1 failed, 5 skipped,
10 deselected and 3 passing property subtests: `test_matrix_is_ny_nx_everywhere_in_the_tools` encountered Windows
`PermissionError` replacing a temporary NIfTI (fast_release_final.log). Failure remains open; reports/wheel steps
did not run. The final scientific AST check confirms only the nonfinite-rho validation branch changes executable
scientific code; geometry/sequence edits are docstrings (final_scientific_delta.json).

User clarification requires conventional Cartesian TSE/FSE support. The validator currently rejects all multi-ADC
refocused trains; that restriction is being corrected after the completed run. Existing 107-case baseline and
130-case historical results have no explicitly named TSE/FSE cases. V1 source does contain TSE reordering and
amplitude normalization; normalization will not be restored. External native 2D TSE sequences were located in
`PROJECTS/simulationbodymodels/IXI_sequences` and `IXI_sequences_w`; metadata/trajectory review is next.
The isolated geometry failure passed unchanged in a fresh directory: 1 passed in 6.01s,
geometry_retry_20261206.log. The earlier Windows file-replacement failure is retained as transient I/O evidence;
no numerical code, assertion or tolerance was changed.
Native inspection completed for all 30 inputs, all hashes unchanged (tse_native_inspection.log and
tse_native_validation_before.json). All 21 original regression sequences were inspected structurally; none is a
conventional multi-echo TSE. Native IXI T1/T2 TSE (ETL 4) have correct excitation/refocusing labels and pass the
unchanged trajectory checks, but were rejected solely by the blanket train rule. Four other TSE files have
nonconstant native kz: original PD range 0.001908388 m^-1; three `_w` variants range 3235–3746 m^-1. These need
separate trajectory investigation, not a TSE-wide rejection or tolerance relaxation. Three ETL-1 controls pass.
After allowing native refocusing before each echo, 25 reconstruction tests passed in 10.62s
(tse_contract_01.log): echo-dependent complex Fourier reference, unchanged samples/events/trajectory,
EPI-like rejection, unrelated trajectory checks, raw settings and round trips.
Native event replay confirms the original 21 regression sequences keep exactly the same acceptance status;
only the six newly inspected TSE trains change from event rejection to acceptance. Their trajectory checks are
unchanged (tse_native_validation_after.json).
First real TSE test attempt stopped before simulation: both fixtures omitted the explicit matrix required by
the current metadata reader when readout oversampling is unspecified (tse_real_01.log, 2 failed in 9.83s).
The files explicitly declare Nx=Ny=192; the test will supply that acquisition matrix without changing encoding.

## 2026-12-06: conventional Cartesian TSE real validation

`tse_real_02.log`: **2 passed, 185.58s**. Native IXI T1/T2 TSE, ETL 4, 192x192, three asymmetric
physical point sources; all original sequence hashes unchanged. Median echo norms T1: 68.3714, 59.0734,
51.0955, 44.1676; T2: 58.1630, 42.7814, 31.4888, 23.2428. Echo modulation remains intact. Literal complex
Fourier sum maximum errors: 3.00065e-8 / 6.40738e-8. Physical landmark positions passed and exported raw replay
reproduced magnitude and complex arrays bit-identically with inherited settings. Source fingerprints before/after
match. This supplements, and does not alter, the completed 107-case regression. No repeated full regression is
needed for this event-only change: native inspection shows identical acceptance for its 21 original sequences.
Earlier `tse_real_01.log` remains preserved: missing explicit fixture matrix stopped both tests before simulation.
`tse_contract_01.log`: 25 passed, including independent echo-dependent complex TSE tests and unchanged guards.

## 2026-12-06 final checks and delivery

- `fast_release_tse_final.log`: 269 passed, 1 Windows atomic NIfTI replace access failure, 5 skipped,
  12 deselected, 3 property subtests, 117.38s. This recurrence motivated a bounded retry for Windows errors 5/32/33.
  No numerical export content changed. Persistent errors still propagate and retain the prior destination.
- `fast_release_tse_retry.log`: 273 passed, 1 new test failed only because 0.01+0.02+0.04+0.08+0.16 is
  represented as 0.31000000000000005; 5 skipped, 12 deselected, 3 subtests, 120.25s. Corrected the test's float
  comparison, not the retry duration or scientific tolerances. `export_lock_final.log`: 4 passed, 0.90s.
- `fast_delivery_final.log`: 274 passed, zero failures/errors, 5 gated skips, 12 slow deselected, 3 property
  subtests. The 12 real slow tests passed separately: real_direct_01 (2), real_final_01 (8), tse_real_02 (2).
- `app_release_final.log`: 23 passed, 13.48s. Both deployment/routing payload checks and earlier frontend checks pass.
- `comparison_release_a.log`, `comparison_release_b.log`: exit 0, byte-identical JSON; 107 cases, 43 unchanged,
  3 improved, 61 explicit unsupported, zero supported regressions. All 46 produced images finite/nonempty and
  match original geometry; maximum affine error 7e-6 mm. 49 historical PASS now unsupported remain in totals.
  Same-orientation diagnostic scale / physical voxel volume 0.993134–1.005692; scaled L2 0.077035–0.130005.
  Contrast flags retained: swapped tissue means differ at most 6.04% in same-orientation cases. Native-coordinate
  point-spread effects remain; no empirical correction. Three large image differences correspond to corrected v1
  orientation failures. Every case review is in WORK/state/final_comparison_review.json.
- Final wheel build/install/validate: all exit 0. 21 source/resource files identical; four CLI entrypoints;
  no app/AWS imports; no raw reconstruction subprocess. Real application raw replay magnitude/complex/geometry
  bit-identical. WORK/state/wheel_validation_final.json; wheel under WORK/dist_final.
- Integrity: 1300 protected files, 52 indexed sequences, 30 native inspected inputs unchanged. All three repositories
  remain dev-v2 with original commits/protected branches. No commits/push/deployment. Historical failures preserved.

## 2026-12-06 publication-only checks

Report comparison/diagnostic tests: 12 passed in 1.23s after adding historical-orientation labels. No simulation
was repeated. Offline frontend lockfile parsing confirmed the TypeScript 5.8.3 root pin and all six Yarn selectors;
the legacy TypeScript 3/4 selector retains its compatible 4.9.5 resolution. Publication edits change documentation,
ignore rules, source line-ending policy and report presentation. Removing an extra EOF blank line in sequence.py
preserves its executable AST. No scientific-engine behavior was changed. Credential/local-path and staged-file
checks are recorded in the local publication review; no commit or push has been performed.

## 2026-12-07 readout oversampling and playground follow-up

- `PY -m pytest tests\test_readout_oversampling.py tests\test_sequence.py tests\test_cli_configuration.py tests\test_reconstruction_contract.py -q`
  (cwd camrie-tools, `PY` = existing `koma` environment): **121 passed, 3 existing Pulseq RF-delay warnings**,
  69.65 s. Includes four output-choice combinations, no-oversampling invariance, mapVBVD-style asymmetric
  complex crop comparison, square/rectangular matrices, raw archive replay, and explicit nonuniform behavior.
- `node --check playground\ui.js`: passed. Browser loaded the raw-reconstruction workflow and verified dynamically
  generated PowerShell, Git Bash and Python API commands with independent image-retain/k-space-remove selections.
- Executed the exact generated PowerShell command into the isolated
  `playground\sessions\results\cli-generated-raw-replay` directory against the existing 4.27 MB raw archive without
  Julia. Replay
  succeeded. Its report measured 256 acquired samples, 1.999732 effective oversampling, nonuniform native
  coordinates, `image_oversampling.applied=true` on `[128,256]` / `[600,300]` mm output geometry, and
  `kspace_oversampling.processed=false`, `supported=false`; acquired k-space remained the selected representation.
  The nominal and retained output share 2.34375 mm readout spacing and the same slice center.
- A second in-browser raw replay was not started: the existing playground server reported an earlier active GPU
  MTRK simulation, so its concurrency guard rejected the request. That job was left untouched. The previous
  successful CPU simulation through the playground remains valid evidence; no new Bloch simulation was run.

## 2026-12-08 final release closeout

- `conda run -n koma python -m pytest -m "not slow and not suite" -q`: **299 passed, 5 skipped,
  12 deselected, 3 property subtests passed** in 149.82 s. Three existing Pulseq RF-delay warnings.
- Focused CLI regressions for sequence-derived geometry and direct geometry/rotation inputs: **2 passed**.
  The resolver now persists sequence-encoded matrix, FOV, and thickness in the resolved configuration;
  quantities the sequence does not encode remain unset and supplied conflicts still fail.
- Opened the root standalone HTML directly from disk. Imported the actual bundled Pulseq SE inspector
  report: `nP=128`, `nF=null`, `nF_raw=256`, FOV 300 x 300 mm, thickness 5 mm. The unknown readout
  matrix remained blank until explicitly supplied as 128; the page generated the phantom and direct
  CLI command without units or geometry sidecars.
- The exact command generated by the root HTML built a two-layer phantom and completed the bundled
  Pulseq SE simulation: 372 isochromats, 128 profiles, `reconstruction.nii.gz`, and
  `resolved_config.yaml`. The latter contains sequence-derived `[128,128]`, `[300,300]` mm and 5 mm.
  CLI reconstruction of its `raw_data.npz` completed outside the source checkout and produced a
  bit-identical magnitude image.
- The documented external T1 TSE CLI example completed against `IXIguy_T1_TSE.seq`: 896
  isochromats, 192 profiles, and a 192 x 192 reconstruction. Independent CLI raw replay produced
  a bit-identical magnitude image.
- Browser verification covered all twelve sampling methods, their displayed method parameters and
  defaults, body-reference exclusions, and independent image/k-space oversampling controls. The
  generated command omitted default unit and geometry sidecars; unknown sequence metadata remained
  blank until explicitly supplied.
- Wheel build, isolated exact-wheel install, package/entrypoint/resource checks, and
  `camrie-test-installation --cpu` passed outside the source checkout with Python 3.11.15, Julia
  1.12.6, KomaMRI 0.10.4 and KomaInterface 0.1.6
  (`778cee8db4b67cb55d6c337627fb9e6d1ec1912e`). Final artifact:
  `camrie_tools-2.0.0-py3-none-any.whl`, 109,855 bytes, SHA-256
  `3db987d361f4bdf2e650a72ca55d23832763ac6fd5a8f11eafcd12d83416198d`; the matching `.sha256`
  sidecar is retained beside it.
- The shared two-layer and asymmetric phantom generator is covered by `tests/test_phantom.py`; the
  CLI exposes the same parameters as the Python API and HTML builder.
- TSE and GRE validation sequences remain external inputs, not package resources. Existing TSE
  simulation/raw-reconstruction evidence is limited to the two ETL-4 IXI references described in
  `docs/TSE_VALIDATION.md`; no GRE end-to-end pass or standalone GRE sequence is claimed. Upstream
  KomaInterface limitations remain documented in `KOMA_INTERFACE_ISSUES.md`.

## 2026-12-09 audit and 2026-12-10 readout-removal follow-up

- `conda run -n koma python -m pytest -m "not slow and not suite" -q`: **307 passed, 1 failed, 5 skipped,
  12 deselected**. The failure was the pre-update Pulseq test expecting `nF` to be absent despite a valid
  trajectory-derived `nF=128`; the test expectation now accepts the inferred value when its source is
  `trajectory`. The full suite has not been rerun after updating that expectation.
  Log: `WORK/logs/20261209_1710_camrie_tools_audit_fast.log`.
- The focused audit sequence rerun reproduced that same outdated expectation (**1 failed**); the separate
  audit-targeted group passed (**33 passed, 4 skipped**). Logs:
  `WORK/logs/20261209_1716_camrie_tools_audit_sequence_failure.log` and
  `WORK/logs/20261209_1707_camrie_tools_audit_targeted.log`.
- The new image-removal regression was first run before the implementation and failed as intended: reconstruction
  received all 16 acquired readout samples rather than the processed nominal 8. After implementation,
  `tests/test_readout_oversampling.py` passed (**16 passed**). The initial repro also exposed an over-strict
  exact comparison against complex64 NIfTI output; the test was corrected to use a numerical tolerance.
  Logs: `WORK/logs/20261210_1155_image_os_repro.log`,
  `WORK/logs/20261210_1157_image_os_path_repro.log`,
  `WORK/logs/20261210_1200_image_os_implementation.log`, and
  `WORK/logs/20261210_1202_readout_oversampling.log`.
- Focused Pulseq inference and v1-parity selectors passed (**2 passed, 538.85 s**) after accepting
  trajectory-sourced inference. The configuration resolution check passed (**1 passed, 7.95 s**).
  Logs: `WORK/logs/20261210_1202_sequence_inference.log` and
  `WORK/logs/20261210_1212_sequence_configuration.log`.
- After final diff review, `tests/test_readout_oversampling.py` passed again (**16 passed, 8.14 s**),
  confirming the finalized implementation. Log: `WORK/logs/20261210_1220_readout_oversampling_final.log`.
- After updating the sequence report note to distinguish successful crop/re-encoding from fallback,
  `tests/test_readout_oversampling.py` passed again (**16 passed, 7.62 s**).
  Log: `WORK/logs/20261210_1225_readout_oversampling_final.log`.
- No full fast suite, slow real-Koma suite, GPU validation, or cloud validation was run after this follow-up.

## 2026-12-10 playground batch experiment feature

- Added sequential batch experiment execution through `camrie experiment`, with validation before starting,
  isolated run directories, progress reports updated atomically after each run, portable preview images, and
  explicit failed/interrupted statuses. The playground can capture sampling variants sharing one body model,
  sequence and prescription, then load the JSON report for side-by-side comparison.
- The playground generates both `camrie_experiment.json` and a small Python runner that calls the package CLI.
  The generated terminal command uses `conda run -n koma python camrie_experiment_runner.py`.
- `tests/test_experiments.py`: **6 passed**. The suite covers sequential progress, report previews/config,
  continuation after expected run failures, duplicate names, output-directory protection, CLI parsing, and
  interrupted status after an unexpected backend exception.
- Validation also passed for `camrie experiment --help`, generated runner Python syntax, inline playground
  JavaScript syntax, and `git diff --check`. Browser checks exercised shared rotation/seed variants, the
  downloaded experiment JSON content, the generated Python runner content, and report preview/config loading.
- No real simulations were run for this playground feature. No commit, push or deployment was made.
  Test log: `WORK/logs/20261210_1305_playground_experiments.log`.

## 2026-12-10 repository sequence library and plots

- Added the local `playground_sequences/` library; the Flask server lists its top-level `.seq` files,
  inspects a selected sequence, and serves a stacked Pulseq RF/gradient/ADC plot. The UI also plots
  `.seq` files uploaded through the existing picker. LPS rotation/translation remain shared across
  the batch's isochromat variants.
- Verified the selector and plot in the browser with the bundled Pulseq sequence and a temporary
  `seq1.seq` from Pulseq's `tests/expected_output`; the displayed PNG was 756×564. The temporary
  fixture was removed. Geometry-missing test fixtures correctly leave the form asking for metadata;
  not every Pulseq unit-test sequence is a CAMRIE-compatible imaging acquisition.
- `tests/test_playground_server.py tests/test_experiments.py`: **9 passed**, with one pypulseq warning
  for its older v1.4 fixture. Inline playground JavaScript parsing and `git diff --check` passed.
- No CAMRIE simulation was run. Evidence log: `WORK/logs/20261210_playground_sequence_library.log`.
