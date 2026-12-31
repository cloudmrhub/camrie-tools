# Pinned backend issues — reproducible evidence

> Since 2026-12-31 the backend is KomaMRI 0.15.0 with KomaInterface 0.2.1 (`af108480`, branch `dev-v2`), which reads the pulse purpose from the file. The issues below were recorded with the previous backend.

Environment: Julia 1.12.6; KomaMRI 0.10.4; KomaMRICore/KomaMRIBase 0.11.3; KomaInterface 0.1.6, commit 778cee8db4b67cb55d6c337627fb9e6d1ec1912e. No upstream files are modified by CAMRIE v2 recovery.

## 1. MTRK RF purpose and discretization

Installed source: `JULIA_DEPOT/packages/KomaInterface/DCYDC/src/mtrk.jl`, RF scaling at lines 179–181 and construction at line 249. RF objects are constructed without the file's purpose. Koma's inferred use can label a nominal excitation as Refocusing. Historical real simulations of bundled PD MTRK measured 90.708°/181.415° for nominal 90°/180° pulses and accumulating, invalid encoding coordinates. Preserve those artifacts: `camrie-v2-work/state/m2t_final.json`, TEST_RESULTS #111/#115. Reproduce using tests/test_koma_batch.py and tests/test_trajectory_koma.py in the pinned project.

This can affect simulated flip angle as well as trajectory; relabelling a trajectory does not fix the simulated waveform. CAMRIE must not rescale RF or relabel a sequence copy. Reconstruction with missing reliable excitation information is blocked; Bloch simulation and its raw signal remain distinct capabilities. MTRK as a format is not categorically rejected.

## 2. MTRK readout oversampling and ADC timing

The same reader takes `obj["samples"]` at line 203, without applying settings.readout_os. Existing evidence #109/#111 shows 128×128 samples rather than the old metadata's 2× readout. Endpoint ADC timing gives an effective step differing from the nominal grid. Report actual samples/coordinates; do not change events or snap the trajectory. Geometry conflicts are reported separately from reconstruction capability.

## 3. Reader acquisition limitations

`only(channels[5])` at line 240 cannot represent multiple same-channel events in a block. Native multislice and through-slice encoding are not reconstructed by the v2 Cartesian 2D module. See the existing se2d/se2dms diagnostic artifacts in m2t_final.json; backend loading failures are not successful scientific tests.

## Receiver phase — confirmed convention, not an upstream defect

`JULIA_DEPOT/packages/KomaMRICore/33Btd/src/simulation/SimulatorCore.jl:399` applies `sig .*= get_adc_phase_compensation(seq)` before returning raw data. CAMRIE must not apply it again. The historical M2T helper did so and requires replacement; its historical PASS is not current phase evidence.

Recovery validation completed: `WORK/logs/real_direct_01.log` passes an independent analytic acquisition with receiver
phases 0, 0.37 and 1.13 rad. Python consumes the backend signal unchanged. The old helper has been replaced, and its
historical evidence remains preserved. The reduced regression additionally records named trajectory rejection for
PD/SE MTRK inputs and the 768-sample se2dms case; see `WORK/comparison_reduced_recovery/comparison.json`.

## Native TSE trajectory findings — separate investigation, 2026-12-06

Conventional TSE/FSE is supported. IXI_sequences/IXIguy_T1_TSE.seq and IXIguy_T2_TSE.seq have reliable
native Excitation/Refocusing labels and compatible trajectories; both passed real ETL-4 simulations, physical
landmarks, magnitude/complex/raw export and independent reconstruction. Their previous rejection was solely
CAMRIE's blanket multi-ADC validator, now corrected. No empirical echo normalization is used.

Four additional original inputs have reliable RF labels and now pass event validation but incompatible native kz:
IXI_sequences/IXIguy_PD_TSE.seq span 0.0019083881551473717 inverse metres; IXI_sequences_w PD/T2 TSE span
3745.976941670451; IXI_sequences_w T1 TSE span 3235.0641292431187. These fail the unchanged constant-kz
criterion. The cause has not been established as a reader defect versus sequence encoding; investigate separately.
No tolerance was relaxed and no input waveform/trajectory was repaired. Three ETL-1 controls pass both checks.
Read-only inspection of all 30 files: WORK/scratch_v1/tse_native_inspection, with before/after validator results
in WORK/state/tse_native_validation_before.json and tse_native_validation_after.json. All input hashes match.
