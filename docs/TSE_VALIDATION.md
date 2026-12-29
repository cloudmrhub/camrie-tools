# Conventional Cartesian TSE/FSE validation — 2026-12-06

Conventional Cartesian TSE/FSE is supported in v2. The previous rejection of every acquisition with multiple
ADCs per excitation was a CAMRIE validator error. The corrected validator requires native refocusing information
before each echo in a train, while retaining every trajectory and numerical validity check.

The reconstruction consumes the actual echo-dependent complex signal and native k-space coordinates. It does not
normalize echo amplitudes, alter RF waveforms, infer RF purposes from flip angles, or repair sequences.

## Historical review

V1 contains TSE-specific ordering and empirical amplitude normalization. The latter is deliberately not restored.
Neither the preserved 130-case historical result inventory nor the fresh 107-case baseline contains conventional
multi-refocused TSE: native inspection of their 21 distinct sequences confirms this independently of filenames.
Two EPI inputs contain multiple ADCs but only one refocusing event, and remain outside the supported model.

The completed 107-case regression was not modified. Replaying native event and trajectory validation for all
21 sequences after the fix yields identical acceptance states. New TSE evidence is a separate supplement.

## Native input results

Original files reside under `PROJECTS/simulationbodymodels`; all hashes remain unchanged.

| Native file | Echo train | Event validation | Native trajectory / real simulation |
|---|---:|---|---|
| IXI_sequences/IXIguy_T1_TSE.seq | 4 | Pass | Pass; real simulation and independent raw reconstruction pass |
| IXI_sequences/IXIguy_T2_TSE.seq | 4 | Pass | Pass; real simulation and independent raw reconstruction pass |
| IXI_sequences/IXIguy_PD_TSE.seq | 4 | Pass | kz span 0.0019083881551473717 m^-1 exceeds unchanged tolerance |
| IXI_sequences_w/IXIguy_T1_TSE.seq | 4 | Pass | kz span 3235.0641292431187 m^-1 incompatible with 2D model |
| IXI_sequences_w/IXIguy_PD_TSE.seq | 16 | Pass | kz span 3745.976941670451 m^-1 incompatible with 2D model |
| IXI_sequences_w/IXIguy_T2_TSE.seq | 16 | Pass | kz span 3745.976941670451 m^-1 incompatible with 2D model |
| tse_ETL1_PDw.seq / T1w.seq / T2w.seq controls | 1 | Pass | All native trajectory checks pass |

The cause of the four incompatible kz trajectories requires separate investigation. Their RF-purpose labels are
available and reliable for this event check; the acquisition validator no longer rejects them merely for being TSE.
No claim is made that their sequence definitions or the backend reader are the established cause.

## Scientific checks

`tests/test_tse_reconstruction.py` independently sums complex Fourier samples with tissue-dependent T2 decay,
echo-specific phase, permuted phase ordering and alternating readout polarity. It checks filtered and unfiltered
results, signal/trajectory/event preservation, and rejection of missing refocusing events and trajectory defects.
Together with the existing reconstruction/raw contracts: **25 passed**.

`tests/test_tse_koma.py` uses the public standalone pipeline for native T1 and T2 files at 192x192 with three
asymmetric physical point sources. Both real tests passed in **185.58 seconds**. All landmark positions passed;
literal complex Fourier errors were at most **6.41e-8**. Magnitude and complex outputs reconstructed from the
exported raw file were bit-identical, inheriting the archived settings. Median echo norms retained their decay:

| Contrast | Echo 1 | Echo 2 | Echo 3 | Echo 4 |
|---|---:|---:|---:|---:|
| T1 | 68.37145 | 59.07336 | 51.09546 | 44.16755 |
| T2 | 58.16298 | 42.78137 | 31.48879 | 23.24275 |

## Preserved evidence

Under `WORK`:

- `state/tse_native_inputs.json`: original paths and hashes for all 30 inspected files.
- `scratch_v1/tse_native_inspection/`: native events and trajectories; no Bloch simulation or file repair.
- `state/tse_native_validation_before.json` and `tse_native_validation_after.json`: individual reasons and acceptance.
- `logs/tse_contract_01.log` and `logs/tse_real_02.log`: successful tests.
- `scratch_v1/tse_real_02/`: simulation exports, independent raw outputs and per-case `tse_validation.json`.
- `state/tse_real_02_before.json` and `tse_real_02_after.json`: unchanged scientific source during simulation.
- `logs/tse_real_01.log`: preserved earlier fixture error, stopped before simulation because explicit matrix was omitted.

Run real tests with the existing pinned Koma environment and `CAMRIE_TSE_FIXTURES` pointing to `simulationbodymodels`:
`python -m pytest tests/test_tse_koma.py -v -s`. The fixtures are external original sequences, not regenerated substitutes.
