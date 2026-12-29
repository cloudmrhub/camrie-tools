# CAMRIE v2 regression report — publication summary

Accepted local milestone, 2026-12-06. This reviewed summary retains all 107 case IDs from the frozen
baseline/v2 comparison. It excludes generated images, simulation outputs and machine-specific paths.

**Results:** 43 unchanged, 3 improvements, 61 unsupported; 46 v2 PASS. **49 historical PASS acquisitions
lose reconstruction support with the pinned native backend.** These limitations remain explicit below.

**Historical orientation labels:** baseline flip variants describe the v1 result. A v2 best-variant label
is a diagnostic score, not a correction applied by the engine. Legacy readout-sign/phase-flip heuristics
and twin-sequence flip predictions are historical only; v2 does not implement them.

All 46 produced images passed original orientation/placement scoring and prescription geometry checks.
The completed run was not modified during TSE work. Native validation of its 21 distinct sequences is
unchanged by the TSE event fix; two additional real conventional TSE tests passed separately. See
[TSE validation](TSE_VALIDATION.md) and [compatibility notes](V2_RELEASE_NOTES.md).

The original full JSON comparison SHA256 is `C4AF06521FAB4E06E562F1C46A422A3FB3537F88962BC07AAE663C784E2BEB61`.
Original baseline/results, overlays and all failed attempts remain in the local evidence archive.

| Case | Historical v1 | v2 | Comparison | Historical v1 best variant | v2 diagnostic best variant | Native limitation |
|---|---|---|---|---|---|---|
| A-0e84e7e5 | NON-CARTESIAN | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: A-0e84e7e5: UnsupportedAcquisitionError: multiple readouts per excitation: readout train without refocusing between the readouts (EPI-like); this acquisition type is not validated in this release |
| A-126b5d47 | PASS | PASS | unchanged | as written | as written | — |
| A-169582e5 | PASS | PASS | unchanged | as written | as written | — |
| A-23143663 | PASS | PASS | unchanged | as written | as written | — |
| A-387680ed | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: A-387680ed: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| A-52836e35 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: A-52836e35: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| A-5785a9bb | PASS | PASS | unchanged | as written | as written | — |
| A-5a4588c2 | ORIENT | PASS | improvement | flip x | as written | — |
| A-6d7f06eb | NON-CARTESIAN | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: A-6d7f06eb: UnsupportedAcquisitionError: multiple readouts per excitation: readout train without refocusing between the readouts (EPI-like); this acquisition type is not validated in this release |
| A-7ae6396d | ORIENT | NOT-RUN | unsupported | flip x+y | — | RuntimeError: All 1 sequence(s) failed: A-7ae6396d: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| A-7cac1c51 | PASS | PASS | unchanged | as written | as written | — |
| A-9d0eee91 | ORIENT | NOT-RUN | unsupported | flip x+y | — | RuntimeError: All 1 sequence(s) failed: A-9d0eee91: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| A-a10afacb | PASS | PASS | unchanged | as written | as written | — |
| A-a88674b8 | GRID-MISMATCH | NOT-RUN | unsupported | — | — | RuntimeError: All 1 sequence(s) failed: A-a88674b8: UnsupportedAcquisitionError: non-Cartesian: ky is not constant within a profile |
| A-adba1e55 | GRID-MISMATCH | NOT-RUN | unsupported | — | — | RuntimeError: All 1 sequence(s) failed: A-adba1e55: UnsupportedAcquisitionError: non-Cartesian: ky is not constant within a profile |
| A-c131522d | PASS | PASS | unchanged | as written | as written | — |
| A-c1ca5893 | PASS | PASS | unchanged | as written | as written | — |
| A-cf5216de | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: A-cf5216de: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| A-e6a22ade | PASS | PASS | unchanged | as written | as written | — |
| A-f38acde6 | NON-CARTESIAN | NOT-RUN | unsupported | transpose | — | RuntimeError: All 1 sequence(s) failed: A-f38acde6: UnsupportedAcquisitionError: non-Cartesian: ky is not constant within a profile |
| A-fddf22da | NON-CARTESIAN | NOT-RUN | unsupported | transpose | — | RuntimeError: All 1 sequence(s) failed: A-fddf22da: UnsupportedAcquisitionError: non-Cartesian: ky is not constant within a profile |
| B-0370c753 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-0370c753: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-040a5885 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-040a5885: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-092bfaa7 | PASS | PASS | unchanged | as written | as written | — |
| B-0ac8fb82 | PASS | PASS | unchanged | as written | as written | — |
| B-0b43f742 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-0b43f742: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-0eb88cc8 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-0eb88cc8: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-23143663 | PASS | PASS | unchanged | as written | as written | — |
| B-284edf8a | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-284edf8a: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-2998914e | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-2998914e: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-32a37853 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-32a37853: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-340cd038 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-340cd038: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-38169371 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-38169371: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-3e6f1f8c | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-3e6f1f8c: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-42c554f7 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-42c554f7: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-4e1eac6b | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-4e1eac6b: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-5172adae | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-5172adae: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-52836e35 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-52836e35: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-594ee8ff | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-594ee8ff: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-5b98ab61 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-5b98ab61: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-5cd9f5f4 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-5cd9f5f4: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-5f1b7444 | PASS | PASS | unchanged | as written | as written | — |
| B-61a2ebd3 | PASS | PASS | unchanged | as written | as written | — |
| B-6226ef28 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-6226ef28: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-63d5fb8a | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-63d5fb8a: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-652a2f89 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-652a2f89: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-6b6b3d1f | PASS | PASS | unchanged | as written | as written | — |
| B-6caf8a8a | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-6caf8a8a: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-6f3b2bfb | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-6f3b2bfb: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-6f855095 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-6f855095: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-70bbfbd3 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-70bbfbd3: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-71dbb8e1 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-71dbb8e1: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-75d290e3 | PASS | PASS | unchanged | as written | as written | — |
| B-7bdd4c01 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-7bdd4c01: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-7d018621 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-7d018621: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-7d6a320a | PASS | PASS | unchanged | as written | as written | — |
| B-80c19dfa | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-80c19dfa: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-838e8d0f | PASS | PASS | unchanged | as written | as written | — |
| B-87147349 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-87147349: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-927c1a92 | PASS | PASS | unchanged | as written | as written | — |
| B-9c6921ec | PASS | PASS | unchanged | as written | as written | — |
| B-9dc9a0c1 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-9dc9a0c1: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-a4add678 | PASS | PASS | unchanged | as written | as written | — |
| B-ab733ee6 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-ab733ee6: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-ab8d3e6b | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-ab8d3e6b: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-bbe115a8 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-bbe115a8: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-c266c02a | PASS | PASS | unchanged | as written | as written | — |
| B-c39e5a78 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-c39e5a78: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-c4296f4c | PASS | PASS | unchanged | as written | as written | — |
| B-c4e775a0 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-c4e775a0: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-c703f948 | PASS | PASS | unchanged | as written | as written | — |
| B-c74b71a2 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-c74b71a2: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-cd55f75a | PASS | PASS | unchanged | as written | as written | — |
| B-d81a0e64 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-d81a0e64: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-dc165e4a | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-dc165e4a: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-dc631134 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-dc631134: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-e0d18c39 | PASS | PASS | unchanged | as written | as written | — |
| B-e92e31aa | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-e92e31aa: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-ebd210b4 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-ebd210b4: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| B-ec4fc6cf | PASS | PASS | unchanged | as written | as written | — |
| B-edf923f5 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: B-edf923f5: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-02790d4e | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: C-02790d4e: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-084551d9 | PASS | PASS | unchanged | as written | as written | — |
| C-10ac45e8 | PASS | PASS | unchanged | as written | as written | — |
| C-1a0233bb | PASS | PASS | unchanged | as written | as written | — |
| C-1d60579f | ORIENT | PASS | improvement | flip x | as written | — |
| C-34221bc1 | PASS | PASS | unchanged | as written | as written | — |
| C-3f9cd3d6 | PASS | PASS | unchanged | as written | as written | — |
| C-4264d826 | PASS | PASS | unchanged | as written | as written | — |
| C-4c76a555 | PASS | PASS | unchanged | as written | as written | — |
| C-533b0644 | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: C-533b0644: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-55fc703c | PASS | PASS | unchanged | as written | as written | — |
| C-60dc02e8 | ORIENT | NOT-RUN | unsupported | flip x+y | — | RuntimeError: All 1 sequence(s) failed: C-60dc02e8: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-615fd4b5 | ORIENT | NOT-RUN | unsupported | flip x+y | — | RuntimeError: All 1 sequence(s) failed: C-615fd4b5: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-67cc3aec | PASS | PASS | unchanged | as written | as written | — |
| C-6ea7b398 | ORIENT | PASS | improvement | flip x | as written | — |
| C-72943521 | PASS | PASS | unchanged | as written | as written | — |
| C-8199595b | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: C-8199595b: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-a4c9581e | PASS | NOT-RUN | unsupported | as written | — | RuntimeError: All 1 sequence(s) failed: C-a4c9581e: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-ad7f9c45 | ORIENT | NOT-RUN | unsupported | flip x+y | — | RuntimeError: All 1 sequence(s) failed: C-ad7f9c45: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-b9130581 | ORIENT | NOT-RUN | unsupported | flip x+y | — | RuntimeError: All 1 sequence(s) failed: C-b9130581: UnsupportedAcquisitionError: 3D: kz is not constant over the acquisition (through-slice encoding or readout) |
| C-bb6f8f0c | PASS | PASS | unchanged | as written | as written | — |
| C-bba219af | PASS | PASS | unchanged | as written | as written | — |
| C-be9ae3e9 | PASS | PASS | unchanged | as written | as written | — |
| C-d0f6cf7b | PASS | PASS | unchanged | as written | as written | — |
| C-e2ecd1e6 | PASS | PASS | unchanged | as written | as written | — |
| C-f957cbc0 | PASS | PASS | unchanged | as written | as written | — |
