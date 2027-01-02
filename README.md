# camrie-tools 2.0

Standalone MRI simulation and reconstruction with Python and KomaMRI. CAMRIE-app and its frontend consume this package; neither they nor AWS are required for local calculations.

Read the [v2 compatibility and validation notes](docs/V2_RELEASE_NOTES.md) before migrating. Some historically passing acquisitions are no longer supported with the pinned native backend; GPU/cloud execution is unvalidated.

## Install and check

Use Python 3.9 or later and Julia. Activate the `koma` Conda environment before installing or running package commands. From this checkout:

```sh
conda activate koma
python -m pip install -e ".[test]"
camrie-install-julia --cpu
camrie-test-installation --cpu
```

The supported backend is KomaMRI 0.15.0 (KomaMRIBase 0.15.2, KomaMRICore 0.14.0, KomaMRIFiles 0.12.0, KomaMRIPlots 0.14.1), CUDA 6.2.0 and KomaInterface 0.2.1 at commit `af1084802c5a4afab3cae14ee8e15f23b6b9a3a6` (branch `dev-v2`). The installer sets exactly these versions, the ones the simulations were checked with. The installer checks the existing environment before installing. An already matching environment needs no installation. Omit `--cpu` to include CUDA; requesting a GPU at calculation time fails explicitly when unavailable.

`CAMRIE_JULIA` selects the executable; otherwise Julia is found on PATH. Project precedence is `CAMRIE_JULIA_PROJECT`, `JULIA_PROJECT`, then `~/.camrie/julia`. The simulation, installer and checks use the same selection rules.

**Faster Julia start-up.** Julia compiles the Koma code on every new process (about 130 s before a GPU simulation starts). `camrie-install-julia --auto --warmup` adds a small local package, `CamrieWarmup`, to the Julia project and precompiles a workload once (a few minutes); later runs start in roughly a third of the time with identical results. `--auto` installs CUDA only when an NVIDIA GPU is detected; `--cpu` / `--gpu` force a variant. The simulation runs Julia without `-O` options on purpose: the cache is only used when the flags match. Without `--warmup` nothing changes, and a cache that cannot be loaded only prints a warning.

`camrie doctor` reports the hardware, the Julia/Koma/CUDA versions and whether the cache is current (`missing`, `stale` after a Julia/Koma/CUDA or package change, or `ok`); `camrie doctor --fix` installs or rebuilds it.

Run the standalone scientific smoke demonstration:

```sh
camrie-reconstruction-smoke --output smoke-results
```

This creates a 32-cubed asymmetric body, simulates three oblique slices and an axial slice, checks magnitude/complex geometry, and reconstructs each exported raw file independently. Evidence and timing are retained in `smoke-results/smoke_summary.json`.

## Configurator (Flask playground)

Install Flask once and start the local configurator from the repository root:

```powershell
conda activate koma
pip install -e ".[playground]"
camrie-playground            # then open http://127.0.0.1:8765/  (--port to change)
```

The server (`camrie_tools.playground_server`) serves [camrie-playground.html](camrie-playground.html) and
runs the installed `read_sequence_params` on the sequence you select, so the page shows exactly what the
Python package resolves, including the nominal matrix and readout oversampling derived from the physical
ADC k-space trajectory (labeled `trajectory`). Start-up takes about 30 s; inspecting a Pulseq file can take
several seconds. It binds to `127.0.0.1` only and never runs simulations. Typed sequence paths are inspected
relative to the directory where `camrie-playground` was started.

Open `/experiments` for the batch page. It reuses the same sequence, body model, prescription, and execution
settings as the single-run page, and the batch can vary the isochromat sampling, the sequence, or the body model
(`batch_type` `sampling`, `sequences` or `body_models` in the experiment JSON). In the JSON, `shared_config` is
the common configuration and each run overrides `isochromats`, `acquisition.sequence` and/or a whole `body_model`
(`camrie experiment --config FILE`). The completed previews can be compared on the same page.

### Library page and body-model library

The playground has four pages. **Library** (`/library`) manages what the run pages select from. **Single run**
and **Batch experiments** have a *Sequence from the library* and a *Body model from the library* selector and
no editing of those files (a pasted command whose files are not in the library still fills the form, with a note).
**Reconstruction** (`/reconstruct`) builds the `camrie reconstruct` command for a saved raw archive. Sampling
defaults to `regular` with the resolution of the sequence, and the output directory is named after the experiment.

Each folder in [playground_bodymodels/](playground_bodymodels/README.md) that holds `rho`, `t1` and `t2` NIfTI
maps (`.nii` or `.nii.gz`, plus an optional `delta_w`) is listed. Selecting one fills the map paths and
units (from an optional `body_model.json`, or the `phantom_config.json` written by `camrie-phantom`) and
shows axial, coronal and sagittal slices of every map with the grid, spacing and FOV. Pasting a command that
uses a listed model's maps selects it. Folders that cannot be used are reported, not hidden.

On the Library page: *Add a sequence to the library* copies a Pulseq `.seq` file into `playground_sequences/`
(plot shown; `POST /api/sequences`); *Add existing maps to the library* stores files picked with the file picker
(uploaded) or references typed paths in place (or copies them); *Create a virtual phantom* has *Preview phantom*
and *Create in library* with the `camrie-phantom` generator (the name is optional). Names are validated, an
existing name is never overwritten, and a failed add leaves nothing behind. The library is served by
`camrie-playground` (`GET/POST /api/body-models`, `GET /api/body-model-preview`,
`POST /api/body-models/phantom` and `/phantom-preview`, `POST /api/body-model-directory`) and its contents are
not added to Git.

The library folder is guessed (`playground_bodymodels/` next to the page) and can be changed under *Library
folder* on the Library page, with `camrie-playground --body-model-dir DIR`, or with `CAMRIE_BODY_MODEL_DIR`; the choice made on the
page is remembered in `~/.camrie/playground_settings.json`. Paths may be Windows (`C:\...`), macOS or Linux
(`/...`, `~/...`), map names are matched whatever their letter case, and a `C:\...` path given to a server
running in WSL is mapped to `/mnt/c/...`. When the HTML file is opened directly from disk there is no Library
page: the run page guesses the folder from its own location and offers *Choose folder…* to list the models in
it (previews, adding and creating need the server).

Opening the HTML file directly (without the server) still works as a browser-only command builder, but it
cannot compute physical k-space and therefore leaves such values Unknown (the CLI still resolves them).

### Loading an existing command

Paste a `camrie run ...` command (optionally preceded by the `camrie-phantom ...` command) into
"Load an existing command" and press **Fill form from command**. Every flag the page can generate is
mapped back to its field; unsupported flags are listed as warnings and ignored. Edit any field and the
command is regenerated. Uploaded sequences are stored under `.camrie-playground/uploads/` (git-ignored).

### Sampling diagnostics

The server-mode section *Sampling diagnostics* generates the isochromats of the current configuration (no Bloch
simulation) and reports voxel size, candidate and retained counts, density per mm³, total integration weight,
integrated initial magnetization, through-plane distribution and estimated memory. Every `camrie run` writes the same
data to `<output>/sampling_report.json`. See [docs/SAMPLING_AUDIT.md](docs/SAMPLING_AUDIT.md).

### Browser-only mode

Open [camrie-playground.html](camrie-playground.html) directly in a browser (double-click it or use
`Start-Process .\camrie-playground.html` in PowerShell). It is one self-contained local HTML file with
embedded CSS and JavaScript. Simulation, logs, visualization, and job control
remain in the CLI and are not part of the page.

Select a Pulseq or MTRK file to read its available metadata and ADC dimensions in the browser, then
enter the same file's terminal-visible path. File-derived values, values derived from ADC blocks, and
backend-confirmed oversampling are labeled separately; missing metadata is never inferred from matrix
ratios. The Python inspection command remains available for ambiguous or unavailable browser parsing.
Use it in `koma` and import the complete `read_sequence_params` JSON output when needed. Supply only
geometry that the Python reader reports as missing. Select existing NIfTI map paths or configure the
package's two-layer or asymmetric reference phantom. Generated commands use direct CLI geometry,
per-map unit, rotation, translation, and affine arguments; no auxiliary JSON files are needed.
Sequence-known geometry is omitted from the command, and conflicting manual values are rejected.
The optional native `experiment.yaml` download remains available.

The reusable asymmetric example phantom is also available without the HTML page:

```sh
camrie-phantom --output phantom-example --size 32 32 32 --spacing-mm 2 2 2
camrie-phantom --output two-layer-example --phantom-type two-layer \
  --size 32 32 32 --spacing-mm 2 2 2 --inner-radius-mm 12 --outer-radius-mm 24 \
  --rho-inner-percent 110 --rho-outer-percent 70 --t1-inner-ms 1200 --t1-outer-ms 900 \
  --t2-inner-ms 110 --t2-outer-ms 80
camrie-phantom --help
```

The default `asymmetric` generator is retained as an orientation reference. `two-layer` exposes both
radii, each region's rho/T1/T2, voxel size, and physical spacing through the same Python API and CLI
used by the playground. It writes `rho.nii.gz`, `t1.nii.gz`, `t2.nii.gz`, and `phantom_config.json`;
map units are recorded as rho percent and T1/T2 milliseconds. Generated files are not overwritten
unless `--overwrite` is explicitly supplied.

### Complete bundled SE command

From the repository root, generate maps once, then run the bundled Pulseq SE sequence. The matrix is
never supplied: `Ny` is the number of ADC lines, and `Nx` plus the readout oversampling are read from
the file or inferred from its ADC trajectory (this sequence samples 256 points at 2x, so `Nx` is 128).
The sequence also supplies the FOV and slice thickness.

```sh
conda run -n koma camrie-phantom --output phantom-example --size 32 32 32 --spacing-mm 2 2 2
conda run -n koma camrie run \
  --rho phantom-example/rho.nii.gz --t1 phantom-example/t1.nii.gz --t2 phantom-example/t2.nii.gz \
  --sequence src/camrie_tools/sequences/PD-Weighted_Spin_Echo.seq \
  --output-dir results/pd-se --save-raw
```

TSE and GRE validation sequences are external fixtures and are not bundled with this package.
The validated T1 TSE reference can be run with the external fixture directory configured:

```sh
export CAMRIE_REFERENCE_DATA=/path/to/simulationbodymodels
conda run -n koma camrie run \
  --rho phantom-example/rho.nii.gz --t1 phantom-example/t1.nii.gz --t2 phantom-example/t2.nii.gz \
  --sequence "$CAMRIE_REFERENCE_DATA/IXI_sequences/IXIguy_T1_TSE.seq" \
  --output-dir results/t1-tse --save-raw
```

That TSE sequence does not write its nominal `Nx`. Its readout covers the nominal FOV once (measured
within about 0.5% because dwell time and gradient amplitude are rounded), so `Nx` equals the 192 ADC
samples and the oversampling is 1. See the validation matrix below and
[TSE_VALIDATION.md](docs/TSE_VALIDATION.md).

### How the matrix is read

The acquisition matrix `(Ny, Nx)` and the readout oversampling are always taken from the sequence and
can not be supplied (`--matrix`, `acquisition.matrix` and `matrix=` are rejected as removed v2 parameters;
the same holds for the FOV and the slice thickness).
`Ny` is the number of ADC events. `Nx` comes from an encoded matrix or oversampling definition, or else
from the physical ADC trajectory of a Pulseq file, labelled `trajectory` in the sequence report: the
median kx step gives the acquired readout FOV, its ratio to the nominal FOV gives the oversampling and
`Nx` is the ADC sample count divided by it. The estimate is accepted when

- the kx spacing is one contiguous uniform plateau covering at least 75% of every profile. Off-grid
  ramp or end samples outside the plateau are ignored and counted in `readout_analysis`;
- the readout is Cartesian: the ky/kz step per sample is the same in every profile (a constant tilt is
  allowed, a direction that changes between profiles is not);
- the measured oversampling is within 1% of 1 (then there is no oversampling and `Nx` is the sample
  count), or `Nx` is an integer within 0.1%.

A file that satisfies none of these (for example a radial or spiral readout) fails with an error naming
the reason, because there is no value to type in. MTRK files report the matrix from their `infos` and the
ADC sample count.

## Calculate

The public API is `camrie_tools.pipeline.run_pipeline`. Its required inputs are `rho_path`, `t1_path`, `t2_path`, `sequence_file` and `output_dir`. Maps are NIfTI files. T2 is required. An optional off-resonance map uses `delta_w_path`; omission means zero off-resonance.

**Receive coils.** `b1_minus_paths` (`--b1-minus FILE ...`) is an optional list of complex B1- maps, one for each receive coil. KomaMRI then weights every isochromat with the map at its position:

`s_c(t) = sum over the isochromats of B1-_c(r) * Mxy(r, t)`

The run writes one k-space for each coil, `kspace_coil_00.nii.gz`, `kspace_coil_01.nii.gz`, ..., instead of `kspace.nii.gz`. `reconstruction.nii.gz` is the root sum of squares of the coil images, without noise (`cm2DReconRSS` of cloudmr-tools gives the same). The maps are used as they are stored: MARIE writes `mu0 (Hx - i Hy)`, which is the receive sensitivity itself. Outside the body, where MARIE stores zero, the maps are continued three voxels outwards, so the surface of the body keeps its full sensitivity. All coils are divided by one common number, written in `reconstruction_report.json`.

This is not a multiplication of the k-space: a sensitivity multiplies the object, so in k-space it is a convolution. Multiplying the image afterwards is only an approximation, because artifacts and shifted fat would get the sensitivity of the wrong place.

```python
from camrie_tools.pipeline import run_pipeline
from camrie_tools.sequence import sequence_path

result = run_pipeline(
    rho_path="rho.nii.gz", t1_path="t1.nii.gz", t2_path="t2.nii.gz",
    sequence_file=sequence_path("PD-Weighted_Spin_Echo.seq"),
    output_dir="result",
    slice_normal=(0, 0, 1), isocenter_mm=(0, 0, 0),
    save_complex=True, save_raw=True,
)
print(result.reconstruction_path)
```

The example requires your three input maps. The smoke command generates its own inputs.

Geometry is expressed in LPS millimetres. The matrix `(Ny, Nx)`, the FOV `(readout, phase)` and the slice thickness are all read from the sequence (see above) and cannot be supplied: `matrix`, `fov_mm`, `slice_thickness_mm`, `--matrix`, `--fov-mm`, `--slice-thickness-mm` and `--geometry` are rejected as removed v2 parameters, and a sequence that does not encode one of them fails with an error naming it. A full 4-by-4 `affine` maps voxel indices to LPS millimetres and must agree with the sequence's FOV, matrix and thickness; otherwise use `slice_normal` and `isocenter_mm`. The default center is the body-model center. NIfTI headers store the corresponding RAS affine through SimpleITK's LPS conversion.

Default tissue units need no options; override individual maps with
`--rho-unit`, `--t1-unit`, `--t2-unit`, or `--delta-w-unit`. Direct prescription options are
`--rotation-deg LPS_X LPS_Y IN_PLANE` and `--translation-mm X Y Z`; they reuse the same LPS geometry
implementation as the Python API. `--units-config` and YAML `--config` remain optional.

| API setting | Default and meaning |
|---|---|
| `units` | rho percent, T1/T2 ms, delta_w rad/s; explicit per-map unit mapping |
| `b0` | 3 T |
| `affine`, `isocenter_mm`, `slice_normal`, `rotation_deg`, `translation_mm` | omitted; normal defaults to axial without affine |
| `num_slices`, `slice_gap_mm` | 1, 0 mm |
| `fov_mm`, `slice_thickness_mm` | not an input: read from the sequence (a missing value is an error) |
| `isochromat_method` | `regular`; one name or an ordered list |
| `method_parameters` | method-specific defaults below |
| `margin_mm` | `auto`: (0, 0, half the slice thickness), along readout/phase/slice. A real pulse also excites some tissue just outside the slice. Give (0,0,0) for the nominal slice only |
| `seed` | generated once and saved in resolved configuration |
| `use_gpu` | false |
| `engine` | `koma`: KomaMRI follows every isochromat. `mr0`: MR-zero calculates the dephasing inside each voxel (see *Simulation engines*) |
| `cpu_percent` | 100: every core available to the process is used for slice preparation and for the Julia simulation; give a lower percentage to limit them |
| `gpu_slices` | GPU runs only (default 1): how many slices the GPU simulates at the same time. Several slices share the GPU memory, so raise it only while they fit; on one GPU the gain is small (a 4-slice GRE took 95 s with 3 at a time against 86 s one after another), the CPU always follows `cpu_percent` instead |
| `n_threads`, `parallel_slices` | optional explicit overrides of the Julia thread count and the preparation workers; absent = follow `cpu_percent` (the automatic preparation workers are also limited by memory: the estimated memory of one slice times the workers must fit in 60 % of the available memory, on Windows the smaller of free RAM and free commit) |
| `reconstruction`, `apply_hamming` | `cartesian2d`, true |
| `image_oversampling`, `kspace_oversampling` | `remove`, `retain`; independent readout-output choices |
| `save_complex`, `save_raw`, `save_isochromats`, `debug` | all false |

Supported sampling methods: `regular`, `stratified`, `random`, `halton`, `sobol`, `sobol_rotated`, `poisson_disk`, `voxel_center_boundary_refine`, `adaptive_edge`, `adaptive_rho`, `importance_grad`, `octree_adaptive`. Isochromats are placed on the voxels of the sequence; the body model is interpolated at their positions, so it can have any resolution.

Method parameters: `subdivisions=[1,1,1]` or explicit `spacing_mm` (three numbers, **or the word `auto`**) for regular/stratified; `jitter=1`; `samples_per_voxel=8`; `min_distance_mm=1`; `boundary_samples=8`; `base_samples=1`; `refined_samples=8`; `refine_threshold=0.1`; `max_cell_mm=4`; `min_cell_mm=0.5`. Only parameters relevant to the selected method(s) are accepted.

### Isochromat spacing and ghosting (important)

**Why ghosts appear.** A regular lattice with spacing `d` samples the dephasing of every gradient, `exp(i·2π·k·z)`, only at discrete points, so the simulated signal is periodic in the gradient moment `k` with period `1/d`. When `k·d` reaches 1 cycle every lattice point has the same phase: spoilers, crushers and prephasers no longer dephase the signal and it returns as ghosts or stripes. Between 0.5 and 1 cycle the dephasing is only partial. The `k` that matters is the largest gradient moment of the whole sequence after excitation (prephasers, spoilers, crushers), not only the one reached during the readout. Example, spoiled GRE with 1333 1/m on the slice axis (cycles per lattice point): 2 mm → 2.67, 1 mm → 1.33, 0.8 mm → 1.07, 0.75 mm → 1.00 (ghosts), 0.2 mm → 0.27 (clean).

**Rule.** Keep `k·d ≤ 0.5` on every axis, i.e. `d ≤ 0.5 / k_max`. The number of isochromats grows as `1/(dx·dy·dz)`, so a uniformly fine lattice (0.2 mm: about 23 M candidates per slice in the GRE example) is very expensive.

**How to control it.**
- `spacing_mm: auto` (CLI `--spacing-mm auto`; **Automatic spacing** in the configurator). Recommended: it gave a clean GRE image with about 149 k isochromats per slice.
- An explicit finer `spacing_mm`, or more `subdivisions`. When a coherent lattice violates the rule, the run prints `WARNING` lines and stores them in `sampling_report.json` (`warnings`); the configurator shows the same check live.
- Randomised methods (`stratified` with `jitter` ≥ 0.25, `random`, `halton`, `sobol`) turn coherent ghosts into noise; they are not flagged. `stratified` combines with `auto`: `{"spacing_mm": "auto", "jitter": 1}`.
- **Fewer isochromats:** `auto_scale` (CLI `--auto-scale X Y Z`, 0.1–16, only with `spacing_mm: auto`) multiplies the automatic spacing per axis, e.g. `[1, 1, 2]` halves the points by doubling the slice spacing. Above 1 the lattice can alias again (the warning fires for coherent lattices), so pair it with `stratified` and `jitter: 1` and compare against the multiplier-1 image. `auto_scale` is stored in `sampling_report.json` (`spacing_auto.auto_scale`).

**How `auto` decides.** At run start the gradient trajectory of the sequence is followed (`k` is reset at excitation and changes sign at refocusing pulses; `camrie_tools.sequence.sequence_k_extent` returns `[kx, ky, kz]` in 1/m) to obtain `k_max` per axis. The spacing of each axis is `d = max(min(0.5 / k_max, cap), 0.05 mm)`, where `cap` is half a voxel for the readout and phase axes and a quarter of the slice thickness for the slice axis. Each axis therefore gets its own spacing (GRE example: 0.781 × 1.953 × 0.375 mm). The chosen values are written to `sampling_report.json` (`spacing_auto`); `resolved_config.yaml` keeps `auto`. If the 0.05 mm floor is reached, the warning still fires.

**Short repetition times.** The moment which one repetition leaves on the isochromats (the spoiler) adds up: after `n` repetitions the points of a regular grid are in phase again when `n·k·d` is a whole number on all three axes together, and the spoiled signal comes back as copies of the object. `0.5 / k_max` alone is the worst case, because the spoiler often is `k_max`: every second repetition is in phase. For a single-slice sequence `auto` therefore also takes the coarsest grid which brings back at most 1 % of the spoiled signal (`isochromats.returning_signal`), with T2 = 100 ms. For gre2d (TR 20 ms, TE 6 ms, testing phantom) this lowers the energy of the copies from 47 % to below 1 % of the image. A long TR changes nothing. Fluid (T2 of 1 s and more) can still show faint copies; compare with a finer `spacing_mm`. An explicit grid which brings back more than 10 % gives a warning.

**`.mtrk` files.** The same numbers come from the events of the file (`slice_layout.mtrk_moments`), using the purpose each pulse declares. gre2d, se2d and se2dms give the same `k_max` from the `.seq` and the `.mtrk`. A `.seq` which does not declare the purpose of its pulses is judged by flip angle (135° or more refocuses), so the two can differ, as in flair and tse.

### What the EPG paper means by isochromat phase samples

The ISMRM paper's phase equation, written as plain text:

```text
psi(r) = gamma * integral[ G(t) dot r ] dt
       = Delta_k dot r
```

`Delta_k` is the accumulated gradient moment vector for the time interval being considered (the paper's convention includes `gamma`). It points along an effective dephasing direction; the paper does not label that direction readout, phase-encode, or slice-select. Let `u` be position projected onto that direction:

```text
e = Delta_k / |Delta_k|
u = r dot e
psi(u) = |Delta_k| * u
```

The paper samples phase uniformly:

```text
psi_m = 2*pi*m/N,       m = 0, 1, ..., N-1
u_m   = 2*pi*m / (N*|Delta_k|)
```

Thus, for this one effective direction, uniform phase samples correspond to positions separated by `2*pi / (N*|Delta_k|)`. If `Delta_k` points along patient Z, the positions vary along Z; if it points along X, they vary along X. The paper's result is about phase samples in its uniform-voxel model, not a prescription for placing a 3D grid across an axial image or for CAMRIE's total spatial candidate count.

For the paper's regular SPGR and FSE examples, with `p` pulses:

```text
SPGR: N >= 2*p - 1   to represent all non-zero transverse EPG states
FSE:  N >= 4*p - 1   to represent all non-zero transverse EPG states
```

Those full-state bounds differ from the paper's signal-accuracy bounds (`N >= p` for SPGR and `N >= 2*p` for FSE). They apply to the sequence assumptions studied in the paper, not as universal CAMRIE spatial-grid settings. Source: [Malik et al., ISMRM 2016](https://cds.ismrm.org/protected/16MProceedings/PDFfiles/3196.html).

`PipelineResult` provides output paths, resolved settings, acquisition geometry, execution backend and empty-slice indices. `run_resolved(configuration.resolve(raw))` runs the same pipeline from a validated configuration. `configuration.load_yaml(path)` reads a raw mapping, `resolve(mapping)` validates it, and `save_yaml(resolved,path)` writes it. `normalize_isochromat_methods` validates method names. `read_sequence_params` and `sequence_report` inspect input sequences without changing them.

| Public helper | Parameters and result |
|---|---|
| `run_resolved(rc)` | A `ResolvedConfiguration`; returns the same `PipelineResult` as `run_pipeline`. |
| `normalize_isochromat_methods(methods)` | One string or a list/tuple of names; returns a lowercase tuple in input order. Empty, duplicate or unsupported entries fail together. |
| `read_sequence_params(seq_path)` | Pulseq/MTRK path; returns encoded/physically inferred dimensions, FOV, thickness and timing, with per-field sources. Unavailable quantities remain `None`; Pulseq trajectory estimates are marked `trajectory`. |
| `sequence_report(seq_path)` | Sequence path; returns native mode, absolute path, SHA256 and encoding/source metadata. |
| `reconstruct_raw(raw, output_dir, *, reconstruction=None, filter=None, save_complex=None, image_oversampling=None, kspace_oversampling=None)` | Raw NPZ path and output directory; omitted options inherit archived settings. Returns a `PipelineResult`; no Julia is required. |

## Simulation engines

`engine` chooses who calculates the signal. Everything else is the same command, the same sequence reader and the same output files.

| | `koma` (default) | `mr0` |
|---|---|---|
| Method | Bloch equation for every isochromat | phase distribution graphs: a formula for the dephasing inside a voxel |
| Points needed | many (tens of millions for a spoiled GRE) | two per image voxel, eight per slice thickness |
| RF pulse | the real waveform | acts at its center; flip angle and phase along the slice come from the real waveform, so the slice profile is included |
| Fat shift during the pulse, relaxation during the pulse | yes | no |
| Sampling methods | all | `regular` only; `spacing_mm: auto` is voxel/2, voxel/2, thickness/8 |

```bash
pip install "camrie-tools[mr0]"        # MR-zero and PyTorch, not installed by default
camrie run ... --engine mr0
```

Julia is still needed, to read the sequence. With `--device gpu` MR-zero runs on the GPU through PyTorch. MR-zero (MRzeroCore) is
published under the AGPL-3.0: check what that license asks before offering it in an online service. Reference: Endres et al., *Phase
distribution graphs for fast, differentiable, and spatially encoded Bloch simulations of arbitrary MRI sequences*, Magn Reson Med 2024.

## CLI and YAML

```sh
camrie run --config acquisition.yaml
camrie run --help
camrie experiment --help
camrie reconstruct --help
```

Explicit CLI options override YAML, then defaults apply. `camrie run --config result/resolved_config.yaml --output-dir repeat` reuses the saved configuration, including its random seed. The saved configuration is the complete schema example for that run.

| YAML section | Keys and defaults |
|---|---|
| `body_model` | required `rho`, `t1`, `t2`; `delta_w: null`; `b1_minus: []` (one complex map per receive coil); `units` as above |
| `acquisition` | required `sequence`; `b0: 3`. The matrix, FOV and slice thickness are read from the sequence and are not keys. |
| `prescription` | `affine: null`, `slice_normal: [0,0,1]` without affine, `isocenter_mm: null`, `rotation_deg: null`, `translation_mm: null`, `num_slices: 1`, `slice_gap_mm: 0` |
| `isochromats` | `methods: [regular]`, `parameters` as above, `margin_mm: auto` (half the slice thickness on each side of the slice; `[0,0,0]` = nominal slice only), `seed: null` generates a saved seed |
| `execution` | `device: cpu`, `cpu_percent: 100`; optional `n_threads` and `parallel_slices` (null = automatic), `gpu_slices` (GPU only, default 1), `engine: koma` or `mr0`. The CLI options are `--engine NAME`, `--cpu-percent PCT`, `--threads N`, `--parallel-slices N` and `--gpu-slices N`. The cores actually used are printed and saved under `resolved.execution_workers`. |
| `reconstruction` | `module: cartesian2d`, `filter: hamming`, `image_oversampling: remove`, `kspace_oversampling: retain` |
| `output` | required `dir`; `save_complex`, `save_raw`, `save_isochromats`, `debug`: false |
| `resolved`, `run_record` | generated provenance; omitted before a run |

The five installed commands are `camrie`, `camrie-install-julia`, `camrie-test-installation`,
`camrie-reconstruction-smoke` and `camrie-phantom`. Each supports `--help`. `camrie` has `run` and
`experiment` and `reconstruct` subcommands.

The local playground at `/` lists Pulseq `.seq` files placed directly in `playground_sequences/`. Pulseq's
[`tests/expected_output`](https://github.com/pulseq/pulseq/tree/master/tests/expected_output) has
example fixtures. To download textual `.seq` fixtures from Pulseq's `tests/` tree into the local
playground library, run `conda run -n able python scripts/download_pulseq_test_sequences.py` from
the repository root. Existing files are kept unless `--overwrite` is specified; downloads are
size- and blob-SHA-verified and remain untracked by default.
Select one sequence, configure its shared prescription (including LPS rotation and translation),
then add the desired isochromat method/parameter setups as comparison runs. The selected sequence
is plotted in the page with RF, gradient and ADC events. Pulseq unit-test fixtures are not all
complete imaging acquisitions; CAMRIE still requires resolvable geometry and a supported acquisition.

Download `camrie_experiment.json`, then run
`conda run -n koma camrie experiment --config camrie_experiment.json` (use the file's full path if it is not in the
current directory). Each variant runs serially into its own
output directory, and `experiment_results.json` is atomically updated after each run so completed
results remain available while later runs continue. The report embeds the middle-slice PNG,
sampling summary and resolved configuration for every run. Load that JSON in the playground to
compare previews side by side. A batch refuses to write into an existing output directory (the suggested name ends
with the time it was prepared, renewed at every download). To continue an interrupted or partly failed batch, add
`--resume` with the same output directory: completed runs are kept and the others are run again.

## Outputs and raw reconstruction

A completed run writes `reconstruction.nii.gz` (magnitude), `kspace.nii.gz` (the selected complex k-space representation), `kspace_axes.json`, `kspace_acquired.nii.gz` with `kspace_acquired_axes.json` (the acquired representation), `resolved_config.yaml`, `sequence_report.json`, `reconstruction_report.json`, acquisition and reconstruction geometry, `series_spec.json`, and slice previews. When k-space oversampling is removed successfully, `kspace_processed.nii.gz` contains the derived data. With receive coils these k-space files exist once for each coil (`kspace_coil_00.nii.gz`, `kspace_acquired_coil_00.nii.gz`, `reconstruction_complex_coil_00.nii.gz`, ...). Optional outputs are `reconstruction_complex.nii.gz`, `raw_data.npz` and per-slice isochromat NPZ files. Magnitude and complex images share the reconstruction geometry.

The sequence's nominal reconstruction matrix is `[Ny, Nx]`; the number of acquired ADC samples may be larger than nominal `Nx`. The nominal FOV is `[readout, phase]` and nominal readout voxel spacing is `FOV_readout / Nx`. Sequence reports distinguish nominal dimensions/FOV, acquired ADC count, requested sequence readout oversampling, and effective oversampling measured from the backend trajectory. For Pulseq, nominal readout size/oversampling may be inferred only from consistent ADC and physical trajectory evidence; these values are marked `trajectory`, not file-encoded, and rectangular matrices are supported. For MTRK, `settings.readout_os` is a requested setting only: the pinned backend may return a different sample count, which is reported rather than manufactured or repaired.

`reconstruction.image_oversampling` independently chooses the image grid. `remove` (default), for uniform Cartesian oversampling, inverse-transforms the acquired readout to spatial space, crops the centered nominal extent, transforms back to nominal readout k-space, then reconstructs the nominal matrix. `retain` uses the genuine acquired readout samples on an expanded readout matrix/FOV while preserving voxel spacing, physical image center, orientation and slice placement. `reconstruction.kspace_oversampling` independently chooses the exported representation. `retain` (default) exports the acquired samples and actual coordinates; `remove` applies the same spatial crop and transform-back operation to the exported k-space. It never removes high frequencies by simply truncating k-space. For no measured oversampling, either choice leaves the numerical result unchanged. A nonuniform trajectory can still have physically consistent readout oversampling: image retention evaluates the unchanged native-coordinate Fourier adjoint on the expanded grid, while spatial-crop removal is reported as unsupported and the acquired representation remains available.

The portable raw archive always preserves the original complex ADC measurements, native trajectory, sampling times and acquisition metadata, independent of either output choice. `camrie reconstruct` accepts both choices and inherits the archived values when they are omitted:

```sh
camrie reconstruct --raw result/raw_data.npz --output-dir from-raw \
  --image-oversampling retain --kspace-oversampling remove
```

```sh
camrie reconstruct --raw result/raw_data.npz --output-dir from-raw
camrie reconstruct --raw result/raw_data.npz --output-dir unfiltered --filter none --no-save-complex
```

```python
from camrie_tools.pipeline import reconstruct_raw
result = reconstruct_raw("result/raw_data.npz", "from-raw")
```

Raw reconstruction needs neither Julia nor original body maps or sequence files. Omitted `reconstruction`, `filter` and `save_complex` options inherit the archived settings; explicit values override them. Older archives without saved options use cartesian2d/Hamming/magnitude defaults. The archive is not modified.

The portable NPZ contains complex signal `[slice,profile,sample]`, actual ADC trajectory in inverse metres, ADC times, profile/sample ordering, geometry/affines, sequence hash, encoding, backend event descriptions and the resolved configuration. It loads without pickle. The format is versioned; malformed or inconsistent archives fail explicitly.

## Scientific contract and limits

Reconstruction uses Koma's trajectory of the unmodified sequence. Koma applies receiver phase once before export; Python does not reapply it. Single-readout acquisitions and conventional Cartesian TSE/FSE trains are supported: each echo in a train must follow a native refocusing event. Both require one distinct constant-ky line per profile, monotonic readout samples and constant kz. Echo-dependent complex signal is preserved without amplitude normalization. EPI-like trains without refocusing before each echo, non-Cartesian paths and incompatible through-plane encoding fail by name.

The reconstruction is the normalized Fourier adjoint evaluated at the actual sample coordinates. It is an exact inverse only for an orthogonal Fourier grid. Nonuniform sampling retains its sampling point-spread function; there is no interpolation, coordinate snapping, empirical amplitude correction or density compensation. Hamming applies a separable window in sorted sample order.

MTRK parsing/simulation support does not guarantee reconstruction support. Known KomaInterface RF-purpose, waveform-integration and readout-oversampling issues are recorded in [KOMA_INTERFACE_ISSUES.md](KOMA_INTERFACE_ISSUES.md). This release does not repair sequences or patch upstream libraries.

Removed v1 options fail explicitly: spin_factor/spin_axes, isotropic_spin_mm, spins_per_voxel, spin_method(s), source_voxel_sampling, slice_padding, t2star_factor/simt2s/t2s_path/t2star_path, B1 maps, configure_sequence, output_grid, seq_fov_mm, rho/t1/t2_scale, remove_os, dc_correction, flip_phase_override, phase_reorder_override, export_dicom, use_hdf5 and final_nifti_path. Use sampling parameters, explicit units, `margin_mm` and `output_dir` where applicable; there is no numerical equivalence promised for removed heuristics.

## Validation

```sh
python -m pytest -m "not slow and not suite"
python -m pytest tests/test_trajectory_koma.py
```

The real tests verify spin-echo trajectory units/polarity/refocusing with asymmetric point sources and receiver phase with an analytic acquisition. Independent mathematical tests compare genuinely nonuniform adjoints with a dense Fourier matrix and its inner-product identity. Historical and current evidence are distinguished in [TEST_RESULTS.md](TEST_RESULTS.md); implementation history and pre-release decisions are retained in [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

### Reference-sequence validation matrix

These are existing validation results, not a claim that every acquisition of a given format works.
Full reconstruction still requires a supported native trajectory and reliable sequence event metadata.

| Reference acquisition | Status | Evidence / limitation |
|---|---|---|
| Bundled `PD-Weighted_Spin_Echo.seq` (Pulseq SE) | Pass: native simulation and trajectory checks | `tests/test_trajectory_koma.py`; independent receiver-phase and raw-reconstruction contracts are covered by the current test suite. |
| Pulseq `gre_seq`, `gre2d_seq`, `se2d_seq`, and `ismrm_cart` references | Pass: event/trajectory checks | Recorded in `TEST_RESULTS.md` entry 115; these checks are not a blanket end-to-end result for unrelated sequences. |
| `IXIguy_T1_TSE.seq`, `IXIguy_T2_TSE.seq` (Pulseq TSE, external fixtures) | Pass: ETL-4 simulation, physical landmarks, exports, and independent raw reconstruction | Detailed results in [TSE_VALIDATION.md](docs/TSE_VALIDATION.md). |
| PD/SE MTRK and spoiled-GRE MTRK references | Not a release-level reconstruction pass | RF purpose can be lost/inferred and RF discretization can alter the simulated waveform; observed MTRK oversampling may not be applied. See [KOMA_INTERFACE_ISSUES.md](KOMA_INTERFACE_ISSUES.md). |
| MTRK with multiple same-channel events in one block; native multislice / through-slice encoding | Blocked by KomaInterface / the 2D Cartesian model | The pinned reader's `only(channels[5])` limitation and the package's explicit 2D geometry constraints are documented in [KOMA_INTERFACE_ISSUES.md](KOMA_INTERFACE_ISSUES.md). |
| Four TSE files in [TSE_VALIDATION.md](docs/TSE_VALIDATION.md): PD under `IXI_sequences`; T1/PD/T2 under `IXI_sequences_w` | Blocked: incompatible native kz trajectory | The unchanged constant-kz criterion fails; cause is unresolved and no sequence or backend workaround is applied. |
| EPI-like trains without refocusing before each echo, radial / non-Cartesian paths | Blocked by the stated reconstruction model | EPI echo/event structure and non-Cartesian or varying-ky trajectories fail explicit validation; see [KOMA_INTERFACE_ISSUES.md](KOMA_INTERFACE_ISSUES.md). |

MTRK remains a supported input format for inspection and simulation where the installed backend can
read it. Its format alone does not establish reliable RF semantics or reconstruction eligibility.
