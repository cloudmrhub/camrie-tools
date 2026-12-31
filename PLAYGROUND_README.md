# CAMRIE Playground

From the repository root, install once and start the local configurator:

```powershell
conda activate koma
pip install -e ".[playground]"
camrie-playground
```

Open `http://127.0.0.1:8765/` for one run, `/experiments` for a batch, `/reconstruct` to reconstruct a saved raw archive again, or `/library` to manage the sequences and body models the first two select from.

A **batch** (`/experiments`) starts from a **base configuration**: the form on the left, which you can fill from a pasted command or a loaded configuration file. In the **batch builder** on the right you first choose **what to vary**, then append the variants; everything else stays as in the base.

- **Body model** (keep the sequence and sampling): append library body models; the base body model is the first run unless you untick it.
- **Sequence** (keep the body model and sampling): append library sequences, with the base sequence as the first run.
- **Sampling**: append the current sampling setup, change it, append again.

With the default sampling every run uses one isochromat per voxel of its own reference grid, so different resolutions are respected. The batch output directory is named after the batch (`results/batch-bodies__PD-Weighted-Spin-Echo__B0-1.5T__2sl__2bodies`, for example). The downloaded JSON is run with `camrie experiment --config` and each run gets its own sub-directory, preview and entry in `experiment_results.json`; loading that report shows each run's sequence, body model and sampling.

The **Library** tab is where you add a `.seq` or `.mtrk` file, add body-model maps (uploaded or by path), create or preview a virtual phantom, and choose the library folder. **Single run** and **Batch experiments** only select from the library: pick a sequence and a body model, then configure the run. Sequences are `.seq` files in `playground_sequences/`; body models are folders in `playground_bodymodels/` holding `rho`, `t1`, `t2` (and optionally `delta_w`) NIfTI maps. Selecting a body model fills the map paths and units and shows a preview. A pasted command whose files are not in the library still fills the form (a note says so), but the files can only be changed by selecting library entries. The paste box (on Single run and on Batch experiments) also accepts a configuration: the `experiment.yaml` the Single run page downloads, or the `resolved_config.yaml` a run wrote (YAML is read by the server), or choose the file. On the Batch page the loaded values become the base configuration; choose what to vary in the batch builder on the right and append the variants.

Sampling defaults to the `regular` method with a physical spacing equal to the resolution of the reference grid: the sequence resolution (readout × phase × slice) for the sequence reference, or the body-model voxel size for the body reference. The field follows the selection until you edit it. The output directory is suggested from the experiment (sequence, body model, B0, slices, reference, method and spacing, seed, device) and the suggestion updates whenever one of those changes, replacing what is in the field even if you typed it; what you type is kept until the next such change, and clearing the field brings the suggestion back. A pasted `--output-dir` is kept the same way. The name also records whether the off-resonance map is used (`dw`) or the body model has one that is left out (`nodw`).

Off-resonance (`delta_w`): the body-model description states whether the model includes the map. If the form uses a library model's rho, T1 and T2 without its `delta_w` (for example a pasted command without `--delta-w`), a warning explains that off-resonance effects such as the fat chemical shift are not simulated, with a button that adds the map. The batch base summary shows the same state.

The body-model library folder defaults to `playground_bodymodels/` next to the page; change it under *Library folder* on the Library page (Windows, Linux or macOS paths), or start with `camrie-playground --body-model-dir DIR`. If you open the HTML file directly from disk there is no Library page: use *Choose folder…* in section 2 of the run page to list a folder's models (previews and adding need the server). See [playground_bodymodels/README.md](playground_bodymodels/README.md).

For one run, copy the generated command and run it in a terminal. For a batch, add each variant, download the JSON, then run the generated command (set the path field to where the file was saved):

```powershell
conda run -n koma camrie experiment --config camrie_experiment.json
```

The batch runs sequentially and updates `experiment_results.json` as each variant finishes. Load that JSON in the batch page to compare results.

Progress: runs show tqdm-style bars (no extra dependency): *Preparing slices* while the isochromats are generated, and *Simulating slice i/n* with the percentage, elapsed time and an estimate of the time left while Koma runs (Koma's own multi-line progress output is folded into that single bar). A batch prints `[i/n] Completed ... (batch 12:05 elapsed, about 24:10 left)` after every run. On a terminal the bar is redrawn in place; when output goes to a file or pipe a short line is printed every 10 %. The generated commands use `conda run --no-capture-output`, which is what lets conda show the output while the run is in progress (without it conda prints everything at the end).
