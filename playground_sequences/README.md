# Local Pulseq playground sequences

Put `.seq` files directly in this directory. The local `camrie-playground` server lists them in
the sequence selector, inspects the selected file, and displays its RF, gradient, and ADC plot.
Reload the page after adding files. Nested directories are not scanned.

From the CAMRIE-tools repository root, download Pulseq's test sequences with:

```powershell
conda run -n able python scripts/download_pulseq_test_sequences.py
```

The script downloads textual `.seq` files from Pulseq's `tests/` tree, including
`expected_output` and `legacy/approved`. Nested paths are flattened into filenames, existing files
are kept by default, and `--overwrite` replaces matching files. The script checks each download
against GitHub's reported size and blob SHA before saving it. The fixtures are stored locally and
are not added to Git by default.

Pulseq's generated test fixtures are not necessarily full imaging acquisitions: CAMRIE still
applies its geometry requirements and supported-reconstruction checks. The browser file picker
remains available for one-off sequences and supports `.seq` and `.mtrk`; the repository library is
for Pulseq `.seq` files.
