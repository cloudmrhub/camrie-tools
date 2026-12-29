# Local playground body models

Each sub-directory here is one prepared body model. The `camrie-playground` **Library** page manages them, and
the Single run and Batch experiments pages select from the list. Selecting one fills the map paths and units
and shows a preview. After adding folders by hand, reload the Library page (or press *Use this folder* again)
to refresh the list.

```text
playground_bodymodels/
  head-2mm/
    rho.nii.gz        required  proton density
    t1.nii.gz         required  T1
    t2.nii.gz         required  T2
    delta_w.nii.gz    optional  off-resonance (also accepted as dw)
    body_model.json   optional  units and description (see below)
```

Maps may be `.nii` or `.nii.gz`, with any letter case in the name (`T1.NII.GZ` is fine on Windows, Linux and
macOS alike). Folders that cannot be used (a missing map, an unreadable file, an unknown unit) are not listed;
the page shows why. Nested folders and names starting with `.` (`.DS_Store`, `._*`) are ignored.

## Which folder is the library

This folder (next to the page) is only the default. To use another one, open *Library folder* on the Library page,
type or paste its path (Windows `C:\...`, macOS/Linux `/...` or `~/...`) and press *Use this folder*; the choice
is remembered in `~/.camrie/playground_settings.json`. *Reset to default* goes back to this folder. The folder
must exist on the machine that runs `camrie-playground`. A `C:\...` path given to a server running in WSL is
mapped to `/mnt/c/...`. Alternatively, start the server with `camrie-playground --body-model-dir DIR` or set
`CAMRIE_BODY_MODEL_DIR` (both override the remembered choice).

**Page opened from disk (no server).** There is no Library page. The browser cannot read a folder by itself, so
section 2 of the run page guesses the library path from where the page was opened and offers *Choose folder…*;
picking the library folder lists its models and builds their paths from the *Folder* field (correct it if the
guess is wrong). Previews, adding and creating need `camrie-playground`.

## `body_model.json` (optional)

```json
{
  "description": "Hugo head, 2 mm",
  "units": {"rho": "percent", "t1": "ms", "t2": "ms", "delta_w": "rad/s"},
  "maps": {"rho": "/data/bodymodels/hugo/rho.nii.gz"}
}
```

* `units` defaults to the units in `phantom_config.json` (written by `camrie-phantom`), then to the package
  defaults. Supported: rho `percent`/`fraction`, T1 and T2 `ms`/`s`, delta_w `rad/s`/`Hz`/`ppm`.
* `maps` points at maps that live elsewhere (absolute, or relative to this folder), so large files are not
  duplicated. Maps that are not listed are looked up by name in the folder.

## Adding from the Library page

* **Existing maps:** open *Add existing maps to the library*, choose each map file (uploaded and stored here) or
  type its path (referenced in place; tick *Copy* to store it here instead), pick the units and give a name.
* **Body-model ZIP:** open *Add a body-model ZIP to the library* and choose the ZIP that CAMRIE-app takes (PD/rho,
  T1, T2 and optionally dw maps in any folder, with an optional `info.json`). It is unzipped into one folder here,
  named after the ZIP unless you give a name.
* **Virtual phantom:** open *Create a virtual phantom*, set the parameters, press *Preview phantom* to see the
  maps (nothing is saved), then *Create in library*. The name is optional (e.g. `two-layer-32x32x32-2mm`). The
  phantom is generated here with the same generator as `camrie-phantom`.

An existing name is never overwritten, and a failed add leaves nothing behind. The contents of this folder are
local and not added to Git.
