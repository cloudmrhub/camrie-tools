"""Local library of prepared body models for the configurator (``playground_bodymodels/``).

One body model is one directory. It holds the NIfTI maps ``rho``, ``t1`` and ``t2`` and, optionally, ``delta_w``
(``.nii`` or ``.nii.gz``), and may hold a ``body_model.json`` manifest::

    {"description": "...", "units": {"rho": "percent", "t1": "ms", "t2": "ms"},
     "maps": {"rho": "/data/rho.nii.gz"}}          # maps that live elsewhere; relative paths are relative to the folder

``units`` defaults to those of ``phantom_config.json`` (written by ``camrie-phantom``), then to the package defaults.
Nothing here runs a simulation.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from camrie_tools.body_model import DEFAULT_UNITS, MAP_NAMES, SUPPORTED_UNITS

MANIFEST = "body_model.json"
PHANTOM_CONFIG = "phantom_config.json"
NIFTI_SUFFIXES = (".nii.gz", ".nii")
REQUIRED_MAPS = ("rho", "t1", "t2")
FILE_STEMS = {"rho": ("rho",), "t1": ("t1",), "t2": ("t2",), "delta_w": ("delta_w", "dw")}
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PHANTOM_PARAMETERS = ("size", "spacing_mm", "phantom_type", "inner_radius_mm", "outer_radius_mm",
                      "rho_inner_percent", "rho_outer_percent", "t1_inner_ms", "t1_outer_ms",
                      "t2_inner_ms", "t2_outer_ms")
PREVIEW_CACHE_SIZE = 24
_preview_cache: Dict[Tuple[str, str], bytes] = {}


class BodyModelError(ValueError):
    """A body model cannot be read or created; the message names the reason."""


class BodyModelExists(BodyModelError):
    """A body model of that name already exists (nothing is overwritten)."""


class BodyModelNotFound(LookupError):
    """No body model of that name is in the library."""


_WINDOWS_DRIVE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
WSL_MOUNT_ROOT = Path("/mnt")


def local_path(text: Any) -> Path:
    """A path typed on any OS, as a path on this machine.

    ``~`` is expanded. A Windows drive path (``C:\\data\\x``) given to a Linux server is mapped to its WSL mount
    (``/mnt/c/data/x``) when that mount exists, so a Windows browser can drive a server running in WSL.
    """
    text = os.path.expanduser(str(text).strip())
    match = _WINDOWS_DRIVE.match(text)
    if match and os.name != "nt":
        mount = WSL_MOUNT_ROOT / match.group(1).lower()
        if mount.is_dir():
            return mount.joinpath(*[part for part in re.split(r"[\\/]+", match.group(2)) if part])
    return Path(text)


def nifti_suffix(name: str) -> Optional[str]:
    lowered = name.lower()
    return next((suffix for suffix in NIFTI_SUFFIXES if lowered.endswith(suffix)), None)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BodyModelError(f"{path.name}: cannot be read as JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BodyModelError(f"{path.name}: the top level must be an object")
    return data


def _units(raw: Any, maps, where: str) -> Dict[str, str]:
    """Unit of every present map: the defaults, overridden by ``raw`` (validated against the supported units)."""
    units = {name: DEFAULT_UNITS[name] for name in MAP_NAMES if name in maps}
    if raw is None:
        return units
    if not isinstance(raw, Mapping):
        raise BodyModelError(f"{where}: units must be a mapping of map name to unit")
    for key, unit in raw.items():
        if key not in SUPPORTED_UNITS:
            raise BodyModelError(f"{where}: unknown map {key!r} in units; use {', '.join(MAP_NAMES)}")
        if unit not in SUPPORTED_UNITS[key]:
            raise BodyModelError(f"{where}: unsupported {key} unit {unit!r}; supported: {', '.join(SUPPORTED_UNITS[key])}")
        if key in units:
            units[key] = unit
    return units


def _spacing_mm(spacing) -> np.ndarray:
    spacing = np.asarray(spacing, dtype=np.float64)
    # The reader treats headers whose largest spacing is below 0.1 as metres (see body_model._normalise_sitk_to_mm).
    return spacing * 1000.0 if np.max(np.abs(spacing)) < 0.1 else spacing


def _header(path: Path) -> Dict[str, Any]:
    import SimpleITK as sitk

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    try:
        reader.ReadImageInformation()
    except Exception as exc:  # noqa: BLE001 - SimpleITK raises RuntimeError with the reason
        raise BodyModelError(f"cannot read {path.name}: {str(exc).strip().splitlines()[0]}") from exc
    if reader.GetDimension() != 3:
        raise BodyModelError(f"{path.name} must be a 3-D image, got {reader.GetDimension()}-D")
    size = [int(n) for n in reader.GetSize()]
    spacing = _spacing_mm(reader.GetSpacing())
    return {"size": size, "spacing_mm": [float(d) for d in spacing],
            "fov_mm": [float(n * d) for n, d in zip(size, spacing)]}


def _find_file(directory: Path, stems) -> Optional[Path]:
    """``<stem>.nii.gz`` or ``<stem>.nii`` in the folder, whatever the case (Linux file systems are case-sensitive,
    Windows and macOS usually are not, so the same folder must list the same way everywhere)."""
    by_lowercase_name: Dict[str, Path] = {}
    for child in sorted(directory.iterdir(), key=lambda path: path.name):
        if child.is_file():
            by_lowercase_name.setdefault(child.name.lower(), child)
    for stem in stems:
        for suffix in NIFTI_SUFFIXES:
            if f"{stem}{suffix}" in by_lowercase_name:
                return by_lowercase_name[f"{stem}{suffix}"]
    return None


def _locate_maps(directory: Path, manifest: Mapping[str, Any]) -> Tuple[Dict[str, Path], bool]:
    declared = manifest.get("maps") or {}
    if not isinstance(declared, Mapping):
        raise BodyModelError(f"{MANIFEST}: maps must be a mapping of map name to file path")
    unknown = sorted(set(declared) - set(MAP_NAMES))
    if unknown:
        raise BodyModelError(f"{MANIFEST}: unknown map(s) {', '.join(map(str, unknown))}; use {', '.join(MAP_NAMES)}")
    maps: Dict[str, Path] = {}
    for name in MAP_NAMES:
        if name in declared:
            text = str(declared[name])
            path = local_path(text)
            if not path.is_absolute():
                # A manifest written on Windows may separate a relative path with backslashes.
                path = directory.joinpath(*[part for part in re.split(r"[\\/]+", text) if part and part != "."])
            maps[name] = path
        else:
            found = _find_file(directory, FILE_STEMS[name])
            if found is not None:
                maps[name] = found
    missing = [name for name in REQUIRED_MAPS if name not in maps]
    if missing:
        raise BodyModelError("missing " + ", ".join(missing) + " (expected rho, t1 and t2 as .nii or .nii.gz files)")
    for name, path in maps.items():
        if not path.is_file():
            raise BodyModelError(f"{name}: file not found: {path}")
    return {name: path.resolve() for name, path in maps.items()}, bool(declared)


def _describe_phantom(config: Mapping[str, Any]) -> str:
    kind = str(config.get("phantom_type", "")).replace("_", "-")
    size, spacing = config.get("size_xyz"), config.get("spacing_mm_xyz")
    if not kind or not size or not spacing:
        return "Virtual phantom"
    return f"{kind} virtual phantom, {' x '.join(map(str, size))} voxels at {' x '.join(f'{d:g}' for d in spacing)} mm"


def read_entry(directory) -> Dict[str, Any]:
    """The library entry of one body-model directory. Raises BodyModelError naming what is wrong with it."""
    directory = Path(directory).resolve()
    manifest = _read_json(directory / MANIFEST)
    phantom = _read_json(directory / PHANTOM_CONFIG)
    maps, referenced = _locate_maps(directory, manifest)
    units = _units(manifest["units"] if "units" in manifest else phantom.get("units"), maps,
                   MANIFEST if "units" in manifest else PHANTOM_CONFIG)
    headers = {}
    for name, path in maps.items():
        try:
            headers[name] = _header(path)
        except BodyModelError as exc:
            raise BodyModelError(f"{name}: {exc}") from exc
    warnings = [f"{name} is on a different grid than rho; every map is evaluated through its own affine"
                for name in maps if name != "rho"
                and (headers[name]["size"] != headers["rho"]["size"]
                     or not np.allclose(headers[name]["spacing_mm"], headers["rho"]["spacing_mm"], rtol=1e-4))]
    description = manifest.get("description") or (_describe_phantom(phantom) if phantom else "")
    stamp = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in maps.values()]
    manifest_path = directory / MANIFEST
    if manifest_path.is_file():
        stamp.append((str(manifest_path), manifest_path.stat().st_mtime_ns, manifest_path.stat().st_size))
    return {
        "name": directory.name,
        "directory": str(directory),
        "maps": {name: str(path) for name, path in maps.items()},
        "units": units,
        "description": str(description),
        "origin": "referenced" if referenced else "phantom" if phantom else "library",
        "grid": headers["rho"],
        "warnings": warnings,
        "version": hashlib.sha1(repr(stamp).encode("utf-8")).hexdigest()[:12],
    }


def list_entries(root) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Every readable body model below ``root`` and the folders that were skipped, with the reason."""
    root = Path(root)
    entries, skipped = [], []
    for directory in sorted(root.iterdir(), key=lambda path: path.name.casefold()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        try:
            entries.append(read_entry(directory))
        except BodyModelError as exc:
            skipped.append({"name": directory.name, "reason": str(exc)})
    return entries, skipped


def get_entry(root, name: str) -> Dict[str, Any]:
    if not name or Path(name).name != name or name in {".", ".."} or "\\" in name or name.startswith("."):
        raise BodyModelNotFound(f"no body model named {name!r}")
    directory = Path(root) / name
    if not directory.is_dir():
        raise BodyModelNotFound(f"no body model named {name!r}")
    return read_entry(directory)


def _require_name(name: str) -> None:
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise BodyModelError("the name must be 1-64 characters: letters, digits, '.', '_' or '-', starting with a "
                             "letter or digit")


# ═══════════════════════════════════════════════════════════════════════════════
# preview
# ═══════════════════════════════════════════════════════════════════════════════

def _centre(array: np.ndarray) -> Tuple[int, int, int]:
    """Voxel (k, j, i) at the centre of the bounding box of the positive values; the volume centre if there is none."""
    positive = np.argwhere(np.isfinite(array) & (array > 0))
    if not len(positive):
        return tuple(n // 2 for n in array.shape)
    return tuple(int(v) for v in (positive.min(axis=0) + positive.max(axis=0)) // 2)


def preview_png(entry: Mapping[str, Any], cache: bool = True) -> bytes:
    """Axial, coronal and sagittal slices through the body of every map, as a PNG (voxel-index view, not reoriented)."""
    import SimpleITK as sitk
    from matplotlib.figure import Figure

    key = (entry["directory"], entry["version"])
    if cache and key in _preview_cache:
        return _preview_cache[key]
    names = [name for name in MAP_NAMES if name in entry["maps"]]      # rho is always first
    figure = Figure(figsize=(7.6, 2.35 * len(names)), dpi=90)
    axes = figure.subplots(len(names), 3, squeeze=False)
    rho_centre, rho_shape = None, None
    for row, name in enumerate(names):
        try:
            image = sitk.ReadImage(entry["maps"][name])
        except Exception as exc:  # noqa: BLE001
            raise BodyModelError(f"{name}: cannot read {entry['maps'][name]}: {str(exc).strip().splitlines()[0]}") from exc
        data = sitk.GetArrayFromImage(image).astype(np.float64)
        sx, sy, sz = _spacing_mm(image.GetSpacing())
        if name == "rho":
            rho_centre, rho_shape = _centre(data), data.shape
        # Every map on the grid of rho is cut at the same voxel so the rows can be compared.
        k, j, i = rho_centre if data.shape == rho_shape else _centre(data)
        finite = data[np.isfinite(data)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        if high <= low:
            high = low + 1.0
        unit = entry["units"].get(name, "")
        for column, (view, plane, aspect) in enumerate((
                ("axial", data[k], sy / sx), ("coronal", data[:, j, :], sz / sx), ("sagittal", data[:, :, i], sz / sy))):
            axis = axes[row][column]
            axis.imshow(plane, cmap="gray", vmin=low, vmax=high, origin="lower", aspect=aspect, interpolation="nearest")
            axis.set_title(f"{name} {view} [{low:g}-{high:g} {unit}]", fontsize=7)
            axis.set_xticks([])
            axis.set_yticks([])
    figure.tight_layout()
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    png = buffer.getvalue()
    if cache:
        while len(_preview_cache) >= PREVIEW_CACHE_SIZE:
            _preview_cache.pop(next(iter(_preview_cache)))
        _preview_cache[key] = png
    return png


# ═══════════════════════════════════════════════════════════════════════════════
# adding
# ═══════════════════════════════════════════════════════════════════════════════

def add_entry(root, name: str, *, uploads: Optional[Mapping[str, Any]] = None,
              paths: Optional[Mapping[str, str]] = None, units: Any = None, description: str = "",
              copy: bool = False, base_directory: Optional[str] = None) -> Dict[str, Any]:
    """Add a body model to the library and return its entry.

    ``uploads`` maps a map name to a file-like object with ``filename`` and ``save(path)`` (always copied into the
    library); ``paths`` maps a map name to an existing file, which is referenced from ``body_model.json`` unless
    ``copy`` is true. Relative paths are resolved against ``base_directory`` (default: the working directory).
    An existing name is never overwritten and a failure leaves nothing behind.
    """
    _require_name(name)
    root = Path(root)
    target = root / name
    if target.exists():
        raise BodyModelExists(f"a body model named {name!r} already exists")
    base = local_path(base_directory) if base_directory else Path.cwd()

    sources: Dict[str, Tuple[str, Any, str]] = {}
    for map_name in MAP_NAMES:
        upload = (uploads or {}).get(map_name)
        raw_path = (paths or {}).get(map_name)
        if upload is not None and getattr(upload, "filename", ""):
            suffix = nifti_suffix(upload.filename)
            if suffix is None:
                raise BodyModelError(f"{map_name}: {upload.filename} is not a .nii or .nii.gz file")
            sources[map_name] = ("upload", upload, suffix)
        elif raw_path:
            path = local_path(raw_path)
            path = (path if path.is_absolute() else base / path).resolve()
            if not path.is_file():
                raise BodyModelError(f"{map_name}: file not found: {path}")
            suffix = nifti_suffix(path.name)
            if suffix is None:
                raise BodyModelError(f"{map_name}: {path.name} is not a .nii or .nii.gz file")
            sources[map_name] = ("path", path, suffix)
    missing = [name_ for name_ in REQUIRED_MAPS if name_ not in sources]
    if missing:
        raise BodyModelError("rho, t1 and t2 are required; missing " + ", ".join(missing))
    selected_units = _units(units, sources, "units")

    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".adding-", dir=root))
    try:
        manifest: Dict[str, Any] = {"units": selected_units}
        if description:
            manifest["description"] = str(description)
        referenced: Dict[str, str] = {}
        for map_name, (kind, source, suffix) in sources.items():
            if kind == "upload":
                source.save(str(temporary / f"{map_name}{suffix}"))
            elif copy:
                shutil.copyfile(source, temporary / f"{map_name}{suffix}")
            else:
                referenced[map_name] = str(source)
        for map_name, (kind, source, suffix) in sources.items():
            checked = source if map_name in referenced else temporary / f"{map_name}{suffix}"
            try:
                _header(checked)
            except BodyModelError as exc:
                raise BodyModelError(f"{map_name}: {exc}") from exc
        if referenced:
            manifest["maps"] = referenced
        (temporary / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return read_entry(target)


def suggest_phantom_name(root, parameters: Mapping[str, Any]) -> str:
    """A free, descriptive name such as ``two-layer-32x32x32-2mm`` (``-2``, ``-3``... if it is taken)."""
    kind = str(parameters.get("phantom_type") or "asymmetric").replace("_", "-")
    try:
        size = "x".join(str(int(n)) for n in parameters["size"])
        spacing = f"{float(parameters['spacing_mm'][0]):g}mm"
        base = f"{kind}-{size}-{spacing}"
    except (KeyError, TypeError, ValueError, IndexError):
        base = f"{kind}-32x32x32-2mm"           # the generator defaults; generate() reports any real problem
    if not NAME_PATTERN.fullmatch(base):
        base = kind
    root = Path(root)
    name, number = base, 1
    while (root / name).exists():
        number += 1
        name = f"{base}-{number}"
    return name


def create_phantom(root, name: Optional[str] = None, **parameters: Any) -> Dict[str, Any]:
    """Generate a virtual phantom directly into the library (the same generator as ``camrie-phantom``).

    Without a ``name`` one is chosen from the parameters."""
    from camrie_tools import phantom

    unknown = sorted(set(parameters) - set(PHANTOM_PARAMETERS))
    if unknown:
        raise BodyModelError(f"unknown phantom parameter(s): {', '.join(unknown)}")
    name = name or suggest_phantom_name(root, parameters)
    _require_name(name)
    root = Path(root)
    target = root / name
    if target.exists():
        raise BodyModelExists(f"a body model named {name!r} already exists")
    root.mkdir(parents=True, exist_ok=True)
    try:
        phantom.generate(target, **parameters)
    except (ValueError, OSError) as exc:
        shutil.rmtree(target, ignore_errors=True)    # the directory did not exist before this call
        raise BodyModelError(str(exc)) from exc
    return read_entry(target)


def preview_phantom(**parameters: Any) -> bytes:
    """The preview PNG of a phantom, generated in a temporary folder that is removed again (nothing is kept)."""
    from camrie_tools import phantom

    unknown = sorted(set(parameters) - set(PHANTOM_PARAMETERS))
    if unknown:
        raise BodyModelError(f"unknown phantom parameter(s): {', '.join(unknown)}")
    temporary = Path(tempfile.mkdtemp(prefix="camrie-phantom-preview-"))
    try:
        try:
            phantom.generate(temporary / "phantom", **parameters)
        except (ValueError, OSError) as exc:
            raise BodyModelError(str(exc)) from exc
        return preview_png(read_entry(temporary / "phantom"), cache=False)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ZIP import (the body-model ZIP of CAMRIE-app: maps found by name, optionally described by an info.json)
# ═══════════════════════════════════════════════════════════════════════════════

ZIP_MAP_ALIASES = {
    "rho": {"rho", "rhoh", "pd", "protondensity", "protondensitymap", "density"},
    "t1": {"t1", "t1map", "t1ms", "longitudinalrelaxation"},
    "t2": {"t2", "t2map", "t2ms", "transverserelaxation"},
    "delta_w": {"dw", "deltaw", "offresonance"},
}
IMAGE_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")
MAX_ZIP_BYTES = 4 * 1024 ** 3
MAX_ZIP_MEMBERS = 5000
_ZIP_ROLE_KEYS = ("role", "type", "name", "label", "modality", "contrast")


def _normalised(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _image_stem(name: str) -> Optional[str]:
    lowered = name.lower()
    for suffix in IMAGE_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: len(name) - len(suffix)]
    return None


def _extract_zip(zip_path: Path, out_dir: Path) -> None:
    """Extract a ZIP into ``out_dir``: paths that leave it, macOS/hidden entries and oversized archives are refused."""
    import zipfile

    try:
        archive = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise BodyModelError("this is not a readable ZIP file") from exc
    with archive:
        members = archive.infolist()
        if len(members) > MAX_ZIP_MEMBERS:
            raise BodyModelError(f"the ZIP holds {len(members)} entries (more than {MAX_ZIP_MEMBERS})")
        if sum(member.file_size for member in members) > MAX_ZIP_BYTES:
            raise BodyModelError(f"the ZIP would extract to more than {MAX_ZIP_BYTES // 1024 ** 3} GiB")
        root = out_dir.resolve()
        for member in members:
            parts = [part for part in re.split(r"[\\/]+", member.filename) if part]
            if not parts or parts[0] == "__MACOSX" or any(part.startswith(".") and part not in (".", "..") for part in parts):
                continue                                   # macOS resource forks and hidden files carry no maps
            target = root.joinpath(*parts).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                raise BodyModelError(f"unsafe path inside the ZIP: {member.filename}") from None
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, open(target, "wb") as destination:
                shutil.copyfileobj(source, destination)


def _declared_candidates(info: Any, aliases) -> List[str]:
    """File names an info.json declares for a role (a key, or a ``role``/``type``/``name``... value, naming it)."""
    found: List[str] = []

    def strings(value: Any) -> List[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            preferred = [value[key] for key in ("local_path", "path", "filepath", "filename", "file", "name", "key")
                         if isinstance(value.get(key), str)]
            return preferred + [text for item in value.values() for text in strings(item)]
        if isinstance(value, list):
            return [text for item in value for text in strings(item)]
        return []

    def walk(value: Any, hint: Any = None) -> None:
        if _normalised(hint or "") in aliases:
            found.extend(strings(value))
        if isinstance(value, dict):
            if any(_normalised(value[key]) in aliases for key in _ZIP_ROLE_KEYS if value.get(key) is not None):
                found.extend(strings(value))
            for key, item in value.items():
                walk(item, key)
        elif isinstance(value, list):
            for item in value:
                walk(item, hint)

    walk(info)
    return found


def _resolve_in_tree(root: Path, text: str) -> Optional[Path]:
    name = re.split(r"[\\/]+", text.strip())[-1]
    if not name:
        return None
    for relative in (text.replace("\\", "/"), name):
        candidate = root / relative
        if candidate.is_file() and _image_stem(candidate.name) is not None:
            return candidate
    lowered = name.lower()
    for child in sorted(root.rglob("*"), key=lambda path: (len(path.parts), str(path))):
        if child.is_file() and child.name.lower() in (lowered, lowered + ".gz"):
            return child
    return None


def _scan_for_role(root: Path, aliases, taken: set, allow_partial: bool = True) -> Optional[Path]:
    exact, partial = [], []
    for path in root.rglob("*"):
        stem = _image_stem(path.name) if path.is_file() else None
        if stem is None or path in taken:
            continue
        normalised = _normalised(stem)
        if normalised in aliases:
            exact.append(path)
        elif allow_partial and any(alias in normalised for alias in aliases):
            partial.append(path)
    for group in (exact, partial):
        if group:
            return sorted(group, key=lambda path: (len(path.name), str(path)))[0]
    return None


def _find_zip_maps(root: Path) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    info: Dict[str, Any] = {}
    info_path = next((path for path in sorted(root.rglob("*"), key=lambda p: (len(p.parts), str(p)))
                      if path.is_file() and path.name.lower() == "info.json"), None)
    if info_path is not None:
        try:
            loaded = json.loads(info_path.read_text(encoding="utf-8"))
            info = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError) as exc:
            raise BodyModelError(f"info.json in the ZIP cannot be read: {exc}") from exc
    maps: Dict[str, Path] = {}
    for role, aliases in ZIP_MAP_ALIASES.items():
        for text in _declared_candidates(info, aliases):
            found = _resolve_in_tree(root, text)
            if found is not None and found not in maps.values():
                maps[role] = found
                break
        else:
            # The optional off-resonance map is only taken by an exact name: "dw" inside other names is common.
            found = _scan_for_role(root, aliases, set(maps.values()), allow_partial=role != "delta_w")
            if found is not None:
                maps[role] = found
    return maps, info


def _zip_name(upload_name: str) -> str:
    stem = re.split(r"[\\/]+", upload_name)[-1]
    stem = re.sub(r"\.zip$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:64].strip("-._")
    return stem or "body-model"


def add_zip(root, upload: Any, name: Optional[str] = None, *, description: str = "") -> Dict[str, Any]:
    """Add the body model held by a ZIP file (CAMRIE-app's format) and return its entry.

    The ZIP holds rho (PD), T1 and T2 maps and optionally an off-resonance map, anywhere in its folders: they are
    found from an ``info.json`` or by name (``rho``/``PD``, ``T1``, ``T2``, ``dw``, any letter case; NIfTI, MHA, MHD or
    NRRD) and stored as ``rho.nii.gz`` ... in ``<name>/``. ``upload`` has ``filename`` and ``save(path)``, or is a path.
    The default name is the ZIP's file name. An existing name is never overwritten and a failure leaves nothing behind.
    """
    import SimpleITK as sitk

    filename = getattr(upload, "filename", None) or str(upload)
    name = name or _zip_name(filename)
    _require_name(name)
    root = Path(root)
    target = root / name
    if target.exists():
        raise BodyModelExists(f"a body model named {name!r} already exists")
    root.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".unzipping-", dir=root))
    result = scratch / "result"
    try:
        archive_path = scratch / "upload.zip"
        if hasattr(upload, "save"):
            upload.save(str(archive_path))
        else:
            shutil.copyfile(local_path(upload), archive_path)
        extracted = scratch / "extracted"
        extracted.mkdir()
        _extract_zip(archive_path, extracted)
        maps, info = _find_zip_maps(extracted)
        missing = [role for role in REQUIRED_MAPS if role not in maps]
        if missing:
            files = sorted(str(path.relative_to(extracted)) for path in extracted.rglob("*")
                           if path.is_file() and _image_stem(path.name) is not None)
            raise BodyModelError(
                f"could not find the {', '.join(missing)} map(s) in the ZIP; name them rho (or PD), T1, T2 "
                f"(and optionally dw) or describe them in an info.json. Image files found: "
                f"{', '.join(files) if files else 'none'}")
        result.mkdir()
        for role, source in maps.items():
            suffix = nifti_suffix(source.name)
            if suffix is not None:
                shutil.copyfile(source, result / f"{role}{suffix}")
            else:                                          # MHA / MHD / NRRD: store as NIfTI
                try:
                    sitk.WriteImage(sitk.ReadImage(str(source)), str(result / f"{role}.nii.gz"))
                except Exception as exc:  # noqa: BLE001 - SimpleITK raises RuntimeError with the reason
                    raise BodyModelError(f"{role}: cannot convert {source.name}: {str(exc).strip().splitlines()[0]}") from exc
        for role in maps:
            stored = next(path for path in result.iterdir() if path.name.startswith(f"{role}."))
            try:
                _header(stored)
            except BodyModelError as exc:
                raise BodyModelError(f"{role}: {exc}") from exc
        units = info.get("units") if isinstance(info.get("units"), Mapping) else None
        source_name = re.split(r"[\\/]+", filename)[-1]
        manifest: Dict[str, Any] = {"units": _units(units, maps, "info.json units"),
                                    "description": description or str(info.get("description") or "")
                                    or f"Imported from {source_name}"}
        (result / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(result, target)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return read_entry(target)
