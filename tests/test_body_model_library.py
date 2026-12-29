import json
import os
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools import body_model_library as library


def write_map(path, fill=1.0, shape=(8, 10, 12), spacing=(2.0, 2.0, 2.0)):
    """A small NIfTI with a positive block in the middle (shape is (nz, ny, nx))."""
    array = np.zeros(shape, dtype=np.float32)
    array[2:-2, 2:-2, 2:-2] = fill
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    sitk.WriteImage(image, str(path))
    return path


def write_model(directory, suffix=".nii.gz", delta_w=False):
    directory.mkdir(parents=True)
    for name, fill in (("rho", 80.0), ("t1", 900.0), ("t2", 90.0)):
        write_map(directory / f"{name}{suffix}", fill)
    if delta_w:
        write_map(directory / f"delta_w{suffix}", 5.0)
    return directory


class Upload:
    """The part of a werkzeug FileStorage that add_entry uses."""

    def __init__(self, filename, source):
        self.filename, self.source = filename, source

    def save(self, destination):
        Path(destination).write_bytes(Path(self.source).read_bytes())


def make_zip(path, members):
    """A ZIP whose members are ``arcname -> bytes | Path``."""
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        for arcname, content in members.items():
            archive.writestr(arcname, Path(content).read_bytes() if isinstance(content, Path) else content)
    return path


@pytest.fixture
def maps_dir(tmp_path):
    folder = tmp_path / "maps"
    folder.mkdir()
    for name, fill in (("rho", 80.0), ("t1", 900.0), ("t2", 90.0), ("dw", 5.0)):
        write_map(folder / f"{name}.nii.gz", fill)
    return folder


def test_a_camrie_app_zip_is_unzipped_into_a_library_model(tmp_path, maps_dir):
    archive = make_zip(tmp_path / "Hugo head 2mm.zip", {
        "bodymodel/PD.nii.gz": maps_dir / "rho.nii.gz", "bodymodel/T1.nii.gz": maps_dir / "t1.nii.gz",
        "bodymodel/T2.nii.gz": maps_dir / "t2.nii.gz", "bodymodel/dw.nii.gz": maps_dir / "dw.nii.gz",
        "__MACOSX/bodymodel/._PD.nii.gz": b"junk", "bodymodel/.DS_Store": b"junk"})

    entry = library.add_zip(tmp_path / "library", Upload("Hugo head 2mm.zip", archive))

    assert entry["name"] == "Hugo-head-2mm" and set(entry["maps"]) == {"rho", "t1", "t2", "delta_w"}
    folder = tmp_path / "library" / "Hugo-head-2mm"
    assert sorted(path.name for path in folder.iterdir()) == [
        "body_model.json", "delta_w.nii.gz", "rho.nii.gz", "t1.nii.gz", "t2.nii.gz"]
    assert entry["grid"]["size"] == [12, 10, 8] and "Imported from Hugo head 2mm.zip" in entry["description"]
    assert [path.name for path in (tmp_path / "library").iterdir()] == ["Hugo-head-2mm"]      # no scratch left


def test_the_zip_maps_are_found_by_an_info_json_when_names_do_not_say(tmp_path, maps_dir):
    info = {"description": "Phantom from the app", "units": {"t1": "s"}, "maps": [
        {"role": "T1", "file": "volumes/a.nii.gz"}, {"role": "T2", "file": "volumes/b.nii.gz"},
        {"role": "rho", "file": "volumes/c.nii.gz"}]}
    archive = make_zip(tmp_path / "x.zip", {
        "info.json": json.dumps(info), "volumes/a.nii.gz": maps_dir / "t1.nii.gz",
        "volumes/b.nii.gz": maps_dir / "t2.nii.gz", "volumes/c.nii.gz": maps_dir / "rho.nii.gz"})

    entry = library.add_zip(tmp_path / "library", archive, "from-info")

    assert entry["description"] == "Phantom from the app"
    assert entry["units"] == {"rho": "percent", "t1": "s", "t2": "ms"}
    assert Path(entry["maps"]["t1"]).read_bytes() == (maps_dir / "t1.nii.gz").read_bytes()


def test_a_zip_can_hold_mha_maps_and_loose_names_are_matched_exactly_first(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    write_map(folder / "T1_map.mha", 900.0)
    write_map(folder / "T1.nii.gz", 1000.0)                  # the exact name wins over the partial one
    write_map(folder / "t2.nii", 90.0)
    write_map(folder / "Density.nii.gz", 80.0)
    write_map(folder / "shadow.nii.gz", 1.0)                  # "dw" inside another name is not an off-resonance map
    archive = make_zip(tmp_path / "m.zip", {f"m/{p.name}": p for p in folder.iterdir()})

    entry = library.add_zip(tmp_path / "library", archive)

    assert set(entry["maps"]) == {"rho", "t1", "t2"}
    assert Path(entry["maps"]["t1"]).read_bytes() == (folder / "T1.nii.gz").read_bytes()
    assert Path(entry["maps"]["t2"]).name == "t2.nii"


def test_a_zip_that_converts_an_mha_map_stores_it_as_nifti(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    write_map(folder / "rho.mha", 80.0)
    write_map(folder / "t1.nii.gz", 900.0)
    write_map(folder / "t2.nii.gz", 90.0)
    archive = make_zip(tmp_path / "m.zip", {f"{p.name}": p for p in folder.iterdir()})

    entry = library.add_zip(tmp_path / "library", archive, "converted")

    assert Path(entry["maps"]["rho"]).name == "rho.nii.gz" and entry["grid"]["size"] == [12, 10, 8]


def test_bad_zips_are_refused_with_a_reason_and_leave_nothing(tmp_path, maps_dir):
    root = tmp_path / "library"
    not_a_zip = tmp_path / "plain.zip"
    not_a_zip.write_text("not a zip")
    slip = make_zip(tmp_path / "slip.zip", {"../../evil.nii.gz": maps_dir / "rho.nii.gz"})
    missing = make_zip(tmp_path / "missing.zip", {"PD.nii.gz": maps_dir / "rho.nii.gz", "T1.nii.gz": maps_dir / "t1.nii.gz"})
    unreadable = make_zip(tmp_path / "unreadable.zip", {"PD.nii.gz": b"x", "T1.nii.gz": b"x", "T2.nii.gz": b"x"})

    with pytest.raises(library.BodyModelError, match="not a readable ZIP"):
        library.add_zip(root, not_a_zip)
    with pytest.raises(library.BodyModelError, match="unsafe path"):
        library.add_zip(root, slip)
    with pytest.raises(library.BodyModelError, match=r"could not find the t2 map\(s\).*PD.nii.gz, T1.nii.gz"):
        library.add_zip(root, missing)
    with pytest.raises(library.BodyModelError, match="cannot read"):
        library.add_zip(root, unreadable)

    assert list(root.iterdir()) == [] and not (tmp_path.parent / "evil.nii.gz").exists()


def test_a_zip_never_overwrites_an_existing_model(tmp_path, maps_dir):
    archive = make_zip(tmp_path / "head.zip", {"PD.nii.gz": maps_dir / "rho.nii.gz", "T1.nii.gz": maps_dir / "t1.nii.gz",
                                               "T2.nii.gz": maps_dir / "t2.nii.gz"})
    library.add_zip(tmp_path / "library", archive)

    with pytest.raises(library.BodyModelExists):
        library.add_zip(tmp_path / "library", archive)
    with pytest.raises(library.BodyModelError, match="name must be"):
        library.add_zip(tmp_path / "library", archive, "../escape")


def test_listing_reads_maps_units_grid_and_phantom_description(tmp_path):
    write_model(tmp_path / "plain", suffix=".nii")
    write_model(tmp_path / "with-offresonance", delta_w=True)
    library.create_phantom(tmp_path, "phantom-a", size=(32, 32, 32), spacing_mm=(2, 2, 2), phantom_type="two_layer")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "loose-file.txt").write_text("not a folder")

    entries, skipped = library.list_entries(tmp_path)

    assert [entry["name"] for entry in entries] == ["phantom-a", "plain", "with-offresonance"]
    assert skipped == []
    plain = entries[1]
    assert set(plain["maps"]) == {"rho", "t1", "t2"} and plain["maps"]["rho"].endswith("rho.nii")
    assert plain["units"] == {"rho": "percent", "t1": "ms", "t2": "ms"} and plain["origin"] == "library"
    assert plain["grid"] == {"size": [12, 10, 8], "spacing_mm": [2.0, 2.0, 2.0], "fov_mm": [24.0, 20.0, 16.0]}
    assert set(entries[2]["maps"]) == {"rho", "t1", "t2", "delta_w"}
    assert entries[2]["units"]["delta_w"] == "rad/s"
    assert entries[0]["origin"] == "phantom" and "two-layer virtual phantom" in entries[0]["description"]


def test_folders_that_cannot_be_used_are_skipped_with_the_reason(tmp_path):
    incomplete = write_model(tmp_path / "no-t2")
    (incomplete / "t2.nii.gz").unlink()
    broken = write_model(tmp_path / "broken")
    (broken / "rho.nii.gz").write_bytes(b"not a nifti")
    bad_units = write_model(tmp_path / "bad-units")
    (bad_units / library.MANIFEST).write_text(json.dumps({"units": {"rho": "furlongs"}}))
    write_model(tmp_path / "good")

    entries, skipped = library.list_entries(tmp_path)

    assert [entry["name"] for entry in entries] == ["good"]
    reasons = {item["name"]: item["reason"] for item in skipped}
    assert "missing t2" in reasons["no-t2"]
    assert "cannot read rho.nii.gz" in reasons["broken"]
    assert "unsupported rho unit 'furlongs'" in reasons["bad-units"]


def test_manifest_references_maps_elsewhere_and_overrides_units(tmp_path):
    elsewhere = write_model(tmp_path / "elsewhere")
    model = tmp_path / "library" / "referenced"
    model.mkdir(parents=True)
    (model / library.MANIFEST).write_text(json.dumps({
        "description": "kept elsewhere", "units": {"rho": "fraction", "t2": "s"},
        "maps": {"rho": str(elsewhere / "rho.nii.gz"), "t1": "../../elsewhere/t1.nii.gz",
                 "t2": str(elsewhere / "t2.nii.gz")}}))

    entry = library.read_entry(model)

    assert entry["origin"] == "referenced" and entry["description"] == "kept elsewhere"
    assert entry["units"] == {"rho": "fraction", "t1": "ms", "t2": "s"}
    assert all(Path(path).parent == (tmp_path / "elsewhere").resolve() for path in entry["maps"].values())


def test_add_by_path_references_the_files_without_copying(tmp_path):
    source = write_model(tmp_path / "source")
    root = tmp_path / "library"

    entry = library.add_entry(root, "mine", paths={n: str(source / f"{n}.nii.gz") for n in ("rho", "t1", "t2")},
                              units={"rho": "fraction"}, description="my model")

    assert entry["origin"] == "referenced" and entry["units"]["rho"] == "fraction"
    assert entry["maps"]["rho"] == str((source / "rho.nii.gz").resolve())
    assert sorted(path.name for path in (root / "mine").iterdir()) == [library.MANIFEST]
    assert not [path for path in root.iterdir() if path.name.startswith(".")]


def test_add_by_path_can_copy_and_resolves_relative_paths_against_the_base(tmp_path):
    source = write_model(tmp_path / "source", suffix=".nii")
    root = tmp_path / "library"

    entry = library.add_entry(root, "copied", paths={n: f"{n}.nii" for n in ("rho", "t1", "t2")}, copy=True,
                              base_directory=str(source))

    assert entry["origin"] == "library"
    assert sorted(path.name for path in (root / "copied").iterdir()) == ["body_model.json", "rho.nii", "t1.nii", "t2.nii"]
    assert Path(entry["maps"]["t1"]).parent == (root / "copied").resolve()


def test_add_by_upload_stores_canonical_names_and_mixes_with_paths(tmp_path):
    source = write_model(tmp_path / "source")
    plain = write_map(tmp_path / "source" / "scan-t1.nii", 900.0)             # an uncompressed upload named .NII
    root = tmp_path / "library"
    uploads = {"rho": Upload("my scan rho.nii.gz", source / "rho.nii.gz"), "t1": Upload("T1.NII", plain)}

    entry = library.add_entry(root, "uploaded", uploads=uploads, paths={"t2": str(source / "t2.nii.gz")})

    names = sorted(path.name for path in (root / "uploaded").iterdir())
    assert names == ["body_model.json", "rho.nii.gz", "t1.nii"]
    assert entry["origin"] == "referenced" and entry["maps"]["t2"] == str((source / "t2.nii.gz").resolve())
    assert Path(entry["maps"]["rho"]).parent == (root / "uploaded").resolve()


@pytest.mark.parametrize("name", ["", "../escape", "has space", "a/b", ".hidden", "x" * 65, None])
def test_invalid_names_are_rejected(tmp_path, name):
    source = write_model(tmp_path / "source")
    with pytest.raises(library.BodyModelError, match="name must be"):
        library.add_entry(tmp_path / "library", name, paths={n: str(source / f"{n}.nii.gz") for n in ("rho", "t1", "t2")})
    assert not (tmp_path / "escape").exists()


def test_add_failures_leave_nothing_behind_and_never_overwrite(tmp_path):
    source = write_model(tmp_path / "source")
    paths = {n: str(source / f"{n}.nii.gz") for n in ("rho", "t1", "t2")}
    root = tmp_path / "library"
    library.add_entry(root, "taken", paths=paths)
    before = (root / "taken" / library.MANIFEST).read_text()

    with pytest.raises(library.BodyModelExists):
        library.add_entry(root, "taken", paths=paths)
    assert (root / "taken" / library.MANIFEST).read_text() == before

    garbage = tmp_path / "garbage.nii"
    garbage.write_bytes(b"not a nifti")
    for bad, message in (({**paths, "t2": str(garbage)}, "t2: cannot read garbage.nii"),
                         ({"rho": paths["rho"], "t1": paths["t1"]}, "missing t2"),
                         ({**paths, "t2": str(source / "nowhere.nii")}, "t2: file not found")):
        with pytest.raises(library.BodyModelError, match=message):
            library.add_entry(root, "new", paths=bad)
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(library.BodyModelError, match="not a .nii or .nii.gz"):
        library.add_entry(root, "new", paths={**paths, "t2": str(tmp_path / "notes.txt")})
    with pytest.raises(library.BodyModelError, match="unsupported t1 unit"):
        library.add_entry(root, "new", paths=paths, units={"t1": "years"})
    assert sorted(path.name for path in root.iterdir()) == ["taken"]


def test_create_phantom_writes_a_readable_entry_and_cleans_up_on_failure(tmp_path):
    entry = library.create_phantom(tmp_path, "layers", phantom_type="two_layer", size=(16, 16, 16),
                                   spacing_mm=(2, 2, 2), inner_radius_mm=6, outer_radius_mm=12)
    assert entry["origin"] == "phantom" and entry["grid"]["size"] == [16, 16, 16]
    assert entry["units"] == {"rho": "percent", "t1": "ms", "t2": "ms"}

    with pytest.raises(library.BodyModelError, match="radii must satisfy"):
        library.create_phantom(tmp_path, "too-big", phantom_type="two_layer", size=(16, 16, 16),
                               spacing_mm=(2, 2, 2), outer_radius_mm=500)
    with pytest.raises(library.BodyModelExists):
        library.create_phantom(tmp_path, "layers", size=(16, 16, 16))
    with pytest.raises(library.BodyModelError, match="unknown phantom parameter"):
        library.create_phantom(tmp_path, "other", bogus=1)
    with pytest.raises(library.BodyModelError, match="size must contain three integers"):
        library.create_phantom(tmp_path, "bad-size", size=(16, 16))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["layers"]


def test_get_entry_only_finds_visible_folders_of_the_library(tmp_path):
    write_model(tmp_path / "library" / "inside")
    write_model(tmp_path / "outside")
    root = tmp_path / "library"

    assert library.get_entry(root, "inside")["name"] == "inside"
    for name in ("../outside", "missing", "", "..", ".", "a\\b"):
        with pytest.raises(library.BodyModelNotFound):
            library.get_entry(root, name)


def test_preview_is_a_cached_png_with_a_row_per_map(tmp_path):
    entry = library.read_entry(write_model(tmp_path / "with-dw", delta_w=True))

    first = library.preview_png(entry)

    assert first.startswith(b"\x89PNG\r\n\x1a\n")
    assert library.preview_png(entry) is first
    height = int.from_bytes(first[20:24], "big")
    three_rows = library.preview_png(library.read_entry(write_model(tmp_path / "plain")))
    assert height > int.from_bytes(three_rows[20:24], "big")


def test_the_version_changes_when_a_map_changes(tmp_path):
    directory = write_model(tmp_path / "model")
    before = library.read_entry(directory)["version"]

    write_map(directory / "rho.nii.gz", fill=50.0)
    stat = (directory / "rho.nii.gz").stat()
    os.utime(directory / "rho.nii.gz", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))   # a later edit, whatever the clock tick

    assert library.read_entry(directory)["version"] != before


# ── the same folder lists the same way on Windows, Linux and macOS ─────────────────────────────────

def test_map_names_are_matched_whatever_their_case(tmp_path):
    directory = write_model(tmp_path / "mixed-case")
    (directory / "rho.nii.gz").rename(directory / "Rho.NII.GZ")
    (directory / "t1.nii.gz").rename(directory / "T1.nii.gz")
    (directory / "t2.nii.gz").rename(directory / "T2.NII.GZ")

    entry = library.read_entry(directory)

    assert sorted(Path(path).name for path in entry["maps"].values()) == ["Rho.NII.GZ", "T1.nii.gz", "T2.NII.GZ"]


def test_a_windows_drive_path_maps_to_its_wsl_mount_when_there_is_one(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("the drive-path mapping only applies to a non-Windows server")
    (tmp_path / "mnt" / "c").mkdir(parents=True)
    monkeypatch.setattr(library, "WSL_MOUNT_ROOT", tmp_path / "mnt")

    assert library.local_path(r"C:\Users\me\bodymodels") == tmp_path / "mnt" / "c" / "Users" / "me" / "bodymodels"
    assert library.local_path("c:/data//x/") == tmp_path / "mnt" / "c" / "data" / "x"
    assert library.local_path("D:\\data") == Path("D:\\data")                 # no such mount: left alone
    assert library.local_path("/srv/models") == Path("/srv/models")
    assert library.local_path("  relative/dir ") == Path("relative/dir")


def test_the_home_folder_is_expanded_on_every_os(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert library.local_path("~/models") == tmp_path / "models"


def test_a_manifest_written_on_windows_resolves_on_any_os(tmp_path):
    elsewhere = write_model(tmp_path / "data" / "elsewhere")
    model = tmp_path / "library" / "referenced"
    model.mkdir(parents=True)
    (model / library.MANIFEST).write_text(json.dumps({"maps": {
        "rho": r"..\..\data\elsewhere\rho.nii.gz", "t1": "../../data/elsewhere/t1.nii.gz",
        "t2": r".\..\..\data\elsewhere\t2.nii.gz"}}))

    entry = library.read_entry(model)

    assert all(Path(path).parent == elsewhere.resolve() for path in entry["maps"].values())


# ── phantoms: automatic names and a preview that keeps nothing ─────────────────────────────────────

def test_a_phantom_without_a_name_gets_a_free_descriptive_one(tmp_path):
    parameters = dict(phantom_type="two_layer", size=(32, 32, 32), spacing_mm=(2, 2, 2))

    first = library.create_phantom(tmp_path, **parameters)
    second = library.create_phantom(tmp_path, None, **parameters)

    assert first["name"] == "two-layer-32x32x32-2mm" and second["name"] == "two-layer-32x32x32-2mm-2"
    assert library.suggest_phantom_name(tmp_path, {}) == "asymmetric-32x32x32-2mm"
    assert library.suggest_phantom_name(tmp_path, {"size": "garbage"}) == "asymmetric-32x32x32-2mm"


def test_a_phantom_preview_is_a_png_and_keeps_no_files_or_cache_entries(tmp_path):
    before = len(library._preview_cache)

    png = library.preview_phantom(phantom_type="two_layer", size=(32, 32, 32), spacing_mm=(2, 2, 2))

    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(library._preview_cache) == before
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(library.BodyModelError, match="radii must satisfy"):
        library.preview_phantom(phantom_type="two_layer", size=(16, 16, 16), outer_radius_mm=500)
    with pytest.raises(library.BodyModelError, match="unknown phantom parameter"):
        library.preview_phantom(bogus=1)
