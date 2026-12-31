from io import BytesIO
import json
from pathlib import Path
import shutil

import pytest

pytest.importorskip("flask")

from camrie_tools import playground_server
from camrie_tools.playground_server import create_app
from test_slice_layout import spin_echo_mtrk


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """No test reads or writes the real ``~/.camrie`` settings or inherits the library environment variable."""
    monkeypatch.setattr(playground_server, "default_settings_file", lambda: tmp_path / "home" / "settings.json")
    monkeypatch.delenv(playground_server.BODY_MODEL_DIR_ENV, raising=False)


@pytest.fixture
def sequence_library(tmp_path):
    directory = tmp_path / "playground_sequences"
    directory.mkdir()
    return directory


def test_sequence_library_lists_top_level_sequence_files(sequence_library, tmp_path):
    (sequence_library / "zeta.seq").write_text("sequence")
    (sequence_library / "alpha.SEQ").write_text("sequence")
    (sequence_library / "middle.mtrk").write_text("sequence")
    (sequence_library / "ignored.txt").write_text("not a sequence")
    nested = sequence_library / "nested"
    nested.mkdir()
    (nested / "nested.seq").write_text("sequence")

    app = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library)
    response = app.test_client().get("/api/sequences")

    assert response.status_code == 200
    sequences = response.get_json()["sequences"]
    assert [item["name"] for item in sequences] == ["alpha.SEQ", "middle.mtrk", "zeta.seq"]
    assert all(Path(item["path"]).is_absolute() for item in sequences)


def test_every_page_route_serves_the_configurator_page(sequence_library, tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<!doctype html><html><body>Batch experiments</body></html>", encoding="utf-8")
    client = create_app(page=page, sequence_dir=sequence_library).test_client()

    for route in ("/", "/experiments", "/library", "/reconstruct"):
        response = client.get(route)
        assert response.status_code == 200
        assert response.mimetype == "text/html"
        assert response.get_data(as_text=True) == page.read_text(encoding="utf-8")


def test_a_yaml_configuration_is_read_into_a_mapping_for_the_page(sequence_library, tmp_path):
    client = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library).test_client()
    text = ("body_model: {rho: /d/rho.nii.gz, units: {rho: percent}}\n"
            "isochromats:\n  methods: [regular]\n  parameters: {spacing_mm: [2.0, 2.0, 5.0]}\n"
            "execution: {device: cpu, n_threads: null, cpu_percent: 100.0}\n")

    ok = client.post("/api/parse-config", json={"text": text})
    bad_yaml = client.post("/api/parse-config", json={"text": "a: [unclosed"})
    not_mapping = client.post("/api/parse-config", json={"text": "- just\n- a list"})
    wrong_body = client.post("/api/parse-config", json={"nope": 1})

    assert ok.status_code == 200
    config = ok.get_json()["config"]
    assert config["isochromats"]["parameters"]["spacing_mm"] == [2.0, 2.0, 5.0]
    assert config["execution"]["n_threads"] is None
    assert bad_yaml.status_code == 422 and "YAML" in bad_yaml.get_json()["error"]
    assert not_mapping.status_code == 422 and wrong_body.status_code == 400


PULSEQ_TEXT = b"# Pulseq sequence file\n[VERSION]\nmajor 1\n\n[BLOCKS]\n1 0 0 0 0 0 0\n"


def upload_sequence(client, content=PULSEQ_TEXT, filename="mine.seq", **form):
    return client.post("/api/sequences", data={"file": (BytesIO(content), filename), **form},
                       content_type="multipart/form-data")


def test_a_sequence_can_be_added_to_the_library_but_never_overwritten(sequence_library, tmp_path):
    client = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library).test_client()

    added = upload_sequence(client, filename="some/folder/mine.seq")
    renamed = upload_sequence(client, filename="other.seq", name="my sequence (v2)")
    again = upload_sequence(client)

    assert added.status_code == 201 and added.get_json()["name"] == "mine.seq"
    assert renamed.status_code == 201 and renamed.get_json()["name"] == "my sequence (v2).seq"
    assert again.status_code == 409 and "already exists" in again.get_json()["error"]
    assert (sequence_library / "mine.seq").read_bytes() == PULSEQ_TEXT
    names = [item["name"] for item in client.get("/api/sequences").get_json()["sequences"]]
    assert names == ["mine.seq", "my sequence (v2).seq"]


def test_mtrk_sequences_are_listed_added_and_plotted(sequence_library, tmp_path):
    client = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library).test_client()
    content = json.dumps(spin_echo_mtrk("ctr(1)")).encode()

    added = upload_sequence(client, content=content, filename="se.mtrk", name="mine")
    broken = upload_sequence(client, content=PULSEQ_TEXT, filename="other.mtrk")
    plot = client.get("/api/sequence-plot", query_string={"source": "library", "name": "mine.mtrk"})

    assert added.status_code == 201 and added.get_json()["name"] == "mine.mtrk"
    assert broken.status_code == 422 and "MTRK" in broken.get_json()["error"]
    assert [item["name"] for item in client.get("/api/sequences").get_json()["sequences"]] == ["mine.mtrk"]
    assert plot.status_code == 200 and plot.data.startswith(b"\x89PNG")


def test_bad_sequence_uploads_are_refused_and_leave_nothing(sequence_library, tmp_path):
    client = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library).test_client()

    not_pulseq = upload_sequence(client, content=b"just some text")
    bad_name = upload_sequence(client, name="../escape")
    hidden = upload_sequence(client, name=".hidden")
    nothing = client.post("/api/sequences", data={}, content_type="multipart/form-data")

    assert not_pulseq.status_code == 422 and "Pulseq" in not_pulseq.get_json()["error"]
    assert bad_name.status_code == 422 and hidden.status_code == 422
    assert nothing.status_code == 400
    assert list(sequence_library.iterdir()) == []


def test_sequence_plot_returns_png_for_library_sequence(sequence_library, tmp_path):
    repository_root = Path(__file__).resolve().parents[1]
    source = repository_root / "src" / "camrie_tools" / "sequences" / "PD-Weighted_Spin_Echo.seq"
    shutil.copyfile(source, sequence_library / source.name)
    app = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library)

    response = app.test_client().get(
        "/api/sequence-plot", query_string={"source": "library", "name": source.name}
    )

    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.data.startswith(b"\x89PNG\r\n\x1a\n")


def test_sequence_plot_rejects_paths_outside_library(sequence_library, tmp_path):
    app = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library)

    response = app.test_client().get(
        "/api/sequence-plot", query_string={"source": "library", "name": "../outside.seq"}
    )

    assert response.status_code == 404
    assert "error" in response.get_json()


# ── body-model library ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def body_client(sequence_library, tmp_path):
    root = tmp_path / "playground_bodymodels"
    app = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library, body_model_dir=root)
    return app.test_client(), root


def make_maps(directory, suffix=".nii.gz"):
    import numpy as np
    import SimpleITK as sitk

    directory.mkdir(parents=True, exist_ok=True)
    for name, fill in (("rho", 80.0), ("t1", 900.0), ("t2", 90.0)):
        array = np.zeros((8, 10, 12), dtype=np.float32)
        array[2:-2, 2:-2, 2:-2] = fill
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((2.0, 2.0, 2.0))
        sitk.WriteImage(image, str(directory / f"{name}{suffix}"))
    return directory


def test_body_model_directory_is_created_and_an_empty_library_lists_nothing(body_client):
    client, root = body_client

    payload = client.get("/api/body-models").get_json()

    assert root.is_dir()
    assert payload == {"directory": str(root.resolve()), "default_directory": str((root.parent / "playground_bodymodels").resolve()),
                       "source": "option", "body_models": [], "skipped": []}


def test_body_models_are_listed_with_absolute_paths_units_and_skipped_folders(body_client):
    client, root = body_client
    make_maps(root / "head")
    make_maps(root / "no-t2")
    (root / "no-t2" / "t2.nii.gz").unlink()

    payload = client.get("/api/body-models").get_json()

    assert [item["name"] for item in payload["body_models"]] == ["head"]
    head = payload["body_models"][0]
    assert all(Path(path).is_absolute() for path in head["maps"].values())
    assert head["units"] == {"rho": "percent", "t1": "ms", "t2": "ms"} and head["grid"]["size"] == [12, 10, 8]
    assert payload["skipped"] == [{"name": "no-t2", "reason": payload["skipped"][0]["reason"]}]
    assert "missing t2" in payload["skipped"][0]["reason"]


def test_body_model_preview_is_a_png_and_rejects_names_outside_the_library(body_client):
    client, root = body_client
    make_maps(root / "head")
    make_maps(root.parent / "outside")

    ok = client.get("/api/body-model-preview", query_string={"name": "head"})
    assert ok.status_code == 200 and ok.mimetype == "image/png" and ok.data.startswith(b"\x89PNG\r\n\x1a\n")
    for name in ("../outside", "missing", ""):
        response = client.get("/api/body-model-preview", query_string={"name": name})
        assert response.status_code == 404 and "error" in response.get_json()


def test_adding_by_upload_and_by_path_appears_in_the_list(body_client, tmp_path):
    client, root = body_client
    source = make_maps(tmp_path / "source")

    uploaded = client.post("/api/body-models", data={
        "name": "uploaded", "units": json.dumps({"rho": "fraction"}), "description": "from the browser",
        **{f"file_{name}": (BytesIO((source / f"{name}.nii.gz").read_bytes()), f"{name}.nii.gz")
           for name in ("rho", "t1", "t2")}}, content_type="multipart/form-data")
    referenced = client.post("/api/body-models", data={
        "name": "by-path", "copy": "false", "base_directory": str(source),
        **{f"path_{name}": f"{name}.nii.gz" for name in ("rho", "t1", "t2")}})

    assert uploaded.status_code == 201 and referenced.status_code == 201
    assert uploaded.get_json()["units"]["rho"] == "fraction"
    assert referenced.get_json()["origin"] == "referenced"
    names = [item["name"] for item in client.get("/api/body-models").get_json()["body_models"]]
    assert names == ["by-path", "uploaded"]
    assert (root / "uploaded" / "rho.nii.gz").is_file()


def test_adding_reports_conflicts_and_bad_input_without_leaving_files(body_client, tmp_path):
    client, root = body_client
    source = make_maps(tmp_path / "source")
    paths = {f"path_{name}": str(source / f"{name}.nii.gz") for name in ("rho", "t1", "t2")}
    assert client.post("/api/body-models", data={"name": "taken", **paths}).status_code == 201

    duplicate = client.post("/api/body-models", data={"name": "taken", **paths})
    missing = client.post("/api/body-models", data={"name": "new", "path_rho": paths["path_rho"]})
    bad_name = client.post("/api/body-models", data={"name": "../escape", **paths})
    bad_units = client.post("/api/body-models", data={"name": "new", "units": "{not json", **paths})

    assert duplicate.status_code == 409 and "already exists" in duplicate.get_json()["error"]
    assert missing.status_code == 422 and "missing t1, t2" in missing.get_json()["error"]
    assert bad_name.status_code == 422 and "name must be" in bad_name.get_json()["error"]
    assert bad_units.status_code == 400
    assert sorted(path.name for path in root.iterdir()) == ["taken"]


def test_a_phantom_can_be_created_in_the_library(body_client):
    client, root = body_client

    created = client.post("/api/body-models/phantom", json={
        "name": "layers", "phantom_type": "two_layer", "size": [16, 16, 16], "spacing_mm": [2, 2, 2],
        "inner_radius_mm": 6, "outer_radius_mm": 12})
    duplicate = client.post("/api/body-models/phantom", json={"name": "layers", "size": [16, 16, 16]})
    invalid = client.post("/api/body-models/phantom", json={
        "name": "too-big", "phantom_type": "two_layer", "size": [16, 16, 16], "outer_radius_mm": 500})
    not_json = client.post("/api/body-models/phantom", data="nope", content_type="text/plain")

    assert created.status_code == 201 and created.get_json()["origin"] == "phantom"
    assert duplicate.status_code == 409
    assert invalid.status_code == 422 and "radii must satisfy" in invalid.get_json()["error"]
    assert not_json.status_code == 400
    assert sorted(path.name for path in root.iterdir()) == ["layers"]


def test_api_failures_are_json_not_html(sequence_library, tmp_path):
    app = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library)
    app.config["MAX_CONTENT_LENGTH"] = 1024
    client = app.test_client()

    missing = client.post("/api/nothing-here")
    wrong_method = client.get("/api/body-models/zip")
    too_large = client.post("/api/body-models/zip", data={"file": (BytesIO(b"x" * 4096), "big.zip")},
                            content_type="multipart/form-data")

    assert missing.status_code == 404 and missing.is_json and "restart" in missing.get_json()["error"]
    assert wrong_method.status_code == 405 and wrong_method.is_json
    assert too_large.status_code == 413 and too_large.is_json and "larger" in too_large.get_json()["error"]
    assert client.get("/no-such-page").mimetype == "text/html"        # pages keep the normal not-found page


def test_a_body_model_zip_can_be_uploaded_into_the_library(body_client, tmp_path):
    import zipfile

    client, root = body_client
    source = make_maps(tmp_path / "source")
    archive = tmp_path / "Head Model.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for name, member in (("rho", "PD"), ("t1", "T1"), ("t2", "T2")):
            handle.write(source / f"{name}.nii.gz", f"bodymodel/{member}.nii.gz")

    def post(**form):
        return client.post("/api/body-models/zip", data={"file": (BytesIO(archive.read_bytes()), "Head Model.zip"), **form},
                           content_type="multipart/form-data")

    added = post()
    renamed = post(name="second")
    again = post()
    bad = client.post("/api/body-models/zip", data={"file": (BytesIO(b"nope"), "bad.zip")},
                      content_type="multipart/form-data")
    nothing = client.post("/api/body-models/zip", data={}, content_type="multipart/form-data")

    assert added.status_code == 201 and added.get_json()["name"] == "Head-Model"
    assert renamed.status_code == 201 and renamed.get_json()["name"] == "second"
    assert again.status_code == 409 and bad.status_code == 422 and "ZIP" in bad.get_json()["error"]
    assert nothing.status_code == 400
    assert sorted(path.name for path in root.iterdir()) == ["Head-Model", "second"]


def test_a_phantom_without_a_name_is_named_automatically(body_client):
    client, root = body_client
    parameters = {"phantom_type": "two_layer", "size": [16, 16, 16], "spacing_mm": [2, 2, 2],
                  "inner_radius_mm": 6, "outer_radius_mm": 12}

    first = client.post("/api/body-models/phantom", json=parameters)
    second = client.post("/api/body-models/phantom", json={**parameters, "name": ""})

    assert first.get_json()["name"] == "two-layer-16x16x16-2mm"
    assert second.get_json()["name"] == "two-layer-16x16x16-2mm-2"


def test_a_phantom_preview_returns_a_png_and_saves_nothing(body_client):
    client, root = body_client

    ok = client.post("/api/body-models/phantom-preview", json={
        "phantom_type": "two_layer", "size": [16, 16, 16], "spacing_mm": [2, 2, 2],
        "inner_radius_mm": 6, "outer_radius_mm": 12})
    bad = client.post("/api/body-models/phantom-preview", json={
        "phantom_type": "two_layer", "size": [16, 16, 16], "outer_radius_mm": 500})
    not_json = client.post("/api/body-models/phantom-preview", data="nope", content_type="text/plain")

    assert ok.status_code == 200 and ok.mimetype == "image/png" and ok.data.startswith(b"\x89PNG")
    assert bad.status_code == 422 and not_json.status_code == 400
    assert list(root.iterdir()) == []


# ── the library folder is guessed, and can be changed ──────────────────────────────────────────────

def test_the_library_folder_defaults_to_the_one_next_to_the_page(sequence_library, tmp_path):
    toolbox = tmp_path / "toolbox"
    toolbox.mkdir()

    payload = create_app(page=toolbox / "page.html", sequence_dir=sequence_library).test_client().get(
        "/api/body-models").get_json()

    assert payload["source"] == "default"
    assert payload["directory"] == payload["default_directory"] == str((toolbox / "playground_bodymodels").resolve())
    assert (toolbox / "playground_bodymodels").is_dir()


def test_the_library_folder_can_be_changed_remembered_and_reset(sequence_library, tmp_path):
    page = tmp_path / "page.html"
    elsewhere = make_maps(tmp_path / "elsewhere" / "head").parent
    client = create_app(page=page, sequence_dir=sequence_library).test_client()

    changed = client.post("/api/body-model-directory", json={"path": str(elsewhere)})
    listed = client.get("/api/body-models").get_json()

    assert changed.status_code == 200 and changed.get_json()["saved"] is True
    assert listed["source"] == "setting" and listed["directory"] == str(elsewhere.resolve())
    assert [item["name"] for item in listed["body_models"]] == ["head"]

    # a new server (a restart) starts from the remembered folder
    restarted = create_app(page=page, sequence_dir=sequence_library).test_client().get("/api/body-models").get_json()
    assert restarted["source"] == "setting" and restarted["directory"] == str(elsewhere.resolve())

    reset = client.post("/api/body-model-directory", json={"path": None}).get_json()
    assert reset["source"] == "default" and reset["directory"] == reset["default_directory"]
    again = create_app(page=page, sequence_dir=sequence_library).test_client().get("/api/body-models").get_json()
    assert again["source"] == "default"


def test_a_folder_that_does_not_exist_is_refused_and_the_library_is_unchanged(sequence_library, tmp_path):
    client = create_app(page=tmp_path / "page.html", sequence_dir=sequence_library).test_client()
    before = client.get("/api/body-models").get_json()["directory"]

    missing = client.post("/api/body-model-directory", json={"path": str(tmp_path / "nowhere")})
    not_json = client.post("/api/body-model-directory", data="x", content_type="text/plain")

    assert missing.status_code == 422 and "folder not found" in missing.get_json()["error"]
    assert not_json.status_code == 400
    assert client.get("/api/body-models").get_json()["directory"] == before


def test_the_option_and_the_environment_override_the_remembered_folder(sequence_library, tmp_path, monkeypatch):
    page = tmp_path / "page.html"
    remembered, from_env, from_option = (tmp_path / name for name in ("remembered", "from_env", "from_option"))
    for folder in (remembered, from_env, from_option):
        folder.mkdir()
    create_app(page=page, sequence_dir=sequence_library).test_client().post(
        "/api/body-model-directory", json={"path": str(remembered)})

    def listing(**options):
        return create_app(page=page, sequence_dir=sequence_library, **options).test_client().get(
            "/api/body-models").get_json()

    assert listing()["directory"] == str(remembered.resolve())
    monkeypatch.setenv(playground_server.BODY_MODEL_DIR_ENV, str(from_env))
    assert listing()["source"] == "environment" and listing()["directory"] == str(from_env.resolve())
    assert listing(body_model_dir=from_option)["source"] == "option"
    assert listing(body_model_dir=from_option)["directory"] == str(from_option.resolve())


def test_a_remembered_folder_that_has_disappeared_falls_back_to_the_default(sequence_library, tmp_path):
    page = tmp_path / "page.html"
    gone = tmp_path / "gone"
    gone.mkdir()
    create_app(page=page, sequence_dir=sequence_library).test_client().post(
        "/api/body-model-directory", json={"path": str(gone)})
    gone.rmdir()

    payload = create_app(page=page, sequence_dir=sequence_library).test_client().get("/api/body-models").get_json()

    assert payload["source"] == "default"
