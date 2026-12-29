"""Local Flask server for the CAMRIE-tools configurator (``camrie-playground``).

It serves the single-run and batch pages, lists the local Pulseq test sequences and prepared body models, plots
and previews the selected ones, adds new body models to the library, and exposes the authoritative sequence reader
(``read_sequence_params``). It runs no simulation.
"""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
from camrie_tools import body_model_library
from camrie_tools.body_model import MAP_NAMES
from camrie_tools.sequence import SequenceError, read_sequence_params, sequence_k_extent

PAGE_NAME = "camrie-playground.html"
SUFFIXES = {".seq", ".mtrk"}
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PLAYGROUND_SEQUENCE_DIR = REPOSITORY_ROOT / "playground_sequences"
BODY_MODEL_DIR_NAME = "playground_bodymodels"
BODY_MODEL_DIR_ENV = "CAMRIE_BODY_MODEL_DIR"
SEQUENCE_NAME = re.compile(r"^[A-Za-z0-9_()][A-Za-z0-9_.() -]*$")


def find_page() -> Path:
    candidates = [Path.cwd() / PAGE_NAME, Path(__file__).resolve().parents[2] / PAGE_NAME]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{PAGE_NAME} not found; run camrie-playground from the camrie-tools repository root")


def default_settings_file() -> Path:
    """Where the chosen library folder is remembered: ``~/.camrie/playground_settings.json`` on every OS."""
    return Path.home() / ".camrie" / "playground_settings.json"


def _read_settings(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_settings(path: Path, settings: dict) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return False
    return True


def create_app(page: Path = None, sequence_dir: Path = None, body_model_dir: Path = None,
               settings_file: Path = None):
    from flask import Flask, Response, jsonify, request

    page = Path(page) if page else find_page()
    sequence_dir = Path(sequence_dir) if sequence_dir else PLAYGROUND_SEQUENCE_DIR
    sequence_dir = sequence_dir.resolve()
    settings_file = Path(settings_file) if settings_file else default_settings_file()
    upload_dir = (Path.cwd() / ".camrie-playground" / "uploads").resolve()
    sequence_dir.mkdir(parents=True, exist_ok=True)

    # The body-model library folder: the folder next to the page (the toolbox) unless one is given as an option or
    # in the environment, or was chosen on the page earlier and remembered.
    default_body_model_dir = (page.parent / BODY_MODEL_DIR_NAME).resolve()
    chosen, source = default_body_model_dir, "default"
    if body_model_dir:
        chosen, source = body_model_library.local_path(body_model_dir), "option"
    elif os.environ.get(BODY_MODEL_DIR_ENV):
        chosen, source = body_model_library.local_path(os.environ[BODY_MODEL_DIR_ENV]), "environment"
    else:
        saved = _read_settings(settings_file).get("body_model_dir")
        if saved and body_model_library.local_path(saved).is_dir():
            chosen, source = body_model_library.local_path(saved), "setting"
    chosen = chosen.resolve()
    chosen.mkdir(parents=True, exist_ok=True)
    library = {"body_model_dir": chosen, "source": source}

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024
    app.config["PLAYGROUND_SEQUENCE_DIR"] = sequence_dir
    app.config["PLAYGROUND_BODY_MODEL_LIBRARY"] = library

    def body_model_dir_now() -> Path:
        return library["body_model_dir"]

    @app.errorhandler(Exception)
    def api_error(error):
        """Every failure of an /api route is a JSON message, never an HTML page."""
        from werkzeug.exceptions import HTTPException

        if not request.path.startswith("/api/"):
            if isinstance(error, HTTPException):
                return error
            raise error
        if isinstance(error, HTTPException):
            messages = {404: f"no such endpoint: {request.path} (restart camrie-playground if it was started before an update)",
                        405: f"{request.method} is not allowed for {request.path}",
                        413: "the upload is larger than the server accepts (512 MB)"}
            return jsonify({"error": messages.get(error.code, error.description)}), error.code
        return jsonify({"error": f"{type(error).__name__}: {error}"}), 500

    @app.get("/")
    @app.get("/experiments")
    @app.get("/library")
    @app.get("/reconstruct")
    def index():
        return Response(page.read_text(encoding="utf-8"), mimetype="text/html")

    @app.post("/api/sequences")
    def add_sequence():
        """Add an uploaded Pulseq ``.seq`` file to the sequence library. An existing name is never overwritten."""
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify({"error": "choose a .seq file to add"}), 400
        name = (request.form.get("name") or "").strip() or Path(upload.filename.replace("\\", "/")).name
        if not name.lower().endswith(".seq"):
            name += ".seq"
        if not SEQUENCE_NAME.match(name):
            return jsonify({"error": "the name may use letters, digits, spaces and . _ - ( ) and must not start with a dot"}), 422
        content = upload.read()
        if b"[BLOCKS]" not in content:
            return jsonify({"error": f"{name} does not look like a Pulseq file (no [BLOCKS] section)"}), 422
        target = sequence_dir / name
        try:
            with open(target, "xb") as handle:
                handle.write(content)
        except FileExistsError:
            return jsonify({"error": f"a sequence named {name} already exists in the library"}), 409
        except OSError as error:
            return jsonify({"error": f"cannot save {name}: {error}"}), 500
        return jsonify({"name": name, "path": str(target.resolve())}), 201

    @app.get("/api/sequences")
    def list_sequences():
        try:
            sequences = sorted(
                (path for path in sequence_dir.iterdir()
                 if path.is_file() and path.suffix.lower() == ".seq"
                 and path.resolve().parent == sequence_dir),
                key=lambda path: path.name.casefold(),
            )
        except OSError as error:
            return jsonify({"error": f"cannot read sequence directory {sequence_dir}: {error}"}), 500
        return jsonify({
            "sequences": [{"name": path.name, "path": str(path.resolve())} for path in sequences]
        })

    def plot_path(source, name):
        if source not in {"library", "upload"} or not name or Path(name).name != name:
            return None
        if "/" in name or "\\" in name or Path(name).suffix.lower() != ".seq":
            return None
        root = sequence_dir if source == "library" else upload_dir
        path = (root / name).resolve()
        if path.parent != root.resolve() or not path.is_file():
            return None
        return path

    @app.get("/api/sequence-plot")
    def sequence_plot():
        source = request.args.get("source", "library")
        name = request.args.get("name", "")
        path = plot_path(source, name)
        if path is None:
            return jsonify({"error": "choose an available .seq file from the sequence library or current upload"}), 404
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            from pypulseq import Sequence

            sequence = Sequence()
            sequence.read(str(path))
            plot = sequence.plot(plot_now=False, stacked=True, time_disp="ms")
            image = BytesIO()
            plot.fig1.savefig(image, format="png", dpi=120, bbox_inches="tight")
            plt.close(plot.fig1)
            if plot.fig2 is not None:
                plt.close(plot.fig2)
            image.seek(0)
        except (OSError, ValueError, RuntimeError, SequenceError) as error:
            return jsonify({"error": f"could not plot {name}: {error}"}), 422
        return Response(image.getvalue(), mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/parse-config")
    def parse_config():
        """Read a YAML (or JSON) configuration text into a mapping for the page to load."""
        import yaml

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return jsonify({"error": 'send a JSON object such as {"text": "<configuration>"}'}), 400
        try:
            config = yaml.safe_load(payload["text"])
        except yaml.YAMLError as error:
            return jsonify({"error": f"the configuration is not valid YAML: {error}"}), 422
        if not isinstance(config, dict):
            return jsonify({"error": "the configuration must be a mapping of sections"}), 422
        return jsonify({"config": json.loads(json.dumps(config, default=str))})

    @app.get("/api/health")
    def health():
        return jsonify({"server": "camrie-playground", "cwd": os.getcwd()})

    def library_listing():
        directory = body_model_dir_now()
        return {"directory": str(directory), "default_directory": str(default_body_model_dir),
                "source": library["source"]}

    @app.get("/api/body-models")
    def list_body_models():
        try:
            entries, skipped = body_model_library.list_entries(body_model_dir_now())
        except OSError as error:
            return jsonify({"error": f"cannot read body-model directory {body_model_dir_now()}: {error}",
                            **library_listing()}), 500
        return jsonify({**library_listing(), "body_models": entries, "skipped": skipped})

    @app.post("/api/body-model-directory")
    def choose_body_model_directory():
        """Use another folder as the body-model library (``{"path": ...}``), or the default one (``{"path": null}``)."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": 'send a JSON object such as {"path": "/data/bodymodels"}'}), 400
        raw = payload.get("path")
        settings = _read_settings(settings_file)
        if raw is None or not str(raw).strip():
            chosen_dir, chosen_source = default_body_model_dir, "default"
            settings.pop("body_model_dir", None)
            chosen_dir.mkdir(parents=True, exist_ok=True)
        else:
            path = body_model_library.local_path(raw)
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.is_dir():
                hint = (" A Windows drive path can only be used when its drive is mounted on the machine that runs "
                        "camrie-playground." if str(raw).strip()[1:3] in (":\\", ":/") and os.name != "nt" else "")
                return jsonify({"error": f"folder not found: {path}.{hint}"}), 422
            chosen_dir, chosen_source = path.resolve(), "setting"
            settings["body_model_dir"] = str(chosen_dir)
        saved = _write_settings(settings_file, settings)
        library["body_model_dir"], library["source"] = chosen_dir, chosen_source
        return jsonify({**library_listing(), "saved": saved})

    @app.get("/api/body-model-preview")
    def body_model_preview():
        name = request.args.get("name", "")
        try:
            png = body_model_library.preview_png(body_model_library.get_entry(body_model_dir_now(), name))
        except body_model_library.BodyModelNotFound as error:
            return jsonify({"error": str(error)}), 404
        except (body_model_library.BodyModelError, OSError, RuntimeError, ValueError) as error:
            return jsonify({"error": f"could not preview {name}: {error}"}), 422
        return Response(png, mimetype="image/png", headers={"Cache-Control": "no-store"})

    def library_failure(error):
        status = 409 if isinstance(error, body_model_library.BodyModelExists) else 422
        return jsonify({"error": str(error)}), status

    @app.post("/api/body-models")
    def add_body_model():
        """Add maps to the library: uploaded files (``file_<map>``) and/or existing paths (``path_<map>``)."""
        try:
            units = json.loads(request.form.get("units") or "null")
        except ValueError:
            return jsonify({"error": "units must be JSON"}), 400
        uploads = {name: request.files[f"file_{name}"] for name in MAP_NAMES if f"file_{name}" in request.files}
        paths = {name: request.form[f"path_{name}"] for name in MAP_NAMES if request.form.get(f"path_{name}")}
        try:
            entry = body_model_library.add_entry(
                body_model_dir_now(), request.form.get("name", ""), uploads=uploads, paths=paths, units=units,
                description=request.form.get("description", ""), copy=request.form.get("copy") == "true",
                base_directory=request.form.get("base_directory") or None)
        except body_model_library.BodyModelError as error:
            return library_failure(error)
        return jsonify(entry), 201

    @app.post("/api/body-models/zip")
    def add_body_model_zip():
        """Add a body model from a ZIP file (CAMRIE-app's format): ``file`` and an optional ``name``."""
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify({"error": "choose a ZIP file to add"}), 400
        try:
            entry = body_model_library.add_zip(
                body_model_dir_now(), upload, request.form.get("name") or None,
                description=request.form.get("description", ""))
        except body_model_library.BodyModelError as error:
            return library_failure(error)
        return jsonify(entry), 201

    def phantom_payload():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return None, None
        return payload.pop("name", None) or None, payload

    @app.post("/api/body-models/phantom")
    def create_phantom():
        """Generate a virtual phantom (the ``camrie-phantom`` generator) straight into the library.

        Without a ``name`` one is chosen from the parameters."""
        name, parameters = phantom_payload()
        if parameters is None:
            return jsonify({"error": "send a JSON object with the phantom parameters and an optional name"}), 400
        try:
            entry = body_model_library.create_phantom(body_model_dir_now(), name, **parameters)
        except body_model_library.BodyModelError as error:
            return library_failure(error)
        return jsonify(entry), 201

    @app.post("/api/body-models/phantom-preview")
    def preview_phantom():
        """The preview of a phantom with these parameters, without saving anything."""
        _, parameters = phantom_payload()
        if parameters is None:
            return jsonify({"error": "send a JSON object with the phantom parameters"}), 400
        try:
            png = body_model_library.preview_phantom(**parameters)
        except body_model_library.BodyModelError as error:
            return library_failure(error)
        return Response(png, mimetype="image/png", headers={"Cache-Control": "no-store"})

    def inspect(path, display_name):
        try:
            report = read_sequence_params(path)
        except (SequenceError, OSError, ValueError) as error:
            return jsonify({"error": str(error)}), 422
        report["inspected_file"] = display_name
        try:
            report["k_extent_per_m"] = sequence_k_extent(path)    # drives the spacing guidance on the page
        except SequenceError:
            report["k_extent_per_m"] = None
        return jsonify(report)

    @app.post("/api/inspect")
    def inspect_upload():
        """Inspect the browser-selected file's contents with the Python reader."""
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return jsonify({"error": "no file uploaded"}), 400
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in SUFFIXES:
            return jsonify({"error": "choose a .seq or .mtrk sequence file"}), 400
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / Path(upload.filename).name
        upload.save(target)
        response = inspect(str(target), upload.filename)
        body = response[0] if isinstance(response, tuple) else response
        if body.status_code == 200:
            payload = body.get_json()
            payload["saved_path"] = target.as_posix()
            return jsonify(payload)
        return response

    @app.post("/api/inspect-path")
    def inspect_path():
        """Inspect a sequence by its filesystem path (relative to the server working directory)."""
        path = (request.get_json(silent=True) or {}).get("path", "")
        if not path or Path(path).suffix.lower() not in SUFFIXES:
            return jsonify({"error": "give a .seq or .mtrk path"}), 400
        if not os.path.isfile(path):
            return jsonify({"error": f"file not found: {os.path.abspath(path)}"}), 404
        return inspect(path, os.path.abspath(path))

    @app.post("/api/sampling-diagnostics")
    def sampling_report():
        """Sampling diagnostics for the current configuration; generates isochromats only (no Bloch simulation)."""
        from camrie_tools import configuration, pipeline, sampling_diagnostics
        from camrie_tools.body_model import BodyModel

        raw = request.get_json(silent=True) or {}
        try:
            rc = configuration.resolve(raw, "yaml")
            seq_params = read_sequence_params(rc.acquisition.sequence)
            bm = rc.body_model
            body = BodyModel.from_files(bm.rho, bm.t1, bm.t2, bm.delta_w, units=bm.units, b0=rc.acquisition.b0)
            acquisition = pipeline._acquisition_geometry(rc, seq_params, body)
            iso = rc.isochromats
            iso, auto_spacing, spacing_warnings = pipeline._resolve_spacing(rc, iso, acquisition, verbose=False)
            result = sampling_diagnostics.sampling_diagnostics(
                body, acquisition, reference=iso.reference, methods=iso.methods, parameters=iso.parameters,
                margin_mm=iso.margin_mm, seed=iso.seed, slices=None)
            result["spacing_auto"], result["spacing_warnings"] = auto_spacing, spacing_warnings
            return jsonify(result)
        except Exception as error:  # surfaced to the page as a message
            return jsonify({"error": str(error)}), 422

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(prog="camrie-playground", description="Serve the CAMRIE-tools configurator locally.")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1, local only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--body-model-dir", metavar="DIR", default=None,
                        help=f"folder of prepared body models (default: {BODY_MODEL_DIR_NAME}/ next to the page; "
                             f"also settable with ${BODY_MODEL_DIR_ENV} or on the page)")
    args = parser.parse_args(argv)
    try:
        app = create_app(body_model_dir=args.body_model_dir)
    except ImportError:
        parser.exit(2, "Flask is required: pip install -e .[playground]\n")
    print(f"CAMRIE-tools configurator: http://{args.host}:{args.port}/  (Ctrl+C to stop)")
    print(f"Body-model library: {app.config['PLAYGROUND_BODY_MODEL_LIBRARY']['body_model_dir']}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
