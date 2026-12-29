from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from camrie_tools import cli, experiments
from camrie_tools.errors import ConfigurationError, SimulationError


_PNG_BYTES = b"\x89PNG\r\n\x1a\nplayground-preview"


def _write_spec(path: Path, output_dir: Path, runs=None):
    spec = {
        "format": experiments.SPEC_FORMAT,
        "version": experiments.FORMAT_VERSION,
        "output_dir": str(output_dir),
        "shared_config": {
            "body_model": {"rho": "rho.nii.gz", "t1": "t1.nii.gz", "t2": "t2.nii.gz"},
            "acquisition": {"sequence": "sequence.seq", "b0": 3},
            "prescription": {"rotation_deg": [0, 0, 20], "num_slices": 1},
            "isochromats": {
                "reference": "sequence", "methods": ["regular"],
                "parameters": {"subdivisions": [1, 1, 1]}, "margin_mm": [0, 0, 0], "seed": 12,
            },
            "execution": {"device": "cpu"},
            "reconstruction": {"module": "cartesian2d", "filter": "hamming"},
            "output": {"dir": "single-run", "save_complex": False},
        },
        "runs": runs or [
            {"name": "regular", "isochromats": {"methods": ["regular"]}},
            {"name": "sobol", "isochromats": {"methods": ["sobol"], "parameters": {"samples_per_voxel": 8}}},
        ],
    }
    path.write_text(json.dumps(spec), encoding="utf-8")
    return spec


def _fake_runtime(monkeypatch, fail_name=None):
    call_count = 0

    def resolve(raw, source):
        assert source == "yaml"
        copied = json.loads(json.dumps(raw))
        return SimpleNamespace(
            output=SimpleNamespace(dir=raw["output"]["dir"]),
            to_dict=lambda: copied,
        )

    def run_resolved(resolved):
        nonlocal call_count
        config = resolved.to_dict()
        name = Path(config["output"]["dir"]).name
        if call_count:
            partial = json.loads(
                (Path(resolved.output.dir).parent / experiments.REPORT_NAME).read_text(encoding="utf-8")
            )
            assert partial["status"] == "running"
            assert len(partial["runs"]) == call_count + 1
            assert partial["runs"][call_count - 1]["status"] in ("completed", "failed")
            assert partial["runs"][-1]["status"] == "running"
        call_count += 1
        if fail_name is not None and name.endswith(fail_name):
            raise SimulationError(f"simulated failure: {fail_name}")
        output = Path(resolved.output.dir)
        output.mkdir(parents=True)
        (output / "recon_000.png").write_bytes(_PNG_BYTES)
        (output / "sampling_report.json").write_text(
            json.dumps({"summary": {"candidate_isochromats": 64}}), encoding="utf-8"
        )
        return SimpleNamespace(
            output_dir=str(output),
            reconstruction_path=str(output / "reconstruction.nii.gz"),
            resolved=SimpleNamespace(to_dict=lambda: config),
        )

    monkeypatch.setattr(experiments.configuration, "resolve", resolve)
    monkeypatch.setattr(experiments.pipeline, "run_resolved", run_resolved)


def test_experiment_runs_sampling_variants_and_embeds_previews(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    _write_spec(spec_path, output_dir)
    _fake_runtime(monkeypatch)

    result = experiments.run_experiment(str(spec_path))

    assert result["status"] == "completed"
    report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))
    assert [run["status"] for run in report["runs"]] == ["completed", "completed"]
    assert report["runs"][0]["config"]["prescription"]["rotation_deg"] == [0, 0, 20]
    assert report["runs"][0]["config"]["isochromats"]["methods"] == ["regular"]
    assert report["runs"][1]["config"]["isochromats"]["methods"] == ["sobol"]
    assert report["runs"][0]["output_dir"] != report["runs"][1]["output_dir"]
    assert base64.b64decode(report["runs"][0]["preview_data_uri"].split(",", 1)[1]) == _PNG_BYTES
    assert report["runs"][1]["sampling_summary"] == {"candidate_isochromats": 64}


def test_experiment_records_failure_and_continues(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    _write_spec(spec_path, output_dir, [
        {"name": "first-fails", "isochromats": {"methods": ["regular"]}},
        {"name": "second-passes", "isochromats": {"methods": ["sobol"]}},
    ])
    _fake_runtime(monkeypatch, fail_name="first-fails")

    result = experiments.run_experiment(str(spec_path))

    report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))
    assert result["status"] == "completed_with_errors"
    assert result["failed_runs"] == 1
    assert report["runs"][0]["status"] == "failed"
    assert "simulated failure" in report["runs"][0]["error"]
    assert report["runs"][1]["status"] == "completed"


def test_a_batch_can_vary_the_sequence_and_keeps_everything_else(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    spec = _write_spec(spec_path, output_dir, [
        {"name": "se", "acquisition": {"sequence": "/lib/se.seq"}},
        {"name": "gre", "acquisition": {"sequence": "/lib/gre.seq"}},
    ])
    spec["batch_type"] = "sequences"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    _fake_runtime(monkeypatch)

    experiments.run_experiment(str(spec_path))

    report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["batch_type"] == "sequences"
    assert [run["config"]["acquisition"]["sequence"] for run in report["runs"]] == ["/lib/se.seq", "/lib/gre.seq"]
    assert all(run["config"]["acquisition"]["b0"] == 3 for run in report["runs"])
    assert all(run["config"]["isochromats"]["parameters"] == {"subdivisions": [1, 1, 1]} for run in report["runs"])


def test_a_batch_can_vary_the_body_model_which_is_replaced_as_a_whole(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    spec = _write_spec(spec_path, output_dir, [
        {"name": "head", "body_model": {"rho": "/b/head/rho.nii", "t1": "/b/head/t1.nii", "t2": "/b/head/t2.nii",
                                        "delta_w": None, "units": {"rho": "fraction"}}},
    ])
    spec["shared_config"]["body_model"]["delta_w"] = "shared-dw.nii.gz"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    _fake_runtime(monkeypatch)

    experiments.run_experiment(str(spec_path))

    report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))
    body = report["runs"][0]["config"]["body_model"]
    assert body["rho"] == "/b/head/rho.nii" and body["delta_w"] is None and body["units"] == {"rho": "fraction"}
    assert report["batch_type"] == "sampling"                 # the default when the spec does not say


@pytest.mark.parametrize("run, message", [
    ({"name": "x"}, "at least one of"),
    ({"name": "x", "acquisition": {"sequence": ""}}, "sequence path"),
    ({"name": "x", "acquisition": {"sequence": "a.seq", "b0": 3}}, "sequence path"),
    ({"name": "x", "body_model": {"rho": "r", "t1": "t"}}, "missing t2"),
    ({"name": "x", "body_model": {"rho": "r", "t1": "t", "t2": "u", "extra": 1}}, "unsupported key"),
    ({"name": "x", "isochromats": {"nope": 1}}, "unsupported key"),
])
def test_invalid_run_overrides_are_rejected_before_anything_runs(tmp_path, run, message):
    spec_path = tmp_path / "experiment.json"
    _write_spec(spec_path, tmp_path / "batch-results", [run])

    with pytest.raises(ConfigurationError, match=message):
        experiments.run_experiment(str(spec_path))
    assert not (tmp_path / "batch-results").exists()


def test_an_unknown_batch_type_is_rejected(tmp_path):
    spec_path = tmp_path / "experiment.json"
    spec = _write_spec(spec_path, tmp_path / "batch-results")
    spec["batch_type"] = "everything"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ConfigurationError, match="batch_type"):
        experiments.run_experiment(str(spec_path))


def test_experiment_rejects_duplicate_run_names(tmp_path):
    spec_path = tmp_path / "experiment.json"
    _write_spec(spec_path, tmp_path / "batch-results", [
        {"name": "same", "isochromats": {}},
        {"name": "SAME", "isochromats": {}},
    ])

    with pytest.raises(ConfigurationError, match="duplicate run name"):
        experiments.run_experiment(str(spec_path))


def test_experiment_refuses_to_overwrite_output_directory(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    output_dir.mkdir()
    _write_spec(spec_path, output_dir)
    _fake_runtime(monkeypatch)

    with pytest.raises(ConfigurationError, match="already exists"):
        experiments.run_experiment(str(spec_path))


def test_experiment_marks_unexpected_failure_interrupted(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    _write_spec(spec_path, output_dir, [
        {"name": "unexpected", "isochromats": {"methods": ["regular"]}},
    ])
    _fake_runtime(monkeypatch)

    def fail_unexpectedly(_resolved):
        raise RuntimeError("unexpected backend error")

    monkeypatch.setattr(experiments.pipeline, "run_resolved", fail_unexpectedly)
    with pytest.raises(RuntimeError, match="unexpected backend error"):
        experiments.run_experiment(str(spec_path))

    report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["status"] == "interrupted"
    assert report["runs"][0]["status"] == "interrupted"


def test_resume_keeps_completed_runs_and_reruns_the_others(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    _write_spec(spec_path, output_dir, [
        {"name": "first-fails", "isochromats": {"methods": ["regular"]}},
        {"name": "second-passes", "isochromats": {"methods": ["sobol"]}},
    ])
    _fake_runtime(monkeypatch, fail_name="first-fails")
    experiments.run_experiment(str(spec_path))
    first_report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))

    _fake_runtime(monkeypatch)
    ran = []
    original = experiments.pipeline.run_resolved
    monkeypatch.setattr(experiments.pipeline, "run_resolved",
                        lambda resolved: ran.append(Path(resolved.output.dir).name) or original(resolved))
    result = experiments.run_experiment(str(spec_path), resume=True)

    report = json.loads((output_dir / experiments.REPORT_NAME).read_text(encoding="utf-8"))
    assert result["status"] == "completed"
    assert ran == ["run-001-first-fails"]
    assert [run["status"] for run in report["runs"]] == ["completed", "completed"]
    assert report["runs"][1] == first_report["runs"][1]


def test_resume_needs_an_existing_report(tmp_path, monkeypatch):
    spec_path = tmp_path / "experiment.json"
    output_dir = tmp_path / "batch-results"
    output_dir.mkdir()
    _write_spec(spec_path, output_dir)
    _fake_runtime(monkeypatch)

    with pytest.raises(ConfigurationError, match="cannot resume"):
        experiments.run_experiment(str(spec_path), resume=True)


def test_experiment_cli_accepts_config_path():
    args = cli.build_parser().parse_args(["experiment", "--config", "experiment.json", "--resume"])
    assert args.command == "experiment"
    assert args.config == "experiment.json"
    assert args.resume is True
