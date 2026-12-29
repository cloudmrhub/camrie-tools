"""Interface equivalence and precedence (Property 2) and rejection before simulation (Property 4).

Property 2 renders one parameter set as API keyword arguments, as a YAML file and as CLI argv and requires equal
Resolved_Configurations. Property 4 mutates a valid input and requires an error that names the offending item, a
nonzero CLI exit status, no simulation and an empty output directory (R6.7, R6.10-R6.14, R16.6, R16.7, R16.11-R16.14).
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess

import pytest
import yaml
from config_strategies import method_group, prescription_group, valid_kwargs
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from camrie_tools import cli, configuration as cfg, geometry as geo, pipeline
from camrie_tools.errors import ConfigurationError

SETTINGS = settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


FLAG_ONLY = ("save_complex", "save_raw", "save_isochromats", "debug")  # store_true options have no negative form


def _num(value):
    return repr(value) if isinstance(value, float) else str(value)


def kwargs_to_argv(kw, directory):
    """Render Pipeline_API keyword arguments as ``camrie run`` argv (files go to ``directory``)."""
    argv = []

    def option(flag, *values):
        argv.extend([flag, *[_num(v) if not isinstance(v, str) else v for v in values]])

    for key, flag in (("rho_path", "--rho"), ("t1_path", "--t1"), ("t2_path", "--t2"), ("delta_w_path", "--delta-w"),
                      ("sequence_file", "--sequence"), ("output_dir", "--output-dir")):
        if key in kw:
            option(flag, kw[key])
    simple = (("b0", "--b0"), ("num_slices", "--num-slices"), ("slice_gap_mm", "--slice-gap-mm"),
              ("seed", "--seed"), ("n_threads", "--threads"), ("parallel_slices", "--parallel-slices"),
              ("cpu_percent", "--cpu-percent"),
              ("isochromat_reference", "--reference"), ("image_oversampling", "--image-oversampling"),
              ("kspace_oversampling", "--kspace-oversampling"))
    for key, flag in simple:
        if key in kw:
            option(flag, kw[key])
    for key, flag in (("slice_normal", "--normal"), ("isocenter_mm", "--isocenter"), ("margin_mm", "--margin-mm")):
        if key in kw:
            option(flag, *kw[key])
    if "isochromat_method" in kw:
        option("--method", *kw["isochromat_method"])
    for name, value in kw.get("method_parameters", {}).items():
        values = value if isinstance(value, (list, tuple)) else [value]
        option("--" + name.replace("_", "-"), *values)
    if "use_gpu" in kw:
        option("--device", "gpu" if kw["use_gpu"] else "cpu")
    if "apply_hamming" in kw:
        option("--filter", "hamming" if kw["apply_hamming"] else "none")
    for key, flag in (("save_complex", "--save-complex"), ("save_raw", "--save-raw"),
                      ("save_isochromats", "--save-isochromats"), ("debug", "--debug")):
        if kw.get(key):
            argv.append(flag)
    if "units" in kw:
        path = os.path.join(directory, "units.yaml")
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(kw["units"], handle)
        option("--units-config", path)
    return argv


def resolve_cli(argv):
    ns = cli.build_parser().parse_args(["run", *argv])
    raw = cli.raw_from_namespace(ns)
    if hasattr(ns, "config"):
        return cfg.resolve(cli.merge_raw(cfg.load_yaml(ns.config), raw), "yaml")
    return cfg.resolve(raw, "cli")


def write_yaml(raw, path):
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False)
    return str(path)


# Feature: camrie-v2, Property 2: Interface equivalence and precedence
@SETTINGS
@given(data=st.data())
def test_api_yaml_and_cli_resolve_equal(data, files, tmp_path):
    kw = data.draw(valid_kwargs(files, explicit_seed=True))
    from_api = cfg.resolve(cfg.raw_from_api(**kw), "api")
    from_yaml = cfg.resolve(cfg.load_yaml(write_yaml(cfg.raw_from_api(**kw), tmp_path / "c.yaml")), "yaml")
    from_cli = resolve_cli(kwargs_to_argv(kw, str(tmp_path)))
    assert from_api == from_yaml == from_cli


def test_direct_cli_units_and_rotations(files):
    resolved = resolve_cli([
        "--rho", files["rho"], "--rho-unit", "fraction",
        "--t1", files["t1"], "--t2", files["t2"],
        "--sequence", files["seq"], "--output-dir", files["out"],
        "--normal", "0", "0", "1", "--rotation-deg", "10", "20", "30",
        "--translation-mm", "1", "2", "3", "--seed", "1",
    ])
    assert resolved.body_model.units["rho"] == "fraction"
    assert resolved.body_model.units["t1"] == "ms"
    assert resolved.prescription.rotation_deg == (10.0, 20.0, 30.0)
    assert resolved.prescription.translation_mm == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("flag", [["--matrix", "128", "128"], ["--fov-mm", "300", "300"],
                                  ["--slice-thickness-mm", "5"], ["--geometry", "geometry.yaml"]])
def test_the_matrix_fov_and_thickness_are_not_cli_options(files, flag, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["run", "--rho", files["rho"], "--t1", files["t1"], "--t2", files["t2"],
                                       "--sequence", files["seq"], "--output-dir", files["out"], *flag])
    assert exit_info.value.code == 2 and flag[0] in capsys.readouterr().err


def test_sequence_geometry_needs_no_geometry_sidecar(files):
    resolved = resolve_cli([
        "--rho", files["rho"], "--t1", files["t1"], "--t2", files["t2"],
        "--sequence", files["seq"], "--output-dir", files["out"], "--seed", "1",
    ])
    assert resolved.resolved["sequence_resolution"]["acquisition_geometry"] == {
        "matrix": [128, 128], "fov_mm": [300.0, 300.0], "slice_thickness_mm": 5.0}


def test_affine_can_be_passed_as_json_argument(files):
    affine = geo.normal_prescription_affine(
        [0, 0, 1], [0, 0, 0], 128, 128, 1, 300 / 128, 300 / 128, 5
    )
    resolved = resolve_cli([
        "--rho", files["rho"], "--t1", files["t1"], "--t2", files["t2"],
        "--sequence", files["seq"], "--output-dir", files["out"], "--seed", "1",
        "--affine", json.dumps(affine.tolist()),
    ])
    assert resolved.prescription.affine is not None


@SETTINGS
@given(data=st.data())
def test_cli_overrides_yaml_overrides_default(data, files, tmp_path):
    base = data.draw(valid_kwargs(files, explicit_seed=True))
    other = data.draw(valid_kwargs(files, explicit_seed=True))
    groups = [("b0",), ("num_slices",), ("slice_gap_mm",), ("margin_mm",), ("seed",), ("use_gpu",), ("n_threads",),
              ("parallel_slices",), ("cpu_percent",), ("apply_hamming",), ("save_complex",), ("save_raw",), ("save_isochromats",),
              ("image_oversampling",), ("kspace_oversampling",),
              ("debug",), ("isochromat_reference", "isochromat_method", "method_parameters"),
              ("slice_normal", "isocenter_mm"), ("units",),
              ("delta_w_path",)]
    yaml_kw = {"rho_path": other["rho_path"], "t1_path": other["t1_path"], "t2_path": other["t2_path"],
               "sequence_file": other["sequence_file"], "output_dir": other["output_dir"]}
    cli_kw, expected = {}, dict(yaml_kw)
    for group in groups:
        atomic = group[0] == "isochromat_reference"
        where = data.draw(st.sampled_from(["yaml", "cli", "none"] if atomic else ["yaml", "cli", "both", "none"]))
        from_yaml = {k: other[k] for k in group if k in other} if where in ("yaml", "both") else {}
        from_cli = {k: base[k] for k in group if k in base} if where in ("cli", "both") else {}
        from_cli = {k: v for k, v in from_cli.items() if v is True or k not in FLAG_ONLY}  # absent flag = not given
        yaml_kw.update(from_yaml)
        cli_kw.update(from_cli)
        expected.update(from_yaml)
        expected.update(from_cli)
        if group == ("units",) and "units" in from_yaml and "units" in from_cli:
            expected["units"] = {**from_yaml["units"], **from_cli["units"]}  # unit keys are separate fields
    if data.draw(st.booleans()):
        cli_kw["output_dir"] = base["output_dir"]
    config = write_yaml(cfg.raw_from_api(**yaml_kw), tmp_path / "c.yaml")
    resolved = resolve_cli(["--config", config, *kwargs_to_argv(cli_kw, str(tmp_path))])
    reference = cfg.resolve(cfg.raw_from_api(**expected), "api")
    if not any("seed" in kw for kw in (yaml_kw, cli_kw)):  # an undrawn seed differs by design
        resolved, reference = (dataclasses.replace(rc, isochromats=dataclasses.replace(rc.isochromats, seed=0))
                               for rc in (resolved, reference))
    assert resolved == reference


# ═══════════════════════════════════════════════════════════════════════════════
# Property 4
# ═══════════════════════════════════════════════════════════════════════════════

# name -> (change to the API kwargs, text the error must contain)
MUTATIONS = {
    "unknown_argument": (lambda kw: {**kw, "bogus_option": 1}, "bogus_option"),
    "wrong_type_b0": (lambda kw: {**kw, "b0": "three"}, "acquisition.b0"),
    "bool_for_number": (lambda kw: {**kw, "num_slices": True}, "prescription.num_slices"),
    "out_of_range_slices": (lambda kw: {**kw, "num_slices": 0}, "prescription.num_slices"),
    "negative_gap": (lambda kw: {**kw, "slice_gap_mm": -1.0}, "prescription.slice_gap_mm"),
    "non_positive_b0": (lambda kw: {**kw, "b0": 0.0}, "acquisition.b0"),
    "bad_margin": (lambda kw: {**kw, "margin_mm": [0.0, -1.0, 0.0]}, "isochromats.margin_mm"),
    "bad_reference": (lambda kw: {**kw, "isochromat_reference": "hybrid"}, "isochromats.reference"),
    "bad_seed": (lambda kw: {**kw, "seed": -1}, "isochromats.seed"),
    "bad_unit": (lambda kw: {**kw, "units": {"rho": "furlongs"}}, "body_model.units.rho"),
    "bad_delta_w_unit": (lambda kw: {**kw, "units": {"delta_w": "cycles"}}, "body_model.units.delta_w"),
    "missing_t2": (lambda kw: {**kw, "t2_path": None}, "body_model.t2"),
    "unsupported_method": (lambda kw: {**kw, "isochromat_method": ["regular", "bogus"]}, "bogus"),
    "duplicate_method": (lambda kw: {**kw, "isochromat_method": ["halton", "HALTON"], "method_parameters": {}},
                         "duplicate"),
    "unused_parameter": (lambda kw: {**kw, "isochromat_method": ["halton"], "isochromat_reference": "sequence",
                                     "method_parameters": {"jitter": 0.5}}, "isochromats.parameters.jitter"),
    "spacing_with_subdivisions": (lambda kw: {**kw, "isochromat_method": ["regular"], "isochromat_reference": "sequence",
                                              "method_parameters": {"spacing_mm": [1.0, 1.0, 1.0],
                                                                    "subdivisions": [1, 1, 1]}},
                                  "spacing_mm and subdivisions"),
    "out_of_range_parameter": (lambda kw: {**kw, "isochromat_method": ["random"], "isochromat_reference": "sequence",
                                           "method_parameters": {"samples_per_voxel": 5000}},
                               "isochromats.parameters.samples_per_voxel"),
    "zero_normal": (lambda kw: {**kw, "slice_normal": [0.0, 0.0, 0.0], "isocenter_mm": None},
                    "prescription.slice_normal"),
    "missing_map": (lambda kw: {**kw, "rho_path": kw["rho_path"] + ".missing"}, "body_model.rho"),
    "bad_sequence_suffix": (lambda kw: {**kw, "sequence_file": kw["rho_path"]}, "acquisition.sequence"),
    "missing_geometry": (lambda kw: {**kw, "sequence_file": os.path.join(os.path.dirname(kw["rho_path"]), "bare.mtrk")},
                         "the matrix cannot be read"),
    "supplied_matrix": (lambda kw: {**kw, "matrix": [128, 128]}, "'matrix' was removed in CAMRIE v2"),
    "supplied_fov": (lambda kw: {**kw, "fov_mm": [300.0, 300.0]}, "'fov_mm' was removed in CAMRIE v2"),
    "supplied_thickness": (lambda kw: {**kw, "slice_thickness_mm": 5.0}, "'slice_thickness_mm' was removed in CAMRIE v2"),
}


def _with(method, parameters, reference="sequence"):
    return lambda kw: {**kw, "isochromat_method": [method], "isochromat_reference": reference,
                       "method_parameters": parameters}


# Every method parameter out of its range (R12.7, R12.16), and parameter relations
PARAMETER_MUTATIONS = {
    "subdivisions_zero": ("regular", {"subdivisions": [0, 1, 1]}, "isochromats.parameters.subdivisions"),
    "subdivisions_large": ("stratified", {"subdivisions": [1, 65, 1]}, "isochromats.parameters.subdivisions"),
    "subdivisions_fraction": ("regular", {"subdivisions": [1.5, 1, 1]}, "isochromats.parameters.subdivisions"),
    "spacing_tiny": ("regular", {"spacing_mm": [0.0005, 1.0, 1.0]}, "isochromats.parameters.spacing_mm"),
    "spacing_wrong_length": ("stratified", {"spacing_mm": [1.0, 1.0]}, "isochromats.parameters.spacing_mm"),
    "jitter_high": ("stratified", {"jitter": 1.5}, "isochromats.parameters.jitter"),
    "jitter_negative": ("stratified", {"jitter": -0.1}, "isochromats.parameters.jitter"),
    "samples_zero": ("halton", {"samples_per_voxel": 0}, "isochromats.parameters.samples_per_voxel"),
    "samples_large": ("sobol", {"samples_per_voxel": 4097}, "isochromats.parameters.samples_per_voxel"),
    "samples_fraction": ("sobol_rotated", {"samples_per_voxel": 2.5}, "isochromats.parameters.samples_per_voxel"),
    "distance_zero": ("poisson_disk", {"min_distance_mm": 0.0}, "isochromats.parameters.min_distance_mm"),
    "boundary_one": ("voxel_center_boundary_refine", {"boundary_samples": 1},
                     "isochromats.parameters.boundary_samples"),
    "boundary_large": ("voxel_center_boundary_refine", {"boundary_samples": 4097},
                       "isochromats.parameters.boundary_samples"),
    "base_zero": ("adaptive_edge", {"base_samples": 0}, "isochromats.parameters.base_samples"),
    "refined_large": ("adaptive_rho", {"refined_samples": 4097}, "isochromats.parameters.refined_samples"),
    "refined_below_base": ("importance_grad", {"base_samples": 5, "refined_samples": 4},
                           "isochromats.parameters.refined_samples"),
    "refined_below_default_base": ("adaptive_edge", {"base_samples": 9}, "isochromats.parameters.refined_samples"),
    "threshold_high": ("importance_grad", {"refine_threshold": 1.5}, "isochromats.parameters.refine_threshold"),
    "threshold_negative": ("octree_adaptive", {"refine_threshold": -0.1}, "isochromats.parameters.refine_threshold"),
    "max_cell_zero": ("octree_adaptive", {"max_cell_mm": 0.0}, "isochromats.parameters.max_cell_mm"),
    "max_cell_large": ("octree_adaptive", {"max_cell_mm": 65.0}, "isochromats.parameters.max_cell_mm"),
    "min_cell_zero": ("octree_adaptive", {"min_cell_mm": 0.0}, "isochromats.parameters.min_cell_mm"),
    "min_cell_above_max": ("octree_adaptive", {"min_cell_mm": 3.0, "max_cell_mm": 2.0},
                           "isochromats.parameters.min_cell_mm"),
    "min_cell_above_default_max": ("octree_adaptive", {"min_cell_mm": 5.0}, "isochromats.parameters.min_cell_mm"),
    "unknown_parameter": ("regular", {"samples": 3}, "isochromats.parameters.samples"),
    "parameter_of_another_method": ("poisson_disk", {"samples_per_voxel": 4}, "isochromats.parameters.samples_per_voxel"),
}
for _label, (_method, _parameters, _fragment) in PARAMETER_MUTATIONS.items():
    MUTATIONS[f"parameter_{_label}"] = (_with(_method, _parameters), _fragment)
for _method in cfg.BODY_REFERENCE_UNSUPPORTED:  # domain-level methods have no body-reference form
    MUTATIONS[f"body_reference_{_method}"] = (_with(_method, {}, "body"), "support only reference 'sequence'")


CLI_RENDERABLE = {"out_of_range_slices", "negative_gap", "non_positive_b0", "bad_margin", "bad_seed", "bad_unit",
                  "bad_delta_w_unit", "missing_t2",
                  "unsupported_method", "duplicate_method", "unused_parameter", "spacing_with_subdivisions",
                  "out_of_range_parameter", "zero_normal", "missing_map", "bad_sequence_suffix", "missing_geometry"}
CLI_RENDERABLE |= {name for name in MUTATIONS if name.startswith(("parameter_", "body_reference_"))}
CLI_FRAGMENT = {"spacing_with_subdivisions": "--subdivisions",  # the CLI rejects these three itself, naming the option
                "parameter_samples_fraction": "--samples-per-voxel", "parameter_subdivisions_fraction": "--subdivisions",
                "parameter_spacing_wrong_length": "--spacing-mm"}


@pytest.fixture
def no_simulation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a simulation process was started")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)


# Feature: camrie-v2, Property 4: Invalid inputs are rejected before simulation
@pytest.mark.parametrize("name", sorted(MUTATIONS))
@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(data=st.data())
def test_invalid_inputs_are_rejected_before_simulation(data, name, files, tmp_path, no_simulation, capsys):
    mutate, fragment = MUTATIONS[name]
    kw = mutate(data.draw(valid_kwargs(files)))
    out_dir = files["out"]
    with pytest.raises(ConfigurationError) as api_error:
        pipeline.run_pipeline(**kw)
    assert fragment in str(api_error.value)
    assert not os.path.exists(out_dir)

    if name in ("unknown_argument", "supplied_matrix", "supplied_fov", "supplied_thickness"):
        return  # an unknown or removed API argument has no YAML form; YAML keys are tested separately
    raw = cfg.raw_from_api(**{k: v for k, v in kw.items() if v is not None})
    config = write_yaml(raw, tmp_path / "bad.yaml")
    with pytest.raises(ConfigurationError) as yaml_error:
        cfg.resolve(cfg.load_yaml(config), "yaml")
    assert fragment in str(yaml_error.value) or name == "bool_for_number"
    assert not os.path.exists(out_dir)
    if name in CLI_RENDERABLE:
        argv = ["run", *kwargs_to_argv({k: v for k, v in kw.items() if v is not None}, str(tmp_path))]
        if (name in CLI_FRAGMENT and name.startswith("parameter_")
                and name != "parameter_spacing_wrong_length"):      # argparse itself rejects the malformed value
            with pytest.raises(SystemExit) as exit_info:
                cli.main(argv)
            assert exit_info.value.code == 2
        else:      # --spacing-mm takes the word auto or numbers, so camrie itself reports it
            assert cli.main(argv) == 2
        assert CLI_FRAGMENT.get(name, fragment) in capsys.readouterr().err
        assert not os.path.exists(out_dir)


def test_a_yaml_matrix_is_rejected_but_a_saved_run_configuration_is_reusable(files, tmp_path):
    raw = cfg.raw_from_api(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"],
                           sequence_file=files["seq"], output_dir=files["out"])
    raw["acquisition"]["matrix"] = [128, 128]
    with pytest.raises(ConfigurationError, match="acquisition.matrix: 'matrix' was removed in CAMRIE v2"):
        cfg.resolve(raw, "yaml")
    saved = cfg.resolve(cfg.raw_from_api(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"],
                                         sequence_file=files["seq"], output_dir=files["out"]), "api")
    path = tmp_path / "resolved.yaml"
    cfg.save_yaml(dataclasses.replace(saved, resolved={"acquisition_geometry": {"matrix": [128, 128]}}), path)
    assert cfg.resolve(cfg.load_yaml(path), "yaml").acquisition == saved.acquisition


@pytest.mark.parametrize("where", ["top", "section"])
def test_unknown_yaml_keys_are_rejected_by_name(where, files, tmp_path):
    raw = cfg.raw_from_api(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"],
                           sequence_file=files["seq"], output_dir=files["out"])
    (raw if where == "top" else raw["acquisition"])["bogus_key"] = 1
    with pytest.raises(ConfigurationError) as info:
        cfg.resolve(cfg.load_yaml(write_yaml(raw, tmp_path / "c.yaml")), "yaml")
    assert "bogus_key" in str(info.value)
    assert not os.path.exists(files["out"])


def test_apply_hamming_key_in_yaml_names_filter(files, tmp_path):
    raw = cfg.raw_from_api(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"],
                           sequence_file=files["seq"], output_dir=files["out"])
    raw["reconstruction"] = {"apply_hamming": True}
    with pytest.raises(ConfigurationError) as info:
        cfg.resolve(cfg.load_yaml(write_yaml(raw, tmp_path / "c.yaml")), "yaml")
    assert "apply_hamming" in str(info.value) and "filter" in str(info.value)
    assert not os.path.exists(files["out"])


@pytest.mark.parametrize("argv, fragment", [
    (["--affine", "a.json", "--normal", "0", "0", "1"], "--affine"),
    (["--isocenter", "0", "0", "0"], "--isocenter needs --normal"),
    (["--subdivisions", "1", "1", "1", "--spacing-mm", "1", "1", "1"], "--subdivisions"),
])
def test_cli_conflicts_exit_2_and_write_nothing(argv, fragment, files, capsys, no_simulation):
    status = cli.main(["run", "--rho", files["rho"], "--t1", files["t1"], "--t2", files["t2"],
                       "--sequence", files["seq"], "--output-dir", files["out"], *argv])
    assert status == 2 and fragment in capsys.readouterr().err
    assert not os.path.exists(files["out"])


def test_cli_unknown_option_and_bad_choice_exit_2(files, capsys):
    for argv in (["run", "--bogus"], ["run", "--reference", "hybrid"]):
        with pytest.raises(SystemExit) as info:
            cli.main(argv)
        assert info.value.code == 2
    assert not os.path.exists(files["out"])
