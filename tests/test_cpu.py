import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from camrie_tools import configuration as cfg
from camrie_tools import cpu, pipeline
from camrie_tools.errors import ConfigurationError


def run_kwargs(files, **extra):
    return dict(rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"], sequence_file=files["seq"],
                output_dir=files["out"], **extra)


@pytest.mark.parametrize("percent, available, expected", [
    (100, 8, 8), (50, 8, 4), (25, 6, 1), (1, 64, 1), (10, 3, 1), (100, 1, 1), (33.4, 12, 4), (150, 4, 4)])
def test_the_cpu_budget_is_a_share_of_the_available_cores_and_never_below_one(percent, available, expected):
    assert cpu.cpu_budget(percent, available) == expected


GB = 10 ** 9


def test_slices_are_prepared_one_group_at_a_time_when_memory_is_short():
    execution = SimpleNamespace()

    plenty = cpu.resolve_workers(execution, n_slices=5, available=16, slice_bytes=1 * GB, memory_bytes=64 * GB)
    short = cpu.resolve_workers(execution, n_slices=5, available=16, slice_bytes=6 * GB, memory_bytes=34 * GB)
    too_big = cpu.resolve_workers(execution, n_slices=5, available=16, slice_bytes=80 * GB, memory_bytes=34 * GB)
    unknown = cpu.resolve_workers(execution, n_slices=5, available=16, slice_bytes=None, memory_bytes=34 * GB)
    explicit = cpu.resolve_workers(SimpleNamespace(parallel_slices=5), 5, 16, slice_bytes=6 * GB, memory_bytes=34 * GB)

    assert plenty["prepare_workers"] == 5 and plenty["prepare_workers_source"] == "cpu_percent"
    assert short["prepare_workers"] == 3 and short["prepare_workers_source"] == "memory"      # 0.6 * 34 / 6
    assert too_big["prepare_workers"] == 1                                                    # never below one
    assert unknown["prepare_workers"] == 5
    assert explicit["prepare_workers"] == 5 and explicit["prepare_workers_source"] == "explicit"
    assert short["threads"] == 16                                                             # the simulation is not limited


def test_the_available_memory_can_be_read_on_this_machine():
    memory = cpu.available_memory_bytes()

    assert memory is None or memory > 10 ** 7


def test_the_candidate_estimate_matches_what_the_methods_generate():
    from isochromat_support import make_body, make_geometry
    from camrie_tools import isochromats as iso

    geometry = make_geometry(8, 6, 2.0, 2.5, 4.0)
    body = make_body()
    cases = [("regular", {"spacing_mm": (1.0, 1.0, 1.0)}), ("stratified", {"spacing_mm": (3.0, 2.5, 4.0)}),
             ("regular", {"subdivisions": (2, 1, 3)}), ("halton", {"samples_per_voxel": 5})]
    for method, parameters in cases:
        estimate = iso.estimate_candidates(body, geometry, reference="sequence", methods=[method], parameters=parameters)
        pos, _, _ = iso.generate_candidates(body, geometry, 0, reference="sequence", method=method,
                                            parameters=parameters)
        assert abs(estimate - len(pos)) <= 0.02 * len(pos) + 1, (method, parameters, estimate, len(pos))
    assert iso.estimate_candidates(body, geometry, reference="sequence", methods=["regular", "random"],
                                   parameters={"subdivisions": (1, 1, 1), "samples_per_voxel": 8}) == 48 + 48 * 8
    assert iso.estimate_candidates(body, geometry, reference="sequence", methods=["adaptive_edge"], parameters={}) is None


def test_every_available_core_is_used_unless_the_user_limits_them():
    free = cpu.resolve_workers(SimpleNamespace(), n_slices=20, available=8)
    half = cpu.resolve_workers(SimpleNamespace(cpu_percent=50), n_slices=20, available=8)
    few = cpu.resolve_workers(SimpleNamespace(cpu_percent=100), n_slices=3, available=8)

    assert (free["threads"], free["prepare_workers"]) == (8, 8)
    assert (half["threads"], half["prepare_workers"]) == (4, 4)
    assert (few["threads"], few["prepare_workers"]) == (8, 3)           # never more preparation workers than slices
    assert free["threads_source"] == free["prepare_workers_source"] == "cpu_percent"


def test_explicit_counts_override_the_percentage():
    execution = SimpleNamespace(cpu_percent=50, n_threads=2, parallel_slices=5)

    workers = cpu.resolve_workers(execution, n_slices=20, available=16)

    assert (workers["threads"], workers["prepare_workers"]) == (2, 5)
    assert workers["threads_source"] == workers["prepare_workers_source"] == "explicit"


def test_the_cores_a_container_may_use_are_counted_not_the_machines(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 96)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    if hasattr(os, "process_cpu_count"):
        monkeypatch.setattr(os, "process_cpu_count", lambda: 16)
    monkeypatch.setattr(cpu, "_cgroup_limit", lambda: None)
    assert cpu.available_cpus() == 16

    monkeypatch.setattr(cpu, "_cgroup_limit", lambda: 4)             # e.g. a 4 vCPU Fargate task
    assert cpu.available_cpus() == 4


@pytest.mark.parametrize("text, expected", [("400000 100000", 4), ("150000 100000", 2), ("max 100000", None)])
def test_a_cgroup_v2_quota_is_read(monkeypatch, tmp_path, text, expected):
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text(text)
    real_path = Path

    monkeypatch.setattr(cpu, "Path", lambda p: cpu_max if str(p) == "/sys/fs/cgroup/cpu.max" else real_path(p))

    assert cpu._cgroup_limit() == expected


def test_there_is_always_at_least_one_core(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(), raising=False)
    if hasattr(os, "process_cpu_count"):
        monkeypatch.setattr(os, "process_cpu_count", lambda: None)
    monkeypatch.setattr(cpu, "_cgroup_limit", lambda: None)

    assert cpu.available_cpus() == 1


def test_the_defaults_leave_the_core_count_to_the_run(files):
    resolved = cfg.resolve(cfg.raw_from_api(**run_kwargs(files)), "api")

    assert resolved.execution.cpu_percent == 100.0
    assert resolved.execution.n_threads is None and resolved.execution.parallel_slices is None


def test_the_cpu_limit_and_explicit_counts_are_validated(files):
    for extra, fragment in (({"cpu_percent": 0}, "execution.cpu_percent"), ({"cpu_percent": 100.5}, "execution.cpu_percent"),
                            ({"cpu_percent": True}, "execution.cpu_percent"), ({"n_threads": 0}, "execution.n_threads"),
                            ({"parallel_slices": 1.5}, "execution.parallel_slices")):
        with pytest.raises(ConfigurationError, match=fragment):
            pipeline.run_pipeline(**run_kwargs(files, **extra))
    assert cfg.resolve(cfg.raw_from_api(**run_kwargs(files, cpu_percent=37.5)), "api").execution.cpu_percent == 37.5


def test_a_saved_automatic_configuration_can_be_reloaded(files, tmp_path):
    resolved = cfg.resolve(cfg.raw_from_api(**run_kwargs(files)), "api")
    path = tmp_path / "resolved.yaml"
    cfg.save_yaml(resolved, str(path))

    again = cfg.resolve(cfg.load_yaml(path), "yaml")

    assert again.execution == resolved.execution
