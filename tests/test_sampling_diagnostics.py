"""Synthetic, Bloch-free checks of the sampling diagnostics and of the known sampling defects (audit)."""
import numpy as np
import pytest

from camrie_tools import isochromats as iso
from camrie_tools import sampling_diagnostics as sd
from isochromat_support import make_body, make_geometry

SLICES = 5
DOMAIN = 8.0 * 8.0 * 5.0


def uniform_case():
    body = make_body(np.ones((30, 30, 30)), shape=(30, 30, 30), spacing=2.0, center=(0, 0, 10))
    geometry = make_geometry(4, 4, 2.0, 2.0, 5.0, num_slices=SLICES, iso=(0, 0, 10))
    return body, geometry


def diagnostics(method, params):
    body, geometry = uniform_case()
    return sd.sampling_diagnostics(body, geometry, methods=[method], parameters=params, seed=1)


def test_weights_tile_the_domain_exactly():
    report = diagnostics("halton", {"samples_per_voxel": 4})
    for s in report["slices"]:
        assert s["candidate_weight_error_fraction"] == pytest.approx(0.0, abs=1e-12)
        assert s["total_integration_weight_mm3"] == pytest.approx(DOMAIN)
        assert s["integrated_initial_magnetization"] == pytest.approx(DOMAIN)
        assert s["voxel_mm"] == pytest.approx([2.0, 2.0, 5.0])


def test_tiled_halton_has_only_a_few_distinct_through_plane_positions():
    report = diagnostics("halton", {"samples_per_voxel": 4})
    assert all(s["through_plane"]["distinct_positions"] == 4 for s in report["slices"])
    regular = diagnostics("regular", {"subdivisions": (2, 2, 2)})
    assert all(s["through_plane"]["distinct_positions"] == 2 for s in regular["slices"])


def test_density_and_memory_fields_are_consistent():
    report = diagnostics("regular", {"subdivisions": (2, 2, 2)})
    s = report["slices"][0]
    assert s["candidate_isochromats"] == s["retained_isochromats"] == 4 * 4 * 8
    assert s["retained_density_per_mm3"] == pytest.approx(s["retained_isochromats"] / DOMAIN)
    assert s["estimated_memory_bytes"] == s["retained_isochromats"] * (sd.PHANTOM_BYTES_PER_ISOCHROMAT
                                                                      + sd.BACKEND_STATE_BYTES_PER_ISOCHROMAT)
