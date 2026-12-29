"""Shared pytest fixtures."""
from __future__ import annotations

import json

import pytest
import SimpleITK as sitk
from sequence_fixtures import write_all_variants

from camrie_tools.sequence import sequence_path

ENCODED_GEOMETRY = {"matrix": [128, 128], "fov_mm": [300.0, 300.0], "slice_thickness_mm": 5.0}  # read from the bundled MTRK


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Small readable body-model maps, the bundled MTRK (it encodes ENCODED_GEOMETRY), a geometry-free MTRK and a
    not-yet-existing output directory."""
    root = tmp_path_factory.mktemp("cfg")
    paths = {}
    for name in ("rho", "t1", "t2", "dw"):
        path = root / f"{name}.nii.gz"
        sitk.WriteImage(sitk.Image(4, 4, 4, sitk.sitkFloat32), str(path))
        paths[name] = str(path)
    paths["seq"] = sequence_path("PD-Weighted_Spin_Echo.mtrk")
    bare = root / "bare.mtrk"
    bare.write_text(json.dumps({"infos": {"description": "no geometry quantity"}, "settings": {}, "objects": {}}))
    paths["bare_seq"] = str(bare)
    write_all_variants(str(root))                      # enc_<subset>.mtrk next to the maps
    paths["out"] = str(root / "out")
    return paths
