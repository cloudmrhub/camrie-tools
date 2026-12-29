import json

import numpy as np
import pytest
import SimpleITK as sitk

from camrie_tools.phantom import generate, main


def test_generate_writes_maps_with_configured_geometry_and_units(tmp_path):
    output = tmp_path / "phantom"
    result = generate(output, size=(12, 10, 8), spacing_mm=(1.5, 2.0, 2.5))

    assert result["size_xyz"] == [12, 10, 8]
    assert result["spacing_mm_xyz"] == [1.5, 2.0, 2.5]
    assert result["units"] == {"rho": "percent", "t1": "ms", "t2": "ms"}
    for name in ("rho", "t1", "t2"):
        image = sitk.ReadImage(str(output / f"{name}.nii.gz"))
        assert image.GetSize() == (12, 10, 8)
        assert image.GetSpacing() == (1.5, 2.0, 2.5)
        assert np.any(sitk.GetArrayFromImage(image) > 0)
    assert json.loads((output / "phantom_config.json").read_text()) == result


def test_generate_refuses_overwrite_unless_requested(tmp_path):
    generate(tmp_path, size=(8, 8, 8))

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        generate(tmp_path, size=(8, 8, 8))

    generate(tmp_path, size=(8, 8, 8), overwrite=True)


def test_generate_configurable_two_layer_maps(tmp_path):
    output = tmp_path / "two-layer"
    result = generate(
        output, size=(24, 24, 24), spacing_mm=(2, 2, 2), phantom_type="two_layer",
        inner_radius_mm=5, outer_radius_mm=15,
        rho_inner_percent=125, rho_outer_percent=45,
        t1_inner_ms=1500, t1_outer_ms=700, t2_inner_ms=130, t2_outer_ms=60,
    )
    rho = sitk.GetArrayFromImage(sitk.ReadImage(str(output / "rho.nii.gz")))
    t1 = sitk.GetArrayFromImage(sitk.ReadImage(str(output / "t1.nii.gz")))
    t2 = sitk.GetArrayFromImage(sitk.ReadImage(str(output / "t2.nii.gz")))
    assert (rho[12, 12, 12], t1[12, 12, 12], t2[12, 12, 12]) == (125, 1500, 130)
    assert (rho[12, 12, 18], t1[12, 12, 18], t2[12, 12, 18]) == (45, 700, 60)
    assert rho[12, 12, 23] == t1[12, 12, 23] == t2[12, 12, 23] == 0
    assert result["phantom_type"] == "two_layer"
    assert result["geometry_mm"] == {"inner_radius": 5, "outer_radius": 15}
    assert result["tissue_values"]["inner"] == {"rho_percent": 125, "t1_ms": 1500, "t2_ms": 130}


def test_phantom_cli_accepts_two_layer_parameters(tmp_path, capsys):
    output = tmp_path / "cli"
    assert main([
        "--output", str(output), "--size", "16", "16", "16", "--spacing-mm", "2", "2", "2",
        "--phantom-type", "two-layer", "--inner-radius-mm", "4", "--outer-radius-mm", "10",
        "--rho-inner-percent", "120", "--rho-outer-percent", "50",
        "--t1-inner-ms", "1400", "--t1-outer-ms", "800",
        "--t2-inner-ms", "120", "--t2-outer-ms", "70",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["geometry_mm"] == {"inner_radius": 4.0, "outer_radius": 10.0}


def test_two_layer_radii_must_fit_the_physical_fov(tmp_path):
    with pytest.raises(ValueError, match="half the smallest FOV"):
        generate(tmp_path, size=(16, 16, 16), spacing_mm=(2, 2, 2),
                 phantom_type="two_layer", inner_radius_mm=4, outer_radius_mm=17)
