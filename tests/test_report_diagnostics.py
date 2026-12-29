"""Independent image diagnostics for the preserved-baseline comparison."""
import json

import numpy as np
import SimpleITK as sitk

import regression_comparison as comparison


def test_diagnostics_compare_physical_grids_and_original_prescription(tmp_path, monkeypatch):
    old = sitk.GetImageFromArray(np.full((2, 5, 7), 2.0, dtype=np.float32))
    old.SetSpacing((2, 3, 4))
    new = sitk.GetImageFromArray(np.full((2, 5, 7), 6.0, dtype=np.float32))
    new.SetSpacing((2, 3, 4))
    new.SetOrigin((2, 0, 0))
    affine = np.diag([2.0, 3.0, 4.0, 1.0]); affine[0, 3] = 2
    geometry = dict(affine=affine.tolist(), matrix=[7, 5],
                    slice=dict(num_slices=2, thickness_mm=3, gap_mm=1))
    (tmp_path/'payload.json').write_text(json.dumps({'task': {'options': {'sequences': [{'geometry': geometry}]}}}))
    monkeypatch.setattr(comparison, 'read_image', lambda artifact: artifact['image'])
    artifacts = [{'image': old}, {'image': new, 'series_spec.json': {'slice_thickness_mm': 3}}]
    result = comparison.image_metrics(artifacts, tmp_path)
    assert result['grids_identical'] is False
    assert result['overlap_voxels'] == 60
    assert result['baseline_to_v2_scale'] == 3
    assert result['scaled_relative_l2'] == 0
    assert all(result['v2_prescription']['checks'].values())
    geometry['slice']['gap_mm'] = 2
    (tmp_path/'payload.json').write_text(json.dumps({'task': {'options': {'sequences': [{'geometry': geometry}]}}}))
    assert not comparison.image_metrics(artifacts, tmp_path)['v2_prescription']['checks']['slice_spacing']


def test_nonfinite_images_and_differing_input_fields_are_explicit(tmp_path, monkeypatch):
    old = sitk.GetImageFromArray(np.ones((2, 3, 4), dtype=np.float32))
    values = np.ones((2, 3, 4), dtype=np.float32); values[0, 0, 0] = np.nan
    new = sitk.GetImageFromArray(values)
    monkeypatch.setattr(comparison, 'read_image', lambda artifact: artifact['image'])
    result = comparison.image_metrics([{'image': old}, {'image': new}], tmp_path)
    assert result['quality']['v2']['nonfinite_voxels'] == 1
    assert result['numerical_comparison'] == 'unavailable: nonfinite image values'
    changes = comparison.input_differences({'geometry': {'matrix': [7, 5]}}, {'geometry': {'matrix': [7, 9]}})
    assert changes == [{'path': '$.geometry.matrix[1]', 'baseline': 5, 'v2': 9}]
