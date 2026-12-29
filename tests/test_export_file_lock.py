"""Transient Windows locks must not lose validated exports or hide permanent failures."""
import numpy as np
import pytest
import SimpleITK as sitk
from camrie_tools import geometry as geo


@pytest.mark.parametrize('failures,winerror', [(2, 32), (2, 5), (20, 32), (1, None)])
def test_atomic_export_handles_only_bounded_windows_locks(tmp_path, monkeypatch, failures, winerror):
    target = tmp_path/'image.nii.gz'
    target.write_bytes(b'original output')
    replace = geo.os.replace
    calls = []
    delays = []
    error = PermissionError('replacement blocked')
    if winerror is not None:
        error.winerror = winerror
    def blocked(source, destination):
        calls.append((source, destination))
        if len(calls) <= failures:
            assert target.read_bytes() == b'original output'
            raise error
        return replace(source, destination)
    monkeypatch.setattr(geo.os, 'replace', blocked)
    monkeypatch.setattr(geo.time, 'sleep', delays.append)
    g = geo.AcquisitionGeometry((2, 3), (3., 2.), 1., 1., 1, np.eye(4))
    volume = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    if winerror is None or failures >= 6:
        with pytest.raises(PermissionError) as caught:
            geo.write_nifti(volume, g, target)
        assert caught.value is error
        assert target.read_bytes() == b'original output'
        assert len(calls) == (1 if winerror is None else 6)
    else:
        geo.write_nifti(volume, g, target)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(target))), volume)
        assert len(calls) == failures + 1
    assert len(delays) == len(calls)-1
    assert sum(delays) < .31 or sum(delays) == pytest.approx(.31, abs=1e-15)
    assert not (tmp_path/'image.tmp.nii.gz').exists()
