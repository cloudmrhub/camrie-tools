"""Portable NPZ acquisition data. No pickle, sequence reader or simulation dependency."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from camrie_tools.errors import ReconstructionError
from camrie_tools.geometry import build_acquisition_geometry

FORMAT_VERSION = 1


def save(path, *, signal, k, t_adc, geometry, events, encoding, sequence_sha256, resolved,
         empty_slices=(), readout=None):
    """Save receiver-demodulated complex signal in [slice, profile, sample] order ([coil, ...] with receive coils)."""
    signal = np.asarray(signal)
    np_, ns = signal.shape[-2:]
    metadata = dict(geometry=geometry.to_dict(), events=events, resolved_configuration=resolved,
                    trajectory_source='k', receiver_phase='applied_once_by_KomaMRI', empty_slices=list(empty_slices),
                    readout=dict(readout or {}))
    arrays = dict(format_version=np.int64(FORMAT_VERSION), signal=signal, k=np.asarray(k), t_adc=np.asarray(t_adc),
                  profile_index=np.repeat(np.arange(np_), ns), sample_index=np.tile(np.arange(ns), np_),
                  affines=np.stack([geometry.slice_affine(i) for i in range(geometry.num_slices)]),
                  oversampling=np.float64(ns / geometry.matrix[1]), sequence_sha256=np.str_(sequence_sha256),
                  sample_count_ratio=np.float64(ns / geometry.matrix[1]),
                  encoding=np.str_(json.dumps(encoding)), metadata=np.str_(json.dumps(metadata)))
    path = Path(path)
    tmp = path.with_suffix('.tmp.npz')
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return str(path)


def load(path):
    """Validate the self-contained archive before any output is created; return arrays, metadata, geometry."""
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {'format_version', 'signal', 'k', 't_adc', 'affines', 'profile_index', 'sample_index',
                        'oversampling', 'sequence_sha256', 'encoding', 'metadata'}
            missing = required - set(data.files)
            if missing:
                raise ValueError(f'missing content: {sorted(missing)}')
            a = {key: data[key] for key in required}
            if 'sample_count_ratio' in data.files:
                a['sample_count_ratio'] = data['sample_count_ratio']
        if a['format_version'].shape != () or a['format_version'].item() != FORMAT_VERSION:
            raise ValueError('unsupported format_version')
        m = json.loads(str(a['metadata'].item()))
        encoding = json.loads(str(a['encoding'].item()))
        if m['trajectory_source'] != 'k' or m['receiver_phase'] != 'applied_once_by_KomaMRI':
            raise ValueError('unsupported trajectory source or receiver-phase convention')
        g = m['geometry']
        geometry = build_acquisition_geometry(matrix=g['matrix'], fov_mm=g['fov_mm'],
                    slice_thickness_mm=g['slice_thickness_mm'],
                    slice_gap_mm=g['slice_spacing_mm'] - g['slice_thickness_mm'],
                    num_slices=g['num_slices'], affine=g['affine'])
        s = a['signal']
        if s.ndim not in (3, 4) or not np.iscomplexobj(s) or min(s.shape) < 1 or not np.isfinite(s).all():
            raise ValueError('signal must be finite complex [slice, profile, sample] or [coil, slice, profile, sample]')
        if s.shape[-3] != geometry.num_slices:
            raise ValueError('signal slice count differs from AcquisitionGeometry')
        nprofiles, nsamples = s.shape[-2:]
        if a['k'].shape != (nprofiles, nsamples, 3) or not np.isfinite(a['k']).all():
            raise ValueError('k shape or finite values do not match signal')
        if a['t_adc'].shape != (nprofiles * nsamples,) or not np.isfinite(a['t_adc']).all():
            raise ValueError('t_adc shape or finite values do not match signal')
        if np.any(np.diff(a['t_adc']) <= 0):
            raise ValueError('t_adc must increase in acquisition order')
        expected = np.stack([geometry.slice_affine(i) for i in range(geometry.num_slices)])
        if a['affines'].shape != expected.shape or not np.array_equal(a['affines'], expected):
            raise ValueError('affines differ from AcquisitionGeometry')
        if not np.array_equal(a['profile_index'], np.repeat(np.arange(nprofiles), nsamples)) or \
                not np.array_equal(a['sample_index'], np.tile(np.arange(nsamples), nprofiles)):
            raise ValueError('explicit sample ordering differs from profile-major signal')
        if a['oversampling'].shape != () or a['oversampling'].item() != nsamples / geometry.matrix[1]:
            raise ValueError('oversampling differs from sample count')
        if 'sample_count_ratio' in a:
            ratio = a['sample_count_ratio']
            if ratio.shape != () or ratio.item() != nsamples / geometry.matrix[1]:
                raise ValueError('sample_count_ratio differs from sample count')
        if not isinstance(m['events'], list) or not isinstance(encoding, dict):
            raise ValueError('events/encoding metadata is malformed')
        if 'readout' in m and not isinstance(m['readout'], dict):
            raise ValueError('readout metadata must be an object')
        resolved = m['resolved_configuration']
        if not isinstance(resolved, dict):
            raise ValueError('resolved_configuration must be an object')
        for section in ('reconstruction', 'output'):
            if section in resolved and not isinstance(resolved[section], dict):
                raise ValueError(f'resolved_configuration.{section} must be an object')
        saved_complex = resolved.get('output', {}).get('save_complex', False)
        if not isinstance(saved_complex, bool):
            raise ValueError('resolved_configuration.output.save_complex must be boolean')
        empty = m['empty_slices']
        if not isinstance(empty, list) or any(type(i) is not int or not 0 <= i < s.shape[-3] for i in empty):
            raise ValueError('empty_slices must contain valid slice indices')
        if len(set(empty)) != len(empty) or any(np.any(s[..., i, :, :] != 0) for i in empty):
            raise ValueError('empty_slices disagrees with signal')
        return a, m, geometry
    except Exception as exc:
        raise ReconstructionError(f'{path}: invalid Raw_Data_File: {exc}') from exc
