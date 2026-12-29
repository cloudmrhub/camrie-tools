"""Read-only comparison of preserved orientation-suite results; never changes scoring thresholds.

Run this validation utility with --baseline RESULTS --v2 RESULTS --baseline-runs CASES
--v2-runs CASES --out NEW_DIRECTORY. Scientific validation remains in camrie-tools.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import SimpleITK as sitk

from camrie_tools.configuration import LEGACY_PARAMETERS


def read_results(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not isinstance(r.get('id'), str) for r in rows):
        raise ValueError(f'{path}: expected result objects with string ids')
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{path}: duplicate case ids')
    return {r['id']: r for r in rows}


def without_legacy(value):
    if isinstance(value, dict):
        return {k: without_legacy(v) for k, v in value.items() if k.lower() not in LEGACY_PARAMETERS}
    if isinstance(value, list):
        return [without_legacy(v) for v in value]
    return value


def input_differences(before, after, path='$'):
    """Describe differing fields without changing either input or its scientific values."""
    if isinstance(before, dict) and isinstance(after, dict):
        changes = []
        for key in sorted(set(before) | set(after)):
            if key not in before or key not in after:
                changes.append(dict(path=f'{path}.{key}', baseline=before.get(key), v2=after.get(key),
                                    missing_from='baseline' if key not in before else 'v2'))
            else:
                changes.extend(input_differences(before[key], after[key], f'{path}.{key}'))
        return changes
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [change for i, (a, b) in enumerate(zip(before, after))
                for change in input_differences(a, b, f'{path}[{i}]')]
    return [] if before == after else [dict(path=path, baseline=before, v2=after)]


def classify(before, after, comparable=True):
    if before is None:
        return 'additional'
    if after is None:
        return 'missing'
    if not comparable:
        return 'not comparable'
    if 'UnsupportedAcquisitionError' in str(after.get('error', '')):
        reason = str(after['error']).split('UnsupportedAcquisitionError', 1)[1].lstrip(': ').strip()
        return 'unsupported' if reason else 'regression'
    if str(after.get('verdict', '')).lower() == 'unsupported':
        return 'regression'  # no named capability error: never silently waive it
    old, new = before.get('verdict') == 'PASS', after.get('verdict') == 'PASS'
    if old and not new:
        return 'regression'
    if new and not old:
        return 'improvement'
    return 'unchanged'


def artifact_info(case_dir):
    status_file = case_dir/'status.json'
    if not status_file.exists():
        return {}
    status = json.loads(status_file.read_text(encoding='utf-8-sig'))
    path = status.get('zip')
    if not path or not Path(path).is_file():
        return {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        info = {}
        for name in ('sequence_report.json', 'series_spec.json', 'camrie_manifest.json'):
            if name in names:
                info[name] = json.loads(archive.read(name))
        info['zip'] = path
        return info


def rounded(value):
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def read_image(artifact):
    if not artifact.get('zip'):
        return None
    with zipfile.ZipFile(artifact['zip']) as archive:
        key = 'data/reconstruction.nii.gz'
        if key not in archive.namelist():
            return None
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'image.nii.gz'
            path.write_bytes(archive.read(key))
            return sitk.ReadImage(str(path))


def image_metrics(artifacts, case_dir):
    """Diagnostic comparison in physical space; never feeds the suite verdict."""
    old, new = map(read_image, artifacts)
    if old is None or new is None:
        return {'available': False}
    quality = {}
    for label, image in [('baseline', old), ('v2', new)]:
        values = sitk.GetArrayFromImage(image)
        quality[label] = dict(nonfinite_voxels=int((~np.isfinite(values)).sum()),
                              empty=not bool(np.any(values[np.isfinite(values)])))
    if any(item['nonfinite_voxels'] for item in quality.values()):
        return dict(available=True, quality=quality, numerical_comparison='unavailable: nonfinite image values')
    same = all(getattr(old, name)() == getattr(new, name)() for name in
               ('GetSize', 'GetOrigin', 'GetDirection', 'GetSpacing'))
    baseline = old if same else sitk.Resample(old, new, sitk.Transform(), sitk.sitkLinear, 0.0)
    a = sitk.GetArrayFromImage(baseline).astype(float)
    b = sitk.GetArrayFromImage(new).astype(float)
    support = sitk.Image(old.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(old)
    mask = sitk.GetArrayFromImage(sitk.Resample(support, new, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
    x, y = a[mask], b[mask]
    scale = float(x @ y / (x @ x)) if np.any(x) else None
    denom = float(np.linalg.norm(y))
    metrics = dict(available=True, quality=quality, grids_identical=same, common_grid='v2 acquisition LPS grid',
                   overlap_voxels=int(mask.sum()), baseline_to_v2_scale=scale,
                   relative_l2=float(np.linalg.norm(y-x)/denom) if denom else None,
                   scaled_relative_l2=float(np.linalg.norm(y-scale*x)/denom) if denom and scale is not None else None)
    payload = json.loads((case_dir/'payload.json').read_text(encoding='utf-8-sig'))
    sequences = payload.get('task', {}).get('options', {}).get('sequences', [])
    if sequences and sequences[0].get('geometry', {}).get('affine'):
        prescribed = sequences[0]['geometry']
        expected_affine = np.asarray(prescribed['affine'], dtype=float)
        actual_affine = np.eye(4)
        actual_affine[:3, :3] = np.array(new.GetDirection()).reshape(3, 3) * new.GetSpacing()
        actual_affine[:3, 3] = new.GetOrigin()
        expected_size = list(prescribed['matrix']) + [prescribed['slice']['num_slices']]
        spec = artifacts[1].get('series_spec.json', {})
        thickness = prescribed['slice']['thickness_mm']
        spacing = thickness + prescribed['slice'].get('gap_mm', 0.0)
        checks = dict(dimensions=list(new.GetSize()) == expected_size,
                      affine=bool(np.allclose(actual_affine, expected_affine, atol=1e-3, rtol=0)),
                      slice_spacing=abs(new.GetSpacing()[2]-spacing) <= 1e-3,
                      slice_thickness=spec.get('slice_thickness_mm') is not None and
                                      abs(spec['slice_thickness_mm']-thickness) <= 1e-3)
        metrics['v2_prescription'] = dict(checks=checks, expected_size=expected_size,
                                        actual_size=list(new.GetSize()),
                                        affine_max_abs_error_mm=float(np.max(np.abs(actual_affine-expected_affine))))
    descriptor = payload.get('task', {}).get('options', {}).get('bodymodel', {})
    directory = descriptor.get('local_path') or descriptor.get('options', {}).get('local_path')
    rho_path = Path(directory)/'rho.nii.gz' if directory else None
    if rho_path and rho_path.is_file():
        rho = sitk.ReadImage(str(rho_path))
        labels = sitk.GetArrayFromImage(sitk.Resample(rho, new, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0))
        levels = []
        for level in np.unique(labels):
            selected = (labels == level) & mask
            if level > 0 and selected.sum() >= 50:
                levels.append(dict(rho=float(level), voxels=int(selected.sum()),
                                   baseline_mean=float(a[selected].mean()), v2_mean=float(b[selected].mean())))
        metrics['contrast_by_rho'] = levels
        metrics['baseline_contrast_order'] = [r['rho'] for r in sorted(levels,key=lambda r:r['baseline_mean'])]
        metrics['v2_contrast_order'] = [r['rho'] for r in sorted(levels,key=lambda r:r['v2_mean'])]
    return metrics


def compare(baseline, v2, baseline_runs, v2_runs, out):
    baseline, v2, baseline_runs, v2_runs, out = map(lambda p: Path(p).resolve(),
                                                 (baseline, v2, baseline_runs, v2_runs, out))
    if out.exists():
        raise ValueError(f'output already exists: {out}')
    for protected in (baseline.parent, v2.parent, baseline_runs, v2_runs):
        if out == protected or protected in out.parents:
            raise ValueError(f'output must be outside input/run locations: {out}')
    old, new = read_results(baseline), read_results(v2)
    rows = []
    for identity in sorted(set(old) | set(new)):
        before, after = old.get(identity), new.get(identity)
        flags = []
        differences = {}
        permitted_differences = {}
        comparable = True
        artifacts = []
        for run in (baseline_runs, v2_runs):
            artifacts.append(artifact_info(run/identity))
        if before and after:
            for name in ('case.json', 'payload.json'):
                paths = [r/identity/name for r in (baseline_runs, v2_runs)]
                if not all(p.is_file() for p in paths):
                    flags.append(f'{name}: missing comparison evidence')
                    comparable = False
                else:
                    inputs = [json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
                    changes = input_differences(*(without_legacy(value) for value in inputs))
                    all_changes = input_differences(*inputs)
                    permitted_differences[name] = [c for c in all_changes if c not in changes]
                    if changes:
                        differences[name] = changes
                        flags.append(f'{name}: inputs differ beyond removed legacy parameters')
                        comparable = False
        sequence = [a.get('sequence_report.json', {}) for a in artifacts]
        if sequence[0].get('mode') not in (None, 'native'):
            flags.append('baseline reports a modified sequence; no direct numerical equivalence claimed')
            comparable = False
        hashes = [s.get('sha256') for s in sequence]
        if all(hashes) and hashes[0] != hashes[1]:
            flags.append('sequence checksums differ')
            comparable = False
        if not hashes[0]:
            flags.append('baseline ZIP lacks sequence SHA256; see preserved external input inventory')
        if before and after and before.get('result_size') != after.get('result_size'):
            flags.append('output grids differ; suite metrics remain evaluated in physical space')
        classification = classify(before, after, comparable)
        if classification == 'unsupported' and before.get('verdict') == 'PASS':
            flags.append('previously passed v1; now explicitly unsupported; retained in totals')
        elapsed_before, elapsed_after = (before or {}).get('seconds'), (after or {}).get('seconds')
        delta = elapsed_after-elapsed_before if comparable and elapsed_before is not None and elapsed_after is not None else None
        metrics = image_metrics(artifacts, v2_runs/identity) if before and after else {'available': False}
        if before and after and before.get('best_variant') != after.get('best_variant') and metrics['available']:
            flags.append('best orientation variant changed; inspect preserved suite scores and overlays')
        if metrics.get('baseline_contrast_order') != metrics.get('v2_contrast_order'):
            flags.append('tissue contrast order changed; diagnostic only, inspect sequence contrast')
        for name, passed in metrics.get('v2_prescription', {}).get('checks', {}).items():
            if not passed:
                flags.append(f'v2 geometry differs from original prescription: {name}')
        for label, quality in metrics.get('quality', {}).items():
            if quality['nonfinite_voxels']:
                flags.append(f'{label}: {quality["nonfinite_voxels"]} nonfinite image voxels')
            if quality['empty']:
                flags.append(f'{label}: image has no finite nonzero values')
        rows.append(dict(id=identity, tier=(after or before).get('tier'), classification=classification,
                         flags=flags, baseline=before, v2=after, sequence_sha256=hashes,
                         input_differences=differences, permitted_payload_changes=permitted_differences, image_metrics=metrics,
                         seconds_delta=delta, percent_delta=100*delta/elapsed_before if delta is not None and elapsed_before else None))
    summary = dict(counts=dict(Counter(r['classification'] for r in rows)),
                   tiers={tier: dict(Counter(r['classification'] for r in rows if r['tier'] == tier))
                          for tier in sorted({r['tier'] for r in rows})}, cases=rows,
                   input_hashes={label:hashlib.sha256(path.read_bytes()).hexdigest()
                                 for label,path in [('baseline',baseline),('v2',v2)]},
                   scoring='Original orientation-suite verdicts and physical-space metrics; thresholds unchanged.')
    summary['diagnostics'] = {
        'preexisting_failure': [r['id'] for r in rows if r['baseline'] and r['baseline'].get('verdict') != 'PASS'],
        'v2_regression': [r['id'] for r in rows if r['classification'] == 'regression'],
        'no_baseline': [r['id'] for r in rows if r['baseline'] is None],
        'previously_passed_now_unsupported': [r['id'] for r in rows if r['classification'] == 'unsupported' and r['baseline'].get('verdict') == 'PASS'],
    }
    out.mkdir(parents=True)
    (out/'comparison.json').write_text(json.dumps(rounded(summary),sort_keys=True,indent=2)+'\n',encoding='utf-8')
    table=[]
    for row in rows:
        pictures=[]
        scores = {label: {key: (row[label] or {}).get(key) for key in
                         ('dice_as_written', 'dice_best', 'best_variant', 'corr_as_written', 'placement', 'seconds', 'margin')}
                  for label in ('baseline', 'v2')}
        for label in ('baseline', 'v2'):
            result = row[label] or {}
            variants = result.get('variants', {})
            if 'as written' in variants:
                scores[label]['margin'] = variants['as written']['dice'] - max(
                    (v['dice'] for k, v in variants.items() if k != 'as written'), default=0)
        scores['runtime_difference'] = dict(seconds=row['seconds_delta'], percent=row['percent_delta'])
        for label, run in [('baseline',baseline_runs),('v2',v2_runs)]:
            overlay=run.parent/'report'/'img'/f"{row['id']}_overlay.png"
            if overlay.is_file():
                name=f"{label}_{row['id']}_overlay.png"
                shutil.copyfile(overlay,out/name)
                pictures.append(f'<figure><img loading="lazy" width="420" src="{html.escape(name)}"><figcaption>{label}</figcaption></figure>')
        table.append('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in
            [row['id'],row['tier'],row['classification'],(row['baseline'] or {}).get('verdict'),
             (row['v2'] or {}).get('verdict'),(row['v2'] or {}).get('error'),'; '.join(row['flags']),
             json.dumps(rounded(scores),sort_keys=True),
             json.dumps(rounded(row['image_metrics']),sort_keys=True)])+
             '<td>'+''.join(pictures)+'</td></tr>')
    document='<!doctype html><meta charset="utf-8"><title>CAMRIE v2 regression</title><style>body{font:14px system-ui}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}table{border-collapse:collapse}figure{margin:0}</style>'
    document+='<h1>CAMRIE v2 preserved-baseline comparison</h1><p>'+html.escape(json.dumps(summary['counts']))+'</p>'
    document+='<p><strong>Historical orientation diagnostics:</strong> baseline flip variants and legacy readout-sign/phase-flip descriptions record v1 behavior. They are not v2 reconstruction settings or correction instructions. Best-variant scores are diagnostic comparisons only; v2 uses the unmodified native trajectory and performs no empirical orientation flips.</p>'
    document+='<p>'+html.escape(summary['scoring'])+'</p><table><tr><th>Case</th><th>Tier</th><th>Classification</th><th>Baseline</th><th>v2</th><th>Error</th><th>Evidence limits</th><th>Original scores, placement and runtime</th><th>Physical-space diagnostics</th><th>Preserved overlays</th></tr>'+''.join(table)+'</table>'
    (out/'regression_report_v2.html').write_text(document,encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','v2','baseline-runs','v2-runs','out'):
        parser.add_argument('--'+name,required=True)
    try:
        summary=compare(**vars(parser.parse_args()))
    except (OSError,ValueError,zipfile.BadZipFile) as exc:
        parser.exit(1,str(exc)+'\n')
    print(json.dumps(summary['counts'],sort_keys=True))


if __name__=='__main__':
    main()
