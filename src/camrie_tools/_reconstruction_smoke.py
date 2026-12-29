"""End-to-end reconstruction smoke test using a simple package phantom."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np


DEFAULT_JULIA_PROJECT = Path.home() / ".camrie" / "julia"


def run_reconstruction_smoke(output_dir: str, *, n_threads: Optional[int] = None, use_gpu: bool = False) -> dict[str, Any]:
    """Exercise the public pipeline with a 32-cubed asymmetric body and portable raw export."""
    import importlib.metadata
    import shutil
    import subprocess
    import sys
    import time
    import SimpleITK as sitk
    import camrie_tools
    from camrie_tools.pipeline import run_pipeline
    from camrie_tools.sequence import sequence_path

    started = time.perf_counter()
    package = Path(camrie_tools.__file__).resolve()
    repo = package.parents[2]
    project = repo/'pyproject.toml'
    if project.exists():
        import re
        version = re.search(r'^version\s*=\s*"([^"]+)"', project.read_text(), re.M).group(1)
        if package.parent != repo/'src'/'camrie_tools' or camrie_tools.__version__ != version:
            raise RuntimeError('package location/version differs from the source checkout')
    out = Path(output_dir).resolve()
    inputs = out/'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    z, y, x = np.meshgrid(*([np.arange(32)*2.-31.]*3), indexing='ij')
    rho = np.zeros((32,32,32), np.float32)
    rho[((x+8)/14)**2 + ((y-3)/19)**2 + (z/23)**2 < 1] = .7
    rho[(x-13)**2+(y+10)**2+(z-2)**2 < 8**2] = 1.2
    paths = {}
    for name, array in [('rho',rho), ('t1',np.full_like(rho,900)), ('t2',np.full_like(rho,80))]:
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((2.,2.,2.))
        image.SetOrigin((-31.,-31.,-31.))
        paths[name] = str(inputs/f'{name}.nii.gz')
        sitk.WriteImage(image, paths[name])
    sequence = inputs/'PD-Weighted_Spin_Echo.seq'
    shutil.copyfile(sequence_path(sequence.name), sequence)
    cases = []
    for name, reference, normal, slices in [('sequence_oblique','sequence',[.2,.1,1.],3),
                                            ('body_axial','body',[0.,0.,1.],1)]:
        destination = out/name
        result = run_pipeline(rho_path=paths['rho'], t1_path=paths['t1'], t2_path=paths['t2'],
            sequence_file=str(sequence), output_dir=str(destination),
            isocenter_mm=(0.,0.,0.), slice_normal=normal, num_slices=slices,
            isochromat_reference=reference, n_threads=n_threads, use_gpu=use_gpu,
            apply_hamming=False, save_complex=True, save_raw=True)
        magnitude_image = sitk.ReadImage(result.reconstruction_path)
        complex_image = sitk.ReadImage(result.complex_path)
        magnitude = sitk.GetArrayFromImage(magnitude_image)
        complex_data = sitk.GetArrayFromImage(complex_image)
        assert magnitude.shape == complex_data.shape == (slices,128,128), f'{name}: dimensions'
        assert np.isfinite(complex_data).all() and np.isfinite(magnitude).all(), f'{name}: finite values'
        assert magnitude.max() > 0, f'{name}: positive magnitude'
        np.testing.assert_array_equal(magnitude, abs(complex_data))
        for image in [magnitude_image, complex_image]:
            affine = np.eye(4)
            affine[:3,:3] = np.array(image.GetDirection()).reshape(3,3) @ np.diag(image.GetSpacing())
            affine[:3,3] = image.GetOrigin()
            np.testing.assert_allclose(affine, result.geometry.affine, rtol=0, atol=.001)
            for k in range(slices):
                center = image.TransformContinuousIndexToPhysicalPoint((63.5,63.5,float(k)))
                np.testing.assert_allclose(center, result.geometry.slice_center(k), rtol=0, atol=.001)
        # A fresh Python process is denied input-map/sequence reads and child processes.
        # Only the exported NPZ is needed; inherited filter=none and complex output must match.
        raw_output = destination/'from_raw'
        code = r"""
import os, sys
from camrie_tools.cli import main
from camrie_tools.pipeline import reconstruct_raw
blocked = os.path.normcase(os.path.abspath(sys.argv[1])) + os.sep
def audit(event, args):
    if event == 'subprocess.Popen':
        raise RuntimeError('raw reconstruction attempted an external process')
    if event == 'open' and isinstance(args[0], (str, bytes)):
        if os.path.normcase(os.path.abspath(os.fsdecode(args[0]))).startswith(blocked):
            raise RuntimeError('raw reconstruction attempted to read original inputs')
sys.addaudithook(audit)
raise SystemExit(main(['reconstruct','--raw',sys.argv[2],'--output-dir',sys.argv[3]]))
"""
        completed = subprocess.run([sys.executable,'-c',code,str(inputs),result.raw_path,str(raw_output)],
                                    capture_output=True,text=True)
        (destination/'raw_reconstruction.log').write_text(completed.stdout+completed.stderr)
        if completed.returncode:
            raise RuntimeError(f'{name}: independent raw reconstruction failed: {completed.stderr}')
        for filename in ['reconstruction.nii.gz','reconstruction_complex.nii.gz']:
            original = sitk.ReadImage(str(destination/filename))
            restored = sitk.ReadImage(str(raw_output/filename))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(original), sitk.GetArrayFromImage(restored))
            assert original.GetOrigin() == restored.GetOrigin() and original.GetDirection() == restored.GetDirection()
        cases.append({'name':name,'reference':reference,'slices':slices,'shape':list(magnitude.shape),
                      'peak':float(magnitude.max()),'raw_round_trip':'identical','output':str(destination)})
    summary = {'package':str(package),'version':importlib.metadata.version('camrie-tools'),
               'python':sys.executable,'cases':cases,'wall_seconds':time.perf_counter()-started}
    (out/'smoke_summary.json').write_text(json.dumps(summary,indent=2))
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Standalone real simulation, complex/raw export and independent reconstruction.')
    parser.add_argument('--output', required=True, help='directory for preserved smoke artifacts')
    parser.add_argument('--threads', type=int, default=None, help='Julia threads (default: all available cores)')
    parser.add_argument('--use-gpu', action='store_true', help='request GPU execution (default CPU)')
    args = parser.parse_args(argv)
    summary = run_reconstruction_smoke(args.output, n_threads=args.threads, use_gpu=args.use_gpu)
    print(json.dumps(summary,indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
