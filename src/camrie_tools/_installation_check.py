"""Read-only package and pinned backend installation diagnostics."""
from __future__ import annotations
import argparse
import importlib
import re
from importlib import metadata
from pathlib import Path
import subprocess
import sys
from camrie_tools.simulation import resolve_julia_backend, simulate_batch_path
from camrie_tools._julia import query_dependencies, matching_dependencies

PYTHON_DEPENDENCIES=('numpy','scipy','SimpleITK','h5py','pypulseq','matplotlib','yaml')

def main(argv=None):
    parser=argparse.ArgumentParser(description='Report Python/package/Julia locations and verify pinned scientific dependencies.')
    parser.add_argument('--cpu',action='store_true',help='skip CUDA import check')
    parser.add_argument('--project-dir',default=None,help='Julia project (default: shared backend environment selection)')
    args=parser.parse_args(argv)
    errors=[]
    import camrie_tools
    print(f'Python: {sys.executable}\ncamrie_tools: {camrie_tools.__file__}\nVersion: {metadata.version("camrie-tools")}')
    project_file = Path(camrie_tools.__file__).resolve().parents[2]/'pyproject.toml'
    if project_file.is_file():
        declared = re.search(r'^version\s*=\s*"([^"]+)"', project_file.read_text(), re.M)
        if declared is None or declared.group(1) != metadata.version('camrie-tools'):
            errors.append('camrie-tools metadata version differs from pyproject.toml')
    for name in PYTHON_DEPENDENCIES:
        try:
            importlib.import_module(name)
        except ImportError as exc:
            errors.append(f'{name}: not found ({exc})')
    if not Path(simulate_batch_path()).is_file():
        errors.append('bundled simulate_batch.jl: not found')
    backend=resolve_julia_backend()
    project=Path(args.project_dir or backend.project).expanduser().resolve()
    print(f'Julia executable: {backend.executable}\nJulia project: {project}')
    try:
        deps=query_dependencies(project)
        for name in ('Julia','KomaMRI','KomaInterface'):
            print(f'{name}: {deps.get(name,"not found")}')
        if not matching_dependencies(deps,args.cpu):
            errors.append('KomaMRI/KomaInterface/CUDA: missing or pinned version mismatch')
        expression='using KomaInterface; println("KomaInterface import OK")'
        if not args.cpu:
            expression+='; using CUDA; println("CUDA functional: ", CUDA.functional())'
        result=subprocess.run([backend.executable,f'--project={project}','--startup-file=no','-e',expression],
                              capture_output=True,text=True,check=False)
        print(result.stdout.strip())
        if result.returncode:
            errors.append('Julia imports failed: '+result.stderr.strip())
    except (OSError,RuntimeError) as exc:
        errors.append(f'Julia/backend: not found ({exc})')
    for error in errors:
        print(error,file=sys.stderr)
    if not errors:
        print('CAMRIE installation check passed.')
    return 1 if errors else 0

if __name__=='__main__':
    raise SystemExit(main())
