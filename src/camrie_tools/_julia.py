"""Install the pinned scientific Julia backend without updating matching environments."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from camrie_tools.simulation import resolve_julia_backend

DEFAULT_REPOSITORY_URL = 'https://github.com/cloudmrhub/KomaInterface.jl.git'
DEFAULT_BRANCH = 'af1084802c5a4afab3cae14ee8e15f23b6b9a3a6'  # immutable commit; historical constant name
KOMA_VERSION = '0.15.0'
INTERFACE_VERSION = '0.2.1'
# The versions the simulations were checked with; KomaMRI alone would accept newer ones.
KOMA_PACKAGES = {'KomaMRI':KOMA_VERSION,'KomaMRIBase':'0.15.2','KomaMRICore':'0.14.0','KomaMRIFiles':'0.12.0','KomaMRIPlots':'0.14.1'}
CUDA_VERSION = '6.2.0'
# KomaMRI's own precompile workload can crash the installation; CamrieWarmup replaces it.
NO_WORKLOAD = ('KomaMRI','KomaMRICore')
DEFAULT_PROJECT_DIR = Path.home()/'.camrie'/'julia'
WARMUP_PACKAGE = 'CamrieWarmup'

QUERY = '''import Pkg
println("CAMRIE_JULIA|", VERSION)
for (_, d) in Pkg.dependencies()
    if d.name in ("KomaMRI", "KomaMRIBase", "KomaMRICore", "KomaMRIFiles", "KomaMRIPlots", "KomaInterface", "CUDA")
        println("CAMRIE_DEP|", d.name, "|", d.version, "|", d.git_revision, "|", d.source)
    end
end
'''


def query_dependencies(project_dir=None, env=None):
    backend = resolve_julia_backend(env)
    project = Path(project_dir or backend.project).expanduser().resolve()
    result = subprocess.run([backend.executable, f'--project={project}', '--startup-file=no', '-e', QUERY],
                            capture_output=True, text=True, env=env, check=False)
    if result.returncode:
        raise RuntimeError('Julia dependency query failed: '+result.stderr.strip())
    deps = {}
    for line in result.stdout.splitlines():
        if line.startswith('CAMRIE_DEP|'):
            _, name, version, revision, source = line.split('|',4)
            deps[name] = {'version':version,'revision':revision,'source':source}
        elif line.startswith('CAMRIE_JULIA|'):
            deps['Julia'] = {'version':line.split('|',1)[1]}
    return deps


def matching_dependencies(deps, cpu=True):
    return (all(deps.get(name,{}).get('version') == version for name,version in KOMA_PACKAGES.items()) and
            deps.get('KomaInterface',{}).get('version') == INTERFACE_VERSION and
            deps.get('KomaInterface',{}).get('revision') == DEFAULT_BRANCH and
            (cpu or deps.get('CUDA',{}).get('version') == CUDA_VERSION))


def build_julia_command(project_dir=None, cpu=False):
    backend = resolve_julia_backend()
    project = Path(project_dir or backend.project).expanduser().resolve()
    versions = {**KOMA_PACKAGES, **({} if cpu else {'CUDA':CUDA_VERSION})}
    specs = [*(f'Pkg.PackageSpec(name="{name}", version="{version}")' for name,version in versions.items()),
             f'Pkg.PackageSpec(url="{DEFAULT_REPOSITORY_URL}", rev="{DEFAULT_BRANCH}")']
    expression = '; '.join(['import Pkg', f'Pkg.activate({json.dumps(str(project))})',
        'Pkg.add(['+', '.join(specs)+'])',
        'Pkg.instantiate()', 'Pkg.precompile()'])
    return [backend.executable,f'--project={project}','--startup-file=no','-e',expression]


def disable_workloads(project):
    """Switch KomaMRI's precompile workload off in ``LocalPreferences.toml``; settings which are there are kept."""
    path = Path(project)/'LocalPreferences.toml'
    text = path.read_text(encoding='utf-8') if path.is_file() else ''
    missing = [name for name in NO_WORKLOAD if f'[{name}]' not in text]
    if missing:
        text += ('\n' if text and not text.endswith('\n') else '')+''.join(f'[{name}]\nprecompile_workload = false\n' for name in missing)
        path.write_text(text,encoding='utf-8',newline='\n')


def build_warmup_command(project, package_dir):
    """Add the local CamrieWarmup package without upgrading the pinned direct dependencies, then precompile (runs its workload)."""
    expression = '; '.join(['import Pkg', f'Pkg.activate({json.dumps(str(project))})',
        f'Pkg.develop(path={json.dumps(str(package_dir))}; preserve=Pkg.PRESERVE_DIRECT)',
        'Pkg.add("PrecompileTools"; preserve=Pkg.PRESERVE_DIRECT)', 'Pkg.precompile()'])
    backend = resolve_julia_backend()
    return [backend.executable, f'--project={project}', '--startup-file=no', '-e', expression]


def source_fingerprint():
    """Hash of the bundled warm-up package, so a package update marks an installed cache as stale."""
    digest = hashlib.sha256()
    source = Path(__file__).parent / 'julia' / WARMUP_PACKAGE
    for path in sorted(p for p in source.rglob('*') if p.is_file()):
        digest.update(path.relative_to(source).as_posix().encode()+path.read_bytes())
    return digest.hexdigest()[:16]


def detect_hardware():
    """``cuda`` when an NVIDIA GPU is usable, ``metal`` on Apple Silicon, else ``cpu`` (the same rule on every OS)."""
    if shutil.which('nvidia-smi'):
        try:
            if subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True,timeout=30,check=False).stdout.strip():
                return 'cuda'
        except (OSError,subprocess.SubprocessError):
            pass
    if sys.platform=='darwin' and platform.machine()=='arm64':
        return 'metal'
    return 'cpu'


def _stamp_path(project):
    return Path(project)/WARMUP_PACKAGE/'.camrie_warmup.json'


def _expected_stamp(deps, cpu):
    return {'variant':'cpu' if cpu else 'cuda','julia':deps.get('Julia',{}).get('version'),
            'KomaMRI':deps.get('KomaMRI',{}).get('version'),'KomaInterface':deps.get('KomaInterface',{}).get('version'),
            'CUDA':None if cpu else deps.get('CUDA',{}).get('version'),'package':source_fingerprint()}


def warmup_status(project, deps):
    """``(state, reason)`` with state ``missing``, ``stale`` or ``ok``; the variant is the one that was installed."""
    path = _stamp_path(project)
    if not path.is_file():
        return 'missing','the warm-up cache was never installed'
    try:
        installed = json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        return 'stale','the warm-up record is unreadable'
    expected = _expected_stamp(deps, installed.get('variant')=='cpu')
    changed = [key for key in expected if installed.get(key)!=expected[key]]
    return ('stale','changed: '+', '.join(changed)) if changed else ('ok','')


def verify_warmup(project, env):
    """Load the cache in a fresh Julia process; the load fails or is slow when it cannot be used."""
    backend = resolve_julia_backend(env)
    started = time.time()
    result = subprocess.run([backend.executable,f'--project={project}','--startup-file=no','-e','using CamrieWarmup'],
                            capture_output=True,text=True,env=env,check=False)
    if result.returncode:
        raise RuntimeError('the warm-up package does not load: '+result.stderr.strip()[-300:])
    print(f'warm-up cache loads in {time.time()-started:.0f} s')


def install_warmup(project, env, cpu=False):
    """Cache the compiled Koma code (~3x faster Julia start) by precompiling a workload on the bundled sequence.

    Julia must later run with the same flags (the launch commands pass no ``-O`` option), or the cache is not used.
    Source lines tagged ``# [cuda]`` / ``# [cpu]`` are kept only for the matching installation.
    """
    source = Path(__file__).parent / 'julia' / WARMUP_PACKAGE
    package_dir = Path(project) / WARMUP_PACKAGE
    drop = '# [cpu]' if not cpu else '# [cuda]'
    for path in (p for p in source.rglob('*') if p.is_file()):
        target = package_dir / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [line for line in path.read_text(encoding='utf-8').splitlines(keepends=True) if drop not in line]
        text = ''.join(lines)
        if not target.exists() or target.read_text(encoding='utf-8') != text:  # unchanged files keep Julia's cache valid
            target.write_text(text, encoding='utf-8', newline='\n')
    env = dict(env, CAMRIE_WARMUP_SEQ=str(Path(__file__).parent / 'sequences' / 'PD-Weighted_Spin_Echo.seq'))
    print('Precompiling the warm-up workload (a few minutes, once)...')
    completed = subprocess.run(build_warmup_command(project, package_dir), env=env, check=False)
    if completed.returncode:
        raise RuntimeError(f'warm-up precompilation failed (exit {completed.returncode})')
    verify_warmup(project, env)
    _stamp_path(project).write_text(json.dumps(_expected_stamp(query_dependencies(project, env), cpu)), encoding='utf-8')


def doctor(project_dir=None, fix=False, cpu=None):
    """Report the hardware, the Julia backend and the warm-up cache; with ``fix`` install or rebuild the cache."""
    env = os.environ.copy()
    backend = resolve_julia_backend(env)
    project = Path(project_dir or backend.project).expanduser().resolve()
    hardware = detect_hardware()
    print(f'hardware: {hardware}\nJulia executable: {backend.executable}\nJulia project: {project}')
    try:
        deps = query_dependencies(project, env)
    except (OSError,RuntimeError) as exc:
        print(f'Julia backend not usable: {exc}\nfix: camrie-install-julia --auto --warmup',file=sys.stderr)
        return 1
    for name in ('Julia','KomaMRI','KomaInterface','CUDA'):
        print(f'{name}: {deps.get(name,{}).get("version","not installed")}')
    state, reason = warmup_status(project, deps)
    print(f'warm-up cache: {state}'+(f' ({reason})' if reason else ''))
    if state=='ok':
        return 0
    if not fix:
        print('fix: camrie doctor --fix   (or camrie-install-julia --auto --warmup)')
        return 1
    if cpu is None:
        cpu = hardware!='cuda' or 'CUDA' not in deps
    try:
        install_warmup(project, env, cpu)
    except (OSError,RuntimeError) as exc:
        print(str(exc),file=sys.stderr)
        return 1
    print('warm-up cache rebuilt')
    return 0


def install_julia_deps(project_dir=None, install_dir=None, cpu=False, warmup=False):
    env = os.environ.copy()
    if install_dir:
        env['JULIA_DEPOT_PATH'] = str(Path(install_dir).expanduser().resolve())
    backend = resolve_julia_backend(env)
    project = Path(project_dir or backend.project).expanduser().resolve()
    print(f'Julia executable: {backend.executable}\nJulia project: {project}')
    try:
        deps = query_dependencies(project, env)
        for name in ('Julia','KomaMRI','KomaInterface','CUDA'):
            if name in deps:
                print(f'{name}: {deps[name]}')
        if matching_dependencies(deps,cpu):
            print('no installation needed')
        else:
            project.mkdir(parents=True,exist_ok=True)
            disable_workloads(project)
            completed = subprocess.run(build_julia_command(project,cpu),env=env,check=False)
            if completed.returncode:
                raise RuntimeError(f'KomaMRI/KomaInterface installation failed (exit {completed.returncode})')
            deps = query_dependencies(project,env)
            if not matching_dependencies(deps,cpu):
                raise RuntimeError(f'installed KomaMRI/KomaInterface versions do not match pins: {deps}')
            print('Pinned Julia backend installed: '+json.dumps(deps))
        if warmup:
            install_warmup(project, env, cpu)
        return 0
    except (OSError,RuntimeError) as exc:
        print(str(exc),file=sys.stderr)
        return 1


def main(argv=None):
    parser=argparse.ArgumentParser(description='Install pinned KomaMRI/KomaInterface; matching installations are unchanged.')
    variant=parser.add_mutually_exclusive_group()
    variant.add_argument('--cpu',action='store_true',help='omit CUDA installation (default includes CUDA)')
    variant.add_argument('--gpu',action='store_true',help='include CUDA (the default)')
    variant.add_argument('--auto',action='store_true',help='include CUDA only when an NVIDIA GPU is detected')
    parser.add_argument('--warmup',action='store_true',help='also precompile the Koma workload so Julia starts much faster')
    parser.add_argument('--project-dir',default=None,help='Julia project (default: shared backend environment selection)')
    parser.add_argument('--install-dir',default=None,help='optional Julia depot directory')
    args=parser.parse_args(argv)
    cpu = args.cpu or (args.auto and detect_hardware()!='cuda')
    if args.auto:
        print(f'hardware detected: {detect_hardware()} -> {"CPU" if cpu else "GPU"} installation')
    return install_julia_deps(args.project_dir,args.install_dir,cpu,args.warmup)


if __name__=='__main__':
    raise SystemExit(main())
