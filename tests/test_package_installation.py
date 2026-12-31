"""Package resources and installer behavior, including a strictly non-mutating matching install."""
from pathlib import Path
from unittest import mock
import pytest
from camrie_tools import _julia
from camrie_tools.simulation import resolve_julia_backend, simulate_batch_path
from camrie_tools.sequence import sequence_path


def test_package_resources():
    assert Path(simulate_batch_path()).is_file()
    assert Path(sequence_path()).suffix == '.seq'
    assert Path(sequence_path()).is_file()


def test_installer_command_pins_both_packages_and_uses_shared_backend(tmp_path):
    command = _julia.build_julia_command(tmp_path,cpu=True)
    assert command[0] == resolve_julia_backend().executable
    assert f'--project={tmp_path.resolve()}' in command
    for name,version in _julia.KOMA_PACKAGES.items():
        assert f'name="{name}", version="{version}"' in command[-1]
    assert _julia.DEFAULT_BRANCH in command[-1]
    assert 'Pkg.update' not in command[-1] and 'CUDA' not in command[-1]
    assert f'name="CUDA", version="{_julia.CUDA_VERSION}"' in _julia.build_julia_command(tmp_path,cpu=False)[-1]


def test_workload_preferences_keep_existing_settings(tmp_path):
    path = tmp_path/'LocalPreferences.toml'
    path.write_text('[CUDA_Runtime_jll]\nversion = "12.6"')
    _julia.disable_workloads(tmp_path)
    first = path.read_text()
    _julia.disable_workloads(tmp_path)
    assert path.read_text() == first and first.startswith('[CUDA_Runtime_jll]\nversion = "12.6"\n')
    assert first.count('precompile_workload = false') == 2


def test_another_version_of_a_pinned_package_does_not_match():
    deps = {**{name:{'version':version} for name,version in _julia.KOMA_PACKAGES.items()},
            'KomaInterface':{'version':_julia.INTERFACE_VERSION,'revision':_julia.DEFAULT_BRANCH},'CUDA':{'version':'6.4.2'}}
    assert _julia.matching_dependencies(deps,cpu=True) and not _julia.matching_dependencies(deps,cpu=False)
    assert not _julia.matching_dependencies({**deps,'KomaMRICore':{'version':'0.14.1'}},cpu=True)


def test_matching_install_does_not_run_package_manager_or_change_files(tmp_path):
    manifest = tmp_path/'Manifest.toml'
    manifest.write_text('preserved')
    deps={**{name:{'version':version} for name,version in _julia.KOMA_PACKAGES.items()},
          'KomaInterface':{'version':_julia.INTERFACE_VERSION,'revision':_julia.DEFAULT_BRANCH}}
    with mock.patch.object(_julia,'query_dependencies',return_value=deps), \
         mock.patch.object(_julia.subprocess,'run',side_effect=AssertionError('package mutation')):
        assert _julia.install_julia_deps(tmp_path,cpu=True)==0
    assert manifest.read_text()=='preserved'
    assert list(tmp_path.iterdir())==[manifest]


@pytest.mark.parametrize('cpu',[False,True])
def test_warmup_package_is_written_for_the_installation_type(tmp_path,cpu):
    with mock.patch.object(_julia.subprocess,'run',return_value=mock.Mock(returncode=0)) as run, \
         mock.patch.object(_julia,'verify_warmup'), \
         mock.patch.object(_julia,'query_dependencies',return_value=DEPS):
        _julia.install_warmup(tmp_path,{},cpu)
    sources = (tmp_path/'CamrieWarmup'/'src'/'CamrieWarmup.jl').read_text(encoding='utf-8')
    project = (tmp_path/'CamrieWarmup'/'Project.toml').read_text(encoding='utf-8')
    assert ('CUDA' in project) is (not cpu)
    assert ('using CUDA' in sources) is (not cpu)
    assert ('run_workload(seq_path) ' in sources) is cpu
    assert 'PRESERVE_DIRECT' in run.call_args[0][0][-1]
    assert run.call_args[1]['env']['CAMRIE_WARMUP_SEQ'].endswith('PD-Weighted_Spin_Echo.seq')
    assert _julia.warmup_status(tmp_path,DEPS)==('ok','')


DEPS={'Julia':{'version':'1.12.6'},'KomaMRI':{'version':'0.15.0'},'KomaInterface':{'version':'0.2.1'},'CUDA':{'version':'6.2.0'}}


def test_warmup_status_reports_missing_and_stale(tmp_path):
    assert _julia.warmup_status(tmp_path,DEPS)[0]=='missing'
    with mock.patch.object(_julia.subprocess,'run',return_value=mock.Mock(returncode=0)), \
         mock.patch.object(_julia,'verify_warmup'), mock.patch.object(_julia,'query_dependencies',return_value=DEPS):
        _julia.install_warmup(tmp_path,{},False)
    newer = dict(DEPS,Julia={'version':'1.13.0'})
    state,reason = _julia.warmup_status(tmp_path,newer)
    assert state=='stale' and 'julia' in reason


@pytest.mark.parametrize('nvidia,system,machine,expected',[('cuda','Linux','x86_64','cuda'),(None,'darwin','arm64','metal'),
                                                          (None,'Linux','x86_64','cpu')])
def test_detect_hardware(nvidia,system,machine,expected):
    out = mock.Mock(stdout='GPU 0: NVIDIA')
    with mock.patch.object(_julia.shutil,'which',return_value='nvidia-smi' if nvidia else None), \
         mock.patch.object(_julia.subprocess,'run',return_value=out), \
         mock.patch.object(_julia.sys,'platform',system.lower()), mock.patch.object(_julia.platform,'machine',return_value=machine):
        assert _julia.detect_hardware()==expected


def test_auto_installs_the_cpu_variant_without_an_nvidia_gpu():
    with mock.patch.object(_julia,'detect_hardware',return_value='cpu'), \
         mock.patch.object(_julia,'install_julia_deps',return_value=0) as install:
        assert _julia.main(['--auto','--warmup'])==0
    assert install.call_args[0][2] is True and install.call_args[0][3] is True


@pytest.mark.parametrize('option',['--branch','--update'])
def test_installer_rejects_unpinned_overrides(option):
    with pytest.raises(SystemExit) as exc:
        _julia.main([option,'main'])
    assert exc.value.code==2
