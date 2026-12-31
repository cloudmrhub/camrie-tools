"""
CamrieWarmup: no functionality, only a precompile workload.

Loading it before KomaInterface makes Julia cache the compiled code of ``read_seq``, ``get_kspace`` and ``simulate`` so a new
Julia process does not compile them again. The workload runs once while the package is precompiled
(``camrie-install-julia --warmup``) on the sequence named by ``CAMRIE_WARMUP_SEQ``; without it nothing is precompiled.
CUDA must be a hard dependency (a weak-dependency extension was measured to lose most of the speed-up). The installer keeps
the lines marked ``# [cuda]`` for GPU installations and the lines marked ``# [cpu]`` for CPU-only ones.
"""
module CamrieWarmup

using PrecompileTools
import KomaInterface
using CUDA # [cuda]
const Koma = KomaInterface.KomaMRI

function warmup_phantom(n = 64)
    x = collect(range(-0.01, 0.01; length = n))
    return Koma.Phantom(; name = "warmup", x = x, ρ = ones(n), T1 = fill(1.0, n), T2 = fill(0.1, n))
end

function run_workload(seq_path::AbstractString; gpu::Bool = false)
    seq = KomaInterface.read_seq(seq_path)
    Koma.get_kspace(seq)
    Koma.get_adc_sampling_times(seq)
    Koma.get_adc_phase_compensation(seq)
    sim_params = Koma.KomaMRICore.default_sim_params()
    sim_params["gpu"] = gpu
    sim_params["Nthreads"] = 1
    B0 = 3.0
    scanner = isdefined(Koma, :HardwareLimits) ? Koma.Scanner(limits = Koma.HardwareLimits(; B0)) : Koma.Scanner(; B0)
    Koma.simulate(warmup_phantom(), seq, scanner; sim_params)
    return nothing
end

@setup_workload begin
    seq_path = get(ENV, "CAMRIE_WARMUP_SEQ", "")
    @compile_workload begin
        if isfile(seq_path)
            run_workload(seq_path; gpu = CUDA.functional()) # [cuda]
            run_workload(seq_path) # [cpu]
        end
    end
end

end
