# CAMRIE v2 Slice_Batch simulation wrapper.
#
#   julia --project=P --threads=N --startup-file=no simulate_batch.jl --seq S --batch M.json --B0 3.0 --out DIR [--gpu]
#
# Public APIs only: KomaInterface.read_seq / load_phantom (the pinned KomaInterface.jl is not modified), KomaMRI simulate,
# Scanner, get_kspace, get_adc_sampling_times and the Sequence fields. Only packages already in the Julia project are used.
#
# * The sequence is read exactly once per batch (counting wrapper) and the same unmodified object simulates every entry.
#   There is no FOV rescaling and no rotation: the phantom coordinates are written in the acquisition frame.
# * Outputs in --out: batch_report.json, trajectory.npz (k: N_adc x 3 in 1/m as returned by get_kspace, t: ADC times in s),
#   sequence_events.json (per block events of the object that was simulated).
# * Per manifest entry {phantom, output}: signal_flat.npz (complex64 samples in acquisition order and profile lengths),
#   k.npz (Np x Nf complex64, only when every profile has the same length) and info.json.
# * An entry may name a "coils" file (x, y, z in m and sens [x, y, z, coil]): KomaMRI then weights every isochromat with the
#   sensitivity of each receive coil, and signal_flat.npz holds samples x coils (no k.npz).
# * --sequence-only: nothing is simulated. The sequence is read as for a simulation and its pulses and gradients are also
#   written to sequence_waveforms.npz, for an engine that is not KomaMRI (camrie_tools/mr0_engine.py).
# * Any exception leaves the script with a nonzero exit status; there is no CPU fallback for --gpu.

using SHA
# Optional precompiled workload (camrie-install-julia --warmup): loaded first so the compiled code is reused.
Base.find_package("CamrieWarmup") === nothing || try
    @eval using CamrieWarmup
catch err
    @warn "CamrieWarmup could not be loaded; starting without the cache (run: camrie doctor --fix)" exception = err
end
import KomaInterface
const Koma = KomaInterface.KomaMRI
const JSON = KomaInterface.JSON
const NPZ = KomaInterface.NPZ

function parse_arguments(argv)
    args = Dict{String,Any}("gpu" => false, "serve" => false, "sequence-only" => false)
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--gpu"
            args["gpu"] = true
            i += 1
        elseif a == "--serve"
            args["serve"] = true
            i += 1
        elseif a == "--sequence-only"
            args["sequence-only"] = true
            i += 1
        elseif a in ("--seq", "--batch", "--B0", "--out", "--parallel")
            i == length(argv) && error("missing value for $a")
            args[a[3:end]] = argv[i + 1]
            i += 2
        else
            error("unknown argument $a")
        end
    end
    if !args["serve"]
        for key in (args["sequence-only"] ? ("seq", "B0", "out") : ("seq", "batch", "B0", "out"))
            haskey(args, key) || error("missing required argument --$key")
        end
        args["B0"] = parse(Float64, args["B0"])
    end
    return args
end

const ARGS_PARSED = parse_arguments(ARGS)
const GPU = ARGS_PARSED["gpu"]

if GPU
    @static if Sys.isapple()
        @eval using Metal
    else
        @eval using CUDA
        Base.invokelatest(() -> Main.CUDA.functional()) ||
            error("GPU requested but unavailable: CUDA.functional() is false")
    end
end

# ── sequence loading (counted) ────────────────────────────────────────────────────────────────────────────────────────
const SEQUENCE_LOADS = Ref(0)
function load_sequence_once(path::String)
    SEQUENCE_LOADS[] += 1
    return KomaInterface.read_seq(path)
end

peak_abs(x) = x isa Number ? abs(Float64(abs(x))) : Float64(maximum(abs, x))
sum_abs(x) = x isa Number ? Float64(abs(x)) : Float64(sum(abs, x))

function gradient_area(g)
    Koma.KomaMRIBase.is_on(g) || return 0.0
    t, a = Float64.(Koma.times(g)), Float64.(Koma.ampls(g))
    return sum((t[2:end] .- t[1:end-1]) .* (a[1:end-1] .+ a[2:end]) ./ 2)
end

function block_events(seq)
    t0 = Koma.get_block_start_times(seq)
    events = Any[]
    pulses = [i for i in 1:length(seq.DUR) if Koma.is_RF_on(seq.RF[1, i])]
    centers = [t0[i] + seq.RF[1, i].delay + seq.RF[1, i].center for i in pulses]
    slice_gradient = isempty(pulses) ? Dict{Int,Float64}() : Dict(zip(pulses, Float64.(Koma.KomaMRIBase.get_grads(seq, centers)[3])))
    for i in 1:length(seq.DUR)
        gr = [Dict("peak_T_per_m" => peak_abs(seq.GR[c, i].A), "duration_s" => Float64(Koma.dur(seq.GR[c, i]) - seq.GR[c, i].delay),
                   "delay" => Float64(seq.GR[c, i].delay), "area_T_s_per_m" => gradient_area(seq.GR[c, i])) for c in 1:3]
        rf = seq.RF[1, i]
        adc = seq.ADC[i]
        push!(events, Dict(
            "block" => i, "start_s" => Float64(t0[i]), "duration_s" => Float64(seq.DUR[i]), "gradients" => gr,
            "rf" => Koma.is_RF_on(rf) ? Dict("peak_T" => peak_abs(rf.A), "duration_s" => Float64(Koma.dur(rf) - rf.delay),
                                              "delay" => Float64(rf.delay), "center" => Float64(rf.center),
                                              "use" => string(typeof(rf.use)), "flip_deg" => Float64(Koma.KomaMRIBase.get_flip_angle(rf)),
                                              "slice_gradient_T_per_m" => slice_gradient[i],
                                              "freq_offset_Hz" => Float64(sum(rf.Δf) / length(rf.Δf))) : nothing,
            "adc" => Koma.is_ADC_on(adc) ? Dict("N" => Int(adc.N), "T" => Float64(adc.T), "delay" => Float64(adc.delay),
                                                 "phase" => Float64(adc.ϕ)) : nothing))
    end
    return events
end

# Cheap invariant of everything that influences the acquisition, to show that simulating did not alter the object
sequence_fingerprint(seq) = (sum(Float64.(seq.DUR)),
                             sum(sum_abs(seq.GR[c, i].A) for c in 1:3, i in 1:length(seq.DUR)),
                             sum(sum_abs(seq.RF[1, i].A) for i in 1:length(seq.DUR)),
                             Int(sum(seq.ADC.N)))

# Every gradient as its corner points and every pulse as its samples, in s, T/m and T, with absolute times.
function write_waveforms(seq, path::String)
    t0 = Koma.get_block_start_times(seq)
    out = Dict{String,Any}()
    for (c, axis) in enumerate(("x", "y", "z"))
        t, a = Float64[], Float64[]
        for i in 1:length(seq.DUR)
            g = seq.GR[c, i]
            Koma.KomaMRIBase.is_on(g) || continue
            knots = Float64.(Koma.times(g)) .+ t0[i]
            append!(t, [knots[1]; knots; knots[end]])          # zero before the first and after the last corner
            append!(a, [0.0; Float64.(Koma.ampls(g)); 0.0])
        end
        out["g$(axis)_t"], out["g$(axis)_a"] = t, a
    end
    rf_t, rf_b1, rf_df, lengths, centers = Float64[], ComplexF64[], Float64[], Int64[], Float64[]
    for i in 1:length(seq.DUR)
        rf = seq.RF[1, i]
        Koma.is_RF_on(rf) || continue
        t, b1 = Float64.(Koma.times(rf)), ComplexF64.(Koma.ampls(rf))
        append!(rf_t, t .+ t0[i])
        append!(rf_b1, b1)                                     # with the phase of the pulse
        append!(rf_df, fill(Float64(sum(rf.Δf) / length(rf.Δf)), length(t)))
        push!(lengths, length(t))
        push!(centers, t0[i] + rf.delay + rf.center)
        length(rf.Δf) > 1 && !all(==(rf.Δf[1]), rf.Δf) && error("a pulse changes its frequency; only KomaMRI simulates that")
    end
    merge!(out, Dict("rf_t" => rf_t, "rf_b1" => rf_b1, "rf_df" => rf_df, "rf_lengths" => lengths, "rf_center" => centers,
                     "gamma_Hz_per_T" => [Float64(Koma.KomaMRIBase.γ)]))
    NPZ.npzwrite(path, out)
end

function write_signal(raw, directory::String, B0::Float64, n_spins::Int, expected_samples::Int, n_coils::Int = 1)
    profiles = raw.profiles
    Np = length(profiles)
    lengths = Int32[size(p.data, 1) for p in profiles]
    coils = size(profiles[1].data, 2)
    coils == n_coils || error("the simulation returned $coils coils instead of $n_coils")
    flat = coils == 1 ? ComplexF32[v for p in profiles for v in p.data[:, 1]] :
        reduce(vcat, [ComplexF32.(p.data) for p in profiles])
    sum(Int, lengths) == expected_samples ||
        error("signal has $(sum(Int, lengths)) samples but the sequence has $expected_samples ADC samples")
    mkpath(directory)
    NPZ.npzwrite(joinpath(directory, "signal_flat.npz"), Dict("data" => flat, "profile_lengths" => lengths))
    rectangular = Np > 0 && all(==(lengths[1]), lengths)
    ks = joinpath(directory, "k.npz")
    if rectangular && coils == 1
        K = permutedims(reshape(flat, Int(lengths[1]), Np))
        NPZ.npzwrite(ks, K)
    end
    info = Dict("version" => "camrie_v2_batch", "n_coils" => coils, "KS" => rectangular && coils == 1 ? ks : nothing, "signal_flat" => joinpath(directory, "signal_flat.npz"),
                "B0" => B0, "Np" => Np, "Nf" => rectangular ? Int(lengths[1]) : nothing, "rectangular" => rectangular,
                "n_samples" => sum(Int, lengths), "n_spins" => n_spins)
    write(joinpath(directory, "info.json"), JSON.json(info))
    return Np, rectangular
end

function main(seq_file::String, batch_file::String, out_dir::String, B0::Float64; parallel::Int = 1, sequence_only::Bool = false)
    SEQUENCE_LOADS[] = 0
    mkpath(out_dir)
    sha = bytes2hex(open(sha256, seq_file))

    println("CAMRIE v2 batch: sequence ", seq_file, "  B0 ", B0, " T  backend ", GPU ? "gpu" : "cpu")
    seq = load_sequence_once(seq_file)
    before = sequence_fingerprint(seq)
    println("  sequence duration ", sum(seq.DUR), " s, ", length(seq.DUR), " blocks, ", sum(seq.ADC.N), " ADC samples")

    # trajectories of the unmodified sequence (units and conventions are validated by the M2T tests, not assumed here)
    _, k_adc = Koma.get_kspace(seq)
    t_adc = Koma.get_adc_sampling_times(seq)
    compensation = ComplexF64.(Koma.get_adc_phase_compensation(seq))
    size(k_adc, 1) == length(t_adc) == Int(sum(seq.ADC.N)) || error("trajectory length differs from the ADC sample count")
    NPZ.npzwrite(joinpath(out_dir, "trajectory.npz"),
                 Dict("k" => Float64.(k_adc), "t" => Float64.(t_adc), "phase_compensation" => compensation))
    write(joinpath(out_dir, "sequence_events.json"), JSON.json(block_events(seq)))

    sim_params = Koma.KomaMRICore.default_sim_params()
    sim_params["gpu"] = GPU
    sim_params["Nthreads"] = GPU ? 1 : Threads.nthreads()
    # KomaMRI 0.15 keeps the field strength in the hardware limits
    scanner = isdefined(Koma, :HardwareLimits) ? Koma.Scanner(limits = Koma.HardwareLimits(; B0)) : Koma.Scanner(; B0)
    function coil_scanner(path)
        maps = NPZ.npzread(path)
        receiver = Koma.KomaMRIBase.ArbitraryCoilSens(maps["x"], maps["y"], maps["z"], maps["sens"])
        return Koma.Scanner(limits = Koma.HardwareLimits(; B0), receiver = receiver), size(maps["sens"], 4)
    end

    sequence_only && write_waveforms(seq, joinpath(out_dir, "sequence_waveforms.npz"))
    batch = sequence_only ? Any[] : JSON.parsefile(batch_file)
    n_entries = length(batch)
    # Entries run `parallel` at a time as Julia tasks; the CPU threads are shared out between them (a GPU run keeps one
    # thread per simulation, the tasks then overlap on the device).
    parallel = max(1, min(parallel, n_entries))
    sim_params["Nthreads"] = GPU ? 1 : max(1, Threads.nthreads() ÷ parallel)
    parallel > 1 && println("  simulating ", parallel, " slice(s) at a time", GPU ? "" : " with $(sim_params["Nthreads"]) thread(s) each")
    n_adc = length(t_adc)
    function simulate_entry(i)
        entry = batch[i]
        println("  entry $i/$n_entries: ", entry["phantom"])
        obj = KomaInterface.load_phantom(entry["phantom"])
        n_spins = length(obj.x)
        entry_scanner, n_coils = haskey(entry, "coils") ? coil_scanner(entry["coils"]) : (scanner, 1)
        raw = Koma.simulate(obj, seq, entry_scanner; sim_params = copy(sim_params))
        Np, rect = write_signal(raw, entry["output"], B0, n_spins, n_adc, n_coils)
        println("    entry $i: $n_spins isochromats, $Np profiles", rect ? "" : " (not rectangular)")
    end
    if parallel == 1
        foreach(simulate_entry, 1:n_entries)
    else
        slots = Channel{Int}(parallel)
        foreach(s -> put!(slots, s), 1:parallel)
        tasks = map(1:n_entries) do i
            slot = take!(slots)                     # at most `parallel` simulations at a time, started in order
            Threads.@spawn try
                simulate_entry(i)
            finally
                put!(slots, slot)
            end
        end
        foreach(wait, tasks)
    end

    after = sequence_fingerprint(seq)
    after == before || error("the sequence object changed during the simulation")
    versions = Dict("julia" => string(VERSION), "KomaInterface" => string(pkgversion(KomaInterface)),
                    "KomaMRI" => string(pkgversion(Koma)), "KomaMRICore" => string(pkgversion(Koma.KomaMRICore)),
                    "KomaMRIBase" => string(pkgversion(Koma.KomaMRIBase)))
    GPU && !Sys.isapple() && (versions["CUDA"] = string(pkgversion(Main.CUDA)))
    report = Dict("sequence_loads" => SEQUENCE_LOADS[], "backend" => GPU ? "gpu" : "cpu", "koma_versions" => versions,
                  "sequence_file" => seq_file, "sequence_sha256" => sha, "n_entries" => n_entries,
                  "threads" => sim_params["Nthreads"], "B0" => B0, "sequence_unchanged" => true, "n_adc" => length(t_adc))
    write(joinpath(out_dir, "batch_report.json"), JSON.json(report))
    println("batch complete: ", n_entries, " entries, ", SEQUENCE_LOADS[], " sequence load(s)")
end

const JOB_DONE_MARKER = "@@CAMRIE_JOB_DONE@@"

# --serve: one Julia process (and so one compilation) for many jobs. Each stdin line is a JSON job {seq, batch, B0, out};
# the answer is the marker line followed by "ok" or "error <message>". A failed job does not stop the session.
function serve()
    println("CAMRIE v2 session ready: backend ", GPU ? "gpu" : "cpu", ", ", Threads.nthreads(), " thread(s)")
    flush(stdout)
    for line in eachline(stdin)
        isempty(strip(line)) && continue
        status = "ok"
        try
            job = JSON.parse(line)
            main(String(job["seq"]), String(get(job, "batch", "")), String(job["out"]), Float64(job["B0"]);
                 parallel = Int(get(job, "parallel", 1)), sequence_only = Bool(get(job, "sequence_only", false)))
        catch err
            status = "error " * replace(sprint(showerror, err), '\n' => ' ')
            println(stderr, status)
        end
        println(JOB_DONE_MARKER, " ", status)
        flush(stdout)
    end
end

if ARGS_PARSED["serve"]
    serve()
else
    main(ARGS_PARSED["seq"], get(ARGS_PARSED, "batch", ""), ARGS_PARSED["out"], ARGS_PARSED["B0"];
         parallel = parse(Int, get(ARGS_PARSED, "parallel", "1")), sequence_only = ARGS_PARSED["sequence-only"])
end