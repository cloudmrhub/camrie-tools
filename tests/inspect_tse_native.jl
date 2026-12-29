# Read-only native event/trajectory inspection for TSE recovery. No Bloch simulation or RF relabelling.
# julia --project=... inspect_tse_native.jl INPUTS.json NEW_OUTPUT_DIRECTORY
using KomaInterface
import KomaMRI
import JSON
import NPZ
using SHA

inputs = JSON.parsefile(ARGS[1])
out = ARGS[2]
ispath(out) && error("Preserve existing inspection output: $out")
mkpath(out)
rows = Any[]
for (number, item) in enumerate(inputs)
    path = item["path"]
    row = Dict{String,Any}("path" => path, "name" => item["name"], "sha256" => bytes2hex(open(sha256, path)))
    try
        seq = KomaInterface.read_seq(path)
        events = Any[]
        lengths = Int[]
        for i in eachindex(seq.DUR)
            rf, adc = seq.RF[1, i], seq.ADC[i]
            active_adc = KomaMRI.is_ADC_on(adc)
            active_adc && push!(lengths, Int(adc.N))
            push!(events, Dict("block" => i,
                "rf" => KomaMRI.is_RF_on(rf) ? Dict("use" => string(typeof(rf.use)),
                    "freq_offset_Hz" => Float64(sum(rf.Δf)/length(rf.Δf))) : nothing,
                "adc" => active_adc ? Dict("N" => Int(adc.N)) : nothing))
        end
        _, k = KomaMRI.get_kspace(seq)
        base = joinpath(out, lpad(string(number), 3, '0'))
        NPZ.npzwrite(base * ".npz", Dict("k" => Float64.(k), "profile_lengths" => lengths))
        write(base * "_events.json", JSON.json(events))
        row["trajectory"] = base * ".npz"
        row["events"] = base * "_events.json"
        row["ok"] = true
        row["n_profiles"] = length(lengths)
        row["duration_s"] = Float64(KomaMRI.dur(seq))
    catch err
        row["ok"] = false
        row["error"] = sprint(showerror, err)
    end
    row["input_unchanged"] = bytes2hex(open(sha256, path)) == row["sha256"]
    push!(rows, row)
    println(row["ok"] ? "OK " : "ERROR ", item["name"])
end
write(joinpath(out, "inspection.json"), JSON.json(rows))
