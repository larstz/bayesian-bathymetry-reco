using Pkg
Pkg.activate(".")

using BathymetryReco
using DataFrames
using Statistics
using Serialization
using CSV
using TOML
using LinearAlgebra
using LaTeXStrings
using MCMCChains
using Plots
using DataInterpolations
using Distributions
using PDMats

include("my_theme.jl")
theme(:custom)

show_plots = true

# usage: julia evaluate_metrics_mode.jl <experiment_dir> [burn_in] [prior_dir]
# Mode-conditional version of evaluate_metrics.jl (reviewer points R1.3, R1.4): every summary and
# diagnostic is computed separately for the draws whose maximum lies downstream / upstream of the
# first sensor (mode definition without the truth).
experiment = ARGS[1]
burn_in    = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20_000
discretization_analysis = false
out        = joinpath(experiment, "metric_diagnostics_mode")
mkpath(out)

function cfgget(cf, keys...; default=nothing)
    v = cf
    for k in keys
        (v isa AbstractDict && haskey(v, k)) || return default
        v = v[k]
    end
    return v
end

# pointwise 95 % HPD of the columns of X (n draws × k quantities)
function hpd_cols(X; alpha=0.05)
    k = size(X, 2)
    names = [Symbol("q_$j") for j in 1:k]
    h = hpd(Chains(reshape(X, size(X, 1), k, 1), names); alpha=alpha).nt
    idx = Dict(p => i for (i, p) in enumerate(h.parameters))
    return [h.lower[idx[p]] for p in names], [h.upper[idx[p]] for p in names]
end

###############################################################################
# Load chains (one run directory per seed, sorted by seed)                    #
###############################################################################
chains = String[]
for (dir, _, files) in walkdir(experiment)
    if rstrip(splitdir(dir)[1], '/') == rstrip(experiment, '/')
        append!(chains, joinpath.(dir, filter(x -> occursin(r"chain_1\.jls", x), files)))
    end
end
isempty(chains) && error("no chain_1.jls found below $experiment")

cfgs  = [TOML.parsefile(joinpath(dirname(c), "experiment_config.toml")) for c in chains]
seeds = [cfgget(cf, "sampler", "seed"; default=i) for (i, cf) in enumerate(cfgs)]
p     = sortperm(seeds)
chains, cfgs, seeds = chains[p], cfgs[p], seeds[p]
cfg   = cfgs[1]

# reproducibility: all runs must share code version and setup
for (sec, key) in (("run_info", "git_commit"), ("sampler", "prior"), ("sampler", "proposal"),
                   ("sampler", "stepsize"), ("observation", "path"))
    vals = unique([cfgget(cf, sec, key; default=missing) for cf in cfgs])
    length(vals) > 1 && @warn "runs differ in $sec.$key" vals
end
any(cf -> cfgget(cf, "run_info", "uncommitted_changes"; default=false) == true, cfgs) &&
    @warn "runs were made with uncommitted changes: the git commit alone does not reproduce them"

d       = cfgget(cfg, "sampler", "nx"; default=64)
samples = deserialize.(chains)      # columns: θ (1:d), log post (d+1), log lik (d+2), [log prior (d+3)], acc. rate
lens    = [size(s, 1) for s in samples]
L       = minimum(lens)
all(lens .== L) || @warn "chains have different lengths $(lens); truncating all to $L"
L > burn_in + 10 || error("burn-in ($burn_in) leaves no samples (chain length $L)")
post = [s[burn_in+1:L, :] for s in samples]
m, N = length(post), L - burn_in

acc_rate = [mean(any(s[2:end, 1:d] .!= s[1:end-1, 1:d], dims=2)) for s in post];
println("acceptance after burn-in: $(round(mean(acc_rate), digits=3)) (range $(round.(extrema(acc_rate), digits=3)))")

xs      = collect(LinRange(Float64.(cfgget(cfg, "simulation", "xbounds"; default=[1.5, 15.0]))..., d))
sid     = cfgget(cfg, "observation", "sensor_id")
sensors = sid !== nothing ? [3.5, 5.5, 7.5][Int.(sid) .- 1] :
          Float64.(cfgget(cfg, "simulation", "sensor_position"; default=[3.5, 5.5, 7.5]))
s_first   = minimum(sensors)
exact_b   = exp_bathymetry(xs)
peak_node = argmax(exact_b)
chainlbl  = ["chain $(c)" for c in 1:m]

println("Chains (sorted by seed): $seeds, burn-in = $burn_in, kept samples per chain = $N")

###############################################################################
# Metrics (identical definitions to evaluate_chains_discrete.jl)              #
###############################################################################
pchip(v) = PCHIPInterpolation(v, xs; extrapolation=ExtrapolationType.Constant)
b_range  = maximum(exact_b) - minimum(exact_b)

# region split: sensor-informed part vs. part downstream of the last sensor (prior-dominated)
X_SPLIT = 7.5
inner   = (xs .> xs[1]) .& (xs .< X_SPLIT)          # free nodes upstream of X_SPLIT
outer   = (xs .>= X_SPLIT) .& (xs .< xs[end])       # free nodes from X_SPLIT on
println("region split at x = $X_SPLIT m (last sensor at $(maximum(sensors)) m): ",
        count(inner), " free nodes upstream, ", count(outer), " downstream")

function metrics(b)
    e = b .- exact_b
    return [sqrt(mean(abs2, e)) / b_range * 100,                  # 1 NRMSE [%]
            sqrt(sum(abs2, e)) / sqrt(sum(abs2, exact_b)) * 100,  # 2 rL2 [%]
            maximum(abs, e) / maximum(exact_b) * 100,             # 3 rLinf [%]
            pchip(b)(4.0),                                        # 4 peak (PCHIP at x = 4 m)
            maximum(b),                                           # 5 max
            xs[argmax(b)],                                        # 6 max_loc
            b[peak_node],                                         # 7 b at true peak node
            sqrt(mean(abs2, e[inner])) / b_range * 100,           # 8 NRMSE, x < X_SPLIT [%]
            sqrt(mean(abs2, e[outer])) / b_range * 100]           # 9 NRMSE, x ≥ X_SPLIT [%]
end
metric_names = ["1-NRMSE", "2-rL2", "3-rLinf", "4-peak", "5-max", "6-max_loc", "7-max id $(peak_node)",
                "8-NRMSE x<$(X_SPLIT)", "9-NRMSE x>=$(X_SPLIT)"]
truth_vals   = [0.0, 0.0, 0.0, pchip(exact_b)(4.0), maximum(exact_b), xs[peak_node], exact_b[peak_node], 0.0, 0.0]
n_met        = length(metric_names)

# per-draw metrics: N × n_met × m
M = Array{Float64}(undef, N, n_met, m)
for c in 1:m, i in 1:N
    M[i, :, c] = metrics(Vector{Float64}(post[c][i, 1:d]))
end

###############################################################################
# Mode split: side of the first sensor on which the maximum of each draw lies #
# (defined without the truth). Sections (A), (B), (E) are mode-conditional.   #
# A chain enters the summaries of a mode only with ≥ n_min draws in it.       #
###############################################################################
XP        = M[:, 6, :]
side_down = XP .>= s_first                                        # N × m
modes     = ["downstream" => side_down, "upstream" => .!side_down]
up_reg    = (xs .> xs[1]) .& (xs .< s_first)
down_reg  = (xs .>= s_first) .& (xs .< xs[end])
n_min     = 100
visiting(mask) = [c for c in 1:m if count(mask[:, c]) >= n_min]

###############################################################################
# (D) Mode weights                                                            #
###############################################################################
mode_df = DataFrame(mode=String[], weight=Float64[], se=Float64[], chain_min=Float64[], chain_max=Float64[],
                    chains_visiting=Int[], n_draws=Int[], secondary_max_mm=Float64[])
for (name, mask) in modes
    w = vec(mean(mask, dims=1))                                   # weight per chain
    S = reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m])     # pooled draws of this mode
    n = size(S, 1)
    n == 0 && continue
    other = name == "downstream" ? up_reg : down_reg
    sec   = mean(maximum(S[:, other], dims=2))                    # mean height of the largest bump on the other side
    push!(mode_df, (name, mean(w), std(w) / sqrt(m), minimum(w), maximum(w), count(w .> 0.01), n, 1000sec))
end
CSV.write(joinpath(out, "modes.csv"), mode_df)
println("\n(D) Modes by side of the maximum relative to the first sensor (weights: mean over chains, se = sd/√$m;",
        " secondary_max = mean height of the largest bump on the other side):")
display(mode_df)
any(mode_df.chains_visiting .== 1) &&
    @warn "a mode is visited by only one chain (> 1 % of its draws): its weight is not determined"

###############################################################################
# (A) What Table 1 reports, per mode: metrics of the mode-conditional         #
#     reconstruction (node-wise mean and median of the draws in the mode)     #
#     per chain → between-chain spread as empirical Monte Carlo error         #
###############################################################################
mode_res   = Dict{String,Any}()
modemet_df = DataFrame(metric=metric_names, truth=truth_vals)     # paper table: pooled value ± se per mode
for (mname, mask) in modes
    vis = visiting(mask)
    if isempty(vis)
        @warn "mode $mname: no chain with ≥ $n_min draws, skipped"
        continue
    end
    mv = length(vis)
    S  = reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m])    # all draws of the mode
    reconstructions = [
        "mean"   => ([vec(mean(post[c][mask[:, c], 1:d], dims=1)) for c in vis], vec(mean(S, dims=1))),
        "median" => ([vec(median(post[c][mask[:, c], 1:d], dims=1)) for c in vis], vec(median(S, dims=1))),
    ]
    for (kind, (chain_rec, pooled_rec)) in reconstructions
        V = hcat([metrics(b) for b in chain_rec]...)              # n_met × mv
        table_df = DataFrame(metric=metric_names, pooled=metrics(pooled_rec),
                             chain_mean=vec(mean(V, dims=2)), chain_sd=vec(std(V, dims=2)),
                             se=vec(std(V, dims=2)) ./ sqrt(mv),
                             chain_min=vec(minimum(V, dims=2)), chain_max=vec(maximum(V, dims=2)),
                             truth=truth_vals)
        for (j, c) in enumerate(vis)
            table_df[!, Symbol(chainlbl[c])] = V[:, j]
        end
        CSV.write(joinpath(out, "metrics_of_posterior_$(kind)_$(mname).csv"), table_df)
        modemet_df[!, Symbol("$(mname)_$(kind)")]    = table_df.pooled
        modemet_df[!, Symbol("$(mname)_$(kind)_se")] = table_df.se
        println("\n(A) Mode $(mname): metrics of the conditional $(kind) (se = between-chain sd / √$mv, chains $(vis)):")
        display(table_df[:, 1:8])

        if show_plots
            rp = plot(xs, exact_b, color=:black, label="Exact bathymetry",
                      xlabel=L"x \ [\mathrm{m}]", ylabel=L"b(x) \ [\mathrm{m}]")
            for j in 1:mv
                plot!(rp, xs, chain_rec[j], color=:gray, alpha=0.6, linewidth=0.8,
                      label=(j == 1 ? "chain $(kind)s" : ""))
            end
            plot!(rp, xs, pooled_rec, linewidth=2, label="pooled $(kind)")
            scatter!(rp, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
            savefig(rp, joinpath(out, "reconstruction_$(kind)_$(mname).png"))
            savefig(rp, joinpath(out, "reconstruction_$(kind)_$(mname).pdf"))
        end
    end
    lo, hi = hpd_cols(S)
    w_mode = vec(mean(mask, dims=1))                              # weight per chain (all m chains)
    mode_res[mname] = (weight=mean(w_mode), se=std(w_mode) / sqrt(m),   # same se as modes.csv
                       μ=vec(mean(S, dims=1)), lo=lo, hi=hi)
end
CSV.write(joinpath(out, "metrics_by_mode.csv"), modemet_df)
println("\nMetrics of the mode-conditional mean and median reconstruction (± between-chain se):")
display(modemet_df)

###############################################################################
# (B) Convergence diagnostics of the continuous quantities, per mode          #
#     computed on the within-mode subsequence of each visiting chain,         #
#     truncated to the common length N_k: rank-normalised split-R̂,           #
#     bulk/tail ESS and MCSE without the lag cap, τ ≈ m_k·N_k / ESS_bulk      #
#     [iterations of the subsequence].                                        #
#     mcse_ratio: MCSE of the conditional mean as ratio estimator             #
#     Σ f·1_k / Σ 1_k on the full chains (delta method, g = (f − μ)·1_k / p̄), #
#     which includes the uncertainty of the mode weight.                      #
###############################################################################
thin_diag = max(1, min(50, fld(N, 400)))      # ESS on thinned draws; valid while thin_diag ≪ τ

function diagnostics(F, thin)                 # F: n × k (draws × chains)
    n0, k = size(F)
    r   = rhat(Chains(reshape(F, n0, 1, k)); kind=:rank)[:, :rhat][1]
    cht = Chains(reshape(F[1:thin:end, :], :, 1, k))
    n   = size(cht, 1)
    eb  = ess(cht; kind=:bulk, maxlag=n)[:, :ess][1]
    et  = ess(cht; kind=:tail, maxlag=n)[:, :ess][1]
    mc  = mcse(cht; maxlag=n)[:, :mcse][1]
    return r, eb, et, mc
end

cont = [i for i in 1:n_met if i != 6]         # max_loc is (nearly) discrete → section (C)
quantities = [[metric_names[i] => M[:, i, :] for i in cont];
              "log posterior"  => hcat([s[:, d+1] for s in post]...);
              "log likelihood" => hcat([s[:, d+2] for s in post]...)]

diag_df = DataFrame(mode=String[], quantity=String[], n_chains=Int[], n_per_chain=Int[],
                    mean=Float64[], sd=Float64[], hpd_lo=Float64[], hpd_hi=Float64[],
                    rhat=Float64[], ess_bulk=Float64[], ess_tail=Float64[], mcse=Float64[], mcse_ratio=Float64[],
                    tau=Float64[], chain_mean_spread_over_sd=Float64[])
mode_quantities = Dict{String,Any}()          # truncated within-mode subsequences for the plots
for (mname, mask) in modes
    vis = visiting(mask)
    isempty(vis) && continue
    mv   = length(vis)
    idx  = [findall(mask[:, c]) for c in vis]
    Nk   = minimum(length.(idx))
    thin = max(1, min(50, fld(Nk, 400)))
    Ik   = Float64.(mask)
    pk_  = mean(Ik)
    qk   = Pair{String,Matrix{Float64}}[]
    for (name, Ff) in quantities
        Fk = hcat([Ff[idx[j][1:Nk], c] for (j, c) in enumerate(vis)]...)   # Nk × mv
        r, eb, et, mc = diagnostics(Fk, thin)
        v  = Ff[mask]                                             # all draws of the mode
        μk = mean(v)
        mcr = diagnostics((Ff .- μk) .* Ik ./ pk_, thin_diag)[4]  # ratio-estimator MCSE, all m full chains
        cm = [mean(Ff[mask[:, c], c]) for c in vis]
        lo, hi = hpd_cols(reshape(v, :, 1))
        push!(diag_df, (mname, name, mv, Nk, μk, std(v), lo[1], hi[1],
                        r, eb, et, mc, mcr, mv * Nk / eb, (maximum(cm) - minimum(cm)) / std(v)))
        push!(qk, name => Fk)
    end
    mode_quantities[mname] = (vis=vis, q=qk)
end
CSV.write(joinpath(out, "metric_diagnostics.csv"), diag_df)
println("\n(B) Per-draw quantities per mode: posterior summary and convergence diagnostics")
println("    (τ in iterations of the within-mode subsequence; chain-mean spread in posterior sd)")
display(diag_df)

###############################################################################
# (C) Location of the maximum: shares instead of R̂                           #
###############################################################################
at_pk  = vec(mean(XP .== xs[peak_node], dims=1))
near   = vec(mean(abs.(XP .- xs[peak_node]) .<= 1.01 * (xs[2] - xs[1]), dims=1))
down   = vec(mean(XP .>= s_first, dims=1))
switch = [count((XP[2:end, c] .>= s_first) .!= (XP[1:end-1, c] .>= s_first)) for c in 1:m]

loc_df = DataFrame(event=["maximum at true node", "maximum at true node ± 1", "maximum downstream of first sensor"],
                   pooled=[mean(at_pk), mean(near), mean(down)],
                   se=[std(at_pk), std(near), std(down)] ./ sqrt(m),
                   chain_min=[minimum(at_pk), minimum(near), minimum(down)],
                   chain_max=[maximum(at_pk), maximum(near), maximum(down)])
for c in 1:m
    loc_df[!, Symbol(chainlbl[c])] = [at_pk[c], near[c], down[c]]
end
CSV.write(joinpath(out, "max_location.csv"), loc_df)
println("\n(C) Location of the maximum (se over chains):")
display(loc_df[:, 1:5])
for c in 1:m
    println(chainlbl[c], ": ", switch[c], " switches of the maximum across the first sensor")
end

###############################################################################
# (E) Region split check: posterior sd per node and mode, optionally against  #
#     a prior-only run (usage: ... <experiment_dir> <burn_in> <prior_dir>)    #
###############################################################################
sd_df = DataFrame(x=xs)
for (mname, mask) in modes
    isempty(visiting(mask)) && continue
    sd_df[!, Symbol("posterior_sd_$(mname)")] = vec(std(reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m]), dims=1))
end
if length(ARGS) >= 3
    prior_dir = ARGS[3]
    pfiles = String[]
    for (dir, _, files) in walkdir(prior_dir)
        rstrip(splitdir(dir)[1], '/') == rstrip(prior_dir, '/') &&
            append!(pfiles, joinpath.(dir, filter(x -> occursin(r"chain_1\.jls", x), files)))
    end
    isempty(pfiles) && error("no chain_1.jls found below $prior_dir")
    ps  = deserialize.(pfiles)
    Lp  = minimum(size.(ps, 1))
    Lp > burn_in || error("prior-only chains shorter than burn-in")
    prior_sd = vec(std(reduce(vcat, [s[burn_in+1:Lp, 1:d] for s in ps]), dims=1))
    sd_df.prior_sd = prior_sd
    for (mname, _) in modes
        hasproperty(sd_df, Symbol("posterior_sd_$(mname)")) || continue
        ratio = sd_df[!, Symbol("posterior_sd_$(mname)")] ./ prior_sd   # ≈ 1: prior-dominated, ≪ 1: data-informed
        sd_df[!, Symbol("ratio_$(mname)")] = ratio
        for (name, msk) in ("x < $X_SPLIT" => inner, "x ≥ $X_SPLIT" => outer)
            println("mode $mname, posterior/prior sd, $name: median = $(round(median(ratio[msk]); digits=3)), ",
                    "range = $(round.(extrema(ratio[msk]); digits=3))")
        end
    end
end
CSV.write(joinpath(out, "posterior_sd.csv"), sd_df)

###############################################################################
# Plots: traces and autocorrelation (individual plots)                        #
###############################################################################
function acf(x, lags)
    z = x .- mean(x)
    v = dot(z, z)
    n = length(z)
    return [dot(view(z, 1:n-k), view(z, 1+k:n)) / v for k in lags]
end
fname(s) = replace(lowercase(s), r"[^a-z0-9]+" => "_")
sv(p, f) = (savefig(p, joinpath(out, f * ".png")); savefig(p, joinpath(out, f * ".pdf")))

if show_plots
    # traces and ACF of the truncated within-mode subsequences used in (B)
    for (mname, (vis, qk)) in mode_quantities
        Nk   = size(qk[1][2], 1)
        it   = 1:max(1, fld(Nk, 4000)):Nk
        lags = unique(round.(Int, exp10.(range(0, log10(max(2, fld(Nk, 2))), length=80))))   # log-spaced, up to N_k/2
        for (name, Fk) in qk
            tp = plot(xlabel="Iteration within mode $(mname) (after burn-in)", ylabel=name)
            ap = plot(xlabel="Lag", ylabel="Autocorrelation", xscale=:log10)
            for (j, c) in enumerate(vis)
                plot!(tp, it, Fk[it, j], label=chainlbl[c], linewidth=0.5)
                plot!(ap, lags, acf(Fk[:, j], lags), label=chainlbl[c])
            end
            hline!(ap, [0.0], color=:black, linestyle=:dash, label="")
            sv(tp, "trace_$(mname)_" * fname(name))
            sv(ap, "acf_$(mname)_" * fname(name))
        end
    end

    pk = plot(xlabel=L"\mathrm{position\ of\ maximum} \ [\mathrm{m}]", ylabel="posterior probability",
              xlims=(xs[1], min(xs[end], 8.0)))
    for c in 1:m
        plot!(pk, xs, [mean(XP[:, c] .== x) for x in xs], label=chainlbl[c])
    end
    vline!(pk, [xs[peak_node]], color=:black, linestyle=:dash, label="truth")
    vline!(pk, [s_first], color=:gray, linestyle=:dot, label="first sensor")
    sv(pk, "max_location")

    # traces at fixed nodes, all chains overlaid
    it_n    = 1:max(1, fld(N, 4000)):N          # thinned for plotting (≤ ~4000 points per chain)
    iters_n = burn_in .+ it_n
    trace_nodes = [5, 13]
    tpanels = map(enumerate(trace_nodes)) do (j, k)
        pt = plot(ylabel=L"b \ [\mathrm{m}]", title="grid point $k (x = $(round(xs[k]; digits=2)) m)",
                  xlabel=(j == length(trace_nodes) ? "Iteration" : ""),
                  legend=false,
                labelfontsize = 6,
                tickfontsize = 6,
                legendfontsize = 6,
                titlefontsize = 6, size=(textwidth, 0.75*plot_height))                  # about 3 ticks per axis; adjust as needed
        for c in 1:m
            plot!(pt, iters_n, post[c][it_n, k], linewidth=0.5, label=chainlbl[c])
        end
        pt
    end
    sv(plot(tpanels..., layout=(length(trace_nodes), 1), link=:x, size=(textwidth, 1.5*plot_height)),
       "trace_nodes_5_13")

    # mode-conditional reconstruction (class mean, central 95 % interval of the draws in the class)
    pm = plot(xs, exact_b, color=:black, label="Exact bathymetry",
              xlabel=L"x \ [\mathrm{m}]", ylabel=L"b(x) \ [\mathrm{m}]", legend=:topright)
    for (short, _) in modes
        haskey(mode_res, short) || continue
        r = mode_res[short]
        plot!(pm, xs, r.μ, ribbon=(r.μ .- r.lo, r.hi .- r.μ), fillalpha=0.25,
              label="$(short) ($(round(Int, 100r.weight)) ± $(round(Int, 100r.se)) %)")
    end
    scatter!(pm, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    sv(pm, "bathy_by_mode")

    # posterior sd per node and mode (and ratio to the prior-only run, if given)
    psd = plot(xlabel=L"x \ [\mathrm{m}]", ylabel="sd [mm]")
    for (mname, _) in modes
        col = Symbol("posterior_sd_$(mname)")
        hasproperty(sd_df, col) && plot!(psd, xs, 1000 .* sd_df[!, col], label="sd, maximum $mname")
    end
    hasproperty(sd_df, :prior_sd) && plot!(psd, xs, 1000 .* sd_df.prior_sd, label="prior only")
    vline!(psd, [X_SPLIT], color=:gray, linestyle=:dash, label="x = $X_SPLIT m")
    scatter!(psd, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    sv(psd, "posterior_sd")
    rcols = [Symbol("ratio_$(mname)") for (mname, _) in modes if hasproperty(sd_df, Symbol("ratio_$(mname)"))]
    if !isempty(rcols)
        prt = plot(xlabel=L"x \ [\mathrm{m}]", ylabel="posterior sd / prior sd")
        for col in rcols
            plot!(prt, xs[2:end-1], sd_df[2:end-1, col], label="maximum " * replace(String(col), "ratio_" => ""))
        end
        hline!(prt, [1.0], color=:black, linestyle=:dot, label="")
        vline!(prt, [X_SPLIT], color=:gray, linestyle=:dash, label="x = $X_SPLIT m")
        scatter!(prt, sensors, fill(minimum(minimum(sd_df[2:end-1, col]) for col in rcols), length(sensors)),
                 label="Sensor locations", color=:black, markersize=6, marker=:star5)
        sv(prt, "sd_ratio")
    end



end

###############################################################################
# (G) Mode mixing, on the full chains (no mode conditioning):                 #
#     does each chain move between the modes, and do the chains agree on the  #
#     weight? Indicator I = 1{maximum downstream of the first sensor}.        #
#     - per chain: switches, number and length of sojourns in each mode       #
#       (first and last sojourn are censored by burn-in / chain end)          #
#     - pooled: R̂ and ESS of I (basic, not rank-normalised: I is binary),     #
#       MCSE of the weight sqrt(p(1-p)/ESS) vs. between-chain se              #
#     - plots: node traces with the upstream sojourns shaded, trace of the    #
#       position of the maximum, running weight per chain, joint scatter of   #
#       the heights at the two modal nodes                                    #
###############################################################################
amax = [argmax(@view post[c][i, 1:d]) for i in 1:N, c in 1:m]     # N × m node index of the maximum (as XP)

function modal_node(mask)                                         # most frequent argmax node within a mode
    cnt = zeros(Int, d)
    for k in amax[mask]
        cnt[k] += 1
    end
    return argmax(cnt)
end
mode_nodes = [name => modal_node(mask) for (name, mask) in modes if any(mask)]   # defined without the truth

function runs(v::AbstractVector{Bool})                            # run-length encoding: (value, start, length)
    r = Tuple{Bool,Int,Int}[]
    s = 1
    for i in 2:length(v)+1
        if i > length(v) || v[i] != v[s]
            push!(r, (v[s], s, i - s))
            s = i
        end
    end
    return r
end

mix_df = DataFrame(chain=String[], weight_down=Float64[], switches=Int[], sojourns_down=Int[], sojourns_up=Int[],
                   mean_sojourn_down=Float64[], mean_sojourn_up=Float64[], longest_sojourn=Int[])
for c in 1:m
    r  = runs(view(side_down, :, c))
    ld = [l for (v, _, l) in r if v]
    lu = [l for (v, _, l) in r if !v]
    push!(mix_df, (chainlbl[c], mean(side_down[:, c]), length(r) - 1, length(ld), length(lu),
                   isempty(ld) ? NaN : mean(ld), isempty(lu) ? NaN : mean(lu), maximum(last.(r))))
end
CSV.write(joinpath(out, "mode_mixing.csv"), mix_df)

Ind   = Float64.(side_down)
w_c   = vec(mean(Ind, dims=1))
p_bar = mean(Ind)
se_bc = std(w_c) / sqrt(m)                                        # between-chain se (as in section D)
r_I   = rhat(Chains(reshape(Ind, N, 1, m)); kind=:basic)[:, :rhat][1]
ch_I  = Chains(reshape(Ind[1:thin_diag:end, :], :, 1, m))
ess_I = ess(ch_I; kind=:basic, maxlag=size(ch_I, 1))[:, :ess][1]
mcse_I = sqrt(p_bar * (1 - p_bar) / ess_I)
mix_sum = DataFrame(quantity=["P(max downstream)", "se between chains", "MCSE from ESS of I", "R̂ of I (basic)",
                              "ESS of I", "τ of I [iterations]", "total switches", "chains visiting both modes"],
                    value=[p_bar, se_bc, mcse_I, r_I, ess_I, m * N / ess_I, sum(mix_df.switches),
                           count((w_c .> 0) .& (w_c .< 1))])
CSV.write(joinpath(out, "mode_mixing_summary.csv"), mix_sum)
println("\n(G) Mode mixing (indicator: maximum downstream of the first sensor at x = $s_first m)")
println("    modal nodes: ", join(["$n: x = $(round(xs[k]; digits=2)) m" for (n, k) in mode_nodes], ", "))
display(mix_df)
display(mix_sum)
isfinite(r_I) || @warn "R̂ of the mode indicator is not finite: at least one chain never leaves its mode"

if show_plots
    it    = 1:max(1, fld(N, 4000)):N
    iters = burn_in .+ it

    # (G1) heights at the modal nodes, upstream sojourns shaded
    panels = map(1:m) do c
        pc = plot(ylabel=L"b \ [\mathrm{m}]", title=chainlbl[c], titlefontsize=9,
                  xlabel=(c == m ? "Iteration" : ""), legend=(c == 1 ? :outertopright : false))
        edges = Float64[]
        for (v, s, l) in runs(view(side_down, :, c))
            v || append!(edges, [burn_in + s - 0.5, burn_in + s + l - 0.5])
        end
        isempty(edges) || vspan!(pc, edges, color=:gray, alpha=0.25, linewidth=0,
                                 label="max upstream of first sensor")
        for (name, k) in mode_nodes
            plot!(pc, iters, post[c][it, k], linewidth=0.6,
                  label="b at x = $(round(xs[k]; digits=2)) m ($name modal node)")
        end
        pc
    end
    sv(plot(panels..., layout=(m, 1), size=(900, 200m), link=:x), "trace_modal_nodes")


    # (G4) joint distribution of the heights at the two modal nodes, per chain
    if length(mode_nodes) == 2
        (nd, kd), (nu, ku) = mode_nodes
        pj = plot(xlabel="b at x = $(round(xs[ku]; digits=2)) m ($nu modal node) [m]",
                  ylabel="b at x = $(round(xs[kd]; digits=2)) m ($nd modal node) [m]", legend=:outertopright)
        for c in 1:m
            scatter!(pj, post[c][it, ku], post[c][it, kd], markersize=1.5, markerstrokewidth=0, alpha=0.4,
                     label=chainlbl[c])
        end
        sv(pj, "joint_modal_nodes")
    end
end

###############################################################################
# (H) Coverage of the true bathymetry by the pointwise 95 % HPD, per mode     #
#     pooled band (all draws of the mode) and per visiting chain; "missed"    #
#     lists the x positions [m] of free nodes where the truth lies outside    #
###############################################################################
free    = (xs .> xs[1]) .& (xs .< xs[end])
regions = ["all free" => free, "x < $X_SPLIT m" => inner,
           "$(s_first) m ≤ x < $X_SPLIT m" => inner .& (xs .>= s_first), "x ≥ $X_SPLIT m" => outer]
covers(lo, hi) = (lo .<= exact_b) .& (exact_b .<= hi)
fmt_missed(c, r) = join(round.(xs[r .& .!c]; digits=2), " ")
for (mname, mask) in modes
    vis = visiting(mask)
    isempty(vis) && continue
    cov_p = covers(hpd_cols(reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m]))...)
    cov_c = Dict(c => covers(hpd_cols(post[c][mask[:, c], 1:d])...) for c in vis)
    cov_df = DataFrame(region=String[], n=Int[], covered=Int[], pooled=Float64[], chain_mean=Float64[],
                       chain_min=Float64[], chain_max=Float64[], missed=String[])
    for c in 1:m
        cov_df[!, "missed $(chainlbl[c])"] = String[]
    end
    for (rname, r) in regions
        fc = [mean(cov_c[c][r]) for c in vis]
        push!(cov_df, (rname, count(r), count(cov_p .& r), mean(cov_p[r]), mean(fc), minimum(fc), maximum(fc),
                       fmt_missed(cov_p, r),
                       (c in vis ? fmt_missed(cov_c[c], r) : "n/a" for c in 1:m)...))
    end
    CSV.write(joinpath(out, "coverage_hpd95_$(mname).csv"), cov_df)
    println("\n(H) Mode $(mname): coverage of the true bathymetry by the pointwise 95 % HPD (chains $(vis)):")
    display(cov_df)
end

# Rerun discretization test on samples

if discretization_analysis
    sim_config = load_config(cfg).sim_params
    fine = SimulationSetup(sim_config.xbounds, sim_config.sensor_pos, sim_config.timestep, 128,
                        sim_config.tstart, sim_config.tinterval, sim_config.g, sim_config.kappa,
                        sim_config.dealias, sim_config.scenario, sim_config.bc_file, sim_config.bathy_name)
    solver_c = swe_solver(sim_config)
    solver_f = swe_solver(fine)
    F(b, s) = simulation(b, s, obs_data; correlated=true)

    obs_cfg  = load_config(cfg).obs_settings
    obs_data = load_observation(obs_cfg.path, sim_config.tstart, sim_config.tinterval;
                                sensor_id=obs_cfg.sensor_id, noise_std=0.0)
    H_obs    = vec(obs_data.H)

    # likelihood as recorded by the MCMC run (separable C_s ⊗ K)
    lk = cfgget(cfg, "likelihood"; default=nothing)
    lk === nothing && error("no [likelihood] section in experiment_config.toml: cannot rebuild the run's likelihood")
    Cs = Matrix(reduce(hcat, [Float64.(r) for r in lk["spatial_cov"]])')
    Ct = exp.(-abs.(obs_data.t .- obs_data.t') ./ lk["ell"]) .* cos.(2π * lk["f"] .* (obs_data.t .- obs_data.t'))
    lik = MvNormal(zeros(length(H_obs)), PDMat(Matrix(Symmetric(kron(Cs, Ct)))))

    # test draws: evenly spaced within each mode (same mode definition as section D)
    n_test = 50
    disc_df = DataFrame(mode=String[], chain=Int[], iter=Int[], dll=Float64[], ll_coarse=Float64[],
                        ll_stored=Float64[], rms_dF_mm=Float64[])
    disc_b  = Dict{String,Vector{Vector{Float64}}}()
    for (name, mask) in ("downstream" => side_down, "upstream" => .!side_down)
        idx = [(c, i) for c in 1:m for i in 1:N if mask[i, c]]
        isempty(idx) && continue
        sel = idx[unique(round.(Int, range(1, length(idx), length=min(n_test, length(idx)))))]
        disc_b[name] = Vector{Vector{Float64}}()
        for (c, i) in sel
            b  = Vector{Float64}(post[c][i, 1:d])
            Fc, Ff = F(b, solver_c), F(b, solver_f)
            lc, lf = logpdf(lik, Fc .- H_obs), logpdf(lik, Ff .- H_obs)
            push!(disc_df, (name, c, burn_in + i, lf - lc, lc, post[c][i, d+2], 1000 * sqrt(mean(abs2, Ff .- Fc))))
            push!(disc_b[name], b)
        end
    end
    CSV.write(joinpath(out, "discretization_test.csv"), disc_df)

    GC.gc()

    # consistency: the rebuilt likelihood must reproduce the stored log-likelihood
    println("\n(F) Discretization test: nx = $(sim_config.nx) vs 128")
    println("max |ll_coarse - ll_stored| = ", maximum(abs.(disc_df.ll_coarse .- disc_df.ll_stored)),
            "  (should be ≈ 0, otherwise the rebuilt likelihood differs from the run's)")

    # per mode: shift of the log-likelihood under the fine solver
    summ = combine(groupby(disc_df, :mode), nrow => :n, :dll => mean => :mean_dll, :dll => std => :sd_dll,
                :dll => minimum => :min_dll, :dll => maximum => :max_dll, :rms_dF_mm => mean => :mean_rms_dF_mm; threads=false)
    display(summ)
    if nrow(summ) == 2
        g = summ.mean_dll[summ.mode .== "downstream"][1] - summ.mean_dll[summ.mode .== "upstream"][1]
        println("change of the mean log-likelihood gap (downstream − upstream) under nx = 128: ", round(g; digits=1))
    end
    println("posterior sd of the log-likelihood (pooled, for scale): ", round(std(vcat([s[:, d+2] for s in post]...)); digits=2))

    # which features does the fine solver reward? (within each mode)
    if show_plots
        cp = plot(xlabel=L"x \ [\mathrm{m}]", ylabel=L"\mathrm{cor}(\Delta\ell, b(x))", legend=:bottomright)
        for (name, bs) in disc_b
            length(bs) < 10 && continue
            B  = reduce(hcat, bs)'
            dl = disc_df.dll[disc_df.mode .== name]
            r  = [std(B[:, j]) > 0 ? cor(dl, B[:, j]) : NaN for j in 1:d]
            plot!(cp, xs, r, label="$name ($(length(bs)) draws)")
        end
        hline!(cp, [-2, 2] ./ sqrt(n_test), color=:gray, linestyle=:dash, label="≈ 5 % (independent draws)")
        vline!(cp, [xs[peak_node]], color=:black, linestyle=:dot, label="truth peak")
        sv(cp, "discretization_correlation")
    end
end