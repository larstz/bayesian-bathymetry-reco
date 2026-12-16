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

# usage: julia evaluate_metrics.jl <experiment_dir> [burn_in]
# Reduced version of evaluate_chains_discrete.jl: only the metrics reported in the paper
# and their convergence diagnostics (reviewer point R1.3).
experiment = ARGS[1]
burn_in    = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20_000
discretization_analysis = false
out        = joinpath(experiment, "metric_diagnostics")
mkpath(out)

function cfgget(cf, keys...; default=nothing)
    v = cf
    for k in keys
        (v isa AbstractDict && haskey(v, k)) || return default
        v = v[k]
    end
    return v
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
chainlbl  = ["chain $(c) (seed $(seeds[c]))" for c in 1:m]

println("Chains (sorted by seed): $seeds, burn-in = $burn_in, kept samples per chain = $N")

###############################################################################
# Metrics (identical definitions to evaluate_chains_discrete.jl)              #
###############################################################################
pchip(v) = PCHIPInterpolation(v, xs; extrapolation=ExtrapolationType.Constant)
b_range  = maximum(exact_b) - minimum(exact_b)

# region split: sensor-informed part vs. part downstream of the last sensor (prior-dominated)
X_SPLIT = 8.0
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
# (A) What Table 1 reports: metrics of the reconstruction                     #
#     (node-wise posterior mean and node-wise posterior median)               #
#     per chain → between-chain spread as empirical Monte Carlo error         #
###############################################################################
reconstructions = [
    "mean"   => ([vec(mean(s[:, 1:d], dims=1)) for s in post],
                 vec(mean(vcat([s[:, 1:d] for s in post]...), dims=1))),
    "median" => ([vec(median(s[:, 1:d], dims=1)) for s in post],
                 vec(median(vcat([s[:, 1:d] for s in post]...), dims=1))),
]

for (kind, (chain_rec, pooled_rec)) in reconstructions
    V = hcat([metrics(b) for b in chain_rec]...)                  # n_met × m
    table_df = DataFrame(metric=metric_names, pooled=metrics(pooled_rec),
                         chain_mean=vec(mean(V, dims=2)), chain_sd=vec(std(V, dims=2)),
                         se=vec(std(V, dims=2)) ./ sqrt(m),
                         chain_min=vec(minimum(V, dims=2)), chain_max=vec(maximum(V, dims=2)),
                         truth=truth_vals)
    for c in 1:m
        table_df[!, Symbol(chainlbl[c])] = V[:, c]
    end
    CSV.write(joinpath(out, "metrics_of_posterior_$(kind).csv"), table_df)
    println("\n(A) Metrics of the posterior $(kind) (se = between-chain sd / √$m):")
    display(table_df[:, 1:8])

    if show_plots
        rp = plot(xs, exact_b, color=:black, label="Exact bathymetry",
                  xlabel=L"x \ [\mathrm{m}]", ylabel=L"b(x) \ [\mathrm{m}]")
        for c in 1:m
            plot!(rp, xs, chain_rec[c], color=:gray, alpha=0.6, linewidth=0.8,
                  label=(c == 1 ? "chain $(kind)s" : ""))
        end
        plot!(rp, xs, pooled_rec, linewidth=2, label="pooled $(kind)")
        scatter!(rp, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
        savefig(rp, joinpath(out, "reconstruction_$(kind).png"))
        savefig(rp, joinpath(out, "reconstruction_$(kind).pdf"))
    end
end

###############################################################################
# (B) Convergence diagnostics of the continuous quantities                    #
#     rank-normalised split-R̂, bulk/tail ESS and MCSE without the lag cap,    #
#     integrated autocorrelation time τ ≈ m·N / ESS_bulk [iterations]         #
###############################################################################
thin_diag = max(1, min(50, fld(N, 400)))      # ESS on thinned draws; valid while thin_diag ≪ τ

function diagnostics(F)                       # F: N × m
    r   = rhat(Chains(reshape(F, N, 1, m)); kind=:rank)[:, :rhat][1]
    cht = Chains(reshape(F[1:thin_diag:end, :], :, 1, m))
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

diag_df = DataFrame(quantity=String[], mean=Float64[], sd=Float64[], q025=Float64[], q975=Float64[],
                    rhat=Float64[], ess_bulk=Float64[], ess_tail=Float64[], mcse=Float64[],
                    tau=Float64[], chain_mean_spread_over_sd=Float64[])
for (name, F) in quantities
    v  = vec(F)
    r, eb, et, mc = diagnostics(F)
    cm = vec(mean(F, dims=1))
    push!(diag_df, (name, mean(v), std(v), quantile(v, 0.025), quantile(v, 0.975),
                    r, eb, et, mc, m * N / eb, (maximum(cm) - minimum(cm)) / std(v)))
end
CSV.write(joinpath(out, "metric_diagnostics.csv"), diag_df)
println("\n(B) Per-draw quantities: posterior summary and convergence diagnostics")
println("    (thinning for ESS/MCSE = $thin_diag; τ in iterations; chain-mean spread in posterior sd)")
display(diag_df)

###############################################################################
# (C) Location of the maximum: shares instead of R̂                           #
###############################################################################
XP     = M[:, 6, :]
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
# (D) Mode-conditional results: split by the side of the first sensor on      #
#     which the maximum of each draw lies (defined without the truth)         #
###############################################################################
side_down = XP .>= s_first                                        # N × m
up_reg    = (xs .> xs[1]) .& (xs .< s_first)
down_reg  = (xs .>= s_first) .& (xs .< xs[end])

mode_df = DataFrame(mode=String[], weight=Float64[], se=Float64[], chain_min=Float64[], chain_max=Float64[],
                    chains_visiting=Int[], n_draws=Int[], secondary_max_mm=Float64[])
mode_res = Dict{String,Any}()
for (name, mask) in ("maximum downstream of first sensor" => side_down,
                     "maximum upstream of first sensor"   => .!side_down)
    w = vec(mean(mask, dims=1))                                   # weight per chain
    S = reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m])     # pooled draws of this mode
    n = size(S, 1)
    n == 0 && continue
    other = name == "maximum downstream of first sensor" ? up_reg : down_reg
    sec   = mean(maximum(S[:, other], dims=2))                    # mean height of the largest bump on the other side
    push!(mode_df, (name, mean(w), std(w) / sqrt(m), minimum(w), maximum(w), count(w .> 0.01), n, 1000sec))
    n >= 100 || continue                                          # too few draws for summaries
    μ  = vec(mean(S, dims=1))
    md = vec(median(S, dims=1))
    lo = [quantile(S[:, j], 0.025) for j in 1:d]
    hi = [quantile(S[:, j], 0.975) for j in 1:d]
    mode_res[name] = (weight=mean(w), μ=μ, md=md, lo=lo, hi=hi, met_mean=metrics(μ), met_median=metrics(md))
end
CSV.write(joinpath(out, "modes.csv"), mode_df)
println("\n(D) Modes by side of the maximum (weights: mean over chains, se = sd/√$m;",
        " secondary_max = mean height of the largest bump on the other side):")
display(mode_df)

modemet_df = DataFrame(metric=metric_names, truth=truth_vals)
for (name, r) in mode_res
    short = startswith(name, "maximum downstream") ? "downstream" : "upstream"
    modemet_df[!, Symbol("$(short)_mean")]   = r.met_mean
    modemet_df[!, Symbol("$(short)_median")] = r.met_median
end
CSV.write(joinpath(out, "metrics_by_mode.csv"), modemet_df)
println("Metrics of the mode-conditional mean and median reconstruction:")
display(modemet_df)
any(mode_df.chains_visiting .== 1) &&
    @warn "a mode is visited by only one chain (> 1 % of its draws): its weight is not determined"

###############################################################################
# (E) Region split check: posterior sd per node, optionally against a         #
#     prior-only run (usage: ... <experiment_dir> <burn_in> <prior_dir>)      #
###############################################################################
pooled_draws = reduce(vcat, [s[:, 1:d] for s in post])
post_sd      = vec(std(pooled_draws, dims=1))
sd_df        = DataFrame(x=xs, posterior_sd=post_sd)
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
    sd_df.ratio    = post_sd ./ prior_sd                           # ≈ 1: prior-dominated, ≪ 1: data-informed
    for (name, msk) in ("x < $X_SPLIT" => inner, "x ≥ $X_SPLIT" => outer)
        println("posterior/prior sd, $name: median = $(round(median(sd_df.ratio[msk]); digits=3)), ",
                "range = $(round.(extrema(sd_df.ratio[msk]); digits=3))")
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
lags = unique(round.(Int, exp10.(range(0, log10(fld(N, 2)), length=80))))   # log-spaced, up to N/2

fname(s) = replace(lowercase(s), r"[^a-z0-9]+" => "_")
sv(p, f) = (savefig(p, joinpath(out, f * ".png")); savefig(p, joinpath(out, f * ".pdf")))

if show_plots
    it = 1:max(1, fld(N, 4000)):N
    for (name, F) in quantities
        tp = plot(xlabel="Iteration after burn-in", ylabel=name)
        ap = plot(xlabel="Lag", ylabel="Autocorrelation", xscale=:log10)
        for c in 1:m
            plot!(tp, it, F[it, c], label=chainlbl[c], linewidth=0.5)
            plot!(ap, lags, acf(F[:, c], lags), label=chainlbl[c])
        end
        hline!(ap, [0.0], color=:black, linestyle=:dash, label="")
        sv(tp, "trace_" * fname(name))
        sv(ap, "acf_" * fname(name))
    end

    pk = plot(xlabel=L"\mathrm{position\ of\ maximum} \ [\mathrm{m}]", ylabel="posterior probability",
              xlims=(xs[1], min(xs[end], 8.0)))
    for c in 1:m
        plot!(pk, xs, [mean(XP[:, c] .== x) for x in xs], label=chainlbl[c])
    end
    vline!(pk, [xs[peak_node]], color=:black, linestyle=:dash, label="truth")
    vline!(pk, [s_first], color=:gray, linestyle=:dot, label="first sensor")
    sv(pk, "max_location")

    # mode-conditional reconstruction (class mean, central 95 % interval of the draws in the class)
    pm = plot(xs, exact_b, color=:black, label="Exact bathymetry",
              xlabel=L"x \ [\mathrm{m}]", ylabel=L"b(x) \ [\mathrm{m}]", legend=:topright)
    for (name, short) in (("maximum downstream of first sensor", "downstream"),
                          ("maximum upstream of first sensor", "upstream"))
        haskey(mode_res, name) || continue
        r = mode_res[name]
        plot!(pm, xs, r.μ, ribbon=(r.μ .- r.lo, r.hi .- r.μ), fillalpha=0.25,
              label="maximum $(short) of first sensor ($(round(100r.weight; digits=0)) %)")
    end
    scatter!(pm, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    sv(pm, "bathy_by_mode")

    # posterior sd per node (and ratio to the prior-only run, if given)
    psd = plot(xs, 1000 .* post_sd, xlabel=L"x \ [\mathrm{m}]", ylabel="sd [mm]", label="posterior")
    hasproperty(sd_df, :prior_sd) && plot!(psd, xs, 1000 .* sd_df.prior_sd, label="prior only")
    vline!(psd, [X_SPLIT], color=:gray, linestyle=:dash, label="x = $X_SPLIT m")
    scatter!(psd, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    # per mode sd
    for (name, mask) in ("downstream" => side_down, "upstream" => .!side_down)
        S = reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m])
        plot!(psd, xs, 1000 .* vec(std(S, dims=1)), label="sd, maximum $name")
    end
    sv(psd, "posterior_sd")
    if hasproperty(sd_df, :ratio)
        prt = plot(xs[2:end-1], sd_df.ratio[2:end-1], xlabel=L"x \ [\mathrm{m}]", ylabel="posterior sd / prior sd", label="")
        hline!(prt, [1.0], color=:black, linestyle=:dot, label="")
        vline!(prt, [X_SPLIT], color=:gray, linestyle=:dash, label="x = $X_SPLIT m")
        scatter!(prt, sensors, fill(minimum(sd_df.ratio[2:end-1]), length(sensors)), label="Sensor locations",
                 color=:black, markersize=6, marker=:star5)
        sv(prt, "sd_ratio")
    end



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