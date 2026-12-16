using Pkg
Pkg.activate(".")

using BathymetryReco
using DataFrames
using Statistics
using Serialization
using Dates
using CSV
using LaTeXStrings
using MCMCChains
using Plots
using Distributions
using DataInterpolations
using TOML
using LinearAlgebra

include("my_theme.jl")
theme(:custom)

show_plots = true

# usage: julia evaluate_chains_discrete.jl <experiment_dir> [burn_in]
experiment = ARGS[1]
burn_in    = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 20_000

# robust config access: returns `default` if a section or key is missing (older / real-data / correlated-ll configs)
function cfgget(cf, keys...; default=nothing)
    v = cf
    for k in keys
        (v isa AbstractDict && haskey(v, k)) || return default
        v = v[k]
    end
    return v
end

###############################################################################
# Load chains: one run directory per seed, sorted by seed so that chain i is  #
# the same seed (and the same initial state) for every prior                  #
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
allunique(seeds) || @warn "several runs share a seed: $(seeds)"

# reproducibility: all runs must share code version and setup
for (sec, key) in (("run_info", "git_commit"), ("run_info", "uncommitted_changes"),
                   ("sampler", "prior"), ("sampler", "proposal"), ("sampler", "stepsize"),
                   ("sampler", "likelihood_sigma"), ("observation", "path"))
    vals = unique([get(get(cf, sec, Dict()), key, missing) for cf in cfgs])
    length(vals) > 1 && @warn "runs differ in $sec.$key" vals
end
any(cf -> get(get(cf, "run_info", Dict()), "uncommitted_changes", false), cfgs) &&
    @warn "runs were made with uncommitted changes: the git commit alone does not reproduce them"

n_params = cfgget(cfg, "sampler", "nx"; default=64)
n_chains = length(chains)
d        = n_params
free     = 2:d-1                       # masked boundary parameters are zero

samples = deserialize.(chains)         # columns: θ (1:d), log post (d+1), log lik (d+2), log prior (d+3), acc. rate (d+4)
lens    = [size(s, 1) for s in samples]
has_logprior = all(size(s, 2) >= d + 4 for s in samples)   # newer chains: θ, log post, log lik, log prior, acc. rate
max_samples = minimum(lens)
all(lens .== max_samples) || @warn "chains have different lengths $(lens); truncating all to $max_samples"
trunc_samples = [s[1:max_samples, :] for s in samples]
max_samples > burn_in + 10 || error("burn-in ($burn_in) leaves no samples (chain length $max_samples)")
post  = [s[burn_in+1:end, :] for s in trunc_samples]   # post-burn-in, every statistic below uses these
m     = length(post)

raw_chain_tensor  = cat(trunc_samples...; dims=3)      # iterations × columns × chains
chain_tensor      = raw_chain_tensor[burn_in+1:end, 1:d, :]
initial           = raw_chain_tensor[1, 1:d, :]
chain_tensor_free = chain_tensor[:, free, :]

xs      = collect(LinRange(Float64.(cfgget(cfg, "simulation", "xbounds"; default=[1.5, 15.0]))..., d))
xf      = xs[free]
sid     = cfgget(cfg, "observation", "sensor_id")
sensors = sid !== nothing ? [3.5, 5.5, 7.5][Int.(sid) .- 1] :            # same id → position map as the loaders
          Float64.(cfgget(cfg, "simulation", "sensor_position"; default=[3.5, 5.5, 7.5]))
exact_b = exp_bathymetry(xs)
bathy_type = cfgget(cfg, "simulation", "bathymetry"; default="exact_bathy")
cfgget(cfg, "observation", "real_data"; default=true) == false && bathy_type != "exact_bathy" &&
    @warn "toy data generated from bathymetry '$bathy_type': truth-based metrics and coverage use exp_bathymetry and are not meaningful"
peak_node = argmax(exact_b)                                          # node 13 for nx = 64
chainlbl  = ["chain $(c) (seed $(seeds[c]))" for c in eachindex(seeds)]
seedlbl   = reshape(chainlbl, 1, :)

regions = ("all free" => trues(length(xf)), "x < 8 m" => xf .< 8.0,
           "2 m ≤ x < 8 m" => (xf .>= 2.0) .& (xf .< 8.0), "x ≥ 8 m" => xf .>= 8.0)

println("Chains (sorted by seed): ", seeds, ", burn-in = $burn_in, kept samples per chain = $(size(chain_tensor, 1))")

if show_plots
    init_plot = plot(xs, initial, label=seedlbl, xlabel=L"x \ [\mathrm{m}]", ylabel=L"b(x) \ [\mathrm{m}]", title="Initial Samples")
    savefig(init_plot, experiment*"/bathy_initial.png")
    savefig(init_plot, experiment*"/bathy_initial.pdf")
end

###############################################################################
# Convergence diagnostics                                                     #
###############################################################################
rh = rhat(Chains(chain_tensor_free); kind=:rank)[:, :rhat]   # rank-normalised split-R̂ per free node

# ESS/MCSE without the default lag cap (maxlag = 250 caps ESS at ≈ N/501).
# Thinning keeps the autocovariance sum cheap; maxlag = n lets MCMCDiagnosticTools truncate
# only by Geyer's criterion (it internally limits maxlag to the split-chain length - 4).
thin_diag = max(1, min(50, fld(size(chain_tensor_free, 1), 400)))   # keep ≥ 400 draws per chain for the ESS estimate
function ess_uncapped(tensor; thin=thin_diag)
    ch = Chains(tensor[1:thin:end, :, :])
    n  = size(ch, 1)
    eb = ess(ch; kind=:bulk, maxlag=n)[:, :ess]
    et = ess(ch; kind=:tail, maxlag=n)[:, :ess]
    mc = mcse(ch; maxlag=n)[:, :mcse]
    return eb, et, mc
end
ess_bulk, ess_tail, mcse_m = ess_uncapped(chain_tensor_free)

conv_df = DataFrame(region=String[], rhat_max=Float64[], rhat_median=Float64[], n_rhat_gt_101=Int[],
                    ess_bulk_min=Float64[], ess_bulk_median=Float64[], ess_tail_min=Float64[], mcse_max=Float64[])
for (name, msk) in regions
    push!(conv_df, (name, maximum(rh[msk]), median(rh[msk]), count(rh[msk] .> 1.01),
                    minimum(ess_bulk[msk]), median(ess_bulk[msk]), minimum(ess_tail[msk]), maximum(mcse_m[msk])))
end
CSV.write(joinpath(experiment, "convergence.csv"), conv_df); display(conv_df)

# per-chain overview, including the χ² check of the known-σ likelihood
# χ² only for the iid Gaussian likelihood with stored σ; otherwise `missing`
σ_cfg  = cfgget(cfg, "sampler", "likelihood_sigma")
rate   = cfgget(cfg, "observation", "sensor_rate")
tint   = cfgget(cfg, "simulation", "tinterval")
do_chi2 = lowercase(string(cfgget(cfg, "likelihood", "type"; default="iid"))) == "iid" &&
          σ_cfg !== nothing && rate !== nothing && tint !== nothing
if do_chi2
    σ_lik = Float64.(σ_cfg)
    n_t   = length(0:rate:tint)          # loaders keep t ∈ 0:sensor_rate:tinterval → 1001; check once against size(obs_data.H, 1)
    C_ll  = -n_t * sum(log.(sqrt(2π) .* σ_lik))    # Gaussian normalisation constant contained in the stored log likelihood
    n_obs = n_t * length(σ_lik)
else
    println("χ² check skipped (no iid likelihood with stored σ, sensor_rate and tinterval in the config)")
end

acc    = [mean(any(s[i, 1:d] .!= s[i-1, 1:d]) for i in 2:size(s, 1)) for s in post]
logp   = [mean(s[:, d+1]) for s in post]
maxlp  = [maximum(s[:, d+1]) for s in post]
loglk  = [mean(s[:, d+2]) for s in post]
logpri = has_logprior ? [mean(s[:, d+3]) for s in post] : fill(missing, m)
chi2   = do_chi2 ? 2 .* (C_ll .- loglk) : fill(missing, m)      # posterior mean of Σ r²/σ²
chain_df = DataFrame(chain=1:m, seed=seeds, acceptance=acc, mean_logp=logp, max_logp=maxlp,
                     mean_loglik=loglk, mean_logprior=logpri, mean_chi2=chi2)
CSV.write(joinpath(experiment, "chains_overview.csv"), chain_df); display(chain_df)
do_chi2 && println("χ² reference: n_obs = $n_obs, sd of χ²(n_obs) = $(round(sqrt(2n_obs); digits=1))")

###############################################################################
# Check for multiple modes                                                    #
#                                                                             #
# Screening without prior knowledge of the mode structure:                    #
#   bimodality coefficient per node (> 5/9 suggests bimodality, screening)    #
#   direction of largest between-/within-chain variance ratio and PC1         #
# Corner plots of the most bimodal nodes, the true peak node and one          #
# prior-dominated node (≈ 10 m), pooled and coloured by chain.                #
###############################################################################
N   = size(chain_tensor_free, 1)
X   = reduce(vcat, [chain_tensor_free[:, :, c] for c in 1:m])   # pooled samples, (N·m) × n_free
cid = repeat(1:m, inner=N)

function bimodality_coefficient(x)
    n = length(x); z = (x .- mean(x)) ./ std(x)
    g = mean(z .^ 3); k = mean(z .^ 4) - 3
    return (g^2 + 1) / (k + 3 * (n - 1)^2 / ((n - 2) * (n - 3)))
end
bc = [bimodality_coefficient(X[:, j]) for j in 1:length(free)]

thin_mm = max(1, fld(size(X, 1), 50_000))                        # ≈ 50 000 thinned samples
Xt, ct  = X[1:thin_mm:end, :], cid[1:thin_mm:end]
Z   = (Xt .- mean(Xt, dims=1)) ./ std(Xt, dims=1)
Fs  = svd(Z)
Wc  = mean([cov(Z[ct .== c, :]) for c in 1:m])                     # within-chain covariance
Bc  = cov(reduce(vcat, [mean(Z[ct .== c, :], dims=1) for c in 1:m])) # between-chain covariance of the chain means
Eg  = eigen(Symmetric(Bc), Symmetric(Wc + 1e-8I))
vbw = Eg.vectors[:, end] ./ norm(Eg.vectors[:, end])
proj = Z * vbw
println("multimodality screening: max bimodality coefficient = $(round(maximum(bc); digits=3)) at x = $(round(xf[argmax(bc)]; digits=2)) m; ",
        "largest between/within-chain variance ratio = $(round(Eg.values[end]; digits=3)); PC1 variance share = ",
        round(Fs.S[1]^2 / sum(Fs.S .^ 2); digits=3))
CSV.write(joinpath(experiment, "multimodality_nodes.csv"),
          DataFrame(x=xf, bimodality_coefficient=bc, pc1_loading=Fs.V[:, 1], between_within_loading=vbw))

# corner plot: 1D histograms on the diagonal, 2D histograms (or scatter coloured by group) below
function corner(V, names; bins=60, thin=10, groups=nothing, panel=230)
    idx = 1:thin:size(V, 1)
    V   = V[idx, :]
    g   = groups === nothing ? nothing : groups[idx]
    k   = size(V, 2)
    plts = []
    for i in 1:k, j in 1:k
        if i == j
            p = histogram(V[:, i], bins=bins, normalize=:pdf, label="", color=:steelblue, linecolor=:match)
        elseif i > j
            p = g === nothing ?
                histogram2d(V[:, j], V[:, i], bins=bins, normalize=:pdf, colorbar=false, c=:viridis) :
                scatter(V[:, j], V[:, i], group=g, markersize=1.5, markerstrokewidth=0, alpha=0.4,
                        legend=(i == k && j == 1 ? :topright : false))
        else
            p = plot(framestyle=:none)
        end
        i == k ? xlabel!(p, names[j]) : plot!(p, xformatter=_ -> "")
        j == 1 && i > 1 ? ylabel!(p, names[i]) : plot!(p, yformatter=_ -> "")
        push!(plts, p)
    end
    return plot(plts..., layout=(k, k), size=(panel * k, panel * k), margin=1Plots.mm)
end
# truth markers: dashed line on the diagonal, star in the lower panels; NaN/missing entries are skipped
function add_truth!(pc, truth, k; color=:red)
    has(t) = !(t === missing || (t isa Number && isnan(t)))
    for i in 1:k, j in 1:i
        sp = pc[(i - 1) * k + j]
        if i == j
            has(truth[i]) && vline!(sp, [truth[i]], color=color, linestyle=:dash, linewidth=1.5, label="")
        elseif has(truth[i]) && has(truth[j])
            scatter!(sp, [truth[j]], [truth[i]], color=color, marker=:star5, markersize=7, markerstrokewidth=0.5, label="")
        elseif has(truth[j])
            vline!(sp, [truth[j]], color=color, linestyle=:dash, linewidth=1, label="")
        elseif has(truth[i])
            hline!(sp, [truth[i]], color=color, linestyle=:dash, linewidth=1, label="")
        end
    end
    return pc
end
sv(p, f) = (savefig(p, joinpath(experiment, f * ".png")); savefig(p, joinpath(experiment, f * ".pdf")))

if show_plots
    pbc = plot(xf, bc, xlabel=L"x \ [\mathrm{m}]", ylabel="bimodality coefficient", label="")
    hline!(pbc, [5 / 9], color=:red, linestyle=:dash, label="5/9")
    scatter!(pbc, sensors, fill(minimum(bc), length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    sv(pbc, "bimodality_coefficient")

    pld = plot(xf, [Fs.V[:, 1] vbw], label=["PC1 loading" "between/within-chain direction"], xlabel=L"x \ [\mathrm{m}]", ylabel="loading")
    sv(pld, "mode_direction_loadings")
    sv(histogram(proj, bins=100, normalize=:pdf, label="", xlabel="projection on between/within-chain direction"),
       "mode_direction_histogram")
    ptr = plot(xlabel="sample (after burn-in, thinned)", ylabel="projection")
    for c in 1:m
        pc_ = proj[ct .== c]
        st  = max(1, fld(length(pc_), 2000))
        plot!(ptr, 1:st:length(pc_), pc_[1:st:end], label=chainlbl[c], linewidth=0.5)
    end
    sv(ptr, "mode_direction_trace")

    # nodes: the three most bimodal nodes, the true peak node and one prior-dominated node
    jsel = sort(unique([partialsortperm(bc, 1:min(3, length(bc)), rev=true); peak_node - 1; argmin(abs.(xf .- 10.0))]))
    nlab = ["b($(round(xf[j]; digits=2)) m)" for j in jsel]
    pn = corner(X[:, jsel], nlab)
    add_truth!(pn, exact_b[free][jsel], length(jsel))
    sv(pn, "corner_nodes")
    sv(corner(X[:, jsel], nlab; groups=repeat(chainlbl, inner=N), thin=20), "corner_nodes_by_chain")
end

###############################################################################
# Compute derived statistics for bumps                                        #
#                                                                             #
# Per sample (no hand-picked nodes):                                          #
#   τ        simultaneous 95 % noise threshold of the prior-dominated region   #
#            x ≥ 8 m (95 % quantile of the per-sample maximum there)          #
#   centre, spread, volume   of the bathymetry above τ                        #
#   peak position / height   position and value of the maximum (no τ)        #
# Probabilities are means over chains, se = sd / √m (95 % ≈ ± t(m-1)·se).     #
# Classes split at the first sensor: the maximum never fell in 2.6–3.6 m, so  #
# any cut in that gap gives the same result (check the peak-position plot).   #
###############################################################################
Δx      = xs[2] - xs[1]
s_first = minimum(sensors)                                       # first measuring sensor
down    = xf .>= 8.0
full(i, c) = [0; chain_tensor_free[i, :, c]; 0]

τ_marg = quantile(vec(X[:, down]), 0.975)                          # per node (robustness check)
τ_sim  = quantile(vec(maximum(X[:, down], dims=2)), 0.95)          # per sample (used below)
println("noise threshold: τ marginal = $(round(1000τ_marg; digits=1)) mm, τ simultaneous = $(round(1000τ_sim; digits=1)) mm")

function excess_features(b, τ)
    w  = max.(b .- τ, 0)
    sw = sum(w)
    sw == 0 && return (NaN, NaN, 0.0)
    xc = sum(xs .* w) / sw
    return (xc, sqrt(sum((xs .- xc) .^ 2 .* w) / sw), sw * Δx)    # centre [m], spread [m], volume above τ [m²]
end
E   = [excess_features(full(i, c), τ_sim) for i in 1:N, c in 1:m]
XC, SP, VOL = getindex.(E, 1), getindex.(E, 2), getindex.(E, 3)
XP  = [xs[argmax(full(i, c))] for i in 1:N, c in 1:m]               # position of the maximum
H   = [maximum(chain_tensor_free[i, :, c]) for i in 1:N, c in 1:m]  # peak height
LL  = hcat([s[:, d+2] for s in post]...)
LP  = has_logprior ? hcat([s[:, d+3] for s in post]...) : fill(NaN, N, m)
xc_t, s_t, vol_t = excess_features(exact_b, τ_sim)
xp_t, h_t = xs[peak_node], maximum(exact_b)
println("samples with nothing above τ: ", round(100 * mean(isnan.(XC)); digits=2), " %")

# ---- hierarchical classes: spread → single/multi; single → side of first sensor; multi → share across it ----
SPREAD_CUT, SHARE_LO, SHARE_HI = 0.34, 0.1, 0.9
EX  = max.(chain_tensor_free .- τ_sim, 0)                                  # N × n_free × m
Mu  = dropdims(sum(EX[:, xf .< s_first, :], dims=2), dims=2)
Md  = dropdims(sum(EX[:, (xf .>= s_first) .& (xf .< 8.0), :], dims=2), dims=2)
PS  = Md ./ (Mu .+ Md)                                                     # NaN if no excess before 8 m
valid  = .!isnan.(XC)
single = valid .& (SP .<= SPREAD_CUT)
across = (SHARE_LO .<= PS) .& (PS .<= SHARE_HI)                            # false for NaN
h_down         = single .& (XC .>= s_first)
h_up           = single .& (XC .< s_first)
h_multi_across = valid .& .!single .& across
h_multi_other  = valid .& .!single .& .!across

# ---- feature summary and convergence per feature ------------------------------------------
feats = [("peak_position", XP, xp_t), ("peak_height", H, h_t), ("centre", XC, xc_t),
         ("spread", SP, s_t), ("volume_above_tau", VOL, vol_t), ("loglik", LL, NaN)]
feat_df = DataFrame(feature=String[], truth=Float64[], median=Float64[], q025=Float64[], q975=Float64[],
                    chain_median_min=Float64[], chain_median_max=Float64[],
                    rhat=Union{Missing,Float64}[], ess_bulk=Union{Missing,Float64}[])
for (name, F, tv) in feats
    v  = filter(isfinite, vec(F))
    q  = quantile(v, [0.025, 0.5, 0.975])
    cm = [median(filter(isfinite, F[:, c])) for c in 1:m]
    if all(isfinite, F)
        r   = rhat(Chains(reshape(F, N, 1, m)), kind=:rank)[:, :rhat][1]
        cht = Chains(reshape(F[1:thin_diag:end, :], :, 1, m))
        e   = ess(cht; kind=:bulk, maxlag=size(cht, 1))[:, :ess][1]
    else
        r, e = missing, missing                                   # centre/spread undefined for samples with nothing above τ
    end
    push!(feat_df, (name, tv, q[2], q[1], q[3], minimum(cm), maximum(cm), r, e))
end
CSV.write(joinpath(experiment, "derived_features.csv"), feat_df)
println("Derived features (truth on the reconstruction grid; volume/centre/spread above τ):"); display(feat_df)

# ---- probabilities of events, per chain ----------------------------------------------------
events = ["maximum downstream of first sensor"   => XP .>= s_first,
          "maximum at true node ± 1"             => abs.(XP .- xp_t) .<= 1.01Δx,
          "maximum upstream of first sensor"     => XP .< s_first,
          "centre within ±0.25 m of true centre" => .!isnan.(XC) .& (abs.(XC .- xc_t) .<= 0.25),
          "volume above τ below truth"           => VOL .< vol_t,
          "single bump, at/after first sensor"   => h_down,
          "single bump, before first sensor"     => h_up,
          "split across first sensor"            => h_multi_across,
          "multi, other"                         => h_multi_other]
prob_df = DataFrame(event=String[], pooled=Float64[], se=Float64[], chain_min=Float64[], chain_max=Float64[])
pchain  = zeros(length(events), m)
for (k, (name, B)) in enumerate(events)
    pc = vec(mean(B, dims=1)); pchain[k, :] = pc
    push!(prob_df, (name, mean(pc), std(pc) / sqrt(m), minimum(pc), maximum(pc)))
end
for c in 1:m
    prob_df[!, Symbol(chainlbl[c])] = pchain[:, c]
end
CSV.write(joinpath(experiment, "derived_probabilities.csv"), prob_df)
println("Event probabilities (se over chains; 95 % interval ≈ ± t(m-1) · se):"); display(prob_df[:, 1:5])
side = XP .>= s_first
for c in 1:m
    println(chainlbl[c], ": ", count(side[2:end, c] .!= side[1:end-1, c]), " switches of the maximum across the first sensor")
end

# ---- classes by side of the maximum + centre window -----------------------------------------
function class_stats(mask)
    S = reduce(vcat, [chain_tensor_free[mask[:, c], :, c] for c in 1:m])
    n = size(S, 1)
    n >= 100 || return nothing                                    # skip (almost) empty classes
    μ  = [0; vec(mean(S, dims=1)); 0]
    lo = [0; [quantile(S[:, j], 0.025) for j in axes(S, 2)]; 0]
    hi = [0; [quantile(S[:, j], 0.975) for j in axes(S, 2)]; 0]
    inb = (lo .<= exact_b) .& (exact_b .<= hi)
    bmp = (xs .>= 3.6) .& (xs .<= 4.55)
    sel(M) = filter(isfinite, reduce(vcat, [M[mask[:, c], c] for c in 1:m]))
    return (μ=μ, lo=lo, hi=hi, n=n, weight=n / (N * m),
            nrmse=sqrt(mean((μ .- exact_b) .^ 2)) / (maximum(exact_b) - minimum(exact_b)) * 100,
            peak=maximum(μ), peakx=xs[argmax(μ)], cov_bump=mean(inb[bmp]), cov_x_lt_8=mean(inb[(xs .> xs[1]) .& (xs .< 8.0)]),
            loglik=mean(sel(LL)), logprior=has_logprior ? mean(sel(LP)) : NaN, volume=mean(sel(VOL)))
end
classes = ["maximum downstream of first sensor"   => side,
           "maximum upstream of first sensor"     => .!side]
class_df = DataFrame(class=String[], weight=Float64[], n=Int[], nrmse=Float64[], peak=Float64[], peak_x=Float64[],
                     cov_bump=Float64[], cov_x_lt_8=Float64[], mean_loglik=Float64[], mean_logprior=Float64[], mean_volume=Float64[])
class_res = Dict{String,Any}()
for (name, mask) in classes
    r = class_stats(mask)
    r === nothing && continue
    class_res[name] = r
    push!(class_df, (name, r.weight, r.n, r.nrmse, r.peak, r.peakx, r.cov_bump, r.cov_x_lt_8, r.loglik, r.logprior, r.volume))
end
CSV.write(joinpath(experiment, "derived_classes.csv"), class_df)
println("Classes (bands are central 95 % intervals):"); display(class_df)

if show_plots
    # position of the maximum: pooled and per chain
    pk = plot(xlabel="position of maximum height [m]", ylabel="posterior probability", xlims=(xs[1], min(xs[end], 8.0)))
    for c in 1:m
        plot!(pk, xs, [mean(XP[:, c] .== x) for x in xs], color=:gray, alpha=0.5, linewidth=0.8, label=(c == 1 ? "chains" : ""))
    end
    plot!(pk, xs, [mean(XP .== x) for x in xs], marker=:circle, markersize=3, linewidth=2, label="pooled")
    vline!(pk, [xp_t], color=:black, linestyle=:dash, label="truth")
    vline!(pk, [s_first], color=:gray, linestyle=:dot, label="first sensor")
    sv(pk, "peak_position")

    # reconstruction per side of the first sensor
    pcls = plot(xs, exact_b, color=:black, label="Exact bathymetry", xlabel=L"x \ [\mathrm{m}]", ylabel=L"b(x) \ [\mathrm{m}]")
    for (name, _) in classes[1:2]
        haskey(class_res, name) || continue
        r = class_res[name]
        plot!(pcls, xs, r.μ, ribbon=(r.μ .- r.lo, r.hi .- r.μ), fillalpha=0.25, label="$(name) ($(round(100r.weight; digits=0)) %)")
    end
    scatter!(pcls, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    plot!(pcls, legend=:outerbottom)
    sv(pcls, "bathy_by_peak_side")

    # per-chain histograms of the derived features
    for (name, F, tv) in feats
        ph = histogram(filter(isfinite, vec(F)), bins=80, normalize=:pdf, alpha=0.3, label="pooled", xlabel=replace(name, "_" => " "))
        for c in 1:m
            stephist!(ph, filter(isfinite, F[:, c]), bins=80, normalize=:pdf, label=chainlbl[c])
        end
        isfinite(tv) && vline!(ph, [tv], color=:red, linestyle=:dash, linewidth=1.5, label="truth")
        sv(ph, "feature_hist_" * name)
    end

    # corner plot of the derived features (log likelihood of the truth needs a forward solve → no marker)
    okf  = .!isnan.(vec(XC))
    Dm   = hcat(vec(XP), vec(H), vec(XC), vec(SP), vec(VOL), vec(LL))[okf, :]
    flab = ["peak position [m]", "peak height [m]", "centre [m]", "spread [m]", "volume above τ [m²]", "log likelihood"]
    pf = corner(Dm, flab)
    add_truth!(pf, [xp_t, h_t, xc_t, s_t, vol_t, NaN], length(flab))
    sv(pf, "corner_features")
end

###############################################################################
# Per-chain and pooled estimates                                              #
###############################################################################
mean_bathys = hcat([vec(mean(s[:, 1:d], dims=1)) for s in post]...)
map_bathys  = hcat([s[argmax(s[:, d+1]), 1:d] for s in post]...)   # best post-burn-in sample per chain
median_bathys = hcat([vec(median(s[:,1:d], dims=1)) for s in post]...)

# pooled metrics
pooled_mean = vec(mean(mean_bathys, dims=2))                         # chains have equal length
best_chain  = argmax(maxlp)
pooled_map  = post[best_chain][argmax(post[best_chain][:, d+1]), 1:d]
pooled_median = vec(median(vcat([s[:, 1:d] for s in post]...), dims=1))

hpds     = [hpd(Chains(chain_tensor_free[:, :, c]); alpha=0.05) for c in 1:m]   # 95% HPD per chain
hpd_pool = hpd(Chains(chain_tensor_free); alpha=0.05)                            # 95% HPD of the pooled draws

hpd_lower = hcat([h[:, :lower] for h in hpds]...)
hpd_upper = hcat([h[:, :upper] for h in hpds]...)
pool_lo   = hpd_pool[:, :lower]
pool_hi   = hpd_pool[:, :upper]

###############################################################################
# Coverage of the truth by the 95% HPD (single noise realisation!)            #
###############################################################################
truth_f   = exact_b[free]
cov_chain = (truth_f .>= hpd_lower) .& (truth_f .<= hpd_upper)   # n_free × n_chains
cov_pool  = (truth_f .>= pool_lo) .& (truth_f .<= pool_hi)

coverage_df = DataFrame(region=String[], pooled=Float64[], chain_mean=Float64[], chain_min=Float64[], chain_max=Float64[])
for (name, msk) in regions
    per_chain = vec(mean(cov_chain[msk, :], dims=1))
    push!(coverage_df, (name, mean(cov_pool[msk]), mean(per_chain), minimum(per_chain), maximum(per_chain)))
end
CSV.write(joinpath(experiment, "coverage.csv"), coverage_df); display(coverage_df)

half_width = (pool_hi .- pool_lo) ./ 2
nodes_df = DataFrame(node=collect(free), x=xf, truth=truth_f, pooled_mean=pooled_mean[free],
                     hpd_lower=pool_lo, hpd_upper=pool_hi, covered=cov_pool,
                     err_over_halfwidth=(pooled_mean[free] .- truth_f) ./ half_width,
                     rhat=rh, ess_bulk=ess_bulk)
CSV.write(joinpath(experiment, "nodes.csv"), nodes_df)
println("Nodes whose pooled 95% HPD misses the truth: ",
        isempty(findall(.!cov_pool)) ? "none" : round.(xf[.!cov_pool]; digits=2))

###############################################################################
# Memory of the initial state (downstream means ≈ starting points?)           #
###############################################################################
init_df = DataFrame(region=String[], chain=String[], cor_init_mean=Union{Missing,Float64}[])
for (name, msk) in regions, c in 1:m
    ini = initial[free, c][msk]
    push!(init_df, (name, chainlbl[c], std(ini) > 0 ? cor(ini, mean_bathys[free, c][msk]) : missing))   # missing for a flat start
end
CSV.write(joinpath(experiment, "init_memory.csv"), init_df)
display(unstack(init_df, :region, :chain, :cor_init_mean))

###############################################################################
# Within-chain posterior correlation of neighbouring nodes (ridge check)      #
###############################################################################
C_within = mean([cor(chain_tensor_free[:, :, c]) for c in 1:m])   # n_free × n_free, averaged over chains
lag1     = [C_within[i, i+1] for i in 1:length(free)-1]
xmid     = (xf[1:end-1] .+ xf[2:end]) ./ 2
CSV.write(joinpath(experiment, "neighbour_correlation.csv"), DataFrame(x_mid=xmid, cor_lag1=lag1))
CSV.write(joinpath(experiment, "posterior_correlation_within.csv"), DataFrame(C_within, ["node_$(j)" for j in free]))
bump = findall(3.8 .<= xf .<= 4.55)                                 # free indices around the bump (nodes 12–15 for nx = 64)
println("Within-chain correlation around the bump (x = ", round.(xf[bump]; digits=2), "):")
display(round.(C_within[bump, bump]; digits=2))

###############################################################################
# Summary statistics for the bathymetry                                       #
###############################################################################
pchip(v) = PCHIPInterpolation(v, xs; extrapolation=ExtrapolationType.Constant)
function bathy_metrics(bathy)
    nrmse = vec(sqrt.(mean((bathy .- exact_b).^2, dims=1)) ./ (maximum(exact_b) - minimum(exact_b)) .* 100)
    rl2   = vec(sqrt.(sum((bathy .- exact_b).^2, dims=1)) ./ sqrt(sum(exact_b.^2)) .* 100)
    rlinf = vec(maximum(abs.(bathy .- exact_b), dims=1) ./ maximum(exact_b) .* 100)
    peak  = [pchip(collect(b))(4.0) for b in eachcol(bathy)]
    mx    = vec(maximum(bathy, dims=1))
    mxloc = xs[[argmax(b) for b in eachcol(bathy)]]
    n13   = vec(bathy[peak_node, :])
    return [nrmse, rl2, rlinf, peak, mx, mxloc, n13]
end
metric_names = ["1-NRMSE", "2-rL2", "3-rLinf", "4-peak", "5-max", "6-max_loc", "7-max id $(peak_node)"]
# reference values of the truth as represented on the reconstruction grid (0.2 m is not a grid value)
truth_vals   = [0.0, 0.0, 0.0, pchip(exact_b)(4.0), maximum(exact_b), xs[argmax(exact_b)], exact_b[peak_node]]

for (kind, bathy, pooled) in [(:mean, mean_bathys, pooled_mean), (:map, map_bathys, pooled_map), (:median, median_bathys, pooled_median)]
    vals   = bathy_metrics(bathy)
    pooled_vals = first.(bathy_metrics(reshape(pooled, :, 1)))
    metrics_df = DataFrame(metric=metric_names,
                           mean=[mean(v) for v in vals],
                           se=[std(v)/sqrt(length(v)) for v in vals],   # spread over chains; meaningful only if converged
                           pooled=pooled_vals,
                           truth=truth_vals)
    CSV.write(joinpath(experiment, "summary_metrics_$(kind).csv"), metrics_df)
    println("Summary metrics ($kind):"); display(metrics_df)
end

###############################################################################
# Plots                                                                       #
###############################################################################
if show_plots
    ylo = min(minimum(hpd_lower), minimum(exact_b)) - 0.02
    yhi = max(maximum(hpd_upper), maximum(exact_b)) + 0.02
    xlab, ylab = L"x \ [\mathrm{m}]", L"b(x) \ [\mathrm{m}]"

    comp_plot_mean = plot(xlabel=xlab, ylabel=ylab, ylims=(ylo, yhi), grid=true)
    comp_plot_map  = plot(xlabel=xlab, ylabel=ylab, ylims=(ylo, yhi), grid=true)
    comp_plot_med = plot(xlabel=xlab, ylabel=ylab, ylims=(ylo, yhi), grid=true)
    for (i, (mb, mb_map, mb_med, h)) in enumerate(zip(eachcol(mean_bathys), eachcol(map_bathys), eachcol(median_bathys), hpds))
        lo = [0; h[:, :lower]; 0]
        hi = [0; h[:, :upper]; 0]
        plot!(comp_plot_mean, xs, mb, ribbon=(mb .- lo, hi .- mb), fillalpha=0.2)
        plot!(comp_plot_map, xs, mb_map, ribbon=(mb_map .- lo, hi .- mb_map), fillalpha=0.2)
        plot!(comp_plot_med, xs, mb_med, ribbon=(mb_med .- lo, hi .- mb_med), fillalpha=0.2)
    end
    for pl in (comp_plot_mean, comp_plot_map, comp_plot_med)
        plot!(pl, xs, exact_b, color=:black, label="Exact bathymetry")
        scatter!(pl, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    end

    plot!(comp_plot_mean, [NaN, NaN], [NaN, NaN], label="Chain means ($n_chains chains)")
    plot!(comp_plot_mean, Shape([NaN], [NaN]), ribbon=[.05,.05], fillalpha=0.15,
      linealpha=0, label="95% HPD per chain")
    savefig(comp_plot_mean, experiment*"/bathy_multi_chain_mean_$(burn_in).png")
    savefig(comp_plot_mean, experiment*"/bathy_multi_chain_mean_$(burn_in).pdf")

    plot!(comp_plot_map, [NaN, NaN], [NaN, NaN], label="Chain MAP sample ($n_chains chains)")
    plot!(comp_plot_map, Shape([NaN], [NaN]), ribbon=[.05,.05], fillalpha=0.15,
      linealpha=0, label="95% HPD per chain")
    savefig(comp_plot_map, experiment*"/bathy_multi_chain_map_$(burn_in).png")
    savefig(comp_plot_map, experiment*"/bathy_multi_chain_map_$(burn_in).pdf")

    plot!(comp_plot_map, [NaN, NaN], [NaN, NaN], label="Chain median sample ($n_chains chains)")
    plot!(comp_plot_map, Shape([NaN], [NaN]), ribbon=[.05,.05], fillalpha=0.15,
      linealpha=0, label="95% HPD per chain")
    savefig(comp_plot_med, experiment*"/bathy_multi_chain_median_$(burn_in).png")
    savefig(comp_plot_med, experiment*"/bathy_multi_chain_median_$(burn_in).pdf")

    plot!(comp_plot_map, legend=false)
    plot!(comp_plot_mean, legend=false)
    plot!(comp_plot_med, legend=false)

    savefig(comp_plot_mean, experiment*"/bathy_multi_chain_mean_$(burn_in)_no_legend.png")
    savefig(comp_plot_mean, experiment*"/bathy_multi_chain_mean_$(burn_in)_no_legend.pdf")
    savefig(comp_plot_map, experiment*"/bathy_multi_chain_map_$(burn_in)_no_legend.png")
    savefig(comp_plot_map, experiment*"/bathy_multi_chain_map_$(burn_in)_no_legend.pdf")
    savefig(comp_plot_med, experiment*"/bathy_multi_chain_median_$(burn_in)_no_legend.png")
    savefig(comp_plot_med, experiment*"/bathy_multi_chain_median_$(burn_in)_no_legend.pdf")

    # pooled posterior (only meaningful where R-hat is acceptable)
    plo, phi = [0; pool_lo; 0], [0; pool_hi; 0]
    pooled_plot = plot(xs, exact_b, color=:black, label="Exact bathymetry", xlabel=xlab, ylabel=ylab, ylims=(ylo, yhi), grid=true)
    plot!(pooled_plot, xs, pooled_mean, ribbon=(pooled_mean .- plo, phi .- pooled_mean), fillalpha=0.3, label="Mean, 95% HPD (all chains)")
    scatter!(pooled_plot, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    savefig(pooled_plot, experiment*"/bathy_pooled_mean_$(burn_in).png")
    savefig(pooled_plot, experiment*"/bathy_pooled_mean_$(burn_in).pdf")

    pooled_med_plot = plot(xs, exact_b, color=:black, label="Exact bathymetry", xlabel=xlab, ylabel=ylab, ylims=(ylo, yhi), grid=true)
    plot!(pooled_med_plot, xs, pooled_median, ribbon=(pooled_median .- plo, phi .- pooled_median), fillalpha=0.3, label="Median, 95% HPD (all chains)")
    scatter!(pooled_med_plot, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    savefig(pooled_med_plot, experiment*"/bathy_pooled_median_$(burn_in).png")
    savefig(pooled_med_plot, experiment*"/bathy_pooled_median_$(burn_in).pdf")

    rh_plot = plot(xf, rh, xlabel=xlab, ylabel=L"\hat{R}", label="")
    hline!(rh_plot, [1.01], color=:red, linestyle=:dash, label="")
    scatter!(rh_plot, sensors, ones(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    savefig(rh_plot, experiment*"/rhat.png")
    savefig(rh_plot, experiment*"/rhat.pdf")

    ess_plot = plot(xf, ess_bulk, xlabel=xlab, ylabel="ESS", label="bulk", yscale=:log10)
    plot!(ess_plot, xf, ess_tail, label="tail")
    hline!(ess_plot, [100m], color=:red, linestyle=:dash, label="100 × chains")
    savefig(ess_plot, experiment*"/ess.png")
    savefig(ess_plot, experiment*"/ess.pdf")

    nc_plot = plot(xmid, lag1, xlabel=xlab, ylabel="corr(b_i, b_{i+1})", label="")
    hline!(nc_plot, [0.0], color=:black, linestyle=:dash, label="")
    scatter!(nc_plot, sensors, zeros(length(sensors)), label="Sensor locations", color=:black, markersize=6, marker=:star5)
    savefig(nc_plot, experiment*"/neighbour_correlation.png")
    savefig(nc_plot, experiment*"/neighbour_correlation.pdf")

    # traces (every 20th sample): peak node, worst R-hat node, log posterior
    it = burn_in+1:20:max_samples
    worst = free[argmax(rh)]
    for (fname, col, ylabt) in (("trace_node$(peak_node)", peak_node, "b at x = $(round(xs[peak_node]; digits=2)) m"),
                                ("trace_worst_rhat", worst, "b at x = $(round(xs[worst]; digits=2)) m"),
                                ("trace_logp", d+1, "log posterior"))
        tp = plot(xlabel="Iteration", ylabel=ylabt)
        for c in 1:m
            plot!(tp, it, trunc_samples[c][it, col], label=chainlbl[c], linewidth=0.5)
        end
        col <= d && hline!(tp, [exact_b[col]], color=:black, linestyle=:dash, label="Exact")
        savefig(tp, experiment*"/$(fname).png")
        savefig(tp, experiment*"/$(fname).pdf")
    end
end

###############################################################################
# Chain-to-chain comparison                                                   #
###############################################################################
mean_difference = vec(maximum(mean_bathys, dims=2) - minimum(mean_bathys, dims=2))[free]
hpd_widths      = hpd_upper - hpd_lower
mean_hpd_width  = vec(mean(hpd_widths, dims=2))

relative_mean_difference     = mean_difference ./ mean_hpd_width
hpd_width_difference         = vec(maximum(hpd_widths, dims=2) - minimum(hpd_widths, dims=2))
relative_hpd_width_difference = hpd_width_difference ./ mean_hpd_width
hpd_intersection = max.(0.0, vec(minimum(hpd_upper, dims=2) - maximum(hpd_lower, dims=2)))
hpd_union        = vec(maximum(hpd_upper, dims=2) - minimum(hpd_lower, dims=2))
hpd_overlap      = hpd_intersection ./ hpd_union

for (name, msk) in regions
    idx = findall(msk)
    i1 = idx[argmax(relative_mean_difference[msk])]
    i2 = idx[argmax(relative_hpd_width_difference[msk])]
    i3 = idx[argmin(hpd_overlap[msk])]
    println(name, ": worst mean diff at x=", xf[i1],
            ", worst width diff at x=", xf[i2],
            ", min overlap at x=", xf[i3],
            " (HPD width there: ", round.(mean_hpd_width[[i1, i2, i3]]; digits=4), ")")
end

comparison_df = DataFrame(region=String[], metric=String[], mean=Float64[], worst=Float64[])
for (name, msk) in regions
    push!(comparison_df, (name, "spread of chain means / mean HPD width", mean(relative_mean_difference[msk]), maximum(relative_mean_difference[msk])))
    push!(comparison_df, (name, "spread of HPD widths / mean HPD width", mean(relative_hpd_width_difference[msk]), maximum(relative_hpd_width_difference[msk])))
    push!(comparison_df, (name, "common HPD overlap", mean(hpd_overlap[msk]), minimum(hpd_overlap[msk])))
    push!(comparison_df, (name, "spread of chain means (max - min) [mm]", 1000mean(mean_difference[msk]), 1000maximum(mean_difference[msk])))
    push!(comparison_df, (name, "spread of HPD widths (max - min) [mm]", 1000mean(hpd_width_difference[msk]), 1000maximum(hpd_width_difference[msk])))
    push!(comparison_df, (name, "pooled HPD width [mm]", 1000mean((pool_hi .- pool_lo)[msk]), 1000maximum((pool_hi .- pool_lo)[msk])))
end
CSV.write(joinpath(experiment, "chain_comparison_by_region.csv"), comparison_df)
display(comparison_df)