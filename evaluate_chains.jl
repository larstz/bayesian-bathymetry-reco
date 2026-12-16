using Pkg
Pkg.activate(".")

using BathymetryReco
using DataFrames
using Statistics
using Serialization
using Dates
using LaTeXStrings
using MCMCChains
using CairoMakie
using Distributions
using LinearAlgebra
using CSV

import MCMCDiagnosticTools as MDT

function nrmse(p_true, p_est)
    xs = collect(LinRange(1.5, 15.0, 64))
    b_true = bathymetry(xs, p_true)
    b_est = bathymetry(xs, p_est)
    return sqrt(mean((b_true .- b_est).^2))/(maximum(b_true) - minimum(b_true))
end

pt_per_unit = 1
figsize = (390, round(Int, 390*0.618))

# Half size with no whitespace
half_width = figsize[1] / 2
half_height = figsize[2] / 1.5
plot_size = (half_width, half_height)

set_theme!(theme_latexfonts(),
            fontsize=12,
            size=plot_size,
            linewidth=1,
            markersize=4,
            figure_padding=5,
            colormap = :tab10,
            colorrange = (1, 10))

experiment = isempty(ARGS) ?  "data/results/paper_results/peak_test/05/toy_tests/sensor-2-3-4/prior-uniform-uniform/proposal-rw/stepsize-0.1-0.01" : ARGS[1]
chain_list = String[]
configs = String[]

for (exp, _, files) in walkdir(experiment)
    append!(chain_list, joinpath.(exp, filter(x -> occursin(r"^chain_[0-9]+\.jls$", x), files)))
end

# Load the MCMC samples
chains = chain_list
targets = [match(r"\[.+\]", x).match for x in chains]
targets_vec = unique(Meta.parse.(targets) .|> eval)
run_dirs = dirname.(chain_list)
# each target must come from exactly one run folder
for t in unique(targets)
    dirs = unique(run_dirs[targets .== t])
    length(dirs) == 1 || error("target $t found in $(length(dirs)) runs:\n  " * join(dirs, "\n  "))
end

# all targets must have the same number of chains
counts = Dict(t => count(==(t), targets) for t in unique(targets))
length(unique(values(counts))) == 1 || error("unequal number of chains per target: $counts")
n_chains = first(values(counts))
println("$(length(counts)) targets with $n_chains chains each")

# evaluate the number of parameters in the target vector, which is the same for all chains
n_params = size(targets_vec[1])[1]
param_id = 1:n_params

mu_targets = [x[1] for x in targets_vec]
s2_targets = [sqrt(x[2]) for x in targets_vec]
h_targets = n_params < 3 ? [0.2 for x in targets_vec] : [x[3] for x in targets_vec]

n_targets = length(targets_vec)

samples = deserialize.(chains)

# adapt to new format also storing loglikelihood and logprior
for (i, sample) in enumerate(samples)
    if size(sample,2) >= 6
        samples[i] = n_params < 3 ? sample[:, [1,2,3,end]] : sample[:, [1,2,3,4,end]] # keep only mu, s2, logp, ar
    end
end

chain_params =  n_params < 3 ? 3 : 4

chain_tensor = reshape(hcat(samples...), size(samples[1])[1], size(samples[1])[2], n_chains, n_targets)
chain_tensor = chain_tensor[:, 1:chain_params, :, :]
burn_in = 3000
chain_tensor = chain_tensor[burn_in+1:end, :, :, :]
param_names = n_params < 3 ? ["mu", "s2", "lp"] : ["mu", "s2", "h", "lp"]

# select chains and group modes

const W_MIN = 0.05
const RHAT_MAX, ESS_MIN = 1.01, 100 # per chain diagnostics
const RHAT_TOL, ESS_TOL = 1.05, 50 # per chain diagnostics
const ESS_MODE, ESS_MODE_TOL = 400, 200 # per mode diagnostics
const TOL_P, TOL_W, TOL_H, TOL_LP = 0.1, 0.05, 0.05, 10.0 # per target diagnostics


# check chains for convergence using R-hat and ESS
function chain_diagnostics(chn)
    arr = reshape(chn, size(chn)[1], 1, size(chn)[2])
    return (maximum(MDT.rhat(arr, kind=:rank)),
            minimum(MDT.ess(arr, kind=:bulk)),
            minimum(MDT.ess(arr, kind=:tail)))
end

# Laplace estimate of the log posterior mass of a mode from its pooled draws
log_mass(θ, lp) = mean(lp) + 0.5 * logdet(2π * ℯ * cov(θ))
logsumexp(v) = (m = maximum(v); m + log(sum(exp.(v .- m))))

# group modes, check convergence and compute the mass of each mode for each target
# report multiple modes if they hold more than 1% of the mass
# chose dominant mode as the one to display in the plots

mode_rows = DataFrame(target = String[], mode = Int[], b_p = Float64[], w = Float64[],
                      mean_lp = Float64[], log_mass = Float64[], mass_fraction = Float64[],
                      chains = String[])
chain_rows = DataFrame(target = String[], chain = Int[], status = String[], mode = Int[], used = Bool[],
                       b_p = Float64[], w = Float64[], mean_lp = Float64[],
                       rhat = Float64[], ess_bulk = Float64[], ess_tail = Float64[])
exp_id = Vector{BitVector}(undef, n_targets)

resolved = trues(n_targets)
provisional = falses(n_targets)

for t in 1:n_targets

    tname = string(targets_vec[t])

    means = [vec(mean(chain_tensor[:, 1:chain_params-1, c, t], dims=1)) for c in 1:n_chains]
    mean_lp = [mean(chain_tensor[:, chain_params, c, t]) for c in 1:n_chains]
    chain_diag = [chain_diagnostics(chain_tensor[:, :, c, t]) for c in 1:n_chains]

    # check convergence diagnostics for each chain
    converged = map(1:n_chains) do c
        means[c][2] < W_MIN && return "plateau" # check for plateau in s2
        rhat, ess_bulk, ess_tail = chain_diag[c]
        (rhat < RHAT_MAX && ess_bulk >= ESS_MIN && ess_tail >= ESS_MIN) && return "converged"
        (rhat < RHAT_TOL && ess_bulk >= ESS_TOL&& ess_tail >= ESS_TOL) && return "near-converged"
        return "not converged"
    end

    usable(c) = converged[c] in ("converged", "near-converged")

    mode_of = zeros(Int, n_chains) # stores mode of each chain, 0 if not assigned to a mode
    chn_per_mode = Int[] # stores the first chain of each mode (highest mean log posterior)
    # iterate over chains sorted by decreasing mean log posterior to assign modes
    for c in sortperm(mean_lp, rev=true)
        usable(c) || continue
        k = findfirst(r -> abs(means[c][1] - means[r][1]) < TOL_P &&
                           abs(means[c][2] - means[r][2]) < TOL_W &&
                           abs(mean_lp[c] - mean_lp[r]) < TOL_LP, chn_per_mode)

        if k === nothing
            push!(chn_per_mode, c)
            mode_of[c] = length(chn_per_mode)
        else
            mode_of[c] = k
        end
    end

    if isempty(chn_per_mode)
        @warn "target $tname: no converged chain; not reported"
        resolved[t] = false
        exp_id[t] = falses(n_chains)
        for c in 1:n_chains
            push!(chain_rows, (tname, c, converged[c], mode_of[c], false,
                               means[c][1], means[c][2], mean_lp[c], chain_diag[c]...))
        end
        continue
    end

    # mass of each mode from the pooled draws of its chains; dominant mode = largest mass
    logZ = map(eachindex(chn_per_mode)) do k
        cs = findall(==(k), mode_of) # all chains assigned to mode k
        θ = reduce(vcat, [chain_tensor[:, param_id, c, t] for c in cs])
        lp = reduce(vcat, [chain_tensor[:, chain_params, c, t] for c in cs])
        log_mass(θ, lp)
    end

    # estimate the fraction of the posterior mass in each mode and identify the dominant mode
    frac = exp.(logZ .- logsumexp(logZ))
    dom = argmax(logZ)

    # check if any unconverged chain has a higher mean log-posterior than the dominant mode
    best_any = maximum(mean_lp)
    best_dom = maximum(mean_lp[mode_of .== dom])
    if best_any > best_dom + TOL_LP
        @warn "target $tname: an unconverged chain has a higher mean log-posterior ($(round(best_any)) vs $(round(best_dom))); the dominant mode is not adequately sampled"
        resolved[t] = false
    end

    # chains of the dominant mode; near-converged chains are only used if the converged ones
    # do not reach the required pooled ESS (then the target is provisional)
    dom_chains = findall(==(dom), mode_of)
    conv_dom = filter(c -> converged[c] == "converged", dom_chains)
    tail_ess(cs) = isempty(cs) ? 0.0 :
        minimum(MDT.ess(permutedims(cat([chain_tensor[:, :, c, t] for c in cs]...; dims=3), (1, 3, 2)), kind=:tail))

    exp_id[t] = falses(n_chains)
    if tail_ess(conv_dom) >= ESS_MODE
        exp_id[t][conv_dom] .= true
    elseif tail_ess(dom_chains) >= ESS_MODE_TOL
        exp_id[t][dom_chains] .= true
        provisional[t] = true
    else
        @warn "target $tname: dominant mode has insufficient pooled ESS; not reported"
        resolved[t] = false
    end

    for c in 1:n_chains
        push!(chain_rows, (tname, c, converged[c], mode_of[c], resolved[t] && exp_id[t][c],
                           means[c][1], means[c][2], mean_lp[c], chain_diag[c]...))
    end

    relevant = findall(frac .>= 0.01)
    if length(relevant) > 1
        @warn "target $tname: several modes hold ≥ 1% of the mass: " *
            join(["mode $k: $(round(frac[k], digits = 3))" for k in relevant], ", ") *
            "; report all of them"
    end

    # check if the dominant mode is at least 3 log-units above any other mode
    others = setdiff(eachindex(logZ), dom)
    if !isempty(others) && minimum(logZ[dom] .- logZ[others]) < 3
        @warn "target $tname: dominant mode less than 3 log-units above another; check with a local grid"
    end

    # store the results for each mode and each chain
    for k in eachindex(chn_per_mode)
        cs = findall(==(k), mode_of)
        push!(mode_rows, (tname, k, mean(getindex.(means[cs], 1)), mean(getindex.(means[cs], 2)),
                          mean(mean_lp[cs]), logZ[k], frac[k], string(cs)))
    end
end

CSV.write(joinpath(experiment, "modes.csv"), mode_rows)
CSV.write(joinpath(experiment, "chain_status.csv"), chain_rows)
CSV.write(joinpath(experiment, "target_status.csv"),
          DataFrame(target = string.(targets_vec), resolved = resolved, provisional = provisional))
println(mode_rows)
println("provisional: ", string.(targets_vec[provisional .& resolved]))

any(.!resolved) && println("Not reported (no converged chain): ", string.(targets_vec[.!resolved]))


# compute summaries
mu_means = zeros(n_targets)
s2_means = zeros(n_targets)
h_means = zeros(n_targets)
mu_mcse = zeros(n_targets)
s2_mcse = zeros(n_targets)
h_mcse = zeros(n_targets)
mu_hpd = zeros(n_targets, 2)
s2_hpd = zeros(n_targets, 2)
h_hpd = zeros(n_targets, 2)
ci_low = zeros(n_targets, n_params)
ci_high = zeros(n_targets, n_params)
nrmse_vals = zeros(n_targets)
for (i, id) in enumerate(exp_id)
    resolved[i] || continue
    mu_means[i] = mean(chain_tensor[:, 1, id, i])
    s2_means[i] = mean(chain_tensor[:, 2, id, i])
    h_means[i] = n_params < 3 ? 0.2 : mean(chain_tensor[:, n_params, id, i])
    temp_chain = Chains(chain_tensor[:, :, id, i], param_names, Dict(:internal => [:lp]))
    mc_error = mcse(temp_chain)
    n_eff = ess(temp_chain)[:, :ess]
    t_d = [quantile(TDist(n_e - 1), 0.975) for n_e in n_eff]
    mu_mcse[i] = t_d[1] * mc_error[:mu,:mcse]
    s2_mcse[i] = t_d[2] * mc_error[:s2,:mcse]
    h_mcse[i] = n_params < 3 ? 0 : t_d[3] * mc_error[:h,:mcse]

    ci_low[i, :] = hpd(temp_chain)[:, :lower]
    ci_high[i,:] = hpd(temp_chain)[:, :upper]

    mu_hpd[i, :] = [ci_low[i, 1], ci_high[i, 1]]
    s2_hpd[i, :] = [ci_low[i, 2], ci_high[i, 2]]
    h_hpd[i, :] = n_params < 3 ? [0.2, 0.2] : [ci_low[i, 3], ci_high[i, 3]]

    p_true = [mu_targets[i], s2_targets[i], h_targets[i]]
    nrmse_vals[i] = nrmse(p_true, [mu_means[i], s2_means[i], h_means[i]])
end


# common deviation axis for both tests and both parameters, so the figures are comparable
ylims_dev = (-0.035, 0.035)
yticks_dev = -0.03:0.01:0.03
ylims_m = ylims_s = ylims_h = ylims_dev

c1 = Makie.to_colormap(:tab10)[1]

title = ""
include_title = false
if occursin("width_test", experiment)
    target = s2_targets
    xlabel = L"target $b_w$"
    mutarget = L"target $b_p=4.0$"
    s2target = L"target $b_w$"
    htarget = L"target $h=0.2$"
    extension = "width"
    if include_title
        title = L"Target $b_w$ vs reconstructed $b_w$"
    end
    legend_position = [:rb, :lt]
elseif occursin("peak_test", experiment)
    target = mu_targets
    xlabel = L"target $b_p$"
    mutarget = L"target $b_p$"
    s2target = L"target $b_w=0.224$"
    htarget = L"target $h=0.2$"
    extension = "position"
    if include_title
        title = L"Target $b_p$ vs reconstructed $b_p$"
    end
    legend_position = [:rb, :lt]
else
    target = h_targets
    xlabel = L"target $b_h$"
    mutarget = L"target $b_p$"
    s2target = L"target $b_w=0.224$"
    htarget = L"target $b_h$"
    extension = "height"
    if include_title
        title = L"Target $b_h$ vs reconstructed $b_h$"
    end
    legend_position = [:rb, :lt]
end

ok = resolved
tg = target[ok]
pv = provisional[ok]

res_p = (mu_means .- mu_targets)[ok]
figm = Figure()
axm = Axis(figm[1,1], title=title, xlabel=xlabel, ylabel=L"(reco-target) $b_p$", yticks=yticks_dev)
ylims!(axm, ylims_m...)
lines!(axm, tg, zeros(length(tg)), color = 4, colormap = :tab10, colorrange = (1, 10))
errorbars!(axm, tg, (res_p), (mu_means.-mu_hpd[:, 1])[ok], (mu_hpd[:, 2].-mu_means)[ok], color=:black, whiskerwidth=6)
scatter!(axm, tg[.!pv], (res_p[.!pv]), color = 1, colormap = :tab10, colorrange = (1, 10), marker=Circle)
scatter!(axm, tg[pv], (res_p[pv]), color = :white, strokecolor = c1, strokewidth = 1, colormap = :tab10, colorrange = (1, 10), marker=Circle)
# check if residual lies within ylims, if not, draw an arrow to indicate that the point is outside the plot range
for (i, r) in enumerate(res_p)
    if r < ylims_m[1]
        scatter!(axm, [tg[i]], [ylims_m[1] + 0.1 * (ylims_m[2] - ylims_m[1])], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↓', markersize=15)
    elseif r > ylims_m[2]
        scatter!(axm, [tg[i]], [ylims_m[2] - 0.1 * (ylims_m[2] - ylims_m[1])], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↑', markersize=15)
    end
end

#axislegend(axm, position=legend_position[1],padding=1)

res_w = (s2_means .- s2_targets)[ok]
figs = Figure()
axs = Axis(figs[1,1], title=title, xlabel=xlabel, ylabel=L"(reco - target) $b_w$", yticks=yticks_dev)
ylims!(axs, ylims_s...)
lines!(axs, tg, zeros(length(tg)), color = 4, colormap = :tab10, colorrange = (1, 10))
errorbars!(axs, tg, (res_w), (s2_means.-s2_hpd[:, 1])[ok], (s2_hpd[:, 2].-s2_means)[ok], color=:black, whiskerwidth=6)
scatter!(axs, tg[.!pv], (res_w[.!pv]),color = 1, colormap = :tab10, colorrange = (1, 10), marker=Circle)
scatter!(axs, tg[pv], (res_w[pv]), color = :white, strokecolor = c1, strokewidth = 1, colormap = :tab10, colorrange = (1, 10), marker=Circle)
#axislegend(axs, position=legend_position[2], padding=1)
for (i, r) in enumerate(res_w)
    if r < ylims_s[1]
        scatter!(axs, [tg[i]], [ylims_s[1] + 0.1 * (ylims_s[2] - ylims_s[1])], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↓', markersize=15)
    elseif r > ylims_s[2]
        scatter!(axs, [tg[i]], [ylims_s[2] - 0.1 * (ylims_s[2] - ylims_s[1])], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↑', markersize=15)
    end
end

if n_params == 3

    res_h = (h_means .- h_targets)[ok]
    figh = Figure()
    axh = Axis(figh[1,1], title=title, xlabel=xlabel, ylabel=L"(reco - target) $b_h$", yticks=yticks_dev)
    ylims!(axh, ylims_h...)
    lines!(axh, tg, zeros(length(tg)), color = 4, colormap = :tab10, colorrange = (1, 10))
    errorbars!(axh, tg, (res_h), (h_means.-h_hpd[:, 1])[ok], (h_hpd[:, 2].-h_means)[ok], color=:black, whiskerwidth=6)
    scatter!(axh, tg[.!pv], (res_h[.!pv]), color = 1, colormap = :tab10, colorrange = (1, 10), marker=Circle)
    scatter!(axh, tg[pv], (res_p[pv]), color = :white, strokecolor = c1, strokewidth = 1, colormap = :tab10, colorrange = (1, 10), marker=Circle)

    #axislegend(axh, position=legend_position[2], padding=1)
    for (i, r) in enumerate(res_h)
        if r < ylims_h[1]
            scatter!(axh, [tg[i]], [ylims_h[1] + 0.1 * (ylims_h[2] - ylims_h[1])], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↓', markersize=15)
        elseif r > ylims_h[2]
            scatter!(axh, [tg[i]], [ylims_h[2] - 0.1 * (ylims_h[2] - ylims_h[1])], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↑', markersize=15)
        end
    end
end

nrmse_vals = nrmse_vals[ok]
fignrmse = Figure()
axnrmse = Axis(fignrmse[1,1], title=title, xlabel=xlabel, ylabel="NRMSE")
ylims!(axnrmse, (0, 0.5)...)
scatter!(axnrmse, tg, nrmse_vals, color = 1, colormap = :tab10, colorrange = (1, 10))
for (i, r) in enumerate(nrmse_vals)
    if r < 0
        scatter!(axnrmse, [tg[i]], [0.1], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↓', markersize=15)
    elseif r > 0.5
        scatter!(axnrmse, [tg[i]], [0.4], color = 1, colormap = :tab10, colorrange = (1, 10), marker='↑', markersize=15)
    end
end

println("Store at $(experiment)")
save(joinpath(experiment, "mu_means_hpd_$(extension)_makie_nolegend.pdf"), figm; pt_per_unit)
save(joinpath(experiment, "s2_means_hpd_$(extension)_makie_nolegend.pdf"), figs; pt_per_unit)
if n_params == 3
    save(joinpath(experiment, "h_means_hpd_$(extension)_makie_nolegend.pdf"), figh; pt_per_unit)
end
save(joinpath(experiment, "nrmse_$(extension)_makie_nolegend.pdf"), fignrmse; pt_per_unit)