using Pkg
Pkg.activate(".")
ENV["GKSwstype"] = "nul"
using BathymetryReco
using Plots
using Statistics
using Serialization
using Dates
using LaTeXStrings
using Measures
using Printf
using MCMCChains
using CSV
using DataFrames
using LinearAlgebra

include("my_theme.jl")
theme(:custom)
ticks1dec(x) = @sprintf("%.1f", x)
#default(size=(0.25*0.75*600, 0.25*400))

experiment = ARGS[1]
println("Creating plots for experiment: ", experiment)
config = load_config(joinpath(experiment, "experiment_config.toml"))
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings
io_config = config.io_settings

plot_chains = true
plot_bathys = true

# Load the data
if obs_config.real_data
    obs_data = load_observation(obs_config.path, sim_config.tstart, sim_config.tinterval)
    x = Vector(LinRange(sim_config.xbounds[1], sim_config.xbounds[2], sim_config.nx))
    exact_b = exp_bathymetry(x)
else
    obs_data, exact_b = load_toy_observation(obs_config.path, obs_config.noise_var, sensor_rate=obs_config.sensor_rate)
    x = obs_data.sim_x
end

# Load the MCMC samples
files = readdir(experiment)
chains = filter(x -> occursin(r"chain_[0-9]+\.jls", x), files)
chain_ids = parse.(Int, match.(r"\d+", chains) .|> m -> m.match)
p = sortperm(chain_ids); chains = chains[p]; chain_ids = chain_ids[p]
n_chains = length(chains)
samples = [deserialize(joinpath(experiment, file)) for file in chains]
burn_in = 3000
n_params = size(samples[1])[2]-4 # last 4 are internal values
sample_mean = mean.(samples, dims=1)
samples_mat = hcat(samples...)

stored_vals = Int64(size(samples_mat, 2)/n_chains)
param_names = n_params==2 ? ["\\mu", "\\sigma", "lpost", "ll", "lprior","ar"] : ["\\mu", "\\sigma^2", "h", "lpost", "ll", "lprior","ar"]
chain_param = n_params==2 ? [:mu, :sigma, :lpost, :ll, :lprior, :ar] : [:mu, :sigma, :h, :lpost, :ll, :lprior, :ar]
chain_internals = [:lpost, :ll, :lprior, :ar]
chain_array = reshape(samples_mat[burn_in+1:end, :], (:, stored_vals, n_chains))

mcmc_chains = Chains(chain_array, chain_param, Dict(:internals => chain_internals))

# everything should be loaded now create the plots
plot_path = joinpath(experiment, "plots")
mkpath.(joinpath.(plot_path, ["pdfs", "pngs"]))

println("Plot the MCMC samples")

if plot_chains
    # Plot the chains
    for i in 1:stored_vals
        param = param_names[i]
        param_per_chain = getindex.(samples, :, i)
        pc = plot(;xlabel="Iteration", legend=:outerright)
        plot!(pc, param_per_chain, label=permutedims(latexstring.("$(param)_".*string.(1:n_chains))))
        xaxis!(pc, xminorgrid=true)
        if param == "\\sigma^2"
            yaxis!(pc, yticks=0:0.1:1.0, yformatter=ticks1dec, yminorticks=2, ylabel=latexstring("$(param)\\ [\\mathrm{m}^2]"), yminorgrid=true)
        end
        if param == "\\mu"
            yaxis!(pc, yticks=0.0:1.0:9.0, ylim=(0.9,9.1),yformatter=ticks1dec, ylabel=latexstring("$(param)\\ [\\mathrm{m}]"))
        end
        savefig(pc, joinpath(plot_path, "pngs", "chain_val_$(i).png"))
        savefig(pc, joinpath(plot_path, "pdfs", "chain_val_$(i).pdf"))
    end
end
println("Plot the bathymetry samples and sensor simulations per bathymetry")
# Plot Bathymetries and sensor simulations
if plot_bathys
    for (idx, chain) in enumerate(samples)
        # Plot the bathymetry
        burnin_chain = chain[burn_in+1:end, :]
        bathys = zeros(size(burnin_chain)[1], length(exact_b))
        for (i, sample) in enumerate(eachrow(burnin_chain))
            bathys[i, :] = bathymetry(x, sample[1:end-4])
        end
        bathy_mean = vec(mean(bathys, dims=1))
        mean_params = vec(mean(burnin_chain[:, 1:end-4], dims=1))
        rel_l2_error = round.(sqrt(sum((bathymetry(x, mean_params) .- exact_b).^2)) ./ sqrt(sum((exact_b).^2))*100, digits=2)

        pb = plot(x, exact_b; c=:black, xlabel=L"x \ [m]", ylabel=L"b(x) \ [m]", label="Exact bathymetry", xlim=(1.5,12))
        plot!(pb, x, bathys'; label=permutedims(vcat([latexstring("b(x; \\mu_i, \\sigma^2_i),\\ i \\in [n]")], repeat([""], size(bathys)[1]))), alpha=0.1, lw=0.25, color=:gray)
        #plot!(pb, x, bathy_mean; c=:red, label="sample mean, ε=$(rel_l2_error_mean)")
        plot!(pb, x, bathymetry(x, mean_params); c=:blue, label=latexstring("b(x; \\bar{\\mu},\\bar{\\sigma}^2),\\ \\varepsilon_\\mathrm{L2}=$(rel_l2_error)\\%"))
        yaxis!(pb, yticks=0.0:0.05:0.5)
        xaxis!(pb, xticks=2:2:12)
        # to display error use bars from quantiles

        savefig(pb, joinpath(plot_path, "pngs", "bathy_chain_$(idx)_bi_$(burn_in).png"))
        savefig(pb, joinpath(plot_path, "pdfs", "bathy_chain_$(idx)_bi_$(burn_in).pdf"))

        mcmc_bathy = Chains(bathys)
        ci_low = hpd(mcmc_bathy)[:, :lower]
        ci_high = hpd(mcmc_bathy)[:, :upper]
        bathy_l2 = round.(relL2(bathy_mean, exact_b), digits=4)
        bathy_linf = round.(relLinf(bathy_mean, exact_b), digits=4)
        bathy_nrmse = nrmse(bathy_mean, exact_b)

        metrics_dict = Dict("NRMSE" => bathy_nrmse,
                    "rL2" => bathy_l2,
                    "rLinf" => bathy_linf)
        metrics_df = DataFrame(metrics_dict)
        metrics_file = joinpath(experiment, "metrics_$(idx)_$(burn_in).csv")
        CSV.write(metrics_file, metrics_df)

        ciplot = plot(x, exact_b; label="Exact bathymetry", color=:black, ylims=(-0.01,0.21), xlabel=L"x \ [m]", ylabel=L"b(x) \ [m]")
        plot!(ciplot, x, bathy_mean, ribbon=(bathy_mean .- ci_low, ci_high .- bathy_mean),  color=Plots.palette(:default)[1], label="95% HPD")
        plot!(ciplot, x, bathy_mean;   color=Plots.palette(:default)[2], label=latexstring("b_i, \\ \\mathrm{NRMSE} = $(round(bathy_nrmse, digits=3))"))
        scatter!(ciplot, [3.5,5.5,7.5], [0,0,0], label="Sensor locations", color=:black, markersize=6, marker=:star5)
        savefig(ciplot, joinpath(plot_path, "pngs", "mean_bathy_credible_interval_$(idx)_bi_$(burn_in).png"))
        savefig(ciplot, joinpath(plot_path, "pdfs", "mean_bathy_credible_interval_$(idx)_bi_$(burn_in).pdf"))

        # Plot the sensor simulation
        sim_chain = simulation(mean_params, sim_config, obs_data)

        rel_l2_sim_error = round.(sqrt.(sum((sim_chain .- obs_data.H).^2, dims=1)) ./ sqrt.(sum((obs_data.H).^2, dims=1)), digits=4)
        for i in 2:4
            psim = plot(obs_data.t, obs_data.H[:,i-1]; title="Sensor $i, ε=$(rel_l2_sim_error[i-1])", label="measurement", xlabel=L"t \ [s]", ylabel=L"H \ [m]", linestyle=:dash)
            plot!(psim, obs_data.t, sim_chain[:,i-1]; label="simulation ", linestyle=:dot, linewidth=2)
            savefig(psim, joinpath(plot_path, "pngs", "sim_chain_$(idx)_sensor_$(i).png"))
            savefig(psim, joinpath(plot_path, "pdfs", "sim_chain_$(idx)_sensor_$(i).pdf"))
        end

    end

    # Pool similar modes run evaluate_single_run.jl first
    tname = basename(normpath(experiment))
    default_status = obs_config.real_data || occursin("exact_bathy", experiment) ?
        joinpath(experiment, "chain_status.csv") :                  # evaluate_single_run.jl
        joinpath(dirname(normpath(experiment)), "chain_status.csv") # evaluate_chains.jl (root)
    status_file = length(ARGS) >= 2 ? ARGS[2] : default_status
    eval_cmd = obs_config.real_data || occursin("exact_bathy", experiment) ?
        "julia evaluate_single_run.jl $experiment" :
        "julia evaluate_chains.jl $(dirname(normpath(experiment)))"

    # check chain status exists and is up to date
    newest_chain = maximum(mtime.(joinpath.(experiment, chains)))
    if !isfile(status_file)
        error("Chain status not found: $status_file\nCreate it first with:\n  $eval_cmd")
    elseif mtime(status_file) < newest_chain
        error("Chain status is older than the chains in $experiment: $status_file\nRerun:\n  $eval_cmd")
    end
    @info "Using chain status from $status_file"

    st = CSV.read(status_file, DataFrame)
    st = st[string.(st.target) .== tname, :]
    isempty(st) && @warn "target $tname not found in $status_file (check the target names)"
    # mass of each mode: sample-based Laplace estimate on the pooled post-burn-in draws (upper bound)
    log_mass(θ, lp) = mean(lp) + 0.5 * logdet(2π * ℯ * cov(θ))
    logsumexp(v) = (m = maximum(v); m + log(sum(exp.(v .- m))))
    modes_g = groupby(st, :mode)
    logZ = map(collect(modes_g)) do g
        d = vcat([samples[findfirst(==(c), chain_ids)][burn_in+1:end, :] for c in g.chain]...)
        log_mass(d[:, 1:n_params], d[:, n_params+1])          # column n_params+1 = lpost
    end
    mass_frac = exp.(logZ .- logsumexp(logZ))
    @info "Modes of $tname" mode=[first(g.mode) for g in modes_g] logZ mass_frac

    for (k, g) in enumerate(modes_g)                  # one pooled figure per mode
    m, used_ids, w = first(g.mode), g.chain, mass_frac[k]

    if isempty(used_ids)
        @warn "No reported chains for $tname; no pooled figure"
    else

        sel = [samples[findfirst(==(c), chain_ids)][burn_in+1:end, 1:end-4] for c in used_ids]
        θ_pool = vcat(sel...)                                   # (N_pooled × n_params)
        pn = n_params == 2 ? [:b_p, :w] : [:b_p, :w, :h]
        pooled_param_chains = Chains(cat(sel...; dims = 3), pn)     # (draws, params, chains)

        param_mean = mean(pooled_param_chains)                       # ChainDataFrame
        param_hpd  = hpd(pooled_param_chains)                        # 95 % by default (alpha = 0.05)
        param_ess  = ess(pooled_param_chains; kind = :tail)
        param_mcse = mcse(pooled_param_chains)

        params_df = DataFrame(param = string.(pn),
                            mean  = param_mean[:, :mean],
                            lower = param_hpd[:, :lower],
                            upper = param_hpd[:, :upper],
                            ess_tail = param_ess[:, :ess],
                            mcse  = param_mcse[:, :mcse])
        CSV.write(joinpath(experiment, "params_pooled_mode_$(m)_bi_$(burn_in).csv"), params_df)

        B = reduce(vcat, (bathymetry(x, θ)' for θ in eachrow(θ_pool)))
        b_mean_pooled = vec(mean(B, dims = 1))
        hpd_pooled = hpd(Chains(B))
        lo, hi = hpd_pooled[:, :lower], hpd_pooled[:, :upper]

        metrics = DataFrame(target = tname, mode = m, log_mass = logZ[k], mass_frac = w, chains = join(used_ids, ";"), n_samples = size(B, 1),
                            rL2 = relL2(b_mean_pooled, exact_b), rLinf = relLinf(b_mean_pooled, exact_b),
                            NRMSE = nrmse(b_mean_pooled, exact_b))
        CSV.write(joinpath(experiment, "metrics_pooled_mode_$(m)_bi_$(burn_in).csv"), metrics)

        ciplot_pooled = plot(x, exact_b; label="Exact bathymetry", color=:black, ylims=(-0.01,0.21), xlabel=L"x \ [m]", ylabel=L"b(x) \ [m]", size=(textwidth, Int(plot_height/2)),
                             legendtitle=@sprintf("Mode %s, mass fraction %.2f", m, w))
        plot!(ciplot_pooled, x, b_mean_pooled, ribbon=(b_mean_pooled .- lo, hi .- b_mean_pooled),  color=Plots.palette(:default)[1], label="95% HPD")
        plot!(ciplot_pooled, x, b_mean_pooled;   color=Plots.palette(:default)[2], label=latexstring("\\bar{b}_i, \\ \\mathrm{NRMSE} = $(round(nrmse(b_mean_pooled, exact_b), digits=3))"))
        scatter!(ciplot_pooled, [3.5,5.5,7.5], [0,0,0], label="Sensor locations", color=:black, markersize=6, marker=:star5)
        savefig(ciplot_pooled, joinpath(plot_path, "pngs", "mean_bathy_credible_interval_pooled_mode_$(m)_$(burn_in).png"))
        savefig(ciplot_pooled, joinpath(plot_path, "pdfs", "mean_bathy_credible_interval_pooled_mode_$(m)_$(burn_in).pdf"))
    end
    end # for mode
end