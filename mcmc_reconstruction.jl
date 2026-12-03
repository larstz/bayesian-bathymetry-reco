###############################################################################
# MCMC reconstruction of bathymetry from water surface height observations    #
# This script runs multiple MCMC chains in parallel and stores the results    #
# along with diagnostic plots.                                                #
#                                                                             #
#   Author: Lars Stietz                                                       #
###############################################################################

using Pkg
Pkg.activate(".")
#Pkg.instantiate()
using Distributed

addprocs(7)

using Dates
using TOML
using Plots
using PDMats
using LinearAlgebra
using StatsBase
using LsqFit
using FFTW

@everywhere begin
    using Distributions
    using BathymetryReco
    using Random
    using Serialization

    Random.seed!(1910)
end

ENV["GKSwstype"]="nul"

###############################################################################
# Load the configuration                                                      #
###############################################################################

println("#############################\nRead in config file" )
if isempty(ARGS)
    config_file = abspath("thesis_configs/discretized/mean_heat_config.toml")
else
    config_file = abspath(ARGS[1])
end

toml_config = TOML.parsefile(config_file)
config = load_config(toml_config)
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings
prior_settings = mcmc_config.prior
proposal_settings = mcmc_config.proposal
io_config = config.io_settings

###############################################################################
# Load the observation data                                                   #
###############################################################################

if obs_config.real_data
    obs_data = load_observation(obs_config.path, sim_config.tstart, sim_config.tinterval,
    sensor_id  = obs_config.sensor_id, noise_std=obs_config.noise_var)
    exp_type = "heat_tests"
    if occursin("mean", obs_config.path)
        exp_type = "heat_tests/mean_tests"
    end
else
    obs_data, exact_b = load_toy_observation(obs_config.path, obs_config.noise_var,
    sensor_rate=obs_config.sensor_rate, sensor_id=obs_config.sensor_id)
    exp_type = "toy_tests"
end

# create plot of the observation signal
ps = plot(;title="Observation signal", xlabel="time [s]", ylabel="Water surface height [m]")
plot!(ps, obs_data.t, obs_data.H; label=reshape(["Sensor $i" for i in 2:4], 1,3))
exp_name = splitpath(obs_config.path)[end]

store_exp = io_config.save
target_dir = joinpath(io_config.output_dir,
                      "$(exp_name)_$(Dates.format(now(), "Y-mm-dd-HH-MM-SS"))")

# Set up directory for storing results
store_exp = io_config.save
# Directory structure for storing results experiment/sensors/prior/proposal/stepsize/timestamp_expname
target_dir = joinpath(io_config.output_dir,
                      exp_type,
                      "sensor-"*join(obs_config.sensor_id, "-"),
                      "prior-"*join(prior_settings.type,"-"),
                      "proposal-"*proposal_settings.type * "-" * proposal_settings.kernel,
                      "stepsize-"*join(string.(mcmc_config.γ),"-"),
                      "$(Dates.format(now(), "Y-mm-dd-HH-MM-SS"))_$(exp_name)")

println("Storing results in: $target_dir")

###############################################################################
# Setup the forward model, likelihood, prior and proposal for MCMC sampling   #
###############################################################################

@everywhere const solver = swe_solver($sim_config)
@everywhere forward_model(params) = simulation(params, solver, $obs_data)

if obs_config.real_data
    println("Using correlated likelihood for real data")

    @everywhere forward_model_uncorrelated(params) = simulation(params, solver, $obs_data, correlated=false)
    @everywhere forward_model_correlated(params) = simulation(params, solver, $obs_data, correlated=true)
    @everywhere forward_model(params) = forward_model_correlated(params)
else
    println("Using uncorrelated likelihood for synthetic data")
end


# define likelihood distribution
likelihood_σ = mcmc_config.likelihood_σ
if likelihood_σ == 0.0 && obs_config.real_data
    flat_signal = forward_model_uncorrelated(zeros(mcmc_config.dim))
    residual = obs_data.H .- flat_signal
    likelihood_σ = vec(std(residual, dims=1)) # set to std of flat signal residuals
    spatial_cov_mat = cov(residual)
    timesteps = length(obs_data.t)

    acf = autocor(residual, 0:timesteps-1)
    # estimate dominant frequency of the residual signal for correlation fit initial guess
    Rf = fft(residual )#.- mean(residual))
    Sf = abs.(Rf).^2

    # positive frequencies only
    idx = 1:div(timesteps,2)

    max_fr_id = argmax(Sf[idx, :], dims=1)

    freqs = fftfreq(timesteps, 1/sim_config.timestep)
    fr = [freqs[idx[id_max[1]]] for id_max in max_fr_id]

    # kernel model for time correlation
    # damped oscillation model
    damped_oscillation(τ, p) = exp.(-abs.(τ)./p[1]) .* cos.(2π*p[2].*τ)

    p0 = [2.0, mean(fr)] # initial guess for parameters

    p_mean = zeros(length(p0))

    # fit the model to each column of the autocorrelation function
    for r in eachcol(acf)
        p_fit = curve_fit(damped_oscillation, obs_data.t, r, p0)
        println("Fitted parameters for residual: $(p_fit.param)")
        global p_mean += p_fit.param
    end

    p_mean = p_mean ./ size(residual, 2)

    C_temporal = damped_oscillation(obs_data.t .- obs_data.t', p_mean)
    C_spatial = spatial_cov_mat

    C_total = kron(C_spatial, C_temporal)

    residual = vec(residual)
    likelihood_dist = MvNormal(zeros(length(residual)), PDMat(C_total))

    toml_config["sampler"]["likelihood_corr_time"] = p_mean[1]
    toml_config["sampler"]["likelihood_corr_freq"] = p_mean[2]
    toml_config["sampler"]["likelihood_spatial_cov"] = [C_spatial[i, :] for i in 1:size(C_spatial, 1)]

    println("Calculated likelihood std from flat signal residuals: $(likelihood_σ)")
end
if !obs_config.real_data
    likelihood_σ = vec(obs_data.noise_std)
    likelihood_dist = MvNormal(zeros(size(likelihood_σ)), PDiagMat(likelihood_σ.^2))

    println("Using $(likelihood_σ) std for Likelihood distribution.")
end

println("Using $(likelihood_σ) std for Likelihood distribution.")

# define prior distributions
prior_dist = Vector{Distribution}()
for (i, prior_type) in enumerate(mcmc_config.prior.type)

    println("Using prior: $prior_type")
    if mcmc_config.dim < 5
         prior_param = [mcmc_config.prior.loc[i], mcmc_config.prior.scale[i]]
    end
    if prior_type == "normal"
        push!(prior_dist, Normal(prior_param...))
    elseif prior_type == "uniform"
        push!(prior_dist, Uniform(prior_param...))
    elseif prior_type == "smooth"
        smooth_kernel = SqExpMvNormal(mcmc_config.dim, prior_settings.lengthscale, prior_settings.var)
        push!(prior_dist, MvNormal(smooth_kernel))
    elseif prior_type == "sparse"
        push!(prior_dist, Cauchy(prior_settings.loc, prior_settings.scale))
    else
        error("Unsupported prior type: $prior_type")
    end
end

# define proposal distribution
proposal_kernel = PDMat(Matrix(I, mcmc_config.dim, mcmc_config.dim))
if proposal_settings.kernel == "smooth"
    kernel = SqExpMvNormal(mcmc_config.dim, proposal_settings.lengthscale, proposal_settings.var)
    proposal_kernel = MvNormal(kernel).Σ
end

proposal = RandomWalkProposal(mcmc_config.γ, proposal_kernel)

if lowercase(proposal_settings.type) == "pcn"
    proposal_kernel = Matrix{Float64}(I, mcmc_config.dim, mcmc_config.dim)
    proposal = pCNProposal(mcmc_config.γ[1], PDMat(proposal_kernel))
end
println("Using proposal: $(proposal_settings.type)")
# add newly calculated information to config
toml_config["sampler"]["likelihood_var"] = likelihood_σ

pos = Posterior(prior_dist, likelihood_dist)
model = MCMCModel(pos, forward_model, obs_data, proposal)

init_θ = mcmc_config.initial_θ
if isempty(init_θ)
    init_θ = [zeros(mcmc_config.dim) for i in 1:mcmc_config.n_chains]
    if mcmc_config.dim > 5
        init_prop = prior_dist[findfirst(x-> typeof(x) <: MvNormal, prior_dist)]
        for i in 2:mcmc_config.n_chains
            init_θ[i] = rand(init_prop)
        end
    end
    toml_config["sampler"]["init"] = init_θ
    xs = collect(range(sim_config.xbounds[1], sim_config.xbounds[2], length=mcmc_config.dim))
    inip = plot(xs, init_θ)
end

###############################################################################
# Run parallel MCMC sampling                                                  #
###############################################################################
@everywhere using PyCall

@everywhere function describe_error(e, bt)
    msg = sprint(showerror, e, bt)
    if e isa PyCall.PyError
        try
            tbmod = pyimport("traceback")
            lines = tbmod.format_exception(e.T, e.val, e.traceback)
            msg *= "\n--- Python traceback ---\n" * join(lines, "")
        catch
            msg *= "\n(could not format Python traceback)"
        end
    end
    return msg
end

println("Start $(mcmc_config.n_chains) chains with $(mcmc_config.n) samples: \n#############################" )
chain = pmap(1:mcmc_config.n_chains) do i
    try
        Random.seed!(1910 + i) # ensure different seed for each chain
        sample_chain(model, mcmc_config, init_θ[i], burn_in=mcmc_config.burn_in)
    catch e
        msg = describe_error(e, catch_backtrace())
        open("chain_$(i)_error_worker$(myid()).log", "w") do io
            println(io, msg)
        end
        error("Chain $i failed on worker $(myid()):\n$msg")   # plain ErrorException: serializable
    end
end
failed = findall(isnothing, chain)
isempty(failed) || @warn "chains $(failed) failed; see the error logs in $target_dir"
println("Chains finished \n#############################" )

###############################################################################
# Store the chains and create diagnostic plots                                #
###############################################################################

if store_exp
    mkpath(target_dir)
    mkpath(joinpath(target_dir,"plots"))
    cd(target_dir)

    # store the configuration file for reproducibility
    open("./experiment_config.toml", "w") do io
        TOML.print(io, toml_config)
    end

    pc = plot(;title="Chains", xlabel="Iteration", ylabel="Value", legend=:outerright)
    plp = plot(;title="Chain log p(θ)", xlabel="Iteration", ylabel="Value", legend=:outerright)
    pla = plot(;title="Chain acceptance rate α", xlabel="Iteration", ylabel="Value", legend=:outerright)
    pll = plot(;title="Chain log likelihood", xlabel="Iteration", ylabel="Value", legend=:outerright)
    plprior = plot(;title="Chain log prior", xlabel="Iteration", ylabel="Value", legend=:outerright)
    # Serialize the chain
    for (i, initial_θ) in enumerate(init_θ)
        serialize("chain_$i.jls", chain[i])

        # Plot the chain
        plot!(pc,chain[i][:,1:end-4]; label="") # sampled parameters
        plot!(plp, chain[i][:,end-3]; label="$i: log p(θ)") # log p
        plot!(pll, chain[i][:,end-2]; label="$i: log likelihood") # log likelihood
        plot!(plprior, chain[i][:,end-1]; label="$i: log prior") # log prior
        plot!(pla, chain[i][:,end]; label="$i: α") # acceptance rate
    end

    cd("./plots")
    savefig(ps, "observation_signal.png")
    savefig(pc, "chain.png")
    savefig(plp, "logp.png")
    savefig(pll, "loglikelihood.png")
    savefig(plprior, "logprior.png")
    savefig(pla, "acceptance_rate.png")

    if mcmc_config.dim > 5
        savefig(inip, "initial_bathy.png")
    end
end
