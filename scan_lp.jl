using Pkg
Pkg.activate(".")
Pkg.instantiate()

using Distributed
using TOML
using Serialization

using Dates
using PDMats
using LinearAlgebra

addprocs(32)
println("Added $(nworkers()) workers.")

@everywhere begin
    using BathymetryReco
    using Distributions
end

config_file = abspath("paper_configs/parametrized/parameterized_normal_prior_config.toml")
toml_config = TOML.parsefile(config_file)
config = load_config(toml_config)
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings
io_config = config.io_settings
sensor_id = obs_config.sensor_id

###############################################################################
# Load the observation data                                                   #
###############################################################################

if obs_config.real_data
    obs_data = load_observation(obs_config.path, sim_config.tstart, sim_config.tinterval,
    sensor_id  = obs_config.sensor_id, noise_var=obs_config.noise_var)
    exp_type = "heat_tests"
    if occursin("mean", obs_config.path)
        exp_type = "heat_tests/mean_tests"
    end
else
    obs_data, exact_b = load_toy_observation(obs_config.path, obs_config.noise_var,
    sensor_rate=obs_config.sensor_rate, sensor_id=obs_config.sensor_id)
    exp_type = "toy_tests"
end

###############################################################################
# Setup the forward model, likelihood, prior and proposal for MCMC sampling   #
###############################################################################

@everywhere forward_model(params) = simulation(params, $sim_config, $obs_data)

# define likelihood distribution
likelihood_σ = mcmc_config.likelihood_σ
if likelihood_σ == 0.0
    flat_signal = forward_model(zeros(mcmc_config.dim))
    likelihood_σ = vec(std(obs_data.H .- flat_signal, dims=1)) # set to std of flat signal residuals
    println("Calculated likelihood std from flat signal residuals: $(likelihood_σ)")
end
if !obs_config.real_data
    likelihood_σ =  vec(obs_data.noise_std)
    println("Using $(likelihood_σ) std for Likelihood distribution.")
end

println("Using $(likelihood_σ) std for Likelihood distribution.")
likelihood_dist = MvNormal(zeros(size(likelihood_σ)), PDiagMat(likelihood_σ.^2))

# add newly calculated information to config
toml_config["sampler"]["likelihood_var"] = likelihood_σ


target_dir = joinpath("data/results/lp_scan/",
                      "lp_scan_$(Dates.format(now(), "Y-mm-dd-HH-MM-SS"))")

###############################################################################
# Run likelihood scan                                                #
###############################################################################

# log-likelihood: forward model, residual, sum over time steps (same as logjoint)
@everywhere function scan_ll(p, dist, H)
    try
        sim = forward_model(p)
        sim = length(sim) == length(H) ? reshape(sim, size(H)) : sim
        r = sim .- H                          # time × sensors
        return sum(logpdf(dist, r'))          # one column per time step
    catch err
        (err isa DimensionMismatch || err isa BoundsError) || rethrow(err)
        return -Inf                           # failed forward solve
    end
end

@everywhere begin
    μs = LinRange(1.5,12.5,23)
    σs = LinRange(0.1, 0.71, 50)
    hs = LinRange(0.0, 0.295, 25)
    p_grid_w = [[μ, σ] for μ in μs for σ in σs]
    p_grid_h = [[μ, sqrt(0.05) ,h] for μ in μs for h in hs]
end

println("Grid size: ", length(p_grid_h))

lls_w = pmap(p -> scan_ll(p, likelihood_dist, obs_data.H), p_grid_w)
lls_h = pmap(p -> scan_ll(p, likelihood_dist, obs_data.H), p_grid_h)

mkpath(target_dir)
cd(target_dir)
# Save the log-likelihood values
serialize("log_likelihood_w.jls", lls_w)
serialize("log_likelihood_h.jls", lls_h)
# Save the grid points
serialize("log_likelihood_grid_ms.jls", μs)
serialize("log_likelihood_grid_ss.jls", σs)
serialize("log_likelihood_grid_hs.jls", hs)
open("./experiment_config.toml", "w") do io
    TOML.print(io, toml_config)
end