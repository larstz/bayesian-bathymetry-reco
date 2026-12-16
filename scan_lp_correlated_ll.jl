using Pkg
Pkg.activate(".")
Pkg.instantiate()

using Distributed
using TOML
using Serialization
using Distributions
using Dates
using PDMats
using LinearAlgebra

using FFTW
using StatsBase
using LsqFit
using Random

addprocs(1)
println("Added $(nworkers()) workers.")

@everywhere begin
    using BathymetryReco, Distributions
end

config_file = abspath("paper_configs/parametrized/parameterized_normal_prior_expdata_config.toml")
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

###############################################################################
# Setup the forward model, likelihood, prior and proposal for MCMC sampling   #
###############################################################################

@everywhere const solver = swe_solver($sim_config)
@everywhere forward_model_uncorrelated(p) = simulation(p, solver, $obs_data, correlated=false)
@everywhere forward_model_correlated(p)   = simulation(p, solver, $obs_data, correlated=true)

ar_cfg = get(toml_config, "likelihood_ar", Dict{String,Any}())
ar_p   = Int(get(ar_cfg, "p", 20))                            # AR order (20 samples = 0.2 s)
# further heats whose agnostic residual obs_k − F_k(0) is pooled into the AR fit (each simulated with its own sensor-1 record);
# empty: fit on the inverted run only
calib_files = String.(get(ar_cfg, "calibration_heats", String[]))
calib_files = filter(f -> abspath(f) != abspath(obs_config.path), calib_files)   # the inverted run is always included once

function residual(file)                              # obs − F(0) of another heat, simulated with its own sensor-1 record
    obs_k = load_observation(file, sim_config.tstart, sim_config.tinterval,
                             sensor_id=obs_config.sensor_id, noise_std=obs_config.noise_var)
    setup = SimulationSetup(sim_config.xbounds, sim_config.sensor_pos, sim_config.timestep, sim_config.nx,
                            sim_config.tstart, sim_config.tinterval, sim_config.g, sim_config.kappa,
                            sim_config.dealias, sim_config.scenario, file, sim_config.bathy_name)
    return obs_k.H .- simulation(zeros(mcmc_config.dim), swe_solver(setup), obs_k, correlated=false)
end

calib_residuals = [residual(f) for f in calib_files]
# define likelihood distribution
# Defining likelihood distribution
flat_signal = forward_model_uncorrelated(zeros(mcmc_config.dim))
residual    = obs_data.H .- flat_signal
timesteps   = length(obs_data.t)
dt          = obs_data.t[2] - obs_data.t[1]


C_spatial   = cov(reduce(vcat, calib_residuals))                                   # variance per sensor + covariance between sensors
likelihood_σ = sqrt.(diag(C_spatial))
println("likelihood std per sensor (agnostic): $(likelihood_σ)")

# temporal correlation: damped oscillation, fitted jointly to all sensors up to ~one wave period
maxlag = min(300, timesteps ÷ 3)
lags   = collect(0:maxlag) .* dt
acf    = autocor(calib_residuals, 0:maxlag)                          # (maxlag+1) × sensors

Sf  = abs.(fft(calib_residual[1], 1)) .^ 2                             # initial guess: dominant frequency
idx = 2:div(timesteps, 2)
fr  = fftfreq(timesteps, 1 / dt)[idx][[argmax(Sf[idx, i]) for i in axes(Sf, 2)]]
p0  = [1.0, mean(fr)]

damped_oscillation(τ, p) = exp.(-abs.(τ) ./ p[1]) .* cos.(2π * p[2] .* τ)
p_fit = curve_fit(damped_oscillation, repeat(lags, size(acf, 2)), vec(acf), p0).param
println("temporal kernel: ℓ = $(p_fit[1]) s, f = $(p_fit[2]) Hz")

C_temporal = damped_oscillation(obs_data.t .- obs_data.t', p_fit)
C_total    = Symmetric(kron(C_spatial, C_temporal))
likelihood_dist = MvNormal(zeros(length(residual)), PDMat(Matrix(C_total)))

# define prior distributions
prior_dist = Vector{Distribution}()
for (i, prior_type) in enumerate(mcmc_config.prior.type)
    prior_param = [mcmc_config.prior.loc[i], mcmc_config.prior.scale[i]]
    if prior_type == "normal"
        push!(prior_dist, Normal(prior_param...))
    elseif prior_type == "uniform"
        push!(prior_dist, Uniform(prior_param...))
    else
        error("Unsupported prior type: $prior_type")
    end
end

# define proposal distribution, not used for likelihood scan but needed to create the model
proposal_kernel = PDMat(Matrix(I, mcmc_config.dim, mcmc_config.dim))
proposal = RandomWalkProposal(mcmc_config.γ, proposal_kernel)

# add newly calculated information to config
toml_config["sampler"]["likelihood_var"] = likelihood_σ

pos = Posterior(prior_dist, likelihood_dist)
model = MCMCModel(pos, forward_model_correlated, obs_data, proposal)

target_dir = joinpath("data/results/lp_scan/",
                      "lp_scan_$(Dates.format(now(), "Y-mm-dd-HH-MM-SS"))_correlated")


###############################################################################
# Run likelihood scan                                                #
###############################################################################
# log-likelihood: forward model, residual, sum over time steps (same as logjoint)
@everywhere function scan_ll(p, dist, H)
    try
        sim = forward_model_correlated(p)
        r = sim .- vec(H)                          # time × sensors
        return logpdf(dist, r)          # one column per time step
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