###############################################################################
# MCMC reconstruction of bathymetry from water surface height observations    #
# This script runs multiple MCMC chains in serial and stores the results      #
# along with diagnostic plots.                                                #
#                                                                             #
#   Author: Lars Stietz                                                       #
###############################################################################

using Pkg
Pkg.activate(".")
Pkg.instantiate()

using Dates
using TOML
using Serialization
using Plots

using Distributions
using PDMats
using LinearAlgebra
using BathymetryReco
using ProgressMeter
using SparseArrays
using Statistics

using Random

function adjoint_prior(xs; λ_L2 = 1e-7, λ_H1 = 1e-5, T = 1.0)
    dim = length(xs); dh = diff(xs)
    L2_prec   = λ_L2 * spdiagm(([dh;0] .+ [0;dh]) ./2)
    fd_matrix = spdiagm(dim-1, dim, 0 => -1 ./dh, 1 => 1 ./dh)
    H1_prec   = λ_H1 * fd_matrix' * spdiagm(dh) * fd_matrix
    P = (L2_prec + H1_prec) ./ T
    return MvNormalCanon(zeros(dim), PDMat(Symmetric(Matrix(P))))
end

function adjoint_likelihood(Nt, S;
                            γ = 0.5, δ = 0.5, dt, T, ws=fill(0.3 * sqrt(π/2), S))
    # Nt × S: row = time, column = sensor  →  vec stacks sensor 1, then sensor 2, …
    v = [T / (ws[s] * (γ * dt + δ * (n == Nt))) for n in 1:Nt, s in 1:S]
    return MvNormal(zeros(Nt * S), Diagonal(vec(v)))
end


ENV["GKSwstype"]="nul"

###############################################################################
# Load the configuration                                                      #
###############################################################################

function parse_args(args)
    opts = Dict{String,Any}("config" => abspath("./configs/configtest.toml"))
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--resume";       opts["resume"]   = abspath(args[i+1]); i += 2
        elseif a == "--stepsize"; opts["stepsize"] = parse(Float64, args[i+1]); i += 2
        elseif a == "--n";        opts["n"]        = parse(Int, args[i+1]); i += 2
        else                      opts["config"]   = abspath(a); i += 1
        end
    end
    return opts
end
opts       = parse_args(ARGS)
resume_dir = get(opts, "resume", nothing)

if resume_dir === nothing
    config_file = opts["config"]
    toml_config = TOML.parsefile(config_file)
    segment     = 0
else
    config_file  = joinpath(resume_dir, "experiment_config.toml")
    toml_config  = TOML.parsefile(config_file)
    prev_T       = toml_config["adjoint"]["T"]
    segment      = get(get(toml_config, "resume", Dict()), "segment", 0) + 1
    toml_config["resume"] = Dict("resumed_from" => resume_dir, "segment" => segment)
    toml_config["sampler"]["initial"] = []                   # states come from the stored chains
end

haskey(opts, "stepsize") && (toml_config["sampler"]["stepsize"] = [opts["stepsize"]])
haskey(opts, "n")        && (toml_config["sampler"]["n_samples"] = opts["n"])

config = load_config(toml_config)
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings
prior_settings = mcmc_config.prior
proposal_settings = mcmc_config.proposal
io_config = config.io_settings


base_seed = get(toml_config["sampler"], "seed", 1910)
seed      = base_seed + segment                              # new random stream per segment
Random.seed!(seed)
toml_config["sampler"]["seed"] = base_seed
println(resume_dir === nothing ? "Fresh run" : "Resuming $(resume_dir) (segment $segment)")

println("##############################\nLoad experiment data")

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

# Set up directory for storing results
store_exp = io_config.save
exp_name = split(splitpath(obs_config.path)[end], ".")[1]
# Directory structure for storing results experiment/sensors/prior/proposal/stepsize/timestamp_expname
run_id = "$(get(ENV, "SLURM_ARRAY_TASK_ID", "0"))"
target_dir = joinpath(io_config.output_dir,
                      exp_type,
                      "sensor-"*join(obs_config.sensor_id, "-"),
                      "prior-adjoint-H1",
                      "proposal-rw-priorcov",
                      "stepsize-"*join(string.(mcmc_config.γ),"-"),
                      "$(Dates.format(now(), "Y-mm-dd-HH-MM-SS"))_$(run_id)_$(exp_name)"* (segment > 0 ? "_seg$(segment)" : ""))

println("Storing results in: $target_dir")

println("#############################")

# create plot of the observation signal
ps = plot(;title="Observation signal", xlabel="time [s]", ylabel="Water surface height [m]")
plot!(ps, obs_data.t, obs_data.H; label=reshape(["Sensor $i" for i in obs_config.sensor_id], 1,length(obs_config.sensor_id)))

###############################################################################
# Setup the forward model, likelihood, prior and proposal for MCMC sampling   #
###############################################################################



# define forward model
solver  = swe_solver(sim_config)
forward_model(params) = simulation(params, solver, obs_data, correlated=true)

forward_model_uncorrelated(params) = simulation(params, solver, obs_data, correlated=false)

Nt, S  = size(obs_data.H)
sensors = obs_data.x
dt      = obs_data.t[2] - obs_data.t[1]

# Defining likelihood distribution
# bathymetry-agnostic error model: residual w.r.t. flat reference bathymetry (no bathymetry knowledge)
flat_signal = forward_model_uncorrelated(zeros(mcmc_config.dim))
residual    = obs_data.H .- flat_signal

C_spatial   = cov(residual)                                   # variance per sensor + covariance between sensors
likelihood_σ = sqrt.(diag(C_spatial))


dim = mcmc_config.dim
xs  = collect(range(sim_config.xbounds[1], sim_config.xbounds[2], length = dim))

# calculate correct scaling
γ_adj = 0.5; width = 0.3;
ws = fill(width * sqrt(π/2), S) # integral of Gaussian kernel with width 0.3
w = ws[1]
var_ref = S / sum(1 ./ likelihood_σ.^2)  # reference harmonic-mean variance for likelihood covariance
T = γ_adj * dt * w * var_ref  # scaling factor for objective function

if resume_dir !== nothing
    isapprox(T, prev_T; rtol = 1e-10) || error("T = $T differs from resumed run (T = $prev_T): posterior would change")
end

# Defining likelihood distribution
likelihood_dist = adjoint_likelihood(Nt, S; dt=dt, T=T, ws=ws)

# define adjoint prior distributions (H1 penalty)
prior_dist = [adjoint_prior(xs; T=T)]

toml_config["adjoint"] = Dict("T" => T, "var_ref" => var_ref, "w" => w, "gamma" => γ_adj, "delta" => 0.5,
    "dt" => dt, "lambda_L2" => 1e-7, "lambda_H1" => 1e-5, "sigma" => likelihood_σ, "kernel_width" => width)

println("Using prior distribution: adjoint H1 (T = $(T))")

# define proposal distribution
fixed = [1, dim]
Q  = Matrix(prior_dist[1].J)
Σc = zeros(dim, dim)
Σc[2:end-1, 2:end-1] = inv(Symmetric(Q[2:end-1, 2:end-1]))   # conditioned prior covariance
Σc[1, 1] = Σc[end, end] = 1e-12                               # masked anyway; keeps PDMat happy
proposal_kernel = PDMat(Symmetric(Σc))
proposal = MaskedProposal(RandomWalkProposal(mcmc_config.γ, proposal_kernel), fixed)

toml_config["sampler"]["proposal_kernel"] = "conditioned adjoint prior covariance"

# Put everything into the MCMC model
pos = Posterior(prior_dist, likelihood_dist)
model = MCMCModel(pos, forward_model, obs_data, proposal)

# Define initial parameters
if resume_dir !== nothing
    init_θ = [Vector{Float64}(deserialize(joinpath(resume_dir, "chain_$i.jls"))[end, 1:end-4])
              for i in 1:mcmc_config.n_chains]
else
    init_θ = mcmc_config.initial_θ
    if isempty(init_θ)
        G        = prior_dist[1]
        init_rng = MersenneTwister(get(toml_config["sampler"], "init_seed", seed))
        PII = Symmetric(Matrix(G.J)[2:end-1, 2:end-1])
        init_θ = [[0.0; rand(init_rng, MvNormalCanon(zeros(dim-2), PDMat(PII))); 0.0] for _ in 1:mcmc_config.n_chains]
    end
end
all(length.(init_θ) .== mcmc_config.dim) || error("initial states must have length $(mcmc_config.dim)")

# fix boundary parameters to zero
foreach(θ -> θ[fixed] .= 0, init_θ)
inip = plot(xs, init_θ, label = permutedims(["chain $i" for i in eachindex(init_θ)]), xlabel = "x [m]", ylabel = "b [m]")
toml_config["sampler"]["init"] = init_θ

toml_config["sampler"]["mask_fixed"] = fixed
toml_config["run_info"] = Dict("git_commit" => readchomp(`git rev-parse --short HEAD`),
                               "uncommitted_changes" => !isempty(readchomp(`git status --porcelain`)),
                               "julia_version" => string(VERSION), "date" => string(now()),
                               "script" => basename(@__FILE__))
println("#############################")

println("Start $(mcmc_config.n_chains) chains with $(mcmc_config.n) samples: \n#############################" )

###############################################################################
# Run the MCMC sampling                                                       #
###############################################################################

@assert diag(likelihood_dist.Σ)[1] ≈ var_ref
@assert length(forward_model(zeros(dim))) == Nt * S
println("init amplitude: ", maximum(abs, reduce(hcat, init_θ)), " m")

ckpt_every = get(toml_config["output"], "checkpoint_every", 5000)
ckpt_dir   = joinpath(toml_config["output"]["path"], "checkpoints")
mkpath(ckpt_dir)
run_tag    = splitext(basename(config_file))[1]            # unique per array job (one config each)
toml_config["sampler"]["run_tag"] = run_tag

open(joinpath(ckpt_dir, "$(run_tag)_config.toml"), "w") do io; TOML.print(io, toml_config); end

chains = []
for i in 1:mcmc_config.n_chains
    ckpt_file = joinpath(ckpt_dir, "$(run_tag)_chain_$(i).jls")
    function write_ckpt(iter, ch)
        tmp = ckpt_file * ".tmp"
        serialize(tmp, Matrix(ch))                         # write to a temporary file first,
        mv(tmp, ckpt_file; force=true)                     # then replace: never a half-written checkpoint
    end
    chain = sample_chain(model, mcmc_config, init_θ[i], verbose=true, logging=Progress(mcmc_config.n),
                         callback_every=ckpt_every, callback=write_ckpt)
    push!(chains, chain)
end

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
        serialize("chain_$i.jls", chains[i])

        # Plot the chain
        plot!(pc,chains[i][:,1:end-4]; label="") # sampled parameters
        plot!(plp, chains[i][:,end-3]; label="$i: log p(θ)") # log p
        plot!(pll, chains[i][:,end-2]; label="$i: log likelihood") # log likelihood
        plot!(plprior, chains[i][:,end-1]; label="$i: log prior") # log prior
        plot!(pla, chains[i][:,end]; label="$i: α") # acceptance rate
    end

    cd("./plots")
    savefig(ps, "observation_signal.png")
    savefig(inip, "initial_parameters.png")
    savefig(pc, "chain.png")
    savefig(plp, "logp.png")
    savefig(pll, "loglikelihood.png")
    savefig(plprior, "logprior.png")
    savefig(pla, "acceptance_rate.png")
end