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

using Random

ENV["GKSwstype"]="nul"

###############################################################################
# Load the configuration                                                      #
###############################################################################

println("#############################\nRead in config file" )

function parse_args(args)
    opts = Dict{String,Any}("config" => abspath("./configs/configtest.toml"))
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--resume";       opts["resume"]   = abspath(args[i+1]); i += 2
        elseif a == "--stepsize"; opts["stepsize"] = parse(Float64, args[i+1]); i += 2
        elseif a == "--n";        opts["n"]        = parse(Int, args[i+1]); i += 2
        elseif a == "--total";    opts["total"]    = parse(Int, args[i+1]); i += 2
        else                      opts["config"]   = abspath(a); i += 1
        end
    end
    return opts
end
opts       = parse_args(ARGS)
resume_dir = get(opts, "resume", nothing)

if resume_dir === nothing
    config_file = opts["config"]
    toml_config = TOML.parsefile(config_file) # load toml to modify later
    segment     = 0
else
    if isfile(resume_dir)   # unfinished run: original config file + its checkpoints
        config_file = resume_dir
        toml_config = TOML.parsefile(config_file)
        ckpt_tag    = splitext(basename(config_file))[1]
        chain_files = [joinpath(toml_config["output"]["path"], "checkpoints", "$(ckpt_tag)_chain_$i.jls")
                       for i in 1:toml_config["sampler"]["n_chains"]]
    else                    # results directory, or a directory with a config + copied checkpoints
        files = readdir(resume_dir)
        tomls = "experiment_config.toml" in files ? ["experiment_config.toml"] : filter(endswith(".toml"), files)
        length(tomls) == 1 || error("expected one .toml (or experiment_config.toml) in $resume_dir, found $tomls")
        config_file = joinpath(resume_dir, tomls[1])
        toml_config = TOML.parsefile(config_file)
        function find_chain(i)
            "chain_$i.jls" in files && return joinpath(resume_dir, "chain_$i.jls")
            c = filter(endswith("_chain_$i.jls"), files)       # checkpoint naming: <tag>_chain_i.jls
            length(c) == 1 || error("expected one chain_$i.jls or *_chain_$i.jls in $resume_dir, found $c")
            return joinpath(resume_dir, c[1])
        end
        chain_files = [find_chain(i) for i in 1:toml_config["sampler"]["n_chains"]]
    end
    println("Resuming from config $(config_file) and chains $(chain_files)")
    prev_chains = deserialize.(chain_files)
    n_done      = size(prev_chains[1], 1) - 1                  # rows = samples + initial state
    all(size.(prev_chains, 1) .== n_done + 1) || error("stored chains have different lengths: $(size.(prev_chains, 1))")
    prev_σ      = get(toml_config["sampler"], "likelihood_sigma", nothing)  # not stored by older runs
    segment     = get(get(toml_config, "resume", Dict()), "segment", 0) + 1
    toml_config["resume"] = Dict("resumed_from" => resume_dir, "segment" => segment, "samples_before" => n_done)
    toml_config["sampler"]["initial"] = []                    # states come from the stored chains
    println("Loaded $(length(prev_chains)) chain(s) with $(n_done) samples from $(resume_dir)")
end

haskey(opts, "stepsize") && (toml_config["sampler"]["stepsize"] = [opts["stepsize"]])
haskey(opts, "n")        && (toml_config["sampler"]["n_samples"] = opts["n"])
if haskey(opts, "total")
    resume_dir === nothing && error("--total only makes sense together with --resume")
    n_more = opts["total"] - n_done
    n_more > 0 || (println("Already $(n_done) ≥ $(opts["total"]) samples, nothing to do."); exit(0))
    toml_config["sampler"]["n_samples"] = n_more
    println("Sampling $(n_more) more to reach $(opts["total"])")
end

config = load_config(toml_config)
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings
prior_settings = mcmc_config.prior
proposal_settings = mcmc_config.proposal
io_config = config.io_settings

base_seed = get(toml_config["sampler"], "seed", 1910)
seed      = base_seed + segment                               # new random stream per segment
Random.seed!(seed)
toml_config["sampler"]["seed"] = base_seed
println("Random seed: $(seed)")
println(resume_dir === nothing ? "Fresh run" : "Resuming $(resume_dir) (segment $segment)")

println("##############################\nLoad experiment data")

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

# Set up directory for storing results
store_exp = io_config.save
exp_name = split(splitpath(obs_config.path)[end], ".")[1]
# Directory structure for storing results experiment/sensors/prior/proposal/stepsize/timestamp_expname
run_id = "$(get(ENV, "SLURM_ARRAY_TASK_ID", "0"))"
target_dir = joinpath(io_config.output_dir,
                      exp_type,
                      "sensor-"*join(obs_config.sensor_id, "-"),
                      "prior-"*join(prior_settings.type,"-"),
                      "proposal-"*proposal_settings.type * "-" * proposal_settings.kernel,
                      "stepsize-"*join(string.(mcmc_config.γ),"-"),
                      "$(Dates.format(now(), "Y-mm-dd-HH-MM-SS"))_$(run_id)_$(exp_name)" * (segment > 0 ? "_seg$(segment)" : ""))

println("Storing results in: $target_dir")

println("#############################")

# create plot of the observation signal
ps = plot(;title="Observation signal", xlabel="time [s]", ylabel="Water surface height [m]")
plot!(ps, obs_data.t, obs_data.H; label=reshape(["Sensor $i" for i in obs_config.sensor_id], 1,length(obs_config.sensor_id)))

###############################################################################
# Setup the forward model, likelihood, prior and proposal for MCMC sampling   #
###############################################################################

# define forward model
solver = swe_solver(sim_config)
forward_model(params) = simulation(params, solver, obs_data)

# Defining likelihood distribution
likelihood_σ = mcmc_config.likelihood_σ
if likelihood_σ == 0.0
    flat_signal = forward_model(zeros(mcmc_config.dim))
    likelihood_σ = vec(std(obs_data.H .- flat_signal, dims=1)) # set to std of flat signal residuals
    println("Calculated likelihood std from flat signal residuals: $(likelihood_σ)")
end
if !obs_config.real_data
    likelihood_σ = vec(obs_data.noise_std)
    println("Using $(likelihood_σ) std for Likelihood distribution.")
end

println("Using $(likelihood_σ) std for Likelihood distribution.")
if resume_dir !== nothing && prev_σ !== nothing
    isapprox(likelihood_σ, prev_σ; rtol = 1e-10) || error("likelihood σ = $likelihood_σ differs from resumed run ($prev_σ): posterior would change")
end
toml_config["sampler"]["likelihood_sigma"] = collect(likelihood_σ)
likelihood_dist = MvNormal(zeros(size(likelihood_σ)), PDiagMat(likelihood_σ.^2))

# define prior distributions
prior_dist = Vector{Distribution}()
for prior_type in lowercase.(prior_settings.type)
    if prior_type == "smooth"
        smooth_kernel = SqExpMvNormal(mcmc_config.dim, prior_settings.lengthscale, prior_settings.var)
        push!(prior_dist, MvNormal(smooth_kernel))
    elseif prior_type == "sparse"
        push!(prior_dist, Cauchy(prior_settings.loc, prior_settings.scale))
    end
end
println("Using prior distribution: $(prior_settings.type)")

# define proposal distribution
proposal_kernel = PDMat(Matrix(I, mcmc_config.dim, mcmc_config.dim))
if proposal_settings.kernel == "smooth"
    kernel = SqExpMvNormal(mcmc_config.dim, proposal_settings.lengthscale, proposal_settings.var)
    proposal_kernel = MvNormal(kernel).Σ
end

proposal = RandomWalkProposal(mcmc_config.γ, proposal_kernel)
fixed = [1, mcmc_config.dim]  # mask fixed parameters (first and last)
proposal = MaskedProposal(proposal, fixed)  # mask fixed parameters
if lowercase(proposal_settings.type) == "pcn"
    if "smooth" in lowercase.(prior_settings.type)
        C_pcn   = MvNormal(SqExpMvNormal(mcmc_config.dim, prior_settings.lengthscale, prior_settings.var)).Σ
        pcn_ref = "smooth prior (lengthscale = $(prior_settings.lengthscale), var = $(prior_settings.var))"
    else
        @warn "pCN without a Gaussian (smooth) prior: using the proposal kernel as reference covariance; valid, but less efficient"
        C_pcn   = PDMat(Symmetric(Matrix(proposal_kernel)))
        pcn_ref = "proposal kernel ($(proposal_settings.kernel), lengthscale = $(proposal_settings.lengthscale), var = $(proposal_settings.var))"
    end
    proposal = MaskedProposal(pCNProposal(mcmc_config.γ[1], C_pcn), fixed)
    toml_config["sampler"]["pcn_reference"] = pcn_ref
    println("pCN reference covariance: $(pcn_ref)")
end
println("Using proposal: $(proposal_settings.type)")

# Deprecated: (Now directly specified in config file by user)
# toml_config["sampler"]["prior"] = "$prior_dist"
# toml_config["sampler"]["proposal"] = "$proposal_kernel"
# toml_config["sampler"]["proposal_type"] = "$(typeof(proposal))"

# Put everything into the MCMC model
pos = Posterior(prior_dist, likelihood_dist)
model = MCMCModel(pos, forward_model, obs_data, proposal)

# Define initial parameters
init_θ = mcmc_config.initial_θ
xs = collect(range(sim_config.xbounds[1], sim_config.xbounds[2], length=mcmc_config.dim))
if resume_dir !== nothing
    init_θ = [Vector{Float64}(c[end, 1:end-4]) for c in prev_chains]
elseif isempty(init_θ)
    #init_θ = [zeros(mcmc_config.dim) for i in 1:mcmc_config.n_chains]
    pr       = toml_config["sampler"]["prior"]
    G        = MvNormal(SqExpMvNormal(mcmc_config.dim, Int(pr["lengthscale"]), pr["var"]))   # smooth (Gaussian) prior part
    init_rng = MersenneTwister(get(toml_config["sampler"], "init_seed", seed))
    init_θ   = [rand(init_rng, G) for _ in 1:mcmc_config.n_chains]
end
all(length.(init_θ) .== mcmc_config.dim) || error("initial states must have length $(mcmc_config.dim)")

# fix boundary parameters to zero
foreach(θ -> θ[fixed] .= 0, init_θ)
toml_config["sampler"]["init"] = init_θ

toml_config["sampler"]["mask_fixed"] = fixed
toml_config["run_info"] = Dict("git_commit" => readchomp(`git rev-parse --short HEAD`),
                               "uncommitted_changes" => !isempty(readchomp(`git status --porcelain`)),
                               "julia_version" => string(VERSION), "date" => string(now()),
                               "script" => basename(@__FILE__))

inip = plot(xs, init_θ, label=permutedims(["chain $(i)" for i in eachindex(init_θ)]), xlabel="x [m]", ylabel="b [m]")
println("#############################")

println("Start $(mcmc_config.n_chains) chains with $(mcmc_config.n) samples: \n#############################" )

###############################################################################
# Run the MCMC sampling                                                       #
###############################################################################
ckpt_every = get(toml_config["output"], "checkpoint_every", 500)
ckpt_dir   = joinpath(toml_config["output"]["path"], "checkpoints")
mkpath(ckpt_dir)
run_tag    = resume_dir === nothing ? splitext(basename(config_file))[1] :   # unique per array job (one config each)
             splitext(basename(resume_dir))[1] * "_seg$(segment)"        # resumed runs all read "experiment_config.toml"

chains = []
for i in 1:mcmc_config.n_chains
    ckpt_file = joinpath(ckpt_dir, "$(run_tag)_chain_$(i).jls")
    # on resume: prepend the earlier segments; row 1 of a new segment repeats their last state
    full(ch) = resume_dir === nothing ? Matrix(ch) : vcat(prev_chains[i], ch[2:end, :])
    function write_ckpt(iter, ch)
        tmp = ckpt_file * ".tmp"
        serialize(tmp, full(ch))                           # write to a temporary file first,
        mv(tmp, ckpt_file; force=true)                     # then replace: never a half-written checkpoint
    end
    chain = sample_chain(model, mcmc_config, init_θ[i], verbose=true, logging=Progress(mcmc_config.n),
                         callback_every=ckpt_every, callback=write_ckpt)
    push!(chains, full(chain))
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