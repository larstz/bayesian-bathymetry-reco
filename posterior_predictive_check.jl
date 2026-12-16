using Pkg
Pkg.activate(".")
using Serialization
using MCMCChains
using Distributions
using Distributed
using TOML

parallel = true

if parallel
    addprocs(32)
    @everywhere begin
        using BathymetryReco
    end
else
    using BathymetryReco
end

# robust config access: returns `default` if a section or key is missing (older / real-data / correlated-ll configs)
function cfgget(cf, keys...; default=nothing)
    v = cf
    for k in keys
        (v isa AbstractDict && haskey(v, k)) || return default
        v = v[k]
    end
    return v
end

println("#############################\nRead in chain" )

# usage: julia posterior_predictive_check.jl <experiment dir> [held-out heat files ...]
#   e.g. julia posterior_predictive_check.jl <exp> data/experiment_data/with_bathymetry/Heat{2..20}.txt
exp_dir = ARGS[1]
heldout_files = ARGS[2:end]
ani = false
include_adjoint = false
plot_sensor_simulation = false
appendix = ""

# pool all chains of the run, not only chain_1
chain_files = String[]
for (dir, _, files) in walkdir(exp_dir)
    if rstrip(splitdir(dir)[1], '/') == rstrip(exp_dir, '/')
        append!(chain_files, joinpath.(dir, filter(x -> occursin(r"chain_1\.jls", x), files)))
    end
end
isempty(chain_files) && error("no chain_1.jls found below $experiment")

chains = deserialize.(chain_files)
println("Using chains: ", chain_files)

lens    = [size(s, 1) for s in chains]
max_samples = minimum(lens)
all(lens .== max_samples) || @warn "chains have different lengths $(lens); truncating all to $max_samples"

cfgs  = [TOML.parsefile(joinpath(dirname(c), "experiment_config.toml")) for c in chain_files]
cfg = cfgs[1]  # all chains of a run share the same config
# reproducibility: all runs must share code version and setup
for (sec, key) in (("run_info", "git_commit"), ("run_info", "uncommitted_changes"),
                   ("sampler", "prior"), ("sampler", "proposal"), ("sampler", "stepsize"),
                   ("sampler", "likelihood_sigma"), ("observation", "path"))
    vals = unique([get(get(cf, sec, Dict()), key, missing) for cf in cfgs])
    length(vals) > 1 && @warn "runs differ in $sec.$key" vals
end
any(cf -> get(get(cf, "run_info", Dict()), "uncommitted_changes", false), cfgs) &&
    @warn "runs were made with uncommitted changes: the git commit alone does not reproduce them"

config = load_config(cfg)
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings

# Load the data
if obs_config.real_data
    obs_data = load_observation(obs_config.path, sim_config.tstart, sim_config.tinterval)
else
    obs_data, exact_b = load_toy_observation(obs_config.path, obs_config.noise_var, sensor_rate=obs_config.sensor_rate)
end

burnin = 20_000        # same burn-in as evaluate_chains_discrete.jl
n_ppc = 1000         # posterior draws pushed through the forward model (equally spaced = thinning)

samples = vcat([c[burnin+1:end, :] for c in chains]...)

draw_id = round.(Int, range(1, size(samples, 1), length=min(n_ppc, size(samples, 1))))
sample_number = length(draw_id)

bathy = samples[draw_id, 1:mcmc_config.dim]
lp = samples[draw_id, mcmc_config.dim+1]
ar = samples[draw_id, end]

# data sets to predict: the inverted one and the held-out heats.
# Each heat is simulated with its own boundary record (sensor 1 of that heat).
datasets = [("inverted", sim_config, obs_data)]
for file in heldout_files
    abspath(file) == abspath(obs_config.path) && @warn "$(file) is the inverted data set, not held out"
    obs_k = load_observation(file, sim_config.tstart, sim_config.tinterval)
    push!(datasets, (splitext(basename(file))[1], BathymetryReco.with_bc(sim_config, file), obs_k))
end

for (name, setup, obs) in datasets
    println("Simulating $(sample_number) posterior draws for $(name) (bc: $(setup.bc_file))")
    if parallel
        sims = pmap(i -> simulation(bathy[i, :], setup, obs), 1:sample_number)
    else
        sims = [simulation(bathy[i, :], setup, obs) for i in 1:sample_number]
    end

    sensor_simulations = Array{Float64}(undef, sample_number, length(obs.t), length(obs.x))
    for (i, sim) in enumerate(sims)
        sensor_simulations[i, :, :] = sim
    end

    # F(b_s) only; measurement noise is added in posterior_predictive_check_plot.jl
    serialize(joinpath(exp_dir, "sensor_simulations_$(name).jls"),
              (; sensor_simulations, H = obs.H, t = obs.t, bc_file = setup.bc_file,
                 draw_id, chain_files, burnin))
end