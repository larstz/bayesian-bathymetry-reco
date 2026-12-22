# compare_adjoint_pooled.jl
# Compare adjoint optimisation result with the pooled posterior mean of the
# sampled (Bayesian) adjoint objective, Heat 1, sensors 2-3-4.
using Pkg
Pkg.activate(".")
using CSV, DataFrames, Statistics, Plots, MCMCChains, Serialization, TOML, LaTeXStrings
using DataInterpolations          # only used if the grids differ
using BathymetryReco

include("my_theme.jl")
theme(:custom)

adj_dir = ARGS[1]

experiment = ARGS[2]

out_dir= joinpath(experiment, "comparison_adjoint")
mkpath(out_dir)


burn_in = 20_000
n_par = 64

# Load data
adj    = CSV.read(joinpath(adj_dir, "adjoint_solution_equidistant.csv"), DataFrame)

chain_list = String[]
for (dir, _, files) in walkdir(experiment)
    if rstrip(splitdir(dir)[1], '/') == rstrip(experiment, '/')
        append!(chain_list, joinpath.(dir, filter(f -> occursin(r"chain_[0-9]+\.jls", f), files)))
    end
end
isempty(chain_list) && error("no chain_*.jls found below $experiment")
println("Found $(length(chain_list)) chains:"); foreach(c -> println("  ", c), chain_list)

samples = deserialize.(chain_list)
@assert allequal(size.(samples)) "chains have different lengths"

# draws × parameters × chains; burn-in removed ONCE, all statistics use this tensor
chain_tensor = cat(samples...; dims = 3)[burn_in+1:end, 1:n_par, :]
n_draw, _, n_chain = size(chain_tensor)
println("Post burn-in: $n_draw draws × $n_chain chains")

# grid from the stored run config (xbounds), not hard-coded
run_cfg = TOML.parsefile(joinpath(dirname(chain_list[1]), "experiment_config.toml"))
xb = run_cfg["simulation"]["xbounds"]
xs = collect(range(xb[1], xb[2], length = n_par))

# Put everything on the sampling grid. Fails loudly if a grid lies outside
# the reference range instead of extrapolating silently.
function on_grid(xs, ys, xq)
    xs == xq && return collect(ys)
    @assert minimum(xs) <= minimum(xq) && maximum(xq) <= maximum(xs) "grid outside data range"
    @warn "Interpolating onto sampling grid (PCHIP)"
    itp = PCHIPInterpolation(ys, xs)
    return itp.(xq)
end

b_adj  = on_grid(adj.x, adj.b, xs)
b_ref  = exp_bathymetry(xs)

mcmc_chains = Chains(chain_tensor)
rh = rhat(mcmc_chains)[:, :rhat]                # rank-normalised split-R̂
println("max R̂ = ", round(maximum(rh), digits = 3),
        "  (", sum(rh .> 1.01), "/", length(rh), " nodes with R̂ > 1.01)")
maximum(rh) > 1.05 && @warn "Chains disagree — check for multiple modes before using the pooled mean"

pooled  = reduce(vcat, [chain_tensor[:, :, c] for c in 1:n_chain])   # (n_draw*n_chain) × 64
pooeld_chains = Chains(pooled)
b_pool  = vec(mean(pooled, dims = 1))
b_pool_median = vec(median(pooled, dims = 1))
q_low   = hpd(pooeld_chains)[:,:lower]
q_high  = hpd(pooeld_chains)[:,:upper]
chain_means = dropdims(mean(chain_tensor, dims = 1), dims = 1)       # 64 × n_chain


CSV.write(joinpath(out_dir, "pooled_posterior.csv"),
          DataFrame(x = xs, mean = b_pool, q025 = q_low, q975 = q_high))

# ---------------------------------------------------------------------------
# Plot: pooled mean (+ 95 % band if available) vs adjoint vs reference
# ---------------------------------------------------------------------------
p = plot(xlabel = L"x \ [\mathrm{m}]", ylabel = L"b(x) \ [\mathrm{m}]", grid = true)
plot!(p, xs, b_ref, color = :black, label = "")
plot!(p, xs, b_adj, ls = :dash, label = "adjoint optimisation", color = Plots.palette(:default)[1])
plot!(p, xs, b_pool, ribbon = (b_pool .- q_low, q_high .- b_pool), fillalpha = 0.2,
      label = "pooled mean, 95% HPD", color = Plots.palette(:default)[2])
scatter!(p, [3.5, 5.5, 7.5], zeros(3), color = :black, marker = :star5, markersize = 6,
    label = "")
savefig(p, joinpath(out_dir, "adjoint_vs_pooled.png"))
savefig(p, joinpath(out_dir, "adjoint_vs_pooled.pdf"))

p = plot(xlabel = L"x \ [\mathrm{m}]", ylabel = L"b(x) \ [\mathrm{m}]", grid = true)
plot!(p, xs, b_adj, ls = :dash, label = "adjoint optimisation")
plot!(p, xs, b_pool_median, ribbon = (b_pool_median .- q_low, q_high .- b_pool_median), fillalpha = 0.2,
      label = "pooled median, 95% HPD")
plot!(p, xs, b_ref, color = :black, label = "exact")
scatter!(p, [3.5, 5.5, 7.5], zeros(3), color = :black, marker = :star5, markersize = 6,
         label = "sensors")
savefig(p, joinpath(out_dir, "adjoint_vs_pooled_median.png"))
savefig(p, joinpath(out_dir, "adjoint_vs_pooled_median.pdf"))
# ---------------------------------------------------------------------------
# Metrics (all in %, reference = measured bathymetry)
# ---------------------------------------------------------------------------

metrics(b) = (NRMSE = nrmse(b, b_ref), relL2 = relL2(b, b_ref), relLinf = relLinf(b, b_ref),
              max_b = maximum(b), max_loc = xs[argmax(b)])

per_chain = DataFrame([metrics(c) for c in eachcol(chain_means)])
se(v) = std(v) / sqrt(length(v))
colstat(f, df) = NamedTuple{Tuple(Symbol.(names(df)))}(Tuple(f.(eachcol(df))))

results = DataFrame([
    merge((method = "adjoint optimisation",),  metrics(b_adj)),
    merge((method = "pooled posterior mean",), metrics(b_pool)),
    merge((method = "pooled posterior median",), metrics(b_pool_median)),
    merge((method = "chain means: mean",), colstat(mean, per_chain)),
    merge((method = "chain means: se",),   colstat(se,   per_chain)),
])

CSV.write(joinpath(out_dir, "metrics_adjoint_vs_pooled.csv"), results)
display(results)

println("\nPooled mean vs adjoint optimum (adjoint as reference):")
println("  NRMSE   = ", round(nrmse(b_pool, b_adj),   digits = 2), " %")
println("  relL2   = ", round(relL2(b_pool, b_adj),   digits = 2), " %")
println("  relLinf = ", round(relLinf(b_pool, b_adj), digits = 2), " %")

println("\nPooled median vs adjoint optimum (adjoint as reference):")
println("  NRMSE   = ", round(nrmse(b_pool_median, b_adj),   digits = 2), " %")
println("  relL2   = ", round(relL2(b_pool_median, b_adj),   digits = 2), " %")
println("  relLinf = ", round(relLinf(b_pool_median, b_adj), digits = 2), " %")