# evaluate_single_run.jl
#
# Chain status, mode grouping, mode masses and chain selection for ONE run directory
# without a known target (e.g. experimental data). Same rules and thresholds as
# evaluate_chains.jl, but no truth-dependent output (deviations, coverage).
#
# Usage:  julia --project=. evaluate_single_run.jl <run_dir> [burn_in]
#
# Writes into <run_dir>:
#   chain_status.csv   (target = basename(run_dir), chain, status, mode, used, ...)
#   modes.csv
#   target_status.csv
#
# Assumed chain file layout (as in the plotting script):
#   columns 1:n_params = parameters, then lpost, ll, lprior, ar

using Pkg; Pkg.activate(".")

using Serialization, Statistics, LinearAlgebra, CSV, DataFrames, Printf
import MCMCDiagnosticTools as MDT

# ---- thresholds: keep identical to evaluate_chains.jl ----
const RHAT_MAX, ESS_MIN   = 1.01, 100     # converged (per chain)
const RHAT_TOL, ESS_TOL   = 1.05, 50      # near-converged (per chain)
const ESS_MODE, ESS_MODE_TOL = 400, 200   # pooled tail ESS of the dominant mode
const W_MIN = 0.05                        # plateau: mean width below this
const TOL_P, TOL_W, TOL_H, TOL_LP = 0.1, 0.05, 0.05, 10.0

run_dir = ARGS[1]
burn_in = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3000
label   = basename(normpath(run_dir))

# ---- load chains, sorted by chain number ----
files = filter(f -> occursin(r"^chain_\d+\.jls$", f), readdir(run_dir))
isempty(files) && error("no chain_*.jls files in $run_dir")
ids = [parse(Int, match(r"\d+", f).match) for f in files]
p = sortperm(ids); files, ids = files[p], ids[p]
raw = [deserialize(joinpath(run_dir, f)) for f in files]

n_params = size(raw[1], 2) - 4
lens = size.(raw, 1)
allequal(lens) || @warn "chains have different lengths $lens; truncating to the shortest"
n = minimum(lens)
burn_in < n || error("burn_in ($burn_in) >= chain length ($n)")
nc = length(raw)

θ  = [r[burn_in+1:n, 1:n_params] for r in raw]      # draws × params
lp = [r[burn_in+1:n, n_params+1] for r in raw]      # log posterior

# ---- per-chain diagnostics (split-R̂ within the chain, bulk/tail ESS) ----
as3(x) = reshape(x, size(x, 1), 1, size(x, 2))      # (draws, chains=1, params)
function chain_diag(x)
    a = as3(x)
    (rhat     = maximum(MDT.rhat(a; kind = :rank)),
     ess_bulk = minimum(MDT.ess(a; kind = :bulk)),
     ess_tail = minimum(MDT.ess(a; kind = :tail)),
     acc      = mean(any(diff(x, dims = 1) .!= 0, dims = 2)))
end
diags = [chain_diag(θ[c]) for c in 1:nc]

status = map(1:nc) do c
    d = diags[c]; e = min(d.ess_bulk, d.ess_tail)
    mean(θ[c][:, 2]) < W_MIN             && return "plateau"
    d.rhat < RHAT_MAX && e >= ESS_MIN    && return "converged"      # checked first
    d.rhat < RHAT_TOL && e >= ESS_TOL    && return "near-converged"
    "not converged"
end

# ---- mode grouping (greedy, highest mean lp first) ----
means = [vec(mean(θ[c], dims = 1)) for c in 1:nc]
mlp   = mean.(lp)
tols  = [TOL_P, TOL_W, TOL_H][1:n_params]
centers = Vector{Vector{Float64}}(); center_lp = Float64[]
mode_of = zeros(Int, nc)
for c in sortperm(mlp, rev = true)
    k = findfirst(i -> all(abs.(means[c] .- centers[i]) .<= tols) &&
                       abs(mlp[c] - center_lp[i]) <= TOL_LP, eachindex(centers))
    if k === nothing
        push!(centers, means[c]); push!(center_lp, mlp[c]); k = length(centers)
    end
    mode_of[c] = k
end
n_modes = length(centers)

# ---- sample-based Laplace estimate of the log mass per mode ----
function logZ(cs)
    isempty(cs) && return -Inf
    S = reduce(vcat, θ[cs]); L = reduce(vcat, lp[cs])
    Σ = Symmetric(cov(S))
    isposdef(Σ) || return -Inf
    mean(L) + 0.5 * logdet(2π * ℯ * Σ)
end
pooled_tail_ess(cs) = isempty(cs) ? 0.0 :
    minimum(MDT.ess(permutedims(cat(θ[cs]...; dims = 3), (1, 3, 2)); kind = :tail))

conv(k)  = [c for c in 1:nc if mode_of[c] == k && status[c] == "converged"]
nearc(k) = [c for c in 1:nc if mode_of[c] == k && status[c] in ("converged", "near-converged")]

lz_conv = [logZ(conv(k))  for k in 1:n_modes]
lz_near = [logZ(nearc(k)) for k in 1:n_modes]

# dominant mode: highest mass among modes with converged chains,
# otherwise among modes with near-converged chains (then provisional)
resolved = true; provisional = false
if any(isfinite, lz_conv)
    dom = argmax(lz_conv)
elseif any(isfinite, lz_near)
    dom = argmax(lz_near); provisional = true
else
    dom = 0; resolved = false
    @warn "$label: no converged or near-converged chain; not reported"
end

used = falses(nc); tess = 0.0
if dom > 0
    # an unconverged chain clearly above the dominant mode → unresolved
    if any(c -> status[c] in ("not converged", "plateau") && mlp[c] > center_lp[dom] + TOL_LP, 1:nc)
        @warn "$label: unconverged chain with higher log posterior than the dominant mode"
        resolved = false
    end
    cd, nd = conv(dom), nearc(dom)
    if (tess = pooled_tail_ess(cd)) >= ESS_MODE
        used[cd] .= true
    elseif (tess = pooled_tail_ess(nd)) >= ESS_MODE_TOL
        used[nd] .= true; provisional = true
    else
        @warn "$label: dominant mode has insufficient pooled tail ESS ($(round(tess)))"
        resolved = false
    end
    resolved || (used .= false)
end

# ---- output ----
pn = ["b_p", "w", "h"][1:n_params]
chain_df = DataFrame(target = fill(label, nc), chain = ids, status = status, mode = mode_of,
                     used = used, mean_lp = mlp,
                     rhat = getfield.(diags, :rhat), ess_bulk = getfield.(diags, :ess_bulk),
                     ess_tail = getfield.(diags, :ess_tail), acceptance = getfield.(diags, :acc))
for (j, nm) in enumerate(pn)
    chain_df[!, nm] = getindex.(means, j)
end

# mass fractions over modes with a finite estimate (converged chains, else near-converged)
lz = [isfinite(lz_conv[k]) ? lz_conv[k] : lz_near[k] for k in 1:n_modes]
fin = isfinite.(lz)
frac = zeros(n_modes)
if any(fin)
    m = maximum(lz[fin]); w = exp.(lz[fin] .- m); frac[fin] = w ./ sum(w)
end
modes_df = DataFrame(target = fill(label, n_modes), mode = 1:n_modes,
                     n_chains = [count(==(k), mode_of) for k in 1:n_modes],
                     n_converged = length.(conv.(1:n_modes)),
                     mean_lp = center_lp, logZ = lz, frac = frac, dominant = (1:n_modes) .== dom)
for (j, nm) in enumerate(pn)
    modes_df[!, nm] = getindex.(centers, j)
end

target_df = DataFrame(target = label, resolved = resolved, provisional = provisional,
                      dominant_mode = dom, n_used = count(used),
                      used_chains = join(ids[used], ";"), pooled_tail_ess = tess, burn_in = burn_in)

CSV.write(joinpath(run_dir, "chain_status.csv"), chain_df)
CSV.write(joinpath(run_dir, "modes.csv"), modes_df)
CSV.write(joinpath(run_dir, "target_status.csv"), target_df)

println("\n", label, ": resolved = ", resolved, ", provisional = ", provisional,
        ", dominant mode = ", dom, ", used chains = ", ids[used])
show(stdout, MIME("text/plain"), chain_df; allrows = true, allcols = true); println()
show(stdout, MIME("text/plain"), modes_df; allrows = true, allcols = true); println()