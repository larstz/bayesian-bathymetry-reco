using Pkg
Pkg.activate(".")
Pkg.instantiate()

using CairoMakie
using Serialization
using LaTeXStrings
using Distributions
using BathymetryReco

pt_per_unit = 1
figsize = (390, round(Int, 390*0.618))
set_theme!(theme_latexfonts(),
            fontsize=12,
            size=figsize,
            figure_padding=2)

function get_prior(prior, points)
    return sum(logpdf.(prior, points), dims=1)
end

# numerically stable log(sum(exp(v)))
function logsumexp(v)
    m = maximum(v)
    return isfinite(m) ? m + log(sum(exp.(v .- m))) : m
end

function finite_minmax(mat)
    finite_vals = mat[isfinite.(mat)]
    return minimum(finite_vals), maximum(finite_vals)
end

function common_colorrange(mats...)
    mins = Float64[]
    maxs = Float64[]
    for mat in mats
        mat_min, mat_max = finite_minmax(mat[:, :])
        println("Matrix min: ", mat_min, " max: ", mat_max)
        push!(mins, mat_min)
        push!(maxs, mat_max)
    end
    return (maximum(mins), maximum(maxs))
end

println("Read in data from disk")

cwd = pwd()
lp_experiment = ARGS[1]

test_prior = true


scale_vals = 1000
xlabel = latexstring("b_p")
ylabel = latexstring("b_w")
xlims = (1.5, 12.5)
ylims = (0.1, 0.71)     # b_w is the standard deviation of the Gaussian
yticks = 0.1:0.1:0.7

# the scan stores only the log-likelihood on the (b_p, b_w) grid; priors are added here
lls = deserialize(joinpath(lp_experiment, "log_likelihood_w.jls"))
ps = deserialize(joinpath(lp_experiment, "log_likelihood_grid_ms.jls"))
ws = deserialize(joinpath(lp_experiment, "log_likelihood_grid_ss.jls"))
ys = ws

p_grid = hcat([[μ, σ] for μ in ps for σ in ys]...)

# prior of the paper's position-width test, added to the likelihood for "log_posterior"
paper_prior = [Uniform(1.5, 12.5), Uniform(0.0, 1.0)]
lps = lls .+ vec(get_prior(paper_prior, p_grid))

println("Grid size: ", size(p_grid))
println("size of ys: ", size(ys))

lp_mat = permutedims(reshape(lps, length(ys), length(ps)))./scale_vals
#replace -Inf with NaN
lp_mat[lp_mat .== -Inf] .= NaN
ll_raw = permutedims(reshape(lls, length(ys), length(ps)))
ll_mat = ll_raw./scale_vals
ll_mat[ll_mat .== -Inf] .= NaN

# log marginals of the likelihood (uniform grid), from the unscaled values
marginal_p = [logsumexp(ll_raw[i, :]) for i in axes(ll_raw, 1)]
marginal_w = [logsumexp(ll_raw[:, j]) for j in axes(ll_raw, 2)]

priors = [[Uniform(1.5, 12.5), Uniform(0.0, 1.0)],
          [Normal(4.0, 0.1), Uniform(0.0, 1.0)],
          [Normal(4.0, 0.01), Uniform(0.0, 1.0)]]

lp_test_mats = []
if test_prior
    for prior in priors
        prior_vals = get_prior(prior, p_grid)
        pr_mat_test = permutedims(reshape(prior_vals, length(ys), length(ps)))
        lp_test_mat = pr_mat_test./scale_vals .+ ll_mat
        push!(lp_test_mats, lp_test_mat)
    end
end

max_lps = [findmax(lpt) for lpt in lp_test_mats]

pr_paper = vec(get_prior(paper_prior, p_grid))
println("ps range: ", extrema(ps), "   ws range: ", extrema(ws))
println("finite lls:        ", count(isfinite, lls), " / ", length(lls))
println("NaN lls:           ", count(isnan, lls))
println("finite paper prior: ", count(isfinite, pr_paper), " / ", length(pr_paper))

common_cr = test_prior ? common_colorrange(lp_mat, ll_mat, lp_test_mats...) : common_colorrange(lp_mat, ll_mat)
levels = range(common_cr[1], common_cr[2], length=50)

println("Plotting log-posterior")
f = Figure()
ax = Axis(f[1, 1]; title=latexstring("\\log\\pi_L(H|b)+\\log\\pi_\\mathrm{Prior}(b)"), xlabel=xlabel, ylabel=ylabel, limits=(xlims, ylims), xticks=1.5:1.:12.5, yticks=yticks)
cont = contourf!(ax,ps, ys, lp_mat; nan_color=:white, levels=levels)
Colorbar(f[1, 2], cont)
Label(f[1, 2, Top()], halign=:left, text=L"\times10^3")

println("Plotting log-likelihood")
fll = Figure()
axll = Axis(fll[1, 1]; title=latexstring("\\log\\pi_L(H|b)"), xlabel=xlabel, ylabel=ylabel, limits=(xlims, ylims),  xticks=1.5:1.:12.5, yticks=yticks)
contll = contourf!(axll,ps, ys, ll_mat; nan_color=:white, levels=levels)
Colorbar(fll[1, 2], contll)
Label(fll[1, 2, Top()], halign=:left, text=L"\times10^3")

# Ploting the marginal distributions
f_marginal_p = Figure()
ax_marginal_p = Axis(f_marginal_p[1, 1]; xlabel=xlabel, ylabel=L"\log\pi_L(H|b_p)", limits=(xlims, (minimum(marginal_p), maximum(marginal_p))), xticks=1.5:1.:12.5)
lines!(ax_marginal_p, ps, marginal_p)

f_marginal_w = Figure()
ax_marginal_w = Axis(f_marginal_w[1, 1]; xlabel=ylabel, ylabel=L"\log\pi_L(H|b_w)", limits=(ylims, (minimum(marginal_w), maximum(marginal_w))), xticks=yticks)
lines!(ax_marginal_w, ys, marginal_w)


test_plots = []
if test_prior
    for lp_test in lp_test_mats
        println("Plotting test log-posterior with prior")
        fpr = Figure()
        axpr = Axis(fpr[1, 1]; title=latexstring("\\log\\pi_L(H|b)+\\log\\pi_\\mathrm{Prior}(b)"), xlabel=xlabel, ylabel=ylabel, limits=(xlims, ylims),xticks=1.5:1.:12.5, yticks=yticks)
        contpr = contourf!(axpr,ps, ys, lp_test; nan_color=:white, levels=levels, extendlow=:auto)
        Colorbar(fpr[1, 2], contpr)
        Label(fpr[1, 2, Top()], halign=:left, text=L"\times10^3")
        push!(test_plots, [fpr])
    end
end
cd(lp_experiment)

save("log_posterior.png", f)
save("log_posterior.pdf", f; pt_per_unit)

save("log_likelihood.png", fll)
save("log_likelihood.pdf", fll; pt_per_unit)

save("marginal_b_p.png", f_marginal_p)
save("marginal_b_p.pdf", f_marginal_p; pt_per_unit)

save("marginal_b_w.png", f_marginal_w)
save("marginal_b_w.pdf", f_marginal_w; pt_per_unit)

if test_prior
    for (i, fpr) in enumerate(test_plots)
        save("log_prior_$(priors[i])_plus_likelihood.png", fpr[1])
        save("log_prior_$(priors[i])_plus_likelihood.pdf", fpr[1]; pt_per_unit)
    end
end

cd(cwd)
if length(ARGS) == 2
    line_colors = [
                    RGBf(0.894, 0.102, 0.110),  # red        #e41a1c
                    RGBf(1.0,   0.498, 0.0),    # orange     #ff7f00 (your current orange already works)
                    RGBf(1.0,   1.0,   1.0),    # white      (weak on the yellow region at small b_n)
                    RGBf(0.969, 0.506, 0.749),  # pink       #f781bf
                    RGBf(0.647, 0.059, 0.082),  # dark red   #a50f15
                    RGBf(1.0,   0.0,   1.0),    # magenta    #ff00ff
                    RGBf(0.0,   0.0,   0.0),    # black      (weak on the dark-purple region)
                    RGBf(0.992, 0.749, 0.435),  # peach      #fdbf6f
                    RGBf(0.549, 0.318, 0.039),  # brown      #8c510a
                    RGBf(0.6,   0.6,   0.6),    # grey
                ]

    chain_experiment = ARGS[2]
    files = readdir(chain_experiment)
    chains = filter(x -> occursin(r"chain_[0-9]+.jls", x), files)
    n_chains = length(chains)
    samples = [deserialize(joinpath(chain_experiment, file)) for file in chains]
    thin = 10

    config = load_config(joinpath(chain_experiment, "experiment_config.toml"))
    prior_settings = config.mcmc_params.prior

    prior_dist = Vector{Distribution}()
    for (i, prior_type) in enumerate(prior_settings.type)
        prior_param = [prior_settings.loc[i], prior_settings.scale[i]]
        if prior_type == "normal"
            push!(prior_dist, Normal(prior_param...))
        elseif prior_type == "uniform"
            push!(prior_dist, Uniform(prior_param...))
        else
            error("Unsupported prior type: $prior_type")
        end
    end

    plot_id = findfirst(x->x == prior_dist, priors)
    f_chn = test_plots[plot_id][1]
    println("Plot the MCMC samples")
    for (i,chain) in enumerate(samples)
        μ = chain[1:thin:end, 1]
        σ = chain[1:thin:end, 2]
        scatter!(f_chn.content[1], μ[1], σ[1], color=line_colors[i], markersize=5)
        lines!(f_chn.content[1], μ, σ, color=line_colors[i], linewidth=1)
    end

    println("Plotting max posterior")
    _, idmax = max_lps[plot_id]
    println("Max Posterior: ", idmax)
    max_p = [ps[idmax[1]], ys[idmax[2]]]
    println("Max Posterior: ", max_p)
    scatter!(f_chn.content[1], 4.0, sqrt(0.05), color=:red, markersize=8, marker=:star5)
    chain_elem = [LineElement(color=line_colors[i], linestyle=nothing,
        linepoints=Point2f[(0, i/(n_chains+1)), (1, i/(n_chains+1))]) for i in 1:n_chains]
    true_elem = MarkerElement(color=:red, marker=:star5, markersize=8)
    axislegend(f_chn.content[1], [chain_elem, true_elem], ["Chains", "Target"])

    cd(chain_experiment)

    save("log_posterior_with_chains.png", f_chn)
    save("log_posterior_with_chains.pdf", f_chn; pt_per_unit)
end