using Pkg
Pkg.activate(".")

using BathymetryReco
using DataFrames
using Statistics
using Serialization
using CSV
using TOML
using MCMCChains
using Plots
using DataInterpolations
using LaTeXStrings

include("my_theme.jl")
theme(:custom)

using Plots.PlotMeasures
default(left_margin=5mm, bottom_margin=8mm, right_margin=3mm, top_margin=2mm)

# usage: julia evaluate_sensitivity.jl <sensitivity_root> [baseline_subdir] [burn_in]
#
# <sensitivity_root>/<config>/<run dir per seed>/chain_1.jls   (one subdirectory per prior setting)
# (a config dir that holds chain_1.jls directly, i.e. a single chain, also works)
#
# Same metric and mode definitions as evaluate_metrics.jl (sections A and D), evaluated for every
# prior setting. No ACF/trace plots and no discretization test: only the scalar diagnostics needed
# to judge whether differences between settings exceed the Monte Carlo error.
#
# Output (in <sensitivity_root>/sensitivity_summary):
#   sensitivity_metrics_long.csv  config × scope (overall/downstream/upstream) × estimator (mean/median) × metric,
#                                 value of the pooled reconstruction, between-chain se, [Δ to baseline ± se]
#   sensitivity_summary.csv       one row per config: varied parameters, mode weight, peak-position shares,
#                                 R̂/ESS, headline metrics (mean reconstruction) per scope
#   sensitivity_ranges.csv        per scope/estimator/metric: spread across configs vs. largest between-chain se
#   sensitivity_chains.csv        per chain: mode weight, share at true peak node, switches across first sensor
root       = ARGS[1]
baseline   = length(ARGS) >= 2 ? ARGS[2] : nothing
burn_in    = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 20_000
X_SPLIT    = 8.0
MIN_DRAWS  = 100       # a chain enters a (mode-conditional) estimate only with ≥ MIN_DRAWS draws in that mode
make_plots = true
out        = joinpath(root, "sensitivity_summary")
mkpath(out)

function cfgget(cf, keys...; default=nothing)
    v = cf
    for k in keys
        (v isa AbstractDict && haskey(v, k)) || return default
        v = v[k]
    end
    return v
end

# chain_1.jls in the config dir itself or one level below (one run dir per seed)
function find_chains(dir)
    fs = String[]
    for (dd, _, files) in walkdir(dir)
        depth = dd == dir ? 0 : length(splitpath(relpath(dd, dir)))
        depth <= 1 && append!(fs, joinpath.(dd, filter(x -> occursin(r"chain_1\.jls", x), files)))
    end
    return fs
end

flatten(dct, prefix="") = reduce(merge, [v isa AbstractDict ? flatten(v, prefix * k * ".") :
                                         Dict(prefix * k => v)
                                         for (k, v) in dct]; init=Dict{String,Any}())

sem(v) = length(v) > 1 ? std(v) / sqrt(length(v)) : NaN

metric_names = ["1-NRMSE", "2-rL2", "3-rLinf", "4-peak", "5-max", "6-max_loc", "7-b at true peak node",
                "8-NRMSE x<$(X_SPLIT)", "9-NRMSE x>=$(X_SPLIT)"]
n_met = length(metric_names)

###############################################################################
# One prior setting                                                           #
###############################################################################
function evaluate_config(dir)
    chains = find_chains(dir)
    cfgs   = [TOML.parsefile(joinpath(dirname(c), "experiment_config.toml")) for c in chains]
    seeds  = [cfgget(cf, "sampler", "seed"; default=i) for (i, cf) in enumerate(cfgs)]
    p      = sortperm(seeds)
    chains, cfgs, seeds = chains[p], cfgs[p], seeds[p]
    cfg    = cfgs[1]

    # within one setting, all runs must share code version and setup
    for (sec, key) in (("run_info", "git_commit"), ("sampler", "prior"), ("sampler", "proposal"),
                       ("sampler", "stepsize"), ("observation", "path"))
        vals = unique([cfgget(cf, sec, key; default=missing) for cf in cfgs])
        length(vals) > 1 && @warn "$(basename(dir)): runs differ in $sec.$key" vals
    end
    any(cf -> cfgget(cf, "run_info", "uncommitted_changes"; default=false) == true, cfgs) &&
        @warn "$(basename(dir)): runs were made with uncommitted changes"

    d       = cfgget(cfg, "sampler", "nx"; default=64)
    samples = deserialize.(chains)
    lens    = [size(s, 1) for s in samples]
    L       = minimum(lens)
    all(lens .== L) || @warn "$(basename(dir)): chains have different lengths $(lens); truncating to $L"
    L > burn_in + 10 || error("$(basename(dir)): burn-in ($burn_in) leaves no samples (chain length $L)")
    post    = [s[burn_in+1:L, :] for s in samples]
    samples = nothing
    m, N    = length(post), L - burn_in

    acc = [mean(vec(any(view(s, 2:N, 1:d) .!= view(s, 1:N-1, 1:d), dims=2))) for s in post]
    println("  acceptance (post burn-in) per chain: ", join(round.(acc; digits=3), "  "),
            "   mean = ", round(mean(acc); digits=3))

    xs        = collect(LinRange(Float64.(cfgget(cfg, "simulation", "xbounds"; default=[1.5, 15.0]))..., d))
    sid       = cfgget(cfg, "observation", "sensor_id")
    sensors   = sid !== nothing ? [3.5, 5.5, 7.5][Int.(sid) .- 1] :
                Float64.(cfgget(cfg, "simulation", "sensor_position"; default=[3.5, 5.5, 7.5]))
    s_first   = minimum(sensors)
    exact_b   = exp_bathymetry(xs)
    peak_node = argmax(exact_b)
    b_range   = maximum(exact_b) - minimum(exact_b)
    inner     = (xs .> xs[1]) .& (xs .< X_SPLIT)
    outer     = (xs .>= X_SPLIT) .& (xs .< xs[end])
    pchip(v)  = PCHIPInterpolation(v, xs; extrapolation=ExtrapolationType.Constant)

    function metrics(b)                                       # identical to evaluate_metrics.jl
        e = b .- exact_b
        return [sqrt(mean(abs2, e)) / b_range * 100,
                sqrt(sum(abs2, e)) / sqrt(sum(abs2, exact_b)) * 100,
                maximum(abs, e) / maximum(exact_b) * 100,
                pchip(b)(4.0),
                maximum(b),
                xs[argmax(b)],
                b[peak_node],
                sqrt(mean(abs2, e[inner])) / b_range * 100,
                sqrt(mean(abs2, e[outer])) / b_range * 100]
    end
    truth_vals = [0.0, 0.0, 0.0, pchip(exact_b)(4.0), maximum(exact_b), xs[peak_node], exact_b[peak_node], 0.0, 0.0]

    # modes: side of the first sensor on which the maximum of each draw lies (as in section D)
    XP        = [xs[argmax(view(post[c], i, 1:d))] for i in 1:N, c in 1:m]
    side_down = XP .>= s_first

    # (A)+(D): metrics of pooled mean/median reconstruction, overall and per mode;
    #          se from the spread of the per-chain reconstructions (chains with ≥ MIN_DRAWS draws in the mode)
    long = DataFrame(scope=String[], estimator=String[], metric=String[], value=Float64[], se=Float64[],
                     chains_used=Int[], truth=Float64[])
    for (scope, mask) in ("overall" => trues(N, m), "downstream" => side_down, "upstream" => .!side_down)
        S = reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m])
        size(S, 1) >= MIN_DRAWS || continue
        use = [c for c in 1:m if count(view(mask, :, c)) >= MIN_DRAWS]
        for (est, f) in ("mean" => mean, "median" => median)
            pooled = metrics(vec(f(S, dims=1)))
            se = if length(use) > 1
                V = reduce(hcat, [metrics(vec(f(post[c][mask[:, c], 1:d], dims=1))) for c in use])
                vec(std(V, dims=2)) ./ sqrt(length(use))
            else
                fill(NaN, n_met)
            end
            for j in 1:n_met
                push!(long, (scope, est, metric_names[j], pooled[j], se[j], length(use), truth_vals[j]))
            end
        end
    end

    # mode decision / peak position (the focus of the sensitivity analysis)
    w        = vec(mean(side_down, dims=1))
    at_pk    = vec(mean(XP .== xs[peak_node], dims=1))
    near     = vec(mean(abs.(XP .- xs[peak_node]) .<= 1.01 * (xs[2] - xs[1]), dims=1))
    switches = [count(side_down[2:end, c] .!= side_down[1:end-1, c]) for c in 1:m]
    chain_df = DataFrame(chain=1:m, seed=seeds, w_down=w, p_max_at_true=at_pk, p_max_near_true=near,
                         switches=switches, acc_rate=acc)

    # scalar convergence diagnostics (same settings as section B of evaluate_metrics.jl)
    thin = max(1, min(50, fld(N, 400)))
    function diagnostics(F)
        r   = rhat(Chains(reshape(F, N, 1, m)); kind=:rank)[:, :rhat][1]
        cht = Chains(reshape(F[1:thin:end, :], :, 1, m))
        n   = size(cht, 1)
        eb  = ess(cht; kind=:bulk, maxlag=n)[:, :ess][1]
        return r, eb, m * N / eb
    end
    nrmse_draws = reduce(hcat, [vec(sqrt.(mean(abs2, s[:, 1:d] .- exact_b', dims=2))) ./ b_range .* 100 for s in post])
    quantities  = ("logpost" => reduce(hcat, [s[:, d+1] for s in post]),
                   "loglik"  => reduce(hcat, [s[:, d+2] for s in post]),
                   "nrmse"   => nrmse_draws,
                   "bpeak"   => reduce(hcat, [s[:, peak_node] for s in post]))
    diag = Pair{Symbol,Any}[]
    for (name, F) in quantities
        r, eb, tau = diagnostics(F)
        append!(diag, [Symbol("rhat_$name") => r, Symbol("ess_bulk_$name") => eb, Symbol("tau_$name") => tau])
    end
    up_reg   = (xs .> xs[1]) .& (xs .< s_first)
    down_reg = (xs .>= s_first) .& (xs .< xs[end])
    secmax(mask, reg) = (S = reduce(vcat, [post[c][mask[:, c], 1:d] for c in 1:m]);
                        size(S, 1) == 0 ? NaN : 1000 * mean(maximum(S[:, reg], dims=2)))

    summary = (; :n_chains => m, :seeds => join(seeds, " "), :n_draws_per_chain => N,
               :w_down => mean(w), :w_down_se => sem(w), :w_down_chain_min => minimum(w), :w_down_chain_max => maximum(w),
               :chains_visiting_down => count(w .> 0.01), :chains_visiting_up => count(w .< 0.99),
               :switches_total => sum(switches),
               :acc_rate => mean(acc), :acc_rate_min => minimum(acc), :acc_rate_max => maximum(acc),
               :sec_up_in_down_mm => secmax(side_down, up_reg), :sec_down_in_up_mm => secmax(.!side_down, down_reg),
               :p_max_at_true => mean(at_pk), :p_max_at_true_se => sem(at_pk),
               :p_max_near_true => mean(near), :p_max_near_true_se => sem(near),
               diag...)
    pos_df = DataFrame(x=xs, share=[mean(XP .== x) for x in xs])
    return long, summary, chain_df, flatten(cfg), pos_df
end

###############################################################################
# Loop over prior settings                                                    #
###############################################################################
configs = sort(filter(x -> isdir(joinpath(root, x)) && x != basename(out) &&
                           !isempty(find_chains(joinpath(root, x))), readdir(root)))
isempty(configs) && error("no config subdirectories with chain_1.jls below $root")
dirs = joinpath.(root, configs)

# baseline: either one of the setting subdirectories (by name) or the path of a separate run
# (e.g. the main run with the submitted prior), which is then evaluated as an additional setting
if baseline !== nothing && !(baseline in configs)
    isdir(baseline) || error("baseline '$baseline' is neither among $configs nor a directory")
    isempty(find_chains(baseline)) && error("no chain_1.jls in '$baseline' or one level below")
    bl = "baseline_" * basename(rstrip(baseline, '/'))
    pushfirst!(configs, bl); pushfirst!(dirs, baseline)
    baseline = bl
end
println("Prior settings: ", configs, ", burn-in = $burn_in")

longs, summs, chs, flat, poss = DataFrame[], NamedTuple[], DataFrame[], Dict{String,Any}[], DataFrame[]
for (c, dir) in zip(configs, dirs)
    println("evaluating $c ...")
    l, s, ch, f, pd = evaluate_config(dir)
    l.config = fill(c, nrow(l)); ch.config = fill(c, nrow(ch)); pd.config = fill(c, nrow(pd))
    push!(longs, l); push!(summs, s); push!(chs, ch); push!(flat, f); push!(poss, pd)
    GC.gc()
end

long_df  = select(vcat(longs...), :config, :)
summ_df  = DataFrame(summs); insertcols!(summ_df, 1, :config => configs)
chain_df = select(vcat(chs...), :config, :)
pos_df = vcat(poss...)


# config entries that differ between settings (seeds, commits, paths etc. excluded) → parameter columns
approx_same(a, b) = a isa Number && b isa Number ? isapprox(a, b; rtol=1e-6) :
                    a isa AbstractVector && b isa AbstractVector ?
                        length(a) == length(b) && all(approx_same.(a, b)) : isequal(a, b)
ignore = r"seed|git|commit|uncommitted|run_info|path|dir|file|time|date|host|output|title|init"i
allk   = union(keys.(flat)...)
varied = sort([k for k in allk if !occursin(ignore, k) &&
               any(f -> !approx_same(get(f, k, missing), get(flat[1], k, missing)), flat)])
println("parameters varied between settings: ", varied)
isempty(varied) && @warn "no config entry differs between the settings: check the directory layout"
for (j, k) in enumerate(varied)
    vals = [(v = get(f, k, missing); v isa AbstractVector ? string(v) : v) for f in flat]
    insertcols!(summ_df, 1 + j, k => vals)
    long_df[!, k] = vals[indexin(long_df.config, configs)]
end
select!(long_df, :config, varied..., :)

# differences to the baseline (submitted prior); se assumes independent runs per setting
if baseline !== nothing
    baseline in configs || error("baseline '$baseline' is not among $configs")
    b = select(filter(:config => ==(baseline), long_df), :scope, :estimator, :metric,
               :value => :value_baseline, :se => :se_baseline)
    long_df = leftjoin(long_df, b, on=[:scope, :estimator, :metric])
    long_df.delta    = long_df.value .- long_df.value_baseline
    long_df.delta_se = sqrt.(long_df.se .^ 2 .+ long_df.se_baseline .^ 2)
    select!(long_df, Not([:value_baseline, :se_baseline]))
    sort!(long_df, [:config, :scope, :estimator, :metric])
end

# headline metrics of the mean reconstruction per scope in the summary
headline = ["1-NRMSE", "2-rL2", "7-b at true peak node", "6-max_loc"]
h = filter(r -> r.estimator == "mean" && r.metric in headline, long_df)
h.col = h.scope .* " " .* h.metric
summ_df = leftjoin(summ_df, unstack(h, :config, :col, :value), on=:config)
h.col = h.col .* " se"
summ_df = leftjoin(summ_df, unstack(h, :config, :col, :se), on=:config)
sort!(summ_df, :config)

# spread across settings, compared with the Monte Carlo error of the single settings
maxse(s) = (v = filter(!isnan, s); isempty(v) ? NaN : maximum(v))
ranges_df = combine(groupby(long_df, [:scope, :estimator, :metric]),
    [:value, :config] => ((v, c) -> (min=minimum(v), config_min=c[argmin(v)],
                                     max=maximum(v), config_max=c[argmax(v)],
                                     range=maximum(v) - minimum(v))) => AsTable,
    :se => maxse => :max_se,
    nrow => :n_configs)
ranges_df.range_over_max_se = ranges_df.range ./ ranges_df.max_se
wr  = summ_df.w_down
wse = maxse(summ_df.w_down_se)
push!(ranges_df, ("overall", "-", "weight downstream mode", minimum(wr), summ_df.config[argmin(wr)],
                  maximum(wr), summ_df.config[argmax(wr)], maximum(wr) - minimum(wr),
                  wse, nrow(summ_df), (maximum(wr) - minimum(wr)) / wse))

CSV.write(joinpath(out, "sensitivity_metrics_long.csv"), long_df)
CSV.write(joinpath(out, "sensitivity_summary.csv"), summ_df)
CSV.write(joinpath(out, "sensitivity_ranges.csv"), ranges_df)
CSV.write(joinpath(out, "sensitivity_chains.csv"), chain_df)
CSV.write(joinpath(out, "sensitivity_max_location.csv"), pos_df)

println("\nMode weight and diagnostics per setting:")
display(summ_df[:, [:config; Symbol.(varied); :n_chains; :acc_rate; :acc_rate_min; :acc_rate_max;
                    :w_down; :w_down_se; :chains_visiting_down; :chains_visiting_up; :switches_total;
                    :rhat_logpost; :rhat_nrmse; :ess_bulk_nrmse]])
println("\nSpread across settings (mean reconstruction):")
display(filter(r -> r.estimator in ("mean", "-") && r.metric in [headline; "weight downstream mode"], ranges_df))
any(summ_df.chains_visiting_down .== 1 .|| summ_df.chains_visiting_up .== 1) &&
    @warn "in some setting a mode is visited by only one chain: its weight (and the overall metrics) are not determined"

###############################################################################
# Plots: mode weight and per-mode NRMSE across settings                       #
###############################################################################

order  = [c for c in [filter(x -> startswith(x, "baseline"), configs); "cs0005"; "cs002"; "var0025"; "var01"; "l3"; "l1"] if c in configs]
pretty = Dict("cs0005" => L"\sigma_C = 0.005", "cs002" => L"\sigma_C = 0.02", "var0025" => L"\sigma^2 = 0.0025",
              "var01" => L"\sigma^2 = 0.01", "l1" => L"\ell = 1", "l3" => L"\ell = 3")
lab(c) = startswith(c, "baseline") ? "reference" : get(pretty, c, c)

pm(v, s; d=1) = isnan(s) ? string(round(v; digits=d)) : string(round(v; digits=d), " ± ", round(s; digits=d))
drow(c, met) = only(eachrow(filter(r -> r.config == c && r.scope == "downstream" && r.estimator == "mean" &&
                                        r.metric == met, long_df)))
paper = DataFrame(setting=String[], weight=String[], position_m=String[], height_mm=String[], nrmse=String[], chains=Int[])
for c in order
    s = summ_df[summ_df.config .== c, :][1, :]
    h, n, p = drow(c, "5-max"), drow(c, "1-NRMSE"), drow(c, "6-max_loc")
    push!(paper, (c, pm(s.w_down, s.w_down_se; d=2), string(round(p.value; digits=2)),
                  pm(1000h.value, 1000h.se; d=0), pm(n.value, n.se), n.chains_used))
end
CSV.write(joinpath(out, "sensitivity_table_paper.csv"), paper)

if make_plots
    K   = length(order)
    xt  = (1:K, lab.(order))
    sv(p, f) = (savefig(p, joinpath(out, f * ".png")); savefig(p, joinpath(out, f * ".pdf")))

    scopes  = ("downstream","upstream")                      # e.g. ("overall", "downstream", "upstream"); see note
    offsets = length(scopes) == 1 ? (0.0,) : Tuple(range(-0.15, 0.15; length=length(scopes)))

    for (met, ylab, sc, tline) in (("1-NRMSE", "NRMSE [%]", 1.0, false),
                                   ("5-max", "height of maximum [m]", 1.0, true,),
                                   ("7-b at true peak node", "b at true peak node [m]", 1.0, true))
        rs = [filter(x -> x.scope == s && x.estimator == "mean" && x.metric == met, long_df) for s in scopes]
        yv = reduce(vcat, [sc .* [r.value .- replace(r.se, NaN => 0.0); r.value .+ replace(r.se, NaN => 0.0)] for r in rs])
        tv = sc * unique(long_df.truth[long_df.metric .== met])[1]
        tline && push!(yv, tv)
        lo, hi = extrema(yv); pad = 0.08 * (hi - lo + eps())
        pn = plot(xticks=xt, xrotation=30, ylabel=ylab, ylims=(lo - pad, hi + pad),
                  legend=(length(scopes) > 1 || tline ? :best : false))
        for (o, scope, r) in zip(offsets, scopes, rs)
            r = filter(x -> x.config in order, r)
            k = indexin(r.config, order)
            scatter!(pn, k .+ o, sc .* r.value, yerror=sc .* r.se, label=scope)
        end
        if met != "1-NRMSE"
            plot!(pn, legend=:false)
        end
        tline && hline!(pn, [tv], color=:black, linestyle=:dash, label="truth")
        sv(pn, "sensitivity_" * replace(lowercase(met), r"[^a-z0-9]+" => "_"))
    end
end

if make_plots
    K, s_first = length(order), 3.5                      # first sensor position [m]
    xt = (1:K, lab.(order))
    sv(p, f) = (savefig(p, joinpath(out, f * ".png")); savefig(p, joinpath(out, f * ".pdf")))
    so = summ_df[indexin(order, summ_df.config), :]

    # (a) weight of the downstream class
    pw = plot(xticks=xt, xrotation=30, ylabel="weight, downstream mode", ylims=(-0.05, 1.05),
              legend=:outerright)
    for (k, c) in enumerate(order)
        wc = chain_df.w_down[chain_df.config .== c]
        scatter!(pw, fill(k + 0.15, length(wc)), wc, color=:gray, markersize=4, label=(k == 1 ? "single chains" : ""))
    end
    scatter!(pw, 1:K, so.w_down, yerror=so.w_down_se, markersize=2, color=:black, label="pooled ± se")
    sv(pw, "sensitivity_mode_weight")

    # (b) posterior probability of the position of the maximum
    pp = plot(xlabel=L"\mathrm{position\ of\ maximum} \ [\mathrm{m}]", ylabel="posterior probability",
              xlims=(minimum(pos_df.x), 7.0))
    for c in order
        r = pos_df[pos_df.config .== c, :]
        plot!(pp, r.x, r.share, marker=:circle, markersize=3, label=lab(c), linestyle=(c == "l1" ? :dash : :solid))
    end
    vline!(pp, [long_df.truth[findfirst(==("6-max_loc"), long_df.metric)]], color=:black, linestyle=:dash, label="truth")
    vline!(pp, [s_first], color=:gray, linestyle=:dot, label="first sensor")
    sv(pp, "sensitivity_max_location")

    # (c) downstream class mean: height of the maximum and NRMSE (l = 1 as open symbol), one figure each
    dm = filter(r -> r.scope == "downstream" && r.estimator == "mean", long_df)
    for (met, ylab, sc, tline, fname) in (("5-max", "height of maximum [mm]", 1000.0, true, "sensitivity_downstream_height"),
                                          ("1-NRMSE", "NRMSE [%]", 1.0, false, "sensitivity_downstream_nrmse"))
        r  = dm[dm.metric .== met, :]
        r  = r[indexin(order, r.config), :]
        ok = r.config .!= "l1"
        k  = collect(1:K)
        se = replace(r.se, NaN => 0.0)
        yv = [sc .* (r.value .- se); sc .* (r.value .+ se)]
        tline && push!(yv, sc * r.truth[1])
        lo, hi = extrema(yv); pad = 0.08 * (hi - lo + eps())
        p  = plot(xticks=xt, xrotation=30, ylabel=ylab, legend=false, ylims=(lo - pad, hi + pad))
        scatter!(p, k[ok], sc .* r.value[ok], yerror=sc .* r.se[ok], color=:black)
        scatter!(p, k[.!ok], sc .* r.value[.!ok], yerror=sc .* r.se[.!ok], markercolor=:white, markerstrokecolor=:black)
        tline && hline!(p, [sc * r.truth[1]], color=:black, linestyle=:dash)
        sv(p, fname)
    end
end