using Pkg
Pkg.activate(".")
using Serialization
using Plots
using StatsPlots
using Statistics
using LaTeXStrings
using Distributions
using LinearAlgebra
using PDMats
using Random
using TOML
using BathymetryReco


include("my_theme.jl")
theme(:custom)

println("#############################\nRead in chain" )

exp_dir = ARGS[1]                 # not `exp`: a global `exp` shadows Base.exp in Main

chain_files = String[]
for (dir, _, files) in walkdir(exp_dir)
    if rstrip(splitdir(dir)[1], '/') == rstrip(exp_dir, '/')
        append!(chain_files, joinpath.(dir, filter(x -> occursin(r"chain_1\.jls", x), files)))
    end
end

cfgs  = [TOML.parsefile(joinpath(dirname(c), "experiment_config.toml")) for c in chain_files]
toml_config = cfgs[1]  # all chains of a run share the same config

h0 = 0.3                          # still-water level added in load_observation

# noise model of the likelihood the chain was run with
function likelihood_covariance(toml_config, t)
    if haskey(toml_config, "likelihood")           # mcmc_reconstruction_serial_correlated_ll.jl
        lk = toml_config["likelihood"]
        C_spatial = Float64.(reduce(vcat, permutedims.(lk["spatial_cov"])))
        damped_oscillation(τ) = exp(-abs(τ) / lk["ell"]) * cos(2π * lk["f"] * τ)
        return PDMat(Matrix(Symmetric(kron(C_spatial, damped_oscillation.(t .- t')))))
    else                                           # mcmc_reconstruction_serial.jl (independent errors)
        σ = Float64.(toml_config["sampler"]["likelihood_sigma"])
        return PDiagMat(repeat(σ .^ 2, inner=length(t)))
    end
end

rng = MersenneTwister(1910)
ppc_files = filter(f -> occursin(r"^sensor_simulations_.*\.jls$", f), readdir(exp_dir))
summary_lines = String[]

for file in ppc_files
    name = replace(file, "sensor_simulations_" => "", ".jls" => "")
    d = deserialize(joinpath(exp_dir, file))
    obs_t, obs_H = d.t, d.H
    sensor_simulations = d.sensor_simulations        # n × T × S: posterior draws of F(b)
    n, T, S = size(sensor_simulations)

    # posterior predictive draws y_rep = F(b_s) + η_s, η_s ~ N(0, Σ)
    Σ = likelihood_covariance(toml_config, obs_t)
    η = reshape(permutedims(rand(rng, MvNormal(zeros(T * S), Σ), n)), n, T, S)
    y_rep = sensor_simulations .+ η

    q(A, p) = dropdims(mapslices(x -> quantile(x, p), A, dims=1), dims=1)
    mean_pred = dropdims(mean(sensor_simulations, dims=1), dims=1)
    F_low, F_high = q(sensor_simulations, 0.025), q(sensor_simulations, 0.975)   # credible band of F(b)
    y_low, y_high = q(y_rep, 0.025), q(y_rep, 0.975)                             # 95% posterior predictive band

    r = obs_H .- mean_pred
    σ_i = sqrt.(diag(Matrix(Σ)))[1:T:end]                       # likelihood σ per sensor
    println("rms(r)/σ per sensor = ", round.(sqrt.(vec(mean(r .^ 2, dims=1))) ./ σ_i, digits=3))

    # calibration: share of measurements inside the pointwise 95% bands (target ≈ 0.95 for the predictive band)
    cover_F = vec(mean(F_low .<= obs_H .<= F_high, dims=1))
    cover_y = vec(mean(y_low .<= obs_H .<= y_high, dims=1))

    # joint check: whitened discrepancy D(H, b) = r'Σ⁻¹r, r = H - F(b). If the error model holds, D(y_rep, b) ~ χ²_{TS},
    # posterior predictive p-value p = P(D(y_rep, b) ≥ D(H, b) | data)
    D_obs = [invquad(Σ, vec(obs_H .- sensor_simulations[i, :, :])) for i in 1:n]
    p_value = mean(ccdf.(Chisq(T * S), D_obs))
    D_ratio = mean(D_obs) / (T * S)                     # ≈ 1 if Σ has the right size

    lk = toml_config["likelihood"]
    C_spatial = Float64.(reduce(vcat, permutedims.(lk["spatial_cov"])))
    C_t = [exp(-abs(τ) / lk["ell"]) * cos(2π * lk["f"] * τ) for τ in obs_t .- obs_t']
    Σ_diag = PDiagMat(repeat(diag(C_spatial), inner=T))
    Σ_temp = PDMat(Matrix(Symmetric(kron(Diagonal(diag(C_spatial)), C_t))))
    ratio(Σx) = mean(invquad(Σx, vec(obs_H .- sensor_simulations[i, :, :])) for i in 1:n) / (T * S)
    println("$(name) D/d: diagonal = ", round(ratio(Σ_diag), digits=3),
            ", temporal only = ", round(ratio(Σ_temp), digits=3),
            ", full = ", round(D_ratio, digits=3))

    # relative L2 error of the wave signal (still-water level removed); posterior mean and 95% interval over draws
    rel_l2_sim_error = dropdims(sqrt.(sum((sensor_simulations .- reshape(obs_H, 1, T, S)).^2, dims=2)) ./
                                sqrt.(sum((reshape(obs_H, 1, T, S) .- h0).^2, dims=2)), dims=2)
    mean_rel_l2_sim_error = round.(vec(mean(rel_l2_sim_error, dims=1)) .* 100, digits=2)
    ci_rel_l2_sim_error = [round.(quantile(rel_l2_sim_error[:, i], [0.025, 0.975]) .* 100, digits=2) for i in 1:S]

    push!(summary_lines, "$(name): coverage F(b) = $(round.(cover_F, digits=3)), coverage y_rep = $(round.(cover_y, digits=3)), " *
                         "D/d = $(round(D_ratio, digits=2)), p = $(round(p_value, digits=3)), " *
                         "rel. L2 [%] = $(mean_rel_l2_sim_error) $(ci_rel_l2_sim_error), bc = $(d.bc_file)")
    println(summary_lines[end])

    for (framed, t_frame_id) in ((false, trues(T)), (true, obs_t .>= 2.5))
        for i in 1:S
            error_string = latexstring("\\varepsilon = $(mean_rel_l2_sim_error[i])\\%,\\ \\mathrm{cov} = $(round(100 * cover_y[i], digits=1))\\%")
            legend = i == 1 && !framed
            tt = obs_t[t_frame_id]

            ppc_plot = plot(; title="Sensor $(i+1), "*error_string, xlabel= L"t\, [\mathrm{s}]", ylabel= L"H\, [\mathrm{m}]")
            plot!(ppc_plot, tt, mean_pred[t_frame_id, i]; ribbon=(mean_pred[t_frame_id, i] .- y_low[t_frame_id, i], y_high[t_frame_id, i] .- mean_pred[t_frame_id, i]),
                  fillalpha=0.25, linealpha=0, label="95% posterior predictive", size=(textwidth, plot_height), ylims=(0.294, 0.31))
            plot!(ppc_plot, tt, mean_pred[t_frame_id, i]; ribbon=(mean_pred[t_frame_id, i] .- F_low[t_frame_id, i], F_high[t_frame_id, i] .- mean_pred[t_frame_id, i]),
                  label="mean F(b) ± 95% CI", linestyle=:dot, linewidth=2)
            plot!(ppc_plot, tt, obs_H[t_frame_id, i]; label="measurement ($(name))", linestyle=:dash)
            plot!(legend=legend)
            if framed && i < S
                plot!(xformatter=:none, xlabel="")
            end
            tag = framed ? "_framed" : ""
            savefig(ppc_plot, joinpath(exp_dir, "plots/ppc_$(name)_sensor_$(i+1)$(tag).png"))
            savefig(ppc_plot, joinpath(exp_dir, "plots/ppc_$(name)_sensor_$(i+1)$(tag).pdf"))
        end
    end
end

open(joinpath(exp_dir, "ppc_summary.txt"), "w") do io
    foreach(l -> println(io, l), summary_lines)
end