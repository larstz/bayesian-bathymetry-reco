using Pkg
Pkg.activate(".")
Pkg.instantiate()

using Dates
using TOML
using Serialization
using Plots
using LaTeXStrings

using Distributions
using PDMats
using LinearAlgebra
using BathymetryReco
using ProgressMeter

using StatsBase
using LsqFit
using FFTW
using Random

include("my_theme.jl")
theme(:custom)

rms(x) = sqrt(mean(abs2,x))

Random.seed!(1910)

ENV["GKSwstype"]="nul"

###############################################################################
# Load the configuration                                                      #
###############################################################################

println("#############################\nRead in config file" )
if isempty(ARGS)
    config_file = abspath("./paper_configs/discretized/mean_heat_config.toml")
else
    config_file = abspath(ARGS[1])
end

toml_config = TOML.parsefile(config_file) # load toml to modify later
config = load_config(toml_config)
sim_config = config.sim_params
mcmc_config = config.mcmc_params
obs_config = config.obs_settings

# calibration runs (flat bed)
calib_dir  = "data/experiment_data/without_bathymetry"
calib_runs = 1:20
calib_file(k) = joinpath(calib_dir, "Heat$(k).txt")

# envelope and wave-part settings
T_wave  = 1 / 0.35                                    # flap period [s]
w_env   = 2 * round(Int, T_wave / sim_config.timestep / 2) + 1   # one period, odd
s_quiet = 1e-4                                        # envelope < 0.1 mm: no wave yet

out_dir = "data/results/likelihood"
mkpath(out_dir)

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


###############################################################################
# Setup the forward model, likelihood, prior and proposal for MCMC sampling   #
###############################################################################
xs = collect(range(sim_config.xbounds[1], sim_config.xbounds[2], length=mcmc_config.dim))

# define forward model
solver = swe_solver(sim_config)
forward_model_uncorrelated(params) = simulation(params, solver, obs_data, correlated=false)
forward_model_correlated(params) = simulation(params, solver, obs_data, correlated=true)

# Defining likelihood distribution
# bathymetry-agnostic error model: residual w.r.t. flat reference bathymetry (no bathymetry knowledge)
flat_signal = forward_model_uncorrelated(zeros(mcmc_config.dim))
true_signal = forward_model_uncorrelated(exp_bathymetry(xs))
residual    = obs_data.H .- flat_signal
residual_true = obs_data.H .- true_signal
timesteps   = length(obs_data.t)
dt          = obs_data.t[2] - obs_data.t[1]

println("Residual error agnostic (RMS): 2 $(rms(residual[:,1])), 3 $(rms(residual[:,2])), 4 $(rms(residual[:,3]))")
println("Residual error truth (RMS): 2 $(rms(residual_true[:,1])), 3 $(rms(residual_true[:,2])), 4 $(rms(residual_true[:,3]))")
C_spatial   = cov(residual)                                   # variance per sensor + covariance between sensors
likelihood_σ = sqrt.(diag(C_spatial))
println("likelihood std per sensor (agnostic): $(likelihood_σ)")

# temporal correlation: damped oscillation, fitted jointly to all sensors up to ~one wave period
maxlag = min(300, timesteps ÷ 3)
lags   = collect(0:maxlag) .* dt
acf    = autocor(residual, 0:maxlag)                          # (maxlag+1) × sensors

Sf  = abs.(fft(residual, 1)) .^ 2                             # initial guess: dominant frequency
idx = 2:div(timesteps, 2)
fr  = fftfreq(timesteps, 1 / dt)[idx][[argmax(Sf[idx, i]) for i in axes(Sf, 2)]]
p0  = [1.0, mean(fr)]

damped_oscillation(τ, p) = exp.(-abs.(τ) ./ p[1]) .* cos.(2π * p[2] .* τ)
p_fit = curve_fit(damped_oscillation, repeat(lags, size(acf, 2)), vec(acf), p0).param
println("temporal kernel: ℓ = $(p_fit[1]) s, f = $(p_fit[2]) Hz")

C_temporal = damped_oscillation(obs_data.t .- obs_data.t', p_fit)
C_total    = Symmetric(kron(C_spatial, C_temporal))
likelihood_dist = MvNormal(zeros(length(residual)), PDMat(Matrix(C_total)))

###############################################################################
# Plots for the paper: residuals and (fitted) autocorrelation, side by side   #
###############################################################################

half_size = (0.7 * textwidth, 0.8 * 0.7 * textwidth)       # two panels next to each other in the text width
sensor_labels = ["Sensor $(s)" for s in obs_config.sensor_id]

# save as pdf and crop to the content (pdfcrop from TeX Live) to remove the whitespace GR adds
function savefig_cropped(p, file)
    savefig(p, file)
    if Sys.which("pdfcrop") === nothing
        @warn "pdfcrop not found, $(file) is not cropped"
        return
    end
    tmp = file * ".tmp.pdf"
    run(pipeline(`pdfcrop --margins 1 $(file) $(tmp)`, stdout=devnull))
    mv(tmp, file; force=true)
end

# residuals r_i(t) = H_obs,i(t) - F_i(0)
residual_plot = plot(obs_data.t, 1e3 .* residual; label=permutedims(sensor_labels),
    xlabel=L"t \ [\mathrm{s}]", ylabel=L"R_i(t) \ [\mathrm{mm}]", size=half_size, legend=false)

# empirical ACF per sensor and the jointly fitted damped oscillation
acf_plot = plot(lags, acf; label=permutedims(sensor_labels),
    xlabel=L"\tau \ [\mathrm{s}]", ylabel=L"\rho(\tau)", size=half_size, legend=false, ylims=(-1, 1))
plot!(acf_plot, lags, damped_oscillation(lags, p_fit); label="Fit", color=:black, linestyle=:dash)

savefig_cropped(residual_plot, joinpath(out_dir, "residuals.pdf"))
savefig_cropped(acf_plot, joinpath(out_dir, "residual_acf.pdf"))

###############################################################################
# Cross-correlation between sensors (reviewer: cross-sensor correlation)      #
#   empirical: crosscor(r_i, r_j) at lag τ (StatsBase: cor(r_i(t+τ), r_j(t))) #
#   separable model: ρ_ij(τ) = R_ij * C_t(τ), R = corr. matrix of C_spatial   #
###############################################################################

n_sensors = size(residual, 2)
R_spatial = cov2cor(C_spatial, sqrt.(diag(C_spatial)))
xc_lags   = collect(-maxlag:maxlag)
xc_τ      = xc_lags .* dt
sensor_pairs = [(i, j) for i in 1:n_sensors for j in i+1:n_sensors]

xc_plot = plot(; xlabel=L"\tau \ [\mathrm{s}]", ylabel=L"\rho_{ij}(\tau)", size=half_size,
    legend=false, ylims=(-1, 1))
for (k, (i, j)) in enumerate(sensor_pairs)
    xc = crosscor(residual[:, i], residual[:, j], xc_lags)
    si, sj = obs_config.sensor_id[i], obs_config.sensor_id[j]
    plot!(xc_plot, xc_τ, xc; label="Sensor $(si)-$(sj)", color=k)
    plot!(xc_plot, xc_τ, R_spatial[i, j] .* damped_oscillation(xc_τ, p_fit); label=nothing,
        color=k, linestyle=:dash)
    println("cross-correlation sensors $(si)-$(sj): lag-0 = $(round(R_spatial[i, j], digits=3)), " *
        "max |ρ| = $(round(maximum(abs, xc), digits=3)) at τ = $(xc_τ[argmax(abs.(xc))]) s")
end
savefig_cropped(xc_plot, joinpath(out_dir, "residual_crosscor.pdf"))


###############################################################################
# Separate legends (as in create_legend.jl), placed under the panels in LaTeX #
#   black dashed lines are explained in the captions:                         #
#   fit (residual_acf)                                                        #
###############################################################################

legend_style = (legend=:bottom, framestyle=:none, grid=false, showaxis=false,
    size=(textwidth, 60), legend_background_color=:white, legend_foreground_color=:black)

# sensors: residuals, residual_acf, whitened_acf, whitened_qq
leg_sensors = plot(; legendcolumns=n_sensors +1, legend_style...)
for i in 1:n_sensors
    plot!(leg_sensors, [NaN, NaN], [NaN, NaN]; label=sensor_labels[i], color=i)
end
plot!(leg_sensors, [NaN, NaN], [NaN, NaN]; label="Fit", color=:black, linestyle=:dash)
savefig_cropped(leg_sensors, joinpath(out_dir, "legend_sensors.pdf"))

# sensor pairs: residual_crosscor
leg_pairs = plot(; legendcolumns=length(sensor_pairs) + 1, legend_style...)
for (k, (i, j)) in enumerate(sensor_pairs)
    plot!(leg_pairs, [NaN, NaN], [NaN, NaN]; label="Sensor $(sensor_labels[i])-$(sensor_labels[j])",
        color=k)
end
plot!(leg_pairs, [NaN, NaN], [NaN, NaN]; label="Separable model", color=:gray, linestyle=:dash)
savefig_cropped(leg_pairs, joinpath(out_dir, "legend_sensor_pairs.pdf"))
