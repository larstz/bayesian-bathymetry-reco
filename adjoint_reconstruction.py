###############################################################################
# Bathymetry reconstruction with gradient descent and the continuous adjoint  #
# of Angel et al. (2024), using the forward model of this repository.         #
# The optimisation follows gradient_descent.py of the reference               #
# implementation (github.com/ju310/Waterchannel, v2.0.0, BSD 2-Clause,        #
# Copyright (c) 2024 Judith Angel); see swe_wrapper/adjoint.py for changes.   #
#                                                                             #
#   Usage: python adjoint_reconstruction.py {config.toml}                     #
#                                                                             #
#   Author: Lars Stietz                                                       #
###############################################################################

import os
import sys
import time
import logging
import tomllib
import subprocess
from datetime import datetime

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import h5py
import dedalus.public as d3

from swe_wrapper import SWESolver, rampFunc
from swe_wrapper.adjoint import AdjointSWE

for system in ["subsystems", "solvers"]:
    logging.getLogger(system).setLevel(logging.WARNING)

np.random.seed(1910)

###############################################################################
# Load the configuration                                                      #
###############################################################################

print("#############################\nRead in config file")
config_file = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else
                              "./paper_configs/discretized/adjoint_heat1_config.toml")
with open(config_file, "rb") as f:
    config = tomllib.load(f)
sim_config = config["simulation"]
obs_config = config["observation"]
adj_config = config["adjoint"]
io_config = config["output"]
legacy = adj_config.get("legacy", {})

if not obs_config["real_data"]:
    raise NotImplementedError("Only experimental data (real_data = true) is supported.")
if sim_config["scenario"] != "waterchannel":
    raise ValueError("The adjoint requires scenario = 'waterchannel'.")

###############################################################################
# Load the observation data (as load_observation in BathymetryReco/utils.jl)  #
###############################################################################

def load_observation(path, t_start, t_interval, sensor_id=(2, 3, 4), H=0.3):
    """Sensor time series in [t_start, t_start + t_interval] as H = H_rest + eta [m]."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    time_col = data["Time"]
    obs_id = (t_start - 1e-9 <= time_col) & (time_col <= t_start + t_interval + 1e-9)
    t = np.round(time_col[obs_id] - t_start, 2)
    H_obs = np.column_stack([data[f"Sensor{i}"][obs_id] for i in sensor_id]) / 100 + H
    return t, H_obs


id2pos = {2: 3.5, 3: 5.5, 4: 7.5}
sensor_id = obs_config["sensor_id"]
sensor_pos = [id2pos[i] for i in sensor_id]
t_obs, H_obs = load_observation(obs_config["path"], sim_config["tstart"],
                                 sim_config["tinterval"], sensor_id=sensor_id)

exp_name = os.path.splitext(os.path.basename(obs_config["path"]))[0]
exp_type = "heat_tests/mean_tests" if "mean" in obs_config["path"] else "heat_tests"
run_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
target_dir = os.path.join(
    io_config["path"], exp_type, "sensor-" + "-".join(map(str, sensor_id)),
    "adjoint",
    f"lambda-L2-{adj_config['lambda_L2']:g}-H1-{adj_config['lambda_H1']:g}",
    f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}_{run_id}_{exp_name}")
print(f"Storing results in: {target_dir}")

###############################################################################
# Forward model and adjoint                                                   #
###############################################################################

swe = SWESolver(tuple(sim_config["xbounds"]), sim_config["timestep"], sim_config["nx"],
                sim_config["tinterval"], tstart=sim_config["tstart"],
                g=sim_config["g"], kappa=sim_config["kappa"],
                dealias=sim_config["dealias"], problemtype=sim_config["scenario"],
                bc_file=sim_config["bc_file"])

P = AdjointSWE(swe, t_obs, H_obs, sensor_pos,
               gamma=adj_config["gamma"], delta=adj_config["delta"],
               lambda_L2=adj_config["lambda_L2"], lambda_H1=adj_config["lambda_H1"],
               kernel_var=adj_config["kernel_var"],
               legacy={k: v for k, v in legacy.items() if k != "armijo_sign"})
x = P.x
legacy_armijo = legacy.get("armijo_sign", False)

# evaluation on equidistant points, as the NRMSE of the MCMC results
xs = np.linspace(sim_config["xbounds"][0], sim_config["xbounds"][1], adj_config["nx_eval"])
E_eval = P._linear_map(lambda f: [f(x=p) for p in xs])
exact_b = rampFunc(xs)

###############################################################################
# Gradient check                                                              #
###############################################################################

b = np.zeros(sim_config["nx"])     # initial guess, b = 0 as in Angel et al.
taylor = []
if adj_config.get("check_gradient", True):
    print("#############################\nGradient check")
    # smooth perturbation near the bump, (numerically) zero at the boundary
    direction = 0.01 * np.exp(-((x - 4.0) / 0.5) ** 2)
    taylor = P.taylor_test(b, direction, eps=(1e-1, 1e-2, 1e-3))
    for eps, fd, ad in taylor:
        print(f"eps = {eps:.0e}: finite difference {fd:.6e}, adjoint {ad:.6e}, ratio {ad / fd:.4f}")

###############################################################################
# Gradient descent with Armijo line search                                    #
###############################################################################

def safe_objective(b):
    try:
        val, parts = P.objective(b)
    except (RuntimeError, FloatingPointError):
        return np.inf, (np.nan, np.nan, np.nan)
    return (val, parts) if np.isfinite(val) else (np.inf, parts)


jmax = adj_config["max_iter"]
alpha0, beta, c_armijo = adj_config["alpha"], adj_config["beta"], adj_config["armijo_c"]
dt_ref = sim_config["timestep"]
dx_ref = (sim_config["xbounds"][1] - sim_config["xbounds"][0]) / (sim_config["nx"] - 1)

f_val, f_parts = P.objective(b)
history = {"f": [f_val], "parts": [f_parts], "alpha": [], "v_max": [], "v_h1": [],
           "bs": [np.copy(b)], "n_forward": [P.n_forward], "n_adjoint": [P.n_adjoint]}
alpha = alpha0
stop_reason = "max_iter"
start = time.time()

print("#############################\nStart gradient descent")
for j in range(jmax):
    v, _ = P.gradient(b)
    v_max, v_h1_sq = np.max(abs(v)), P.h1_norm_sq(v)
    if v_max < adj_config["tol"]:
        stop_reason = "tolerance"
        break

    if alpha < alpha0:
        alpha *= 2
    if legacy_armijo:  # reference: f_new > f + c*alpha*dx*dt*||v||^2 (sign error)
        decrease = -c_armijo * dx_ref * dt_ref * np.linalg.norm(v) ** 2
    else:              # Armijo: J(b - alpha v) <= J(b) - c*alpha*J'(b)[v], J'(b)[v] = ||v||_H1^2
        decrease = c_armijo * v_h1_sq
    f_new, parts_new = safe_objective(b - alpha * v)
    while f_new > f_val - alpha * decrease:
        alpha *= beta
        if alpha < 1e-10:
            stop_reason = "line_search"
            break
        f_new, parts_new = safe_objective(b - alpha * v)
    if stop_reason == "line_search":
        break

    b = b - alpha * v
    f_val, f_parts = f_new, parts_new
    for key, val in (("f", f_val), ("parts", f_parts), ("alpha", alpha), ("v_max", v_max),
                     ("v_h1", np.sqrt(v_h1_sq)), ("bs", np.copy(b)),
                     ("n_forward", P.n_forward), ("n_adjoint", P.n_adjoint)):
        history[key].append(val)
    if (j + 1) % 20 == 0:
        print(f"Iteration {j + 1}: J = {f_val:.6e}, alpha = {alpha:g}, max|v| = {v_max:.3e}, "
              f"forward solves = {P.n_forward}, {time.time() - start:.0f} s")

wall_time = time.time() - start
n_iter = len(history["alpha"])
print(f"Stopped ({stop_reason}) after {n_iter} iterations, {wall_time:.0f} s, "
      f"{P.n_forward} forward and {P.n_adjoint} adjoint solves.")

###############################################################################
# Metrics (same definitions as plot_discrete_experiment.jl)                   #
###############################################################################

b_eval = E_eval @ b
nrmse = np.sqrt(np.mean((b_eval - exact_b) ** 2)) / (exact_b.max() - exact_b.min()) * 100
rl2 = np.linalg.norm(b_eval - exact_b) / np.linalg.norm(exact_b) * 100
rlinf = np.max(abs(b_eval - exact_b)) / np.max(exact_b) * 100
peak = float(P._linear_map(lambda f: [f(x=4.0)])[0] @ b)
print(f"NRMSE = {nrmse:.3f} %, rel. l2 = {rl2:.3f} %, rel. linf = {rlinf:.3f} %, b(4) = {peak:.4f} m")

###############################################################################
# Store the results                                                           #
###############################################################################

if io_config["save"]:
    os.makedirs(target_dir, exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"

    with open(config_file, "r") as f:
        config_text = f.read()
    taylor_txt = ", ".join(f"[{e:g}, {fd:.10e}, {ad:.10e}]" for e, fd, ad in taylor)
    with open(os.path.join(target_dir, "experiment_config.toml"), "w") as f:
        f.write(config_text)
        f.write(f"\n[results]\ngit_commit = \"{commit}\"\nstop_reason = \"{stop_reason}\"\n"
                f"iterations = {n_iter}\nforward_solves = {P.n_forward}\n"
                f"adjoint_solves = {P.n_adjoint}\nwall_time = {wall_time:.1f}\n"
                f"objective = {f_val:.10e}\nkernel_weights = {[float(c) for c in P.c]}\n"
                f"taylor_test = [{taylor_txt}]\n")

    with h5py.File(os.path.join(target_dir, "opt_data.h5"), "w") as f:
        f.create_dataset("x", data=x)
        f.create_dataset("bs", data=np.array(history["bs"]))
        f.create_dataset("f_vals", data=np.array(history["f"]))
        f.create_dataset("f_parts", data=np.array(history["parts"]))
        f.create_dataset("alpha_js", data=np.array(history["alpha"]))
        f.create_dataset("v_max", data=np.array(history["v_max"]))
        f.create_dataset("v_h1", data=np.array(history["v_h1"]))
        f.create_dataset("n_forward", data=np.array(history["n_forward"]))
        f.create_dataset("n_adjoint", data=np.array(history["n_adjoint"]))
        f.create_dataset("t", data=P.t)
        f.create_dataset("obs", data=P.H_obs)
        f.create_dataset("H_final", data=P.forward(b)["H"])
        f.attrs["stop_reason"] = stop_reason

    np.savetxt(os.path.join(target_dir, "adjoint_solution.csv"), np.column_stack((x, b)),
               delimiter=",", header="x,b", comments="")
    np.savetxt(os.path.join(target_dir, "adjoint_solution_equidistant.csv"),
               np.column_stack((xs, b_eval)), delimiter=",", header="x,b", comments="")
    with open(os.path.join(target_dir, "metrics.csv"), "w") as f:
        f.write("1-NRMSE,2-rL2,3-rLinf,4-peak,5-max,6-max_loc\n")
        f.write(f"{nrmse},{rl2},{rlinf},{peak},{b_eval.max()},{xs[np.argmax(b_eval)]}\n")