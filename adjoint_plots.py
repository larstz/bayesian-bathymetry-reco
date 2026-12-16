import glob, tomllib, h5py, numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import chebyshev as C
from swe_wrapper import rampFunc

root = "data/results/paper_results/heat_tests/sensor-2-3-4/adjoint/lambda-L2-1e-05-H1-1e-07"
a, c = 1.5, 15.0
xs = np.linspace(a, c, 64)
ex = rampFunc(xs)
nrmse = lambda b: np.sqrt(np.mean((b - ex) ** 2)) / (ex.max() - ex.min()) * 100

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(xs, ex, "k-", label="exact")
for d in sorted(glob.glob(f"{root}/*_Heat1")):
    with open(f"{d}/experiment_config.toml", "rb") as f:
        cfg = tomllib.load(f)
    legacy = any(cfg["adjoint"]["legacy"].values())
    res = cfg["results"]
    name = "legacy" if legacy else "fixed"
    print(f"\n{name}: {d}")
    print(f"  stop = {res['stop_reason']}, iterations = {res['iterations']}, "
          f"forward = {res['forward_solves']}, adjoint = {res['adjoint_solves']}, "
          f"wall = {res['wall_time']:.0f} s")
    print("  " + open(f"{d}/metrics.csv").read().replace("\n", "\n  "))
    with h5py.File(f"{d}/opt_data.h5") as f:
        x, bs = f["x"][:], f["bs"][:]
    z, zs = (2 * x - a - c) / (c - a), (2 * xs - a - c) / (c - a)
    interp = lambda b: C.chebval(zs, C.chebfit(z, b, len(x) - 1))
    steps = list(range(0, len(bs), max(1, len(bs) // 10))) + [len(bs) - 1]
    print("  NRMSE over iterations: " +
          ", ".join(f"{j}: {nrmse(interp(bs[j])):.2f}" for j in steps))
    ax.plot(xs, interp(bs[-1]), "--" if legacy else "-", label=name)
ax.set_xlabel("x [m]"); ax.set_ylabel("b [m]"); ax.legend()
fig.tight_layout(); fig.savefig(f"{root}/adjoint_fixed_vs_legacy.png", dpi=200)