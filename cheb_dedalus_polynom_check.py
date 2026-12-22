"""Check how well the Dedalus Chebyshev representation reproduces the experimental bathymetry.

Setup as in swe_solver.py (WaterChannelDomain) and configs/config.toml:
Chebyshev basis, nx = 64, bounds (1.5, 15.0), dealias = 1.5.
The bathymetry is set via b['g'] on the solver grid, as in the solver; Dedalus then
represents it by the degree-63 polynomial through these values.

Two cases:
  1. exact bathymetry evaluated directly at the solver grid points
  2. pipeline of swe.jl: 64 equidistant values -> PCHIP -> solver grid
"""
import numpy as np
import dedalus.public as d3
from scipy.interpolate import PchipInterpolator

a, b, nx, dealias = 1.5, 15.0, 64, 1.5
bump_height = 0.2

# exact flume bathymetry, copied from rampFunc in swe_solver.py
b_pts = np.concatenate((np.zeros(4), [0, 0.024, 0.053, 0.0905, 0.133, 0.182, 0.2, 0.182, 0.133,
                                      0.0905, 0.053, 0.024, 0], np.zeros(21)))
x_pts = np.concatenate((np.arange(1.5, 3.5, 0.5),
                        [3.4125, 3.5, 3.6, 3.7, 3.8, 3.9, 4, 4.1, 4.2, 4.3, 4.4, 4.5, 4.5875],
                        np.arange(5, 15.5, 0.5)))
exact = PchipInterpolator(x_pts, b_pts)

xcoord = d3.Coordinate('x')
dist = d3.Distributor(xcoord, dtype=np.float64)
xbasis = d3.Chebyshev(xcoord, size=nx, bounds=(a, b), dealias=dealias)
x = dist.local_grid(xbasis)                      # = solver.domain.x

xe = np.linspace(a, b, 64)                       # equidistant sampling grid
pchip64 = PchipInterpolator(xe, exact(xe))

fine = 1000                                      # evaluate the polynomial on 64*1000 points
xu = np.linspace(a, b, 20001)                    # uniform grid for the RMS

for name, vals in [("exact bathymetry at solver grid", exact(x)),
                   ("pipeline: 64 equidistant -> PCHIP -> solver grid", pchip64(x))]:
    f = dist.Field(bases=xbasis)
    f['g'] = vals                                # as self.ic.b['g'] = b_array
    f.change_scales(fine)
    xf = dist.local_grid(xbasis, scale=fine)
    g = f['g'].copy()
    gu = np.interp(xu, xf, g)                    # polynomial on uniform grid
    e = gu - exact(xu)
    far = (xu < 3.2) | (xu > 4.8)
    print(name)
    print(f"  max |b_dedalus - b_exact| = {np.abs(e).max()*1e3:.2f} mm at x = {xu[np.argmax(np.abs(e))]:.2f} m")
    print(f"  max outside [3.2, 4.8] m  = {np.abs(e[far]).max()*1e3:.2f} mm")
    print(f"  RMS / bump height         = {np.sqrt(np.mean(e**2))/bump_height*100:.2f} %")
    print(f"  peak of represented b     = {g.max()*1e3:.1f} mm at x = {xf[np.argmax(g)]:.3f} m")