"""Continuous-adjoint gradient for bathymetry reconstruction with the SWE.

Adapted from the reference implementation of Angel et al. (2024),
https://github.com/ju310/Waterchannel (v2.0.0), files
ProblemRelatedFiles/problems.py and ProblemRelatedFiles/grad_descent_aux.py:

    Copyright (c) 2024, Judith Angel
    BSD 2-Clause License (see LICENSE_Waterchannel)

Changes with respect to the reference implementation:
  * The forward problem is the SWESolver of this package, so the optimisation
    uses exactly the same forward model as the MCMC reconstruction (including
    the left boundary value h(L, t) = H + H_1(t) - b(L) with b(L) evaluated
    from the spectral representation, not at the first grid point).
  * Adjoint boundary condition p1(L) = -p2(L) u(L) / h(L): u(L, t) is
    interpolated in time. The reference code used np.argmin(t - t_array),
    which always returns the last index, i.e. u(L, T) for all t.
  * Objective and gradient are consistent: the objective is Eq. (11) of
    Angel et al. with weights c_i = int phi_i^2 dx, and the adjoint source uses
    the normalised Gaussian phi_i / int phi_i as mollified Dirac at x_i with
    the same weight c_i. Integrals use Dedalus quadrature in space and
    Simpson's rule in time (as the gradient). The reference code evaluated the
    objective with weights int phi_i^2 but the gradient with weights
    int phi_i, and used uniform dx on the Chebyshev grid.
  * Forward solutions are cached, so the accepted line-search solve is reused
    for the next gradient. Forward and adjoint solves are counted.
The original behaviour of the second and third point can be restored with
the `legacy` options for comparisons.
"""
import numpy as np
import dedalus.public as d3
from dedalus.core.domain import Domain
from scipy import interpolate, integrate


LEGACY_DEFAULTS = {
    "adjoint_bc_time": False,   # u(L, T) instead of u(L, t) in the adjoint BC
    "kernel_weights": False,    # reference objective/source (inconsistent)
}


class AdjointSWE:
    """Objective functional and H^1-gradient for the water channel problem.

    Attributes:
        swe: SWESolver ('waterchannel') providing the forward model.
        t_obs, H_obs: observation times [s] (relative to tstart) and surface
            elevation H = h + b [m], shape (n_t_obs, n_sensors).
        sensor_pos: sensor positions [m].
        n_forward, n_adjoint: number of forward and adjoint solves.
    """

    def __init__(self, swe, t_obs, H_obs, sensor_pos, gamma=0.5, delta=0.5,
                 lambda_L2=1e-7, lambda_H1=1e-5, kernel_var=0.045,
                 legacy=None):
        if swe.problemtype != "waterchannel":
            raise ValueError("AdjointSWE requires problemtype='waterchannel'")
        self.swe = swe
        self.sensor_pos = np.asarray(sensor_pos, dtype=float)
        self.gamma, self.delta = gamma, delta
        self.lambda_L2, self.lambda_H1 = lambda_L2, lambda_H1
        self.kernel_var = kernel_var
        self.legacy = dict(LEGACY_DEFAULTS, **(legacy or {}))
        self.g = swe.params["g"]
        self.kappa = swe.params["kappa"]
        self.n_forward = 0
        self.n_adjoint = 0
        self._cache_b = None

        dom = swe.domain
        self.dist, self.xbasis, self.xcoord = dom.dist, dom.xbasis, dom.xcoord
        self.x = np.copy(dom.x)
        self.nx = self.x.size
        self.dealias = self.xbasis.dealias

        # time grid of the forward solver; observations interpolated onto it
        n_t = int(round(swe.total_t / swe.dt)) + 1
        self.t = np.linspace(0.0, swe.total_t, n_t)
        if self.t[-1] > t_obs[-1] + 1e-12 or self.t[0] < t_obs[0] - 1e-12:
            raise ValueError("Observation does not cover [0, total_t]")
        self.H_obs = interpolate.CubicSpline(t_obs, H_obs, axis=0)(self.t)
        self.t_weights = _simpson_weights(self.t)

        # linear maps on the grid values (polynomial interpolant)
        self.E_sensor = self._linear_map(lambda f: [f(x=p) for p in self.sensor_pos])
        self.E_left = self._linear_map(lambda f: [f(x=swe.xbound[0])])[0]
        self.D = self._linear_map(lambda f: [d3.Differentiate(f, self.xcoord)],
                                  grid_output=True)
        self.w_int = self._linear_map(lambda f: [d3.Integrate(f, self.xcoord)])[0]

        # sensor kernels phi_i(x) = exp(-(x - x_i)^2 / (2 s^2))
        self.c = np.full(self.sensor_pos.size, np.sqrt(np.pi * kernel_var))
        phi = np.exp(-(self.x[None, :] - self.sensor_pos[:, None]) ** 2
                     / (2 * kernel_var))
        self.psi = phi / (phi @ self.w_int)[:, None]   # int psi_i dx = 1
        if self.legacy["kernel_weights"]:
            self._legacy_kernels()

        self._build_adjoint_namespace()
        self._build_riesz_solver()

    # ------------------------------------------------------------------ setup
    def _linear_map(self, ops, grid_output=False):
        """Matrix of a linear map applied to the grid values (via unit vectors)."""
        f = self.dist.Field(bases=self.xbasis)
        cols = []
        for j in range(self.nx):
            f.change_scales(1)
            f["g"] = 0.0
            f["g"][j] = 1.0
            out = []
            for op in ops(f):
                res = op.evaluate()
                if grid_output:
                    res.change_scales(1)
                    out.append(np.copy(res["g"]))
                else:
                    out.append(res["g"].item())
            cols.append(np.concatenate([np.atleast_1d(o) for o in out]))
        return np.array(cols).T

    def _legacy_kernels(self):
        """Reference kernels: 5 nodes around the node nearest to x_i, centred at
        that node, unnormalised (gauss_peak in problems.py)."""
        self.legacy_idx = []
        self.psi_legacy = np.zeros((self.sensor_pos.size, self.nx))
        for i, p in enumerate(self.sensor_pos):
            k = np.argmin(abs(self.x - p))
            sl = slice(k - 2, k + 3)
            self.psi_legacy[i, sl] = np.exp(-((self.x[sl] - self.x[k]) / 0.3) ** 2)
        # reference: uniform dx = (xmax - xmin)/(M - 1) on the Chebyshev grid
        self.dx_uniform = (self.swe.xbound[1] - self.swe.xbound[0]) / (self.nx - 1)

    def _build_adjoint_namespace(self):
        dist, xbasis = self.dist, self.xbasis
        self.p1 = dist.Field(name="p1", bases=xbasis)
        self.p2 = dist.Field(name="p2", bases=xbasis)
        self.taup1 = dist.Field(name="taup1")
        self.taup2 = dist.Field(name="taup2")
        self.tau_time = dist.Field()
        self._tmp = dist.Field(bases=xbasis)
        self._tmp_scalar = dist.Field()
        self._domain = Domain(dist, bases=[xbasis])
        lift_basis = xbasis.derivative_basis(1)
        self.lift = lambda A, n: d3.Lift(A, lift_basis, n)
        self.dx = lambda A: d3.Differentiate(A, self.xcoord)

        def space_function(name):
            def F(*args):
                tau = float(np.ravel(args[0].data)[0])
                self._tmp.change_scales(1)
                self._tmp["g"] = self._splines[name](self.swe.total_t - tau)
                self._tmp.change_scales(self.dealias)
                return self._tmp["g"]

            def G(*args, F=F):
                return d3.GeneralFunction(dist, self._domain, layout="g",
                                          tensorsig=(), dtype=np.float64,
                                          func=F, args=args)
            return G

        def udivhl_function(*args):
            tau = float(np.ravel(args[0].data)[0])
            t = self.swe.total_t - tau
            hl = self.swe.ic.H + self.swe.solver.lbc.f(t + self.swe.ic.tstart) \
                - self._b_left
            if self.legacy["adjoint_bc_time"]:
                ul = self._u_grid0_final            # reference: u(x_0, T)
            else:
                ul = self._splines["u_left"](t)
            self._tmp_scalar["g"] = ul / hl
            return self._tmp_scalar["g"]

        def udivhl(*args, F=udivhl_function):
            return d3.GeneralFunction(dist, self._tmp_scalar.domain, layout="g",
                                      tensorsig=(), dtype=np.float64,
                                      func=F, args=args)

        self._adj_namespace = {
            "g": self.g, "kappa": self.kappa, "gamma": self.gamma,
            "p1": self.p1, "p2": self.p2, "taup1": self.taup1,
            "taup2": self.taup2, "t": self.tau_time, "dx": self.dx,
            "lift": self.lift, "h_fwd": space_function("h"),
            "U": space_function("u"), "S": space_function("source"),
            "udivhl": udivhl}

    def _build_riesz_solver(self):
        dist, xbasis = self.dist, self.xbasis
        self._v = dist.Field(name="v", bases=xbasis)
        self._vtilde = dist.Field(bases=xbasis)
        tv1, tv2 = dist.Field(), dist.Field()
        vx = self.dx(self._v) + self.lift(tv1, -1)
        vxx = self.dx(vx) + self.lift(tv2, -1)
        problem = d3.LBVP([self._v, tv1, tv2],
                          namespace={"v": self._v, "vTilde": self._vtilde,
                                     "vxx": vxx})
        problem.add_equation("-vxx + v = vTilde")
        problem.add_equation("v(x='left') = 0")
        problem.add_equation("v(x='right') = 0")
        self._riesz = problem.build_solver()

    # ---------------------------------------------------------------- forward
    def forward(self, b):
        """Solve the SWE for grid values b (cached for the last b)."""
        b = np.asarray(b, dtype=float)
        if self._cache_b is not None and np.array_equal(b, self._cache_b):
            return self._cache
        H, t, h, u = self.swe.solve(b, sensor_pos=self.sensor_pos)
        self.n_forward += 1
        if t.size != self.t.size or np.max(abs(t - self.t)) > 1e-8:
            raise RuntimeError("Unexpected time grid of the forward solver "
                               f"({t.size} vs {self.t.size} points)")
        r = H - self.H_obs
        self._cache_b = np.copy(b)
        self._cache = {"H": H, "h": h, "u": u, "r": r,
                       "b_left": self.swe.ic.b_left}
        return self._cache

    # -------------------------------------------------------------- objective
    def regularisation(self, b):
        bx = self.D @ b
        return 0.5 * self.lambda_L2 * self.w_int @ b ** 2 \
            + 0.5 * self.lambda_H1 * self.w_int @ bx ** 2

    def objective(self, b):
        """J(b) and its parts (misfit over [0, T], at T, regularisation)."""
        r = self.forward(b)["r"]
        if self.legacy["kernel_weights"]:
            G = r @ self.psi_legacy                      # (n_t, n_x)
            dt = self.t[1] - self.t[0]
            misfit = self.gamma * 0.5 * self.dx_uniform * dt * np.sum(G ** 2)
            final = self.delta * 0.5 * self.dx_uniform * np.sum(G[-1] ** 2)
            bx = self.D @ b
            reg = 0.5 * self.dx_uniform * (self.lambda_H1 * np.sum(bx ** 2)
                                           + self.lambda_L2 * np.sum(b ** 2))
        else:
            rr = (r ** 2) @ self.c                       # sum_i c_i r_i(t)^2
            misfit = 0.5 * self.gamma * self.t_weights @ rr
            final = 0.5 * self.delta * rr[-1]
            reg = self.regularisation(b)
        return misfit + final + reg, (misfit, final, reg)

    # --------------------------------------------------------------- gradient
    def _source(self, r):
        """Adjoint source on the grid, shape (n_t, n_x)."""
        if self.legacy["kernel_weights"]:
            return r @ self.psi_legacy
        return (r * self.c) @ self.psi

    def adjoint(self, b):
        """Solve the adjoint problem backwards in time; returns p, shape
        (n_t, n_x, 2) ordered in forward time t."""
        fwd = self.forward(b)
        S = self._source(fwd["r"])
        self._b_left = fwd["b_left"]
        self._u_grid0_final = fwd["u"][-1, 0]
        self._splines = {
            "h": interpolate.CubicSpline(self.t, fwd["h"], axis=0),
            "u": interpolate.CubicSpline(self.t, fwd["u"], axis=0),
            "source": interpolate.CubicSpline(self.t, S, axis=0),
            "u_left": interpolate.CubicSpline(self.t, fwd["u"] @ self.E_left)}

        problem = d3.IVP([self.p1, self.p2, self.taup1, self.taup2],
                         time=self.tau_time, namespace=self._adj_namespace)
        problem.add_equation("dt(p1) - g*dx(p2) + lift(taup1, -1)"
                             " = U(t)*dx(p1) + gamma*S(t)")
        problem.add_equation("dt(p2) - dx(p1) + lift(taup2, -1)"
                             " = (h_fwd(t) - 1)*dx(p1) + U(t)*dx(p2) - kappa*p2")
        problem.add_equation("p1(x='left') = - p2(x='left')*udivhl(t)")
        problem.add_equation("p2(x='right') = 0")
        solver = problem.build_solver(d3.RK443)
        solver.stop_iteration = self.t.size - 1
        solver.stop_sim_time = self.swe.total_t
        solver.sim_time = 0.0

        for f in (self.p1, self.p2, self.taup1, self.taup2):
            f.change_scales(1)
        self.p1["g"] = self.delta * S[-1]
        self.p2["g"] = 0.0
        self.taup1["g"] = 0.0
        self.taup2["g"] = 0.0
        p1_list, p2_list = [np.copy(self.p1["g"])], [np.copy(self.p2["g"])]
        while solver.proceed:
            solver.step(self.swe.dt)
            self.p1.change_scales(1)
            self.p2.change_scales(1)
            p1_list.append(np.copy(self.p1["g"]))
            p2_list.append(np.copy(self.p2["g"]))
            if not np.all(np.isfinite(p1_list[-1])) \
                    or np.max(abs(p1_list[-1])) > 1e2:
                raise FloatingPointError("Adjoint solution unstable")
        self.n_adjoint += 1
        if len(p1_list) != self.t.size:
            raise RuntimeError("Unexpected time grid of the adjoint solver")
        p = np.stack((np.array(p1_list), np.array(p2_list)), axis=2)
        return np.flip(p, axis=0), S

    def l2_gradient(self, b):
        """L2-representation v~ of the derivative J'(b) (Eq. (9))."""
        b = np.asarray(b, dtype=float)
        p, S = self.adjoint(b)
        p2_x = p[:, :, 1] @ self.D.T
        bxx = self.D @ (self.D @ b)
        return self.g * integrate.simpson(p2_x, x=self.t, axis=0) - p[0, :, 0] \
            + self.gamma * integrate.simpson(S, x=self.t, axis=0) \
            + self.delta * S[-1] \
            + self.lambda_L2 * b - self.lambda_H1 * bxx

    def riesz(self, vtilde):
        """H^1_0-representation: v - v_xx = v~, v(L) = v(R) = 0 (Eq. (10))."""
        self._vtilde.change_scales(1)
        self._vtilde["g"] = vtilde
        self._riesz.solve()
        self._v.change_scales(1)
        return np.copy(self._v["g"])

    def gradient(self, b):
        """H^1-gradient v and the L2-representation v~."""
        vtilde = self.l2_gradient(b)
        return self.riesz(vtilde), vtilde

    def h1_norm_sq(self, v):
        return self.w_int @ (v ** 2 + (self.D @ v) ** 2)

    # -------------------------------------------------------- diagnostics
    def taylor_test(self, b, direction, eps=(1e-1, 1e-2, 1e-3, 1e-4)):
        """Compare finite differences of J with <v~, d>_L2 (gradient check).

        Returns a list of (eps, finite difference, adjoint derivative)."""
        J0, _ = self.objective(b)
        vtilde = self.l2_gradient(b)
        dJ = self.w_int @ (vtilde * direction)
        out = []
        for e in eps:
            J1, _ = self.objective(b + e * direction)
            out.append((e, (J1 - J0) / e, dJ))
        return out


def _simpson_weights(t):
    """Quadrature weights w such that w @ f == simpson(f, x=t)."""
    n = t.size
    h = np.diff(t)
    if n % 2 == 1 and np.allclose(h, h[0], rtol=1e-10, atol=0.0):
        w = np.full(n, 2.0)
        w[1::2] = 4.0
        w[0] = w[-1] = 1.0
        return w * h[0] / 3.0
    w = np.zeros(n)
    for k in range(n):
        e = np.zeros(n)
        e[k] = 1.0
        w[k] = integrate.simpson(e, x=t)
    return w