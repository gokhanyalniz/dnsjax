r"""The runner of the dense-step comparisons, core and lab.

The solver's own functions against the same discrete equations written
out in NumPy, from the wall-normal difference matrices and quadrature
weights alone (:class:`Reference`).  Each script's table
(``tests/test_dense_step.py``, ``lab/tests/test_dense_step.py``) holds
its cases and what is particular to its flows, as subclasses of
:class:`Reference`; :func:`main` runs them.  Per case:

- **implicit step**: one corrector pass, iterated to its fixed point at
  given nonlinear terms, against one dense system per mode
  (:meth:`Reference.step`) whose unknowns are the velocity and what the
  scheme evolves or solves for beside it.  The spin coupling, the wall
  conditions and the held mean velocities, with the forces that hold
  them, are all rows of that system, so no influence matrix, spin basis
  or lagged term appears in it.  At the launch ``dt`` and after
  ``set_dt``, with ``step.implicitness`` away from 1/2 (at 1/2 the
  weights of the two time levels are equal, and exchanging them would
  change nothing);
- **whole steps**: ``predict_and_fully_correct`` and ``step_cnab2``,
  converged, against the same system iterated with the reference's own
  nonlinear terms, at a constant step and at a changed one (the
  Adams-Bashforth ratio);
- **right-hand side**: the nonlinear and base-flow terms, the plain and
  the measured evaluation, and the linear part that ``cnab2`` treats
  implicitly, against products summed on a finer grid;
- **diagnostics**: every ``stats.dat`` column, the mean streamwise
  velocity of ``profile.dat``, the inferred mean driving and every CFL
  number against their definitions.

The geometries share one reference.  In the component order
(streamwise, wall-normal, spanwise) of the Cartesian flows and
`$(z, r, \theta)$` of the others, the operators differ by a metric
factor `$h$` and a curvature `$\kappa$`, `$(1, 0)$` or `$(r, 1/r)$`:

.. math::
    \nabla\times\mathbf{a} = \Bigl(
      (\partial + \kappa) a_2 - \tfrac{i k_2}{h} a_1,\;
      \tfrac{i k_2}{h} a_0 - i k_0 a_2,\;
      i k_0 a_1 - \partial a_0 \Bigr),

and likewise for the Laplacian and the base-flow terms below.

The inputs are random in every mode and at every wall-normal point, so
an agreement at round-off covers each coefficient of each equation.
They are not smooth: this says that the solver solves its discrete
equations, and nothing about how well those approximate the flow.

Offline: one process per case, on one or four forced CPU devices.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from _live import report, run_live

sys.stdout.reconfigure(line_buffering=True)

#: Bounds on the relative differences.  The solves amplify round-off by
#: their conditioning, the sums do not (measured: at most 2e-11 and
#: 3e-14 on the core's cases).
SOLVE_TOL, SUM_TOL = 1e-9, 1e-12

_COMMON = (
    "--step.dt 0.01 --step.implicitness 0.7"
    " --step.corrector_tolerance 1e-12 --step.max_corrector_iterations 100"
)
#: The cylindrical and annular cases' grid.
ROUND = "--geo.lz 4 --res.nr 17 --res.nz 6 --res.ntheta 8"
HOLD = "--phys.block_mean_spanwise_velocity True"
CBV = "--phys.driving constant_bulk_velocity"
LEGACY = "--res.consistent_imm False"
DENSE = "--solver.backend dense"


def _diag(v: np.ndarray) -> np.ndarray:
    return np.diag(np.asarray(v, dtype=complex))


class Reference:
    """The discrete equations of the configured case.

    Spectral arrays are ``(component, wall-normal, k_2, k_0)`` without
    the mesh's padding, in physical components.
    """

    def __init__(self, params, derived, flow) -> None:
        from dnsjax.fd import build_diff_matrices
        from dnsjax.flows.registry import spec_for

        res, geo = params.res, params.geo
        geometry = spec_for(params.phys.system).geometry
        self.pipe = geometry == "cylindrical"
        self.cartesian = geometry == "cartesian"
        self.params, self.derived = params, derived
        self.nu = 1 / params.phys.re
        self.c = params.step.implicitness
        self.reconstructs = res.consistent_imm
        self.n, self.n0, self.n2 = res.ny, res.nx, res.nz
        self.length = (
            geo.lx,
            geo.lz if self.cartesian else 2 * np.pi / geo.m0,
        )
        self.k0 = np.arange(res.nx // 2) * 2 * np.pi / self.length[0]
        self.k2 = (
            np.r_[np.arange(res.nz // 2), np.arange(1 - res.nz // 2, 0)]
            * 2
            * np.pi
            / self.length[1]
        )
        self.y = np.asarray(flow.ys if self.cartesian else flow.rs)
        self.weights = np.asarray(flow.y_weights)
        # Of an integrand odd in r: the pipe has separate weights.
        self.weights_odd = np.asarray(
            getattr(flow, "y_weights_odd", flow.y_weights)
        )
        y, one = self.y, np.ones(self.n)
        self.h, self.curv = (one, 0 * y) if self.cartesian else (y, 1 / y)
        self.volume = np.sum(self.weights)
        self.walls = [self.n - 1] if self.pipe else [0, self.n - 1]
        self.on_wall = np.isin(np.arange(self.n), self.walls)

        # The pipe differentiates on the diameter: a component even or
        # odd across the axis folds onto r > 0 with that sign.
        if self.pipe:
            full = build_diff_matrices(np.r_[-y[::-1], y], res.fd_order)
            n = self.n
            self.folded = {
                s: [
                    np.asarray(d)[n:, n:] + s * np.asarray(d)[n:, :n][:, ::-1]
                    for d in full
                ]
                for s in (1, -1)
            }
            self.parity = (-1) ** (np.abs(np.rint(self.k2)).astype(int) % 2)
        else:
            both = [
                np.asarray(d) for d in build_diff_matrices(y, res.fd_order)
            ]
            self.folded = {1: both, -1: both}
            self.parity = np.ones(res.nz - 1, dtype=int)

        self.bulk_held = params.phys.driving == "constant_bulk_velocity"
        # Base flow (U_0, U_2)(y) and its derivative.
        tilt = np.radians(geo.tilt_degree) if self.cartesian else 0.0
        self.along = np.array([np.cos(tilt), np.sin(tilt)])
        self.across = np.array([-np.sin(tilt), np.cos(tilt)])
        self.base, self.dbase = self.base_profile()
        # Body force on the mean mode, (3, n).
        self.force = self.body_force()
        self.frame = derived.u_grid or 0.0

        # Mean velocities held fixed: the force's column, its direction.
        self.held = {}
        if self.bulk_held:
            key = "-dPdz'" if self.pipe else "-dPds'"
            self.held[key] = self.along
        if params.phys.block_mean_spanwise_velocity:
            if self.cartesian:
                self.held["-dPdn'"] = self.across
            else:
                self.held["-dPdz'"] = self.along

    # ── what a flow sets ─────────────────────────────────────────────

    #: Evolved components, and whether the flow takes ``cnab2``.
    components, cnab2 = 3, True
    #: Whether a corrector pass lags a term of the implicit operator.
    lagged = False
    #: Module of the stepping functions; the geometry's own by default.
    stepping: str | None = None

    def base_profile(self) -> tuple[np.ndarray, np.ndarray]:
        """`$(U_0, U_2)(y)$` and its derivative; zero for a total field."""
        return np.zeros((2, 2, self.n))

    def body_force(self) -> np.ndarray:
        return np.zeros((3, self.n))

    def stats(self, a: np.ndarray) -> dict[str, float]:
        """The ``stats.dat`` columns of the physical state *a*."""
        raise NotImplementedError

    def carried(self, a: np.ndarray) -> np.ndarray:
        """The evolved components of the physical state *a*."""
        return a

    def to_solver(self, a: np.ndarray) -> np.ndarray:
        r"""The curvilinear passes evolve `$u_r \pm i u_\theta$`."""
        if self.cartesian:
            return a
        return np.stack([a[0], a[1] + 1j * a[2], a[1] - 1j * a[2]])

    def from_solver(self, a: np.ndarray) -> np.ndarray:
        if self.cartesian:
            return a
        return np.stack([a[0], (a[1] + a[2]) / 2, (a[1] - a[2]) / 2j])

    def more(self, check, flow, fourier, get, a, rng) -> None:
        """Further comparisons of a flow, on its physical state *a*."""

    # ── fields ───────────────────────────────────────────────────────

    def shape(self, components: int) -> tuple[int, ...]:
        return (components, self.n, len(self.k2), len(self.k0))

    def noise(self, rng, components: int | None = None) -> np.ndarray:
        """The spectrum of real noise, uncorrelated at every point."""
        if components is None:
            components = self.components
        a = rng.normal(size=self.shape(components)) + 0j
        a += 1j * rng.normal(size=a.shape)
        a[:, :, 0, 0] = a[:, :, 0, 0].real
        for i in range(1, len(self.k2) // 2 + 1):
            a[:, :, -i, 0] = a[:, :, i, 0].conj()
        return a

    def field(self, rng) -> np.ndarray:
        """A real field that vanishes at the walls, its mean a polynomial.

        The statistics integrate the mean's cross terms by parts, which
        the quadrature does exactly only on a polynomial.
        """
        y = self.y
        window = (
            1 - y**2
            if self.cartesian or self.pipe
            else ((y - y[0]) * (y[-1] - y))
        )
        a = self.noise(rng, 3) * window[:, None, None]
        a *= np.exp(-0.3 * np.hypot(self.k0, self.k2[:, None]))
        mean = np.stack([0.3 * window * (1 + y**2), 0.2 * window * y])
        if self.bulk_held:
            along = self.along @ mean
            excess = self.weights @ along / (self.weights @ window)
            mean -= np.outer(self.along, excess * window)
        a[:, :, 0, 0] = 0.0
        a[0, :, 0, 0], a[2, :, 0, 0] = mean
        return a

    def normal(self, b: np.ndarray, sign: int) -> np.ndarray:
        """Wall-normal derivative of a component.

        Across the pipe's axis its parity is *sign* times `$(-1)^m$`.
        """
        return np.stack(
            [
                self.folded[sign * p][0] @ b[:, i]
                for i, p in enumerate(self.parity)
            ],
            axis=1,
        )

    def _factors(self):
        """`$i k_0$`, `$i k_2/h$` and the curvature, broadcast."""
        col = (slice(None), None, None)
        return (
            1j * self.k0,
            1j * self.k2[:, None] / self.h[col],
            self.curv[col],
        )

    def curl(self, a: np.ndarray) -> np.ndarray:
        d0, d2, curv = self._factors()
        return np.stack(
            [
                self.normal(a[2], -1) + curv * a[2] - d2 * a[1],
                d2 * a[0] - d0 * a[2],
                d0 * a[1] - self.normal(a[0], 1),
            ]
        )

    def gradient(self, a: np.ndarray) -> np.ndarray:
        r"""`$\mathbf{e}_j\cdot(\nabla\mathbf{a})\cdot\mathbf{e}_i$`."""
        d0, d2, curv = self._factors()
        return np.stack(
            [
                d0 * a,
                np.stack(
                    [
                        self.normal(b, s)
                        for b, s in zip(a, (1, -1, -1), strict=True)
                    ]
                ),
                d2 * a + curv * np.stack([0 * a[0], -a[2], a[1]]),
            ]
        )

    def grid(self, m0: int, m2: int) -> None:
        """Set the wall-parallel grid of :meth:`phys` and :meth:`spec`."""
        x0 = np.arange(m0) * self.length[0] / m0
        x2 = np.arange(m2) * self.length[1] / m2
        self.wave0 = np.exp(1j * np.outer(x0, self.k0))
        self.wave2 = np.exp(1j * np.outer(x2, self.k2))

    def phys(self, a: np.ndarray) -> np.ndarray:
        weight = np.where(self.k0 > 0, 2.0, 1.0)
        a = np.einsum("...zk,Zz->...Zk", a, self.wave2)
        return np.einsum("...Zk,xk,k->...Zx", a, self.wave0, weight).real

    def spec(self, f: np.ndarray) -> np.ndarray:
        f = np.einsum("...Zx,xk->...Zk", f, self.wave0.conj())
        f = np.einsum("...Zk,Zz->...zk", f, self.wave2.conj())
        return f / (len(self.wave0) * len(self.wave2))

    # ── right-hand side and diagnostics ──────────────────────────────

    def linear(self, a: np.ndarray) -> np.ndarray:
        """Coupling to the base profile, and the moving frame's term."""
        d0, d2, curv = self._factors()
        u0, u2 = (b[:, None, None] for b in self.base)
        s0, s2 = (b[:, None, None] for b in self.dbase)
        advection = (u0 * d0 + u2 * d2) * a
        exchange = np.stack(
            [a[1] * s0, -2 * curv * u2 * a[2], a[1] * (curv * u2 + s2)]
        )
        return d0 * self.frame * a - advection - exchange

    def rhs(self, a: np.ndarray) -> np.ndarray:
        self.grid(4 * self.n0, 4 * self.n2)
        spin = np.cross(self.phys(a), self.phys(self.curl(a)), axis=0)
        out = self.spec(spin) + self.linear(a)
        out[:, :, 0, 0] += self.force
        return out

    def implicit_part(self, a: np.ndarray) -> np.ndarray:
        """What ``cnab2`` iterates on: the coupling to `U` and the mean."""
        self.grid(4 * self.n0, 4 * self.n2)
        mean = np.zeros_like(a)
        mean[:, :, 0, 0] = a[:, :, 0, 0]
        u, w = self.phys(a), self.phys(self.curl(a))
        um, wm = self.phys(mean), self.phys(self.curl(mean))
        coupling = np.cross(u, wm, axis=0) + np.cross(um, w, axis=0)
        return self.linear(a) + self.spec(coupling)

    def average(self, f: np.ndarray) -> float:
        return float(self.weights @ f.mean((-1, -2)) / self.volume)

    def energies(self, a: np.ndarray) -> dict[str, float]:
        """Energy and dissipation, of the deviation from the base too."""
        self.grid(4 * self.n0, 4 * self.n2)
        u = self.phys(a)
        total = u.copy()
        total[[0, 2]] += self.base[..., None, None]
        grad = self.phys(self.gradient(a))
        full = grad.copy()
        full[1, 0] += self.dbase[0][:, None, None]
        full[1, 2] += self.dbase[1][:, None, None]
        full[2, 1] -= (self.curv * self.base[1])[:, None, None]

        def strain(g):
            """`$2 e_{ij} e_{ij}$`, whose mean is the dissipation."""
            return ((g + np.swapaxes(g, 0, 1)) ** 2).sum((0, 1)) / 2

        # The random field is not solenoidal, so its own dissipation is
        # the gradient's norm, as the solver takes it.
        dissipated = strain(full) - strain(grad) + (grad**2).sum((0, 1))
        return {
            "E'": self.average((u**2).sum(0)) / 2,
            "E": self.average((total**2).sum(0)) / 2,
            "D": self.nu * self.average(dissipated),
        }

    def mean_flow(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""The mean's `$\partial(u_0, u_2)$` and its bulk velocities."""
        mean = a[[0, 2], :, 0, 0].real
        shear = np.stack(
            [self.folded[1][0] @ mean[0], self.folded[-1][0] @ mean[1]]
        )
        bulk = [self.weights @ mean[0], self.weights_odd @ mean[1]]
        return shear, np.array(bulk) / self.volume

    def mean_energy(self, a: np.ndarray, *direction: float) -> float:
        """Energy of the wall-parallel mean of `$d_0 u_0 + d_2 u_2$`."""
        self.grid(4 * self.n0, 4 * self.n2)
        mean = self.phys(a)[[0, 2]].mean((-1, -2))
        return float(self.weights @ (direction @ mean) ** 2 / self.volume) / 2

    def streamwise(self, a: np.ndarray) -> np.ndarray:
        """The mean streamwise velocity, the base flow included."""
        self.grid(4 * self.n0, 4 * self.n2)
        mean = self.base + self.phys(a[[0, 2]]).mean((-1, -2))
        return (self.along if self.cartesian or self.pipe else [0, 1]) @ mean

    def driving(self, a: np.ndarray) -> dict[str, float]:
        """The uniform forces that balance the mean's wall shear."""
        out = {}
        for key, d in self.held.items():
            flux = self.h * (self.folded[1][0] @ (d @ a[[0, 2], :, 0, 0].real))
            net = flux[-1] - (0.0 if self.pipe else flux[0])
            out[key] = -self.nu * net / self.volume
        return out

    def cfl(self, a: np.ndarray, padded, dt: float) -> dict[str, float]:
        self.grid(padded.nx_padded, padded.nz_padded)
        speed = self.phys(a)
        speed[[0, 2]] += self.base[..., None, None]
        speed[0] -= self.frame
        gap = np.diff(self.y)
        gap = np.minimum(np.r_[gap[0], gap], np.r_[gap, gap[-1]])
        per_length = np.stack(
            [
                np.full(self.n, self.n0 / self.length[0]),
                1 / gap,
                self.n2 / self.length[1] / self.h,
            ]
        )
        scaled = np.abs(speed) * per_length[..., None, None] * dt
        names = "xyz" if self.cartesian else ("z", "r", "th")
        out = {f"CFL_{q}": s.max() for q, s in zip(names, scaled, strict=True)}
        return out | {"CFL": scaled.sum(0).max(), "dt": dt}

    def halves(self, a: np.ndarray) -> np.ndarray:
        r"""The spin quad's difference halves that velocity *a* implies.

        `$(\phi_+ - \phi_-)/2 = \mathrm{i}(\nabla^2\mathbf{a})_\theta$`
        and the same of the vorticity; zero for the mean mode.
        """
        out = np.zeros(self.shape(2), dtype=complex)
        for i2, k2 in enumerate(self.k2):
            for i0, k0 in enumerate(self.k0):
                if i2 or i0:
                    mode = _Mode(self, self.parity[i2], k0, k2)
                    one = a[:, :, i2, i0].ravel()
                    out[0, :, i2, i0] = 1j * mode.lap2 @ one
                    out[1, :, i2, i0] = 1j * mode.vort2 @ one
        return out

    # ── implicit step ────────────────────────────────────────────────

    def step(self, dt, state, force, carried=None):
        """Solve one step for the velocity, one dense system per mode.

        *force* is the nonlinear term at the implicit weighting.  Returns
        the new velocity, the forces that hold the mean and, given the
        pipe's *carried* halves, their new values.
        """
        new = np.zeros_like(state)
        new_carried = None if carried is None else np.zeros_like(carried)
        for i2, k2 in enumerate(self.k2):
            for i0, k0 in enumerate(self.k0):
                at = (slice(None), slice(None), i2, i0)
                if k0 == k2 == 0:
                    new[at], held = self._mean(dt, state[at], force[at])
                    continue
                mode = _Mode(self, self.parity[i2], k0, k2)
                if not self.reconstructs:
                    new[at] = mode.primitive(dt, state[at], force[at])
                elif self.pipe:
                    new[at], new_carried[at] = mode.spin_quad(
                        dt, state[at], force[at], carried[at]
                    )
                else:
                    new[at] = mode.reconstructed(dt, state[at], force[at])
        return new, held, new_carried

    def converged(self, dt, state, explicit, implicit, carried=None):
        """One step whose force is *explicit* plus *implicit* of its result."""
        new = state
        for _ in range(200):
            old = new
            force = explicit + self.c * implicit(old)
            new, _, halves = self.step(dt, state, force, carried)
            if np.max(np.abs(new - old)) < 1e-14 * np.max(np.abs(new)):
                break
        return new, halves

    def _mean(self, dt, state, force):
        """The mean profiles, bordered by the held bulk velocities."""
        n, held = self.n, list(self.held.values())
        size = 2 * n + len(held)
        lhs, rhs = np.zeros((size, size)), np.zeros(size)
        for j, (component, sign) in enumerate(((0, 1), (2, -1))):
            d1, d2 = self.folded[sign]
            lap = d2 + self.curv[:, None] * d1
            if j:
                lap = lap - np.diag(self.curv**2)
            rows = slice(j * n, (j + 1) * n)
            implicit = np.eye(n) / dt - self.c * self.nu * lap
            explicit = np.eye(n) / dt + (1 - self.c) * self.nu * lap
            source = explicit @ state[component].real + force[component].real
            lhs[rows, rows] = np.where(
                self.on_wall[:, None], np.eye(n), implicit
            )
            rhs[rows] = np.where(self.on_wall, 0, source)
            for i, d in enumerate(held):
                lhs[rows, 2 * n + i] = np.where(self.on_wall, 0, -d[j])
                lhs[2 * n + i, rows] = self.weights * d[j]
        x = np.linalg.solve(lhs, rhs)
        profiles = np.stack([x[:n], 0 * x[:n], x[n : 2 * n]])
        return profiles, dict(zip(self.held, x[2 * n :], strict=True))


class Plane(Reference):
    """Plane Couette and plane Poiseuille flow, tilted or not."""

    def base_profile(self) -> tuple[np.ndarray, np.ndarray]:
        y = self.y
        self.moving_walls = self.params.phys.system == "plane-couette"
        profile, slope = (
            (y, 0 * y + 1) if self.moving_walls else (1 - y**2, -2 * y)
        )
        return self.along[:, None] * profile, self.along[:, None] * slope

    def stats(self, a: np.ndarray) -> dict[str, float]:
        nu, out = self.nu, self.energies(a)
        shear, bulk = self.mean_flow(a)
        if self.moving_walls:
            stress = nu * (1 + self.along @ shear)  # the walls move at +-1
            out["I"] = (stress[0] + stress[-1]) / 2
        else:
            force = 2 * nu + self.driving(a).get("-dPds'", 0.0)
            speed = self.weights @ (self.along @ self.base) / self.volume
            out["I"] = force * (speed + self.along @ bulk)
        for name, d in (("s", self.along), ("n", self.across)):
            out[f"tau'_{name},b"] = nu * (d @ shear)[0]
            out[f"tau'_{name},t"] = nu * (d @ shear)[-1]
            out[f"Ub'_{name}"] = d @ bulk
            out[f"E'_{name},00"] = self.mean_energy(a, *d)
        return out

    def pressure(self, velocity, source):
        r"""Static pressure: the `$y$`-momentum equation in the wall rows."""
        out = np.zeros_like(source[0])
        d1, d2 = self.folded[1]
        for i2, k2 in enumerate(self.k2):
            for i0, k0 in enumerate(self.k0):
                lap = d2 - (k0**2 + k2**2) * np.eye(self.n)
                n = source[:, :, i2, i0]
                rhs = 1j * k0 * n[0] + d1 @ n[1] + 1j * k2 * n[2]
                balance = n[1] + self.nu * lap @ velocity[1, :, i2, i0]
                lhs = lap.copy()
                lhs[[0, -1]] = d1[[0, -1]]
                rhs[[0, -1]] = balance[[0, -1]]
                if k0 == k2 == 0:  # a gauge at the last point
                    lhs[-1], rhs[-1] = np.eye(self.n)[-1], 0
                out[:, i2, i0] = np.linalg.solve(lhs, rhs)
        return out

    def convective(self, a: np.ndarray) -> np.ndarray:
        r"""`$-(\mathbf{u}\cdot\nabla)\mathbf{u}$`, less the base's own."""
        self.grid(4 * self.n0, 4 * self.n2)
        u, grad = self.phys(a), self.phys(self.gradient(a))
        u[[0, 2]] += self.base[..., None, None]
        grad[1, 0] += self.dbase[0][:, None, None]
        grad[1, 2] += self.dbase[1][:, None, None]
        frame = 1j * self.k0 * self.frame * a
        return frame - self.spec(np.einsum("j...,ji...->i...", u, grad))

    def more(self, check, flow, fourier, get, a, rng) -> None:
        from dnsjax.geometries.wall_bounded import _cartesian_pressure as P

        state, other = put(a), self.field(rng)
        source, _ = P.convective_nonlinear(state, fourier, flow)
        change, _ = P.convective_nonlinear(put(other), fourier, flow, state)
        want = self.convective(a)
        check("pressure source", get(source), want, SUM_TOL)
        check(
            "its change between states",
            get(change),
            self.convective(other) - want,
            SUM_TOL,
        )
        poisson = P.PoissonPressure(flow, fourier)
        got = P.static_pressure(state, poisson, fourier, flow)
        check("static pressure", get(got), self.pressure(a, want), SOLVE_TOL)


class CircularCouette(Reference):
    """The annulus between rotating cylinders."""

    def wall_speeds(self) -> tuple[float, float]:
        """The azimuthal velocities of the inner and the outer wall."""
        return 1.0, self.params.phys.re2 / self.params.phys.re1

    def base_profile(self) -> tuple[np.ndarray, np.ndarray]:
        y, walls = self.y, self.y[[0, -1]]
        a, b = np.linalg.solve(
            np.stack([walls, 1 / walls], axis=1), self.wall_speeds()
        )
        return (
            np.stack([0 * y, a * y + b / y]),
            np.stack([0 * y, a - b / y**2]),
        )

    def stats(self, a: np.ndarray) -> dict[str, float]:
        nu, curv, u = self.nu, self.curv, self.base[1]
        shear, bulk = self.mean_flow(a)
        swirl = u + a[2, :, 0, 0].real
        power = self.h * nu * (self.dbase[1] + shear[1] - curv * swirl) * u
        out = self.energies(a)
        out["I"] = (power[-1] - power[0]) / self.volume
        for name, s in (("z", shear[0]), ("th", shear[1])):
            out[f"tau'_{name},i"] = nu * s[0]
            out[f"tau'_{name},o"] = nu * s[-1]
        return out | {
            "Ub'_z": bulk[0],
            "Ub'_th": bulk[1],
            "E'_z,00": self.mean_energy(a, 1, 0),
            "E'_th,00": self.mean_energy(a, 0, 1),
        }


class _Mode:
    """The operators of one non-mean mode, on stacked components."""

    def __init__(
        self, ref: Reference, parity: int, k0, k2, solenoidal: bool = False
    ) -> None:
        r"""*solenoidal*: `$\nabla^2$` is `$-\nabla\times\nabla\times$`."""
        self.ref, self.k0, self.k2 = ref, k0, k2
        n, h, curv = ref.n, ref.h, ref.curv
        self.eye, self.zero = np.eye(n), np.zeros((n, n))
        self.ds, lap_s = ref.folded[parity]  # scalars and component 0
        self.dv, lap_v = ref.folded[-parity]  # components 1 and 2
        k_sq = (k2 / h) ** 2 + k0**2
        curv_ = curv[:, None]
        self.lap_s = lap_s + curv_ * self.ds - np.diag(k_sq)
        self.lap_v = lap_v + curv_ * self.dv - np.diag(k_sq + curv**2)
        self.spin = _diag(2j * k2 * curv / h)
        i0, i2 = 1j * k0 * self.eye, _diag(1j * k2 / h)
        self.i0, self.i2 = i0, i2
        # On the stacked velocity: divergence, the wall-normal and
        # spanwise vorticity, the same two components of the Laplacian.
        self.div = np.hstack([i0, self.dv + np.diag(curv), i2])
        self.vort1 = np.hstack([i2, self.zero, -i0])
        self.vort2 = np.hstack([-self.ds, i0, self.zero])
        self.lap1 = np.hstack([self.zero, self.lap_v, -self.spin])
        self.lap2 = np.hstack([self.zero, self.spin, self.lap_v])
        # The wall data leave out the gradient of the straight divergence:
        # no-slip makes it vanish there, up to truncation.
        self.wall_lap2 = self.lap2
        if solenoidal:
            self.lap1 = self.lap1 - self.ds @ self.div
            self.lap2 = self.lap2 - i2 @ self.div

    def _levels(self, dt, lap):
        """The implicit and the explicit operator of diffusion *lap*."""
        nu, c = self.ref.nu, self.ref.c
        return self.eye / dt - c * nu * lap, self.eye / dt + (1 - c) * nu * lap

    def _curl(self, f):
        """The curl of a force, its axial part in conservative form."""
        h, k0, k2 = self.ref.h, self.k0, self.k2
        return (
            (self.ds @ (h * f[2]) - 1j * k2 * f[1]) / h,
            1j * k2 / h * f[0] - 1j * k0 * f[2],
            1j * k0 * f[1] - self.ds @ f[0],
        )

    def primitive(self, dt, state, force):
        """Velocity and pressure, with zero wall divergence."""
        n, walls = self.ref.n, self.ref.walls
        lhs = np.zeros((4 * n, 4 * n), dtype=complex)
        rhs = np.zeros(4 * n, dtype=complex)
        un = state.ravel()
        laplacian = np.vstack(
            [
                np.hstack([self.lap_s, self.zero, self.zero]),
                self.lap1,
                self.lap2,
            ]
        )
        for j, grad in enumerate((self.i0, self.ds, self.i2)):
            rows = slice(j * n, (j + 1) * n)
            unit = np.eye(3 * n)[rows]
            nu, c = self.ref.nu, self.ref.c
            lhs[rows, : 3 * n] = unit / dt - c * nu * laplacian[rows]
            lhs[rows, 3 * n :] = grad
            rhs[rows] = un[rows] / dt + force[j]
            rhs[rows] += (1 - c) * nu * laplacian[rows] @ un
            for w in walls:  # no slip
                lhs[j * n + w] = np.eye(4 * n)[j * n + w]
                rhs[j * n + w] = 0
        d = self.div @ un
        lhs[3 * n :, 3 * n :] = self.lap_s
        rhs[3 * n :] = d / dt + self.div @ force.ravel()
        rhs[3 * n :] += (1 - self.ref.c) * self.ref.nu * self.lap_s @ d
        for w in walls:
            lhs[3 * n + w] = 0
            lhs[3 * n + w, n : 2 * n] = self.dv[w]
            rhs[3 * n + w] = 0
        return np.linalg.solve(lhs, rhs)[: 3 * n].reshape(3, n)

    def reconstructed(self, dt, state, force):
        r"""Velocity and `$\phi = (\nabla^2\mathbf{u})_1$`.

        `$\phi$` and the wall-normal vorticity are advanced, coupled to
        their spanwise partners by the curvature; continuity holds at
        every point; `$u_1 = \partial u_1 = \omega_1 = 0$` at the walls.
        """
        n, nu, c = self.ref.n, self.ref.nu, self.ref.c
        lhs = np.zeros((4 * n, 4 * n), dtype=complex)
        rhs = np.zeros(4 * n, dtype=complex)
        un, velocity = state.ravel(), slice(0, 3 * n)
        implicit, explicit = self._levels(dt, self.lap_v)
        c0, c1, c2 = self._curl(force)
        h, k0, k2 = self.ref.h, self.k0, self.k2

        lhs[:n, velocity], lhs[:n, 3 * n :] = -self.lap1, self.eye
        rows = slice(n, 2 * n)
        lhs[rows, 3 * n :] = implicit
        lhs[rows, velocity] = c * nu * self.spin @ self.lap2
        rhs[rows] = explicit @ (self.lap1 @ un)
        rhs[rows] -= (1 - c) * nu * self.spin @ (self.lap2 @ un)
        rhs[rows] -= 1j * k2 / h * c0 - 1j * k0 * c2
        rows = slice(2 * n, 3 * n)
        lhs[rows, velocity] = implicit @ self.vort1
        lhs[rows, velocity] += c * nu * self.spin @ self.vort2
        rhs[rows] = explicit @ (self.vort1 @ un) + c1
        rhs[rows] -= (1 - c) * nu * self.spin @ (self.vort2 @ un)
        lhs[3 * n :, velocity] = self.div
        for w in self.ref.walls:
            lhs[[w, n + w, 2 * n + w]] = 0
            rhs[[w, n + w, 2 * n + w]] = 0
            lhs[w, n + w] = 1
            lhs[n + w, n : 2 * n] = self.dv[w]
            lhs[2 * n + w, velocity] = self.vort1[w]
        return np.linalg.solve(lhs, rhs)[: 3 * n].reshape(3, n)

    def spin_quad(self, dt, state, force, carried):
        r"""The pipe: velocity and `$(\phi_\pm, \omega_\pm)$`.

        `$\phi_\pm = \phi_r \pm \mathrm{i}\phi_\theta$` of
        `$\nabla^2\mathbf{u}$`, `$\omega_\pm$` likewise, each with its
        own diffusion.  The step starts from the velocity's radial
        components and the *carried* halves `$(\phi_+ - \phi_-)/2$` and
        `$(\omega_+ - \omega_-)/2$`, and returns the new ones.  At the
        wall the halves are the new velocity's; elsewhere the velocity
        takes only the radial components from the quad.
        """
        n = self.ref.n
        lhs, rhs = self.spin_quad_system(dt, state, force, carried)
        x = np.linalg.solve(lhs, rhs).reshape(7, n)
        return x[:3], self.quad_halves(x)

    @staticmethod
    def quad_halves(x: np.ndarray) -> np.ndarray:
        """The halves of a solution ``(7, n)`` of the system."""
        return np.stack([(x[3] - x[4]) / 2, (x[5] - x[6]) / 2])

    def spin_quad_system(self, dt, state, force, carried):
        """Matrix and right-hand side of :meth:`spin_quad`."""
        n, w = self.ref.n, self.ref.n - 1
        lhs = np.zeros((7 * n, 7 * n), dtype=complex)
        rhs = np.zeros(7 * n, dtype=complex)
        un, velocity = state.ravel(), slice(0, 3 * n)
        c0, c1, c2 = self._curl(force)
        r, k0, m = self.ref.h, self.k0, self.k2
        src1 = -(1j * m / r * c0 - 1j * k0 * c2)
        src2 = -(1j * k0 * c1 - self.ds @ c0)
        phi, omega = self.lap1 @ un, self.vort1 @ un
        fields = [
            (1, phi + carried[0], src1 + 1j * src2),
            (-1, phi - carried[0], src1 - 1j * src2),
            (1, omega + carried[1], c1 + 1j * c2),
            (-1, omega - carried[1], c1 - 1j * c2),
        ]
        for j, (sign, old, source) in enumerate(fields):
            implicit, explicit = self._levels(
                dt, self.lap_v - sign * np.diag(2 * m / r**2)
            )
            rows = slice(j * n, (j + 1) * n)
            lhs[rows, (3 + j) * n : (4 + j) * n] = implicit
            rhs[rows] = explicit @ old + source
        quad = [np.eye(7 * n)[(3 + j) * n :][:n] for j in range(4)]
        pad = np.zeros((n, 4 * n))
        rows = [np.hstack([a, pad]) for a in (self.lap1, self.wall_lap2)]
        vort = [np.hstack([a, pad]) for a in (self.vort1, self.vort2)]
        at_wall = [
            (quad[0] - quad[1]) / 2 - 1j * rows[1],
            np.hstack([self.zero, self.dv, self.zero, pad]),
            quad[2] + quad[3],
            (quad[2] - quad[3]) / 2 - 1j * vort[1],
        ]
        for j, condition in enumerate(at_wall):
            lhs[j * n + w], rhs[j * n + w] = condition[w], 0
        lhs[4 * n : 5 * n] = rows[0] - (quad[0] + quad[1]) / 2
        lhs[4 * n + w] = np.eye(7 * n)[n + w]
        lhs[5 * n : 6 * n] = vort[0] - (quad[2] + quad[3]) / 2
        lhs[6 * n :, velocity] = self.div
        return lhs, rhs


def configure(mesh: tuple[int, int], flags: str):
    """Set the case's parameters and JAX up, on a forced CPU mesh.

    Returns ``(params, derived_params, flow module)``.
    """
    np0, np1 = mesh
    os.environ["XLA_FLAGS"] = (
        f"--xla_force_host_platform_device_count={np0 * np1}"
    )
    from dnsjax.bootstrap import configure_jax_platform, resolve_parameters

    grid = ["--dist.np0", str(np0), "--dist.np1", str(np1)]
    resolve_parameters([*flags.split(), *grid], toml_path=False)
    from dnsjax.parameters import (
        derived_params,
        padded_res,
        params,
        validate_parameters,
    )

    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform("cpu", double_precision=params.res.double_precision)

    from dnsjax.flows.registry import spec_for

    name = spec_for(params.phys.system).flow_module
    return params, derived_params, importlib.import_module(name)


def put(a: np.ndarray):
    """A spectral host array on the mesh, with its padding."""
    from dnsjax.sharding import sharding

    pad = (0, sharding.nz_spec_pad), (0, sharding.nx_spec_pad)
    a = np.pad(a, ((0, 0), (0, 0), *pad)).astype(sharding.complex_type)
    return sharding.distribute(a, sharding.spec_vector_shard)


def _worker(
    mesh: tuple[int, int], flags: str, reference: type[Reference]
) -> int:
    """Every comparison of one case; 1 if any exceeds its bound."""
    params, derived_params, mod = configure(mesh, f"{_COMMON} {flags}")
    import jax
    import jax.numpy as jnp

    from dnsjax.parameters import padded_res

    flow = mod.flow
    ref = reference(params, derived_params, flow)
    package = "dnsjax.geometries.wall_bounded"
    name = (
        "cylindrical"
        if ref.pipe
        else "cartesian"
        if ref.cartesian
        else "annular"
    )
    fourier = importlib.import_module(f"{package}.{name}").fourier
    if ref.pipe:
        name = "_cylindrical_stepping"
    stepping = importlib.import_module(ref.stepping or f"{package}.{name}")
    failed = 0

    def get(a):
        return np.asarray(a)[..., : len(ref.k2), : len(ref.k0)]

    def check(what, got, want, tol):
        nonlocal failed
        rel = float(np.max(np.abs(got - want)) / np.max(np.abs(want)))
        ok = rel < tol  # false for a NaN too
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {what}: {rel:.1e}")

    def check_all(what, got, want):
        got = {k: float(v) for k, v in got.items()}
        assert set(got) == set(want), sorted(set(got) ^ set(want))
        worst = max(
            (abs(got[k] - want[k]) / max(abs(want[k]), 1e-3), k) for k in want
        )
        nonlocal failed
        ok = all(np.isfinite(list(got.values()))) and worst[0] < SUM_TOL
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {what}: {worst[0]:.1e}", end="")
        print(f" ({worst[1]}, of {len(want)})")

    # Right-hand side and diagnostics.
    rng = np.random.default_rng(3)
    a, n = ref.field(rng), ref.components
    n_carried = getattr(flow, "n_carried", 0)
    slots = np.zeros(ref.shape(n_carried), dtype=complex)
    b = ref.carried(a)
    solver = put(np.concatenate([ref.to_solver(b), slots]))
    want = ref.rhs(b)
    plain = stepping._get_rhs(solver, fourier, flow)
    measured, cfl = stepping._get_rhs_measured(solver, fourier, flow)
    check("right-hand side", ref.from_solver(get(plain)), want, SUM_TOL)
    check("measured evaluation", ref.from_solver(get(measured)), want, SUM_TOL)
    if ref.cnab2:
        linear = stepping._l_bf(solver, fourier, flow)
        check(
            "implicit part",
            ref.from_solver(get(linear)),
            ref.implicit_part(b),
            SUM_TOL,
        )
    state = put(a)
    check_all("statistics", mod.get_stats(state), ref.stats(a))
    basis = getattr(mod, "to_solver_basis", lambda b: b)
    profile = np.asarray(mod.get_streamwise_profile(basis(state)))
    check("mean profile", profile, ref.streamwise(a), SUM_TOL)
    if ref.held:
        check_all("inferred driving", mod.get_driving(state), ref.driving(a))
    check_all("CFL numbers", cfl, ref.cfl(b, padded_res, params.step.dt))

    ref.more(check, flow, fourier, get, a, rng)

    # Whole steps from the field, and an unrelated previous term.
    a = 0.3 * a
    b = ref.carried(a)
    previous = 0.3 * ref.field(rng)
    rhs = ref.rhs(b)
    part = ref.implicit_part(b) if ref.cnab2 else None
    back = getattr(mod, "from_solver_basis", lambda b: b)
    entering = get(basis(put(a)))
    check("state at entry", ref.from_solver(entering[:n]), b, SUM_TOL)
    check("state read back", get(back(basis(put(a)))), a, SUM_TOL)
    slots = ref.halves(b[:3]) if n_carried else None
    if n_carried:
        check("carried at entry", entering[n:], slots, SUM_TOL)

    def whole_steps(dt, ratio):
        """Both schemes' steps; *ratio* is dt over the one before."""
        old = 1 - ref.c
        want, _ = ref.converged(dt, b, old * rhs, ref.rhs, slots)
        got, error, count, _ = mod.predict_and_fully_correct(basis(put(a)))
        print(f"  dt {dt}: {int(count)} corrections, {float(error):.0e}")
        check(
            f"dt {dt}: iterative-cn step",
            ref.from_solver(get(got)[:n]) - b,
            want - b,
            SOLVE_TOL,
        )
        if not ref.cnab2:
            return
        advected = rhs - part
        explicit = (1 + ratio / 2) * advected - ratio / 2 * previous
        want, _ = ref.converged(
            dt, b, explicit + old * part, ref.implicit_part, slots
        )
        got, carry, error, count, _ = mod.step_cnab2(
            basis(put(a)), put(ref.to_solver(previous))
        )
        print(f"  dt {dt}: {int(count)} corrections, {float(error):.0e}")
        check(
            f"dt {dt}: cnab2 step",
            ref.from_solver(get(got)[:n]) - b,
            want - b,
            SOLVE_TOL,
        )
        check(
            f"dt {dt}: cnab2 history",
            ref.from_solver(get(carry)),
            advected,
            SUM_TOL,
        )

    # The implicit step, at the launch dt and after a change of it.
    old = ref.noise(rng)
    old[:, ref.walls] = 0
    old[1, :, 0, 0] = 0
    carried = 1j * ref.noise(rng, n_carried)  # as halves() of a real field
    carried[:, :, 0, 0] = 0
    rhs_n, rhs_j = ref.noise(rng), ref.noise(rng)
    force = ref.c * rhs_j + (1 - ref.c) * rhs_n
    start = put(np.concatenate([ref.to_solver(old), carried]))
    given = put(ref.to_solver(rhs_n)), put(ref.to_solver(rhs_j))
    correct = jax.jit(stepping._correct)
    for dt in (params.step.dt, 0.0037):
        if dt != params.step.dt:
            mod.set_dt(dt)
            whole_steps(dt, dt / params.step.dt)
        else:
            whole_steps(dt, 1.0)
        state, last, fixed = start, np.inf, False
        for i in range(300):
            new, change, aux = correct(start, state, *given, fourier, flow)
            if i == 0:
                check(
                    f"dt {dt}: correction",
                    np.asarray(change),
                    np.asarray(new[:n] - state[:n]),
                    SOLVE_TOL,
                )
                if n_carried and not ref.lagged:
                    # At the wall they are the velocity's own.
                    w = ref.walls
                    implied = ref.halves(ref.from_solver(get(new[:n]))[:3])[
                        :, w
                    ]
                    check(
                        f"dt {dt}: carried at the wall",
                        get(new[n:])[:, w],
                        implied,
                        SOLVE_TOL,
                    )
            state = new
            # The correction shrinks by a constant factor per pass, down
            # to 2e-12 of the state with the dense factors.
            size = float(jnp.max(jnp.abs(change)) / jnp.max(jnp.abs(new[:n])))
            if size < 1e-11 and size >= 0.7 * last:
                fixed = True
                break
            last = size
        got = get(state)
        want, held, halves = ref.step(dt, old, force, carried)
        print(f"  dt {dt}: fixed point after {i + 1} passes")
        failed += not fixed
        got_u = ref.from_solver(got[:n])
        check(f"dt {dt}: velocity", got_u[:3], want[:3], SOLVE_TOL)
        if n > 3:
            check(f"dt {dt}: the rest", got_u[3:], want[3:], SOLVE_TOL)
        mean = (slice(None), slice(None), 0, 0)
        check(f"dt {dt}: mean velocity", got_u[mean], want[mean], SOLVE_TOL)
        if n_carried:
            check(f"dt {dt}: carried halves", got[n:], halves, SOLVE_TOL)
        assert set(aux) == set(held), (set(aux), set(held))
        for key, value in held.items():
            check(f"dt {dt}: {key}", float(aux[key]), value, SOLVE_TOL)
    return int(failed > 0)


def main(
    script: str,
    cases: dict[str, tuple[tuple[int, int], str, type[Reference]]],
    worker=_worker,
) -> None:
    """Run *cases*, ``name: (mesh, flags, reference)``, of *script*.

    Each in a process of its own, by *worker*.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=list(cases))
    parser.add_argument("--only", nargs="+", choices=list(cases))
    args = parser.parse_args()
    if args.worker:
        sys.exit(worker(*cases[args.worker]))

    # One BLAS thread per worker.  The reference solves thousands of
    # systems of order 100, and OpenBLAS (NumPy's on Linux) gives each
    # process a thread per core: three workers' threads then wait for one
    # another, and a case of seconds takes many minutes.  NumPy reads the
    # variable when it loads, so it is set here and not in the worker.
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1"}

    def run(name: str):
        command = [sys.executable, os.path.abspath(script), "--worker", name]
        return name, run_live(command, timeout=1200, env=env)

    passed, failures = 0, []
    with ThreadPoolExecutor(3) as pool:
        for name, result in pool.map(run, args.only or cases):
            if result.returncode == 0:
                print(f"PASS {name}")
                passed += 1
                continue
            lines = (result.stdout + result.stderr).splitlines()
            bad = [ln.strip() for ln in lines if "FAIL" in ln] or lines[-3:]
            failures.append((name, "; ".join(bad)))
    sys.exit(report(passed, failures))
