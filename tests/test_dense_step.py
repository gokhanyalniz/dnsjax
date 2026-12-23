#!/usr/bin/env python3
r"""Wall-bounded steps and diagnostics against dense solves and sums.

Every wall-bounded core flow, under both influence-matrix schemes
(``res.consistent_imm``) and both time schemes, against its discrete
equations written out in NumPy: what is compared, and how, the runner's
docstring (``_dense_step.py``).  Beyond its comparisons, the static
pressure of the Cartesian flows: its source, for one state and for the
difference of two, and the solve.

The energy budget, the temporal orders and the published growth values
say how well the discrete equations approximate the flow.

Run as a script::

    uv run python tests/test_dense_step.py [--only CASE ...]
"""

from __future__ import annotations

import numpy as np
from _dense_step import (
    CBV,
    DENSE,
    HOLD,
    LEGACY,
    ROUND,
    SOLVE_TOL,
    SUM_TOL,
    CircularCouette,
    Reference,
    main,
)

_CHANNEL = (
    "--geo.lx 5 --geo.lz 3 --phys.re 80 --res.nx 6 --res.ny 21 --res.nz 8"
)
_TC = f"--phys.system taylor-couette --phys.re1 90 --phys.re2 -40 {ROUND}"
_PIPE = f"--phys.system pipe --phys.re 80 {ROUND}"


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

    def more(self, check, flow, fourier, put, get, a, rng) -> None:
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


class Pipe(Reference):
    """Pipe flow."""

    def base_profile(self) -> tuple[np.ndarray, np.ndarray]:
        y = self.y
        return np.stack([1 - y**2, 0 * y]), np.stack([-2 * y, 0 * y])

    def stats(self, a: np.ndarray) -> dict[str, float]:
        nu = self.nu
        shear, bulk = self.mean_flow(a)
        force = 4 * nu + self.driving(a).get("-dPdz'", 0.0)
        speed = self.weights @ self.base[0] / self.volume
        return self.energies(a) | {
            "I": force * (speed + bulk[0]),
            "tau'_z": nu * shear[0, -1],
            "tau'_th": nu * shear[1, -1],
            "Ub'_z": bulk[0],
            "Ub'_th": bulk[1],
        }


#: ``name: (mesh, flags, reference)``.
CASES = {
    "plane-couette": (
        (2, 2),
        f"--phys.system plane-couette {_CHANNEL} {HOLD} --geo.tilt_degree 24",
        Plane,
    ),
    "plane-couette-legacy": (
        (1, 1),
        f"--phys.system plane-couette {_CHANNEL} {HOLD} {LEGACY}"
        " --geo.tilt_degree 24",
        Plane,
    ),
    "plane-poiseuille": (
        (1, 1),
        f"--phys.system plane-poiseuille {_CHANNEL} {HOLD} {CBV}"
        " --geo.tilt_degree -37",
        Plane,
    ),
    "plane-poiseuille-legacy": (
        (2, 2),
        f"--phys.system plane-poiseuille {_CHANNEL} {LEGACY}"
        " --phys.u_grid 0.4",
        Plane,
    ),
    "taylor-couette": ((2, 2), f"{_TC} --geo.eta 0.4 {HOLD}", CircularCouette),
    "taylor-couette-legacy": (
        (1, 1),
        f"{_TC} --geo.eta 0.6 --geo.m0 3 {LEGACY}",
        CircularCouette,
    ),
    "pipe": ((1, 1), f"{_PIPE} {CBV}", Pipe),
    "pipe-wedge": ((2, 2), f"{_PIPE} --geo.m0 2 --phys.u_grid 0.4", Pipe),
    "pipe-legacy": ((1, 1), f"{_PIPE} {LEGACY}", Pipe),
    "taylor-couette-dense": (
        (1, 1),
        f"{_TC} --geo.eta 0.4 {DENSE}",
        CircularCouette,
    ),
    "pipe-dense": ((1, 1), f"{_PIPE} {DENSE}", Pipe),
}


if __name__ == "__main__":
    main(__file__, CASES)
