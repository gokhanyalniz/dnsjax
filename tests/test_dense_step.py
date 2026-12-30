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
    CircularCouette,
    Plane,
    Reference,
    main,
)

_CHANNEL = (
    "--geo.lx 5 --geo.lz 3 --phys.re 80 --res.nx 6 --res.ny 21 --res.nz 8"
)
_TC = f"--phys.system taylor-couette --phys.re1 90 --phys.re2 -40 {ROUND}"
_PIPE = f"--phys.system pipe --phys.re 80 {ROUND}"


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
            "E'_z,00": self.mean_energy(a, 1, 0),
            "E'_th,00": self.mean_energy(a, 0, 1),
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
