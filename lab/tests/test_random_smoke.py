r"""Random-IC smoke tests for the lab's flows.

The lab's table of ``tests/test_random_smoke.py`` (the runner and the
success criteria: ``tests/_random_smoke.py``; what a run is: the core
script's docstring).  The rows check that a nonlinear run of these flows
starts, converges and ends through the command line.  That each step
solves its equations is ``lab/tests/test_dense_step.py``'s: under every
scheme a flow takes, on the legacy primitive path of Dean flow and the
sPTT flows, and on the dense backend of the latter two; the split
corrector and the ``cnab2`` coupling are ``lab/tests/test_cnab2.py``'s.

``dean`` and ``viscoelastic-pipe`` run on one device, the second under
``cnab2``, whose snapshots carry the history of all nine components and
the pipe's two solver slots.  The three
``*-mpi-pad`` rows repeat the core table's sharded, padded shape for
what its rows do not reach: the banded operators of
``viscoelastic-dean`` (the annular stacked ``Hk`` plus the conformation
Helmholtz operator ``Hc``, `$\kappa > 0$`) and of ``viscoelastic-pipe``
(both of those at once -- every ``Hc`` band and every per-slot ghost
sign is a mode-sharded stacked array there), and the toroidal metric of
``curved-pipe``, whose basis maps and metric diagnostics are jitted
programs that a closed-over global array (the metric `$h$`) would fail
on two processes.  ``quasi-keplerian`` has no row: it binds the
Taylor-Couette machinery the core table covers.

Usage::

    uv run python lab/tests/test_random_smoke.py
    uv run python lab/tests/test_random_smoke.py --np 2
"""

from __future__ import annotations

import _repo  # noqa: F401 -- the core suite's helpers
from _random_smoke import main

# ── configuration ────────────────────────────────────────────────────

# Reynolds numbers above the onset of (subcritical) transition (Dean
# force-driven at re = 1000, eta = 0.5); only the axial length is set,
# as in the core table (its comment says why).
SYSTEMS: list[dict] = [
    {
        "name": "dean",
        "args": [
            "--phys.system",
            "dean",
            "--phys.re",
            "1000",
            "--geo.eta",
            "0.5",
            "--geo.lz",
            "5",
        ],
    },
    {
        # Viscoelastic (sPTT) pipe flow: the axially driven 9-component
        # twin of viscoelastic-dean, and the only flow that drives the
        # coupled tensor path through the pipe's **parity-reduced**
        # radial operators -- so this is where a wrong per-slot
        # conformation parity sign would show up nonlinearly (the
        # laminar smoke sees only c_rz's, in the polymer divergence: its
        # m = 0 state has u_r = 0, so the advective d_r c terms vanish,
        # c_rth = c_thz = 0, and at kappa = 0 nothing diffuses).
        # Total-field IC = analytical laminar pair + windowed,
        # axis-enveloped tensor noise.  Re = wi/el is derived; the
        # kappa > 0 default builds the conformation Helmholtz operator.
        # Wi = 20, El = 0.02 => Re = 1000 -- the flow's own default
        # regime, and close to the Newtonian ``pipe`` entry's Re = 1800,
        # so the two are comparable.  (The annular row below runs at
        # Wi = El = 20, Re = 1: that flow's subject is the inertialess
        # limit, not this one's.)
        "name": "viscoelastic-pipe",
        "args": [
            "--phys.system",
            "viscoelastic-pipe",
            "--step.scheme",
            "cnab2",
            "--phys.wi",
            "20",
            "--phys.el",
            "0.02",
            "--init.random_conformation_amplitude",
            "0.1",
            "--geo.lz",
            "5",
        ],
    },
    {
        # The pallas backend on the sharded, padded mode axis (np1 = 2,
        # nx // 2 = 3 padded to 4): the annular Lk / 2x2-IMM Hk
        # operators **and** the 6-component stacked conformation
        # Helmholtz operator ``Hc_op`` (kappa > 0) in banded storage,
        # solving the 9-component coupled nonlinear path -- which covers
        # the plain annular build too (the cartesian one: the core
        # table's plane-couette-mpi-pad; the unit coverage: its
        # pipe-pallas-mpi-pad).  CPU runs the pure-JAX banded sweep (the
        # Triton kernel is GPU-only).  wi = el = 20 (Re = 1) and a
        # stretch of 0.1 (the default is none) keep the tensor positive
        # definite on a coarse grid (lab/docs/design/viscoelastic.md,
        # "The random start").
        "name": "viscoelastic-dean-pallas-mpi-pad",
        "force_np": 2,
        "force_np0": 1,
        "oversubscribe": True,
        "check_laminarization": True,
        "res": {"nx": 6, "ny": 24, "nz": 8},
        "args": [
            "--phys.system",
            "viscoelastic-dean",
            "--phys.wi",
            "20",
            "--phys.el",
            "20",
            "--init.random_conformation_amplitude",
            "0.1",
            "--geo.lz",
            "5",
            "--solver.backend",
            "pallas",
        ],
    },
    {
        # Every ``m_is_even``-selected band and every per-slot ghost
        # sign is a stacked, mode-sharded array here, so this entry
        # would catch a cross-spec stack in the conformation operators
        # or the fused radial GEMM.
        "name": "viscoelastic-pipe-pallas-mpi-pad",
        "force_np": 2,
        "force_np0": 1,
        "oversubscribe": True,
        "check_laminarization": True,
        "res": {"nx": 6, "ny": 24, "nz": 8},
        "args": [
            "--phys.system",
            "viscoelastic-pipe",
            "--phys.wi",
            "20",
            "--phys.el",
            "0.02",
            "--init.random_conformation_amplitude",
            "0.1",
            "--geo.lz",
            "5",
            "--solver.backend",
            "pallas",
        ],
    },
    {
        # Curvature 0.3 rather than the shipped 0.055: the metric terms
        # scale with it, and so does the factor by which each corrector
        # pass shrinks the error (about 2.2 kappa).  Under constant bulk
        # velocity, so the t = t0 driving inference runs too.
        "name": "curved-pipe-mpi-pad",
        "force_np": 2,
        "force_np0": 1,
        "oversubscribe": True,
        "check_laminarization": True,
        "res": {"nx": 6, "ny": 24, "nz": 8},
        "args": [
            "--phys.system",
            "curved-pipe",
            "--phys.re",
            "1800",
            "--geo.curvature",
            "0.3",
            "--phys.driving",
            "constant_bulk_velocity",
            "--geo.lz",
            "5",
        ],
    },
]


if __name__ == "__main__":
    main(SYSTEMS)
