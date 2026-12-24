r"""Laminar smoke tests for the lab's wall-bounded flows.

The lab's table of ``tests/test_laminar_smoke.py`` (the runner:
``tests/_laminar_smoke.py``): quasi-Keplerian is a base-flow system
checked like the core ones.  The total-field flows bring checks of
their own (each row's ``check``):

Dean flow is force-driven and integrates the **total** field, so it is
checked differently: started from the *analytical* laminar profile, its
``E'`` (the perturbation kinetic energy of the deviation from that
profile) stays tiny, the corrector still converges (``err`` below
``ERR_THRESHOLD``), the energy balance `$I \approx D$` holds, and the
total energy is near-steady, with the spanwise blocking off and on
(``dean-block-spanwise``).  Its azimuthal ``CFL_th`` is the active
column (radial / axial are roundoff), positive and constant.

The two viscoelastic flows (total-field, 9-component) share a check,
differing only in which CFL column is active -- ``CFL_z`` for the
axially driven pipe (the same tight analytic value the Newtonian pipe
asserts), ``CFL_th`` for the azimuthally driven Dean.  At
`$\epsilon = \kappa = 0$` the analytical laminar velocity + sPTT
equilibrium conformation pair is the *exact* discrete fixed point, so
``E'`` stays tiny, the corrector converges (under the relaxed
``VE_ERR_THRESHOLD``: Dean's error floor sits at FD truncation, not
roundoff, because the conformation carries magnitude `$O(10)$`), the
polymer energy balance `$I \approx D_s - W_p$` holds, the energy is
near-steady, and ``steps.dat`` carries the extra ``TrC_max`` column.

A total-field laminar state is the mean-mode balance between the body
force and viscosity (Dean's azimuthal ``force_theta``, the pipe's
`$\Pi_z$`), which the default reconstruction scheme carries entirely
in the two packed `$k^2 = 0$` slots of its mean plane (the annulus's
`$(\Phi, \omega_r)$` pair, the pipe's spin quad): a packing error
would show as a drifting mean velocity (Dean's ``Ub_th``) even though
no perturbation exists, and on the viscoelastic rows the polymer stress
rides the sources.  ``lab/tests/test_dense_step.py`` compares these flows
with dense solves on a ``geo.m0 = 2`` wedge and, the total-field ones,
on the legacy ``res.consistent_imm = False`` path.

``curved-pipe`` is deliberately **absent**: at its own curvature it has
no laminar fixed point to sit at (its laminar state is the
two-dimensional Dean solution, which is numerical), and at
``geo.curvature = 0`` every curvature term vanishes, so the entry would
pin the straight pipe a second time.  Its step is compared with dense
solves in ``lab/tests/test_dense_step.py``, and its CLI path runs in the
``curved-pipe-mpi-pad`` entry of ``lab/tests/test_random_smoke.py``.

Usage::

    uv run python lab/tests/test_laminar_smoke.py
    uv run python lab/tests/test_laminar_smoke.py --np 2 \
        --systems dean viscoelastic-dean viscoelastic-pipe
"""

from __future__ import annotations

import math
import re

import _repo  # noqa: F401 -- the core suite's helpers
from _laminar_smoke import (
    CFL_GRID_LAMINAR_PIPE,
    D_PATTERN,
    E_PATTERN,
    EP_PATTERN,
    ERR_PATTERN,
    ERR_THRESHOLD,
    I_PATTERN,
    SMOKE_DT,
    SMOKE_NZ,
    main,
)

# ── configuration ────────────────────────────────────────────────────

# Quasi-Keplerian laminar azimuthal CFL: dt * max(U_theta/r) * nz/lz.
# Omega(r) = A0 + B0/r^2 is monotone decreasing (B0 > 0), so the maximum
# of U_theta/r is Omega(r1) = 1/r1 = (1-eta)/eta at the inner wall node
# (eta = 0.71); lz = 2*pi.
_QK_ETA = 0.71
CFL_TH_LAMINAR_QK = (
    SMOKE_DT * ((1 - _QK_ETA) / _QK_ETA) * SMOKE_NZ / (2 * math.pi)
)

# E' is the deviation energy ||u - U_lam||^2 / 2 from the analytical
# laminar Dean profile.  Observed ~7e-24 at ny=27 with the default
# fd_order=8 (~2e-17 at fd_order=4).  The energy balance
# |I-D|/D (~8e-6) and total-energy drift (~3e-8) have generous margins,
# still catching a wrong forcing sign/magnitude (O(1) departures).
DEAN_EP_THRESHOLD = 5e-13
DEAN_IB_TOL = 1e-3
DEAN_E_DRIFT_TOL = 1e-4

# Viscoelastic diagnostics (total-field, 9-component).  The
# conformation carries magnitude O(10) (TrC ~ 70 at wi = 5), so
# viscoelastic Dean's corrector error and E' floor sit at FD truncation
# (~3e-13 / ~1e-27 at the default fd_order=8; ~1e-10 / ~1e-17 at
# fd_order=4), well above the perturbation flows' roundoff but far
# below the corrector tolerance; the viscoelastic pipe's sit at
# roundoff (~8e-16 / ~1e-30 at fd_order=8).  The polymer energy balance
# is I = D_s - W_p (solvent dissipation minus polymer work; W_p < 0 as
# polymers dissipate).
DS_PATTERN = re.compile(r"D_s\s*=\s*([\d.eE+\-]+)")
WP_PATTERN = re.compile(r"W_p\s*=\s*([\d.eE+\-]+)")
VE_ERR_THRESHOLD = 1e-7
VE_EP_THRESHOLD = 1e-12
VE_BALANCE_TOL = 5e-3
VE_E_DRIFT_TOL = 1e-4


def _printed(
    stdout: str, name: str, patterns: dict[str, re.Pattern]
) -> dict[str, list[float]]:
    """Every value the run printed for each of *patterns*, in order."""
    lines = stdout.splitlines()
    found = {
        key: [float(m.group(1)) for m in map(pattern.search, lines) if m]
        for key, pattern in patterns.items()
    }
    missing = [key for key, values in found.items() if not values]
    if missing:
        raise AssertionError(f"{name}: no {', '.join(missing)} in the output")
    return found


def _check_steady(
    name: str,
    got: dict[str, list[float]],
    sink: float,
    *,
    err: float,
    ep: float,
    balance: float,
    drift: float,
) -> tuple[float, float]:
    """A total-field laminar run stayed at its analytical state.

    *got* holds the printed values and *sink* what the input `$I$` must
    equal at the end; the keywords are the bounds.  Returns ``(last_err,
    last_ep)`` for the PASS summary.
    """
    last = {key: values[-1] for key, values in got.items()}
    if last["err"] > err:
        raise AssertionError(
            f"{name}: stepping error {last['err']:.3e} > {err:.0e}"
        )
    last_ep = last["E'"]
    if last_ep > ep:
        raise AssertionError(
            f"{name}: deviation energy {last_ep:.3e} from laminar > {ep:.0e}"
        )
    if last["I"] <= 0.0 or sink <= 0.0:
        raise AssertionError(
            f"{name}: non-positive I={last['I']:.3e} or sink {sink:.3e}"
        )
    if abs(last["I"] - sink) > balance * sink:
        raise AssertionError(
            f"{name}: energy balance off: I={last['I']:.6e}, "
            f"dissipation and polymer work {sink:.6e}"
        )
    first = got["E"][0]
    if abs(last["E"] - first) > drift * first:
        raise AssertionError(
            f"{name}: energy drift {first:.6e} -> {last['E']:.6e}"
        )
    return last["err"], last_ep


_PRINTED = {
    "err": ERR_PATTERN,
    "E'": EP_PATTERN,
    "E": E_PATTERN,
    "I": I_PATTERN,
}


def check_dean(stdout: str, name: str) -> tuple[float, float]:
    """Validate a Dean run (the criteria: the module docstring)."""
    got = _printed(stdout, name, {**_PRINTED, "D": D_PATTERN})
    return _check_steady(
        name,
        got,
        got["D"][-1],
        err=ERR_THRESHOLD,
        ep=DEAN_EP_THRESHOLD,
        balance=DEAN_IB_TOL,
        drift=DEAN_E_DRIFT_TOL,
    )


def check_viscoelastic(stdout: str, name: str) -> tuple[float, float]:
    r"""Validate a viscoelastic laminar run (`$\epsilon=\kappa=0$`).

    The criteria: the module docstring.
    """
    extra = {"D_s": DS_PATTERN, "W_p": WP_PATTERN}
    got = _printed(stdout, name, {**_PRINTED, **extra})
    return _check_steady(
        name,
        got,
        got["D_s"][-1] - got["W_p"][-1],
        err=VE_ERR_THRESHOLD,
        ep=VE_EP_THRESHOLD,
        balance=VE_BALANCE_TOL,
        drift=VE_E_DRIFT_TOL,
    )


SYSTEMS: list[dict] = [
    {
        "name": "quasi-keplerian",
        "cfl_active": CFL_TH_LAMINAR_QK,
        "args": [
            "--phys.system",
            "quasi-keplerian",
            "--phys.re1",
            "100",
            "--phys.r_omega",
            "-1.2",
            "--geo.eta",
            "0.71",
            "--init.start_from_laminar",
            "True",
            "--stop.max_sim_time",
            "0.04",
            "--outs.it_stats",
            "1",
            "--res.nz",
            "4",
            "--res.ntheta",
            "4",
            "--res.nr",
            "27",
        ],
    },
    {
        "name": "dean",
        "cfl_active": None,
        "check": check_dean,
        "args": [
            "--phys.system",
            "dean",
            "--geo.eta",
            "0.5",
            "--phys.re",
            "100",
            "--init.start_from_laminar",
            "True",
            "--stop.max_sim_time",
            "0.04",
            "--outs.it_stats",
            "1",
            "--res.nz",
            "4",
            "--res.ntheta",
            "4",
            "--res.nr",
            "27",
        ],
    },
    {
        "name": "dean-block-spanwise",
        "cfl_active": None,
        "check": check_dean,
        "args": [
            "--phys.system",
            "dean",
            "--geo.eta",
            "0.5",
            "--phys.re",
            "100",
            "--phys.block_mean_spanwise_velocity",
            "True",
            "--init.start_from_laminar",
            "True",
            "--stop.max_sim_time",
            "0.04",
            "--outs.it_stats",
            "1",
            "--res.nz",
            "4",
            "--res.ntheta",
            "4",
            "--res.nr",
            "27",
        ],
    },
    {
        # A modest wi = el (=> Re = 1) keeps the conformation magnitude
        # O(10), so the corrector error is FD-truncation-, not
        # overflow-, limited.
        "name": "viscoelastic-dean",
        "cfl_active": None,
        "step_columns": ("TrC_max",),
        "check": check_viscoelastic,
        "err_threshold": VE_ERR_THRESHOLD,
        "args": [
            "--phys.system",
            "viscoelastic-dean",
            "--phys.epsilon",
            "0",
            "--phys.kappa",
            "0",
            "--phys.wi",
            "5",
            "--phys.el",
            "5",
            "--init.start_from_laminar",
            "True",
            "--stop.max_sim_time",
            "0.04",
            "--outs.it_stats",
            "1",
            "--res.nz",
            "4",
            "--res.ntheta",
            "4",
            "--res.nr",
            "27",
        ],
    },
    {
        # The only 9-component flow whose axis regularity is carried by
        # the parity-reduced FD matrices.  Its m = 0 laminar state at
        # kappa = 0 (no H_c solve) exercises one per-slot conformation
        # sign, c_rz's odd-class ghost sign in the polymer divergence,
        # and the uniform axial body force Pi_z = 4/Re through a real
        # run; the other slots' signs need m != 0 or u_r != 0 (the
        # random smoke's viscoelastic-pipe entry).
        "name": "viscoelastic-pipe",
        "cfl_active": CFL_GRID_LAMINAR_PIPE,
        "step_columns": ("TrC_max",),
        "check": check_viscoelastic,
        "err_threshold": VE_ERR_THRESHOLD,
        "args": [
            "--phys.system",
            "viscoelastic-pipe",
            "--phys.epsilon",
            "0",
            "--phys.kappa",
            "0",
            "--phys.wi",
            "5",
            "--phys.el",
            "5",
            "--init.start_from_laminar",
            "True",
            "--stop.max_sim_time",
            "0.04",
            "--outs.it_stats",
            "1",
            "--res.nz",
            "4",
            "--res.ntheta",
            "4",
            "--res.nr",
            "27",
        ],
    },
]


if __name__ == "__main__":
    main(SYSTEMS, console_checks=False)
