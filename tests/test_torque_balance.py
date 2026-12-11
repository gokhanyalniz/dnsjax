#!/usr/bin/env python3
r"""Taylor-Couette's wall torques against the steady angular-momentum balance.

One launch of ``dnsjax`` runs Taylor-Couette at `$Re_1 = 100$`,
`$\eta = 1/2$`, the outer cylinder at rest, in one axial wavelength of
the critical axisymmetric mode, from a random IC to steady Taylor
vortices, and checks the ``stats.dat`` torque columns of the final
state.

In a steady state the perturbation's mean (axisymmetric, axially
uniform) azimuthal momentum equation integrates to a radially constant
angular-momentum flux,

.. math::
    \frac{r^3}{\mathrm{Re}}\,\frac{d}{dr}\!\left(\frac{\bar u'_\theta}{r}
    \right) - r^2\,\overline{u'_r u'_\theta} = \text{const}:

the base-flow coupling has no mean-mode part (`$\bar u'_r = 0$` by
continuity and the walls), and circular Couette flow carries a constant
flux of its own (`$r^3\,d(U_\theta/r)/dr = -2B$`).  At the walls
`$\mathbf{u}' = 0$`, so the flux there is `$r^2\,\tau'_\theta$` with
`$\tau'_\theta = \partial_r \bar u'_\theta / \mathrm{Re}$`, the
``tau'_th,i`` and ``tau'_th,o`` columns, and

.. math::
    r_1^2\,\tau'_{\theta,i} = r_2^2\,\tau'_{\theta,o}
    \quad\Longleftrightarrow\quad
    \tau'_{\theta,i} = \tau'_{\theta,o} / \eta^2 .

Three checks on the run: the torque is not zero (`$|\tau'_{\theta,i}|
> $` ``TAU_MIN``), so a run that returned to laminar flow cannot pass
on vanishing torques; ``tau'_th,i`` is constant to ``TOL_STEADY`` over
the last ``T_STEADY`` time units; and the relative gap of the balance
is below ``TOL_TORQUE``.

No other test reads the torque columns.  The energy input ``I`` is
formed from the same wall derivative, and ``tests/test_energy_budget.py``
pins it, but not the columns as written: a slip in one wall's column
(sign, scale, wall index) fails here alone.  A factor common to both
columns passes.  A change of the mean-mode dynamics that breaks the
conservation of angular momentum fails too.

Run: ``uv run python tests/test_torque_balance.py`` (about a minute).

Design notes
------------
*Tolerance.*  The gap is the discretization's, and converges with
``nr``: with seed 1, ``dt = 0.01``, run to `$t = 400$`, it is
`$8.5 \times 10^{-6}$` at ``nr = 25`` (this run) and
`$1.4 \times 10^{-8}$` at ``nr = 49``.  At ``nr = 25`` the run is
steady from `$t \approx 180$`: ``tau'_th,i`` and the gap are unchanged
to the written nine digits from there to `$t = 400$`.  ``TOL_TORQUE``
sits a decade above the ``nr = 25`` gap.  Scaling the outer wall's
column by 1.001 gives a gap of `$1.0 \times 10^{-3}$`, and dropping
the `$u_\theta / r$` term of the axial vorticity in the solver's curl
gives 1.05: both fail (the second is also caught by
``tests/test_snapshot_export.py``).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from _live import report, run_live

from dnsjax.analysis import read_dat

sys.stdout.reconfigure(line_buffering=True)

BIN = str(Path(__file__).resolve().parents[1] / ".venv" / "bin" / "dnsjax")

ETA = 0.5
#: One wavelength of the critical axisymmetric mode at ``eta = 0.5``,
#: outer cylinder at rest: `$a_c = 3.163$` (DiPrima, Eagles & Ng 1984,
#: Phys. Fluids 27, 2403, table I).
LZ = 2.0 * math.pi / 3.163
T_END = 200.0
#: Window over which the final state must be steady.
T_STEADY = 20.0
#: Relative gap of `$r_1^2 \tau'_i = r_2^2 \tau'_o$` (the Design notes).
TOL_TORQUE = 1e-4
#: Relative spread of ``tau'_th,i`` over the last ``T_STEADY``.
TOL_STEADY = 1e-6
#: Smallest inner torque of a run that kept its vortices (8.1e-3 here).
TAU_MIN = 1e-3


def _launch(tmp: str) -> str | None:
    """Run the case in *tmp*; ``None`` on a clean exit, else why."""
    cmd = [
        BIN,
        "--phys.system",
        "taylor-couette",
        "--phys.re1",
        "100",
        "--phys.re2",
        "0",
        "--geo.eta",
        str(ETA),
        "--geo.lz",
        repr(LZ),
        "--res.nz",
        "16",
        "--res.nr",
        "25",
        "--res.ntheta",
        "4",
        "--step.dt",
        "0.01",
        "--stop.max_sim_time",
        str(T_END),
        "--init.random_seed",
        "1",
        "--outs.it_stats",
        "100",
    ]
    proc = run_live(cmd, timeout=1200, cwd=tmp)
    return None if proc.returncode == 0 else f"exit {proc.returncode}"


def _checks(stats: dict[str, np.ndarray]) -> list[tuple[str, str | None]]:
    """The three checks of the module docstring on the run's columns."""
    t = stats["t"]
    tau_i = stats["tau'_th,i"]
    tau_o = stats["tau'_th,o"]
    results: list[tuple[str, str | None]] = []

    reached = t[-1] >= T_END - 1e-6
    vortices = reached and abs(tau_i[-1]) > TAU_MIN
    print(
        f"  {'PASS' if vortices else 'FAIL'}: torque present "
        f"(t = {t[-1]:.2f}, |tau'_th,i| = {abs(tau_i[-1]):.3e}, "
        f"> {TAU_MIN})"
    )
    results.append(
        (
            "torque present",
            None
            if vortices
            else f"t = {t[-1]:.2f}, |tau'_th,i| = {abs(tau_i[-1]):.3e}",
        )
    )

    late = t >= t[-1] - T_STEADY
    spread = float(np.ptp(tau_i[late]) / abs(tau_i[-1]))
    steady = spread < TOL_STEADY
    print(
        f"  {'PASS' if steady else 'FAIL'}: steady over the last "
        f"{T_STEADY:g} (spread {spread:.2e}, < {TOL_STEADY})"
    )
    results.append(("steady", None if steady else f"spread {spread:.2e}"))

    gap = float(abs(tau_i[-1] - tau_o[-1] / ETA**2) / abs(tau_i[-1]))
    balanced = gap < TOL_TORQUE
    print(
        f"  {'PASS' if balanced else 'FAIL'}: r1^2 tau'_i = r2^2 tau'_o "
        f"(gap {gap:.2e}, < {TOL_TORQUE})"
    )
    results.append(("torque balance", None if balanced else f"gap {gap:.2e}"))
    return results


def main() -> None:
    print("=== taylor-couette: steady Taylor vortices, wall torques ===")
    with tempfile.TemporaryDirectory() as tmp:
        why = _launch(tmp)
        if why is not None:
            sys.exit(report(0, [("launch", why)]))
        results = _checks(read_dat(Path(tmp) / "stats.dat"))
    failures = [(n, r) for n, r in results if r is not None]
    sys.exit(report(len(results) - len(failures), failures))


if __name__ == "__main__":
    main()
