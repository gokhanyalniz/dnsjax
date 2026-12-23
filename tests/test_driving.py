#!/usr/bin/env python3
r"""The applied mean-mode driving recorded in ``stats.dat``.

Under ``phys.driving = "constant_bulk_velocity"`` (pipe,
plane-Poiseuille) or ``phys.block_mean_spanwise_velocity`` (the
Cartesian and annular families) the solver holds a mean velocity
component fixed with a rank-1 correction, and the body force that
correction represents -- `$-\Pi = -\partial p/\partial s$`, the
**applied forcing**, positive when it accelerates the flow, with
`$\Pi$` the mean pressure gradient (:mod:`dnsjax.ic.mean_mode`) -- is
recorded as the last ``stats.dat`` column (``-dPds'`` / ``-dPdn'`` /
``-dPdz'``): a *step* quantity threaded out of the jitted corrector
(the ``__main__`` module docstring), the bulk of the
**pre**-correction solve.

Two checks here; that the recorded force is the one the corrector
applied, at any state, is ``test_dense_step.py``'s:

- **laminar**: from `$u' = 0$` the applied forcing is *exactly* zero,
  as is ``get_driving``'s wall-shear inference at ``t0``, for every
  flow that can apply one;
- **wall shear**: on a *non-laminar* run the recorded value agrees with
  the independent wall-shear inference
  `$-\Pi = -\nu(\tau_t - \tau_b)/2$` (pipe: `$-2\nu\tau_z$`), which
  follows from the mean-mode momentum balance once the constraint
  holds the bulk fixed.  The two are **not** identical at finite
  resolution: they differ by the mean-mode bulk of the discrete
  nonlinear term, a wall-normal truncation residual the continuum
  identity assumes away.  Measured for plane-Poiseuille at
  ``nx = nz = 16``, ``dt = 0.005``, from the check's own smooth random
  IC (seed 5):

  ===========  =========  =============
  fixed t=0.1  ny         relative gap
  ===========  =========  =============
               33         14
               65         0.23
               129        0.029
  ===========  =========  =============

  ===========  =========  =============
  fixed ny=65  t          relative gap
  ===========  =========  =============
               0.1        0.23
               0.5        0.12
               2.0        6.6e-4
  ===========  =========  =============

  -- converging on both axes, so the check runs at a resolved ``ny``
  on a developed field and the gap doubles as an under-resolution
  diagnostic.  Do not tighten it without re-measuring the table.

Two checks on the stream itself ride along with the CLI runs: without a
driving knob no driving column is written, and a run of a single step
records its final state's row (``t0`` and ``t0 + dt``, as any longer
run records its last).

Run directly::

    uv run python tests/test_driving.py
    uv run python tests/test_driving.py --unit-only   # skip the CLI runs
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from _live import report, run_live
from _one_device import configure

sys.stdout.reconfigure(line_buffering=True)

REPO = Path(__file__).resolve().parent.parent
DNSJAX = REPO / ".venv" / "bin" / "dnsjax"

# Flows that can apply a mean-mode driving, with the knob that turns it
# on and the column it then writes.  ``pipe``/``plane-poiseuille`` drive
# the streamwise/axial direction to hold the bulk; the others block the
# undriven one (spanwise for Cartesian, **axial** for the annulus).
LAMINAR_CASES = [
    ("plane-poiseuille", {"driving": "constant_bulk_velocity"}, "-dPds'"),
    ("pipe", {"driving": "constant_bulk_velocity"}, "-dPdz'"),
    ("plane-couette", {"block_mean_spanwise_velocity": True}, "-dPdn'"),
    ("taylor-couette", {"block_mean_spanwise_velocity": True}, "-dPdz'"),
]

# The wall-shear cross-check: resolved ny, developed field (see the
# module docstring's tables for why these numbers and this tolerance).
WS_TOL = 2e-2
WS_CASES = [
    ("plane-poiseuille", "-dPds'"),
    ("pipe", "-dPdz'"),
]


def _cfg(system: str, phys: dict) -> None:
    """Configure the singletons for *system* before importing JAX."""
    p: dict = {"system": system, **phys}
    geo: dict = {}
    if system == "taylor-couette":
        p.update(re1=100.0, re2=0.0)
        geo["eta"] = 0.5
    else:
        p["re"] = 100.0
    if system in ("plane-poiseuille", "plane-couette"):
        geo.update(lx=4.0, lz=4.0)
    res = {"nx": 8, "ny": 17, "nz": 8, "fd_order": 4}
    configure(phys=p, geo=geo, res=res, step={"dt": 0.005})


def _flow_module(system: str):
    import importlib

    from dnsjax.flows.registry import spec_for

    return importlib.import_module(spec_for(system).flow_module)


# ── in-process checks (one subprocess per configuration) ─────────────


def _worker_laminar(system: str, knob: str, column: str) -> int:
    phys = (
        {"driving": "constant_bulk_velocity"}
        if knob == "driving"
        else {"block_mean_spanwise_velocity": True}
    )
    _cfg(system, phys)
    import jax.numpy as jnp

    mod = _flow_module(system)
    state = mod.init_state()
    to_solver = getattr(mod, "to_solver_basis", lambda s: s)
    *_, aux = mod.predict_and_fully_correct(jnp.copy(to_solver(state)))

    ok = list(aux) == [column]
    print(
        f"  {'PASS' if ok else 'FAIL'}: {system} column is {column!r} "
        f"(got {list(aux)})"
    )
    val = float(aux[column]) if ok else float("nan")
    exact = ok and val == 0.0
    print(
        f"  {'PASS' if exact else 'FAIL'}: {system} laminar driving is "
        f"exactly zero (got {val!r})"
    )

    # Exact: a zero state has zero wall shear.
    inferred = mod.get_driving(state)
    same = list(inferred) == [column] and float(inferred[column]) == 0.0
    print(
        f"  {'PASS' if same else 'FAIL'}: {system} get_driving matches at "
        f"t0 (got {[(k, float(v)) for k, v in inferred.items()]})"
    )
    return 0 if (ok and exact and same) else 1


# ── CLI checks ───────────────────────────────────────────────────────


def _cli(
    tmp: str, system: str, extra: list[str]
) -> subprocess.CompletedProcess:
    cmd = [str(DNSJAX), "--phys.system", system, *extra]
    env = dict(os.environ, NO_COLOR="1")
    return run_live(cmd, timeout=1200, cwd=tmp, env=env)


def _columns(path: Path) -> list[str]:
    return path.read_text().splitlines()[0].lstrip("#").split()


def _check_wall_shear(system: str, column: str) -> str | None:
    """Recorded vs wall-shear inference on a developed, resolved run."""
    with tempfile.TemporaryDirectory() as tmp:
        res = ["--res.nx", "16", "--res.nz", "16", "--res.ny", "65"]
        if system == "pipe":
            res = ["--res.nz", "16", "--res.ntheta", "16", "--res.nr", "65"]
        proc = _cli(
            tmp,
            system,
            [
                "--phys.driving",
                "constant_bulk_velocity",
                *res,
                "--step.dt",
                "0.005",
                "--stop.max_sim_time",
                "2.0",
                "--outs.it_stats",
                "40",
                "--outs.snapshot_save_initial",
                "False",
                "--outs.snapshot_save_final",
                "False",
                "--init.random_amplitude",
                "0.15",
                "--init.random_smoothness",
                "0.9",
                "--init.random_seed",
                "5",
            ],
        )
        if proc.returncode != 0:
            print(proc.stdout[-1500:])
            return f"{system} run exit {proc.returncode}"
        f = Path(tmp) / "stats.dat"
        cols = _columns(f)
        if cols[-1] != column:
            return f"{system}: last column is {cols[-1]!r}, not {column!r}"
        d = np.loadtxt(f)
        i = {n: k for k, n in enumerate(cols)}
        rec = d[-1, i[column]]
        if system == "pipe":
            inf = -2 * d[-1, i["tau'_z"]]
        else:
            inf = -(d[-1, i["tau'_s,t"]] - d[-1, i["tau'_s,b"]]) / 2
        rel = abs(rec - inf) / max(abs(inf), 1e-300)
        print(
            f"  {system}: recorded {rec:+.5e}  wall-shear {inf:+.5e}  "
            f"rel {rel:.2e} (tol {WS_TOL})"
        )
        if not rel < WS_TOL:
            return f"{system}: recorded vs wall-shear rel {rel:.2e}"
    return None


def _check_absent() -> str | None:
    """No knob, no column -- a default run's layout is untouched."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = _cli(
            tmp,
            "plane-poiseuille",
            [
                "--res.nx",
                "8",
                "--res.nz",
                "8",
                "--res.ny",
                "17",
                "--step.dt",
                "0.005",
                "--stop.max_sim_time",
                "0.02",
                "--outs.it_stats",
                "1",
                "--outs.snapshot_save_initial",
                "False",
                "--outs.snapshot_save_final",
                "False",
                "--init.start_from_laminar",
                "True",
            ],
        )
        if proc.returncode != 0:
            return f"CPG run exit {proc.returncode}"
        cols = _columns(Path(tmp) / "stats.dat")
        bad = [c for c in cols if c.startswith("-dP")]
        print(f"  constant_pressure_gradient columns: {cols}")
        if bad:
            return f"CPG run wrote a driving column {bad}"
    return None


def _check_one_step_rows() -> str | None:
    """A one-step run's ``stats.dat`` holds ``t0`` and the final state."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = _cli(
            tmp,
            "plane-couette",
            [
                "--res.nx",
                "8",
                "--res.nz",
                "8",
                "--res.ny",
                "17",
                "--step.dt",
                "0.005",
                "--stop.max_sim_time",
                "0.005",
                "--outs.it_stats",
                "1",
                "--outs.snapshot_save_initial",
                "False",
                "--outs.snapshot_save_final",
                "False",
                "--init.start_from_laminar",
                "True",
            ],
        )
        if proc.returncode != 0:
            return f"one-step run exit {proc.returncode}"
        t_col = np.loadtxt(Path(tmp) / "stats.dat", ndmin=2)[:, 0]
        print(f"  one-step run: stats.dat t = {t_col}")
        if len(t_col) != 2 or not np.isclose(t_col[-1], 0.005):
            return f"one-step run wrote t = {t_col}, not [0, 0.005]"
    return None


def main() -> None:
    if "--worker" in sys.argv:
        sys.exit(_worker_laminar(*sys.argv[2:5]))

    unit_only = "--unit-only" in sys.argv
    results: list[tuple[str, str | None]] = []

    for system, phys, column in LAMINAR_CASES:
        knob = "driving" if "driving" in phys else "block"
        print(f"=== laminar: {system} ({column}) ===")
        proc = run_live(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                system,
                knob,
                column,
            ],
            timeout=600,
        )
        results.append(
            (
                f"laminar {system}",
                None if proc.returncode == 0 else f"exit {proc.returncode}",
            )
        )

    if not unit_only:
        print("=== wall-shear cross-check (non-laminar, resolved) ===")
        for system, column in WS_CASES:
            results.append(
                (f"wall shear {system}", _check_wall_shear(system, column))
            )
        print("=== column absent without a driving knob ===")
        results.append(("column absent under CPG", _check_absent()))
        print("=== a one-step run records its final row ===")
        results.append(("one-step final row", _check_one_step_rows()))

    failures = [(n, r) for n, r in results if r is not None]
    sys.exit(report(len(results) - len(failures), failures))


if __name__ == "__main__":
    main()
