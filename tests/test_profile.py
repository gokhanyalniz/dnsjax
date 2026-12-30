#!/usr/bin/env python3
r"""The mean velocity profile stream (``outs.it_profile``), end to end.

Short runs from a random start, each writing ``profile.dat`` every two
of five steps and a snapshot at either end.  Per flow, read with
:func:`dnsjax.analysis.read_profile`:

- the rows: the start, each step on the cadence and the final state;
- the points: the snapshot's wall-normal grid, with the centre added in
  a channel of even ``res.ny`` (tilted plane Couette) and in the pipe,
  and none added in the annulus (Taylor-Couette);
- the first and the last profile: the `$k_x = k_z = 0$` mode of the two
  snapshots on the closed-form laminar profile, to the digits written,
  the value at the centre from a polynomial fit of the nodes that
  :func:`dnsjax.fd.centre_weights` takes.

The plane Couette run is then resumed on an odd ``res.ny``, which has
the centre as a node: the file gets a second header row, the reader
returns both grids' points, each row NaN at those it lacks, and the last
row matches the resumed run's own snapshot.  A last resume turns the
inherited cadence off with a 0.

The hook behind the rows, in every flow and on a `$(2, 2)$` mesh:
``test_dense_step.py`` (both suites) and ``test_monochromatic.py``.

Run::

    uv run python tests/test_profile.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from _live import report, run_live
from numpy.polynomial import polynomial

DT, STEPS, CADENCE, TILT = 0.005, 5, 2, 24.0
COMMON = (
    f"--step.dt {DT} --init.random_seed 3 --outs.it_profile {CADENCE}"
    " --outs.stats_precision 15 --stop.check_laminarization False"
)
#: Of each flow: its flags, and the laminar profile.
FLOWS = {
    "plane-couette": (
        f"--res.nx 8 --res.ny 18 --res.nz 8 --geo.tilt_degree {TILT}",
        lambda y: y,
    ),
    "pipe": (
        "--res.nz 8 --res.nr 17 --res.ntheta 8",
        lambda r: 1 - r**2,
    ),
    # Re_1 = 100, Re_2 = -50 at eta = 1/2: r in [1, 2], U = A r + B / r
    # with U(1) = 1 and U(2) = -1/2.
    "taylor-couette": (
        "--res.nz 8 --res.nr 17 --res.ntheta 8 --geo.eta 0.5"
        " --phys.re1 100 --phys.re2 -50",
        lambda r: (-2 * r + 5 / r) / 3,
    ),
}


def _run(rundir: Path, flags: str, steps: int) -> None:
    """Run *steps* steps, half a step short of the end time."""
    rundir.mkdir(exist_ok=True)
    horizon = ["--stop.max_sim_time", str((steps - 0.5) * DT)]
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    result = run_live(
        [sys.executable, "-m", "dnsjax", *flags.split(), *horizon],
        cwd=rundir,
        env=env | {"NO_COLOR": "1"},
        timeout=600,
    )
    assert result.returncode == 0, f"exit {result.returncode}"


def _snapshot_profile(path: Path, system: str) -> tuple:
    """The grid and the mean streamwise velocity of a snapshot."""
    from dnsjax.analysis import read_meta, read_state

    state = read_state(path, return_physical=False, return_spectral=True)
    mean = np.stack([np.asarray(c)[:, 0, 0].real for c in state.spectral])
    tilt = np.radians(TILT)
    direction = {
        "plane-couette": (np.cos(tilt), 0, np.sin(tilt)),
        "pipe": (1, 0, 0),
        "taylor-couette": (0, 0, 1),
    }[system]
    y = np.array(read_meta(path)["wall_normal_grid"])
    return y, direction @ mean + FLOWS[system][1](y)


def _with_centre(y: np.ndarray, u: np.ndarray, system: str) -> tuple:
    """Add the centre: a fit of the 9 nodes in r^2 or the 10 around it."""
    if system == "taylor-couette" or np.abs(y).min() < 1e-12:
        return y, u
    at = np.searchsorted(y, 0.0)
    if system == "pipe":
        value = polynomial.polyfit(y[:9] ** 2, u[:9], 8)[0]
    else:
        near = slice(at - 5, at + 5)
        value = polynomial.polyfit(y[near], u[near], 9)[0]
    return np.insert(y, at, 0.0), np.insert(u, at, value)


def check_flow(tmp: Path, system: str) -> None:
    """One flow's rows, points and values."""
    from dnsjax.analysis import read_profile

    rundir = tmp / system
    _run(rundir, f"--phys.system {system} {FLOWS[system][0]} {COMMON}", STEPS)
    t, y, u = read_profile(rundir / "profile.dat")
    steps = [*range(0, STEPS, CADENCE), STEPS]
    np.testing.assert_allclose(t, np.array(steps) * DT, atol=1e-12)
    first, last = sorted(rundir.glob("state*.tar"))
    for row, path in ((u[0], first), (u[-1], last)):
        want = _with_centre(*_snapshot_profile(path, system), system)
        np.testing.assert_allclose(y, want[0], rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(row, want[1], rtol=0, atol=1e-12)
    assert np.ptp(u, axis=0).max() > 1e-8, "the profile does not change"


def check_resume(tmp: Path) -> None:
    """A changed grid, and an inherited cadence switched off."""
    from dnsjax.analysis import read_profile

    rundir = tmp / "plane-couette"
    path = rundir / "profile.dat"
    _, y_old, before = read_profile(path)
    last = sorted(rundir.glob("state*.tar"))[-1]
    resume = f"--init.snapshot {last.name} --init.force_resume True"
    _run(rundir, f"{resume} --res.ny 17", STEPS + 2)
    header = [ln for ln in path.read_text().splitlines() if ln[0] == "#"]
    assert len(header) == 2, f"{len(header)} header rows"
    _, y, u = read_profile(path)
    n = len(before)
    old = np.isin(y, y_old)
    assert np.all(np.diff(y) > 0) and len(y) > len(y_old)
    np.testing.assert_array_equal(u[:n, old], before)
    assert np.isnan(u[:n, ~old]).all()
    new = ~np.isnan(u[n:]).any(axis=0)
    assert new.sum() == 17 and np.isnan(u[n:, ~new]).all()
    np.testing.assert_array_equal(y[old & new], [-1, 0, 1])
    last = sorted(rundir.glob("state*.tar"))[-1]
    grid, want = _snapshot_profile(last, "plane-couette")
    np.testing.assert_allclose(y[new], grid, rtol=1e-11, atol=1e-15)
    np.testing.assert_allclose(u[-1, new], want, rtol=0, atol=1e-12)

    kept = path.read_bytes()
    resume = f"--init.snapshot {last.name} --outs.it_profile 0"
    _run(rundir, resume, STEPS + 3)
    assert path.read_bytes() == kept, "a cadence of 0 wrote rows"


def main() -> int:
    results: list[tuple[str, str | None]] = []

    def attempt(name: str, check, *args) -> tuple[str, str | None]:
        try:
            check(*args)
        except Exception as exc:  # noqa: BLE001
            return name, f"{type(exc).__name__}: {exc}"
        return name, None

    with tempfile.TemporaryDirectory(prefix="dnsjax_profile_") as tmp:
        with ThreadPoolExecutor(len(FLOWS)) as pool:
            results += pool.map(
                lambda f: attempt(f, check_flow, Path(tmp), f), FLOWS
            )
        results.append(attempt("resume", check_resume, Path(tmp)))
    failures = [(name, reason) for name, reason in results if reason]
    return report(len(results) - len(failures), failures)


if __name__ == "__main__":
    sys.exit(main())
