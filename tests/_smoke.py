r"""Shared pieces of the random-IC and localized-rolls smoke tests.

Each smoke script runs every row of its table as an ``mpirun ... -m
dnsjax`` subprocess in a fresh temporary directory (the geometry
modules capture global singletons at import time, and a fresh
directory keeps ``parameters.toml`` out and ``stats.dat`` apart).  A
row is a dict: ``name``, the CLI ``args`` (naming the flow with
``--phys.system``) and the runner's own optional keys.

:func:`check_run` holds the criteria every completed run must meet:

1. ``"Corrector failed to converge"`` absent from stdout;
2. the run reached the end (final ``t`` `$\geq$` ``max_sim_time -
   dt``): it was not cut short by corrector divergence (the main loop
   stops once ``err`` reaches ``corrector_tolerance``);
3. the final corrector error is finite and below
   ``corrector_tolerance`` (catches a divergence in the last
   ``it_error_check`` steps, which the loop does not stop on);
4. every numeric value on the final summary line is finite (NaN/Inf
   print as ``nan``/``inf``).

:func:`launch_command` builds a row's command, :func:`run_to_end` runs
it and requires exit code 0, :func:`base_parser` holds the options both
scripts take.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from collections.abc import Callable

from _live import report, run_live

# Default time-stepping ``corrector_tolerance`` (TimeStepping model
# default; the subprocesses run in temp dirs, so no parameters.toml).
CORRECTOR_TOLERANCE = 1e-5

# A signed float, or ``nan`` / ``inf`` (how non-finite values print).
_NUM = r"[-+]?(?:nan|inf|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"
# ``\bt`` avoids matching the ``t`` in ``c/it =`` ('i' is a word char, so
# there is no word boundary before that ``t``).
T_PATTERN = re.compile(rf"\bt\s*=\s*({_NUM})")
ERR_PATTERN = re.compile(rf"\berr\s*=\s*({_NUM})")
VALUE_PATTERN = re.compile(rf"=\s*({_NUM})")


def res_flags(row_args: list[str], nx: str, ny: str, nz: str) -> list[str]:
    """A row's resolution flags, under its flow's public names.

    The cylindrical and annular flows take the aliased names (axial
    ``nz``, radial ``nr``, azimuthal ``ntheta``); the internal meaning
    (``nx`` axial, ``ny`` radial, ``nz`` azimuthal) is unchanged.
    """
    from dnsjax.flows.registry import spec_for

    system = row_args[row_args.index("--phys.system") + 1]
    if spec_for(system).geometry in ("cylindrical", "annular"):
        return ["--res.nz", nx, "--res.nr", ny, "--res.ntheta", nz]
    return ["--res.nx", nx, "--res.ny", ny, "--res.nz", nz]


def launch_command(
    row: dict, args: argparse.Namespace, dt: float, start: list[str]
) -> list[str]:
    """The ``mpirun ... -m dnsjax`` command of one row.

    *start* selects the initial state.  The row keys ``force_np``,
    ``force_np0``, ``res``, ``oversubscribe``, ``max_sim_time``,
    ``it_stats`` and ``check_laminarization`` override the suite's
    defaults.  The laminarization check is off unless the row keeps it: a
    decaying transient must not cut the run short before
    ``max_sim_time``.
    """
    np_count = row.get("force_np", args.np)
    np0 = row.get("force_np0", args.np0)
    res = row.get("res", {})
    nx, ny, nz = (str(res.get(axis, args.res)) for axis in ("nx", "ny", "nz"))
    command = ["mpirun"]
    if row.get("oversubscribe"):
        command.append("--oversubscribe")
    command += ["-np", str(np_count), sys.executable, "-m", "dnsjax"]
    options = {
        "dist.platform": args.platform,
        "dist.np0": np0,
        "dist.np1": np_count // np0,
        "step.dt": dt,
        "stop.max_sim_time": row.get("max_sim_time", args.max_sim_time),
        "outs.it_stats": row.get("it_stats", args.it_stats),
        "stop.check_laminarization": row.get("check_laminarization", False),
    }
    for name, value in options.items():
        command += [f"--{name}", str(value)]
    command += [*start, *res_flags(row["args"], nx, ny, nz)]
    return command + row["args"]


def show_output(name: str, result: subprocess.CompletedProcess) -> None:
    """Print the end of a failed run's two streams."""
    print(f"  FAIL  {name}: exit code {result.returncode}")
    print(result.stdout[-2000:] if result.stdout else "(no stdout)")
    print(result.stderr[-2000:] if result.stderr else "(no stderr)")


def run_to_end(
    name: str, command: list[str], timeout: float, workdir: str
) -> subprocess.CompletedProcess:
    """Run *command* in *workdir*; an exit code other than 0 fails."""
    result = run_live(command, timeout=timeout, cwd=workdir)
    if result.returncode != 0:
        show_output(name, result)
        raise AssertionError(f"{name} exited with code {result.returncode}")
    return result


def base_parser(description: str, max_sim_time: float):
    """The options both smoke scripts take."""
    from dnsjax.bootstrap import _VALID_PLATFORMS

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--np", type=int, default=1, help="Number of devices (mpirun -np)"
    )
    parser.add_argument(
        "--np0",
        type=int,
        default=1,
        help="np0 mesh axis (wall-normal / kz split)",
    )
    parser.add_argument(
        "--dist.platform",
        dest="platform",
        default="cpu",
        choices=_VALID_PLATFORMS,
        help="JAX backend forwarded to each `python -m dnsjax` child "
        "(default cpu).  Use cuda to run the suite on GPU(s).",
    )
    parser.add_argument(
        "--res", type=int, default=32, help="Cubic resolution nx=ny=nz"
    )
    parser.add_argument("--max-sim-time", type=float, default=max_sim_time)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--amplitude", type=float, default=0.1)
    parser.add_argument("--it-stats", type=int, default=10)
    parser.add_argument(
        "--systems",
        nargs="*",
        default=None,
        help="Subset of system names to run (default: all)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-system subprocess timeout in seconds",
    )
    return parser


def final_summary_line(stdout: str) -> str | None:
    """Return the final ``t = ... err = ...`` summary line, if any.

    The per-step error appears only on the end-of-run summary line, so
    the last line carrying ``err =`` is that summary (the initial
    warm-up ``t = 0.00 ...`` print has no ``err``).
    """
    summary: str | None = None
    for line in stdout.splitlines():
        if ERR_PATTERN.search(line):
            summary = line
    return summary


def check_run(stdout: str, name: str, max_sim_time: float, dt: float) -> str:
    """Validate one completed run; return the summary line for the PASS.

    Raises ``AssertionError`` on any failed criterion.
    """
    if "failed to converge" in stdout:
        raise AssertionError(f"{name}: corrector failed to converge")

    summary = final_summary_line(stdout)
    if summary is None:
        raise AssertionError(
            f"{name}: no end-of-run summary line found\n{stdout[-2000:]}"
        )

    t_match = T_PATTERN.search(summary)
    err_match = ERR_PATTERN.search(summary)
    if t_match is None or err_match is None:
        raise AssertionError(f"{name}: cannot parse summary line: {summary!r}")

    t_final = float(t_match.group(1))
    err = float(err_match.group(1))

    # The last step lands t on (or slightly past) max_sim_time; allow one
    # dt of slack.
    if not (t_final >= max_sim_time - dt):
        raise AssertionError(
            f"{name}: run ended early at t={t_final} (< {max_sim_time}); "
            "integration did not complete"
        )

    if not (math.isfinite(err) and err < CORRECTOR_TOLERANCE):
        raise AssertionError(
            f"{name}: final corrector error {err:.3e} not in "
            f"[0, {CORRECTOR_TOLERANCE:.0e})"
        )

    values = [float(v) for v in VALUE_PATTERN.findall(summary)]
    if not all(math.isfinite(v) for v in values):
        raise AssertionError(
            f"{name}: non-finite value on summary line: {summary!r}"
        )

    return summary


def run_rows(
    systems: list[dict],
    run_one: Callable[[dict, argparse.Namespace], None],
    args: argparse.Namespace,
) -> int:
    """Run *systems* (``args.systems`` of them, if given); the exit code."""
    if args.systems:
        wanted = set(args.systems)
        unknown = wanted - {s["name"] for s in systems}
        if unknown:
            print(f"Unknown system(s): {sorted(unknown)}")
            return 2
        systems = [s for s in systems if s["name"] in wanted]
    passed = 0
    failures: list[tuple[str, str]] = []
    for system in systems:
        try:
            run_one(system, args)
            passed += 1
        except (AssertionError, subprocess.TimeoutExpired) as exc:
            print(f"  FAIL  {system['name']}: {exc}")
            failures.append((system["name"], str(exc)))
    return report(passed, failures)
