r"""The runner of the localized-rolls smoke tests, core and lab.

Each script's table (``tests/test_rolls_smoke.py``,
``lab/tests/test_rolls_smoke.py``) holds its rows and its account of
them; :func:`main` runs one, each row from the deterministic
localized-rolls IC (the in-process ``init.localized_rolls`` start mode,
no snapshot file), judged by the exit code and :mod:`_smoke`'s
criteria.  Row keys beyond ``name``, ``args`` and those of
:func:`_smoke.launch_command`: ``expect_pattern``.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile

from _smoke import (
    base_parser,
    check_run,
    launch_command,
    run_rows,
    run_to_end,
)


def run_smoke_test(system: dict, args: argparse.Namespace) -> None:
    """Run a single localized-rolls smoke test (in a fresh directory).

    An entry's optional ``expect_pattern`` is a regex the run's stdout
    must match (e.g. a total-field flow's ``t = 0`` flux).
    """
    name = system["name"]
    start = ["--init.localized_rolls", "True"]
    for option in ("amplitude", "width", "wavelength"):
        start.append(f"--init.localized_rolls_{option}")
        start.append(str(getattr(args, option)))
    command = launch_command(system, args, args.dt, start)
    with tempfile.TemporaryDirectory(prefix=f"rolls_{name}_") as workdir:
        result = run_to_end(name, command, args.timeout, workdir)
    summary = check_run(result.stdout, name, args.max_sim_time, args.dt)
    pattern = system.get("expect_pattern")
    if pattern is not None and re.search(pattern, result.stdout) is None:
        raise AssertionError(f"{name}: no match for {pattern!r}")
    print(f"  PASS  {name}  ({summary.strip()})")


def _parse_args() -> argparse.Namespace:
    # Shorter than test_random_smoke's t = 1.0 on purpose: the unique
    # content here is the rolls IC *through* the solver (construction
    # + the first stretch of nonlinear evolution); the long-horizon
    # integration of the same flows is the random smoke's job.
    parser = base_parser("Localized-rolls IC smoke tests", max_sim_time=0.25)
    parser.add_argument("--width", type=float, default=1.5)
    parser.add_argument("--wavelength", type=float, default=4.0)
    return parser.parse_args()


def main(systems: list[dict]) -> None:
    """Run the smoke test over *systems* and exit with its verdict."""
    sys.stdout.reconfigure(line_buffering=True)
    args = _parse_args()
    print(
        f"Localized-rolls smoke tests on platform '{args.platform}' via "
        f"mpirun (default -np {args.np}, np0={args.np0}; the mpi-pad "
        "entry forces its own device count).  Each child prints its own "
        "device banner.",
        flush=True,
    )
    sys.exit(run_rows(systems, run_smoke_test, args))
