r"""The annular base-flow coupling's step memory, against a flow without.

Taylor-Couette's step program carries the convective base-flow coupling
(``base_shear`` and ``add_base_advection``, in the right-hand side and,
through ``linear_coupling``, in ``_l_bf``, all of
:mod:`dnsjax.geometries.wall_bounded._base`); Dean flow, a total-field
flow on the same annular geometry and steppers, carries none
(``_base.has_base_profile``). The difference of their step temporaries
is what the coupling holds at the step's peak, which its two-part
placement keeps down. Each is read from XLA's buffer assignment of the
program a run calls, compiled at a reduced size and never executed,
through ``lab/scripts/performance/memory_budget.py``'s per-problem child
(``memory_budget._run_child``, one subprocess per flow and scheme). Per
scheme, the two may differ by at most ``BOUNDS``, in fields `$F$` (one
spectral component, the ``_base`` Design notes' unit).

Run: ``uv run python lab/tests/test_base_coupling_memory.py`` (about a
minute: four compiles).

Design notes
------------

The bounds.  At ``SIZE`` (`$F$` = 8 x 33 x 31 complex doubles), Taylor-
Couette's temporaries exceed Dean's by +0.08 `$F$` under both schemes,
and by +0.04 at twice the size on every axis.  With the right-hand
side's coupling formed whole and spectrally, unordered (rejected), the
excess is +10.1, so either row catches that placement, by 9 `$F$`.
Under ``cnab2`` the barrier that ends ``linear_coupling`` holds both
flows down: without it for Dean the excess is -1.90, which is why the
bound has two sides, and without any it is +1.10.  The test does not see
``add_base_advection``'s barrier, which shows in the right-hand side of
the plane flows alone, and they have no flow without a profile to compare
with.  The production figures are in the ``_base`` Design notes ("The
base-flow coupling's cost").  The figures are XLA's and move with its
scheduler: a JAX upgrade, or a change to the solve that both flows share,
that trips a bound is a measurement to redo, with ``memory_budget.py
--dump`` and ``memory_peak.py`` naming the buffers behind it.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys

import _repo

from dnsjax import harmonics

sys.stdout.reconfigure(line_buffering=True)

#: The reduced problem: public ``nz`` (axial), ``nr``, ``ntheta``.
SIZE = (16, 33, 32)
#: Per scheme, the largest difference between the two flows, in `$F$`
#: (the module docstring's Design notes).
BOUNDS = {"iterative-cn": 1.0, "cnab2": 1.0}
#: Each flow's parameters beyond the size and the scheme.
FLOWS = {
    "taylor-couette": "--phys.re1 100 --phys.re2 0",
    "dean": "--phys.re 100",
}


def _memory_budget():
    """``lab/scripts/performance/memory_budget.py``, imported by path."""
    path = _repo.LAB / "scripts" / "performance" / "memory_budget.py"
    spec = importlib.util.spec_from_file_location("memory_budget", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _field_bytes() -> int:
    """`$F$`: one spectral component at ``SIZE``, complex doubles."""
    nz, nr, ntheta = SIZE
    n_axial = len(harmonics.real_harmonics(nz))
    n_azimuthal = len(harmonics.complex_harmonics(ntheta))
    return n_axial * nr * n_azimuthal * 16


def _temp_bytes(budget, system: str, scheme: str) -> int:
    """One flow's step temporaries at ``SIZE``, on one device."""
    nz, nr, ntheta = SIZE
    solver_args = (
        f"--phys.system {system} {FLOWS[system]} --geo.eta 0.5 "
        f"--res.nz {nz} --res.nr {nr} --res.ntheta {ntheta} "
        f"--step.scheme {scheme}"
    )
    args = budget._parser().parse_args(["--solver-args", solver_args])
    out = budget._run_child(args, 1, 1, 1, nz, nr)
    if out is None:
        raise SystemExit(f"{system} {scheme}: the compile failed")
    return int(out["temp"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.parse_args()
    budget = _memory_budget()
    field = _field_bytes()
    print(f"step temporaries at nz, nr, ntheta = {SIZE}, F = {field} bytes:")
    failed = []
    for scheme, bound in BOUNDS.items():
        tc, dean = (_temp_bytes(budget, s, scheme) for s in FLOWS)
        excess = (tc - dean) / field
        ok = abs(excess) <= bound
        print(
            f"  {scheme}: Taylor-Couette {tc / field:.2f} F, Dean "
            f"{dean / field:.2f} F, excess {excess:+.2f} F "
            f"(bound +-{bound:.1f})  {'OK' if ok else 'FAILED'}"
        )
        if not ok:
            failed.append(scheme)
    if failed:
        raise SystemExit(
            f"the base-flow coupling's step memory exceeds its bound: "
            f"{', '.join(failed)}"
        )


if __name__ == "__main__":
    main()
