r"""The annular base-flow coupling's step memory, against a flow without.

Taylor-Couette's step program carries the convective base-flow coupling
(``base_shear`` and ``add_base_advection`` in the right-hand side,
``l_bf_operands`` and ``l_bf_output`` in ``_l_bf``, all of
:mod:`dnsjax.geometries.wall_bounded._base`); Dean flow, a total-field
flow on the same annular geometry and steppers, carries none
(``_base.has_base_profile``).  The difference of their step temporaries
is what the coupling holds at the step's peak, which the right-hand
side's two-part placement and the barrier of ``l_bf_operands`` keep
down.  Each is read from XLA's buffer assignment of the program a run
calls, compiled at a reduced size and never executed, through
``lab/scripts/performance/memory_budget.py``'s per-problem child
(``memory_budget._run_child``, one subprocess per flow and scheme).  Per
scheme, Taylor-Couette's excess over Dean's, in fields `$F$` (one
spectral component, the ``_base`` Design notes' unit), must stay within
``BOUNDS``.

Run: ``uv run python lab/tests/test_base_coupling_memory.py`` (about a
minute: four compiles).

Design notes
------------

The bounds.  At ``SIZE`` (`$F$` = 8 x 33 x 31 complex doubles), Taylor-
Couette's temporaries exceed Dean's by +0.16 `$F$` under iterative-CN
and by -2.96 `$F$` under cnab2, and by +0.08 and -2.97 at twice the size
on every axis.  With the right-hand side's coupling formed whole and
spectrally, unordered (rejected), the excess is +4.01 and +1.59 (+4.31
and +2.30 at twice the size); with ``_l_bf``'s two barriers removed,
+0.16 and -2.01 (+0.08 and -2.00), all of it the operands' barrier (the
result's changes no figure, and this test does not see it).  Nor does
it see ``add_base_advection``'s barrier, which shows on the plane flows
alone, and they have no flow without a profile to compare with.  The
production figures are in the ``_base`` Design notes ("The base-flow
coupling's cost").  The iterative-CN bound sits 0.8 `$F$` above its
measured excess, and the cnab2 bound 0.5 above, half of what the
operands' barrier is worth: a right-hand side that forms the coupling
whole and unordered fails both schemes by 3 `$F$` or more, removing
``l_bf_operands``'s barrier fails cnab2 by 0.5 `$F$`.
The figures are XLA's and move with its scheduler: a JAX upgrade that
trips a bound is a measurement to redo, with ``memory_budget.py --dump``
and ``memory_peak.py`` naming the buffers behind it.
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
#: Per scheme, the largest Taylor-Couette excess over Dean, in `$F$`
#: (the module docstring's Design notes).
BOUNDS = {"iterative-cn": 1.0, "cnab2": -2.5}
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
    args = argparse.Namespace(
        solver_args=(
            f"--phys.system {system} {FLOWS[system]} --geo.eta 0.5 "
            f"--res.nz {nz} --res.nr {nr} --res.ntheta {ntheta} "
            f"--step.scheme {scheme}"
        ),
        toml=None,
        measured=False,
    )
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
        ok = excess <= bound
        print(
            f"  {scheme}: Taylor-Couette {tc / field:.2f} F, Dean "
            f"{dean / field:.2f} F, excess {excess:+.2f} F "
            f"(bound {bound:+.1f})  {'OK' if ok else 'FAILED'}"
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
