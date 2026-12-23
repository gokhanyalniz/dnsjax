#!/usr/bin/env python3
r"""Temporal-order guard for the two time-stepping schemes (offline).

Pins the second-order accuracy of ``step.scheme == "cnab2"`` and
``"iterative-cn"`` with complementary studies, each stepping
in-process on 1 forced CPU device (no ``mpirun``), one subprocess per
run; a run two studies need is stepped once.

- **kolmogorov** (triply-periodic): the pressure
  projection is algebraically exact there and the triply-periodic
  cnab2 step has *no corrector*, so cnab2 self-convergence against a
  fine-``dt`` cnab2 reference is floor-free and falls at a clean
  slope 2 under ``dt`` halving.  Iterative-CN over the same ``dt``
  ladder, measured against the *same* reference, must converge to it
  at slope 2 as well (same equation), which upgrades the
  self-convergence into an absolute-order statement, and with an
  error no larger than cnab2's own (measured ~0.2x; orders 1.99 /
  1.95).
- **plane-couette, taylor-couette, pipe** (wall-bounded): both schemes
  against one fine-``dt`` iterative-CN reference of the default
  ``res.consistent_imm`` formulation.  Every slope must reach
  ``DEFAULT_ORDER_MIN``, and iterative-CN must improve both the error
  size and its decay rate over the legacy primitive path, whose
  projection splitting sets its order.  Measured, the error at
  ``dt = 0.01`` and the two orders:

  ==============  ==================  ===================  ===================
  flow            legacy, iterative   default, iterative   default, cnab2
  ==============  ==================  ===================  ===================
  plane-couette   1.3e-2, 0.44, 0.72  6.3e-6, 2.02, 2.08   6.5e-6, 2.01, 2.06
  taylor-couette  4.5e-2, 0.39, 0.64  4.5e-6, 2.02, 2.07   5.4e-6, 2.00, 2.04
  pipe            6.5e-3, 0.66, 0.84  3.9e-5, 2.02, 2.07   5.4e-5, 2.00, 2.02
  ==============  ==================  ===================  ===================

  Each geometry has a time-discretization element of its own.  The
  annulus evaluates the spin coupling at the running corrector iterate
  and recomputes the `$\Phi^n$` wall rows from the carried `$u_\pm$`
  state; both preserve the order only if the corrector converges to the
  fully coupled scheme.  The pipe carries the two difference halves of
  its spin quad `$(\Phi_\pm, \omega_\pm)$` across steps: re-deriving
  them from the velocity every step would hold it at first order at
  this resolution (the ``_cylindrical_stepping`` Design notes).  Its
  default radial grid depends on ``step.scheme``, so the study pins the
  one that both schemes accept (``PIPE_GRID``).  The mean-flow coupling
  (``implicit_mean_coupling``, on by default) is part of every run.

Every wall-bounded run first **relaxes** the random IC: 0.05 time
units at ``dt = 5e-4`` (``set_dt``, no recompile), then its own study
``dt``, the reference included.  The IC's continuity-derived
tangential velocity satisfies the *discrete* constraints only to
truncation, and the first steps project that mismatch out -- an
`$O(\Delta t)$` global error of the IC, not of the scheme.  Started
from the raw IC, the default formulation measures order ~1.2 here
(5.2e-5 at ``dt = 0.01``), an error of the IC and not a projection
splitting; from the relaxed IC it is second order in all three
geometries, and only the legacy path's genuine splitting error keeps
it below.

Every run pins ``step.implicitness = 0.5``, the exact trapezoidal
rule, so the studies measure the schemes' formal order.  The model
default (0.5001) off-centres it to damp the stiffest wall modes, at the
price of a first-order term (``TimeStepping`` docstring), and the
**default-implicitness** study guards that the price stays invisible:
the pipe's default formulation at the model default, against the same
``c = 0.5`` reference, must stay second order and within
``DEFAULT_C_RATIO_MAX`` of the trapezoidal rule's error at every
``dt`` (measured 0.98 / 0.95 / 0.89 of it, orders 2.06 / 2.16).  The
pipe is where that stiff mode is least damped.

Corrector-bearing runs use a tight tolerance (``1e-9``) so
fixed-point error does not pollute the truncation-error measurement,
and every step **asserts** its corrector converged.  An unconverged
or mis-incremented corrector silently degrades a step to first order,
so a Kolmogorov icn error well above cnab2's at equal ``dt`` is
asserted as a regression (the corrector's direct form and its
rationale: ``triply_periodic._correct_component``).

cnab2 self-starts exactly like ``__main__``: prime the AB2 history
with a discarded ``step_cnab2(copy(u0), zeros)`` call, take the first
step with iterative-CN, then chain cnab2 (the steppers donate their
arguments, hence the copies).

**Variable-step (vardt) studies.**  Two further studies drive the
adaptive-dt machinery under a *prescribed* dt sequence (no
controller) through the flow module's ``set_dt`` /
``reset_ab2_kappa`` hooks, sweeping the AB2 step ratio
`$\kappa = \Delta t_n / \Delta t_{n-1}$` through 1/2, 1, and 2 with
an on-device operator rebuild at every change.  Each must fall at
slope ~2 under base-dt halving -- a first-order-in-``dt`` kappa bug
shows up directly here.

- ``kolmogorov-vardt``: the dense dyadic pattern ``(d, d/2, d/2)``
  (a dt change at 2 of every 3 steps; each period sums exactly to
  ``2d``), measured against the fixed-fine-dt reference -- pins the
  kappa-weighted plain-AB2 forcing and the ``ldt_1``/``ildt_2``
  rebuild.
- ``plane-couette-vardt``: four equal-duration blocks
  ``(d, d/2, d, d/2)``, both schemes, against the reference of the
  fixed-``dt`` study: each must stay second order with every error
  below its own fixed-``dt`` one.  Pins ``_cnab2_lbf_core``'s kappa,
  the Hk/IMM rebuild and iterative-CN under a mid-run ``set_dt``.
  Measured at ``dt = 0.01``: iterative-CN 3.9e-6 at orders 2.03 /
  2.12, cnab2 4.1e-6 at 2.01 / 2.09.

One step of the legacy path under both schemes, at a changed ``dt``
included, is compared with a dense solve in ``test_dense_step.py``.

::

    uv run python tests/test_temporal_order.py            # all studies
    uv run python tests/test_temporal_order.py --study kolmogorov
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from _live import run_live
from _one_device import configure

sys.stdout.reconfigure(line_buffering=True)

NX, NY, NZ = 8, 17, 8
NY_PERIODIC = 16
LX, LZ = 5.0, 5.0
SMOOTH, SEED = 0.4, 1
# The wall-normal pair of the random IC, at the model defaults
# (``init.random_wall_smoothness`` / ``random_wall_confinement``).
WALL_SMOOTH, WALL_CONF = 0.4, 0.14

# Fixed horizon; every dt below divides it exactly.
T_END = 0.32
# Kolmogorov (absolute order vs a fine-dt corrector-free cnab2
# reference).
AMP_KOLM = 0.02
DTS_KOLM = [0.004, 0.002, 0.001]
DT_REF = 0.0001  # Kolmogorov cnab2 reference, 3200 steps
# Wall-bounded (absolute order vs a fine-dt iterative-cn reference, 4x
# finer than the last ``DTS_WALL`` entry).
AMP_WALL = 0.1
DTS_WALL = [0.01, 0.005, 0.0025]
DT_WALL_REF = 0.000625

# The wall-bounded IC relaxation (module docstring): N_RELAX
# iterative-CN steps at DT_RELAX, identical in every run of a study,
# reference included, so all start from the same discretely consistent
# state.
DT_RELAX = 5e-4
N_RELAX = 100
# Absolute order the default formulation must reach in every
# wall-bounded geometry, from the relaxed IC (measured ~2.0 in all
# three; module docstring).
DEFAULT_ORDER_MIN = 1.8
# The Crank-Nicolson weight every study pins (the exact trapezoidal
# rule), and the bound on the model default's error relative to it
# (measured at most 0.98 of it; module docstring).
IMPLICITNESS = 0.5
DEFAULT_C_RATIO_MAX = 1.25

# Corrector setup: converge to TOL, assert every corrector-bearing
# step reached TOL_ASSERT.
TOL = 1e-9
TOL_ASSERT = 1e-7

# Accepted slope band for order 2 (log2 error ratio per dt halving).
ORDER_LO, ORDER_HI = 1.6, 2.4
# Kolmogorov iterative-CN error bound, as a multiple of cnab2's at the
# same dt (measured ~0.2x; module docstring).
KOLM_ICN_RATIO = 1.0

STUDIES = [
    "kolmogorov",
    "plane-couette",
    "taylor-couette",
    "pipe",
    "default-implicitness",
    "kolmogorov-vardt",
    "plane-couette-vardt",
]
# The default formulation's least gain over the legacy path: in the
# error at the coarsest dt, and in the smaller order.
WALL_GAIN = {
    "plane-couette": (200.0, 0.3),
    "taylor-couette": (1000.0, 0.0),
    "pipe": (25.0, 0.0),
}
WORKER_SYSTEMS = [
    "kolmogorov",
    "plane-couette",
    "taylor-couette",
    "pipe",
]

FLOW_MODULES = {
    "plane-couette": "dnsjax.flows.wall_bounded.plane_couette",
    "taylor-couette": "dnsjax.flows.wall_bounded.taylor_couette",
    "pipe": "dnsjax.flows.wall_bounded.pipe",
    "kolmogorov": "dnsjax.flows.triply_periodic.monochromatic",
}

# Taylor-Couette control parameters for the annular study.  Internal
# (not public) names: ``geo.lx`` is the axial period, ``res.nx`` the
# axial resolution and ``res.nz`` the azimuthal one.
TC_PHYS = {"re1": 400.0, "re2": -400.0}
TC_GEO = {"eta": 0.5}
PIPE_GRID = "rigged-cgl"


def _worker(
    system: str,
    scheme: str,
    dt: float,
    out: str,
    vardt: bool,
    legacy: bool = False,
    default_implicitness: bool = False,
) -> None:
    """Integrate to ``T_END`` and save the final spectral state.

    With (*system*, *scheme*, *dt*), to *out* (.npy).  With *vardt*,
    step the study's variable ``dt`` sequence via ``set_dt`` (module
    docstring).  *legacy* turns ``res.consistent_imm`` off.  The
    Crank-Nicolson weight is ``IMPLICITNESS`` unless
    *default_implicitness* leaves the model default.
    """
    phys: dict = {"system": system}
    geo: dict = {"lx": LX}
    if system == "taylor-couette":
        # The annulus derives its azimuthal period from ``geo.m0``, so
        # only the axial one (``geo.lx``) is set here.
        phys |= TC_PHYS
        geo |= TC_GEO
    elif system == "pipe":
        phys["re"] = 100.0  # azimuthal period derived from geo.m0 too
        geo["grid_type"] = PIPE_GRID
    else:
        phys["re"] = 100.0
        geo["lz"] = LZ
    configure(
        phys=phys,
        geo=geo,
        res={
            "nx": NX,
            "ny": NY_PERIODIC if system == "kolmogorov" else NY,
            "nz": NZ,
            "fd_order": 4,
            "consistent_imm": not legacy,
        },
        step={
            "scheme": scheme,
            "dt": dt,
            "corrector_tolerance": TOL,
            "max_corrector_iterations": 60,
            **({} if default_implicitness else {"implicitness": IMPLICITNESS}),
        },
    )

    import importlib

    import jax.numpy as jnp

    fmod = importlib.import_module(FLOW_MODULES[system])
    from dnsjax.ic.random_field import generate_random_state

    amp = AMP_KOLM if system == "kolmogorov" else AMP_WALL
    # ICs are physical; the steppers work in the solver basis (the
    # same single crossing ``__main__`` performs), and the saved state
    # is converted **back** -- the study must compare the physical
    # solution, which is the one the scheme's order is a statement
    # about.  (For the surviving `$u_\pm$`/spin bases the map is
    # invertible and well conditioned, so this changes the constant
    # and not the slope; converting back keeps the comparison in the
    # components every other consumer sees.)
    to_solver = getattr(fmod, "to_solver_basis", lambda s: s)
    from_solver = getattr(fmod, "from_solver_basis", lambda s: s)
    state = to_solver(
        generate_random_state(amp, SMOOTH, WALL_SMOOTH, WALL_CONF, SEED)
    )
    if vardt and system == "kolmogorov":
        n_periods = round(T_END / (2 * dt))
        assert abs(2 * dt * n_periods - T_END) < 1e-12
        seq = [dt, dt / 2, dt / 2] * n_periods
    elif vardt:
        # Wall-bounded: four equal-duration blocks (module docstring).
        n_hi = round(T_END / 4 / dt)
        n_lo = 2 * n_hi
        seq = ([dt] * n_hi + [dt / 2] * n_lo) * 2
        assert abs(sum(seq) - T_END) < 1e-12
    else:
        n_steps = round(T_END / dt)
        assert abs(n_steps * dt - T_END) < 1e-12
        seq = [dt] * n_steps

    # (Kolmogorov's cnab2 steps have no corrector and report err = 0.)
    thresh = TOL_ASSERT

    def _converged(err, i: int) -> None:
        assert float(err) <= thresh, (
            f"{system} {scheme} dt={dt}: corrector not converged at "
            f"step {i} (err {float(err):.3e} > {thresh:.1e})"
        )

    if system != "kolmogorov":
        # Relax the IC (DT_RELAX / N_RELAX), then enter the study at
        # its own dt with a clean AB2 ratio.  The periodic projection
        # is algebraically exact, so Kolmogorov needs no relaxation.
        fmod.set_dt(DT_RELAX)
        for i in range(N_RELAX):
            state, err, *_ = fmod.predict_and_fully_correct(state)
            _converged(err, i - N_RELAX)
        fmod.set_dt(dt)
        fmod.reset_ab2_kappa()

    # The dt-change discipline mirrors ``__main__``'s controller:
    # ``set_dt`` before the first step at a new dt (it also sets the
    # AB2 ratio kappa = new/old), ``reset_ab2_kappa`` after exactly
    # one step at the new dt.
    prev_dt = dt
    kappa_pending = False
    if scheme == "cnab2":
        # The __main__ self-start (module docstring).  RHS-shaped seed:
        # every system here has 3 physical components; a pipe state
        # also carries 2 solver slots.
        _, carry, *_ = fmod.step_cnab2(
            jnp.copy(state), jnp.zeros_like(state[:3])
        )
        for i, step_dt in enumerate(seq):
            if step_dt != prev_dt:
                fmod.set_dt(step_dt)
                kappa_pending = True
            elif kappa_pending:
                fmod.reset_ab2_kappa()
                kappa_pending = False
            if i == 0:
                state, err, *_ = fmod.predict_and_fully_correct(state)
            else:
                state, carry, err, *_ = fmod.step_cnab2(state, carry)
            _converged(err, i)
            prev_dt = step_dt
    else:
        for i, step_dt in enumerate(seq):
            if step_dt != prev_dt:
                fmod.set_dt(step_dt)
            state, err, *_ = fmod.predict_and_fully_correct(state)
            _converged(err, i)
            prev_dt = step_dt

    np.save(out, np.asarray(from_solver(state)))


class _Runs:
    """Final states of worker runs, each configuration stepped once."""

    def __init__(self, folder: str) -> None:
        self.folder = Path(folder)

    def state(self, system: str, scheme: str, dt: float, *flags: str) -> Path:
        """The saved state; *flags* are the worker's switches."""
        name = "_".join([system, scheme, repr(dt), *sorted(flags)])
        out = self.folder / f"{name}.npy"
        if not out.exists():
            command = [sys.executable, __file__, "--worker", system]
            command += ["--scheme", scheme, "--dt", repr(dt)]
            command += ["--out", str(out), *(f"--{f}" for f in flags)]
            env = {"NPROC": "1", **os.environ}
            if run_live(command, env=env).returncode != 0:
                raise SystemExit(f"worker failed: {name}")
        return out

    def errors(self, ref: Path, system: str, scheme: str, *flags: str):
        """Relative L2 errors against *ref* over the system's ladder.

        The max-abs norm is dominated by the noisy high-k tail of the
        random IC and hides the asymptotic slope.
        """
        dts = DTS_KOLM if system == "kolmogorov" else DTS_WALL
        with ThreadPoolExecutor(len(dts)) as pool:
            files = pool.map(
                lambda dt: self.state(system, scheme, dt, *flags), dts
            )
            states = [np.load(f) for f in files]
        want = np.load(ref)
        return [
            float(np.linalg.norm(got - want) / np.linalg.norm(want))
            for got in states
        ]

    def wall_ref(self, system: str, *flags: str) -> Path:
        """The fine-``dt`` iterative-CN reference of one formulation."""
        return self.state(system, "iterative-cn", DT_WALL_REF, *flags)


def _orders(errs: list[float], label: str) -> list[float]:
    """The orders of *errs* under ``dt`` halving, printed with them."""
    orders = [np.log2(a / b) for a, b in zip(errs, errs[1:], strict=False)]
    print(
        f"{label}: errors {[f'{e:.3e}' for e in errs]}  "
        f"orders {[f'{o:.2f}' for o in orders]}"
    )
    assert all(e > 1e-12 for e in errs), (
        f"{label}: error at round-off, slope meaningless ({errs})"
    )
    return orders


def _check_orders(errs: list[float], label: str) -> None:
    orders = _orders(errs, label)
    assert all(ORDER_LO <= o <= ORDER_HI for o in orders), (
        f"{label}: temporal order not ~2: {orders}"
    )


def _check_wall_orders(errs: list[float], label: str) -> None:
    orders = _orders(errs, label)
    assert min(orders) >= DEFAULT_ORDER_MIN, (
        f"{label}: not second order: slope {min(orders):.2f} "
        f"< {DEFAULT_ORDER_MIN}"
    )


def _wall_study(runs: _Runs, system: str) -> None:
    """Both schemes' order in the default formulation, and its gain."""
    ref = runs.wall_ref(system)
    icn = runs.errors(ref, system, "iterative-cn")
    _check_wall_orders(icn, f"{system} iterative-cn")
    cnab2 = runs.errors(ref, system, "cnab2")
    _check_wall_orders(cnab2, f"{system} cnab2")
    old_ref = runs.wall_ref(system, "legacy")
    old = runs.errors(old_ref, system, "iterative-cn", "legacy")
    old_order = min(_orders(old, f"{system} legacy iterative-cn"))
    order = min(np.log2(a / b) for a, b in zip(icn, icn[1:], strict=False))
    gain, order_gain = WALL_GAIN[system]
    assert old[0] / icn[0] > gain, (
        f"{system}: the default formulation did not shrink the temporal "
        f"error: {old[0]:.3e} -> {icn[0]:.3e}"
    )
    assert order > old_order + order_gain, (
        f"{system}: the default formulation did not improve the "
        f"convergence rate: {old_order:.2f} -> {order:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default=None)
    parser.add_argument("--worker", choices=WORKER_SYSTEMS, default=None)
    parser.add_argument("--scheme", default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--vardt", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--default-implicitness", action="store_true")
    args = parser.parse_args()

    if args.worker:
        _worker(
            args.worker,
            args.scheme,
            args.dt,
            args.out,
            args.vardt,
            args.legacy,
            args.default_implicitness,
        )
        return

    print(
        "Temporal-order guards: offline, 1 forced CPU device per "
        "(system, scheme, dt) (device-agnostic convergence checks; no "
        "GPU path).",
        flush=True,
    )
    studies = [args.study] if args.study else STUDIES
    with tempfile.TemporaryDirectory() as tmp:
        runs = _Runs(tmp)

        if "kolmogorov" in studies:
            print("=== kolmogorov: both schemes, corrector-free ref ===")
            ref = runs.state("kolmogorov", "cnab2", DT_REF)
            errs = runs.errors(ref, "kolmogorov", "cnab2")
            _check_orders(errs, "kolmogorov cnab2")
            # A plateau would be a wrong-equation offset, a floor a
            # corrector that stops contracting.
            icn = runs.errors(ref, "kolmogorov", "iterative-cn")
            _check_orders(icn, "kolmogorov iterative-cn")
            worst = max(a / b for a, b in zip(icn, errs, strict=True))
            assert worst <= KOLM_ICN_RATIO, (
                f"iterative-cn error {worst:.2f}x cnab2's at matched dt "
                f"(> {KOLM_ICN_RATIO}): iterative-cn {icn}, cnab2 {errs}"
            )

        for system in WALL_GAIN:
            if system in studies:
                print(f"=== {system}: both schemes, and the legacy path ===")
                _wall_study(runs, system)

        if "default-implicitness" in studies:
            print("=== pipe: model-default implicitness vs c = 0.5 ===")
            ref = runs.wall_ref("pipe")
            half = runs.errors(ref, "pipe", "iterative-cn")
            errs = runs.errors(
                ref, "pipe", "iterative-cn", "default-implicitness"
            )
            _check_wall_orders(errs, "pipe at the default implicitness")
            ratios = [d / h for d, h in zip(errs, half, strict=True)]
            print(f"ratios to c = 0.5: {[f'{r:.2f}' for r in ratios]}")
            assert max(ratios) < DEFAULT_C_RATIO_MAX, (
                "model-default implicitness less accurate than the "
                f"trapezoidal rule: error ratios {ratios}"
            )

        if "kolmogorov-vardt" in studies:
            print("=== kolmogorov: cnab2 over a set_dt sequence ===")
            ref = runs.state("kolmogorov", "cnab2", DT_REF)
            errs = runs.errors(ref, "kolmogorov", "cnab2", "vardt")
            _check_orders(errs, "kolmogorov cnab2 vardt")

        if "plane-couette-vardt" in studies:
            # Half the sequence runs at d/2, so an exact second-order
            # rebuild gives (1 + 1/4) / 2 = 0.625 of the fixed-dt error
            # (measured 0.60-0.62); a variable sequence *less* accurate
            # than its own coarser base dt is a rebuild defect.
            print("=== plane-couette: both schemes over a sequence ===")
            ref = runs.wall_ref("plane-couette")
            for scheme in ("iterative-cn", "cnab2"):
                fixed = runs.errors(ref, "plane-couette", scheme)
                errs = runs.errors(ref, "plane-couette", scheme, "vardt")
                _check_wall_orders(errs, f"plane-couette {scheme} vardt")
                ratios = [v / f for v, f in zip(errs, fixed, strict=True)]
                print(f"ratios to fixed dt: {[f'{r:.2f}' for r in ratios]}")
                assert max(ratios) < 1.0, (
                    f"{scheme}: vardt error above the fixed-dt one at the "
                    f"same base dt (ratios {ratios})"
                )

    print("ALL PASSED")


if __name__ == "__main__":
    main()
