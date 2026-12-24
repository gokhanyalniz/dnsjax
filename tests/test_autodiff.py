#!/usr/bin/env python3
r"""Automatic-differentiation guards (offline, in-process workers).

Pins the claim ``docs/differentiability.md`` makes: with an opt-in
fixed corrector count a dnsjax time step admits **reverse-mode**
automatic differentiation, and the gradient is right.

- **Reverse mode works, and matches a finite difference.**  For
  kolmogorov, plane-couette and pipe, under both time-stepping
  schemes, `$\partial E'(u^{n})/\partial u^{0}$` from :func:`jax.grad`
  is compared against a central difference along a random direction.
  This is the whole claim; a gradient that returns an array without
  being the derivative would pass every structural check.
- **The knob is load-bearing.**  The same configuration with the
  dynamic corrector (``step.corrector_iterations = 0``, the default)
  must *fail*, naming ``lax.while_loop``.  Without this row the
  fixed-count rows would pass whether or not the feature did anything.
- **A fixed count is the same integrator when it is long enough.**  A
  step taken with ``corrector_iterations`` well above what the dynamic
  corrector used reproduces the dynamic stepper's state to a tight
  ``corrector_tolerance`` (``1e-12``).
- **A step solved by the GPU kernel has the same derivatives.**  Forward
  mode, reverse mode, a second derivative and a batch of directions of
  two whole steps, for plane Couette flow and the pipe, against the
  portable sweep's.  On a CPU the kernel's own source runs
  (``_gpu_kernels.py``).
- **``solver.gpu_kernel`` selects the sweep.**
  :func:`dnsjax.solvers._kernel` must honour every state of it, and the
  trace-only ``_force_kernel`` override must still win.

The derivatives of one solve, for the operator's factors as well as the
right-hand side, are a property of the solver:
``tests/test_banded_solver.py`` and ``tests/test_banded_kernels.py``.

Each row runs in its own subprocess: the parameter singletons and the
jitted steppers capture their configuration at import and trace time::

    uv run python tests/test_autodiff.py
    uv run python tests/test_autodiff.py --only grad-pipe
"""

from __future__ import annotations

import argparse
import sys

import _gpu_kernels
from _live import report, run_live
from _one_device import configure

sys.stdout.reconfigure(line_buffering=True)

NX, NY, NZ = 8, 17, 8
NY_PERIODIC = 16
LX, LZ = 5.0, 5.0
AMP, SMOOTH, SEED = 0.1, 0.4, 1
WALL_SMOOTH, WALL_CONF = 0.4, 0.14
N_STEPS = 2
#: Fixed count for the differentiable rows.  Above what the dynamic
#: corrector uses at this ``dt`` (1--2 iterations for every flow), so
#: these steps are the converged ones.
N_FIXED = 3
#: Relative agreement demanded of gradient vs central difference.  The
#: floor is the difference itself: a central difference at
#: ``eps = 1e-6`` in double precision is good to about 1e-9.
FD_RTOL = 1e-7
#: Forward against reverse mode, which share every operation.
MODES_RTOL = 1e-10

FLOW_MODULES = {
    "kolmogorov": "dnsjax.flows.triply_periodic.monochromatic",
    "plane-couette": "dnsjax.flows.wall_bounded.plane_couette",
    "pipe": "dnsjax.flows.wall_bounded.pipe",
}
STEPPER_BUILDERS = {
    "plane-couette": (
        "dnsjax.geometries.wall_bounded.cartesian",
        "build_cartesian_stepper",
    ),
}

#: ``(name, system, scheme)`` of the finite-difference-verified rows.
GRAD_ROWS = (
    ("grad-kolmogorov-icn", "kolmogorov", "iterative-cn"),
    ("grad-kolmogorov-cnab2", "kolmogorov", "cnab2"),
    ("grad-plane-couette-icn", "plane-couette", "iterative-cn"),
    ("grad-plane-couette-cnab2", "plane-couette", "cnab2"),
    ("grad-pipe-icn", "pipe", "iterative-cn"),
)
#: ``(name, system, kernel)`` of the rows through a GPU kernel.
KERNEL_ROWS = tuple(
    (f"{kernel}-{system}", system, kernel)
    for kernel in _gpu_kernels.KERNELS
    for system in ("plane-couette", "pipe")
)
OTHER_ROWS = (
    "dynamic-corrector-refused",
    "fixed-matches-dynamic",
    "kernel-selection",
)


def _configure(
    system: str, scheme: str, n_fixed: int, tol: float | None = None
) -> None:
    """Configure JAX and the parameter singletons (1 forced CPU device).

    Must run before importing ``sharding`` or any geometry module.
    """
    periodic = system == "kolmogorov"
    configure(
        phys={"system": system, "re": 100.0},
        geo={"lx": LX} if system == "pipe" else {"lx": LX, "lz": LZ},
        res={
            "nx": NX,
            "ny": NY_PERIODIC if periodic else NY,
            "nz": NZ,
            "fd_order": 4,
        },
        step={
            "scheme": scheme,
            "dt": 0.005,
            "corrector_iterations": n_fixed,
            **({} if tol is None else {"corrector_tolerance": tol}),
        },
    )


def _initial_state():
    """A random divergence-free state for the configured flow."""
    from dnsjax.ic.random_field import generate_random_state

    return generate_random_state(AMP, SMOOTH, WALL_SMOOTH, WALL_CONF, SEED)


def _energy_after_steps(mod, scheme: str):
    """``state -> E'`` after ``N_STEPS`` steps, safe to differentiate.

    The steppers donate their inputs, so a caller keeping its own state
    passes a copy -- otherwise the finite-difference evaluations below
    would consume the array they perturb.
    """
    import jax.numpy as jnp

    # Physical in, physical out, crossing the basis where ``__main__``
    # does: the steppers take the solver state (a pipe's also carries
    # its pass's two spin-quad differences past the velocity).
    to_solver = getattr(mod, "to_solver_basis", lambda x: x)
    from_solver = getattr(mod, "from_solver_basis", lambda x: x)

    def energy(state):
        s = to_solver(jnp.copy(state))
        if scheme == "cnab2":
            # RHS-shaped: 3 physical components in every row.
            carry = jnp.zeros_like(s[:3])
            _, carry, *_ = mod.step_cnab2(jnp.copy(s), carry)
            for _ in range(N_STEPS):
                s, carry, *_ = mod.step_cnab2(s, carry)
        else:
            for _ in range(N_STEPS):
                s, *_ = mod.predict_and_fully_correct(s)
        return mod.get_perturbation_energy(from_solver(s))

    return energy


# ── the rows ─────────────────────────────────────────────────────


def _check_grad(system: str, scheme: str) -> None:
    """``jax.grad`` of the stepped energy, against a central difference."""
    import importlib

    _configure(system, scheme, N_FIXED)

    import jax
    import jax.numpy as jnp

    mod = importlib.import_module(FLOW_MODULES[system])
    energy = _energy_after_steps(mod, scheme)
    s0 = _initial_state()
    g = jax.grad(energy)(s0)
    direction = jax.random.normal(jax.random.key(0), s0.shape, s0.dtype)
    eps = 1e-6
    fd = float(energy(s0 + eps * direction) - energy(s0 - eps * direction))
    fd /= 2 * eps
    # For a real-valued function of a complex input jax.grad returns
    # df/dx - i df/dy, so the derivative along d is Re(sum(g d)).
    ad = float(jnp.real(jnp.sum(g * direction)))
    _, tangent = jax.jvp(energy, (s0,), (direction,))
    forward = float(tangent)
    rel = abs(fd - ad) / max(abs(fd), 1e-300)
    assert abs(fd) > 1e-12, (
        f"{system}/{scheme}: the finite difference is ~0, so the "
        "comparison would pass vacuously; pick another direction"
    )
    assert rel < FD_RTOL, (
        f"{system}/{scheme}: grad {ad:.12e} vs central difference "
        f"{fd:.12e} (rel {rel:.2e})"
    )
    # Both modes differentiate the same program: they agree to round-off.
    modes = abs(forward - ad) / abs(ad)
    assert modes < MODES_RTOL, (
        f"{system}/{scheme}: forward mode {forward:.12e} vs reverse "
        f"{ad:.12e} (rel {modes:.2e})"
    )
    print(
        f"{system}/{scheme}: grad fd={fd:+.9e} ad={ad:+.9e} "
        f"(rel {rel:.1e}), forward against reverse {modes:.1e}"
    )


def _check_dynamic_refused() -> None:
    """The default (dynamic) corrector must *not* differentiate."""
    import importlib

    _configure("plane-couette", "iterative-cn", 0)

    import jax

    mod = importlib.import_module(FLOW_MODULES["plane-couette"])
    energy = _energy_after_steps(mod, "iterative-cn")
    s0 = _initial_state()
    try:
        jax.grad(energy)(s0)
    except Exception as exc:  # noqa: BLE001 - the expected outcome
        assert "while_loop" in str(exc), (
            "the dynamic corrector failed reverse mode for an "
            f"unexpected reason: {type(exc).__name__}: {exc}"
        )
        print(
            "dynamic corrector: jax.grad refused on lax.while_loop, as "
            "it must -- the fixed count is what unlocks it"
        )
        return
    raise AssertionError(
        "jax.grad succeeded with the dynamic corrector: either JAX "
        "gained a while_loop transpose rule (the knob may then be "
        "retired) or this test no longer reaches the corrector"
    )


def _check_fixed_matches_dynamic() -> None:
    """A long enough fixed count is the dynamic corrector's own answer.

    The count is read once when ``make_stepper`` runs, so the second
    stepper is rebuilt after changing it -- the ``_cnab2`` worker's
    ``split_corrector`` idiom.

    Run at a **tight** ``corrector_tolerance`` (also read at trace
    time, so no operator rebuild): at the default 1e-5 and this ``dt``
    the first correction already converges, and the row would compare a
    fixed count against a corrector that never looped -- true, but
    vacuous.  The precondition is asserted rather than assumed.
    """
    import importlib

    _configure("plane-couette", "iterative-cn", 0, tol=1e-12)

    import jax.numpy as jnp

    from dnsjax.parameters import params

    mod = importlib.import_module(FLOW_MODULES["plane-couette"])
    geo_name, builder_name = STEPPER_BUILDERS["plane-couette"]
    builder = getattr(importlib.import_module(geo_name), builder_name)

    s0 = _initial_state()
    dyn, err_dyn, c_dyn, _ = mod.predict_and_fully_correct(jnp.copy(s0))

    params.step.corrector_iterations = int(c_dyn) + 4
    _, fixed_step, _, _, _, _, _ = builder(mod.flow)
    fix, _err, c_fix, _ = fixed_step(jnp.copy(s0))

    assert int(c_dyn) >= 1, (
        "the dynamic corrector converged without looping, so this row "
        "would not compare a fixed count against an iterated one"
    )
    scale = float(jnp.max(jnp.abs(dyn)))
    diff = float(jnp.max(jnp.abs(fix - dyn))) / scale
    assert int(c_fix) == int(c_dyn) + 3, (
        f"fixed stepper ran {int(c_fix)} extra corrections, expected "
        f"{int(c_dyn) + 3}"
    )
    assert diff < params.step.corrector_tolerance, (
        f"fixed count {int(c_dyn) + 4} vs dynamic corrector: states "
        f"differ by {diff:.3e} (rel), tolerance "
        f"{params.step.corrector_tolerance:.1e}"
    )
    print(
        f"fixed n={int(c_dyn) + 4} reproduces the dynamic corrector "
        f"(c={int(c_dyn)}, err={float(err_dyn):.2e}) to {diff:.2e} rel"
    )


def _check_kernel_steps(system: str, kernel: str) -> None:
    """Every derivative of two steps through *kernel*: the portable one."""
    import importlib

    _configure(system, "iterative-cn", N_FIXED)

    import jax
    import jax.numpy as jnp

    import dnsjax.solvers as solvers_mod

    s0 = _initial_state()
    several = jax.random.normal(jax.random.key(0), (3, *s0.shape), s0.dtype)
    results = []
    for path in (_gpu_kernels.portable(), _gpu_kernels.executing(kernel)):
        # The operators are stored for the sweep that reads them, so each
        # path builds the flow, and traces its steps, anew.
        with path:
            name = FLOW_MODULES[system]
            sys.modules.pop(name, None)
            mod = importlib.import_module(name)
            energy = _energy_after_steps(mod, "iterative-cn")

            def along(d, f=energy):
                return jax.jvp(f, (s0,), (d,))[1]

            def twice(d, f=energy):
                return jax.jvp(jax.grad(f), (s0,), (d,))[1]

            results.append(
                {
                    "value": energy(s0),
                    "reverse": jax.grad(energy)(s0),
                    "forward": along(several[0]),
                    "second": twice(several[0]),
                    "batch": jax.vmap(along)(several),
                }
            )
            # The kernel's storage is padded to whole tiles.
            padded = mod.flow.Lk_op.L.shape[-1] % 32 == 0
            assert padded == bool(solvers_mod._kernel())
    portable, ours = results
    assert ours["batch"].shape == (3,)
    for what, want in portable.items():
        assert ours[what].dtype == want.dtype, (what, ours[what].dtype)
        off = float(jnp.max(jnp.abs(ours[what] - want)))
        rel = off / float(jnp.max(jnp.abs(want)))
        assert rel < MODES_RTOL, f"{system}/{kernel}, {what}: off by {rel:.1e}"
        print(f"{system}/{kernel}: {what} right to {rel:.1e}")


def _check_kernel_choice() -> None:
    """``solver.gpu_kernel`` decides the sweep; the test override wins."""
    _configure("plane-couette", "iterative-cn", 0)

    import dnsjax.solvers as solvers_mod
    from dnsjax.parameters import params

    try:
        for platform, kernel, runs in (
            ("cpu", None, None),
            ("tpu", None, None),
            ("cuda", None, "triton"),
            ("rocm", None, "triton"),
            ("rocm", "triton", "triton"),
            ("cuda", "none", None),
            ("cuda", "mosaic", "mosaic"),
        ):
            params.dist.platform = platform
            params.solver.gpu_kernel = kernel
            assert solvers_mod._kernel() == runs, (platform, kernel)
        solvers_mod._force_kernel = "triton"
        assert solvers_mod._kernel() == "triton", (
            "the trace-only override must still win over the parameter, "
            "or the CUDA-lowering guards cannot reach the kernel"
        )
    finally:
        solvers_mod._force_kernel = None
        params.solver.gpu_kernel = None
        params.dist.platform = "cpu"
    print("_kernel: every platform, choice and the override honoured")


WORKERS = {
    "dynamic-corrector-refused": _check_dynamic_refused,
    "fixed-matches-dynamic": _check_fixed_matches_dynamic,
    "kernel-selection": _check_kernel_choice,
}


def main() -> None:
    names = [name for name, _, _ in GRAD_ROWS + KERNEL_ROWS]
    names += OTHER_ROWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=names, default=None)
    parser.add_argument(
        "--only", default=None, help="Run only rows whose name contains this."
    )
    parser.add_argument(
        "--dist.platform",
        dest="platform",
        default="cpu",
        help="cuda: the kernel rows run the compiled kernels",
    )
    args = parser.parse_args()

    if args.worker:
        for name, system, scheme in GRAD_ROWS:
            if name == args.worker:
                _check_grad(system, scheme)
                return
        for name, system, kernel in KERNEL_ROWS:
            if name == args.worker:
                _check_kernel_steps(system, kernel)
                return
        WORKERS[args.worker]()
        return

    print(
        f"Autodiff guards: one {args.platform} device per row "
        "(one solve's derivatives: tests/test_banded_solver.py, "
        "tests/test_banded_kernels.py).",
        flush=True,
    )
    selected = [n for n in names if not args.only or args.only in n]
    if not selected:
        raise SystemExit(f"--only {args.only!r} matched no row")
    passed, failures = 0, []
    for name in selected:
        print(f"=== {name} ===", flush=True)
        cmd = [sys.executable, __file__, "--worker", name]
        result = run_live([*cmd, "--dist.platform", args.platform])
        if result.returncode == 0:
            passed += 1
        else:
            failures.append((name, "worker failed"))
    sys.exit(report(passed, failures))


if __name__ == "__main__":
    main()
