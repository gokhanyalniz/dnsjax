#!/usr/bin/env python3
r"""Forms of the mean mode's force, compared on wall-normal grids of any size.

The mean (`$k_x = k_z = 0$`) mode of the momentum equation is driven by
the wall-normal divergence of the Reynolds stresses
`$\tau_i = \sum_{\mathbf{k}\neq 0}\mathrm{Re}(v_{\mathbf{k}}^*
u_{i,\mathbf{k}})$`.  The solver takes that force from the mean mode of
its rotational self-advection.  On a grid too coarse for the flow, the
runs of the :mod:`dnsjax.geometries.wall_bounded._base` Design notes
("The base-flow coupling's form", *Under-resolution*) blow up with it.
This script steps the same flow with the force, and the coupling to the
mean, formed in other ways, and measures what each costs in accuracy.

``ensemble`` runs every ``--forms`` entry from every ``--seeds`` entry,
one single-threaded process each, ``--jobs`` at once, and prints whether
the run reached ``--t-end`` and its mean dissipation over
``t >= --t-average``, relative to the laminar one.  A run fails where the
solver's own would stop: at the first step whose corrector error is above
``step.corrector_tolerance`` or not finite.  The forms:

- ``solver`` -- the solver's right-hand side, unchanged;
- ``no-bulk`` -- the same less the bulk of the mean streamwise and
  spanwise force, the residual `$b$` of ``mean_mode_residual.py``
  (plane Poiseuille only);
- ``rotational`` -- the base-flow coupling in the rotational form, inside
  the physical product;
- ``split`` -- the convective coupling to the instantaneous mean
  `$\mathbf{U} + \bar{\mathbf{u}}'$`, the physical product holding the
  fluctuations alone;
- ``adjoint`` and ``split-adjoint`` -- ``solver`` and ``split`` with the
  mean force `$W^{-1} D_1^T W \tau_i$`, the weighted adjoint of the
  derivative that forms the mean shear (`$W^{-1}(D_1 - 1/r)^T W
  \tau_\theta$` for the annulus's azimuthal component).  Its bulk
  vanishes identically, `$D_1$` annihilating a constant (its torque
  likewise, `$(D_1 - 1/r)\,r = 0$`), and its work on the mean is minus the
  mean shear's production, as in the continuum.  ``--stress-order`` takes
  the `$D_1$` of this force alone at another finite-difference order.

The configurations are :data:`FLOWS`; ``--ny`` sets the wall-normal size.

``accuracy`` steps nothing.  For a smooth stress it prints the largest
interior error of the force from the direct derivative and from the
adjoint one and, for the channel and the pipe, the error of the mean
profile each drives, over grid types and sizes.

Usage::

    uv run python lab/scripts/diagnostics/mean_stress_forms.py accuracy
    uv run python lab/scripts/diagnostics/mean_stress_forms.py ensemble \
        --ny 33 --seeds 1 2 3 4 5 6 --forms solver no-bulk rotational adjoint
    uv run python lab/scripts/diagnostics/mean_stress_forms.py ensemble \
        --flow taylor-couette --ny 25 --t-end 40 --seeds 1 2 3 4

A channel run at ``ny = 33`` to `$t = 60$` takes some twenty seconds on a
laptop core, a Taylor-Couette one at ``nr = 25`` to `$t = 40$` some
eighty.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

FORMS = (
    "solver",
    "no-bulk",
    "rotational",
    "split",
    "adjoint",
    "split-adjoint",
)

#: The configurations of the ``_base`` Design notes' *Under-resolution*
#: entry, by internal parameter names: the parameter sections, the
#: amplitude of the random initial condition and the horizon.
FLOWS: dict[str, dict[str, Any]] = {
    "plane-poiseuille": {
        "phys": {"re": 3000.0, "driving": "constant_bulk_velocity"},
        "geo": {"lx": 2.0, "lz": 0.8},
        "res": {"nx": 16, "nz": 16, "fd_order": 8},
        "dt": 0.01,
        "amplitude": 0.2,
        "t_end": 60.0,
    },
    "taylor-couette": {
        "phys": {"re1": 3000.0, "re2": 0.0},
        "geo": {"eta": 0.714, "m0": 10, "lx": 2.0944},
        "res": {"nx": 32, "nz": 32, "fd_order": 8},
        "dt": 0.005,
        "amplitude": 0.1,
        "t_end": 100.0,
    },
}


# ── The forms ────────────────────────────────────────────────────────


def _patched_rhs(form: str, gmod: Any, flow: Any, order: int | None) -> Any:
    """A ``_get_rhs_core`` that forms the mean force as *form* says.

    One device only: the mean mode is read and written by its index.
    """
    import jax.numpy as jnp
    import numpy as np

    from dnsjax.fd import build_diff_matrices
    from dnsjax.geometries.wall_bounded import _base as b
    from dnsjax.operators import phys_to_spec_2d, spec_to_phys_2d
    from dnsjax.rhs import get_nonlin

    solver_rhs = gmod._get_rhs_core
    if form == "solver":
        return solver_rhs
    annular = hasattr(flow, "inv_r")
    w = flow.y_weights
    d1 = flow.D1.dense
    d1_stress = d1
    if order is not None:
        nodes = flow.rs if annular else flow.ys
        d1_stress = jnp.asarray(
            build_diff_matrices(np.asarray(nodes), order)[0]
        )

    def mean_shear_curl(m: Any) -> Any:
        """The curl of the mean profile *m*, shaped ``(3, Ny)``."""
        d = (d1 @ m.T).T
        d2 = d[2] + flow.inv_r * m[2] if annular else d[2]
        return jnp.stack([d2, jnp.zeros_like(m[0]), -d[0]])

    def set_mean(rhs: Any, n0: Any, n2: Any) -> Any:
        """Write the horizontal mean force (solver basis on the annulus)."""
        rhs = rhs.at[0, :, 0, 0].set(n0)
        if annular:
            return rhs.at[1, :, 0, 0].set(1j * n2).at[2, :, 0, 0].set(-1j * n2)
        return rhs.at[2, :, 0, 0].set(n2)

    def adjoint(tau: Any) -> Any:
        return d1_stress.T @ (w * tau) / w

    def rhs_fn(state, fourier_, flow_, measure_fn=None):
        if measure_fn is not None:
            raise NotImplementedError("the unmeasured step only")
        u = b.from_pm_basis(state) if annular else state
        to_solver = b.to_pm_basis if annular else (lambda s: s)
        inv_r = flow_.inv_r[:, None, None] if annular else None
        k0 = fourier_.kz if annular else fourier_.kx
        k2 = fourier_.m * inv_r if annular else fourier_.kz
        frame = b.frame_term(state, k0)

        def product(field, base=None, curl=None, shear=None):
            return get_nonlin(
                field,
                base,
                curl,
                spec_to_phys_2d,
                phys_to_spec_2d,
                lambda s: gmod._curl_fn(s, fourier_, flow_),
                base_shear=shear,
            )

        if form == "rotational":
            rhs = to_solver(product(u, flow_.base_flow, flow_.curl_base_flow))
            return rhs if frame is None else rhs + frame
        if form.startswith("split"):
            mean = u[:, :, 0, 0].real
            base = flow_.base_flow + mean[:, :, None, None]
            curl = (
                flow_.curl_base_flow + mean_shear_curl(mean)[..., None, None]
            )
            fluct = jnp.where(fourier_.mean_mask, 0.0, state)
            shear = (
                b.base_shear(base, curl, inv_r)
                if annular
                else b.base_shear(base, curl)
            )
            rhs = to_solver(
                product(jnp.where(fourier_.mean_mask, 0.0, u), shear=shear)
            )
            rhs = b.add_base_advection(rhs, fluct, base, k0, k2, frame)
        else:
            rhs = solver_rhs(state, fourier_, flow_, None)
        if form == "no-bulk":
            n0, n2 = rhs[0, :, 0, 0], rhs[2, :, 0, 0]
            rhs = set_mean(rhs, n0 - w @ n0 / w.sum(), n2 - w @ n2 / w.sum())
        if form.endswith("adjoint"):
            # The mean wall-normal velocity vanishes, so the mean mode
            # adds nothing to the sum.
            tau = jnp.sum(
                (jnp.conj(u[1]) * u * fourier_.k_metric).real, axis=(2, 3)
            )
            n2 = adjoint(tau[2])
            if annular:
                n2 = n2 - flow_.inv_r * tau[2]
            rhs = set_mean(rhs, adjoint(tau[0]), n2)
        return rhs

    return rhs_fn


# ── One run ──────────────────────────────────────────────────────────


def _configure(
    system: str, ny: int, seed: int = 1, driving: str | None = None
) -> dict[str, Any]:
    """Set the parameter singletons and JAX up for one run; its preset."""
    from dnsjax.bootstrap import configure_jax_platform
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    case = FLOWS[system]
    phys = {"system": system, **case["phys"]}
    if driving is not None:
        phys["driving"] = driving
    update_parameters(
        Parameters(
            dist={"np0": 1, "np1": 1},
            phys=phys,
            geo=case["geo"],
            res={**case["res"], "ny": ny, "double_precision": True},
            step={"dt": case["dt"]},
            init={
                "random_amplitude": case["amplitude"],
                "random_seed": seed,
            },
            outs={},
        )
    )
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform("cpu")
    return case


def _worker(args: argparse.Namespace) -> int:
    """Step one form from one seed; print one ``RESULT`` line."""
    form, seed = args.forms[0], args.seeds[0]
    case = _configure(args.flow, args.ny, seed, args.driving)

    import importlib

    import jax.numpy as jnp
    import numpy as np

    from dnsjax.flows.registry import spec_for
    from dnsjax.parameters import params

    spec = spec_for(args.flow)
    fmod = importlib.import_module(spec.flow_module)
    gmod = importlib.import_module(
        f"dnsjax.geometries.wall_bounded.{spec.geometry}"
    )
    # ``_get_rhs`` reads the module's ``_get_rhs_core`` when the step is
    # first traced, which is after this line.
    gmod._get_rhs_core = _patched_rhs(form, gmod, fmod.flow, args.stress_order)

    init = params.init
    state = fmod.init_random_state(
        init.random_amplitude,
        init.random_smoothness,
        init.random_wall_smoothness,
        init.random_wall_confinement,
        seed,
    )
    state = getattr(fmod, "to_solver_basis", lambda s: s)(state)
    d_laminar = float(fmod.get_stats(jnp.zeros_like(state))["D"])
    dt, every = case["dt"], round(1.0 / case["dt"])
    t_end = args.t_end if args.t_end is not None else case["t_end"]
    tol = params.step.corrector_tolerance
    samples: list[float] = []
    label = f"{form:13s} ny={args.ny} seed={seed}"
    for i in range(1, round(t_end / dt) + 1):
        state, err, _, _ = fmod.predict_and_fully_correct(state)
        if not float(err) <= tol:
            print(f"RESULT {label}  fails at t = {i * dt:.1f}", flush=True)
            return 0
        if i % every == 0 and i * dt >= args.t_average:
            samples.append(float(fmod.get_stats(state)["D"]) / d_laminar)
    mean = f"{np.mean(samples):.2f}" if samples else "-"
    print(f"RESULT {label}  reaches t = {t_end:g}, D/D_lam = {mean}")
    return 0


def _ensemble(args: argparse.Namespace) -> int:
    """Launch one worker per form and seed, *args.jobs* at once."""
    poiseuille = args.flow == "plane-poiseuille"
    if args.forms is None:
        args.forms = [f for f in FORMS if poiseuille or f != "no-bulk"]
    if not poiseuille:
        if "no-bulk" in args.forms:
            raise SystemExit("the no-bulk form is plane Poiseuille's")
        if args.driving is not None:
            raise SystemExit("--driving is plane Poiseuille's")
    env = dict(os.environ)
    # One thread per worker (``bootstrap.pin_cpu_threads``'s two settings;
    # ``configure_jax_platform`` pins nothing).
    env["NPROC"] = "1"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    env["DNSJAX_QUIET_STARTUP"] = "1"

    def run(job: tuple[str, int]) -> bool:
        form, seed = job
        cmd = [sys.executable, __file__, "ensemble", "--worker"]
        cmd += ["--flow", args.flow, "--ny", str(args.ny)]
        cmd += ["--forms", form, "--seeds", str(seed)]
        cmd += ["--t-average", str(args.t_average)]
        for flag in ("t_end", "stress_order", "driving"):
            value = getattr(args, flag)
            if value is not None:
                cmd += [f"--{flag.replace('_', '-')}", str(value)]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        lines = [x for x in proc.stdout.splitlines() if x.startswith("RESULT")]
        if proc.returncode or not lines:
            print(f"{form} seed={seed}: exit {proc.returncode}")
            print(proc.stderr[-2000:], flush=True)
            return False
        print(lines[0].removeprefix("RESULT "), flush=True)
        return True

    jobs = [(f, s) for f in args.forms for s in args.seeds]
    with ThreadPoolExecutor(args.jobs) as pool:
        return 0 if all(list(pool.map(run, jobs))) else 1


# ── Accuracy ─────────────────────────────────────────────────────────


def _accuracy(args: argparse.Namespace) -> int:
    """Errors of the direct and the adjoint force, per grid."""
    _configure("plane-poiseuille", 33)

    import numpy as np
    from numpy.polynomial import chebyshev as cheb

    from dnsjax.geometries.wall_bounded.annular import build_annular_grid
    from dnsjax.geometries.wall_bounded.cartesian import build_cartesian_grid
    from dnsjax.geometries.wall_bounded.cylindrical import (
        build_cylindrical_grid,
    )

    p = args.fd_order

    def arrays(grid):
        return [np.asarray(a) for a in grid]

    def worst(a, exact, rows=slice(1, -1)):
        return np.abs(a - exact)[rows].max() / np.abs(exact).max()

    def profile_error(op, force, exact, walls):
        op, force = np.array(op), np.array(force)
        for j in walls:
            op[j] = 0.0
            op[j, j], force[j] = 1.0, 0.0
        u = np.linalg.solve(op, force)
        return np.abs(u - exact).max() / np.abs(exact).max()

    def tau(y):
        return (1 - y**2) ** 3 * np.sin(6 * y + 0.4)

    def dtau(y):
        return (1 - y**2) ** 2 * (
            6 * (1 - y**2) * np.cos(6 * y + 0.4) - 6 * y * np.sin(6 * y + 0.4)
        )

    # The channel: D2 U = -tau', U = 0 at the walls.
    series = cheb.Chebyshev.interpolate(tau, 60).integ()
    slope = (series(1.0) - series(-1.0)) / 2
    print(f"fd_order = {p}; relative errors, adjoint / direct")
    for grid in ("cgl", "tanh"):
        for n in args.ny:
            y, d1, d2, w = arrays(build_cartesian_grid(n, p, None, grid, 1.5))
            u = -(series(y) - series(-1.0) - slope * (y + 1))
            adj, direct = d1.T @ (w * tau(y)) / w, -(d1 @ tau(y))
            print(
                f"channel {grid:10s} ny={n:4d}  force "
                f"{worst(adj, -dtau(y)):.1e} / {worst(direct, -dtau(y)):.1e}"
                f"  profile {profile_error(d2, adj, u, (0, -1)):.1e} / "
                f"{profile_error(d2, direct, u, (0, -1)):.1e}"
            )
    # The annulus's azimuthal force on r in [1, 2]: -(tau' + 2 tau / r).
    for n in args.ny:
        r, d1, _, w, inv_r = arrays(
            build_annular_grid(n, p, None, None, 1.5, r_inner=1.0, r_outer=2.0)
        )
        s = 2 * r - 3
        exact = -(2 * dtau(s) + 2 * tau(s) * inv_r)
        adj = (d1 - np.diag(inv_r)).T @ (w * tau(s)) / w
        direct = -(d1 @ tau(s) + 2 * tau(s) * inv_r)
        print(
            f"annulus cgl        nr={n:4d}  force {worst(adj, exact):.1e} / "
            f"{worst(direct, exact):.1e}"
        )

    # The pipe's axial force, tau = r g(r) odd in r: -(2 g + r g').
    def g(r):
        return (1 - r**2) ** 3 * np.cos(5 * r**2)

    def dg(r):
        return (
            -2
            * r
            * (1 - r**2) ** 2
            * (3 * np.cos(5 * r**2) + 5 * (1 - r**2) * np.sin(5 * r**2))
        )

    series_p = cheb.Chebyshev.interpolate(lambda r: r * g(r), 80).integ()
    for grid in ("half-cgl", "rigged-cgl", "half-tanh"):
        for n in args.ny:
            r, d_even, d_odd, _, w, _, inv_r = arrays(
                build_cylindrical_grid(n, p, None, grid, 1.5)
            )
            exact = -(2 * g(r) + r * dg(r))
            adj = d_even.T @ (w * r * g(r)) / w
            direct = -(d_odd @ (r * g(r)) + g(r))
            op = d_odd @ d_even + inv_r[:, None] * d_even
            u = series_p(1.0) - series_p(r)
            axis = slice(0, n // 4)
            print(
                f"pipe    {grid:10s} nr={n:4d}  force near the axis "
                f"{worst(adj, exact, axis):.1e} / "
                f"{worst(direct, exact, axis):.1e}"
                f"  profile {profile_error(op, adj, u, (-1,)):.1e} / "
                f"{profile_error(op, direct, u, (-1,)):.1e}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)
    en = sub.add_parser("ensemble", help="step every form from every seed")
    en.add_argument("--flow", choices=FLOWS, default="plane-poiseuille")
    en.add_argument("--ny", type=int, default=33, help="wall-normal points")
    en.add_argument(
        "--forms",
        nargs="+",
        choices=FORMS,
        default=None,
        help="default: every form the flow has",
    )
    en.add_argument("--seeds", type=int, nargs="+", default=[1])
    en.add_argument("--t-end", type=float, default=None)
    en.add_argument("--t-average", type=float, default=20.0)
    en.add_argument("--stress-order", type=int, default=None)
    en.add_argument(
        "--driving",
        choices=("constant_bulk_velocity", "constant_pressure_gradient"),
        default=None,
    )
    en.add_argument("--jobs", type=int, default=4)
    en.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ac = sub.add_parser("accuracy", help="errors of the mean force")
    ac.add_argument("--fd-order", type=int, default=8)
    ac.add_argument("--ny", type=int, nargs="+", default=[33, 49, 65, 97])
    args = ap.parse_args(argv)
    if args.command == "accuracy":
        return _accuracy(args)
    return _worker(args) if args.worker else _ensemble(args)


if __name__ == "__main__":
    sys.exit(main())
