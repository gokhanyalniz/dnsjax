#!/usr/bin/env python3
r"""Curved (toroidal) pipe guards (offline, subprocess per config).

What ``lab/tests/test_dense_step.py`` does not see of this flow: that
script compares its right-hand side, step, statistics and driving with
dense solves.  Each check runs in its own subprocess: the geometry
singletons, `$\kappa$` among them, are captured at import.

``metric``
    The `$m \pm 1$` structure (the defining property of the `$\chi$`
    product): multiplying a single azimuthal mode by `$h$` produces
    exactly `$m$` and `$m \pm 1$`, the neighbours with weight
    `$\kappa r/2$` (`$\kappa/2$` at `$r = 1$`); the shift **truncates**
    rather than wraps at `$|m| = M$`; and the `$1/h$` harmonics the flux read
    contracts with, and the `$1/h^2$` ones
    ``dnsjax.analysis.divergence`` divides by, match their closed
    forms (:func:`dnsjax_lab.harmonics.inverse_metric_harmonics`) to
    machine precision.

``initial``
    The random initial condition meets that toroidal discrete
    continuity to roundoff before the first step
    (``curved_pipe.toroidal_perturbation`` maps the pipe's
    straight-solenoidal draw onto it), and keeps its amplitude in the
    flow's own norm.

``dealias``
    ``phys.curvature_padding`` makes the right-hand side independent of
    the azimuthal grid: one random state's RHS on the padded grid
    matches a reference grid far past it to roundoff, where the 3/2
    rule alone leaves the aliasing of `$1/h^2$` (three grids, one
    subprocess each, compared at the end).

``continuity``
    The stepped state satisfies the **toroidal** discrete divergence.
    Unlike the straight pipe, where the reconstruction makes it
    machine-eps by construction, here it holds at the corrector's fixed
    point, so the residual tracks ``step.corrector_tolerance`` -- which
    is what this check measures, over three decades of it.

``dean``
    The physics, at a Dean number where it is unambiguous: the
    streamwise maximum moves to the **outer** wall, the core flow is
    directed outward and returns along the walls, the solution is
    symmetric about the `$\theta = 0$` plane, and the flux under a
    fixed pressure gradient is *reduced* against the straight pipe.
    The driving inferred from such a state (``_applied_driving``)
    accounts for the measured rate of its mean momentum.

Usage::

    uv run python lab/tests/test_curved_pipe.py
    uv run python lab/tests/test_curved_pipe.py --only metric
"""

import argparse
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import _repo  # noqa: E402, F401 -- the core suite's helpers
from _live import report  # noqa: E402

KAPPA = 0.055  # the shipped default
JOBS = 3  # processes at once
#: Largest RHS gap, relative, between the curvature-padded grid and the
#: reference grid of the dealiasing comparison.
DEALIAS_TOL = 1e-13


# ── in-process workers (one subprocess each) ─────────────────────


def _configure(kappa: float, **over) -> None:
    """Configure JAX and the parameter singletons for one check."""
    import os

    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
    from dnsjax.bootstrap import configure_jax_platform, platform_from_argv
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
    )

    res = {
        "nx": 8,
        "ny": 24,
        "nz": 12,
        "fd_order": 6,
        "double_precision": True,
    }
    res.update(over.pop("res", {}))
    step = {"dt": 0.004, "corrector_tolerance": 1e-12}
    step.update(over.pop("step", {}))
    phys = {
        "system": over.pop("system", "curved-pipe"),
        "re": 200.0,
        "u_grid": 0.0,
    }
    phys.update(over.pop("phys", {}))
    geo = {"lx": 4.0}
    if phys["system"] == "curved-pipe":
        geo["curvature"] = kappa
    geo.update(over.pop("geo", {}))
    update_parameters(
        Parameters(
            dist={"np0": 1, "np1": 1},
            phys=phys,
            geo=geo,
            res=res,
            step=step,
            outs={},
        )
    )
    padded_res.set_padded_resolution(params)
    configure_jax_platform(platform_from_argv())


def _check_metric(kappa: float) -> str:
    r"""The metric products `$h$` and `$1/h$` act on modes exactly."""
    _configure(kappa)
    import dnsjax_lab.flows.wall_bounded.curved_pipe as cp
    import numpy as np
    from dnsjax_lab.harmonics import inverse_metric_harmonics
    from jax import numpy as jnp

    from dnsjax.harmonics import complex_harmonics
    from dnsjax.operators import pad_harmonics
    from dnsjax.parameters import params
    from dnsjax.sharding import sharding

    flow = cp.flow
    m_vals = np.asarray(
        pad_harmonics(
            complex_harmonics(params.res.nz),
            params.res.nz,
            sharding.nz_spec_pad,
        )
    )
    n_true = params.res.nz - 1
    top = params.res.nz // 2 - 1
    rs = np.asarray(flow.rs)
    worst_nb, worst_zero, worst_trunc = 0.0, 0.0, 0.0
    for j in range(n_true):
        one = (
            jnp.zeros((len(rs), len(m_vals), 1), dtype=sharding.complex_type)
            .at[:, j, 0]
            .set(1.0)
        )
        out = np.asarray(flow.chi_mul(one))[:, :, 0]
        for k in range(len(m_vals)):
            want = 0.0
            if k < n_true and abs(int(m_vals[k]) - int(m_vals[j])) == 1:
                want = 0.5  # chi = r cos(theta) -> r/2 on each neighbour
            got = out[:, k] / np.where(rs > 0, rs, 1.0)
            err = float(np.abs(got - want).max())
            if want:
                worst_nb = max(worst_nb, err)
            else:
                worst_zero = max(worst_zero, err)
        # the top mode must LEAVE the set, not wrap to -M
        if int(m_vals[j]) == int(m_vals[top]):
            worst_trunc = float(np.abs(out[:, top + 1]).max())

    # the wall neighbour amplitude, kappa/2 at r = 1
    wall_amp = 0.5 * kappa * rs[-1]

    # exact 1/h and 1/h^2 harmonics vs an FFT of each
    nth = 4096
    th = 2 * np.pi * np.arange(nth) / nth
    err_c = 0.0
    for r in (rs[len(rs) // 3], rs[-1]):
        for power in (1, 2):
            h = 1.0 + kappa * r * np.cos(th)
            num = np.fft.fft(h**-power) / nth
            ana = inverse_metric_harmonics(
                kappa, np.array([r]), np.arange(6), power
            )[0]
            err_c = max(err_c, float(np.abs(num[:6] - ana).max()))

    assert worst_nb < 1e-14, f"neighbour weight off by {worst_nb:.2e}"
    assert worst_zero < 1e-14, f"non-neighbour leakage {worst_zero:.2e}"
    assert worst_trunc == 0.0, f"top mode wrapped: {worst_trunc:.2e}"
    assert err_c < 1e-14, f"1/h^p harmonics off by {err_c:.2e}"
    return (
        f"neighbour {worst_nb:.1e}, leakage {worst_zero:.1e}, "
        f"truncation exact, 1/h^p {err_c:.1e}; kappa/2 at the wall = "
        f"{wall_amp:.6f}"
    )


def _steps(module, state, n: int):
    """Advance *n* steps, copying (the steppers donate)."""
    from jax import numpy as jnp

    for _ in range(n):
        state, err, nc, _aux = module.predict_and_fully_correct(
            jnp.copy(state)
        )
    return state, float(err), int(nc)


def _toroidal_residual(state, kappa: float) -> float:
    r"""Relative toroidal discrete divergence of a solver-basis *state*.

    `$h\,\partial_r(r h w_r) + h\,\partial_\theta(h w_\theta)
    + r\,\partial_s w_s$`, `$r h^2$` times the toroidal divergence, in
    the scheme's radial form, over the largest `$\partial_r(r w_r)$`.
    """
    import dnsjax_lab.flows.wall_bounded.curved_pipe as cp
    from jax import numpy as jnp

    import dnsjax.geometries.wall_bounded._cylindrical_stepping as cs
    from dnsjax.geometries.wall_bounded._base import from_pm_basis
    from dnsjax.geometries.wall_bounded.cylindrical import fourier

    flow = cp.flow
    w = from_pm_basis(state)
    psv = 1 - fourier.m_is_even * 2
    r_col = flow.rs[:, None, None]

    def dr(x):
        return (
            r_col * cs._parity_y_matvec(flow.D1_pos, flow.D1_ghost, x, psv) + x
        )

    def hmul(x):
        return x + kappa * flow.chi_mul(x)

    res = (
        hmul(dr(hmul(w[1])))
        + hmul(1j * fourier.m * hmul(w[2]))
        + r_col * 1j * fourier.kz * w[0]
    )
    scale = float(jnp.abs(dr(w[1])).max())
    return float(jnp.abs(res).max()) / max(scale, 1e-30)


def _check_initial(kappa: float) -> str:
    r"""The random initial condition meets toroidal continuity.

    The straight draw it starts from misses the solver's discrete
    continuity row by `$O(\kappa)$` (reported, for scale).
    """
    _configure(kappa)
    import dnsjax_lab.flows.wall_bounded.curved_pipe as cp
    from dnsjax_lab.flows.wall_bounded.curved_pipe import (
        add_curved_pipe_laminar,
    )
    from jax import numpy as jnp

    from dnsjax.geometries.wall_bounded.cylindrical import fourier
    from dnsjax.ic.random_field import (
        generate_cylindrical,
        generate_random_state,
    )

    amplitude = 0.15
    state = generate_random_state(amplitude, 0.4, 0.4, 0.14, 7)
    rel = _toroidal_residual(cp.to_solver_basis(state), kappa)
    straight = generate_cylindrical(amplitude, 0.4, 0.4, 0.14, 7)
    rel_straight = _toroidal_residual(cp.to_solver_basis(straight), kappa)
    pert = state - add_curved_pipe_laminar(jnp.zeros_like(state))
    norm = float(cp._metric_norm2(pert, fourier, cp.flow)) ** 0.5
    assert rel < 1e-13, f"initial continuity residual {rel:.2e}"
    assert abs(norm - amplitude) < 1e-12 * amplitude, f"amplitude {norm}"
    return (
        f"relative divergence {rel:.1e} (the straight draw: "
        f"{rel_straight:.1e}); amplitude {norm:.6f}"
    )


def _check_continuity(kappa: float, tol: float = 1e-9) -> str:
    r"""A stepped state's toroidal divergence against the tolerance.

    The tolerance is ``step.corrector_tolerance``.
    """
    _configure(kappa, step={"corrector_tolerance": tol})
    import dnsjax_lab.flows.wall_bounded.curved_pipe as cp

    from dnsjax.ic.random_field import generate_random_state

    s, err, _nc = _steps(
        cp,
        cp.to_solver_basis(generate_random_state(0.15, 0.4, 0.4, 0.14, 7)),
        4,
    )
    rel = _toroidal_residual(s, kappa)
    # The defect is read on the corrector iterate, so the residual is
    # bounded by the accepted iterate's distance from the fixed point.
    # Measured: 2.3, 2.1 and 2.4 times the tolerance at 1e-6, 1e-9 and
    # 1e-12 (kappa = 0.055, nr = 24).
    assert rel < 30 * tol, (
        f"continuity residual {rel:.2e} at tolerance {tol:.0e}"
    )
    return f"tol={tol:.0e} err={err:.1e} -> relative divergence {rel:.2e}"


#: ``phys`` overrides per grid of the dealiasing comparison: the 3/2
#: rule alone, the default curvature padding, and a reference grid
#: whose aliasing is far below roundoff (``N - 3M = 3M + 6``).
_DEALIAS_GRIDS = {
    "off": {"curvature_padding": False},
    "on": {},
    "reference": {"curvature_padding": False, "oversampling_factor": 6},
}


def _check_dealias(kappa: float, variant: str, out: str) -> str:
    """One grid of the dealiasing comparison; writes its RHS to *out*."""
    _configure(kappa, phys=_DEALIAS_GRIDS[variant])
    import dnsjax_lab.flows.wall_bounded.curved_pipe as cp
    import numpy as np

    import dnsjax.geometries.wall_bounded._cylindrical_stepping as cs
    from dnsjax.geometries.wall_bounded.cylindrical import fourier
    from dnsjax.ic.random_field import generate_random_state
    from dnsjax.parameters import padded_res

    state = generate_random_state(0.2, 0.4, 0.4, 0.14, 3)
    carried = cp._carried_velocity(state, cp.flow)
    np.save(out, np.asarray(cs._get_rhs(carried, fourier, cp.flow)))
    return f"{variant}: nz_padded = {padded_res.nz_padded}"


def _check_dean(kappa: float) -> str:
    """The structure at a Dean number where it is unambiguous.

    After 60 time units the mean momentum changes at 1e-3 of the driving,
    which the inferred driving has to account for.
    """
    _configure(
        kappa,
        phys={
            "re": 100.0,
            "u_grid": 0.0,
            "driving": "constant_pressure_gradient",
        },
        res={"nx": 4, "ny": 32, "nz": 16},
        step={"dt": 0.01, "corrector_tolerance": 1e-10},
    )
    import dnsjax_lab.flows.wall_bounded.curved_pipe as cp
    import numpy as np
    from jax import numpy as jnp

    from dnsjax.harmonics import complex_harmonics
    from dnsjax.operators import pad_harmonics
    from dnsjax.parameters import params
    from dnsjax.sharding import sharding

    s, err, _nc = _steps(cp, cp.to_solver_basis(cp.init_state()), 6000)

    # The driving a held flux would need, inferred on this state, against
    # the constant one: they differ by the mean momentum's own rate, a
    # centred difference over two steps.  With FORCE_S unset the inference
    # finds what is needed beside the constant already in the RHS.
    after, _, _ = _steps(cp, jnp.array(s), 1)
    last, _, _ = _steps(cp, jnp.array(after), 1)
    applied, cp.FORCE_S = cp.FORCE_S, 0.0
    short = float(cp._applied_driving(after, cp.fourier, cp.flow))
    cp.FORCE_S = applied
    means = [
        2 * np.asarray(cp.flow.y_weights) @ np.asarray(q)[0, :, 0, 0].real
        for q in (s, last)
    ]
    rate = (means[1] - means[0]) / (2 * params.step.dt)
    off = abs(rate + short) / applied
    assert off < 1e-6, f"the inferred driving is off by {off:.1e}"
    u = np.asarray(cp.from_solver_basis(s))
    stats = cp.get_stats(cp.from_solver_basis(s))
    rs = np.asarray(cp.flow.rs)
    nth = 64
    th = 2 * np.pi * np.arange(nth) / nth
    m = np.asarray(
        pad_harmonics(
            complex_harmonics(params.res.nz),
            params.res.nz,
            sharding.nz_spec_pad,
        )
    )
    basis = np.exp(1j * np.outer(th, m))
    us = (basis @ u[0, :, :, 0].T).real.T
    ur = (basis @ u[1, :, :, 0].T).real.T
    i_r, i_th = np.unravel_index(np.argmax(us), us.shape)
    bulk = float(stats["Ub_s"])
    # reflection symmetry about theta = 0 (u_r even, u_theta odd)
    half = nth // 2
    sym = float(np.abs(ur[:, 1:half] - ur[:, -1:-half:-1]).max())
    core = len(rs) // 2
    outward, inward = float(ur[core, 0]), float(ur[core, half])

    assert np.degrees(th[i_th]) < 1.0 or np.degrees(th[i_th]) > 359.0, (
        f"streamwise maximum at theta={np.degrees(th[i_th]):.0f} deg, "
        "not the outer wall"
    )
    assert outward > 0 > inward, (
        f"core flow not outward/inward: {outward:+.3f}/{inward:+.3f}"
    )
    assert bulk < 0.5, f"flux not reduced by curvature: Ub={bulk:.4f}"
    assert sym < 1e-9 * max(float(np.abs(ur).max()), 1e-30) + 1e-14, (
        f"theta-reflection symmetry broken by {sym:.2e}"
    )
    return (
        f"De={params.phys.re * np.sqrt(kappa):.0f}: max u_s at "
        f"r={rs[i_r]:.2f}, theta={np.degrees(th[i_th]):.0f} deg (outer "
        f"wall); core u_r {outward:+.3f} out / {inward:+.3f} in; "
        f"Ub={bulk:.4f} < 0.5; symmetry {sym:.1e}; inferred driving "
        f"off by {off:.1e} at a rate of {rate / applied:.1e}"
    )


# ── driver ───────────────────────────────────────────────────────

WORKERS = {
    "metric": lambda a: _check_metric(a.kappa),
    "initial": lambda a: _check_initial(a.kappa),
    "continuity": lambda a: _check_continuity(a.kappa, a.tol),
    "dealias": lambda a: _check_dealias(a.kappa, a.variant, a.out),
    "dean": lambda a: _check_dean(a.kappa),
}

#: ``(label, check, extra worker args)``, cheapest first.
CASES: list[tuple[str, str, list[str]]] = [
    ("metric coupling", "metric", []),
    ("initial continuity", "initial", []),
    ("dealiasing grid: 3/2 rule", "dealias", ["--variant", "off"]),
    ("dealiasing grid: curvature padding", "dealias", ["--variant", "on"]),
    ("dealiasing grid: reference", "dealias", ["--variant", "reference"]),
    ("continuity @ 1e-6", "continuity", ["--tol", "1e-6"]),
    ("continuity @ 1e-9", "continuity", ["--tol", "1e-9"]),
    ("continuity @ 1e-12", "continuity", ["--tol", "1e-12"]),
    ("Dean structure", "dean", []),
]


def _run_case(case: tuple[str, str, list[str]], kappa: float, tmp: str):
    """One case in its own process: ``(label, passed, last line)``."""
    label, check, extra = case
    args = [sys.executable, __file__, "--worker", check]
    args += ["--kappa", str(kappa), *extra]
    if check == "dealias":
        args += ["--out", f"{tmp}/{check}-{extra[-1]}.npy"]
    proc = subprocess.run(args, capture_output=True, text=True)
    lines = (proc.stdout + proc.stderr).strip().splitlines()
    note = lines[-1] if lines else "(no output)"
    ok = proc.returncode == 0
    print(f"  {'PASS' if ok else 'FAIL'}  {label}: {note}", flush=True)
    return label, ok, note


def main(only: str | None, kappa: float) -> int:
    cases = [c for c in CASES if not only or only in c[0] or only == c[1]]
    if not cases:
        print(f"--only {only}: no such case or check", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        with ThreadPoolExecutor(JOBS) as pool:
            done = list(pool.map(lambda c: _run_case(c, kappa, tmp), cases))
        passed = sum(ok for _, ok, _ in done)
        failures = [(label, note) for label, ok, note in done if not ok]
        # the dealiasing comparison needs all three grids
        grids = {v: Path(f"{tmp}/dealias-{v}.npy") for v in _DEALIAS_GRIDS}
        if all(p.exists() for p in grids.values()):
            import numpy as np

            rhs = {v: np.load(p) for v, p in grids.items()}
            ref = rhs["reference"]

            def gap(v: str) -> float:
                return float(np.abs(rhs[v] - ref).max() / np.abs(ref).max())

            # Without the padding the error must show, or the state holds
            # nothing for it to remove.
            ok = gap("on") < DEALIAS_TOL and gap("off") > 1e-9
            print(
                f"  {'PASS' if ok else 'FAIL'}  dealiasing: RHS vs the "
                f"reference grid {gap('on'):.1e} with the curvature "
                f"padding, {gap('off'):.1e} with the 3/2 rule alone"
            )
            passed += ok
            if not ok:
                gaps = f"{gap('on'):.2e} on, {gap('off'):.2e} off"
                failures.append(("dealiasing", gaps))
    return report(passed, failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--only")
    parser.add_argument("--kappa", type=float, default=KAPPA)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--out", default="")
    parser.add_argument("--variant", default="on")
    args = parser.parse_args()
    if args.worker:
        print(WORKERS[args.worker](args))
    else:
        sys.exit(main(args.only, args.kappa))
