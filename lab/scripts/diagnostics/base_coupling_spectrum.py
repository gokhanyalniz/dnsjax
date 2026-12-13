#!/usr/bin/env python3
r"""The base-flow coupling's spectrum at streamwise-independent modes.

At a streamwise-independent mode (`$k_x = 0$`; the pipe's `$\alpha =
0$`) the continuum linear operator's spectrum does not depend on a
parallel base flow `$\mathbf{U}(y)$`.  This script measures how far
each discrete form of the coupling keeps that; the argument, the
measurements and their parameters are the "base-flow coupling's form"
entry of the :mod:`dnsjax.geometries.wall_bounded._base` Design notes.

What this prints, for each selected mode and each ``--coupling``:

- ``G_max`` and ``t_opt`` at the flow's laminar profile, and the
  leading ``--n-eig`` eigenvalues, from the transient-growth driver's
  own pipeline (:func:`dnsjax.analysis.transient_growth._linear_step`,
  ``_build_propagators``, ``_analyze_mode``);
- at a streamwise-independent mode, each eigenvalue's relative
  departure from the same step's spectrum at `$\mathbf{U} = 0$` (the
  profile-independence criterion; the plane-channel closed forms are
  checked by ``tests/test_transient_growth.py``), on every system but
  Taylor-Couette, which has no such criterion (:data:`SYSTEMS`): there
  the eigenvalues are printed whole, for comparison with an independent
  solve (``tests/_transient_growth.ccf_spectrum``);
- the departure of every coupling's ``G_max``, spectrum and
  propagator (``max|Phi - Phi_first|``, absolute, the propagators of
  one probe step) from the first one listed.

``--coupling`` selects the base-flow coupling of the probe step:

- ``convective`` -- the solver's own ``_l_bf``,
  `$-(\mathbf{U}\cdot\nabla)\mathbf{u}' - (\mathbf{u}'\cdot\nabla)
  \mathbf{U}$`, pointwise in `$y$` (the default);
- ``rotational`` -- `$\mathbf{u}'\times\nabla\times\mathbf{U} +
  \mathbf{U}\times\boldsymbol{\omega}'$`, built here from
  :func:`~dnsjax.geometries.wall_bounded._base.base_flow_coupling` and
  the geometry's curl;
- ``exact-gradient`` -- the rotational coupling with its wall-normal
  gradient part formed as the discrete gradient `$D_1(\mathbf{U}\cdot
  \mathbf{u}')$`: the convective one plus the discrete gradient
  `$G q = (\mathrm{i}k_0 q, D_1 q, \mathrm{i}k_2 q)$`,
  `$q = \mathbf{U}\cdot\mathbf{u}'$`, which the pressure elimination
  annihilates.

The last two differ from the first by a gradient in the continuum.  All
three are built for every system, the pipe's with its parity-reduced
`$D_1$`, the annulus's with its plain one, and the moving-frame term as
the solver adds it.  The driver forces ``step.implicit_mean_coupling``
off, so none carries a mean-flow part.

One process runs one configuration (the resolution is captured in the
geometry singletons); the parameters go through the driver's own
surface, so every ``--phys.*`` / ``--res.*`` / ``--geo.*`` / ``--tg.*``
flag of ``python -m dnsjax.analysis.transient_growth`` applies, with
``--tg.modes`` defaulting here to ``"1,0"``.  CPU, double precision,
one device.

Usage::

    uv run python lab/scripts/diagnostics/base_coupling_spectrum.py \
        --phys.system plane-poiseuille --phys.re 1000 --res.ny 80 \
        --res.nx 4 --res.nz 4 --res.fd_order 6 --geo.lz 3.064968 \
        --tg.t_max 150 --coupling convective rotational exact-gradient
    uv run python lab/scripts/diagnostics/base_coupling_spectrum.py \
        --phys.system pipe --phys.re 3000 --res.nr 72 --res.nz 4 \
        --res.ntheta 4 --res.fd_order 6 --geo.lz 12.566 --tg.t_max 300 \
        --coupling convective rotational
    uv run python lab/scripts/diagnostics/base_coupling_spectrum.py \
        --phys.system taylor-couette --phys.re1 591 --phys.re2 -2588 \
        --geo.eta 0.881 --res.nr 64 --res.nz 4 --res.ntheta 22 \
        --res.fd_order 8 --geo.lz 3.146312 --tg.modes 10,1 \
        --tg.t_max 40 --coupling convective rotational
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

#: The systems this script runs.
SYSTEMS = ("plane-couette", "plane-poiseuille", "pipe", "taylor-couette")
#: Those whose streamwise-independent spectrum is profile-independent in
#: the continuum (Taylor-Couette's axisymmetric modes couple both ways
#: through the centrifugal term, so it has no such criterion).
PROFILE_INDEPENDENT = ("plane-couette", "plane-poiseuille", "pipe")
COUPLINGS = ("convective", "rotational", "exact-gradient")


def _parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """This script's flags; everything else is the driver's surface."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Other flags: python -m dnsjax.analysis.transient_growth",
    )
    ap.add_argument(
        "--coupling",
        nargs="+",
        choices=COUPLINGS,
        default=["convective"],
        help="probe-step couplings to compare (default: convective)",
    )
    ap.add_argument(
        "--n-eig",
        type=int,
        default=6,
        help="leading eigenvalues printed per mode (default 6)",
    )
    args, rest = ap.parse_known_args(argv)
    if not any(a.split("=")[0] == "--tg.modes" for a in rest):
        rest += ["--tg.modes", "1,0"]
    return args, rest


def _family(fourier_: Any, flow_: Any, family: str) -> SimpleNamespace:
    r"""The family's pieces the rebuilt couplings need.

    The wavenumbers along components 0 and 2 (Cartesian `$k_x$`,
    `$k_z$`; cylindrical and annular the axial `$k_z$` and `$m/r$`),
    `$1/r$`, the geometry's `$D_1$` (``d1(x, sign)``, the pipe's
    parity-reduced one with *sign* the field's parity, which the other
    two ignore) with the parity of component 0, and the maps between
    the solver basis and the physical triad.  *family* is the
    transient-growth driver's (``cartesian``, ``cylindrical`` or
    ``annular``).  Reads the traced *fourier_* / *flow_* only.
    """
    from dnsjax.geometries.wall_bounded._base import (
        apply_y_matrix,
        from_pm_basis,
        to_pm_basis,
    )

    if family == "cartesian":
        return SimpleNamespace(
            k0=fourier_.kx,
            k2=fourier_.kz,
            inv_r=None,
            d1=lambda x, sign: apply_y_matrix(flow_.D1, x),
            sign0=None,
            to_physical=lambda s: s,
            to_solver=lambda s: s,
            velocity=lambda s: s,
        )
    inv_r = flow_.inv_r[:, None, None]
    if family == "annular":
        return SimpleNamespace(
            k0=fourier_.kz,
            k2=fourier_.m * inv_r,
            inv_r=inv_r,
            d1=lambda x, sign: apply_y_matrix(flow_.D1, x),
            sign0=None,
            to_physical=from_pm_basis,
            to_solver=to_pm_basis,
            velocity=lambda s: s,
        )
    from dnsjax.geometries.wall_bounded._cylindrical_stepping import (
        _parity_y_matvec,
    )

    even = fourier_.m_is_even * 2 - 1  # (-1)^m: u_z and q
    return SimpleNamespace(
        k0=fourier_.kz,
        k2=fourier_.m * inv_r,
        inv_r=inv_r,
        d1=lambda x, sign: _parity_y_matvec(
            flow_.D1_pos, flow_.D1_ghost, x, sign
        ),
        sign0=even,
        to_physical=from_pm_basis,
        to_solver=to_pm_basis,
        velocity=lambda s: s[:3],
    )


def _gradient(u: Any, flow_: Any, fam: SimpleNamespace) -> Any:
    r"""The discrete gradient `$G q$` of a physical-triad field *u*.

    `$q = U_0 u_0 + U_2 u_2$` and `$G q = (\mathrm{i}k_0 q, D_1 q,
    \mathrm{i}k_2 q)$`, which the pressure elimination annihilates.
    """
    import jax.numpy as jnp

    U = flow_.base_flow
    q = U[0] * u[0] + U[2] * u[2]
    return jnp.array([1j * fam.k0 * q, fam.d1(q, fam.sign0), 1j * fam.k2 * q])


def _rebuilt_couplings(gmod: Any, family: str) -> dict[str, Any]:
    r"""The two non-solver couplings, as ``_l_bf``-shaped callables.

    Each takes the solver-basis state the probe step carries (the pipe's
    with its trailing slots) and returns a solver-basis RHS, the
    moving-frame term added as the solver's ``_l_bf`` adds it.
    """
    from dnsjax.geometries.wall_bounded._base import base_flow_coupling
    from dnsjax.parameters import derived_params

    def rotational(state, fourier_, flow_):
        fam = _family(fourier_, flow_, family)
        u = fam.to_physical(state)
        rot = base_flow_coupling(
            u,
            gmod._curl_fn(u, fourier_, flow_),
            flow_.base_flow,
            flow_.curl_base_flow,
        )
        out = fam.to_solver(rot)
        u_grid = derived_params.u_grid
        if u_grid != 0:
            out = out + (1j * u_grid) * fam.k0 * fam.velocity(state)
        return out

    def exact_gradient(state, fourier_, flow_):
        fam = _family(fourier_, flow_, family)
        grad = _gradient(fam.to_physical(state), flow_, fam)
        return gmod._l_bf(state, fourier_, flow_) + fam.to_solver(grad)

    return {"rotational": rotational, "exact-gradient": exact_gradient}


def _probe_step(name: str, gmod: Any, fmod: Any, family: str) -> Any:
    """The driver's linear step, with coupling *name*."""
    from dnsjax.analysis import transient_growth as tg

    if name == "convective":
        return tg._linear_step(gmod, fmod)
    rebuilt = SimpleNamespace(
        _l_bf=_rebuilt_couplings(gmod, family)[name],
        _predict=gmod._predict,
        _correct=gmod._correct,
        _norm=gmod._norm,
    )
    return tg._linear_step(rebuilt, fmod)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args, rest = _parse(list(sys.argv[1:] if argv is None else argv))
    from dnsjax.analysis import transient_growth as tg

    tg._configure_parameters(rest)
    from dnsjax.bootstrap import configure_jax_platform
    from dnsjax.parameters import params

    system = params.phys.system
    if system not in SYSTEMS:
        raise SystemExit(f"--phys.system must be one of {SYSTEMS}")
    configure_jax_platform(params.dist.platform, double_precision=True)

    import jax.numpy as jnp

    from dnsjax.sharding import sharding

    cfg = tg.tg_params.model_copy(deep=True)
    fmod, gmod, family = tg._dispatch(system)
    criterion = system in PROFILE_INDEPENDENT
    fourier = gmod.fourier
    ny = params.res.ny
    n2, n3 = sharding.spec_shape[1], sharding.spec_shape[2]
    i2_arr, i3_arr = tg._select_modes(cfg.modes, n2, n3)
    wn2, wn3, labels = tg._wavenumber_arrays(family)
    w_diag = tg._energy_weight_diag(family, fmod.flow)
    t_max = cfg.t_max if cfg.t_max is not None else 0.25 * params.phys.re
    t_grid = np.linspace(0.0, t_max, cfg.nt)
    jgrowth, jfull = tg._growth_kernels()
    zero_flow = fmod.frozen_profile_flow(
        jnp.zeros(ny, dtype=sharding.float_type)
    )
    tol = params.step.corrector_tolerance

    def analyze(step: Any, flow: Any) -> tuple[np.ndarray, list[Any]]:
        phi, _, _ = tg._build_propagators(
            step, fourier, flow, i2_arr, i3_arr, ny, tol
        )
        return phi, [
            tg._analyze_mode(
                phi[k],
                w_diag,
                params.step.dt,
                t_grid,
                int(i2_arr[k]),
                int(i3_arr[k]),
                float(wn2[i2_arr[k]]),
                float(wn3[i3_arr[k]]),
                cfg,
                jgrowth,
                jfull,
            )
            for k in range(len(i2_arr))
        ]

    print(
        f"[{system}] Re={params.phys.re:g} ny={ny} "
        f"fd_order={params.res.fd_order} dt={params.step.dt:g} "
        f"consistent_imm={params.res.consistent_imm}"
    )
    results = {
        name: analyze(_probe_step(name, gmod, fmod, family), fmod.flow)
        for name in args.coupling
    }
    _, reference = analyze(
        _probe_step("convective", gmod, fmod, family), zero_flow
    )
    n = args.n_eig
    fmt = {"float_kind": lambda x: f"{x:.2e}"}
    for k in range(len(i2_arr)):
        r0 = reference[k]
        print(
            f"mode ({r0.i2},{r0.i3}): {labels[0]} = {r0.wn2:g}, "
            f"{labels[1]} = {r0.wn3:g}"
        )
        phi_first, first = (
            results[args.coupling[0]][0][k],
            results[args.coupling[0]][1][k],
        )
        for name in args.coupling:
            r = results[name][1][k]
            lam = r.eigvals[:n]
            print(
                f"  {name:14s} G_max {r.G_max:.10g} t_opt {r.t_opt:.6g}"
                f"  Re(lambda) {np.array2string(lam.real, precision=8)}"
            )
            if not criterion:
                print(
                    f"  {'':14s} lambda "
                    f"{np.array2string(lam, precision=10, max_line_width=200)}"
                )
            elif r.wn3 == 0.0:
                dev = np.abs(lam.real / r0.eigvals[:n].real - 1)
                print(
                    f"  {'':14s} vs U = 0: "
                    f"{np.array2string(dev, formatter=fmt)}"
                )
            if name != args.coupling[0]:
                dg = abs(r.G_max / first.G_max - 1)
                de = np.abs(lam / first.eigvals[:n] - 1)
                dphi = float(np.abs(results[name][0][k] - phi_first).max())
                print(
                    f"  {'':14s} vs {args.coupling[0]}: G_max {dg:.1e},"
                    f" eigenvalues {np.array2string(de, formatter=fmt)},"
                    f" propagator {dphi:.1e}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
