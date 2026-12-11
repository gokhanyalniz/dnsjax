#!/usr/bin/env python3
r"""The base-flow coupling's spectrum at streamwise-independent modes.

At a streamwise-independent mode (`$k_x = 0$`; the pipe's `$\alpha =
0$`) a parallel base flow `$\mathbf{U}(y)$` enters the continuum linear
operator only through lift-up, `$-v'\,\mathrm{d}U/\mathrm{d}y$`: the
operator is block-triangular, so its spectrum does not depend on
`$\mathbf{U}$`.  The solver's convective coupling keeps that property
discretely.  The rotational form of the coupling forms its gradient
part `$\partial_y(\mathbf{U}\cdot\mathbf{u}')$` by the product rule,
which the pressure elimination does not remove exactly, so its discrete
spectrum moves with the profile.  The derivation, the measurements and
their parameters: the "base-flow coupling's form" entry of the
:mod:`dnsjax.geometries.wall_bounded._base` Design notes.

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
the solver adds it.  The driver
forces ``step.implicit_mean_coupling`` off, so none carries a
mean-flow part.

It also checks the identity behind the leak, on a random field at the
first selected mode: the rotational coupling is the solver's plus
`$G q + \delta\,\hat{\mathbf{e}}_1$`, `$\delta$` the discrete
product-rule defect of `$\partial_y q$` (rounding level when the
identity holds); and, for a Cartesian system, its consequence in the
pressure-free source, `$S_\varphi^{rot} - S_\varphi^{conv} =
-k^2\delta$`, `$S_\varphi = -k^2 N_v - D_1(i k_x N_u + i k_z N_w)$`.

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

#: Seed of the random field of the identity check (fixed on purpose).
IDENTITY_SEED = 7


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
    two ignore) with the parities of components 0 and 2, and the maps
    between the solver basis and the physical triad.  *family* is the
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
            sign2=None,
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
            sign2=None,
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
        sign2=-even,
        to_physical=from_pm_basis,
        to_solver=to_pm_basis,
        velocity=lambda s: s[:3],
    )


def _gradient_and_defect(u: Any, flow_: Any, fam: SimpleNamespace) -> tuple:
    r"""`$G q$` and `$\delta$` of a physical-triad field *u*.

    `$q = U_0 u_0 + U_2 u_2$`, `$G q = (\mathrm{i}k_0 q, D_1 q,
    \mathrm{i}k_2 q)$` and `$\delta = U_0' u_0 + U_0 D_1 u_0 + U_2' u_2 +
    U_2 D_1 u_2 - D_1 q$`, with `$U_0' = -c_2$` and `$U_2' = c_0$`
    (Cartesian) or `$c_0 - U_2/r$` (cylindrical, annular), `$\mathbf{c} =
    \nabla\times\mathbf{U}$`: the rotational coupling is the convective
    one plus `$G q + \delta\,\hat{\mathbf{e}}_1$`.
    """
    import jax.numpy as jnp

    U, c = flow_.base_flow, flow_.curl_base_flow
    q = U[0] * u[0] + U[2] * u[2]
    d1q = fam.d1(q, fam.sign0)
    grad = jnp.array([1j * fam.k0 * q, d1q, 1j * fam.k2 * q])
    du2 = c[0] if fam.inv_r is None else c[0] - U[2] * fam.inv_r
    delta = (
        -c[2] * u[0]
        + U[0] * fam.d1(u[0], fam.sign0)
        + du2 * u[2]
        + U[2] * fam.d1(u[2], fam.sign2)
        - d1q
    )
    return grad, delta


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
        grad, _ = _gradient_and_defect(fam.to_physical(state), flow_, fam)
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


def _identity_check(
    gmod: Any, flow: Any, i2: int, i3: int, family: str
) -> None:
    r"""Check rotational `$=$` solver `$+\ G q + \delta\,\hat{\mathbf{e}}_1$`.

    On a random field (seed :data:`IDENTITY_SEED`) at mode
    ``(i2, i3)``; prints the residual and the size of `$\delta$`, both
    relative to the rotational coupling, and for a Cartesian system the
    pressure-free source's `$S_\varphi^{rot} - S_\varphi^{conv} +
    k^2\delta$` on the interior rows, relative to the rotational
    `$k^2 |N_v|$`.
    """
    import jax.numpy as jnp

    from dnsjax.analysis import transient_growth as tg
    from dnsjax.parameters import params
    from dnsjax.sharding import sharding

    fourier = gmod.fourier
    ny = params.res.ny
    n2, n3 = sharding.spec_shape[1], sharding.spec_shape[2]
    rng = np.random.default_rng(IDENTITY_SEED)
    col = rng.standard_normal((3, ny)) + 1j * rng.standard_normal((3, ny))
    phys = np.zeros((3, ny, n2, n3), dtype=np.complex128)
    phys[:, :, i2, i3] = col
    u = sharding.distribute(phys, sharding.spec_vector_shard)
    fam = _family(fourier, flow, family)

    solver = gmod._l_bf(fam.to_solver(u), fourier, flow)
    rot = _rebuilt_couplings(gmod, family)["rotational"](
        fam.to_solver(u), fourier, flow
    )
    grad, delta = _gradient_and_defect(u, flow, fam)
    conv = fam.to_physical(solver)
    gap = (
        fam.to_physical(rot) - conv - grad - jnp.zeros_like(u).at[1].set(delta)
    )
    rot_np = np.asarray(fam.to_physical(rot))[:, :, i2, i3]
    scale = float(np.abs(rot_np).max())
    resid = float(np.abs(np.asarray(gap)[:, :, i2, i3]).max()) / scale
    size = float(np.abs(np.asarray(delta)[:, i2, i3]).max()) / scale
    print(
        f"identity at mode ({i2},{i3}): |rot - solver - G q - delta e_1| = "
        f"{resid:.1e}, |delta| = {size:.1e} (random field; both relative "
        "to |rot|)"
    )
    if family != "cartesian":
        return

    wn2, wn3, _ = tg._wavenumber_arrays("cartesian")
    kz, kx = float(wn2[i2]), float(wn3[i3])
    k2 = kx**2 + kz**2
    d1 = np.asarray(flow.D1.dense)

    def s_phi(rhs: Any) -> np.ndarray:
        n = np.asarray(rhs)[:, :, i2, i3]
        out = -k2 * n[1] - d1 @ (1j * kx * n[0] + 1j * kz * n[2])
        return out[1:-1]

    d = np.asarray(delta)[:, i2, i3][1:-1]
    src_scale = k2 * float(np.abs(rot_np[1, 1:-1]).max())
    src = float(np.abs(s_phi(rot) - s_phi(conv) + k2 * d).max()) / src_scale
    print(
        f"identity at mode ({i2},{i3}): |S_phi(rot) - S_phi(conv) + k^2 "
        f"delta| = {src:.1e}, |k^2 delta| = "
        f"{float(np.abs(k2 * d).max()) / src_scale:.1e} (both relative to "
        "k^2 |N_v|)"
    )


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
    _identity_check(gmod, fmod.flow, int(i2_arr[0]), int(i3_arr[0]), family)
    return 0


if __name__ == "__main__":
    sys.exit(main())
