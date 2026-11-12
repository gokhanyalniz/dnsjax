#!/usr/bin/env python3
r"""The base-flow coupling's leak at streamwise-independent modes.

At a streamwise-independent mode (`$k_x = 0$`; the pipe's `$\alpha =
0$`) a parallel base flow `$\mathbf{U}(y)$` enters the continuum linear
operator only through lift-up, `$-v'\,\mathrm{d}U/\mathrm{d}y$`: the
operator is block-triangular, so its spectrum does not depend on
`$\mathbf{U}$`.  The solver's rotational coupling forms the gradient
part `$\partial_y(\mathbf{U}\cdot\mathbf{u}')$` by the product rule,
which the pressure elimination does not remove exactly, so the
discrete spectrum moves with the profile.  The derivation, the
measurements and their parameters: the "base-flow coupling's gradient
part" entry of the :mod:`dnsjax.geometries.wall_bounded._base` Design
notes.

What this prints, for each selected mode and each ``--coupling``:

- ``G_max`` and ``t_opt`` at the flow's laminar profile, and the
  leading ``--n-eig`` eigenvalues, from the transient-growth driver's
  own pipeline (:func:`dnsjax.analysis.transient_growth._linear_step`,
  ``_build_propagators``, ``_analyze_mode``);
- at a streamwise-independent mode, each eigenvalue's relative
  departure from the same step's spectrum at `$\mathbf{U} = 0$` (the
  profile-independence criterion; the plane-channel closed forms are
  checked by ``tests/test_transient_growth.py``);
- the departure of every coupling's ``G_max`` and spectrum from the
  first one listed.

``--coupling`` swaps the base-flow coupling of the probe step, which is
otherwise the solver's ``_l_bf``, for one of two forms that differ from
it, in the continuum, by a gradient alone (Cartesian systems only):

- ``rotational`` -- the solver's own coupling, unchanged;
- ``exact-gradient`` -- the rotational coupling with its wall-normal
  gradient part formed as the discrete gradient `$D_1(\mathbf{U}
  \cdot\mathbf{u}')$`;
- ``convective`` -- `$-(\mathbf{U}\cdot\nabla)\mathbf{u}' -
  (\mathbf{u}'\cdot\nabla)\mathbf{U}$`, pointwise in `$y$`.

For a Cartesian system it also checks the identity behind the leak on
a random field at the first selected mode: the pressure-free source
`$S_\varphi = -k^2 N_v - D_1(i k_x N_u + i k_z N_w)$` of the
rotational coupling exceeds the convective one's by exactly
`$-k^2\delta$`, `$\delta$` the discrete product-rule defect of
`$\partial_y(\mathbf{U}\cdot\mathbf{u}')$` (rounding level when the
identity holds).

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
        --tg.t_max 150 --coupling rotational exact-gradient convective
    uv run python lab/scripts/diagnostics/base_coupling_spectrum.py \
        --phys.system pipe --phys.re 3000 --res.nr 72 --res.nz 4 \
        --res.ntheta 4 --res.fd_order 6 --geo.lz 12.566 --tg.t_max 300
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

#: Systems whose streamwise-independent spectrum is profile-independent
#: in the continuum (Taylor-Couette's axisymmetric modes couple both
#: ways through the centrifugal term, so it has no such criterion).
SYSTEMS = ("plane-couette", "plane-poiseuille", "pipe")
CARTESIAN = ("plane-couette", "plane-poiseuille")
COUPLINGS = ("rotational", "exact-gradient", "convective")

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
        default=["rotational"],
        help="probe-step couplings to compare (default: rotational)",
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


def _alternative_couplings() -> dict[str, Any]:
    r"""The two non-solver couplings, as ``_l_bf``-shaped callables.

    Both read the Cartesian ``(3, Ny, 1, 1)`` profile pair, with
    `$\nabla\times\mathbf{U} = (U_z', 0, -U_x')$`, and add the
    moving-frame term exactly as ``cartesian._l_bf`` does.  The
    driver forces ``step.implicit_mean_coupling`` off, so neither
    carries a mean-flow part.
    """
    import jax.numpy as jnp

    from dnsjax.geometries.wall_bounded._base import apply_y_matrix
    from dnsjax.parameters import derived_params

    def convective(state, fourier_, flow_):
        base, curl = flow_.base_flow, flow_.curl_base_flow
        v = state[1]
        adv = -1j * (fourier_.kx * base[0] + fourier_.kz * base[2]) * state
        lift = jnp.stack([v * curl[2], jnp.zeros_like(v), -v * curl[0]])
        out = adv + lift
        u_grid = derived_params.u_grid
        if u_grid != 0:
            out = out + (1j * u_grid) * fourier_.kx * state
        return out

    def exact_gradient(state, fourier_, flow_):
        base = flow_.base_flow
        q = base[0] * state[0] + base[2] * state[2]
        grad = jnp.stack(
            [
                1j * fourier_.kx * q,
                apply_y_matrix(flow_.D1, q),
                1j * fourier_.kz * q,
            ]
        )
        return convective(state, fourier_, flow_) + grad

    return {"convective": convective, "exact-gradient": exact_gradient}


def _probe_step(name: str, gmod: Any, fmod: Any) -> Any:
    """The driver's linear step, with coupling *name*."""
    from dnsjax.analysis import transient_growth as tg

    if name == "rotational":
        return tg._linear_step(gmod, fmod)
    from dnsjax.timestep import make_stepper

    raw = make_stepper(
        _alternative_couplings()[name],
        gmod._predict,
        gmod._correct,
        gmod._norm,
        None,
        None,
    )[0]

    def step(state, *args):
        out, err, num_c, _aux = raw(state, *args)
        return out, err, num_c

    return step


def _identity_check(gmod: Any, flow: Any, i2: int, i3: int) -> None:
    r"""Check `$S_\varphi^{rot} - S_\varphi^{conv} = -k^2\delta$`.

    On a random field (seed :data:`IDENTITY_SEED`) at mode
    ``(i2, i3)``, interior rows; prints the residual and the size of
    `$k^2\delta$`, both relative to the rotational `$k^2 |N_v|$`.
    """
    from dnsjax.analysis import transient_growth as tg
    from dnsjax.sharding import sharding

    ny = flow.ys.shape[0]
    n2, n3 = sharding.spec_shape[1], sharding.spec_shape[2]
    wn2, wn3, _ = tg._wavenumber_arrays("cartesian")
    kz, kx = float(wn2[i2]), float(wn3[i3])
    rng = np.random.default_rng(IDENTITY_SEED)
    col = rng.standard_normal((3, ny)) + 1j * rng.standard_normal((3, ny))
    st = np.zeros((3, ny, n2, n3), dtype=np.complex128)
    st[:, :, i2, i3] = col
    state = sharding.distribute(st, sharding.spec_vector_shard)

    def s_phi(rhs: Any) -> np.ndarray:
        n = np.asarray(rhs)[:, :, i2, i3]
        d1 = np.asarray(flow.D1.dense)
        out = -(kx**2 + kz**2) * n[1] - d1 @ (1j * kx * n[0] + 1j * kz * n[2])
        return out[1:-1]

    n_rot = gmod._l_bf(state, gmod.fourier, flow)
    n_conv = _alternative_couplings()["convective"](state, gmod.fourier, flow)
    base = np.asarray(flow.base_flow)[:, :, 0, 0]
    curl = np.asarray(flow.curl_base_flow)[:, :, 0, 0]
    d1 = np.asarray(flow.D1.dense)
    u, w = col[0], col[2]
    delta = (
        -curl[2] * u
        + base[0] * (d1 @ u)
        + curl[0] * w
        + base[2] * (d1 @ w)
        - d1 @ (base[0] * u + base[2] * w)
    )[1:-1]
    k2 = kx**2 + kz**2
    gap = s_phi(n_rot) - s_phi(n_conv)
    scale = k2 * float(np.abs(np.asarray(n_rot)[1, 1:-1, i2, i3]).max())
    resid = float(np.abs(gap + k2 * delta).max()) / scale
    size = float(np.abs(k2 * delta).max()) / scale
    print(
        f"identity at mode ({i2},{i3}): |S_phi(rot) - S_phi(conv) + k^2 "
        f"delta| = {resid:.1e}, |k^2 delta| = {size:.1e} (random field; "
        "both relative to k^2 |N_v|)"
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
    if system not in CARTESIAN and args.coupling != ["rotational"]:
        raise SystemExit(
            "--coupling exact-gradient / convective are Cartesian only"
        )
    configure_jax_platform(params.dist.platform, double_precision=True)

    import jax.numpy as jnp

    from dnsjax.sharding import sharding

    cfg = tg.tg_params.model_copy(deep=True)
    fmod, gmod, family = tg._dispatch(system)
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

    def analyze(step: Any, flow: Any) -> list[Any]:
        phi, _, _ = tg._build_propagators(
            step, fourier, flow, i2_arr, i3_arr, ny, tol
        )
        return [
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
        name: analyze(_probe_step(name, gmod, fmod), fmod.flow)
        for name in args.coupling
    }
    reference = analyze(_probe_step("rotational", gmod, fmod), zero_flow)
    n = args.n_eig
    fmt = {"float_kind": lambda x: f"{x:.2e}"}
    for k in range(len(i2_arr)):
        r0 = reference[k]
        print(
            f"mode ({r0.i2},{r0.i3}): {labels[0]} = {r0.wn2:g}, "
            f"{labels[1]} = {r0.wn3:g}"
        )
        first = results[args.coupling[0]][k]
        for name in args.coupling:
            r = results[name][k]
            lam = r.eigvals[:n]
            print(
                f"  {name:14s} G_max {r.G_max:.10g} t_opt {r.t_opt:.6g}"
                f"  Re(lambda) {np.array2string(lam.real, precision=8)}"
            )
            if r.wn3 == 0.0:
                dev = np.abs(lam.real / r0.eigvals[:n].real - 1)
                print(
                    f"  {'':14s} vs U = 0: "
                    f"{np.array2string(dev, formatter=fmt)}"
                )
            if name != args.coupling[0]:
                dg = abs(r.G_max / first.G_max - 1)
                de = np.abs(lam / first.eigvals[:n] - 1)
                print(
                    f"  {'':14s} vs {args.coupling[0]}: G_max {dg:.1e},"
                    f" eigenvalues {np.array2string(de, formatter=fmt)}"
                )
    if system in CARTESIAN:
        _identity_check(gmod, fmod.flow, int(i2_arr[0]), int(i3_arr[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
