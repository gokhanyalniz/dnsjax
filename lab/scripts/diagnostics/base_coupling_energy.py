#!/usr/bin/env python3
r"""Energy bookkeeping and operator norms of the base-flow coupling.

JAX-free (NumPy and :mod:`dnsjax.fd`): the numbers the "base-flow
coupling's form" entry of the :mod:`dnsjax.geometries.wall_bounded._base`
Design notes quotes, for a plane channel's streamwise profile
`$\mathbf{U} = (U(y), 0, 0)$` on the solver's CGL grid and
finite-difference `$D_1$` (:func:`dnsjax.fd.build_diff_matrices`), with
the Clenshaw-Curtis weights `$W$` as the quadrature.

**Energy.**  Per Fourier mode `$(k_x, k_z)$`, with `$\langle f, g\rangle
= \sum_j W_j\,\mathrm{Re}(f_j^* g_j)$`, `$q = U u'$`, the discrete
gradient `$G q = (\mathrm{i}k_x q, D_1 q, \mathrm{i}k_z q)$` and the
product-rule defect `$\delta = U' u' + U D_1 u' - D_1 q$`:

- `$P_{RO} = -\langle u', U' v'\rangle$`, the Reynolds-Orr production;
- `$D_q = \langle \mathbf{u}', G q\rangle$`, the work of the gradient
  the pressure elimination removes;
- `$D_\delta = \langle v', \delta\rangle$`, the work of the defect;
- `$M = \sum_j W_j U_j\,\mathrm{Re}(v'^*\omega_z' - w'^*\omega_y')$`, the
  work of the self-advection `$(\mathbf{u}'\times\boldsymbol{\omega}')_x$`
  at the mean mode on the base flow.

With the solver's discrete curl `$\boldsymbol{\omega}_h$`, three
identities hold to rounding, and the script prints their residuals:
`$\langle\mathbf{u}', \mathbf{u}'\times\mathbf{c} + \mathbf{U}\times
\boldsymbol{\omega}_h\rangle = P_{RO} + D_q + D_\delta$`; `$M +
\langle\mathbf{u}', \mathbf{u}'\times\mathbf{c} + \mathbf{U}\times
\boldsymbol{\omega}_h\rangle = 0$` (the rotational form's pointwise
orthogonality); and `$\langle\mathbf{u}', L\rangle = P_{RO}$` for the
convective coupling `$L = -\mathrm{i}k_x U\mathbf{u}' - v' U'
\hat{\mathbf{e}}_x$`, whose advective part is exactly skew.  The
pressure elimination removes `$G q$`, so the coupling's work on
`$\mathbf{u}'$` is `$P_{RO} + D_\delta$` rotationally and `$P_{RO}$`
convectively, and with `$M$` the advective terms' total-energy defect is
`$-D_q$` rotationally and `$-(D_q + D_\delta)$` convectively.

The fields are random and solenoidal under the solver's own
reconstruction: `$v' = (1 - y^2)^2 p(y)$` and `$\eta = (1 - y^2) s(y)$`
with `$p$`, `$s$` complex Chebyshev series of ``--ncoef`` coefficients,
`$(u', w')$` from `$(D_1 v', \eta)$` as the solver rebuilds them, so
`$\mathrm{i}k_x u' + D_1 v' + \mathrm{i}k_z w' = 0$` exactly.  A series
of degree up to ``fd_order`` would be differentiated exactly by the
stencil and every defect would read as rounding: keep ``--ncoef`` at 6
or more (degree 9 and up).  Printed per (flow, ``fd_order``,
``--ncoef``): the medians over the seeds of `$|D_q|/|P_{RO}|$` and
`$|D_q + D_\delta|/|P_{RO}|$`, the ratio of the two medians (the
rotational defect over the convective one; a single seed's ratio
swings with the signs of `$D_q$` and `$D_\delta$`), and the worst
identity residual relative to `$|P_{RO}|$`.

**Operator norms.**  The `$W$`-weighted 2-norms
`$\|A\|_W = \|W^{1/2} A W^{-1/2}\|_2$` (the norm the energy inner
product induces) of `$\mathrm{diag}(U) D_1$`, the wall-normal derivative
the rotational coupling's `$\mathbf{U}\times\boldsymbol{\omega}'$`
carries, and of the defect operator `$\delta = \mathrm{diag}(U') +
\mathrm{diag}(U) D_1 - D_1 \mathrm{diag}(U)$`, per ``--norm-ny`` and
order, each also against `$\max|U'|$`.  Both on the interior rows and
columns: no-slip pins the wall values, so the wall columns never act on
an admissible field, and the solves overwrite the wall rows.

Usage::

    uv run python lab/scripts/diagnostics/base_coupling_energy.py
    uv run python lab/scripts/diagnostics/base_coupling_energy.py \
        --ny 97 --seeds 24 --orders 8 --ncoef 10 14
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from numpy.polynomial import chebyshev as cheb

from dnsjax.fd import build_diff_matrices, clenshaw_curtis_weights, grid_nodes

#: Fourier modes `$(k_x, k_z)$` summed in each energy sample (none at
#: `$k = 0$`, where the reconstruction is singular).
MODES = (
    (0.0, 2.0),
    (1.0, 0.0),
    (1.0, 2.0),
    (2.0, -1.0),
    (0.0, 1.0),
    (3.0, 2.0),
)

#: The two plane-channel profiles, ``name -> y -> (U, U')``.
PROFILES = {
    "poiseuille": lambda y: (1.0 - y**2, -2.0 * y),
    "couette": lambda y: (y.copy(), np.ones_like(y)),
}


def _grid(ny: int, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The solver's CGL nodes, its ``D1`` and the Clenshaw-Curtis weights."""
    y = grid_nodes("cartesian", ny, "cgl")
    d1, _ = build_diff_matrices(y, order)
    return y, d1, clenshaw_curtis_weights(ny)


def energy_sample(
    ny: int, order: int, profile: str, seed: int, ncoef: int
) -> dict[str, float]:
    r"""`$P_{RO}$`, `$D_q$`, `$D_\delta$`, `$M$` and the three residuals.

    Summed over :data:`MODES` for one random solenoidal field (module
    docstring); the residuals are the three identities' left side minus
    their right side.
    """
    y, d1, w = _grid(ny, order)
    U, dU = PROFILES[profile](y)
    rng = np.random.default_rng(seed)

    def work(f: np.ndarray, g: np.ndarray) -> float:
        return float(w @ np.real(np.conj(f) * g))

    def series(c: np.ndarray) -> np.ndarray:
        return cheb.chebval(y, c.real) + 1j * cheb.chebval(y, c.imag)

    out = dict.fromkeys(("P", "Dq", "Dd", "rot", "M", "conv"), 0.0)
    for kx, kz in MODES:
        k2 = kx * kx + kz * kz
        a, b = rng.standard_normal((2, ncoef)) + 1j * rng.standard_normal(
            (2, ncoef)
        )
        v = (1 - y**2) ** 2 * series(a)  # v = D1 v = 0 at the walls
        eta = (1 - y**2) * series(b)
        dv = d1 @ v
        u = 1j / k2 * (kx * dv - kz * eta)  # the solver's reconstruction:
        wz = 1j / k2 * (kz * dv + kx * eta)  # discrete continuity holds
        om_y = 1j * kz * u - 1j * kx * wz
        om_z = 1j * kx * v - d1 @ u
        q = U * u
        out["P"] += -work(u, dU * v)
        out["Dq"] += (
            work(u, 1j * kx * q) + work(v, d1 @ q) + work(wz, 1j * kz * q)
        )
        out["Dd"] += work(v, dU * u + U * (d1 @ u) - d1 @ q)
        # <u', u' x c + U x omega_h>, c = (0, 0, -U').
        out["rot"] += (
            work(u, -dU * v) + work(v, dU * u - U * om_z) + work(wz, U * om_y)
        )
        out["M"] += float(
            w @ (U * np.real(np.conj(v) * om_z - np.conj(wz) * om_y))
        )
        # <u', L>, L = -i kx U u' - v' U' e_x.
        adv = -1j * kx * U
        out["conv"] += (
            work(u, adv * u - dU * v) + work(v, adv * v) + work(wz, adv * wz)
        )
    return out | {
        "res_rot": out["rot"] - (out["P"] + out["Dq"] + out["Dd"]),
        "res_orth": out["M"] + out["rot"],
        "res_conv": out["conv"] - out["P"],
    }


def weighted_norm(a: np.ndarray, w: np.ndarray) -> float:
    r"""`$\|W^{1/2} A W^{-1/2}\|_2$`."""
    s = np.sqrt(w)
    return float(np.linalg.norm(s[:, None] * a / s[None, :], 2))


def operator_norms(ny: int, order: int, profile: str) -> tuple[float, ...]:
    r"""`$\|\mathrm{diag}(U) D_1\|_W$`, `$\|\delta\|_W$` and `$\max|U'|$`.

    The norms on the interior block (module docstring).
    """
    y, d1, w = _grid(ny, order)
    U, dU = PROFILES[profile](y)
    defect = np.diag(dU) + U[:, None] * d1 - d1 * U[None, :]
    inner = slice(1, -1)
    return (
        weighted_norm((U[:, None] * d1)[inner, inner], w[inner]),
        weighted_norm(defect[inner, inner], w[inner]),
        float(np.abs(dU).max()),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--ny", type=int, default=65)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--orders", type=int, nargs="+", default=[6, 8])
    ap.add_argument("--ncoef", type=int, nargs="+", default=[6, 10])
    ap.add_argument("--norm-ny", type=int, nargs="+", default=[65, 129, 257])
    args = ap.parse_args(argv)
    if min(args.ncoef) < 6:
        raise SystemExit("--ncoef below 6 is differentiated exactly (doc)")

    print(
        f"energy: ny = {args.ny}, {args.seeds} seeds, medians relative to "
        "|P_RO|; rot/conv = median |D_q| / median |D_q + D_delta|"
    )
    print(
        f"{'flow':11s} {'p':>2s} {'ncoef':>5s} {'|D_q|':>9s} "
        f"{'|D_q+D_d|':>9s} {'rot/conv':>9s} {'identity':>9s}"
    )
    for profile in PROFILES:
        for order in args.orders:
            for ncoef in args.ncoef:
                rows = [
                    energy_sample(args.ny, order, profile, seed, ncoef)
                    for seed in range(args.seeds)
                ]
                p = np.array([abs(r["P"]) for r in rows])
                dq = np.array([abs(r["Dq"]) for r in rows])
                dc = np.array([abs(r["Dq"] + r["Dd"]) for r in rows])
                resid = max(
                    abs(r[k]) / abs(r["P"])
                    for r in rows
                    for k in ("res_rot", "res_orth", "res_conv")
                )
                rot, conv = np.median(dq / p), np.median(dc / p)
                print(
                    f"{profile:11s} {order:2d} {ncoef:5d} {rot:9.2e} "
                    f"{conv:9.2e} {rot / conv:9.2f} {resid:9.1e}"
                )

    print("\noperator norms (W-weighted 2-norm, interior block)")
    print(
        f"{'flow':11s} {'p':>2s} {'ny':>4s} {'|U D1|':>10s} "
        f"{'|delta|':>10s} {'|delta|/max|U_y|':>16s}"
    )
    for profile in PROFILES:
        for order in args.orders:
            for ny in args.norm_ny:
                n_ud1, n_delta, du_max = operator_norms(ny, order, profile)
                print(
                    f"{profile:11s} {order:2d} {ny:4d} {n_ud1:10.4g} "
                    f"{n_delta:10.4g} {n_delta / du_max:16.4g}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
