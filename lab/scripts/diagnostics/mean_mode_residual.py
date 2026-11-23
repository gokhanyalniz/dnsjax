r"""The self-advection's mean-mode bulk residual on Cartesian snapshots.

JAX-free (NumPy, :mod:`dnsjax.analysis`, :mod:`dnsjax.fd`).  The mean
mode of the rotational self-advection's streamwise component,
`$\overline{(\mathbf{u}'\times\boldsymbol{\omega}')_x}$`, is continuously
minus the wall-normal derivative of the Reynolds stress, whose bulk
vanishes.  On the solver's grid it does not: with its finite-difference
`$D_1$`, the Clenshaw-Curtis weights `$W$` and the discrete continuity
`$\mathrm{i}k_x u + D_1 v + \mathrm{i}k_z w = 0$` the default scheme
holds to rounding, the bulk is

.. math::
    b = -\frac{1}{\sum_j W_j}\,\mathrm{Re}\sum_{\mathbf{k} \neq 0}
    v_{\mathbf{k}}^{H} \left(W D_1 + D_1^{T} W\right) u_{\mathbf{k}}
    \qquad (W = \mathrm{diag}\,W_j) ,

zero for a summation-by-parts pair, which these are not (the
:mod:`dnsjax.geometries.wall_bounded._base` Design notes, "The
base-flow coupling's form", *Under-resolution*).

Per snapshot the script prints `$b$` formed both ways, directly from
`$v'\omega_z' - w'\omega_y'$` and from the closure matrix above (they
agree while the divergence, also printed, is at rounding), and with
``--stats`` the gap that `$b$` accounts for: plane Poiseuille under
``phys.driving = "constant_bulk_velocity"`` records the force its
corrector applies, ``-dPds'`` (`$-\Pi$`), and estimates `$\Pi$` from
the wall shear for its ``I`` column,
`$I = 4/(3Re) + \tfrac{2}{3}(-\Pi_{ws})$`, so the gap is
`$\Pi - \Pi_{ws}$` (the :mod:`dnsjax.flows.wall_bounded.plane_poiseuille`
``get_stats`` docstring).  The row read is the one nearest the
snapshot's time, within half a step (a ``.dat`` ``t`` carries
``outs.stats_precision`` digits, far finer than a step).  The
self-advection's mean mode is the same under either base-flow
coupling; the coupling changes the fields it is formed from.

Needs a Cartesian flow on the CGL grid (the weights are that grid's)
and the stored spectral state; the mean mode itself (`$\mathbf{k} = 0$`)
is left out of both sums, its own `$\bar v' \omega$` product vanishing
with `$\bar v'$`.

Usage::

    uv run python lab/scripts/diagnostics/mean_mode_residual.py \
        run/state*.tar --stats run/stats.dat
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from dnsjax.analysis import read_dat, read_state
from dnsjax.analysis._core import CARTESIAN_SYSTEMS
from dnsjax.fd import build_diff_matrices, clenshaw_curtis_weights, grid_nodes
from dnsjax.snapshot_meta import read_snapshot_meta


def mean_mode_residual(path: Path) -> dict:
    """`$b$` both ways, the largest divergence, the clock and the flow.

    Returns ``{"t", "dt", "b_direct", "b_closure", "max_div", "system",
    "driving", "re"}``; raises ``SystemExit`` on a snapshot the formula
    does not cover.
    """
    st = read_state(path, return_physical=False, return_spectral=True)
    system = st.params.phys.system
    if system not in CARTESIAN_SYSTEMS:
        raise SystemExit(f"{path}: {system} is not a Cartesian flow")
    u, v, w = (np.asarray(c) for c in st.spectral)  # (y, k_z, k_x)
    y, kz, kx = (np.asarray(c) for c in st.spectral_coords)
    if np.any(kx < 0) or not np.any(kz < 0):
        raise SystemExit(f"{path}: not the (y, k_z, k_x) spectral layout")
    cgl = grid_nodes("cartesian", len(y), "cgl")
    if not np.allclose(np.sort(y), np.sort(cgl), rtol=0.0, atol=1e-12):
        raise SystemExit(f"{path}: not the CGL grid the weights need")
    d1, _ = build_diff_matrices(y, st.params.res.fd_order)
    wts = clenshaw_curtis_weights(len(y))
    closure = np.diag(wts) @ d1 + d1.T @ np.diag(wts)
    nbar = np.zeros(len(y))
    b_closure, max_div = 0.0, 0.0
    for iz, z in enumerate(kz):
        for ix, x in enumerate(kx):
            if iz == 0 and ix == 0:
                continue
            m = 2.0 if x > 0 else 1.0  # the real-FFT half spectrum
            uu, vv, ww = u[:, iz, ix], v[:, iz, ix], w[:, iz, ix]
            om_z = 1j * x * vv - d1 @ uu
            om_y = 1j * z * uu - 1j * x * ww
            nbar += m * np.real(np.conj(vv) * om_z - np.conj(ww) * om_y)
            b_closure -= m * float(np.real(np.conj(vv) @ (closure @ uu)))
            div = 1j * x * uu + d1 @ vv + 1j * z * ww
            max_div = max(max_div, float(np.max(np.abs(div))))
    meta = read_snapshot_meta(path)
    return {
        "t": float(meta["t"]),
        "dt": float(st.params.step.dt),
        "b_direct": float(wts @ nbar) / float(wts.sum()),
        "b_closure": b_closure / float(wts.sum()),
        "max_div": max_div,
        "system": system,
        "driving": st.params.phys.driving,
        "re": float(st.params.phys.re),
    }


def stats_gap(stats: dict, t: float, dt: float, re: float) -> float | None:
    r"""`$\Pi - \Pi_{ws}$` at the row nearest ``t``, or ``None``."""
    i = int(np.argmin(np.abs(stats["t"] - t)))
    if abs(stats["t"][i] - t) > 0.5 * dt:
        return None
    pi_applied = -stats["-dPds'"][i]
    pi_wall = -(stats["I"][i] - 4.0 / (3.0 * re)) / (2.0 / 3.0)
    return float(pi_applied - pi_wall)


def main(argv: list[str] | None = None) -> int:
    """Print one row per snapshot."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshots", nargs="+", type=Path)
    ap.add_argument(
        "--stats",
        type=Path,
        default=None,
        help="the run's stats.dat (plane Poiseuille, constant bulk "
        "velocity): print the applied-minus-wall-shear gap beside b",
    )
    a = ap.parse_args(argv)
    stats = read_dat(a.stats) if a.stats else None
    print(
        f"{'t':>10} {'b (direct)':>12} {'b (closure)':>12} "
        f"{'max |div|':>10}" + (f" {'Pi - Pi_ws':>12}" if stats else "")
    )
    for path in a.snapshots:
        r = mean_mode_residual(path)
        line = (
            f"{r['t']:10.4f} {r['b_direct']:+12.4e} {r['b_closure']:+12.4e} "
            f"{r['max_div']:10.1e}"
        )
        if stats is not None:
            if r["system"] != "plane-poiseuille" or (
                r["driving"] != "constant_bulk_velocity"
            ):
                raise SystemExit(
                    "--stats needs plane Poiseuille under "
                    "phys.driving = 'constant_bulk_velocity'"
                )
            gap = stats_gap(stats, r["t"], r["dt"], r["re"])
            line += f" {gap:+12.4e}" if gap is not None else "   (no row)"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
