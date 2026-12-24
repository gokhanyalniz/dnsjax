r"""Twin-run ensemble aggregation and growth-rate fits (JAX-free).

A twin ensemble is a member tree built by
``lab/scripts/ensemble_setup.py build-twin``: member directories under a
root, indexed by ``members.json`` (``kind: "twin"``), each holding
the ``twin.dat`` (+ optional ``twin_budget.dat``) streams of one
``dnsjax-twin`` run.  :func:`aggregate_members` stacks every column
on the shared relative-time grid `$t - t_\mathrm{parent}$` (members
start from different parent snapshots, so absolute times differ) and
returns per-column stacks with ensemble mean and standard deviation
(``ddof = 0``, the member spread; the standard error:
:func:`aggregate_members`), the inputs of the paper's figures
(Egerique-de-la-Concha & Hwang, *J. Fluid Mech.* **1036**, A52, 2026).
Each member is restricted to its own cadence grid first, so a resumed
member stacks against a fresh one (:func:`_grid_mask`).

Members meet on that grid because ``dnsjax-twin`` counts every cadence
from the member's own perturbation step, so its samples sit at
`$t_\mathrm{parent} + n\,c\,\Delta t$` whatever iteration number
its parent snapshot carried -- and the grid is read as that step count
(:func:`~.series.relative_time`), never as the difference of two
floats, one of which the ``.dat`` text column has rounded to a few
parts in `$10^9$`.  A member recorded before the cadence anchor
carries a grid displaced by `$(-\mathrm{it}_\mathrm{parent} \bmod
c)\,\Delta t$`, a whole number of steps; the stack refuses such a
set, naming the ``align_atol`` that accepts it (``--align-atol`` on
the CLI) and what accepting it means.

Growth-rate fits (least squares over a caller-chosen window):

- :func:`fit_exponential_rate` -- the leading Lyapunov exponent from
  the short-term phase via
  `$\lambda = \tfrac{1}{2}\,\mathrm{d}\log E_\Delta/\mathrm{d}t$`
  (the paper's eq. 3.1: `$E_\Delta \sim e^{2\lambda t}$` because the
  energy is quadratic in the perturbation).
- :func:`fit_linear_rate` -- the algebraic-phase slope
  `$\mathrm{d}E/\mathrm{d}t$`.

The saturation level a difference is measured against is a time
average of the members' **reference** samples, which meet on the
absolute clock instead: members from one long run cover the same
stretch of it wherever their windows overlap.
:func:`distinct_instants` picks each reference instant once across
the members, to :data:`INSTANT_ATOL`.

CLI: ``python -m dnsjax_lab.analysis.twin.ensemble --tree T --out A.npz``
writes the aggregate bundle (per-column ``stack_*`` / ``mean_*`` /
``std_*`` arrays plus ``t_rel``, ``columns``, and the members.json
provenance).

Design notes
------------
Measurements and rejected alternatives: ``lab/docs/design/twin.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from dnsjax_lab.analysis.twin.series import (
    GridResolutionError,
    read_twin,
    uniform_grid,
)

#: Relative-time alignment tolerance across members (simulation time).
#: Relative times are whole multiples of the step
#: (:func:`~.series.relative_time`), so members on one grid agree to
#: the last bit and anything this tolerance sees is a real
#: displacement.
_T_ATOL = 1e-9

#: Absolute-time tolerance within which two members' reference samples
#: are one instant (:func:`distinct_instants`).  The members reach one
#: instant by different arithmetic, accumulating from different
#: parents, so their stored times differ in the last bits; a rounded
#: key, however fine, splits a pair that straddles a bin's edge.  This
#: sits three decades above the round-off it has to absorb (the stored
#: times accumulate order `$10^{-9}$`) and five below a sampling
#: cadence, ``it_* * dt``, of order 1.  That second side matters as
#: much: matching is transitive, so a member's samples closer together
#: than this would chain into one instant.
INSTANT_ATOL: float = 1e-6


def _grid_mask(t: np.ndarray) -> np.ndarray:
    """One member's on-cadence rows (everything, when too short).

    A stream carries a few rows off its own cadence grid
    (:mod:`dnsjax_lab.analysis.twin.series`, "Off-grid rows"), and which
    of them a member has depends on whether and where it was resumed,
    so otherwise identical members stack only once each is restricted
    to its own grid.  A stream too short or too irregular to have a grid
    stacks whole.  A time column that does not resolve its grid
    (:class:`~.series.GridResolutionError`) is refused instead: its rows
    carry the column's rounding, so neither a mask nor the whole stream
    puts them on the step grid the members share.
    """
    try:
        return uniform_grid(t)[1]
    except GridResolutionError:
        raise
    except ValueError:
        return np.ones(t.shape, dtype=bool)


def _stack_group(
    label: str,
    per_member: list[tuple[str, np.ndarray, dict[str, np.ndarray]]],
    atol: float = _T_ATOL,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Stack one stream group over members, guarding mismatches.

    *per_member* holds ``(member dir, relative times, columns)``
    triples (``t`` excluded from the columns).  Each member is first
    restricted to its own cadence grid (:func:`_grid_mask`); all must
    then share the column set and, to within *atol*, the relative-time
    grid.  Returns the grid, the stacks, and the widest displacement
    any member was accepted at (zero unless *atol* was widened).
    """
    _, t_rel, first_cols = per_member[0]
    keep0 = _grid_mask(t_rel)
    t_rel = t_rel[keep0]
    names = set(first_cols)
    stacks: dict[str, list[np.ndarray]] = {n: [] for n in names}
    spread = 0.0
    for member, rel, columns in per_member:
        if set(columns) != names:
            raise ValueError(
                f"{member}: {label} column set differs from the first member's"
            )
        keep = _grid_mask(rel)
        rel = rel[keep]
        gap = (
            float(np.max(np.abs(rel - t_rel)))
            if rel.shape == t_rel.shape
            else np.inf
        )
        if not gap <= atol:
            raise ValueError(
                f"{member}: {label} relative time grid differs from "
                "the first member's (different horizon, cadence, or "
                "an incomplete run?)"
                + (
                    ""
                    if not np.isfinite(gap)
                    else f"; same length, displaced by up to {gap:.6g} -- "
                    "a member whose parent snapshot sat at an iteration "
                    "number that is not a multiple of the sample cadence "
                    "was recorded on a phase-displaced grid (dnsjax_lab.twin"
                    ".driver anchors the cadence on the member's own "
                    "perturbation step and no longer does that).  Pass "
                    f"align_atol >= {gap:.6g} (--align-atol) to stack "
                    "them as recorded."
                )
            )
        spread = max(spread, gap)
        for name in names:
            stacks[name].append(columns[name][keep])
    return (
        t_rel,
        {name: np.stack(vals) for name, vals in stacks.items()},
        spread,
    )


def aggregate_members(
    tree: str | Path,
    out: str | Path | None = None,
    *,
    align_atol: float = _T_ATOL,
) -> dict:
    r"""Aggregate a twin member tree; optionally write an ``.npz``.

    Returns ``t_rel`` plus ``stack_<c>`` / ``mean_<c>`` / ``std_<c>``
    for every ``twin.dat`` column ``<c>``; when every member carries
    a budget stream, also ``t_rel_budget`` and the same triple per
    budget column under ``budget_<c>``.  ``columns`` lists the
    aggregated names and ``members_json`` carries the tree's
    provenance verbatim.

    *align_atol* is how far apart two members' samples may be and
    still be one row of the stack.  The default demands the same
    relative instant; raising it accepts an ensemble whose members
    were recorded on phase-displaced grids -- ``twin.dat`` rows up to
    that far apart on their own clocks then average together, and
    ``align_spread`` reports the widest displacement used.

    ``std_*`` is NumPy's default **population** standard deviation
    (``ddof = 0``) -- the spread of the members themselves, which is
    the quantity a member-scatter band plots.  It is *not* an
    uncertainty on ``mean_*``: for that, take the standard error
    `$\sigma_{\bar{x}} = \mathrm{std}/\sqrt{N-1}$` (the
    `$\sqrt{N/(N-1)}$` bias correction and the `$1/\sqrt{N}$`
    cancel to this), with ``N = n_members``.  The distinction is 5 %
    at ten members, so state which one a figure shows.
    """
    tree = Path(tree)
    with open(tree / "members.json") as fh:
        spec = json.load(fh)
    if spec.get("kind") != "twin":
        raise ValueError(
            f"{tree}/members.json is not a twin tree "
            f"(kind = {spec.get('kind')!r}); response trees aggregate "
            "with dnsjax_lab.analysis.response.ensemble."
        )
    members = spec["members"]
    if not members:
        raise ValueError("members.json lists no members")

    energy_rows = []
    budget_rows = []
    for record in members:
        series = read_twin(tree / record["dir"])
        cols = {n: v for n, v in series.energies.items() if n != "t"}
        energy_rows.append((record["dir"], series.t_rel, cols))
        if series.budget is not None:
            bcols = {n: v for n, v in series.budget.items() if n != "t"}
            budget_rows.append(
                (record["dir"], series.relative(series.budget["t"]), bcols)
            )
    if budget_rows and len(budget_rows) != len(members):
        raise ValueError(
            "some members carry twin_budget.dat and some do not; "
            "the tree is inconsistent."
        )

    t_rel, stacks, spread = _stack_group("energy", energy_rows, align_atol)
    bundle: dict = {
        "t_rel": t_rel,
        "n_members": len(members),
        "align_spread": spread,
        "members_json": json.dumps(spec),
    }
    names = sorted(stacks)
    for name, arr in stacks.items():
        bundle[f"stack_{name}"] = arr
        bundle[f"mean_{name}"] = arr.mean(axis=0)
        bundle[f"std_{name}"] = arr.std(axis=0)
    if budget_rows:
        t_rel_b, bstacks, spread_b = _stack_group(
            "budget", budget_rows, align_atol
        )
        bundle["align_spread"] = max(spread, spread_b)
        bundle["t_rel_budget"] = t_rel_b
        for name, arr in bstacks.items():
            bundle[f"stack_budget_{name}"] = arr
            bundle[f"mean_budget_{name}"] = arr.mean(axis=0)
            bundle[f"std_budget_{name}"] = arr.std(axis=0)
        names += [f"budget_{n}" for n in sorted(bstacks)]
    # Unicode, never ``dtype=object``: an object array would make the
    # whole bundle unreadable under ``np.load(allow_pickle=False)``,
    # the setting every reader in this package opens with.
    bundle["columns"] = np.array(names)
    if out is not None:
        np.savez_compressed(out, **bundle)
    return bundle


def _window(
    t: np.ndarray, e: np.ndarray, t_min: float, t_max: float
) -> tuple[np.ndarray, np.ndarray]:
    sel = (t >= t_min) & (t <= t_max)
    if sel.sum() < 3:
        raise ValueError(
            f"fewer than 3 samples in the fit window [{t_min}, {t_max}]"
        )
    return t[sel], e[sel]


def fit_exponential_rate(
    t: np.ndarray,
    e: np.ndarray,
    t_min: float,
    t_max: float,
) -> tuple[float, float, float]:
    r"""Fit `$E(t) = E_0 e^{2\lambda t}$` over ``[t_min, t_max]``.

    Least squares on `$\log E$`; returns ``(lam, e0_fit, rms)`` with
    ``lam`` the *Lyapunov* rate (half the log-energy slope, the
    paper's eq. 3.1), ``e0_fit`` the fitted `$E$` at ``t = 0`` of the
    given axis, and ``rms`` the log-residual RMS (fit-quality gauge:
    it grows when the window leaks into the transient or algebraic
    phases).
    """
    tw, ew = _window(t, e, t_min, t_max)
    if (ew <= 0).any():
        raise ValueError("non-positive energies in the fit window")
    slope, intercept = np.polyfit(tw, np.log(ew), 1)
    resid = np.log(ew) - (slope * tw + intercept)
    return (
        float(slope / 2.0),
        float(np.exp(intercept)),
        float(np.sqrt(np.mean(resid**2))),
    )


def fit_linear_rate(
    t: np.ndarray,
    e: np.ndarray,
    t_min: float,
    t_max: float,
) -> tuple[float, float, float]:
    r"""Fit `$E(t) = a + r\,t$` over ``[t_min, t_max]``.

    Returns ``(r, a, rms)`` -- the algebraic-phase growth rate, the
    intercept, and the residual RMS (in energy units).
    """
    tw, ew = _window(t, e, t_min, t_max)
    rate, intercept = np.polyfit(tw, ew, 1)
    resid = ew - (rate * tw + intercept)
    return (
        float(rate),
        float(intercept),
        float(np.sqrt(np.mean(resid**2))),
    )


def distinct_instants(
    times: Sequence[np.ndarray],
    parent_t: Sequence[float],
    paths: Sequence[str],
    atol: float = INSTANT_ATOL,
) -> tuple[list[np.ndarray], int, int]:
    """Sample indices covering each reference instant once, across members.

    *times* holds each member's reference sample times on the absolute
    clock, *parent_t* each member's parent time and *paths* its
    directory.  Returns one ascending index array per member, into its
    *times* -- together they name every distinct instant exactly once
    -- with the instant and sample counts.

    Samples are grouped by proximity in absolute time to *atol*, never
    by a rounded key (:data:`INSTANT_ATOL`).  A shared instant is taken
    from the member whose parent is the latest, the copy closest to the
    run the parents came from: members' copies of one instant part at
    round-off and grow apart at the leading Lyapunov exponent (Design notes,
    "Copies of one reference instant").  Members sharing that parent go by
    path, so the choice depends on the member set and never on the order it is
    given in.  The grouping is transitive: a caller whose member may hold two
    samples within *atol* of each other refuses it first.
    """
    flat = np.concatenate([np.asarray(t, dtype=np.float64) for t in times])
    owner = np.concatenate(
        [np.full(len(t), i, dtype=int) for i, t in enumerate(times)]
    )
    index = np.concatenate([np.arange(len(t)) for t in times])
    order = np.argsort(flat, kind="stable")
    opening = np.ones(order.size, dtype=bool)
    opening[1:] = np.diff(flat[order]) > atol
    instant = np.cumsum(opening) - 1
    # Within each instant: the latest parent first, then the path.
    parents = np.asarray(parent_t, dtype=np.float64)
    path_rank = np.argsort(np.argsort([str(p) for p in paths]))
    by = owner[order]
    ranked = np.lexsort((path_rank[by], -parents[by], instant))
    lead = np.ones(ranked.size, dtype=bool)
    lead[1:] = np.diff(instant[ranked]) != 0
    chosen = order[ranked[lead]]
    keep, owned = index[chosen], owner[chosen]
    picks = [np.sort(keep[owned == i]) for i in range(len(times))]
    return picks, int(opening.sum()), int(flat.size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dnsjax_lab.analysis.twin.ensemble",
        description="Aggregate a twin member tree (see the module docstring).",
        allow_abbrev=False,
    )
    parser.add_argument("--tree", required=True, help="member tree root")
    parser.add_argument("--out", required=True, help="output .npz path")
    parser.add_argument(
        "--align-atol",
        type=float,
        default=_T_ATOL,
        metavar="T",
        help="how far apart two members' samples may be and still be "
        "one row; raise it to stack members recorded on "
        "phase-displaced grids (default: exact alignment)",
    )
    args = parser.parse_args(argv)
    bundle = aggregate_members(args.tree, args.out, align_atol=args.align_atol)
    print(
        f"[twin-ensemble] {bundle['n_members']} members, "
        f"{bundle['t_rel'].shape[0]} samples"
        + (
            f", aligned to {bundle['align_spread']:.6g} in t"
            if args.align_atol > _T_ATOL
            else ""
        )
        + f" -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
