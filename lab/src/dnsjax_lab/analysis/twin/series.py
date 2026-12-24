r"""Readers for the twin driver's scalar streams (JAX-free).

The ``.dat`` streams are read by **name** with the core's
:func:`dnsjax.analysis.read_dat`, re-exported here (its docstring has the
format).

**Rows a resume repeats.**  A resumed member appends to its streams, from
the row of the state it started from.  After a clean stop that row alone
is there twice (the parent segment's final row and the child's ``t0``
row hold the same state at the same ``t``).  A run that went on past the
snapshot it is resumed from leaves more: rows of a trajectory that the
resume went back over.  Every twin reader keeps the **later** run's rows
there and the first copy of the seam's (:func:`kept_rows`), so a series
is one trajectory in ascending ``t``; the files keep every row.

**Off-grid rows.**  Two kinds of row do *not* sit on the
``twin.it_energy`` sampling grid, and at ``it_energy > 1`` both are
routine: the driver's unconditional final row (written whatever the
cadence, so the end-of-run state is never lost), and, when
``outs.it_snapshot`` is not a multiple of ``it_energy``, a resumed
segment's ``t0`` row.  They are real samples, told apart by ``t``, and
kept, so any consumer that needs a *uniform* grid (a centred
difference, an across-member stack) selects it with
:func:`uniform_grid` rather than assuming the raw stream is one, on
the relative times below (:attr:`TwinSeries.t_rel`): the absolute
``t`` column does not resolve the grid, and is refused.

``twin.json`` is the member record the driver writes at the fresh
start (seed, ``e0``, parent snapshot and clock, cadences, git hash,
resolved parameter dump); its ``format_version`` floor here is
:data:`MIN_FORMAT_VERSION`.  A reference snapshot's partner is named by
:func:`partner_of`.

**Relative time is a step count.**  A ``.dat`` row's ``t`` is text at
``outs.stats_precision`` significant digits (9 by default), while
``twin.json`` holds ``parent_t`` as a full double, so ``t - parent_t``
carries a per-member offset of up to half a unit in that last digit:
`$5\times10^{-7}$` at `$t \sim 10^3$`, `$5\times10^{-6}$` at
`$10^4$`.  Members harvested at different times differ by that much,
far above any tolerance an across-member stack can afford.  Every
driver sample sits a whole number of steps after the perturbation,
though, so :func:`relative_time` rounds to that number and returns it
times ``dt``: exact whatever the column's precision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dnsjax.analysis import read_dat  # re-exported
from dnsjax.parameters import Outputs
from dnsjax_lab.analysis import streamio

#: Oldest ``twin.json`` schema this reader understands
#: (``dnsjax_lab.twin.driver.TWIN_FORMAT_VERSION`` is the writer's).
MIN_FORMAT_VERSION: int = 1

#: Significant digits of a ``.dat`` column at the solver's default
#: ``outs.stats_precision``.
_DAT_DIGITS: int = Outputs.model_fields["stats_precision"].default

#: How far a ``.dat`` sample time may read from a whole number of steps
#: after the perturbation, in steps, before :func:`relative_time`
#: refuses to round it onto one.  The driver's samples sit exactly on
#: that grid, so the only thing this bounds is the text column's
#: rounding: rounding recovers the step while that stays under half a
#: step, and a quarter keeps a factor of two in hand.
_SNAP_TOLERANCE: float = 0.25


def partner_of(reference: str | Path) -> Path:
    """The twin partner's path for a reference ``state*.tar``.

    Mirrors ``dnsjax_lab.twin.driver._partner_path`` -- the naming rule the
    driver writes with -- so callers do not hand-assemble the pair.
    The file is not required to exist.
    """
    reference = Path(reference)
    return reference.with_name(f"{reference.stem}_twin{reference.suffix}")


def kept_rows(t: np.ndarray, where: str = "") -> np.ndarray:
    """The rows of a stream that make one trajectory, ascending in *t*.

    *t* is the stream's time (or step) column in file order.  A row with
    an earlier time anywhere after it was gone back over by a resume and
    is dropped, also past the time the resume reached; of the rows left,
    the first of each time is kept (module docstring, "Rows a resume
    repeats").  A resume's own start row is what marks how far back it
    went: the driver writes it whatever the cadence.

    With *where*, the stream's name, a line is printed when rows were
    gone back over; a clean seam prints nothing.
    """
    t = np.asarray(t)
    if t.size == 0:
        return np.arange(0)
    current = streamio.current_rows(t, where)
    rows = np.flatnonzero(current)
    return rows[np.insert(np.diff(t[rows]) > 0, 0, True)]


def _one_trajectory(path: Path) -> dict[str, np.ndarray]:
    """The columns of a ``.dat`` stream, on its :func:`kept_rows`."""
    columns = read_dat(path)
    rows = kept_rows(columns["t"], str(path))
    return {name: values[rows] for name, values in columns.items()}


def relative_time(
    t: np.ndarray, meta: dict | None, first: float, where: str = ""
) -> np.ndarray:
    r"""Sample times since the perturbation, on the member's step grid.

    ``t - meta["parent_t"]`` rounded to the nearest whole number of
    ``meta["dt"]`` steps (module docstring, "Relative time is a step
    count").  *first*, the stream's own first sample, stands in for
    ``parent_t`` when *meta* is ``None``, and without a recorded
    ``dt`` the difference is returned as it is.

    A member recorded under an absolute-step cadence keeps its phase
    offset: its samples are displaced from the others by whole steps,
    which the rounding preserves exactly, so an ensemble stack still
    sees that displacement and still refuses it.

    Raises when a sample reads more than :data:`_SNAP_TOLERANCE` of a
    step off that grid, which the driver cannot write: either the
    column's precision cannot resolve ``dt`` at this ``t`` or
    ``twin.json`` does not describe this stream.  *where* names the
    member in that message.
    """
    if meta is None:
        return t - float(first)
    rel = t - float(meta["parent_t"])
    dt = meta.get("dt")
    if not dt or rel.size == 0:
        return rel
    steps = np.rint(rel / dt)
    off = float(np.max(np.abs(rel / dt - steps)))
    if off > _SNAP_TOLERANCE:
        raise ValueError(
            f"{where}: sample times read up to {off:.2f} of a step "
            f"(dt = {dt:g}) off a whole number of steps after "
            f"parent_t = {meta['parent_t']!r}, which no dnsjax-twin "
            "stream carries: either the .dat time column (written at "
            "outs.stats_precision significant digits) cannot resolve "
            "dt at this t, or twin.json does not belong to this "
            "stream."
        )
    return steps * dt


@dataclass(frozen=True)
class TwinSeries:
    """One member directory's twin streams.

    ``energies`` are the ``twin.dat`` columns and ``budget`` the
    ``twin_budget.dat`` ones (``None`` when the stream was disabled),
    both seam-deduplicated, with ``t`` inside each dict.  ``meta`` is
    the parsed ``twin.json`` (``None`` when absent -- e.g. a stream
    pair copied without its member record).  ``t_rel`` is the time
    since the perturbation, ``t - meta["parent_t"]`` counted in whole
    steps (:func:`relative_time`; the first sample stands in when
    ``meta`` is missing), and :meth:`relative` maps any other time
    array of the member -- the budget's -- the same way.
    """

    path: Path
    energies: dict[str, np.ndarray]
    budget: dict[str, np.ndarray] | None
    meta: dict | None

    @property
    def t(self) -> np.ndarray:
        """The ``twin.dat`` sample times, absolute."""
        return self.energies["t"]

    @property
    def t_rel(self) -> np.ndarray:
        """:attr:`t` as time since the perturbation (:meth:`relative`)."""
        return self.relative(self.t)

    def relative(self, t: np.ndarray) -> np.ndarray:
        """*t*, one of this member's absolute time columns, relative."""
        first = float(self.t[0]) if self.t.size else 0.0
        return relative_time(t, self.meta, first, where=str(self.path))


def read_twin(directory: str | Path = ".") -> TwinSeries:
    """Read a member directory's ``twin.dat`` (+ budget + record)."""
    directory = Path(directory)
    dat = directory / "twin.dat"
    if not dat.is_file():
        raise FileNotFoundError(f"no twin.dat in {directory}")
    energies = _one_trajectory(dat)

    budget = None
    budget_path = directory / "twin_budget.dat"
    if budget_path.is_file():
        budget = _one_trajectory(budget_path)

    meta = None
    meta_path = directory / "twin.json"
    if meta_path.is_file():
        with open(meta_path) as fh:
            meta = json.load(fh)
        version = int(meta.get("format_version", 0))
        if version < MIN_FORMAT_VERSION:
            raise ValueError(
                f"{meta_path}: format_version {version} predates the "
                f"reader floor {MIN_FORMAT_VERSION}; re-run the member "
                "with the current driver."
            )
    return TwinSeries(
        path=directory, energies=energies, budget=budget, meta=meta
    )


def budget_sums(budget: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    r"""Per-component sums of the budget columns.

    Returns ``P_<x>`` / ``T_<x>`` for ``x`` in ``dU`` / ``du1`` /
    ``du2`` (the individual `$-\langle a\cdot(b\cdot\nabla)c\rangle$`
    columns grouped by their ``a`` slot), alongside the stream's own
    ``eps_*`` and ``*_tot`` columns, so the per-component balance
    `$\partial_t E_X = P_X + T_X - \epsilon_X$` is directly
    plottable.
    """
    out: dict[str, np.ndarray] = {"t": budget["t"]}
    for x in ("dU", "du1", "du2"):
        for kind in ("P", "T"):
            cols = [n for n in budget if n.startswith(f"{kind}_{x}(")]
            if not cols:
                raise ValueError(
                    f"no {kind}_{x}(...) columns in the budget stream"
                )
            out[f"{kind}_{x}"] = sum(budget[n] for n in cols)
        out[f"eps_{x}"] = budget[f"eps_{x}"]
    for name in ("P_tot", "T_tot", "eps_tot"):
        out[name] = budget[name]
    return out


#: Per-component ``(production, transport)`` term counts in the budget
#: stream, keyed by the ``a`` slot of the
#: `$-\langle a\cdot(b\cdot\nabla)c\rangle$` triples (``_PRODUCTION``
#: / ``_TRANSPORT`` in :mod:`dnsjax_lab.twin.diagnostics`).
_TERM_COUNTS: dict[str, tuple[int, int]] = {
    "dU": (3, 4),
    "du1": (4, 4),
    "du2": (5, 4),
}


@dataclass(frozen=True)
class ClosureResiduals:
    r"""Relative budget-closure residuals of one member.

    ``components`` holds the three per-component residuals of
    `$\partial_t E_X = P_X + T_X - \epsilon_X$` (``dU`` / ``du1`` /
    ``du2``) plus ``T_tot``.  Each is a maximum over the sample
    times, normalized to read as a fraction: ``0`` is exact closure,
    ``1`` a residual as large as the budget itself.  ``n_samples``
    is how many budget rows contributed, ``dt`` the ``twin.dat``
    sample spacing the derivative used.  Indexing delegates to
    ``components``, so ``res["du1"]`` works.
    """

    components: dict[str, float]
    n_samples: int
    dt: float

    def __getitem__(self, key: str) -> float:
        return self.components[key]


class GridResolutionError(ValueError):
    """A time column too coarse for :func:`uniform_grid`'s tolerance."""


#: How far off its cadence grid, in units of the last digit a default
#: ``.dat`` column prints at the column's largest ``|t|``, a sample
#: makes :func:`uniform_grid` refuse the column rather than mask the
#: sample (its docstring says why).
_GRID_NEAR_MISS_UNITS: float = 2.0


def _print_unit(t: np.ndarray) -> float:
    """The last digit a default ``.dat`` column prints at ``max |t|``."""
    top = float(np.max(np.abs(t)))
    if top == 0.0:
        return 0.0
    return float(10.0 ** (np.floor(np.log10(top)) + 1 - _DAT_DIGITS))


def uniform_grid(t: np.ndarray) -> tuple[float, np.ndarray]:
    r"""The sampling interval of *t*, and the mask of samples on it.

    *t* is a time column exact to rounding on its own grid: a
    member's step-counted relative times (:attr:`TwinSeries.t_rel`,
    :meth:`TwinSeries.relative`), never a ``.dat`` column's absolute
    ``t`` (module docstring, "Relative time is a step count").

    The cadence is the **median** positive gap: the stream is a
    uniform grid plus a handful of off-grid rows (module docstring),
    at most two per resume segment against hundreds of samples, so the
    median is the cadence and the strays cannot move it.  A sample is
    on the grid when its phase `$(t - t_0) \bmod \Delta t$` matches
    the median phase -- taken modulo, not by index, so an off-grid
    *interior* row (a resume seam) shifts nothing after it, and an
    off-grid **first** row is itself excluded rather than defining a
    grid nothing else sits on.

    A sample whose phase misses the median by more than the tolerance
    (`$10^{-6}\Delta t$`) but by less than two units of the last digit
    a ``.dat`` column prints at the largest `$|t|$` (at the default
    ``outs.stats_precision`` of 9 significant digits, `$10^{-6}$`
    below `$t = 1000$`, `$10^{-5}$` below `$10^4$`) is the rounding of
    a printed column, not a row the driver writes.  Those sit a whole
    number of steps off the grid, and at relative times below `$10^4$`
    any step of `$2\times10^{-5}$` or more clears the band.  An
    absolute ``.dat`` ``t`` falls inside it where the printed decimals
    change, at `$t = 1000$`: its phase moves by up to about
    `$5\times10^{-6}$`, against a tolerance of `$2.5\times10^{-9}$`
    at ``it_energy = 1`` and ``dt = 0.0025``.  Such a column is refused
    (:class:`GridResolutionError`) rather than masked down to the rows
    its rounding happens to keep.  A tolerance widened to the print
    precision would keep the column instead, but would read a real
    off-grid row as on the grid wherever a step falls inside it.  The
    band is that of the default precision: a column printed at fewer
    digits can miss by more and still be masked.

    Returns ``(dt, mask)``.  Raises :class:`ValueError` when *t* is too
    short, has no positive gap, or leaves fewer than three samples on
    the grid, and :class:`GridResolutionError` when it holds a sample
    inside that band.
    """
    if t.size < 3:
        raise ValueError(
            f"need at least 3 twin.dat samples to difference, got {t.size}"
        )
    steps = np.diff(t)
    positive = steps[steps > 0]
    if positive.size == 0:
        raise ValueError("twin.dat sample times do not increase")
    dt = float(np.median(positive))
    tol = 1e-6 * dt
    resid = np.mod(t - t[0], dt)
    # Fold onto (-dt/2, dt/2] so a phase slightly under dt and one slightly
    # over 0 are the same phase.
    resid = np.where(resid > 0.5 * dt, resid - dt, resid)
    miss = np.abs(resid - float(np.median(resid)))
    on_grid = miss <= tol
    if int(on_grid.sum()) < 3:
        raise ValueError(
            "twin.dat has fewer than 3 samples on its own cadence grid "
            f"(dt = {dt:.6g}, {int(on_grid.sum())} of {t.size} rows); "
            "the centred difference below needs a single fixed cadence"
        )
    band = _GRID_NEAR_MISS_UNITS * _print_unit(t)
    near = ~on_grid & (miss < band)
    if near.any():
        raise GridResolutionError(
            f"{int(near.sum())} of {t.size} sample times miss the "
            f"cadence grid (dt = {dt:.6g}) by up to "
            f"{float(miss[near].max()):.3g}, under {band:.3g} (two "
            "printed units of a .dat column at this |t|), where no "
            "dnsjax-twin row sits: the time column does not resolve "
            "the grid.  Pass step-counted relative times "
            "(TwinSeries.t_rel, series.relative_time), not a .dat "
            "stream's absolute t."
        )
    return dt, on_grid


def closure_residuals(series: TwinSeries) -> ClosureResiduals:
    r"""Budget-closure residuals of a member's twin streams.

    Per component `$X$`, the centred-difference `$\partial_t E_X$`
    from ``twin.dat`` is compared against `$P_X + T_X - \epsilon_X$`
    from ``twin_budget.dat`` at every budget sample time that has an
    energy sample on both sides, and the largest absolute mismatch is
    normalized by the largest magnitude either side reaches.
    ``T_tot`` -- which cancels pairwise by parts, so vanishes
    continuously rather than balancing anything -- is normalized by
    the largest individual transport term instead.

    What remains is discrete truncation error (pressure work against
    the interior divergence residual, the FD integration-by-parts
    defect of the wall-normal transport) plus the `$O(\Delta t^2)$`
    stepping error; the dissipation is evaluated in the operator form
    the implicit viscous update applies, so the viscous part
    closes exactly (:mod:`dnsjax_lab.twin.diagnostics`, "Dissipation
    form").  The residuals therefore **converge under refinement**,
    which is the property worth asserting of them -- a missing or
    mis-signed term would not.

    The derivative uses the ``twin.dat`` spacing rather than the run's
    ``step.dt``, so it is correct at any ``twin.it_energy``, and the
    energies are first restricted to their own cadence grid
    (:func:`uniform_grid`), so the driver's unconditional final row and
    a resume seam's ``t0`` row are skipped rather than corrupting the
    index mapping.  Both streams' times are read as step counts
    (:func:`relative_time`), so that matching is exact however few
    digits the text columns carry.  Raises :class:`ValueError` when the
    budget stream is absent, is structurally not a twin budget, carries
    fewer than three on-grid energy samples, or leaves no interior
    sample.
    """
    if series.budget is None:
        raise ValueError(
            f"{series.path}: no twin_budget.dat; re-run the member with "
            "twin.it_budget set"
        )
    energies, budget = series.energies, series.budget
    missing = [c for c in ("E_dU", "E_du1", "E_du2") if c not in energies]
    if missing:
        raise ValueError(
            f"{series.path}: twin.dat has no {', '.join(missing)} "
            "column; the closure check compares the budget against "
            "the three-bin energies, so the member needs twin.bins "
            "set (it is off by default -- the scale-resolved "
            "twin_ybudget.bin stream is checked differently)."
        )

    p_all = [n for n in budget if n.startswith("P_") and n != "P_tot"]
    t_all = [n for n in budget if n.startswith("T_") and n != "T_tot"]
    if len(p_all) != 12 or len(t_all) != 12:
        raise ValueError(
            f"{series.path}: expected 12 production and 12 transport "
            f"columns, found {len(p_all)} and {len(t_all)}"
        )

    # The energies on their own cadence grid *first* (docstring).
    t_rel = series.t_rel
    dt, on_energy_grid = uniform_grid(t_rel)
    t_e = t_rel[on_energy_grid]
    energies = {n: v[on_energy_grid] for n, v in energies.items()}
    t_b = series.relative(budget["t"])
    tol = 1e-6 * dt
    # Budget rows land on that grid by construction (both are sampled
    # before the same step), except the budget stream's own
    # unconditional final row, which can fall off a cadence.  Locate
    # each by *value* -- not by a grid index, which a gap in the energy
    # samples would offset -- and keep only those whose two immediate
    # neighbours are `$\mp\Delta t$` away, as the centred difference
    # below needs; anything else is skipped rather than mis-paired.
    idx = np.clip(
        np.searchsorted(t_e, t_b - 0.5 * dt), 0, t_e.size - 1
    ).astype(int)
    lo, hi = (
        np.clip(idx - 1, 0, t_e.size - 1),
        np.clip(idx + 1, 0, t_e.size - 1),
    )
    on_grid = (
        (idx > 0)
        & (idx + 1 < t_e.size)
        & (np.abs(t_e[idx] - t_b) < tol)
        & (np.abs(t_e[idx] - t_e[lo] - dt) < tol)
        & (np.abs(t_e[hi] - t_e[idx] - dt) < tol)
    )
    if not on_grid.any():
        raise ValueError(
            f"{series.path}: no budget sample has an energy sample on "
            "both sides; the two cadences do not overlap"
        )
    k = np.flatnonzero(on_grid)
    i = idx[k]

    out: dict[str, float] = {}
    for x, (n_p, n_t) in _TERM_COUNTS.items():
        p_cols = [n for n in budget if n.startswith(f"P_{x}(")]
        t_cols = [n for n in budget if n.startswith(f"T_{x}(")]
        if len(p_cols) != n_p or len(t_cols) != n_t:
            raise ValueError(
                f"{series.path}: component {x} has {len(p_cols)}/"
                f"{len(t_cols)} production/transport columns, "
                f"expected {n_p}/{n_t}"
            )
        dedt = (energies[f"E_{x}"][i + 1] - energies[f"E_{x}"][i - 1]) / (
            2 * dt
        )
        rhs = (
            sum(budget[n][k] for n in p_cols)
            + sum(budget[n][k] for n in t_cols)
            - budget[f"eps_{x}"][k]
        )
        scale = float(max(np.abs(dedt).max(), np.abs(rhs).max()))
        out[x] = (
            0.0 if scale == 0.0 else float(np.abs(dedt - rhs).max() / scale)
        )

    t_scale = float(np.abs(np.stack([budget[n] for n in t_all])).max())
    out["T_tot"] = (
        0.0
        if t_scale == 0.0
        else float(np.abs(budget["T_tot"]).max() / t_scale)
    )
    return ClosureResiduals(components=out, n_samples=int(k.size), dt=dt)
