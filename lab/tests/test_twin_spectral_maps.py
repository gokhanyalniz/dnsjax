r"""Premultiplied `$(\lambda, y)$` maps (``twin_spectral_maps.py``).

``lab/scripts/twin_spectral_maps.py`` turns the twin `$(y, k)$` streams
into figures, and everything between the stored entry and the drawn
contour is arithmetic this file pins.  The streams are built **in
memory** -- ``_record_dtype`` on a synthetic sidecar, then a
structured array -- so no case needs a solver run, and the cases that
exercise the reader write those same bytes into a temporary directory.

matplotlib is not a solver dependency (the ``plots`` group), so the
script skips with a message rather than failing where it is absent.

What each case pins:

1. **Premultiplication.** A `$k$`-premultiplied panel is
   `$m \times \text{entry} \times V$` in the unit conversion its
   stream asks for, on both marginals and both ``kind``s; the
   `$m = 0$` column is gone, the wavelength axis ascends, and
   ``--premultiply none`` / ``--no-volume-fac`` drop exactly their own
   factor.
2. **The ``ky`` convention.** Its second factor is the wall distance
   *in the plotted units*, so a ratio's wall/outer ratio is
   `$Re_\tau$` under ``ky`` against `$1$` under ``k`` -- the asymmetry
   the script's docstring documents ("Premultiplication"), asserted here
   so it cannot change silently in either direction -- and an energy,
   `$E/u_\tau^2$` in both systems, carries nothing more.
3. **`$E^{\mathrm{ref}}$`.** The total-in-`$(y, k)$` reference energy
   less its `$(0, 0)$` mode, contracted with the quadrature weights
   and averaged over the **distinct** absolute instants of the member
   set: the dedup counts a pair straddling
   :data:`~twin_spectral_maps._T_ATOL` once, keeps a shared instant's
   copy from the member with the latest parent (the path breaking a
   tie) whatever the member order, a doctored second
   marginal is refused, and both layouts give one number.  No
   map is drawn over it: a difference map and its reference map are
   both in wall units, and a stream without its reference half, which
   has no `$E^{\mathrm{ref}}$`, still draws its difference maps.
4. **The colour scale is a legend for the visible map.** A peak below
   the ordinate's floor must not set the levels -- under ``--clim
   frame`` and ``--quantile`` as much as under the frozen default --
   and ``--fill contour`` extends exactly where ``--quantile`` can put
   something outside the levels.
5. **The sign family is declared.** A budget term that never goes
   negative still draws signed; the declared non-positive
   `$-\mathcal{D}_\Delta$` with a round-off positive draws signed and
   says so; ``--signs-from-data`` infers both instead.
6. **The fold.** ``mean`` averages `$j$` with `$n_y-1-j$` without
   double counting the mid-plane, ``upper`` relabels its rows with the
   opposite half's wall distances, and the grid preconditions each
   mode needs are the ones checked.
7. **The reader.** Members meet on relative time to a tolerance and
   the shared grid is their intersection; ``stride`` / ``first`` /
   ``last`` clip it; a member that is not the same flow, and a stream
   whose own samples are closer than the tolerance, are both refused.
   So is a set whose grids are out of *phase* -- ``--align-atol``
   accepts one, up to half a cadence -- while a member merely
   covering another stretch of the clock is not confused with it.
8. **The two decorrelations.** `$\mathcal{R}$` and `$\mathcal{R}^k$`
   over :func:`~twin_spectral_maps.map_divisor`'s divisors: the
   `$(0, 0)$` mode off the reference and not off the perturbation,
   the summed panel one ratio of sums, the premultiplier reaching the
   second and not the first, ``volume_fac`` / the unit conversion
   reaching neither.  A saturated pair reads exactly 1, and an empty
   reference reads ``nan`` without touching a colour scale.
9. **The divisor is symmetrized before the fold.** On a deliberately
   asymmetric reference, ``--half mean`` gives the ratio of the
   folded halves rather than the mean of the two ratios, which is
   what makes the answer independent of the order.
10. **The `$k$`-sum.** Marginal-free on both stream layouts, and
    what each half of a decorrelation counts: every mode of the
    perturbation, every mode but `$(0, 0)$` of the reference.  Read in
    chunks, it is the whole-field sum.
11. **Spacetime.** The `$(y, t)$` map is that `$k$`-sum in the
    plotted units, folded and never premultiplied; its colour range
    sees only the columns the box shows; the logarithmic floor is the
    higher of *decades* below the peak and the smallest positive
    value; a signed series gets no logarithmic figure and a
    one-sample selection none at all; and the ``.npz`` beside the
    pair carries the drawn arrays and every factor behind them.
12. **End to end.** ``main()`` on a two-member set draws the
    difference-spectra and budget marginals and their shape maps,
    each tracked series with its ``_track`` directory, and nothing
    else; ``--no-budget`` drops both budget sets, and each opt-in
    switch adds exactly its own family -- ``--reference`` and
    ``--decorr-k`` each needing ``--spacetime`` as well before their
    spacetime map.  A budget figure, shape or not, is three columns of
    the spectra's panels.  The same set and switches hold on both
    layouts, an ``x0`` tag only where the stream has the plane and
    never by default, and no tag for ``xz00``.
13. **The budget is the balance.** The panels are the balance terms
    regrouped from the stored densities, each read the same way by
    all three readers, in the rows of the 3 x 3 grid; a map's pressure
    panel leaves out the driving input its `$m = 0$` column would
    hold, a spacetime map's carries it in the same place (the stored
    ``Wp``), so those panels add up to the ``sum``, which stays the
    stored one and is titled `$\partial_t E_\Delta$`; a contribution's
    minus sign leads its title; and a stream of other terms is refused.
14. **The budget grid.** Three columns whatever ``--ncols`` says, at
    the panel size ``--width`` fits to ``--ncols`` columns, so a
    budget figure is wider than ``--width`` rather than
    narrower-paneled; the nine panels sit row by row.
15. **``--clim ramped``.** Each frame's range is the extremes of every
    frame so far past the perturbation: it contains the frame's own,
    never shrinks, holds an earlier extreme through a dip, ramps the
    two sides of a signed panel separately, is the range of the frame
    holding the extreme from there on, and is what the figure's levels
    are read from.  The perturbation, the record at
    `$t_\mathrm{rel} = 0$`, is drawn as under ``--clim frame`` and its
    extremes reach no later frame; a selection without it ramps from
    its own first frame.
16. **Peak tracking.** The centroid of the frame's own top band
    (:func:`~twin_spectral_maps.peak_centroid`) sits at the centre of
    a symmetric band, takes in the edge cell exactly at the threshold,
    sees only the rows the box shows, averages `$y$` itself on a
    linear ordinate, and is ``nan`` with nothing positive.  Exactly
    the tracked panels carry it, it is the same under every
    ``--clim``, and its figure and ``.npz`` are written beside the
    frames.
17. **The reference's own stream.** A reference on half the
    difference cadence (``twin.it_yspectra_ref``) normalizes over its
    own samples and refuses a reference map only at the frames it
    lacks.  A member that holds the reference inside the difference
    records, or that names no ``suffixes``, is refused.
18. **Shape maps.** Each panel of each frame is the absolute panel
    premultiplied by `$k\,y^+$`, over the frame's peak of its figure's
    reference panel -- the summed spectrum, the production -- on the rows
    the box shows, whatever ``--premultiply`` says, the same in wall
    and outer units and without ``volume_fac``, and the same in every
    frame of one shape grown by decades; only the reference panel's
    title reports that peak, a zero field keeps zeros; under ``--clim
    series`` and ``frame`` the reference panel's levels are frozen on the
    series -- `$[0, 1]$` for the spectra -- and every other panel's
    are its own frame's, while ``--clim ramped`` ramps every panel on
    the frames so far past the perturbation, whose frame it draws as
    ``--clim frame`` does; and ``--quantile`` reaches none of them.
19. **History maps.** The `$(y, t)$` map is the `$k$`-summed map times
    the plotted wall distance, the `$(\lambda, t)$` map, untouched by
    ``--no-volume-fac``, the wall-normal average over the doubled
    half-channel weights times `$m$` with `$m = 0$` dropped, ascending
    in wavelength and in wall units -- each premultiplied after its
    sum; the two read one total; a shape history's rows reach 1 in any
    unit system; the budget history's production is its two parts; and
    the renderer writes the figures and ``.npz`` the family promises,
    the logarithmic one only for an absolute non-negative history.
20. **Quantile lines** sit at their fractions of a uniform density in
    `$\ln x$` (in `$x$` on a linear axis), and an empty or negative
    row has none.
21. **Size and tilt.** A Gaussian planted in `$(\ln\lambda, \ln y)$`
    comes back with its centroid and covariance; a constant factor
    moves nothing (the moments are ratios over the mass); a signed
    map's moments are its positive part's, the negative share
    reported; the ellipse is `$d^\top C^{-1} d = 1$`; every tracked
    frame carries its moments; and ``--no-frames`` writes the tracks
    and moments and no frame.
22. **The moment budget closes.** On a stream whose terms add up to
    `$\partial_t e$`, the per-term rates sum to the moments' own
    rates in physical space and on both marginals, and two streams on
    different frames are refused.  Its rows write the energy-weighted
    means `$\mu_{\ln y}$`, `$\mu_{\ln\lambda}$`, never a bracket,
    which would read as a volume average.
23. **Front times** take the last upward crossing of the level,
    interpolated, so a dip below it is not the crossing; a cell never
    above it is ``nan``, one never below it the first time -- which
    is every cell of a saturated pair.  The title writes the
    reference's time average `$\bar r$`, never a bracket.
24. **Growth laws.** A curve built to grow exponentially, then
    decorrelate at a constant rate, is marked with both rates; the
    global curve aligns the members' ``twin.dat`` on whole steps,
    keeping every row of a member whose printed ``t`` loses a decimal
    at ``t = 1000``, is
    their geometric mean, records its source and falls back to the
    spectra totals without one; a band's budget rates are its own
    terms over its own energy; the summary figure states the rates in
    `$u_\tau/h$`, the onset's as its longest window's and the late one
    as `$\kappa$`, never `$\nu$`, the viscosity; and it draws a window
    with no positive rate -- inside saturation, its energy drifting
    down -- rather than failing on it.  Its `$\gamma$`-`$R$` panel
    shades the members' standard error of `$\gamma$`, whose mean is the
    drawn `$\gamma$`, and none for one member; given the two Lyapunov
    references (each `$> 0$`), it draws them at `$2\lambda_1$` in
    `$u_\tau/h$`, inside its limits and named in its legend, and the
    ``.npz`` records them.
25. **Presented units.** Time is `$t\,u_\tau/h$` and a rate per
    `$h/u_\tau$` whatever ``--outer-units`` says, each with its wall
    unit a factor of `$Re_\tau$` away; both headers state both times;
    an energy is `$E/u_\tau^2$` in both systems and a budget term
    `$Re_\tau$` apart; and ``--align-atol`` reaches the reader as the
    same code-time tolerance read in `$h/u_\tau$` or, under
    ``--input-code-units``, in `$h/U_\mathrm{cl}$`, exact alignment
    when unset.
26. **The read cap.**  A member set opened under a cap, one member of
    each reference layout, reads every field, `$k$`-sum, reference
    scale and member energy bitwise as the memory maps do, through
    stand-ins; and ``main()`` under ``--read-cap``, with ``np.memmap``
    and ``np.fromfile`` refusing, renders the whole-run families of
    both streams into ``.npz`` arrays equal to an uncapped run's -- no
    read goes around the cap -- and lifts the cap on return.
27. **Growth of a known law.** Members whose saturation fraction is one
    curve in every mode give it back in the total, every band, row and
    part, and a balance that adds up to its rate gives that too: with
    unequal ``dt``, unequal ``twin.dat`` cadences, a member whose record
    names no ``dt`` and a displaced one, each still on ``twin.dat``; with
    a ``twin.dat`` coarser than the frames, off the spectra.  A budget on
    another cadence leaves its panels out and says so, and one frame
    writes the data and says why there is no figure.
28. **Windows.** A `$\gamma$`-`$R$` curve starts at its largest rate,
    a logistic holds a decorrelation window at 0.89 of its rate, and a
    power law an "exponential" one over a fifth of its time.
29. **What cannot be drawn is said.** Each flag nothing serves prints
    its own reason; a difference that is zero throughout runs every
    family; a ``--re`` the run did not have, members at two ``phys.re``,
    a stride of 0 and a reference sidecar of another grid are refused.
30. **Two cadences.** Members on cadences 2 and 3 meet on every sixth
    step whatever their lengths; the report counts the times *every*
    member has; and the ``--align-atol`` a refusal advises is accepted,
    at half a cadence too, with one sample to a frame.
31. **Clipped scales.** ``--quantile`` bounds the levels of either sign
    family and the frozen and ramped ranges, on the box ``--xlim`` sets
    as well; a front's colours and its level's symbol follow theirs; a
    running mean wider than the axis is the axis's mean.
32. **Records.** The `$k$`-sum check reads every stored density, an
    inferred sign reaches the colours, and the ``.npz`` files and frame
    names record what the selection was cut from.

Usage::

    uv run --group plots python lab/tests/test_twin_spectral_maps.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import matplotlib
except ImportError:  # pragma: no cover - the plots group is optional
    print(
        "matplotlib is not installed (the `plots` dependency group); "
        "skipping.  Run with:\n  uv run --group plots python "
        "lab/tests/test_twin_spectral_maps.py"
    )
    raise SystemExit(0) from None

matplotlib.use("Agg")

import twin_spectral_maps as tsm  # noqa: E402
from dnsjax_lab.analysis import streamio  # noqa: E402
from dnsjax_lab.analysis.twin.yspectra import (  # noqa: E402
    MIN_YSPECTRA_REF_VERSION,
)
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.contour import ContourSet  # noqa: E402

# ── Fixtures ─────────────────────────────────────────────────────────

#: A plane-Poiseuille-shaped configuration, small enough that every
#: case is a handful of arrays.  ``RE_TAU``: a representative
#: plane-Poiseuille value at Re = 4200, so the printed inner units look
#: like a run's.
RE, RE_TAU = 4200.0, 178.6
U_TAU = RE_TAU / RE
NY, NKZ, NKX = 33, 6, 5
LX, LZ, VOLUME_FAC = 4.0, 2.0, 2.0
#: The stream's stored terms, which the balance is built from
#: (:func:`~dnsjax_lab.analysis.twin.yspectra.balance_term`).
TERMS = ("P_U", "P_r", "T_ref", "T_self", "V", "eps", "Wp")


def _grid(ny: int = NY) -> np.ndarray:
    """The solver's CGL grid, ascending from the lower wall."""
    return -np.cos(np.arange(ny) * np.pi / (ny - 1))


#: The two on-disk layouts a member can have.
DEFAULT = ("x", "z", "xz00")
WITH_X0 = ("x", "z", "x0", "xz00")


def _meta(stem: str, *, suffixes=DEFAULT, **over) -> dict:
    """A sidecar for *stem*; *over* replaces any key."""
    ny = over.pop("ny", NY)
    y = np.asarray(over.pop("y", _grid(ny)), dtype=float)
    meta = {
        "format_version": tsm.STEMS[stem],
        "system": "plane-poiseuille",
        "ny": ny,
        "n_kz": NKZ,
        "n_kx": NKX,
        "kz_harmonics": list(range(NKZ)),
        "kx_harmonics": list(range(NKX)),
        "lx": LX,
        "lz": LZ,
        "y": [float(v) for v in y],
        "y_weights": [VOLUME_FAC / ny] * ny,
        "volume_fac": VOLUME_FAC,
        "value_dtype": "<f8",
        "suffixes": list(suffixes),
        "twin": {"seed": 1, "e0": 1e-6, "smoothness": 4.0},
    }
    if stem == "twin_yspectra":
        meta["includes_ref"] = False
    else:
        meta["terms"] = list(over.pop("terms", TERMS))
    meta.update(over)
    return meta


def _records(
    meta: dict,
    stem: str,
    n_t: int,
    *,
    t0: float = 100.0,
    seed: int = 0,
    reference: bool = True,
) -> np.ndarray:
    """*n_t* records of *stem*, one time unit apart.

    Those of ``twin_yspectra`` hold the reference's ``r_*`` fields too
    unless *reference* is off: one table to compare a figure against,
    which :func:`_split` parts into the two streams a member has.

    Every stored field is a marginal of a genuine `$(k_z, k_x)$`
    plane -- the budget terms as much as the spectra -- so the two
    marginals of one quantity agree on its total by construction,
    which is what a real stream does and what
    :meth:`~twin_spectral_maps.YSeries._check_marginals` and
    :func:`~twin_spectral_maps.check_k_sum` both demand.  Independent
    draws per stored field would be a stub no stream could produce,
    and would make those guards look untestable rather than tested.
    """
    table = meta | {"includes_ref": reference}
    rec = np.zeros(n_t, dtype=tsm._record_dtype(table, stem))
    rec["t"] = t0 + np.arange(n_t, dtype=float)
    rng = np.random.default_rng(seed)
    stored = meta["suffixes"]
    if stem == "twin_yspectra":
        plane = rng.random((n_t, 3, meta["ny"], NKZ, NKX))
        fields = [("e", 0.3 * plane)]
        if reference:
            fields.append(("r", plane))
        for prefix, field in fields:
            blocks = {
                "x": field.sum(axis=4),
                "z": field.sum(axis=3),
                "x0": field[..., 0],
                "xz00": field[..., 0, 0],
            }
            for suffix in stored:
                rec[f"{prefix}_{suffix}"] = blocks[suffix]
    else:
        for term in meta["terms"]:
            plane = rng.random((n_t, meta["ny"], NKZ, NKX))
            # ``eps`` is a sum of squares in a real stream, and the
            # sign check would rightly complain about a signed one.
            if term != "eps":
                plane = plane - 0.5
            blocks = {
                "x": plane.sum(axis=3),
                "z": plane.sum(axis=2),
                "x0": plane[..., 0],
                "xz00": plane[..., 0, 0],
            }
            for suffix in stored:
                rec[f"{term}_{suffix}"] = blocks[suffix]
    return rec


def _split(meta: dict, rec: np.ndarray):
    """``(records, (ref_meta, ref_records) | None)`` of one member.

    The difference records and the reference stream of a
    ``twin_yspectra`` table *rec*; any other stream's come back as they
    are, with no reference.
    """
    if "r_x" not in rec.dtype.names:
        return rec, None
    ref_meta = {k: v for k, v in meta.items() if k != "includes_ref"}
    ref_meta["format_version"] = MIN_YSPECTRA_REF_VERSION

    def part(meta: dict, stem: str) -> np.ndarray:
        out = np.zeros(rec.size, dtype=tsm._record_dtype(meta, stem))
        for name in out.dtype.names:
            out[name] = rec[name]
        return out

    return (
        part(meta, "twin_yspectra"),
        (ref_meta, part(ref_meta, "twin_yspectra_ref")),
    )


def _member(
    meta: dict,
    rec: np.ndarray,
    *,
    path: str = "m",
    parent: str = "p0",
    parent_t: float | None = None,
) -> tsm._Member:
    """One opened member, without going through the filesystem.

    Resolved the way :func:`~twin_spectral_maps._open_member` resolves
    one, since these members never pass through it.
    """

    def resolve(rec: np.ndarray):
        t = rec["t"].astype(np.float64)
        rows = np.sort(np.unique(t, return_index=True)[1])
        return rows, t[rows]

    rec, ref = _split(meta, rec)
    rows, t_abs = resolve(rec)
    t0 = float(t_abs[0]) if parent_t is None else float(parent_t)
    reference = None
    if ref is not None:
        r_rows, r_t = resolve(ref[1])
        reference = tsm._Reference(ref[1], r_rows, r_t, r_t - t0)
    if "includes_ref" in meta:  # a twin_yspectra sidecar
        meta = meta | {"has_ref": reference is not None}
    return tsm._Member(
        Path(path), meta, rec, rows, t_abs, t_abs - t0, parent, reference
    )


def _series(stem: str, members, **over) -> tsm.YSeries:
    """A series over *members*, every record kept."""
    n = members[0].t_abs.size
    t_rel = members[0].t_rel[:n]
    over.setdefault("ref_rows", tsm.reference_rows(members, t_rel))
    return tsm.YSeries(
        stem=stem,
        members=tuple(members),
        rows=np.stack([m.rows[:n] for m in members]),
        index=np.arange(n),
        t_rel=t_rel,
        t_members=np.stack([m.t_rel[:n] for m in members]),
        meta=members[0].meta,
        **over,
    )


def _write_member(
    directory: Path,
    stem: str,
    meta: dict,
    rec: np.ndarray,
    *,
    parent: str = "parent.tar",
    parent_t: float | None = None,
    ref_every: int = 1,
) -> Path:
    """Write one member's stream(s) and its ``twin.json``.

    *ref_every* thins the reference stream (:func:`_split`), as a
    cadence of its own does.
    """
    directory.mkdir(parents=True, exist_ok=True)
    rec, ref = _split(meta, rec)
    streams = {stem: (meta, rec)}
    if ref is not None:
        streams["twin_yspectra_ref"] = ref[0], ref[1][::ref_every]
    for name, (sidecar, records) in streams.items():
        (directory / f"{name}.json").write_text(json.dumps(sidecar))
        (directory / f"{name}.bin").write_bytes(records.tobytes())
    (directory / "twin.json").write_text(
        json.dumps(
            {
                "parent": parent,
                "parent_t": float(
                    rec["t"][0] if parent_t is None else parent_t
                ),
            }
        )
    )
    return directory


def _raises(call, fragment: str) -> None:
    """*call* must refuse, naming *fragment*."""
    try:
        call()
    except (ValueError, FileNotFoundError, SystemExit) as exc:
        assert fragment in str(exc), f"want {fragment!r}, got: {exc}"
        return
    raise AssertionError(f"expected a refusal naming {fragment!r}")


def _folded(values: np.ndarray, ny: int = NY) -> np.ndarray:
    """The ``--half mean`` fold, written out independently."""
    n_half = (ny + 1) // 2
    return 0.5 * (values[:n_half] + values[::-1][:n_half])


def _symmetric(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """What a ``--half mean`` fold makes of a divisor (case 9)."""
    return 0.5 * (values + np.flip(values, axis=axis))


def _saturated(meta: dict, n_t: int = 3, seed: int = 5) -> np.ndarray:
    r"""A pair that has decorrelated completely.

    `$e = 2(r - r^{00})$`: twice the reference's own energy in every
    mode but the wall-parallel mean, of which the difference field is
    given none.  `$\mathcal{R}$` is then 1 at every plotted mode and
    the `$k$`-summed `$\mathcal{R}^k$` 1 everywhere -- exactly, and
    only because each half counts the modes it is documented to count.

    The reference is held steady in time, so its average is itself,
    and symmetric about the centreline, so the fold has nothing left
    to do and the reading does not lean on case 9's algebra.
    """
    rec = _records(meta, "twin_yspectra", n_t, seed=seed)
    stored = meta["suffixes"]
    for suffix in stored:
        field = rec[f"r_{suffix}"]
        field[:] = field[0]  # steady in time
        field[:] = _symmetric(field, axis=2)  # and R_y-symmetric
    mean_mode = rec["r_xz00"]
    for suffix in stored:
        rec[f"e_{suffix}"] = (
            np.zeros_like(rec[f"e_{suffix}"])
            if suffix == "xz00"
            else 2.0 * tsm.mean_free_spectrum(rec[f"r_{suffix}"], mean_mode)
        )
    return rec


# ── Cases ────────────────────────────────────────────────────────────


def test_premultiplication() -> None:
    r"""A panel is `$m \times$` entry `$\times V$`, in stream units."""
    units = tsm.Units(RE, RE_TAU)
    spectra_meta = _meta("twin_yspectra")
    spectra = _records(spectra_meta, "twin_yspectra", 2)
    budget_meta = _meta("twin_ybudget")
    budget = _records(budget_meta, "twin_ybudget", 2, seed=3)
    cases = (
        # (series, field, harmonic count, box length, stored -> plotted)
        (
            _series("twin_yspectra", [_member(spectra_meta, spectra)]),
            "e_x",
            NKZ,
            LZ,
            lambda v: units.energy(v),
        ),
        (
            _series("twin_ybudget", [_member(budget_meta, budget)]),
            "tr_visc_z",
            NKX,
            LX,
            lambda v: units.rate(v),
        ),
    )
    for series, name, n_k, length, convert in cases:
        stored = series.field(name)[0]
        if series.stem == "twin_yspectra":
            stored = stored.sum(axis=0)
        harmonics = np.arange(1, n_k, dtype=float)

        drawn = tsm.make_map(series, name, 0, options=tsm.MapOptions(units))
        want = convert(stored[:, 1:] * harmonics * VOLUME_FAC)[:, ::-1]
        assert np.allclose(drawn.values, _folded(want)), name
        # ``lambda = L / m``, ascending, with no place for ``m = 0``.
        assert drawn.values.shape[1] == n_k - 1
        assert np.allclose(drawn.lam, np.sort(length / harmonics) * RE_TAU)
        assert np.all(np.diff(drawn.lam) > 0)
        assert np.all(np.diff(drawn.y) > 0)

        # Each factor comes off on its own and takes nothing with it.
        bare = tsm.make_map(
            series, name, 0, options=tsm.MapOptions(units, premultiply="none")
        )
        assert np.allclose(bare.values * harmonics[::-1], drawn.values)
        no_v = tsm.make_map(
            series, name, 0, options=tsm.MapOptions(units, volume_fac=False)
        )
        assert np.allclose(no_v.values * VOLUME_FAC, drawn.values)

        # A single component of the spectra, against the same algebra.
        if series.stem == "twin_yspectra":
            one = tsm.make_map(
                series, name, 0, options=tsm.MapOptions(units), component=0
            )
            per = series.field(name)[0][0]
            assert np.allclose(
                one.values,
                _folded(convert(per[:, 1:] * harmonics * VOLUME_FAC)[:, ::-1]),
            )


def test_ky_is_the_plotted_y() -> None:
    r"""``ky``'s second factor is `$y^+$`, so it carries a `$Re_\tau$`."""
    meta = _meta("twin_yspectra")
    series = _series(
        "twin_yspectra", [_member(meta, _records(meta, "twin_yspectra", 2))]
    )
    wall, outer = tsm.Units(RE, RE_TAU), tsm.Units(RE, RE_TAU, wall=False)

    def draw(name, units, premultiply):
        return tsm.make_map(
            series,
            name,
            0,
            options=tsm.MapOptions(units, premultiply=premultiply),
        )

    k, ky = draw("e_z", wall, "k"), draw("e_z", wall, "ky")
    assert np.allclose(ky.values, k.values * ky.y[:, None])
    assert np.allclose(ky.y, k.y * 1.0)  # the same ordinate, y^+

    # A ratio takes no unit conversion, so its wall/outer ratio *is*
    # the premultiplier's unit dependence.
    for premultiply, factor in (("k", 1.0), ("ky", RE_TAU)):
        got = draw("decorr_k_z", wall, premultiply).values
        want = factor * draw("decorr_k_z", outer, premultiply).values
        assert np.allclose(got, want, equal_nan=True)
    # An energy is E/u_tau^2 in both systems, so it carries nothing
    # more.
    for premultiply, factor in (("k", 1.0), ("ky", RE_TAU)):
        got = draw("e_z", wall, premultiply).values
        want = factor * draw("e_z", outer, premultiply).values
        assert np.allclose(got, want)


def test_reference_scale() -> None:
    r"""`$E^{\mathrm{ref}}$`, and that no map is drawn over it."""
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 4)
    series = _series("twin_yspectra", [_member(meta, rec)])
    w = np.asarray(meta["y_weights"])
    want = np.mean(
        [
            np.einsum("j,cjk->c", w, rec["r_x"][i])
            - np.einsum("j,cj->c", w, rec["r_xz00"][i])
            for i in range(rec.size)
        ],
        axis=0,
    )
    assert np.allclose(series.reference_scale(), want)
    assert np.all(want > 0.0)

    # No map is drawn over it: both maps are plain wall-unit energies
    # (the script's "The reference average").
    units = tsm.Units(RE, RE_TAU)
    options = tsm.MapOptions(units)
    harmonics = np.arange(1, NKZ, dtype=float)
    for name, component in (("e_x", None), ("r_x", 2)):
        stored = series.field(name)[0]
        stored = stored.sum(axis=0) if component is None else stored[component]
        absolute = units.energy(stored[:, 1:] * harmonics * VOLUME_FAC)
        got = tsm.make_map(
            series, name, 0, options=options, component=component
        )
        assert np.allclose(got.values, _folded(absolute[:, ::-1]))
        assert got.title.endswith("/u_\\tau^2$"), got.title
        assert "\n" not in got.title and "mathrm{ref}" not in got.title

    # Both marginals must report the same total; one that does not is a
    # convention slip, not noise.
    doctored = rec.copy()
    doctored["r_z"] *= 1.5
    bad = _series("twin_yspectra", [_member(meta, doctored)])
    _raises(bad.reference_scale, "marginals disagree")

    # A stream without its reference half offers no E_ref at all.
    lean = _series(
        "twin_yspectra",
        [_member(meta, _records(meta, "twin_yspectra", 2, reference=False))],
    )
    _raises(lean.reference_scale, "no reference spectra")
    assert np.isfinite(
        tsm.make_map(lean, "e_x", 0, options=options).values
    ).all()


def test_distinct_instants() -> None:
    """One reference instant is counted once, from the latest parent.

    Samples meet on a tolerance.  The copy of a shared instant counted
    is the one from the member whose parent is the latest, then the
    first by path, whatever order the members are given in.
    """
    meta = _meta("twin_yspectra")
    first = _member(meta, _records(meta, "twin_yspectra", 3), path="a")
    second_rec = _records(meta, "twin_yspectra", 3, t0=101.0, seed=1)
    # 101 reached by different arithmetic: the same instant, off by
    # 2e-7 (far more than rounding, inside ``_T_ATOL``) -- and a
    # rounded key would split the pair.
    second_rec["t"] = np.array([101.0 + 2e-7, 102.0, 103.0])
    second = _member(meta, second_rec, path="b")
    series = _series("twin_yspectra", [first, second])

    picks, n_instants, n_samples = series._distinct_instants()
    assert (n_samples, n_instants) == (6, 4)
    # "b" starts later, so its copies of 101 and 102 are the ones kept.
    assert picks[0].tolist() == [0]
    assert picks[1].tolist() == [0, 1, 2]
    assert sum(p.size for p in picks) == n_instants

    # The copies differ (another seed), so a rule that followed the
    # order given would show here.
    swapped = _series("twin_yspectra", [second, first])
    got = [p.tolist() for p in swapped._distinct_instants()[0]]
    assert got == [[0, 1, 2], [0]], got
    assert np.allclose(
        swapped.reference_scale(), series.reference_scale(), rtol=1e-13
    )

    # A member on the second's parent ties with it, and the path decides.
    third_rec = _records(meta, "twin_yspectra", 3, t0=101.0, seed=2)
    third_rec["t"] = second_rec["t"]
    third = _member(meta, third_rec, path="c")
    for members in ([first, second, third], [third, first, second]):
        kept = _series("twin_yspectra", members)._distinct_instants()[0]
        by_path = {
            str(m.path): p.tolist() for m, p in zip(members, kept, strict=True)
        }
        assert by_path == {"a": [0], "b": [0, 1, 2], "c": []}, by_path

    report = series.reference_report()
    assert "4 distinct instants of 6 samples" in report[0]
    assert "2 parent snapshot(s)" not in report[0]  # both are "p0"

    strided = _series("twin_yspectra", [first, second], ref_stride=2)
    assert "stride 2" in strided.reference_report()[0]


def test_colour_scale_is_a_legend_for_the_box() -> None:
    """A peak below the ordinate's floor sets no level, in any mode."""
    ny = 129
    meta = _meta("twin_ybudget", ny=ny, terms=["eps"])
    rec = np.zeros(1, dtype=tsm._record_dtype(meta, "twin_ybudget"))
    for suffix in meta["suffixes"]:
        rec[f"eps_{suffix}"][:] = 1e-6
    rec["eps_x"][:, 1, :] = 1.0  # y+ ~ 0.05, four rows under the floor
    rec["eps_x"][:, -2, :] = 1.0
    series = _series("twin_ybudget", [_member(meta, rec)])
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    ylim = tsm.y_limits(series, options)
    assert np.isclose(ylim[0], tsm.Y_FLOOR_PLUS)

    panel = ("eps_x", None)
    scales, notes = tsm.scan_panels(series, [panel], options, ylim=ylim)
    visible = scales[panel].hi
    drawn = tsm.make_map(
        series, "eps_x", 0, options=options, non_negative=True
    )
    hidden = float(drawn.drawn()[1].max())
    assert hidden > 1e5 * visible  # the peak the floor hides
    assert not notes  # a stored field, drawn raw, declares no sign

    def levels(**kwargs) -> np.ndarray:
        figure = plt.figure()
        filled = tsm.draw_map(
            figure.add_subplot(),
            drawn,
            units=options.units,
            ylim=ylim,
            **kwargs,
        )
        out = np.asarray(filled.levels)
        plt.close(figure)
        return out

    frozen = levels(data_range=(scales[panel].lo, visible))
    per_frame = levels(data_range=None)
    want = tsm.contour_levels(drawn.drawn(ylim)[1], 10, non_negative=True)
    assert np.array_equal(frozen, per_frame)
    assert np.array_equal(per_frame, want)
    assert per_frame[0] <= visible
    # ... and that is not what the unrestricted rows would have given.
    assert not np.array_equal(
        want, tsm.contour_levels(drawn.drawn()[1], 10, non_negative=True)
    )

    # --quantile clips the peak, and reads it off the same rows.
    clipped = levels(data_range=(scales[panel].lo, visible), quantile=0.99)
    assert clipped[-1] <= 2.0 * visible

    # Only a clipped scale can put something above the top level, so
    # only a clipped scale extends -- the fills agree either way.
    figure = plt.figure()
    plain = tsm.draw_map(
        figure.add_subplot(), drawn, units=options.units, ylim=ylim
    )
    quantiled = tsm.draw_map(
        figure.add_subplot(),
        drawn,
        units=options.units,
        ylim=ylim,
        quantile=0.5,
    )
    assert (plain.extend, quantiled.extend) == ("neither", "max")
    plt.close(figure)


def test_sign_family_is_declared() -> None:
    """One-signed fields are declared; the data only checks it."""
    meta = _meta("twin_ybudget")
    rec = np.zeros(2, dtype=tsm._record_dtype(meta, "twin_ybudget"))
    rec["t"] = [0.0, 1.0]
    for suffix in meta["suffixes"]:
        rec[f"P_U_{suffix}"][:] = 1.0  # signed, but never negative here
        rec[f"eps_{suffix}"][:] = 1.0
    rec["eps_x"][:, [10, NY - 1 - 10], 3] = -1e-14  # a round-off dip
    series = _series("twin_ybudget", [_member(meta, rec)])
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    ylim = tsm.y_limits(series, options)
    panels = [("prod_x", None), ("diss_x", None), ("sum_x", None)]

    scales, notes = tsm.scan_panels(series, panels, options, ylim=ylim)
    assert scales[("prod_x", None)].non_negative is False
    assert scales[("sum_x", None)].non_negative is False
    # Declared non-positive, and drawn on the signed scale all the same.
    assert scales[("diss_x", None)].non_negative is False
    assert len(notes) == 1 and "round-off" in notes[0]
    assert "diss_x" in notes[0] and "non-positive" in notes[0]

    inferred, _ = tsm.scan_panels(
        series, panels, options, declared=False, ylim=ylim
    )
    assert inferred[("prod_x", None)].non_negative is True
    assert inferred[("diss_x", None)].non_negative is False

    # Zero sits on the colour map's neutral centre however lopsided the
    # trim, which is what makes a one-sided signed term readable.
    signed = tsm.contour_levels(
        np.array([[-0.3, 1.0]]), 10, non_negative=False
    )
    assert 0.0 not in signed
    shaded, _ = tsm.band_colors(signed, "RdBu_r", non_negative=False)
    middles = 0.5 * (signed[:-1] + signed[1:])
    zero_band = int(np.argmin(np.abs(middles)))
    assert np.allclose(
        shaded(zero_band), plt.get_cmap("RdBu_r")(0.5), atol=1e-12
    )


def test_fold() -> None:
    """`$R_y$`, and the grid preconditions each mode needs."""
    y = np.linspace(-1.0, 1.0, 5)  # the pairing, not the CGL grid
    assert np.allclose(tsm._half_grid(y, "mean"), [0.0, 0.5, 1.0])
    values = np.arange(5.0)[:, None] * np.ones((1, 3))
    mean, distance = tsm._select_half(values, y, "mean")
    assert np.allclose(distance, [0.0, 0.5, 1.0])
    assert np.allclose(mean[:, 0], [2.0, 2.0, 2.0])  # j with n-1-j
    assert mean[-1, 0] == values[2, 0]  # the mid-plane, counted once
    assert np.allclose(
        tsm._select_half(values, y, "lower")[0][:, 0], [0, 1, 2]
    )
    assert np.allclose(
        tsm._select_half(values, y, "upper")[0][:, 0], [4, 3, 2]
    )

    # An even n_y has no mid-plane row and pairs every row.
    even = np.linspace(-1.0, 1.0, 4)
    assert np.allclose(tsm._half_grid(even, "mean"), 1.0 + even[:2])
    assert tsm._select_half(np.zeros((4, 2)), even, "mean")[0].shape == (2, 2)

    # ``lower`` needs no symmetry: 1 + y is its rows' wall distance
    # whatever the far half does.  ``mean`` and ``upper`` do need it.
    skew = np.array([-1.0, -0.2, 0.5, 1.0])
    assert np.allclose(tsm._half_grid(skew, "lower"), [0.0, 0.8])
    for mode in ("mean", "upper"):
        _raises(lambda m=mode: tsm._half_grid(skew, m), "not symmetric")
    _raises(lambda: tsm._half_grid(y[::-1], "mean"), "not ascending")
    _raises(lambda: tsm._half_grid(y, "both"), "mean/lower/upper")


def test_open_series() -> None:
    """The shared grid, its selection, and what a member set may be."""
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        meta = _meta("twin_yspectra")
        first = _records(meta, "twin_yspectra", 8, t0=100.0)
        second = _records(meta, "twin_yspectra", 6, t0=150.0, seed=1)
        _write_member(root / "a", "twin_yspectra", meta, first, parent_t=100.0)
        _write_member(
            root / "b", "twin_yspectra", meta, second, parent_t=150.0
        )
        pair = [root / "a", root / "b"]

        series = tsm.open_series(pair, "twin_yspectra")
        assert series.n_members == 2
        assert np.allclose(series.t_rel, np.arange(6.0))  # the intersection
        # A shorter member costs the shared grid samples, and the
        # report says so member by member -- the catch-all that keeps
        # a collapsed grid from being silent whatever collapsed it.
        report = series.grid_report()
        assert report is not None and "6 of 8" in report, report
        assert "b 6" in report, report
        assert tsm.open_series(
            [root / "a"], "twin_yspectra"
        ).grid_report() is (None)
        assert np.allclose(
            series.field("e_xz00")[0],
            0.5 * (first["e_xz00"][0] + second["e_xz00"][0]),
        )
        assert np.allclose(
            tsm.open_series(pair, "twin_yspectra", stride=2).t_rel,
            [0.0, 2.0, 4.0],
        )
        assert np.allclose(
            tsm.open_series(pair, "twin_yspectra", first=1, last=3).t_rel,
            [1.0, 2.0, 3.0],
        )
        assert tsm.open_series(pair, "twin_yspectra").index.tolist() == [
            0,
            1,
            2,
            3,
            4,
            5,
        ]

        # A member whose grid was written in single precision is on the
        # same grid, and folds.
        angles = np.arange(NY, dtype=np.float32) * np.float32(np.pi)
        rounded = (-np.cos(angles / np.float32(NY - 1))).astype(float)
        assert 1e-6 > np.abs(rounded + rounded[::-1]).max() > 1e-12
        single = _write_member(
            root / "single",
            "twin_yspectra",
            _meta("twin_yspectra", y=rounded.tolist()),
            second,
            parent_t=150.0,
        )
        assert tsm.open_series([root / "a", single], "twin_yspectra").n_members
        folded = tsm._half_grid(rounded, "mean")
        assert np.allclose(folded, 1.0 + _grid(NY)[: folded.size], atol=1e-6)

        # A member that is not the same flow is refused: the figure
        # reads the grid and the axes off the first member alone.
        for key, value, named in (
            ("lz", 2.0 * LZ, "lz"),
            ("y", list(_grid(NY) * 0.5), "y"),
            ("volume_fac", 1.0, "volume_fac"),
            ("kz_harmonics", list(range(1, NKZ + 1)), "kz_harmonics"),
        ):
            odd = _write_member(
                root / f"odd_{key}",
                "twin_yspectra",
                _meta("twin_yspectra", **{key: value}),
                second,
                parent_t=150.0,
            )
            _raises(
                lambda d=odd: tsm.open_series(
                    [root / "a", d], "twin_yspectra"
                ),
                named,
            )

        # A different seed / e0 is exactly what an ensemble varies.
        varied = _meta("twin_yspectra")
        varied["twin"] = {"seed": 9, "e0": 1e-3, "smoothness": 2.0}
        _write_member(
            root / "c", "twin_yspectra", varied, second, parent_t=150.0
        )
        assert (
            tsm.open_series(
                [root / "a", root / "c"], "twin_yspectra"
            ).n_members
            == 2
        )

        # Samples the tolerance cannot separate would chain into one
        # instant.
        tight = first.copy()
        tight["t"] = 100.0 + 1e-9 * np.arange(tight.size)
        _write_member(root / "tight", "twin_yspectra", meta, tight)
        _raises(
            lambda: tsm.open_series([root / "tight"], "twin_yspectra"),
            "same instant",
        )
        # A resume from an earlier snapshot goes back over rows: the
        # later run's are the ones mapped.
        back = np.concatenate([first[:5], first[2:]])
        _write_member(root / "back", "twin_yspectra", meta, back)
        member = tsm.open_series([root / "back"], "twin_yspectra").members[0]
        assert member.rows.tolist() == [0, 1, 2, 6, 7, 8, 9, 10]

        # A resume seam repeats a row; its first copy is kept.
        seam = np.concatenate([first, first[-1:]])
        _write_member(root / "seam", "twin_yspectra", meta, seam)
        assert (
            tsm.open_series([root / "seam"], "twin_yspectra").t_rel.size == 8
        )

        # A member half a cadence out of phase (the script's "Members
        # out of phase") is refused with the offset, not silently
        # reduced to the frames that coincide.  ``--align-atol`` accepts
        # it up to half a cadence and no further, reporting the spread.
        _write_member(
            root / "off", "twin_yspectra", meta, second, parent_t=150.5
        )
        off_pair = [root / "a", root / "off"]
        _raises(
            lambda: tsm.open_series(off_pair, "twin_yspectra"),
            "out of phase",
        )
        loose = tsm.open_series(off_pair, "twin_yspectra", align_atol=0.5)
        assert loose.t_rel.size == 6, loose.t_rel
        assert loose.alignment_spread() == 0.5
        _raises(
            lambda: tsm.open_series(off_pair, "twin_yspectra", align_atol=0.6),
            "half the",
        )

        # In phase and never overlapping is a different failure: a
        # member covering another stretch of the relative clock is not
        # displaced, so it must reach the intersection to be refused
        # there.  (Measured modulo the cadence for exactly this.)
        _write_member(
            root / "late", "twin_yspectra", meta, second, parent_t=-850.0
        )
        _raises(
            lambda: tsm.open_series(
                [root / "a", root / "late"], "twin_yspectra"
            ),
            "share no relative sample time",
        )
        _raises(
            lambda: tsm.open_series(pair, "twin_yspectra", first=7),
            "select none of the 6 sample time(s)",
        )
        _raises(
            lambda: tsm.open_series([root / "a"], "twin_spectra"),
            "unknown stream",
        )

        # Members of different layouts are not one set: their records
        # do not even hold the same fields.
        wide_meta = _meta("twin_yspectra", suffixes=WITH_X0)
        _write_member(
            root / "wide",
            "twin_yspectra",
            wide_meta,
            _records(wide_meta, "twin_yspectra", 8, t0=100.0),
            parent_t=100.0,
        )
        _raises(
            lambda: tsm.open_series(
                [root / "a", root / "wide"], "twin_yspectra"
            ),
            "suffixes",
        )

        # The two layouts older than the reference's own stream and than
        # the ``suffixes`` key are refused, each by name.
        for name, over, named in (
            ("combined", {"includes_ref": True}, "includes_ref"),
            ("unnamed", {"format_version": 1}, "predates"),
        ):
            old = _write_member(root / name, "twin_yspectra", meta, first)
            (old / "twin_yspectra.json").write_text(json.dumps(meta | over))
            _raises(lambda d=old: tsm.open_series([d], "twin_yspectra"), named)


def test_layouts_and_default_series() -> None:
    r"""What each layout offers, what is drawn, and `$E^{ref}$`.

    The default, and ``twin.x0_planes`` (what each pins: cases 3 and
    12).
    """
    scales = {}
    registries = {}
    opened = {}
    for label, suffixes in (
        ("default", DEFAULT),
        ("x0_planes", WITH_X0),
    ):
        meta = _meta("twin_yspectra", suffixes=suffixes)
        rec = _records(meta, "twin_yspectra", 3, seed=7)
        series = _series("twin_yspectra", [_member(meta, rec)])
        assert series.suffixes == suffixes, label
        scales[label] = series.reference_scale()
        registries[label] = tsm.available_series(series, None)
        opened[label] = series

    # One field, one E_ref, whatever else the stream stores.
    assert np.array_equal(scales["default"], scales["x0_planes"])

    # Only a stream that carries the plane offers its tags, and they
    # are not in the default set even then.
    assert "spectra_e_x0" in registries["x0_planes"]
    assert "spectra_e_x0" not in registries["default"]
    # ``xz00`` is never a tag: it has no abscissa.
    assert not any("xz00" in tag for tag in registries["x0_planes"])
    # The shape maps redraw the two true marginals, never the slice.
    assert f"spectra_{tsm.SHAPE}_x0" not in registries["x0_planes"]

    spectra = [f"spectra_{p}_{m}" for p in ("e", tsm.SHAPE) for m in "xz"]
    history = [f"history_{p}" for p in ("e", tsm.SHAPE)]
    reference = [f"spectra_r_{m}" for m in ("x", "z")]
    decorr = [f"spectra_decorr_{m}" for m in ("x", "z")]
    decorr_k = [f"spectra_decorr_k_{m}" for m in ("x", "z")]
    front = ["front_x", "front_z"]
    growth = [f"growth_{k}" for k in ("global", "x", "z", "y", "ssp")]
    everything = dict(
        x0=True,
        budget=True,
        history=True,
        reference=True,
        decorr=True,
        decorr_k=True,
        spacetime=True,
        front=True,
        growth=True,
        moment_budget=True,
    )
    for label, registry in registries.items():
        # The bare default of a spectra stream is the two marginals of
        # the difference spectra and of their shape maps, and nothing
        # of the reference's.
        assert sorted(tsm.default_series(registry)) == sorted(spectra), label
        # Each switch adds its own family and nothing else.  The
        # reference's and R^k's spacetime maps are the composites --
        # each needs both of its switches, so neither alone brings it.
        for switch, gained in (
            ({"reference": True}, reference),
            ({"decorr": True}, decorr),
            ({"decorr_k": True}, decorr_k),
            ({"spacetime": True}, ["spacetime_e"]),
            ({"history": True}, history),
            (
                {"reference": True, "spacetime": True},
                reference + ["spacetime_e", "spacetime_r"],
            ),
            (
                {"decorr_k": True, "spacetime": True},
                decorr_k + ["spacetime_e", "spacetime_decorr_k"],
            ),
            ({"front": True}, front),
            ({"growth": True}, growth),
        ):
            got = tsm.default_series(registry, **switch)
            assert set(got) - set(spectra) == set(gained), (label, switch)
        assert set(tsm.default_series(registry, **everything)) == set(
            registry
        ), label

    # The budget and its shape maps are drawn unasked, its spacetime
    # map under --spacetime and its history under --history, and
    # --no-budget drops all of them.
    budget_meta = _meta("twin_ybudget")
    budget = _series(
        "twin_ybudget",
        [_member(budget_meta, _records(budget_meta, "twin_ybudget", 2))],
    )
    both = tsm.available_series(opened["default"], budget)
    budgets = {f"budget_{p}{m}" for p in ("", f"{tsm.SHAPE}_") for m in "xz"}
    assert set(tsm.default_series(both)) == {*spectra, *budgets}
    assert set(tsm.default_series(both, budget=False)) == set(spectra)
    assert set(tsm.default_series(both, spacetime=True)) == {
        *spectra,
        *budgets,
        "spacetime_e",
        "spacetime_budget",
    }
    assert set(tsm.default_series(both, history=True)) == {
        *spectra,
        *budgets,
        *history,
        "history_budget",
    }
    for switch in ("spacetime", "history"):
        assert not {"spacetime_budget", "history_budget"} & set(
            tsm.default_series(both, budget=False, **{switch: True})
        ), switch
    # The moment budget needs both streams and its own switch, and
    # --no-budget drops it with the rest of the budget.
    moments = {"moments_y", "moments_x", "moments_z"}
    assert moments <= set(both)
    assert not moments & set(tsm.default_series(both))
    assert moments <= set(tsm.default_series(both, moment_budget=True))
    assert not moments & set(
        tsm.default_series(both, moment_budget=True, budget=False)
    )
    assert not moments & set(tsm.available_series(opened["default"], None))
    print("layouts, their tags, and one E_ref across both: OK")


def test_reference_stream() -> None:
    r"""The reference on disk, on a cadence of its own.

    Written to disk and opened through
    :func:`~twin_spectral_maps.open_series`.
    """
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    # Two members on different absolute clocks, so E_ref averages
    # eight distinct instants rather than deduplicating four.
    recs = [
        _records(meta, "twin_yspectra", 4, t0=t0, seed=seed)
        for t0, seed in ((100.0, 21), (300.0, 22))
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        members = [
            _write_member(root / f"m{k}", "twin_yspectra", meta, rec)
            for k, rec in enumerate(recs)
        ]
        series = tsm.open_series(members, "twin_yspectra")
        assert series.prefixes == ("e", "r")
        both = (recs[0]["r_x"] + recs[1]["r_x"]) / 2.0
        assert np.array_equal(series.field("r_x"), both)
        w = np.asarray(meta["y_weights"])
        energy = [
            np.einsum("j,tcjk->c", w, rec["r_x"])
            - np.einsum("j,tcj->c", w, rec["r_xz00"])
            for rec in recs
        ]
        assert np.allclose(
            series.reference_scale(), sum(energy) / 8.0, rtol=1e-13
        )

        # The reference at half the difference cadence.
        rec = recs[0]
        sparse = _write_member(
            root / "sparse", "twin_yspectra", meta, rec, ref_every=2
        )
        alone = tsm.open_series([sparse], "twin_yspectra")
        _raises(lambda: alone.field("r_x"), "twin.it_yspectra_ref")
        _raises(
            lambda: tsm.make_map(alone, "r_x", 1, options=options),
            "twin.it_yspectra_ref",
        )
        # Neither the difference map nor what divides by the
        # time-averaged reference needs a reference sample at the frame.
        for name in ("e_x", "decorr_x", "decorr_k_x"):
            drawn = tsm.make_map(alone, name, 1, options=options).values
            assert np.isfinite(drawn).any(), name
        # E_ref averages the two samples the reference has, which is
        # what a member holding only those two would give.
        thinned = _series(
            "twin_yspectra", [_member(meta, rec[::2], parent_t=100.0)]
        )
        assert np.allclose(
            alone.reference_scale(), thinned.reference_scale(), rtol=1e-14
        )
        shared = tsm.open_series([sparse], "twin_yspectra", stride=2)
        assert np.array_equal(shared.field("r_x"), rec["r_x"][::2])
    print("the reference stream, its cadence: OK")


def test_reference_scale_is_a_quadrature() -> None:
    r"""`$E^{\mathrm{ref}}$` averages over `$y$` with the *weights*.

    A wall-normal **average** (the script's "The reference average").
    Every other fixture here uses a uniform stand-in rule, which cannot
    tell that contraction from a plain mean scaled by ``volume_fac``; a
    genuine non-uniform rule can.
    """
    rng = np.random.default_rng(19)
    w = rng.random(NY) + 0.5
    w *= VOLUME_FAC / w.sum()
    meta = _meta("twin_yspectra", y_weights=[float(v) for v in w])
    rec = _records(meta, "twin_yspectra", 3, seed=5)
    series = _series("twin_yspectra", [_member(meta, rec)])

    want = np.mean(
        [
            np.einsum("j,cjk->c", w, rec["r_x"][i])
            - np.einsum("j,cj->c", w, rec["r_xz00"][i])
            for i in range(rec.size)
        ],
        axis=0,
    )
    assert np.allclose(series.reference_scale(), want)

    # A plain mean over y, scaled the same way, is a different number.
    flat = VOLUME_FAC / NY
    naive = np.mean(
        [
            flat * (rec["r_x"][i].sum(axis=(1, 2)) - rec["r_xz00"][i].sum(1))
            for i in range(rec.size)
        ],
        axis=0,
    )
    assert not np.allclose(naive, want)
    print("E_ref is the quadrature contraction, not a plain mean: OK")


def test_decorrelation() -> None:
    """R and R^k: what each divides by, and what moves them."""
    units = tsm.Units(RE, RE_TAU)
    options = tsm.MapOptions(units)
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 5, seed=7)
    series = _series("twin_yspectra", [_member(meta, rec)])

    # One member, so every record is its own reference instant and
    # the average over them is a plain mean.
    mean_x = rec["r_x"].mean(axis=0)
    mean_00 = rec["r_xz00"].mean(axis=0)
    spectrum = mean_x.copy()
    spectrum[..., 0] -= mean_00  # the (0, 0) mode, and only it
    profile = mean_x.sum(axis=-1) - mean_00
    assert np.allclose(series.reference_spectrum("x"), spectrum)
    assert np.allclose(series.reference_profile(), profile)
    # The three divisors are one array read at three resolutions ...
    assert np.allclose(spectrum.sum(axis=-1), profile)
    assert np.allclose(
        series.reference_scale(),
        np.einsum("j,cj->c", series.y_weights, profile),
    )
    # ... and the k_x marginal is an independent reading of it.
    assert np.allclose(rec["r_z"].mean(axis=0).sum(axis=-1) - mean_00, profile)

    harmonics = np.arange(1, NKZ, dtype=float)
    for component in (0, 2, None):
        e = rec["e_x"][1]
        e = e.sum(axis=0) if component is None else e[component]
        # The divisor is symmetrized for the fold (next case), so the
        # hand computation symmetrizes too.  The summed panel takes
        # the summed divisor: one ratio of sums.
        flat = profile.sum(0) if component is None else profile[component]
        resolved = (
            spectrum.sum(0) if component is None else spectrum[component]
        )
        want = (e / (2.0 * _symmetric(flat)[:, None]))[:, 1:] * harmonics
        drawn = tsm.make_map(
            series, "decorr_k_x", 1, options=options, component=component
        )
        assert np.allclose(drawn.values, _folded(want[:, ::-1])), component

        with np.errstate(divide="ignore", invalid="ignore"):
            want = (e / (2.0 * _symmetric(resolved)))[:, 1:]
        drawn = tsm.make_map(
            series, "decorr_x", 1, options=options, component=component
        )
        assert np.allclose(drawn.values, _folded(want[:, ::-1])), component

    # volume_fac and the unit conversion cancel between a ratio's two
    # halves; the premultiplier survives R^k's k-independent divisor
    # and cancels against R's.
    for name, premultiplied in (("decorr_k_x", True), ("decorr_x", False)):
        base = tsm.make_map(series, name, 1, options=options).values
        for other in (
            tsm.MapOptions(units, volume_fac=False),
            tsm.MapOptions(tsm.Units(RE, RE_TAU, wall=False)),
        ):
            same = tsm.make_map(series, name, 1, options=other).values
            assert np.allclose(base, same, equal_nan=True), name
        plain = tsm.make_map(
            series, name, 1, options=tsm.MapOptions(units, premultiply="none")
        ).values
        moved = not np.allclose(base, plain, equal_nan=True)
        assert moved is premultiplied, name

    # A completely decorrelated pair reads exactly 1 (:func:`_saturated`).
    saturated = _series("twin_yspectra", [_member(meta, _saturated(meta))])
    for component in (1, None):
        drawn = tsm.make_map(
            saturated, "decorr_x", 0, options=options, component=component
        )
        assert np.allclose(drawn.values, 1.0), component
        summed = tsm.make_spacetime(
            saturated, tsm.DECORR_K, options=options, component=component
        )
        assert np.allclose(summed.values, 1.0), component

    # An empty reference mode is nan, and nan reaches no colour scale.
    holed = _records(meta, "twin_yspectra", 2, seed=13)
    for suffix in meta["suffixes"]:
        # Two whole wall-normal rows, and R_y partners: the divisor is
        # symmetrized, so one alone would be filled in by the other.
        holed[f"r_{suffix}"][:, :, [5, NY - 6]] = 0.0
    empty = _series("twin_yspectra", [_member(meta, holed)])
    for name in ("decorr_x", "decorr_k_x"):
        drawn = tsm.make_map(empty, name, 0, options=options)
        assert np.isnan(drawn.values).any(), name
        panel = (name, None)
        scales, _ = tsm.scan_panels(empty, [panel], options)
        assert np.isfinite(scales[panel].lo), name
        assert np.isfinite(scales[panel].hi), name


def test_divisor_is_symmetrised_before_the_fold() -> None:
    """A y-dependent divisor must not depend on the fold's order."""
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 3, seed=11)
    # A reference that is deliberately not R_y-symmetric.  The
    # component axis is 1, so the wall-normal one is 2 in every
    # stored field, marginal and (0, 0) mode alike.
    ramp = (1.0 + np.arange(NY, dtype=float)).reshape(1, 1, NY)
    for suffix in meta["suffixes"]:
        field = rec[f"r_{suffix}"]
        field *= ramp if field.ndim == 3 else ramp[..., None]
    series = _series("twin_yspectra", [_member(meta, rec)])

    profile = rec["r_x"].mean(0).sum(-1) - rec["r_xz00"].mean(0)
    numerator = rec["e_x"].sum(-1)[:, 0]
    drawn = tsm.make_spacetime(
        series, tsm.DECORR_K, options=options, component=0
    )
    # The ratio of the folded halves ...
    want = _folded(numerator.T).T / (2.0 * _folded(_symmetric(profile[0])))
    assert np.allclose(drawn.values, want)
    # ... which is not the mean of the two unsymmetrized ratios.
    naive = _folded((numerator / (2.0 * profile[0])).T).T
    assert not np.allclose(drawn.values, naive)

    # --half lower folds nothing and keeps each row's own divisor.
    lower = tsm.make_spacetime(
        series,
        tsm.DECORR_K,
        options=tsm.MapOptions(options.units, half="lower"),
        component=0,
    )
    n_half = (NY + 1) // 2
    assert np.allclose(
        lower.values, (numerator / (2.0 * profile[0]))[:, :n_half]
    )


def test_k_sum_counts_the_modes_each_half_counts() -> None:
    """Marginal-free, on every layout, and whose (0, 0) mode leaves."""
    for suffixes in (DEFAULT, WITH_X0):
        meta = _meta("twin_yspectra", suffixes=suffixes)
        rec = _records(meta, "twin_yspectra", 3, seed=17)
        series = _series("twin_yspectra", [_member(meta, rec)])
        mean_mode = rec["r_xz00"]

        # The perturbation keeps every mode it has ...
        assert np.allclose(tsm.k_summed(series, "e"), rec["e_x"].sum(-1))
        assert np.allclose(rec["e_z"].sum(-1), rec["e_x"].sum(-1))
        # ... the reference loses its (0, 0) one, off either marginal.
        want = rec["r_x"].sum(-1) - mean_mode
        assert np.allclose(tsm.k_summed(series, "r"), want)
        assert np.allclose(rec["r_z"].sum(-1) - mean_mode, want)
        tsm.check_k_sum(series, "e")  # the guard, on a real layout
        if "x0" in suffixes:
            # The slice's m = 0 *is* the (0, 0) mode, so there the two
            # readings coincide.
            assert np.allclose(
                tsm.k_summed(series, "r", "x0"),
                rec["r_x0"][..., 1:].sum(-1),
            )

    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 2, seed=19)
    rec["e_z"] *= 1.01  # one marginal is no longer a complete sum
    _raises(
        lambda: tsm.check_k_sum(
            _series("twin_yspectra", [_member(meta, rec)]), "e"
        ),
        "not a complete sum",
    )


def test_k_sum_streams() -> None:
    """The streamed k-sum is the whole-field one, chunk edges included.

    Two members of five records read two at a time, so each member's
    reads cross two chunk edges and the ensemble mean is taken of
    reduced blocks rather than of whole fields; the budget's virtual
    ``sum`` is assembled from its additive terms on the way.  Nothing
    lands in the field cache, which is what reading it this way buys.
    """
    chunk = tsm._REF_CHUNK
    tsm._REF_CHUNK = 2
    try:
        meta = _meta("twin_yspectra")
        recs = [_records(meta, "twin_yspectra", 5, seed=s) for s in (41, 43)]
        series = _series(
            "twin_yspectra",
            [_member(meta, r, path=f"m{i}") for i, r in enumerate(recs)],
        )
        for base in ("e", "r"):
            want = np.mean(
                [
                    r[f"{base}_x"].sum(-1)
                    - (r["r_xz00"] if base == "r" else 0)
                    for r in recs
                ],
                axis=0,
            )
            assert np.allclose(tsm.k_summed(series, base), want), base

        bmeta = _meta("twin_ybudget")
        brecs = [_records(bmeta, "twin_ybudget", 5, seed=s) for s in (47, 53)]
        budget = _series(
            "twin_ybudget",
            [_member(bmeta, r, path=f"b{i}") for i, r in enumerate(brecs)],
        )
        # d_t E_Delta is the stored sum however the balance regroups
        # it: every stored term but ``eps``, which ``diss`` and
        # ``tr_visc`` take away and add back.
        stored_sum = [t for t in TERMS if t != "eps"]
        want = np.mean(
            [sum(r[f"{t}_x"] for t in stored_sum).sum(-1) for r in brecs],
            axis=0,
        )
        assert np.allclose(tsm.k_summed(budget, "sum"), want)
        assert np.allclose(budget.field("sum_x").sum(-1), want)
        assert not series._cache
    finally:
        tsm._REF_CHUNK = chunk


def test_spacetime() -> None:
    """The (y, t) maps, their colour scales and their .npz."""
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 4, seed=23)
    series = _series("twin_yspectra", [_member(meta, rec)])

    # The k-sum of the panel, in the plotted units, folded, and with
    # no premultiplier whatever --premultiply says.
    for component in (2, None):
        if component is None:
            total = rec["e_x"].sum(-1).sum(axis=1)
        else:
            total = rec["e_x"].sum(-1)[:, component]
        want = options.units.energy(_folded((total * VOLUME_FAC).T).T)
        for premultiply in ("k", "ky", "none"):
            drawn = tsm.make_spacetime(
                series,
                "e",
                options=tsm.MapOptions(options.units, premultiply=premultiply),
                component=component,
            )
            assert np.allclose(drawn.values, want), (component, premultiply)
        assert drawn.values.shape == (rec.size, (NY + 1) // 2)
        # Time is outer, t u_tau/h, whatever the lengths are in.
        assert np.allclose(drawn.t, series.t_rel * U_TAU)

    # The k_x = 0 slice keeps its name, and the unit conversion.
    x0_meta = _meta("twin_yspectra", suffixes=WITH_X0)
    x0_rec = _records(x0_meta, "twin_yspectra", 3, seed=37)
    x0_series = _series("twin_yspectra", [_member(x0_meta, x0_rec)])
    slice_map = tsm.make_spacetime(
        x0_series, "r", "x0", options=options, component=0
    )
    want = options.units.energy(
        _folded((x0_rec["r_x0"][:, 0, :, 1:].sum(-1) * VOLUME_FAC).T).T
    )
    assert np.allclose(slice_map.values, want)
    assert "x0" in slice_map.title and "\n" not in slice_map.title

    # The colour range is a legend for the columns the box shows: a
    # peak below the wall-distance floor sets no level.
    ny = 129
    wide_meta = _meta("twin_yspectra", ny=ny)
    wide = _records(wide_meta, "twin_yspectra", 2, seed=29)
    # A whole wall-normal row of the plane, so that both marginals
    # stay complete sums of one field (case 10's guard runs here).
    for suffix in wide_meta["suffixes"]:
        wide[f"e_{suffix}"][:, :, 1] *= 1e6  # y+ ~ 0.05, under the floor
        wide[f"e_{suffix}"][:, :, -2] *= 1e6
    wide_series = _series("twin_yspectra", [_member(wide_meta, wide)])
    maps = tsm.spacetime_maps(
        wide_series,
        tsm.SeriesSpec("twin_yspectra", "e", "", tsm.SPACETIME),
        options,
    )
    ylim = tsm.y_limits(wide_series, options)
    assert np.isclose(ylim[0], tsm.Y_FLOOR_PLUS)
    scales, floors, notes = tsm.spacetime_scales(maps, ylim)
    unrestricted = tsm.spacetime_scales(maps, None)[0]
    assert not notes  # sums of squares, no sign complaint
    assert unrestricted[0].hi > 1e3 * scales[0].hi
    assert maps[0].drawn(ylim)[0].size < maps[0].drawn()[0].size

    # The logarithmic floor: decades below the peak where the data
    # spans more than that, and the smallest positive value where it
    # spans fewer, so no empty range is invented under the data.
    shown = maps[0].drawn(ylim)[1]
    positive = shown[np.isfinite(shown) & (shown > 0.0)]
    span = float(np.log10(positive.max() / positive.min()))
    assert span > 0.0
    tight = tsm.log_floor(shown, 0.5 * span)
    assert np.isclose(tight, positive.max() / 10.0 ** (0.5 * span))
    assert np.isclose(tsm.log_floor(shown, 2.0 * span), positive.min())
    levels = tsm.log_levels(tight, float(positive.max()))
    assert np.isclose(levels[0], tight) and np.isclose(
        levels[-1], positive.max()
    )
    assert floors[0] > 0.0

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        # A signed series draws no logarithmic figure; a non-negative
        # one draws both, and both carry the .npz.
        budget_meta = _meta("twin_ybudget")
        budget = _series(
            "twin_ybudget",
            [
                _member(
                    budget_meta,
                    _records(budget_meta, "twin_ybudget", 3, seed=31),
                )
            ],
        )
        written = tsm.render_spacetime(
            budget,
            tsm.SeriesSpec("twin_ybudget", "", "", tsm.SPACETIME),
            "spacetime_budget",
            out,
            options=options,
            style=tsm.PlotStyle(dpi=50),
            quiet=True,
        )
        assert [p.name for p in written] == [
            "spacetime_budget_lin.png",
            "spacetime_budget.npz",
        ]

        written = tsm.render_spacetime(
            series,
            tsm.SeriesSpec("twin_yspectra", "decorr_k", "", tsm.SPACETIME),
            "spacetime_decorr_k",
            out,
            options=options,
            style=tsm.PlotStyle(dpi=50),
            quiet=True,
        )
        assert [p.name for p in written] == [
            "spacetime_decorr_k_lin.png",
            "spacetime_decorr_k_log.png",
            "spacetime_decorr_k.npz",
        ]
        assert all(p.stat().st_size > 0 for p in written)

        # The .npz carries the drawn arrays and every factor behind
        # them -- enough to undo the division without the figure.
        stored = np.load(written[-1])
        panels = tsm.spacetime_maps(
            series,
            tsm.SeriesSpec("twin_yspectra", "decorr_k", "", tsm.SPACETIME),
            options,
        )
        assert np.allclose(stored["values"], [p.values for p in panels])
        assert list(stored["panels"]) == ["u", "v", "w", "sum"]
        assert np.allclose(stored["t"], series.t_rel)
        assert np.allclose(stored["t_plotted"], series.t_rel * U_TAU)
        assert str(stored["time_units"]) == "h/u_tau"
        assert np.isclose(float(stored["time_plus_factor"]), RE_TAU * U_TAU)
        assert np.allclose(stored["y"], tsm._half_grid(series.y, "mean"))
        assert np.allclose(stored["y_plotted"], panels[0].y)
        assert not bool(stored["premultiplied"])
        assert float(stored["re_tau"]) == RE_TAU
        assert float(stored["volume_fac"]) == VOLUME_FAC
        assert str(stored["half"]) == "mean"
        # Multiplying the divisor back recovers the k-summed numerator.
        numerator = _folded(rec["e_x"].sum(-1)[:, 0].T).T
        assert np.allclose(
            stored["values"][0] * stored["divisor"][0], numerator
        )
        assert json.loads(str(stored["meta_json"]))["system"] == (
            "plane-poiseuille"
        )

        # A selection of one sample time has no time axis to draw, and
        # says so rather than dying inside matplotlib; its .npz is
        # still one valid row.
        single = _series("twin_yspectra", [_member(meta, rec[:1])])
        written = tsm.render_spacetime(
            single,
            tsm.SeriesSpec("twin_yspectra", "e", "", tsm.SPACETIME),
            "one_frame",
            out,
            options=options,
            style=tsm.PlotStyle(dpi=50),
            quiet=True,
        )
        assert [p.name for p in written] == ["one_frame.npz"]
        assert np.load(written[0])["values"].shape[1] == 1


def test_budget_is_the_balance() -> None:
    r"""The budget panels are the balance terms, however they are read.

    On both layouts, through each of the three readers: the ensemble
    mean (``YSeries.field``), one member's frame (``_frame_mean``) and
    the chunked `$k$`-sum (``k_summed``).
    """
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    spec = tsm.SeriesSpec("twin_ybudget", "", "", tsm.SPACETIME)
    for suffixes in (DEFAULT, WITH_X0):
        meta = _meta("twin_ybudget", suffixes=suffixes)
        recs = [_records(meta, "twin_ybudget", 3, seed=s) for s in (61, 67)]
        series = _series(
            "twin_ybudget",
            [_member(meta, r, path=f"m{i}") for i, r in enumerate(recs)],
        )
        assert series.terms == tsm.BALANCE_TERMS

        def mean(name: str, recs=recs) -> np.ndarray:
            return np.mean([r[name] for r in recs], axis=0)

        mode = mean("Wp_xz00")
        for suf in ("x", "z"):

            def field(term: str, suf=suf, series=series) -> np.ndarray:
                return series.field(f"{term}_{suf}")

            def stored(term: str, suf=suf) -> np.ndarray:
                return mean(f"{term}_{suf}")

            assert np.allclose(field("prod"), stored("P_U") + stored("P_r"))
            assert np.allclose(field("prod_mean"), stored("P_U"))
            assert np.allclose(field("prod_fluct"), stored("P_r"))
            assert np.allclose(field("diss"), -stored("eps"))
            assert np.allclose(field("tr_self"), stored("T_self"))
            assert np.allclose(field("tr_ref"), stored("T_ref"))
            assert np.allclose(field("tr_visc"), stored("V") + stored("eps"))
            assert not field("input")[..., 1:].any()
            assert np.allclose(field("input")[..., 0], mode)
            assert np.allclose(
                field("tr_press") + field("input"), stored("Wp")
            )
            assert np.allclose(field("press_input"), stored("Wp"))
            assert np.allclose(
                field("sum"), sum(stored(t) for t in TERMS if t != "eps")
            )
            one = tsm._frame_mean(series, f"input_{suf}", 1)
            assert np.allclose(one[..., 0], mode[1])
            assert f"input_{suf}" in series.additive(suf)
            assert f"tr_press_{suf}" in series.additive(suf)

        assert np.allclose(tsm.k_summed(series, "input"), mode)
        assert np.allclose(
            tsm.k_summed(series, "press_input"), mean("Wp_x").sum(-1)
        )
        for base in ("input", "tr_press", "press_input", "diss"):
            tsm.check_k_sum(series, base)

        panels = tsm.budget_panels(series, "x")
        assert panels == [(f"{t}_x", None) for t in (*tsm.MAP_PANELS, "sum")]
        assert ("tr_press_x", None) in panels
        assert not {("input_x", None), ("press_input_x", None)} & set(panels)
        spacetime = [base for base, _ in tsm.spacetime_panels(series, spec)]
        assert spacetime == [*tsm.SPACETIME_PANELS, "sum"]
        assert "press_input" in spacetime and "tr_press" not in spacetime

    # The 3 x 3 grid, row by row (the script's ``MAP_PANELS`` and
    # ``SPACETIME_PANELS`` comments).
    assert tsm.MAP_PANELS == (
        "prod",
        "prod_mean",
        "prod_fluct",
        "diss",
        "tr_visc",
        "tr_press",
        "tr_ref",
        "tr_self",
    )
    assert tsm.SPACETIME_PANELS == (
        "prod",
        "prod_mean",
        "prod_fluct",
        "diss",
        "tr_visc",
        "press_input",
        "tr_ref",
        "tr_self",
    )

    # The sum is the rate of the difference energy, in the notation the
    # transport terms' titles use.
    total = tsm.make_map(series, "sum_x", 0, options=options).title
    assert total.startswith(r"$k_{z}^+\,\partial_t E_\Delta"), total
    total = tsm.make_spacetime(series, "sum", options=options).title
    assert total.startswith(r"$\partial_t E_\Delta"), total

    # A contribution's minus sign leads its title, ahead of the
    # premultiplier; a gain carries none.
    loss = tsm.make_map(series, "diss_x", 0, options=options).title
    gain = tsm.make_map(series, "prod_x", 0, options=options).title
    summed = tsm.make_spacetime(series, "tr_self", options=options).title
    assert loss.startswith("$-k_") and gain.startswith("$k_")
    assert summed.startswith(r"$-\mathcal{T}")
    # A map's pressure panel is the pressure transport alone; a
    # spacetime map's names the input it carries as well.
    press = tsm.make_map(series, "tr_press_x", 0, options=options).title
    assert press.startswith(r"$-k_{z}^+\,\mathcal{T}_{\Delta p}")
    both = tsm.make_spacetime(series, "press_input", options=options).title
    assert both.startswith(r"$(\mathcal{I}_\Delta - \mathcal{T}")

    # A stored term set without ``T_ref`` has no balance reading.
    other = ["P_U", "P_r", "T_vort", "T_self", "V", "eps", "Wp", "P_lift"]
    meta = _meta("twin_ybudget", terms=other)
    series = _series(
        "twin_ybudget",
        [_member(meta, _records(meta, "twin_ybudget", 2, seed=71))],
    )
    _raises(lambda: series.terms, "without ['T_ref']")
    _raises(lambda: series.field("prod_x"), "without ['T_ref']")


def test_budget_grid() -> None:
    """The budget's 3 x 3 grid, at the panel size of the spectra."""
    style = tsm.PlotStyle()
    xlim, ylim = (14.0, 1122.0), (1.0, RE_TAU)
    spectra = tsm.panel_geometry(4, xlim, ylim, style, y_log=True)
    budget = tsm.panel_geometry(
        9, xlim, ylim, style, y_log=True, ncols=tsm.BUDGET_NCOLS
    )
    assert (spectra.nrows, spectra.ncols) == (2, 2)
    assert (budget.nrows, budget.ncols) == (3, 3)
    # One panel size for both, fitted so that the spectra figure is
    # exactly --width wide; the budget's third column widens it.
    assert (budget.box_w, budget.box_h) == (spectra.box_w, spectra.box_h)
    assert np.isclose(spectra.fig_w, style.width)
    assert budget.fig_w > 1.4 * style.width

    # Row by row: panel 4 (the viscous transport) under panel 1 (the
    # mean-shear production), panel 8 (the sum) in the last corner.
    lefts, bottoms = zip(
        *(budget.axes_rect(p)[:2] for p in range(9)), strict=True
    )
    assert len(set(np.round(lefts, 12))) == 3
    assert len(set(np.round(bottoms, 12))) == 3
    assert np.isclose(lefts[4], lefts[1]) and bottoms[4] < bottoms[1]
    assert lefts[8] == max(lefts) and bottoms[8] == min(bottoms)

    # Both budget figures take that rule, and nothing else does.
    meta = _meta("twin_ybudget")
    series = _series(
        "twin_ybudget", [_member(meta, _records(meta, "twin_ybudget", 1))]
    )
    assert tsm.figure_columns(series) == tsm.BUDGET_NCOLS
    meta = _meta("twin_yspectra")
    series = _series(
        "twin_yspectra", [_member(meta, _records(meta, "twin_yspectra", 1))]
    )
    assert tsm.figure_columns(series) is None


def test_ramped_clim() -> None:
    """``--clim ramped``: the extremes of every frame so far."""
    # The perturbation is the record at t_rel = 0, to the tolerance.
    assert tsm.ramp_start(np.array([0.0, 1.0])) == 1
    assert tsm.ramp_start(np.array([0.1 * tsm._T_ATOL, 1.0])) == 1
    assert tsm.ramp_start(np.array([1.0, 2.0])) == 0
    assert tsm.ramp_start(np.array([])) == 0

    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 7, seed=83)
    # One shape: the perturbation above everything after it, then
    # growing over three decades, dipping, and saturating.
    amplitude = np.array([3.0, 1e-3, 1e-2, 5e-3, 1e-1, 1.0, 0.8])
    for suffix in meta["suffixes"]:
        field = rec[f"e_{suffix}"]
        field[:] = field[0] * amplitude.reshape((-1,) + (1,) * field[0].ndim)
    series = _series("twin_yspectra", [_member(meta, rec)])
    assert series.t_rel[0] == 0.0
    ylim = tsm.y_limits(series, options)
    panel = ("e_x", 0)
    scale = tsm.scan_panels(series, [panel], options, ylim=ylim)[0][panel]
    assert scale.ramp_from == 1
    own = [
        tsm.make_map(series, "e_x", f, options=options, component=0).drawn(
            ylim
        )[1]
        for f in range(amplitude.size)
    ]
    lows = [float(v.min()) for v in own]
    highs = [float(v.max()) for v in own]
    ramped = [scale.data_range("ramped", f) for f in range(amplitude.size)]
    # The perturbation's frame takes its own range, as under --clim
    # frame, and its extremes reach no later frame.
    assert ramped[0] is None
    for f, (lo, hi) in enumerate(ramped[1:], start=1):
        # The running extremes past it, which hold the frame's own range.
        assert (lo, hi) == (min(lows[1 : f + 1]), max(highs[1 : f + 1])), f
        assert lo <= lows[f] and hi >= highs[f], f
    assert all(
        b[1] >= a[1] for a, b in zip(ramped[1:], ramped[2:], strict=False)
    )
    # While the field grows it is the frame's own scale; through the dip
    # it keeps the earlier extreme; from the frame holding the extreme
    # past the perturbation onward it is that frame's, short of the
    # frozen range, which the perturbation sets.
    assert ramped[1] == (lows[1], highs[1])
    assert ramped[2][1] == highs[2]
    assert ramped[3][1] == highs[2] > highs[3]
    assert ramped[5] == ramped[6] == (min(lows[1:]), max(highs[1:]))
    assert ramped[6][1] < highs[0] == scale.data_range("series", 6)[1]
    assert scale.data_range("series", 0) == (scale.lo, scale.hi)
    assert scale.data_range("frame", 3) is None
    _raises(lambda: scale.data_range("fixed", 0), "series/frame/ramped")

    # ... and it is what the figure's levels are read from, the
    # perturbation's frame drawn as --clim frame draws it.
    for frame, data_range in ((3, ramped[3]), (0, None)):
        figure = tsm.panel_figure(
            series,
            frame,
            [panel],
            options,
            tsm.PlotStyle(clim="ramped"),
            {panel: scale},
        )
        filled = next(
            c for c in figure.axes[0].collections if isinstance(c, ContourSet)
        )
        plt.close(figure)
        want = tsm.contour_levels(
            own[frame], 10, non_negative=True, data_range=data_range
        )
        assert np.allclose(filled.levels, want), frame

    # A selection whose first frame is past the perturbation (as under
    # --first) ramps from that frame: here the stream starts one time
    # unit after it.
    later = _series(
        "twin_yspectra", [_member(meta, rec[1:], parent_t=rec["t"][0])]
    )
    assert later.t_rel[0] == 1.0
    scale = tsm.scan_panels(later, [panel], options, ylim=ylim)[0][panel]
    assert scale.ramp_from == 0
    assert scale.data_range("ramped", 0) == (lows[1], highs[1])
    assert scale.data_range("ramped", 5) == (min(lows[1:]), max(highs[1:]))

    # A signed panel ramps each side on its own: here, past a
    # perturbation beyond both, the positive side peaks at frame 2 and
    # the negative one at frame 3, on alternate rows (which the fold
    # keeps apart, pairing j with n_y - 1 - j).
    meta = _meta("twin_ybudget")
    rec = np.zeros(5, dtype=tsm._record_dtype(meta, "twin_ybudget"))
    rec["t"] = np.arange(5.0)
    pattern = np.random.default_rng(97).random((NY, NKZ))
    even = (np.arange(NY) % 2 == 0)[:, None]
    for f, (up, down) in enumerate(((5, 5), (1, 1), (2, 1), (1, 3), (1, 1))):
        rec["P_U_x"][f] = up * np.where(even, pattern, 0.0)
        rec["P_r_x"][f] = -down * np.where(even, 0.0, pattern)
    budget = _series("twin_ybudget", [_member(meta, rec)])
    key = ("prod_x", None)
    scale = tsm.scan_panels(
        budget, [key], options, ylim=tsm.y_limits(budget, options)
    )[0][key]
    assert scale.data_range("ramped", 0) is None
    lo, hi = zip(
        *(scale.data_range("ramped", f) for f in range(1, 5)), strict=True
    )
    assert hi[2] == hi[1] > hi[0] and lo[2] < lo[1] == lo[0]
    assert (lo[3], hi[3]) == (lo[2], hi[2])
    assert scale.lo < lo[3] and hi[3] < scale.hi


def test_peak_track() -> None:
    r"""The top-band centroid, where it is drawn, and what is written."""
    # A band symmetric in ln(lambda) and ln(y) about one cell, on axes
    # uniform in the logarithm: its centroid is that cell exactly,
    # whatever lies outside the band.
    lam = 10.0 * 2.0 ** np.arange(7)
    y = 2.0 ** np.arange(6)
    values = np.full((y.size, lam.size), 0.5)
    values[1:4, 2:5] = 0.95
    values[2, 3] = 1.0
    values[5, 0] = 0.89  # below (1 - 1/10) of the peak: left out

    def at(v, *, y_axis=y, y_log=True) -> tsm.Map:
        return tsm.Map(
            lam=lam,
            y=y_axis,
            values=v,
            title="",
            name="e_x",
            non_negative=True,
            y_log=y_log,
        )

    centre = tsm.peak_centroid(at(values), 10)
    assert np.allclose(centre, (lam[3], y[2])), centre
    # A cell exactly at the threshold is in the band, and pulls on it.
    edged = values.copy()
    edged[5, 0] = (1.0 - 1.0 / 10) * values.max()
    moved = tsm.peak_centroid(at(edged), 10)
    assert moved[0] < centre[0] and moved[1] > centre[1], moved
    # Nothing positive, no peak.
    assert np.isnan(tsm.peak_centroid(at(-values), 10)).all()
    # Only the rows the box shows count: a larger value two rows under
    # its floor changes nothing.
    hidden = values.copy()
    hidden[0, 6] = 5.0
    box = (y[2], y[-1])
    assert tsm.peak_centroid(at(hidden), 10, box) == tsm.peak_centroid(
        at(values), 10, box
    )
    # A linear ordinate averages y itself, over dy.
    linear = np.linspace(0.0, 50.0, y.size)  # the wall included
    got = tsm.peak_centroid(at(values, y_axis=linear, y_log=False), 10)
    assert np.allclose(got, (lam[3], linear[2])), got

    # Exactly the panels of the script's ``TRACKED`` are tracked.
    for prefix in ("e", tsm.SHAPE):
        for marginal in "xz":
            difference = tsm.spectra_panels(prefix, marginal)
            assert [k for k in difference if k[0] in tsm.TRACKED] == (
                difference
            ), (prefix, marginal)
    for prefix, marginal in (
        ("r", "x"),
        (tsm.DECORR, "z"),
        (tsm.DECORR_K, "x"),
        ("e", "x0"),
    ):
        panels = tsm.spectra_panels(prefix, marginal)
        assert not any(k[0] in tsm.TRACKED for k in panels), prefix
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_ybudget")
    budget = _series(
        "twin_ybudget",
        [_member(meta, _records(meta, "twin_ybudget", 3, seed=89))],
    )
    panels = tsm.budget_panels(budget, "x")
    tracked = [k for k in panels if k[0] in tsm.TRACKED]
    assert tracked == [("prod_x", None), ("prod_mean_x", None)]
    shaped = tsm.budget_panels(budget, "x", shape=True)
    assert [k for k in shaped if k[0] in tsm.TRACKED] == [
        ("s_prod_x", None),
        ("s_prod_mean_x", None),
    ]

    # The track is drawn on those panels alone.
    ylim = tsm.y_limits(budget, options)
    scales, _ = tsm.scan_panels(budget, panels, options, ylim=ylim)
    tracks = {
        k: tsm.track_peak(budget, *k, options=options, n_levels=10, ylim=ylim)
        for k in tracked
    }
    figure = tsm.panel_figure(
        budget, 2, panels, options, tsm.PlotStyle(), scales, tracks
    )
    lines = [len(ax.get_lines()) for ax in figure.axes[0::2]]
    history = figure.axes[0].get_lines()[0].get_xdata()
    ellipse = figure.axes[0].get_lines()[2]
    plt.close(figure)
    # The history, the frame's point and the frame's one-sigma ellipse.
    assert lines == [3, 3] + [0] * 7, lines
    assert np.array_equal(history, tracks[tracked[0]].lam)
    assert ellipse.get_linestyle() == "--" and len(ellipse.get_xdata()) > 50

    # The band is the frame's own, so no colour scale moves the track,
    # and the figure and .npz beside the frames say so.
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        stored = {}
        for clim in ("series", "frame", "ramped"):
            written = tsm.render_series(
                budget,
                "budget_x",
                "",
                "x",
                out / clim,
                options=options,
                style=tsm.PlotStyle(dpi=40, clim=clim),
                quiet=True,
            )
            track_dir = out / clim / "budget_x_track"
            names = [
                "budget_x_moments.npz",
                "budget_x_moments.png",
                "budget_x_track.npz",
                "budget_x_track.png",
            ]
            assert sorted(p.name for p in track_dir.iterdir()) == names
            assert set(names) <= {p.name for p in written}
            stored[clim] = np.load(track_dir / "budget_x_track.npz")
        for clim in ("frame", "ramped"):
            for axis in ("lam", "y"):
                assert np.array_equal(
                    stored[clim][axis], stored["series"][axis]
                ), (clim, axis)
        track = stored["series"]
        assert list(track["fields"]) == ["prod_x", "prod_mean_x"]
        assert list(track["panels"]) == ["prod", "prod_mean"]
        assert track["lam"].shape == track["y"].shape == (2, 3)
        assert np.allclose(track["lam"][0], tracks[tracked[0]].lam)
        assert np.allclose(track["y"][1], tracks[tracked[1]].y)
        assert np.allclose(track["t"], budget.t_rel)
        assert np.isclose(float(track["threshold"]), 0.9)
        want = tsm.peak_centroid(
            tsm.make_map(budget, "prod_mean_x", 1, options=options),
            10,
            ylim,
        )
        assert np.allclose((track["lam"][1, 1], track["y"][1, 1]), want)


def test_shape_maps() -> None:
    r"""Each panel over its frame's reference peak, under `$k\,y^+$`.

    One shape grown by four decades, on a grid fine enough to put rows
    under the ordinate's floor, with a spike planted there: the peak
    is read off the rows the box shows, so the spike sets nothing, and
    every frame draws the same map.
    """
    units = tsm.Units(RE, RE_TAU)
    options = tsm.MapOptions(units)
    ny = 129
    meta = _meta("twin_yspectra", ny=ny)
    rec = _records(meta, "twin_yspectra", 3, seed=101)
    amplitude = np.array([1e-4, 1e-2, 1.0])
    for suffix in meta["suffixes"]:
        field = rec[f"e_{suffix}"]
        field[:] = field[0] * amplitude.reshape((-1,) + (1,) * field[0].ndim)
    # y+ ~ 0.05, under the floor, and its R_y partner for the fold.
    rec["e_x"][:, :, [1, ny - 2]] *= 1e6
    series = _series("twin_yspectra", [_member(meta, rec)])
    ylim = tsm.y_limits(series, options)
    assert np.isclose(ylim[0], tsm.Y_FLOOR_PLUS)

    harmonics = np.arange(1, NKZ, dtype=float)
    y_plus = (1.0 + _grid(ny)[: (ny + 1) // 2]) * RE_TAU

    def absolute(frame: int, component: int | None) -> np.ndarray:
        """The absolute k y+ map, written out independently."""
        e = rec["e_x"][frame]
        e = e.sum(axis=0) if component is None else e[component]
        plotted = units.energy(e[:, 1:] * harmonics * VOLUME_FAC)[:, ::-1]
        return _folded(plotted, ny) * y_plus[:, None]

    def boxed(values: np.ndarray) -> np.ndarray:
        """*values* on the rows the box shows."""
        return tsm.Map(
            lam=np.ones(values.shape[1]),
            y=y_plus,
            values=values,
            title="",
            name="e_x",
            non_negative=True,
            y_log=True,
        ).drawn(ylim)[1]

    shapes = {}
    for frame in range(amplitude.size):
        # Every panel is over the summed panel's peak in the box.
        peak = float(boxed(absolute(frame, None)).max())
        for component in (0, 1, 2, None):
            got = tsm.make_map(
                series, "s_x", frame, options=options, component=component
            )
            assert np.allclose(got.y, y_plus)
            assert np.isclose(got.peak, peak), (frame, component)
            assert np.allclose(got.values, absolute(frame, component) / peak)
            shown = float(got.drawn(ylim)[1].max())
            if component is None:
                # The reference panel: 1 on the rows the box shows, the spike
                # under the floor far above it and setting nothing,
                # and the peak on its title's own line, in wall units.
                assert np.isclose(shown, 1.0)
                assert got.drawn()[1].max() > 10.0
                assert got.clim == "series"
                assert got.title.count("\n") == 1
                assert tsm.latex_float(peak) in got.title
                assert "y^+" in got.title and r"/\max$" in got.title
                assert r"\max/u_\tau^2 = " in got.title
            else:
                # A component: its share of that peak, which it never
                # exceeds, on its own range, and no number reported.
                assert 0.0 < shown < 1.0, (frame, component)
                assert got.clim == "frame"
                assert "\n" not in got.title
                assert (
                    r"/\max(k_{z}^+ y^+\,\sum_\alpha E^{x}_{\Delta \alpha})$"
                    in got.title
                ), got.title
            shapes[(frame, component)] = got.values
    # The difference spectrum, as on the e_* panels.
    assert (
        r"E^{x}_{\Delta u}/"
        in tsm.make_map(series, "s_x", 0, options=options, component=0).title
    )
    # One shape draws one map, whatever its amplitude.
    for component in (0, None):
        for frame in (1, 2):
            assert np.allclose(
                shapes[(frame, component)], shapes[(0, component)]
            ), (frame, component)

    # The premultiplier is fixed, and every frame-constant factor
    # cancels from the map and survives in the peak alone.
    outer_units = tsm.Units(RE, RE_TAU, wall=False)
    for component in (0, None):
        base = tsm.make_map(
            series, "s_x", 1, options=options, component=component
        )
        for other, factor in (
            (tsm.MapOptions(units, premultiply="none"), 1.0),
            (tsm.MapOptions(units, premultiply="ky"), 1.0),
            (tsm.MapOptions(units, volume_fac=False), 1.0 / VOLUME_FAC),
            # E/u_tau^2 in both systems: only y+ -> y/h moves it.
            (tsm.MapOptions(outer_units), 1.0 / RE_TAU),
        ):
            moved = tsm.make_map(
                series, "s_x", 1, options=other, component=component
            )
            assert np.allclose(moved.values, base.values)
            assert np.isclose(moved.peak, factor * base.peak)
    outer = tsm.make_map(
        series, "s_x", 1, options=tsm.MapOptions(outer_units)
    ).title
    assert r"\max/u_\tau^2 = " in outer and "y^+" not in outer, outer
    # Taken last: a smoothed reference panel still reaches 1 in the box.
    smoothed = tsm.make_map(
        series, "s_x", 1, options=tsm.MapOptions(units, smooth=3)
    )
    assert np.isclose(smoothed.drawn(ylim)[1].max(), 1.0)
    # A shape-only selection never reads the reference.
    spec = tsm.SeriesSpec("twin_yspectra", tsm.SHAPE, "x", tsm.MAP)
    assert not tsm.needs_reference(spec)

    # The reference panel's [0, 1] bands in every frame under every --clim, and
    # every other panel's own frame's -- ramped on the frames so far
    # under --clim ramped; --quantile reaches none of them.
    panels = tsm.spectra_panels(tsm.SHAPE, "x")
    scales, notes = tsm.scan_panels(series, panels, options, ylim=ylim)
    assert not notes  # declared non-negative, and it is
    for clim in ("series", "frame", "ramped"):
        for quantile in (None, 0.5):
            for frame in (0, 2):
                figure = tsm.panel_figure(
                    series,
                    frame,
                    panels,
                    options,
                    tsm.PlotStyle(clim=clim, quantile=quantile),
                    scales,
                )
                for ax, (name, component) in zip(
                    figure.axes[0::2], panels, strict=True
                ):
                    filled = next(
                        c for c in ax.collections if isinstance(c, ContourSet)
                    )
                    assert filled.filled
                    if component is None:
                        want = np.arange(1, 11) / 10.0
                    else:
                        own = tsm.make_map(
                            series,
                            name,
                            frame,
                            options=options,
                            component=component,
                        ).drawn(ylim)[1]
                        want = tsm.contour_levels(
                            own,
                            10,
                            non_negative=True,
                            data_range=(
                                scales[(name, component)].data_range(
                                    "ramped", frame
                                )
                                if clim == "ramped"
                                else None
                            ),
                        )
                        assert want[-1] < 1.0
                    assert np.allclose(filled.levels, want), (clim, frame)
                    assert filled.extend == "neither", (clim, quantile)
                plt.close(figure)

    # An identically zero difference field has no peak to divide by,
    # and stays zero rather than going nan.
    zero = rec.copy()
    zero["e_x"][:] = 0.0
    flat = tsm.make_map(
        _series("twin_yspectra", [_member(meta, zero)]),
        "s_x",
        0,
        options=options,
    )
    assert flat.peak == 0.0 and not flat.values.any()

    # The budget's: every panel over the frame's peak of the k y+
    # production in the box, its sign family its term's.
    budget_meta = _meta("twin_ybudget", ny=ny)
    budget = _series(
        "twin_ybudget",
        [_member(budget_meta, _records(budget_meta, "twin_ybudget", 3))],
    )
    ky = tsm.MapOptions(units, premultiply="ky")
    panels = tsm.budget_panels(budget, "z", shape=True)
    assert panels[0] == ("s_prod_z", None)
    assert panels[-1] == ("s_sum_z", None)
    assert tsm.declared_non_positive("s_diss_z")
    assert not tsm.declared_non_negative("s_prod_z")
    for frame in range(3):
        peak = float(
            tsm.make_map(budget, "prod_z", frame, options=ky)
            .drawn(ylim)[1]
            .max()
        )
        for name, _ in panels:
            got = tsm.make_map(budget, name, frame, options=options)
            source = tsm.make_map(
                budget, tsm.shape_source(name), frame, options=ky
            )
            assert np.isclose(got.peak, peak), (frame, name)
            assert np.allclose(got.values, source.values / peak), name
            anchor = name == "s_prod_z"
            assert got.clim == ("series" if anchor else "frame"), name
            assert ("\n" in got.title) == anchor, name
    diss = tsm.make_map(budget, "s_diss_z", 0, options=options).title
    assert diss.startswith("$-"), diss
    assert r"/\max(k_{x}^+ y^+\,\mathcal{P}_\Delta)$" in diss, diss
    prod = tsm.make_map(budget, "s_prod_z", 0, options=options)
    assert r"\max\,\nu/u_\tau^4 = " in prod.title, prod.title
    # Outer units: the term is Re_tau times larger (B h/u_tau^3) and y
    # Re_tau times smaller (y/h), so the k y peak is the same number.
    outer_prod = tsm.make_map(
        budget,
        "s_prod_z",
        0,
        options=tsm.MapOptions(tsm.Units(RE, RE_TAU, wall=False)),
    )
    assert r"\max\,h/u_\tau^3 = " in outer_prod.title, outer_prod.title
    assert np.isclose(outer_prod.peak, prod.peak)

    # The levels of case 18, the production frozen from its most
    # negative value in any frame up to 1.  Under --clim ramped they are
    # not the panel's own at frame 2, and at the perturbation's frame
    # the production's frozen range is not its own either: the case
    # would pass without the ramp, or with the perturbation ramped,
    # otherwise.
    scales, _ = tsm.scan_panels(budget, panels, options, ylim=ylim)
    frozen = scales[("s_prod_z", None)]
    assert frozen.lo < 0.0 and frozen.hi == 1.0
    assert frozen.ramp_from == 1
    apart = {0: 0, 2: 0}
    for clim in ("series", "frame", "ramped"):
        for frame in (0, 2):
            figure = tsm.panel_figure(
                budget,
                frame,
                panels,
                options,
                tsm.PlotStyle(clim=clim),
                scales,
            )
            for ax, (name, _) in zip(figure.axes[0::2], panels, strict=True):
                filled = next(
                    c for c in ax.collections if isinstance(c, ContourSet)
                )
                own = tsm.make_map(budget, name, frame, options=options).drawn(
                    ylim
                )[1]
                if clim == "ramped" and frame > 0:
                    data_range = scales[(name, None)].data_range(
                        "ramped", frame
                    )
                elif name == "s_prod_z":
                    data_range = (frozen.lo, frozen.hi)
                else:
                    data_range = None
                want = tsm.contour_levels(
                    own, 10, non_negative=False, data_range=data_range
                )
                assert np.allclose(filled.levels, want), (clim, frame, name)
                if clim == "ramped":
                    apart[frame] += not np.array_equal(
                        want, tsm.contour_levels(own, 10, non_negative=False)
                    )
            plt.close(figure)
    assert all(apart.values()), apart


def test_main_renders_the_selected_series() -> None:
    """``main()`` on a two-member set: the default tags, then more."""
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        spectra_meta = _meta("twin_yspectra")
        budget_meta = _meta("twin_ybudget")
        for index, name in enumerate(("a", "b")):
            start = 100.0 + 0.5 * index  # interleaved reference instants
            for meta, stem, seed in (
                (spectra_meta, "twin_yspectra", index),
                (budget_meta, "twin_ybudget", 10 + index),
            ):
                _write_member(
                    root / name,
                    stem,
                    meta,
                    _records(meta, stem, 4, t0=start, seed=seed),
                    parent=f"{name}.tar",
                    parent_t=start,
                )
        out = root / "figures"
        code = tsm.main(
            [
                "--members",
                str(root / "a"),
                str(root / "b"),
                "--out",
                str(out),
                "--re",
                str(RE),
                "--re-tau",
                str(RE_TAU),
                "--stride",
                "2",
                "--usetex",
                "off",
                "--dpi",
                "50",
            ]
        )
        assert code == 0
        # The bare default set (case 12).
        maps = [
            f"{kind}_{m}"
            for kind in (
                "spectra_e",
                f"spectra_{tsm.SHAPE}",
                "budget",
                f"budget_{tsm.SHAPE}",
            )
            for m in "xz"
        ]
        defaults = {*maps, *(f"{tag}_track" for tag in maps)}
        assert {p.name for p in out.iterdir()} == defaults
        for tag in maps:
            frames = sorted((out / tag).glob("*.png"))
            assert [f.name for f in frames] == [
                f"{tag}_0.png",
                f"{tag}_2.png",
            ], tag
            assert all(f.stat().st_size > 0 for f in frames)
            track = sorted(f.name for f in (out / f"{tag}_track").iterdir())
            assert track == [
                f"{tag}_moments.npz",
                f"{tag}_moments.png",
                f"{tag}_track.npz",
                f"{tag}_track.png",
            ], tag
        # The budget figures' three columns (case 12): the geometry is
        # independent of the axis limits, so any serve.
        style = tsm.PlotStyle(dpi=50)
        for tag, ncols, n_panels in (
            ("spectra_e_x", None, 4),
            ("budget_x", tsm.BUDGET_NCOLS, 9),
            (f"budget_{tsm.SHAPE}_z", tsm.BUDGET_NCOLS, 9),
        ):
            width = plt.imread(out / tag / f"{tag}_0.png").shape[1]
            limits = (1.0, 10.0)
            want = tsm.panel_geometry(
                n_panels, limits, limits, style, y_log=True, ncols=ncols
            ).fig_w
            assert abs(width - want * style.dpi) <= 1, (tag, width)

        def run(target: Path, *extra: str) -> int:
            return tsm.main(
                [
                    "--members",
                    str(root / "a"),
                    str(root / "b"),
                    "--out",
                    str(target),
                    "--re",
                    str(RE),
                    "--re-tau",
                    str(RE_TAU),
                    "--stride",
                    "2",
                    "--usetex",
                    "off",
                    "--dpi",
                    "50",
                    *extra,
                ]
            )

        # ``--spacetime`` adds one figure per colour scale for the
        # whole run, and the ``.npz`` behind the pair.  The budget's
        # k-sum changes sign, so it draws no log figure.
        st_dir = root / "st"
        assert run(st_dir, "--spacetime") == 0
        assert {p.name for p in st_dir.iterdir()} - defaults == {
            "spacetime_e",
            "spacetime_budget",
        }
        files = sorted(f.name for f in (st_dir / "spacetime_e").iterdir())
        assert files == [
            "spacetime_e.npz",
            "spacetime_e_lin.png",
            "spacetime_e_log.png",
        ]
        assert sorted(
            f.name for f in (st_dir / "spacetime_budget").iterdir()
        ) == ["spacetime_budget.npz", "spacetime_budget_lin.png"]
        assert all(f.stat().st_size > 0 for f in st_dir.rglob("*.png"))

        # ``--no-budget`` drops both budget sets, and ``--budget`` --
        # the default -- still parses, for the command lines that pass
        # it; ``--x0`` adds nothing here, these members carrying no
        # such plane.
        lean = root / "lean"
        assert run(lean, "--no-budget", "--x0") == 0
        assert {p.name for p in lean.iterdir()} == {
            f"spectra_{prefix}_{m}{track}"
            for prefix in ("e", tsm.SHAPE)
            for m in "xz"
            for track in ("", "_track")
        }
        parser = tsm.build_parser()
        required = ["--members", "m", "--out", "o", "--re", "1"]
        for extra, drawn in (
            ([], True),
            (["--budget"], True),
            (["--no-budget"], False),
        ):
            parsed = parser.parse_args([*required, "--re-tau", "1", *extra])
            assert parsed.budget is drawn, extra

        # Each switch adds exactly its own family (case 12); no reference
        # map carries a track.  A whole-run family needs no frames and a
        # map no second one.
        for extra, gained in (
            (["--reference"], {"spectra_r_x", "spectra_r_z"}),
            (["--decorr"], {"spectra_decorr_x", "spectra_decorr_z"}),
            (
                ["--decorr-k"],
                {"spectra_decorr_k_x", "spectra_decorr_k_z"},
            ),
            (
                ["--reference", "--spacetime"],
                {
                    "spectra_r_x",
                    "spectra_r_z",
                    "spacetime_e",
                    "spacetime_r",
                    "spacetime_budget",
                },
            ),
            (
                ["--decorr-k", "--spacetime"],
                {
                    "spectra_decorr_k_x",
                    "spectra_decorr_k_z",
                    "spacetime_decorr_k",
                    "spacetime_e",
                    "spacetime_budget",
                },
            ),
            (
                ["--history"],
                {f"history_{b}" for b in ("e", tsm.SHAPE, "budget")},
            ),
            (["--front"], {"front_x", "front_z"}),
            (["--moment-budget"], {"moments_y", "moments_x", "moments_z"}),
            (
                ["--growth"],
                {f"growth_{k}" for k in ("global", "x", "z", "y", "ssp")},
            ),
        ):
            target = root / "-".join(e.strip("-") for e in extra)
            framed = any(tag.startswith("spectra_") for tag in gained)
            fewer = ["--last", "0"] if framed else ["--no-frames"]
            if framed and "--spacetime" in extra:
                fewer = []
            assert run(target, *extra, *fewer) == 0
            got = {p.name for p in target.iterdir()} - defaults
            assert got == gained, (extra, got)

        # ``--series`` is exact, and an unknown tag is refused rather
        # than quietly dropped.
        one = root / "one"
        assert run(one, "--series", "budget_z") == 0
        assert sorted(p.name for p in one.iterdir()) == [
            "budget_z",
            "budget_z_track",
        ]
        _raises(
            lambda: run(root / "none", "--series", "spectra_e_x0"),
            "unknown series",
        )


def test_history_maps() -> None:
    """The premultiplied histories, each premultiplied after its sum."""
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 4, seed=41)
    series = _series("twin_yspectra", [_member(meta, rec)])
    for component in (1, None):
        plain = tsm.make_spacetime(
            series, "e", options=options, component=component
        )
        pre = tsm.make_spacetime(
            series, "e", options=options, component=component, premultiply=True
        )
        assert np.allclose(pre.values, plain.values * plain.y[None, :])
        assert pre.provenance["premultiplier"] == "y"
        assert pre.title.startswith("$y^+")
    n_half = (NY + 1) // 2
    weights = 2.0 * np.asarray(meta["y_weights"])[:n_half]
    weights[-1] = meta["y_weights"][n_half - 1]  # the mid-plane: itself
    assert np.allclose(tsm.half_weights(series), weights)
    harmonics = np.arange(NKZ, dtype=float)
    for component in (0, None):
        e = (
            rec["e_x"].sum(axis=1)
            if component is None
            else rec["e_x"][:, component]
        )
        folded = 0.5 * (e[:, :n_half] + e[:, ::-1][:, :n_half])
        average = np.einsum("j,tjk->tk", weights, folded)
        want = options.units.energy((average[:, 1:] * harmonics[1:])[:, ::-1])
        drawn = tsm.make_scaletime(
            series, "e", "x", options=options, component=component
        )
        assert np.allclose(drawn.values, want)
        assert np.all(np.diff(drawn.lam) > 0.0)
        no_vf = tsm.MapOptions(options.units, volume_fac=False)
        again = tsm.make_scaletime(
            series, "e", "x", options=no_vf, component=component
        )
        assert np.allclose(again.values, drawn.values)
    # One total, read both ways: the lambda map's bands, unpremultiplied
    # and with the m = 0 column back, average to what the y map holds.
    bands = drawn.values[:, ::-1] / harmonics[None, 1:] * U_TAU**2
    zero = tsm.y_averaged(series, "e", "x", "mean").sum(axis=1)[:, 0]
    plain = tsm.make_spacetime(series, "e", options=options)
    profile = plain.values * U_TAU**2 / VOLUME_FAC
    assert np.allclose(
        bands.sum(axis=1) + zero, np.einsum("j,tj->t", weights, profile)
    )
    # A shape history: each row over its own peak, in any unit system.
    outer = tsm.MapOptions(tsm.Units(RE, RE_TAU, wall=False))
    for component in (0, None):
        wall_map = tsm.make_spacetime(
            series, tsm.SHAPE, options=options, component=component
        )
        outer_map = tsm.make_spacetime(
            series, tsm.SHAPE, options=outer, component=component
        )
        ylim = tsm.y_limits(series, options)
        _, shown = wall_map.drawn(ylim)
        assert np.allclose(shown.max(axis=1), 1.0)
        assert np.allclose(wall_map.values, outer_map.values)
        assert wall_map.provenance["row_peaks"].shape == (rec.size,)
        lam_map = tsm.make_scaletime(
            series, tsm.SHAPE, "z", options=options, component=component
        )
        assert np.allclose(lam_map.values.max(axis=1), 1.0)
        assert np.allclose(
            lam_map.values,
            tsm.make_scaletime(
                series, tsm.SHAPE, "z", options=outer, component=component
            ).values,
        )
    # The budget's production is its two parts, in both histories.
    budget_meta = _meta("twin_ybudget")
    budget = _series(
        "twin_ybudget",
        [_member(budget_meta, _records(budget_meta, "twin_ybudget", 4))],
    )
    whole = tsm.make_spacetime(
        budget, "prod", options=options, premultiply=True
    )
    parts = [
        tsm.make_spacetime(budget, t, options=options, premultiply=True)
        for t in ("prod_mean", "prod_fluct")
    ]
    assert np.allclose(whole.values, parts[0].values + parts[1].values)
    whole = tsm.make_scaletime(budget, "prod", "z", options=options)
    parts = [
        tsm.make_scaletime(budget, t, "z", options=options)
        for t in ("prod_mean", "prod_fluct")
    ]
    assert np.allclose(whole.values, parts[0].values + parts[1].values)
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        style = tsm.PlotStyle(dpi=40)
        expected = {
            "e": ["lin", "log"],
            tsm.SHAPE: ["lin"],
            "": ["lin"],
        }
        for base, scales in expected.items():
            stem = "twin_ybudget" if base == "" else "twin_yspectra"
            which = budget if base == "" else series
            tag = f"history_{base or 'budget'}"
            written = tsm.render_history(
                which,
                tsm.SeriesSpec(stem, base, "", tsm.HISTORY),
                tag,
                out,
                options=options,
                style=style,
                quiet=True,
            )
            want = sorted(
                [f"{tag}_{k}_{sc}.png" for k in "yxz" for sc in scales]
                + [f"{tag}_{k}.npz" for k in "yxz"]
            )
            assert sorted(p.name for p in written) == want, (tag, written)
            stored = np.load(out / tag / f"{tag}_x.npz")
            n_panels = 3 if base == "" else 4
            assert stored["values"].shape[:2] == (n_panels, rec.size)
            assert str(stored["premultiplier"]) == "k"
            assert str(stored["abscissa"]) == "lambda_z"
            assert stored["quantiles"].shape == (n_panels, rec.size, 3)
            if base:
                # The median line halves the energy the harmonics hold,
                # k E / m each, whatever the longest's width as drawn.
                lam = stored["x_plotted"]
                held = stored["values"][0, -1] * lam
                below = (np.cumsum(held) - 0.5 * held) / held.sum()
                median = np.log(stored["quantiles"][0, -1, 1])
                assert np.isclose(np.interp(median, np.log(lam), below), 0.5)
            if base == tsm.SHAPE:
                assert np.isfinite(stored["row_peaks"]).all()
            else:
                assert np.isnan(stored["row_peaks"]).all()
            assert (
                str(np.load(out / tag / f"{tag}_y.npz")["premultiplier"])
                == "y"
            )
    print("history maps: OK")


def test_quantile_curves() -> None:
    """The quantile lines of a history: of the mass each column holds."""
    x = np.logspace(0.0, 2.0, 201)
    values = np.ones((3, x.size))
    values[1] = 0.0  # nothing drawn: no quantile
    values[2] = -1.0  # negative values carry no mass either
    q = tsm.quantile_curves(
        x, values, tsm._history_widths(x, "y", True), (0.1, 0.5, 0.9)
    )
    # Uniform in ln x: the quantiles sit at those fractions of the axis.
    assert np.allclose(np.log10(q[0]), [0.2, 1.0, 1.8], atol=0.01)
    assert np.isnan(q[1:]).all()
    # A linear axis measures in x itself.
    y = np.linspace(0.0, 10.0, 101)
    lin = tsm.quantile_curves(
        y,
        np.ones((1, 101)),
        tsm._history_widths(y, "y", False),
        (0.5,),
        x_log=False,
    )
    assert np.allclose(lin, 5.0, atol=0.06)
    # Over the wavelengths the mass is the energy of each harmonic, the
    # longest's included.
    energy = np.array([0.5, 0.3, 0.2])  # of m = 1, 2, 3
    m = np.array([1.0, 2.0, 3.0])
    lam = 6.0 / m[::-1]
    for key in ("x", "z"):
        widths = tsm._history_widths(lam, key, True)
        premultiplied = (m * energy)[::-1][None, :]
        assert np.allclose(premultiplied * widths, energy[::-1])
        # The cumulative energy to each sample: 0.1, 0.35, 0.75.
        median = tsm.quantile_curves(lam, premultiplied, widths, (0.5,))
        want = np.exp(np.interp(0.5, [0.1, 0.35, 0.75], np.log(lam)))
        assert np.allclose(median, want), (median, want)
    print("quantile lines: OK")


def _gaussian_map(values_scale: float = 1.0, shift: float = 0.0) -> tsm.Map:
    """A planted Gaussian blob in (ln lambda, ln y), as a drawn map.

    Its wavelengths are a box's harmonics, as every map's are.
    """
    lam = 15000.0 / np.arange(1, 3001)[::-1]
    y = np.logspace(0.0, 2.2, 151)
    dx = np.log(lam)[None, :] - np.log(150.0)
    dy = np.log(y)[:, None] - np.log(30.0)
    inv = np.linalg.inv([[0.3, 0.1], [0.1, 0.25]])
    q = inv[0, 0] * dx**2 + 2.0 * inv[0, 1] * dx * dy + inv[1, 1] * dy**2
    return tsm.Map(
        lam=lam,
        y=y,
        values=values_scale * np.exp(-0.5 * q) - shift,
        title="",
        name="s_x",
        non_negative=True,
        y_log=True,
    )


def test_size_and_tilt() -> None:
    """The moments of a map as drawn: planted, scaled, signed, drawn."""
    from dnsjax_lab.analysis.twin.moments import log_moments

    sums, share = tsm.map_moment_sums(_gaussian_map())
    m = log_moments(sums)
    assert abs(float(m.mean_lam) - np.log(150.0)) < 2e-3
    assert abs(float(m.mean_y) - np.log(30.0)) < 2e-3
    assert np.allclose(
        [m.var_lam, m.var_y, m.cov], [0.3, 0.25, 0.1], atol=3e-3
    )
    assert share == 0.0
    # Few harmonics: each weighs what it holds, the longest included.
    held = np.array([5.0, 3.0, 2.0, 1.0, 0.5])
    order = np.arange(1, held.size + 1)
    ln_lam = np.log(900.0 / order)
    few = replace(
        _gaussian_map(),
        lam=(900.0 / order)[::-1],
        values=(_gaussian_map().y[:, None] * order * held)[:, ::-1],
    )
    got = log_moments(tsm.map_moment_sums(few)[0])
    mean = held @ ln_lam / held.sum()
    assert np.isclose(got.mean_lam, mean, rtol=1e-12)
    var = held @ (ln_lam - mean) ** 2 / held.sum()
    assert np.isclose(got.var_lam, var, rtol=1e-10)
    # The map's premultiplier is what makes that the stored energy.
    spectra = _series(
        "twin_yspectra",
        [
            _member(
                _meta("twin_yspectra"),
                _records(_meta("twin_yspectra"), "twin_yspectra", 2, seed=6),
            )
        ],
    )
    drawn = tsm.make_map(
        spectra, "s_x", 1, options=tsm.MapOptions(tsm.Units(RE, RE_TAU))
    )
    stored, _ = tsm._select_half(
        spectra.field("e_x")[1].sum(axis=0), spectra.y, "mean"
    )
    stored = stored[:, :0:-1]  # m = 1 last, as the map has it
    share = (drawn.values * tsm._harmonic_widths(drawn.lam)) / stored
    assert np.allclose(share, share[:, :1]), share
    scaled = log_moments(tsm.map_moment_sums(_gaussian_map(5.0))[0])
    for name in ("mean_lam", "mean_y", "var_lam", "var_y", "cov"):
        assert np.isclose(getattr(scaled, name), getattr(m, name))
    signed, share = tsm.map_moment_sums(_gaussian_map(shift=0.1))
    assert share > 0.0
    positive = tsm.map_moment_sums(
        tsm.Map(
            lam=_gaussian_map().lam,
            y=_gaussian_map().y,
            values=np.maximum(_gaussian_map(shift=0.1).values, 0.0),
            title="",
            name="s_x",
            non_negative=True,
            y_log=True,
        )
    )[0]
    assert np.allclose(signed, positive)
    frames = log_moments(sums[None, :])
    x, y = tsm.ellipse_points(frames, 0)
    d = np.vstack([x - frames.mean_lam[0], y - frames.mean_y[0]])
    cov = np.array(
        [[frames.var_lam[0], frames.cov[0]], [frames.cov[0], frames.var_y[0]]]
    )
    assert np.allclose(np.einsum("in,ij,jn->n", d, np.linalg.inv(cov), d), 1.0)
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_ybudget")
    budget = _series(
        "twin_ybudget",
        [_member(meta, _records(meta, "twin_ybudget", 3, seed=89))],
    )
    track = tsm.track_peak(
        budget,
        "prod_x",
        None,
        options=options,
        n_levels=10,
        ylim=tsm.y_limits(budget, options),
    )
    assert track.moments.mass.shape == (3,)
    assert track.negative.shape == (3,) and np.all(track.negative >= 0.0)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        spectra_meta = _meta("twin_yspectra")
        _write_member(
            root / "a",
            "twin_yspectra",
            spectra_meta,
            _records(spectra_meta, "twin_yspectra", 3, seed=5),
        )
        code = tsm.main(
            [
                "--members",
                str(root / "a"),
                "--out",
                str(root / "out"),
                "--re",
                str(RE),
                "--re-tau",
                str(RE_TAU),
                "--series",
                "spectra_e_x",
                "--stride",
                "1",
                "--no-frames",
                "--usetex",
                "off",
                "--dpi",
                "40",
                "--quiet",
            ]
        )
        assert code == 0
        assert sorted(p.name for p in (root / "out").iterdir()) == [
            "spectra_e_x_track"
        ]
        names = sorted(
            p.name for p in (root / "out" / "spectra_e_x_track").iterdir()
        )
        assert names == [
            "spectra_e_x_moments.npz",
            "spectra_e_x_moments.png",
            "spectra_e_x_track.npz",
            "spectra_e_x_track.png",
        ]
        stored = np.load(
            root / "out" / "spectra_e_x_track" / "spectra_e_x_moments.npz"
        )
        assert stored["rho"].shape == (4, 3)
        assert str(stored["premultiply"]) == "k"
    print("size and tilt: OK")


def _linear_pair(n_t: int = 41, dt: float = 0.01, seed: int = 3):
    r"""A spectra and a budget member whose terms add up to `$\partial_t e$`.

    The difference energy is linear in time on every plane entry, and
    the six stored densities that make up the rate are a random split
    of its slope (``eps`` is free: it cancels between the dissipation
    and the viscous transport), so the moment budget must close on the
    moments' own rates up to the differencing of the sampled clock.
    """
    rng = np.random.default_rng(seed)
    base = rng.random((3, NY, NKZ, NKX)) + 0.5
    slope = rng.random((3, NY, NKZ, NKX)) - 0.3
    t = 100.0 + dt * np.arange(n_t)
    s_meta, b_meta = _meta("twin_yspectra"), _meta("twin_ybudget")
    table = s_meta | {"includes_ref": True}  # both halves (_records)
    spectra = np.zeros(n_t, dtype=tsm._record_dtype(table, "twin_yspectra"))
    budget = np.zeros(n_t, dtype=tsm._record_dtype(b_meta, "twin_ybudget"))
    spectra["t"] = budget["t"] = t
    plane = base[None] + (t - t[0])[:, None, None, None, None] * slope[None]
    blocks = {
        "x": lambda a: a.sum(axis=-1),
        "z": lambda a: a.sum(axis=-2),
        "xz00": lambda a: a[..., 0, 0],
    }
    for suffix, block in blocks.items():
        spectra[f"e_{suffix}"] = block(plane)
        spectra[f"r_{suffix}"] = block(np.broadcast_to(base, plane.shape))
    rate = slope.sum(axis=0)  # the component-summed rate, (ny, nkz, nkx)
    shares = rng.random(6)
    shares /= shares.sum()
    noise = rng.standard_normal((6, NY, NKZ, NKX))
    noise -= noise.mean(axis=0)
    stored = ("P_U", "P_r", "T_ref", "T_self", "V", "Wp")
    for index, term in enumerate(stored):
        density = shares[index] * rate + 0.3 * noise[index]
        for suffix, block in blocks.items():
            budget[f"{term}_{suffix}"] = block(
                np.broadcast_to(density, (n_t, *density.shape))
            )
    eps = rng.random((NY, NKZ, NKX))
    for suffix, block in blocks.items():
        budget[f"eps_{suffix}"] = block(
            np.broadcast_to(eps, (n_t, *eps.shape))
        )
    return (s_meta, spectra), (b_meta, budget)


def test_moment_budget() -> None:
    """The per-term rates add up to the moments' own rates."""
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    (s_meta, s_rec), (b_meta, b_rec) = _linear_pair()
    spectra = _series("twin_yspectra", [_member(s_meta, s_rec)])
    budget = _series("twin_ybudget", [_member(b_meta, b_rec)])
    for marginal in ("", "x", "z"):
        result = tsm.moment_budget(spectra, budget, marginal, options)
        fields = (
            ("mass", "mean_y", "var_y")
            if not marginal
            else ("mass", "mean_lam", "mean_y", "var_lam", "var_y", "cov")
        )
        for name in fields:
            total = result["total"][name][1:-1]
            own = result["finite_difference"][name][1:-1]
            big = np.abs(result["contributions"][name]).max()
            assert np.allclose(total, own, atol=2e-3 * big), (marginal, name)
        assert len(result["groups"]) == 7
        assert ("press_input" in result["groups"]) == (not marginal)
    short = _series("twin_ybudget", [_member(b_meta, b_rec[:-1])])
    _raises(
        lambda: tsm.moment_budget(spectra, short, "x", options),
        "both need the same frames",
    )
    labels = dict(tsm._MOMENT_ROWS_Y) | dict(tsm._MOMENT_ROWS_JOINT)
    assert r"\mu_{\ln y}" in labels["mean_y"]
    assert r"\mu_{\ln\lambda}" in labels["mean_lam"]
    rows = tsm._MOMENT_ROWS_Y + tsm._MOMENT_ROWS_JOINT
    assert not any(r"\langle" in label for _, label in rows)
    print("moment budget closes: OK")


def test_front_times() -> None:
    """When each cell rises through the level for good."""
    t = np.arange(5.0)
    r = np.array(
        [
            [0.6, 0.0, 0.1, 0.0, 0.7],
            [0.4, 0.1, 0.2, 0.6, 0.8],
            [0.3, 0.2, 0.3, 0.7, 0.9],
            [0.6, 0.3, 0.9, 0.8, 0.9],
            [0.7, 0.4, 1.0, 0.9, 0.9],
        ]
    )
    got = tsm.front_times(t, r, 0.5)
    # A dip below the level is not the crossing; the last rise is.
    want = [2.0 + 0.2 / 0.3, np.nan, 2.0 + 0.2 / 0.6, 0.5 / 0.6, 0.0]
    assert np.allclose(got, want, equal_nan=True), got
    # A pair that has decorrelated completely is above the level from
    # the first frame, everywhere.
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    series = _series("twin_yspectra", [_member(meta, _saturated(meta))])
    for map_ in tsm.front_maps(series, "x", options):
        finite = map_.values[np.isfinite(map_.values)]
        assert finite.size and np.allclose(finite, series.t_rel[0] * U_TAU)
    title = tsm._front_suptitle(series, options.units, 0.5)
    assert r"e/2\bar{r}$ rises through $0.5$" in title, title
    assert r"\langle" not in title.splitlines()[0], title
    print("front times: OK")


def test_growth_laws() -> None:
    """The growth figures' phases, global curve and band rates."""
    gamma0, nu, t1 = 0.4, 0.06, 30.0
    t = np.arange(0.0, 120.0, 0.1)
    f = (nu / gamma0) * np.log1p(np.exp(gamma0 * (t - t1)))
    sat = 2.5
    phases = tsm.growth_phases(t, sat * (1.0 - np.exp(-f)), sat)
    assert abs(phases.exponential[2] - gamma0) < 0.1 * gamma0
    assert abs(phases.decorrelation[2] - nu) < 0.1 * nu
    assert phases.decorrelation[0] > phases.exponential[1]
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    # The summary states both rates per h/u_tau, the clock's rate over
    # u_tau.
    energy = sat * (1.0 - np.exp(-f))
    fig = tsm.growth_summary_figure(
        types.SimpleNamespace(t_rel=t, n_members=1),
        tsm.GrowthCurves(
            t=t,
            energy=energy[None, :],
            saturation=np.array([sat]),
            labels=["E"],
            members=energy[None, :],
        ),
        phases,
        options,
        tsm.PlotStyle(),
    )
    ax_e, ax_g, ax_f, _ = fig.axes[:4]
    gamma_label = options.units.per_time(phases.exponential[2])
    nu_label = options.units.per_time(phases.decorrelation[2])
    assert any(
        f"{gamma_label:.3g}" in label
        and r"u_\tau/h" in label
        and "longest window" in label
        for label in ax_e.get_legend_handles_labels()[1]
    )
    assert any(
        f"{nu_label:.3g}" in label
        and r"u_\tau/h" in label
        and r"\kappa" in label
        for label in ax_f.get_legend_handles_labels()[1]
    )
    # The late rate is kappa on every panel: nu is the viscosity.
    assert not any(
        r"\nu" in label
        for ax in fig.axes
        for label in ax.get_legend_handles_labels()[1]
    )
    assert ax_e.get_xlabel() == r"$t\,u_\tau/h$"
    assert r"u_\tau/h" in ax_g.get_ylabel()
    # The axis spans the outer clock, not the code one.
    assert 0.0 < ax_e.get_xlim()[1] <= t[-1] * U_TAU * (1.0 + 1e-12)
    # One member and no references: no band, no line across.
    assert not _bands(ax_g) and not _across(ax_g)
    plt.close(fig)

    # Two members whose geometric mean is the curve: the band is their
    # standard error of gamma about the drawn gamma, and the Lyapunov
    # references are drawn at 2 lambda_1 in u_tau/h.
    wobble = 0.01 * np.sin(t)
    pair = energy * np.exp(np.stack([wobble, -wobble]))
    two = tsm.GrowthCurves(
        t=t,
        energy=energy[None, :],
        saturation=np.array([sat]),
        labels=["E"],
        members=pair,
    )
    error = tsm.member_rate_error(two)
    assert np.allclose(error, 0.01 * np.abs(np.gradient(np.sin(t), t)))
    assert np.allclose(tsm.log_rate(t, pair).mean(axis=0), two.gamma[0])
    fig = tsm.growth_summary_figure(
        types.SimpleNamespace(t_rel=t, n_members=2),
        two,
        phases,
        options,
        tsm.PlotStyle(),
        two_lambda_plus=0.042,
        copies_lambda_plus=0.02,
    )
    ax_g = fig.axes[1]
    want = [0.04 * RE_TAU, 0.042 * RE_TAU]
    assert np.allclose(_across(ax_g), want), _across(ax_g)
    lo, hi = ax_g.get_ylim()
    assert lo < min(want) and max(want) < hi
    (band,) = _bands(ax_g)
    gamma = options.units.per_time(two.gamma[0])
    top = gamma + options.units.per_time(error)
    bottom = np.maximum(gamma - options.units.per_time(error), lo)
    for x, y in band.get_paths()[0].vertices:
        at = np.flatnonzero(two.r[0] == x)
        assert at.size, x
        assert np.any(np.isclose(y, top[at]) | np.isclose(y, bottom[at]))
    legend = [text.get_text() for text in ax_g.get_legend().get_texts()]
    assert {
        r"$\gamma(R)$, $\pm$ member standard error",
        r"$2\lambda_1$, literature",
        r"$2\lambda_1$, reference copies",
    } <= set(legend), legend
    plt.close(fig)
    parser = tsm.build_parser()
    base = ["--members", "a", "--out", "o", "--re", str(RE)]
    base += ["--re-tau", str(RE_TAU)]
    args = parser.parse_args(
        base + ["--two-lambda-plus", "0.042", "--copies-lambda-plus", "0.02"]
    )
    assert (args.two_lambda_plus, args.copies_lambda_plus) == (0.042, 0.02)
    for bad in ("0", "-1", "nan", "inf"):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(base + ["--copies-lambda-plus", bad])
        except SystemExit:
            continue
        raise AssertionError(f"--copies-lambda-plus {bad} was accepted")
    meta = _meta("twin_yspectra")
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        members = []
        # Parents as a long run harvests them: the first member's
        # printed t crosses from six decimals to five at t = 1000,
        # which moves its phase by several 1e-6, so only the members'
        # step counts put every row of both on one grid.
        for index, start in enumerate((998.3712345678, 1123.4567891234)):
            rec = _records(meta, "twin_yspectra", 4, t0=start, seed=index)
            directory = _write_member(
                root / f"m{index}",
                "twin_yspectra",
                meta,
                rec,
                parent_t=start,
            )
            record = json.loads((directory / "twin.json").read_text())
            record["dt"] = 0.01
            record["format_version"] = 1
            (directory / "twin.json").write_text(json.dumps(record))
            steps = np.arange(0, 311, 10)  # every 0.1 over 3.1 units
            t_abs = start + 0.01 * steps
            energy = (1.0 + index) * np.exp(0.3 * 0.01 * steps)
            lines = ["#  t  E_d  E_ref"] + [
                f"  {ta:.9g}  {e:.9g}  {1.0:.9g}"
                for ta, e in zip(t_abs, energy, strict=True)
            ]
            (directory / "twin.dat").write_text("\n".join(lines) + "\n")
            members.append(directory)
        series = tsm.open_series(members, "twin_yspectra")
        curves = tsm.growth_global(series, options)
        assert curves.source == "twin.dat", curves.source
        assert curves.members.shape == (2, 31)
        assert np.allclose(curves.t, 0.1 * np.arange(31))
        assert np.allclose(
            curves.energy[0], np.sqrt(curves.members[0] * curves.members[1])
        )
        assert np.isclose(
            curves.saturation[0], 2.0 * series.reference_scale().sum()
        )
        npz = tsm.write_growth_npz(
            root / "global.npz",
            series,
            curves,
            options,
            [tsm.growth_phases(curves.t, curves.energy[0], 1.0)],
            tsm.exponential_rate(curves),
            two_lambda_plus=0.042,
        )
        with np.load(npz) as z:
            assert float(z["two_lambda_plus"]) == 0.042
            assert np.isnan(z["copies_lambda_plus"])
            assert np.allclose(
                z["gamma_member_se"],
                options.units.per_time(tsm.member_rate_error(curves)),
                equal_nan=True,
            )
        (members[1] / "twin.dat").unlink()  # one member without it
        fallback = tsm.growth_global(
            tsm.open_series(members, "twin_yspectra"), options
        )
        assert fallback.source.startswith("twin_yspectra")
        assert np.allclose(fallback.t, series.t_rel)
        totals = tsm.member_energies(series)
        assert np.allclose(fallback.members, totals)
    # A band's rates are its own terms over its own energy.
    spectra = _series(
        "twin_yspectra",
        [_member(meta, _records(meta, "twin_yspectra", 4, seed=2))],
    )
    b_meta = _meta("twin_ybudget")
    budget = _series(
        "twin_ybudget",
        [_member(b_meta, _records(b_meta, "twin_ybudget", 4, seed=8))],
    )
    bands = tsm.growth_bands(spectra, "z", options, budget)
    columns = tsm._band_columns(NKX)
    want_energy = tsm.y_averaged(spectra, "e", "z", "mean").sum(axis=1)
    mean = tsm._y_averaged_many(spectra, ["e_xz00"], "mean")[0].sum(axis=1)
    want_energy[:, 0] -= mean
    assert np.allclose(bands.energy, want_energy[:, columns].T)
    prod_mean = tsm.y_averaged(budget, "prod_mean", "z", "mean")
    prod_mean[:, 0] -= tsm._y_averaged_many(
        budget, ["prod_mean_xz00"], "mean"
    )[0]
    assert np.allclose(
        bands.rates["prod_mean"], prod_mean[:, columns].T / bands.energy
    )
    # A window inside saturation whose energy drifts down has no
    # positive rate: the summary draws it, its gamma-R panel empty.
    t = np.arange(150.0, 160.0, 0.1)
    drift = sat * (1.02 - 0.002 * (t - 150.0))
    window = tsm.GrowthCurves(
        t=t,
        energy=drift[None, :],
        saturation=np.array([sat]),
        labels=["E"],
        members=drift[None, :],
    )
    fig = tsm.growth_summary_figure(
        types.SimpleNamespace(t_rel=t, n_members=1),
        window,
        tsm.growth_phases(t, drift, sat),
        options,
        tsm.PlotStyle(),
    )
    plt.close(fig)
    print("growth laws: OK")


def _known_member(
    directory: Path,
    energy,
    *,
    dt: float = 0.01,
    every: int = 20,
    n_t: int = 40,
    every_b: int | None = None,
    n_b: int | None = None,
    every_e: int = 1,
    phase: int = 0,
    t0: float = 100.0,
    re: float | None = RE,
    reference: bool = True,
    record_dt: bool = True,
    mean_share=None,
    bins: bool = False,
) -> Path:
    r"""A member whose saturation fraction is ``energy(t)`` in every mode.

    The reference is steady, and the difference is ``2 energy(t)`` times
    it less its `$(0, 0)$` mode, so `$R$` is ``energy(t)`` in the total,
    in every band, at every height and in each of the self-sustaining
    process's parts.  Records every *every* steps of *dt* (the budget's
    *n_b* every *every_b*, its terms adding up to `$\partial_t e$`),
    displaced by *phase* steps after the first; ``twin.dat`` every
    *every_e*.  Without *record_dt* ``twin.json`` names no ``dt``.
    *mean_share* ``(t)`` adds a `$(0, 0)$` mode of that share of the rest
    to the spectra and to ``E_d``; *bins* records it as ``E_dU`` too.
    """
    steps = np.arange(n_t) * every
    if phase:
        steps = np.concatenate([[0], phase + steps[:-1]])
    params = {} if re is None else {"params": {"phys": {"re": re}}}
    meta = _meta("twin_yspectra", dt=dt, it_yspectra=every, **params)
    shape = _saturated(_meta("twin_yspectra"), n_t=1)
    rec = np.zeros(
        n_t,
        dtype=tsm._record_dtype(
            meta | {"includes_ref": reference}, "twin_yspectra"
        ),
    )
    rec["t"] = t0 + dt * steps
    fraction = energy(dt * steps)
    for name in rec.dtype.names[1:]:
        one = shape[name][0]
        amount = fraction if name.startswith("e_") else np.ones(n_t)
        rec[name] = amount.reshape(-1, *([1] * one.ndim)) * one
    total = float(
        np.einsum("j,cjk->", np.asarray(meta["y_weights"]), shape["e_x"][0])
    )
    mode_share = mean_share or np.zeros_like
    if mean_share is not None:
        profile = total * fraction * mode_share(dt * steps)
        profile = profile[:, None] / np.sum(meta["y_weights"])
        for name in ("e_x", "e_z"):
            rec[name][:, 0, :, 0] += profile
        rec["e_xz00"][:, 0] += profile
    _write_member(directory, "twin_yspectra", meta, rec, parent_t=t0)

    every_b, n_b = every_b or every, n_b or n_t
    t_b = dt * every_b * np.arange(n_b)
    rate = (energy(t_b + 1e-5) - energy(t_b - 1e-5)) / 2e-5
    b_meta = _meta("twin_ybudget", dt=dt, it_ybudget=every_b, **params)
    b_rec = np.zeros(n_b, dtype=tsm._record_dtype(b_meta, "twin_ybudget"))
    b_rec["t"] = t0 + t_b
    shares = {"P_U": 1.5, "P_r": 0.3, "T_ref": -0.2, "T_self": -0.1}
    for term, share in (shares | {"V": -0.5, "eps": 0.5, "Wp": 0.0}).items():
        for suffix in b_meta["suffixes"]:
            one = shape[f"e_{suffix}"][0].sum(axis=0)
            b_rec[f"{term}_{suffix}"] = (
                share * rate.reshape(-1, *([1] * one.ndim)) * one
            )
    _write_member(directory, "twin_ybudget", b_meta, b_rec, parent_t=t0)

    record = {"parent": f"{directory.name}.tar", "parent_t": t0}
    record |= {"format_version": 1} | ({"dt": dt} if record_dt else {})
    (directory / "twin.json").write_text(json.dumps(record))
    at = np.arange(0, steps[-1] + 1, every_e)
    if phase:
        at = np.concatenate([[0], np.arange(phase, steps[-1] + 1, every_e)])
    lines = ["#  t  E_d  E_ref" + ("  E_dU" if bins else "")]
    for step in at:
        t = np.asarray(dt * step)
        rest = total * energy(t)
        mode = rest * float(mode_share(t))
        lines.append(
            f"  {t0 + t:.9g}  {rest + mode:.12g}  1.0"
            + (f"  {mode:.12g}" if bins else "")
        )
    (directory / "twin.dat").write_text("\n".join(lines) + "\n")
    return directory


def _main(out: Path, members, *extra: str) -> tuple[int, str]:
    """``main()`` on *members*: its exit code, and all that it printed."""
    argv = ["--members", *map(str, members), "--out", str(out)]
    argv += ["--re", str(RE), "--re-tau", str(RE_TAU), "--stride", "1"]
    argv += ["--usetex", "off", "--dpi", "40", "--no-frames", *extra]
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        code = tsm.main(argv)
    return code, said.getvalue()


def test_growth_of_a_known_law() -> None:
    """Members on a known curve give it back, whatever they were run at."""
    rate = 0.6

    def exponential(t):
        return 1e-4 * np.exp(rate * np.asarray(t))

    def logistic(t):
        return 1.0 / (1.0 + np.exp(-rate * (np.asarray(t) - 6.0)))

    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    outer = tsm.MapOptions(tsm.Units(RE, RE_TAU, wall=False))
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        # Two time steps, and a member whose record names none: one clock.
        fine = _known_member(root / "fine", exponential, every_e=2)
        coarse = _known_member(
            root / "coarse", exponential, dt=0.02, every=10, t0=150.0
        )
        blank = _known_member(
            root / "blank",
            exponential,
            t0=150.0,
            every_e=10,
            record_dt=False,
        )
        for pair, n_t in (
            ((fine, coarse), 391),
            ((coarse, fine), 391),
            ((fine, blank), 79),
        ):
            series = tsm.open_series(pair, "twin_yspectra")
            curves = tsm.growth_global(series, options)
            assert curves.source == "twin.dat", curves.source
            assert curves.t.size == n_t, curves.t.size
            assert np.allclose(curves.gamma, rate, rtol=1e-6)
            assert np.allclose(curves.r[0], exponential(curves.t))
            assert np.allclose(curves.members[0], curves.members[1])

        # The mean mode is no part of R, whatever its share does and
        # wherever it is read from.
        def drifting(t):
            return 0.02 * (1.0 + 0.5 * np.sin(0.3 * np.asarray(t)))

        for name, options_, source in (
            ("mode", {}, "twin.dat"),
            ("binned", {"bins": True}, "twin.dat"),
            ("late", {"every_e": 200}, "twin_yspectra"),
        ):
            one = _known_member(
                root / name, exponential, mean_share=drifting, **options_
            )
            series = tsm.open_series([one], "twin_yspectra", stride=4)
            curves = tsm.growth_global(series, options)
            assert curves.source.startswith(source), curves.source
            truth = exponential(curves.t)
            assert np.allclose(curves.r[0], truth, rtol=3e-6), name
            assert np.allclose(curves.gamma[0, 1:-1], rate, rtol=1e-2), name
        # Displaced grids pair up to --align-atol there as the frames do.
        off = _known_member(
            root / "off", exponential, t0=150.0, phase=4, every_e=10
        )
        ten = _known_member(root / "ten", exponential, every_e=10)
        series = tsm.open_series([ten, off], "twin_yspectra", align_atol=0.05)
        curves = tsm.growth_global(series, options)
        assert curves.source == "twin.dat" and curves.t.size == 77
        # A twin.dat coarser than the frames is not the finest clock.
        sparse = _known_member(root / "sparse", exponential, every_e=200)
        series = tsm.open_series([sparse], "twin_yspectra")
        curves = tsm.growth_global(series, options)
        assert curves.source.startswith("twin_yspectra (ValueError")
        assert np.allclose(curves.r[0], exponential(series.t_rel))

        # The other curves are the same law, and their budget closes on it
        # where it shares the frames.
        member = _known_member(root / "logistic", logistic, n_t=100)
        spectra = tsm.open_series([member], "twin_yspectra")
        budget = tsm.open_series([member], "twin_ybudget")
        for curves, whole in (
            (tsm.growth_bands(spectra, "x", options, budget), True),
            (tsm.growth_bands(spectra, "z", options, budget), True),
            (tsm.growth_rows(spectra, options, budget), False),
            (tsm.growth_ssp(spectra, options, budget), True),
        ):
            truth = logistic(spectra.t_rel)
            assert np.allclose(curves.r, truth[None, :])
            if whole:
                total = sum(curves.rates.values())
                share = 1.0 - truth  # gamma / rate, on the logistic
                # prod_mean + prod_fluct + tr_ref + tr_self + diss: 1.5 +
                # 0.3 - 0.2 - 0.1 - 0.5 of the rate.
                assert np.allclose(total, rate * share, rtol=1e-6)
        labels = tsm.growth_bands(spectra, "x", outer).labels
        assert labels[1:] == [
            rf"$\lambda_z = {LZ / m:g}$" for m in (1, 2, 4)
        ], labels

        # A budget on another cadence leaves its panels out, saying so,
        # and refuses the moment budget with what would serve it.
        slow = _known_member(
            root / "slow", logistic, n_t=40, every_b=40, n_b=20
        )
        out = root / "figures"
        code, said = _main(out, [slow], "--growth")
        assert code == 0
        for kind in ("x", "z", "y", "ssp"):
            assert f"growth_{kind}: no budget panels" in said, said
            assert (out / f"growth_{kind}" / f"growth_{kind}.png").is_file()
        assert "growth_global: no budget" not in said
        _raises(
            lambda: _main(out, [slow], "--series", "moments_y"),
            "twin.it_ybudget equal to",
        )
        with np.load(out / "growth_global/growth_global.npz") as z:
            assert np.allclose(z["r"][0], logistic(z["t"]))
            summary = float(z["exponential"][0, 2])
        # Below the logistic's own, whose rate falls as 1 - R.
        ratio = summary / options.units.per_time(rate)
        assert 0.9 < ratio < 1.0, ratio
        # The line of saturation alone runs at the summary's rate on
        # every growth figure.
        for tag in ("global", "x", "y", "ssp"):
            with np.load(out / f"growth_{tag}/growth_{tag}.npz") as z:
                assert float(z["gamma_0"]) == summary, tag
        _main(out, [slow], "--series", "growth_global", "--half", "lower")
        with np.load(out / "growth_global/growth_global.npz") as z:
            assert str(z["half"]) == "mean"  # twin.dat's whole channel

        # One frame has no rate: the data, and a line for the figure.
        code, said = _main(
            out / "one",
            [member],
            "--last",
            "0",
            "--growth",
            "--moment-budget",
            "--front",
            "--history",
        )
        assert code == 0
        assert said.count("a growth law needs five sample times") == 5, said
        with np.load(out / "one/growth_x/growth_x.npz") as z:
            assert np.isnan(z["gamma"]).all() and np.isfinite(z["r"]).all()
    print("growth of a known law: OK")


def test_growth_windows() -> None:
    """Which samples a curve is drawn over, and what a window says."""
    # The rate is the total's window's, whatever one sample's is.
    t = np.arange(0.0, 30.0, 0.1)
    rates = np.array([0.3, 0.5, 0.6])
    energy = 1e-9 * np.exp(rates[:, None] * t)
    energy[:, 20] *= 1.2  # one noisy sample, gamma up to twice the rate
    curves = tsm.GrowthCurves(
        t=t, energy=energy, saturation=np.ones(3), labels=["a", "b", "c"]
    )
    total = replace(curves, energy=energy[1:2], saturation=np.ones(1))
    gamma_0 = tsm.exponential_rate(total)
    assert np.isclose(gamma_0, 0.5, rtol=1e-3)
    falling = replace(total, energy=energy[1:2, ::-1])
    assert np.isnan(tsm.exponential_rate(falling))
    units = tsm.Units(RE, RE_TAU)
    fig, (ax_g, ax_f) = plt.subplots(1, 2)
    for given, drawn in ((np.nan, 0), (gamma_0, 1)):
        ax_g.clear()
        tsm._law_axes(ax_g, ax_f, curves, given, units, [{}, {}, {}])
        lines = [
            line
            for line in ax_g.get_lines()
            if line.get_label() == r"$\gamma_0(1 - R)$"
        ]
        assert len(lines) == drawn
    at_small_r = float(lines[0].get_ydata()[0])
    assert np.isclose(at_small_r, units.per_time(0.5), rtol=2e-3), at_small_r
    plt.close(fig)
    # A curve starts at its largest positive rate.
    r = np.array([1e-4, 2e-4, 4e-4, 8e-4])
    path = tsm._rate_path(r, np.array([5.0, -1.0, 3.0, 2.0]))
    assert path.tolist() == [True, False, True, True]
    path = tsm._rate_path(r, np.array([1.0, 3.0, np.nan, 2.0]))
    assert path.tolist() == [False, True, False, True]
    # A window is found on the logistic too, near 0.89 of its rate, and
    # on a power law over a stretch of a fifth in time.
    t = np.arange(0.0, 60.0, 0.01)
    phases = tsm.growth_phases(t, 1.0 / (1.0 + np.exp(-(t - 20.0))), 1.0)
    assert abs(phases.exponential[2] - 1.0) < 0.05
    assert abs(phases.decorrelation[2] - 0.89) < 0.01
    phases = tsm.growth_phases(t, 1e-6 * (t + 1.0) ** 2, 1.0)
    start, stop, _ = phases.exponential
    assert abs((stop + 1.0) / (start + 1.0) - 1.206) < 0.01
    # The decorrelation window follows the exponential one: a longer
    # stretch of constant df/dt before it, of a difference that still
    # grows linearly, is not one.
    early, late = 1e-6 * (1.0 + t), 1.0 - 0.7 * np.exp(-0.2 * (t - 40.0))
    grown = early[t <= 20.0][-1]
    rate = np.log(0.3 / grown) / 20.0
    r = np.where(
        t < 20.0,
        early,
        np.where(t < 40.0, grown * np.exp(rate * (t - 20.0)), late),
    )
    phases = tsm.growth_phases(t, r, 1.0)
    assert abs(phases.exponential[2] / rate - 1.0) < 0.01
    assert phases.decorrelation[0] > 39.0
    assert abs(phases.decorrelation[2] - 0.2) < 0.01
    # A single sample has no rate.
    assert np.isnan(tsm.log_rate(np.zeros(1), np.ones((2, 1)))).all()
    print("growth windows: OK")


def test_what_cannot_be_drawn_is_said() -> None:
    """A flag nothing serves, a zero difference, an input that disagrees."""

    def law(t):
        return 1.0 / (1.0 + np.exp(-0.6 * (np.asarray(t) - 1.0)))

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        member = _known_member(root / "m", law, n_t=6)
        bare = _known_member(root / "bare", law, n_t=6, reference=False)
        code, said = _main(
            root / "a",
            [bare],
            "--no-budget",
            "--growth",
            "--front",
            "--decorr",
            "--decorr-k",
            "--reference",
            "--x0",
            "--moment-budget",
            "--history",
        )
        assert code == 0
        for flag, why in (
            ("growth", "no reference spectra"),
            ("front", "no reference spectra"),
            ("decorr", "no reference spectra"),
            ("decorr-k", "no reference spectra"),
            ("reference", "no reference spectra"),
            ("x0", "no k_x = 0 plane"),
            ("moment-budget", "--no-budget leaves"),
        ):
            (line,) = [
                x for x in said.splitlines() if x.startswith(f"--{flag}:")
            ]
            assert why in line, line
        assert "--history:" not in said
        for stem in ("twin_yspectra", "twin_yspectra_ref"):
            (bare / f"{stem}.json").unlink(missing_ok=True)
        _raises(
            lambda: _main(root / "a", [bare], "--no-budget"),
            "twin_ybudget stream alone",
        )
        code, said = _main(root / "b", [bare], "--growth", "--moment-budget")
        assert said.count("there is no twin_yspectra stream") == 2, said

        # twin.e0 = 0: every family runs on a difference that is zero.
        zero = _known_member(root / "zero", lambda t: 0.0 * np.asarray(t))
        code, said = _main(
            root / "c",
            [zero],
            "--growth",
            "--front",
            "--history",
            "--moment-budget",
            "--spacetime",
            "--decorr-k",
            "--frames",
            "--last",
            "5",
        )
        assert code == 0
        assert "spectra_e_x_track: no figure, nothing positive" in said
        assert "growth_global: no figure, the difference is zero" in said

        # Every unit is built on --re, and one ensemble on one Re.
        _raises(
            lambda: _main(root / "d", [member], "--re", "9999"),
            "ran at phys.re = 4200",
        )
        other = _known_member(root / "other", law, n_t=6, re=14000.0)
        _raises(
            lambda: tsm.open_series([member, other], "twin_yspectra"),
            "params.phys.re",
        )
        old = _known_member(root / "old", law, n_t=6, re=None)
        assert _main(root / "e", [old], "--series", "front_x")[0] == 0
        _raises(
            lambda: tsm.open_series([member], "twin_yspectra", stride=0),
            "count records, from 1",
        )
        # A reference stream of another grid is not this difference's.
        path = member / "twin_yspectra_ref.json"
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta | {"lz": 2.0 * LZ}))
        _raises(
            lambda: tsm.open_series([member], "twin_yspectra"),
            "disagrees with twin_yspectra.json on lz",
        )
    print("what cannot be drawn is said: OK")


def test_two_cadences() -> None:
    """Members meet wherever their cadences do, and nowhere else."""
    one = np.ones_like

    def pair(root: Path, a: dict, b: dict) -> list[Path]:
        return [
            _known_member(root / f"{i}", one, t0=100.0 + 50.0 * i, **kw)
            for i, kw in enumerate((a, b))
        ]

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for index, (n_a, n_b, shared) in enumerate(
            ((6, 4, 2), (7, 4, 2), (7, 5, 3), (12, 8, 4), (13, 9, 5))
        ):
            series = tsm.open_series(
                pair(
                    root / f"c{index}",
                    {"every": 20, "n_t": n_a},
                    {"every": 30, "n_t": n_b},
                ),
                "twin_yspectra",
            )
            assert np.allclose(series.t_rel, 0.6 * np.arange(shared))
            report = series.grid_report()
            assert f"{shared} of {n_a} sample times" in report, report
        # A member that samples every step has every sample of one that
        # samples every 130, whichever comes first.
        rare, dense = pair(
            root / "nested",
            {"every": 130, "n_t": 3},
            {"every": 1, "n_t": 300},  # its middle on no shared time
        )
        for members in ((rare, dense), (dense, rare)):
            series = tsm.open_series(list(members), "twin_yspectra")
            assert np.allclose(series.t_rel, 1.3 * np.arange(3))
        # The moment budget of two streams on two cadences is refused
        # before anything is drawn.
        apart = _known_member(root / "apart", one, n_t=9, every_b=40, n_b=5)
        _raises(
            lambda: _main(root / "figs", [apart], "--moment-budget"),
            "twin.it_ybudget equal to",
        )
        assert not (root / "figs").exists()
        # Two members short of different samples share neither.
        a, b = pair(root / "holes", {"n_t": 10}, {"n_t": 10})
        for directory, gone in ((a, 3), (b, 5)):
            for stem in ("twin_yspectra", "twin_yspectra_ref"):
                path = directory / f"{stem}.bin"
                meta = json.loads(path.with_suffix(".json").read_text())
                rec = np.fromfile(path, tsm._record_dtype(meta, stem))
                path.write_bytes(np.delete(rec, gone).tobytes())
        assert "8 of 9 sample times" in (
            tsm.open_series([a, b], "twin_yspectra").grid_report()
        )
        # A displaced member is refused with an --align-atol that the
        # reader then takes, whatever the cadence rounds to.
        for index, (dt, every, phase) in enumerate(
            (
                (1 / 30, 10, 5),
                (1 / 150, 10, 5),
                (0.7 / 30, 10, 5),
                (0.01, 20, 3),
                (0.01, 20, 10),
            )
        ):
            members = pair(
                root / f"off{index}",
                {"dt": dt, "every": every, "n_t": 12},
                {"dt": dt, "every": every, "n_t": 12, "phase": phase},
            )
            try:
                tsm.open_series(members, "twin_yspectra")
            except ValueError as exc:
                advice = float(str(exc).split("--align-atol ")[1].split()[0])
            else:
                raise AssertionError("displaced grids were accepted")
            series = tsm.open_series(
                members, "twin_yspectra", align_atol=advice
            )
            assert series.t_rel.size >= 11, series.t_rel.size
            # One sample to a frame, a tie between two included.
            rows = series.rows[1][1:]
            assert np.unique(rows).size == rows.size, rows
            assert abs(series.alignment_spread() - dt * phase) < 1e-9
    print("two cadences: OK")


def test_scale_clipping() -> None:
    """``--quantile`` and the box bound every scale, frozen or not."""
    rng = np.random.default_rng(3)
    noise = rng.standard_normal((40, 50))
    noise[0, :2] = 2000.0, -3000.0  # one cell of either sign
    for signed in (True, False):
        values = noise if signed else np.abs(noise)
        levels = tsm.contour_levels(
            values, 10, non_negative=not signed, quantile=0.99
        )
        assert levels.size <= 2 * 10 + 1, levels
        assert np.abs(levels).max() < 5.0, levels
        shaded, _ = tsm.band_colors(levels, "RdBu_r", non_negative=not signed)
        # Past the outermost bands their own colours hold, except below
        # a one-signed map's first level.
        assert shaded(5.0) == shaded(shaded.N - 1)
        under = shaded.get_under()
        assert under[3] == (1.0 if signed else 0.0)

    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))
    meta = _meta("twin_yspectra")
    rec = _records(meta, "twin_yspectra", 6, seed=4)
    for suffix in meta["suffixes"]:  # an amplitude growing by decades
        growth = 10.0 ** np.arange(-5.0, 1.0)
        field = rec[f"e_{suffix}"]
        field *= growth.reshape(-1, *([1] * (field.ndim - 1)))
    series = _series("twin_yspectra", [_member(meta, rec)])
    key = ("e_x", None)
    maps = [
        tsm.make_map(series, "e_x", frame, options=options)
        for frame in range(6)
    ]
    ylim = tsm.y_limits(series, options)
    xlim = (maps[0].lam[1] * 1.01, maps[0].lam[2] * 1.01)
    for box, keep in ((None, slice(None)), (xlim, slice(1, 4))):
        scales, _ = tsm.scan_panels(
            series, [key], options, ylim=ylim, xlim=box, quantile=0.9
        )
        caps = [np.quantile(m.drawn(ylim)[1][:, keep], 0.9) for m in maps]
        # Frozen on the widest of the frames' clipped ranges, whatever
        # frame is drawn; ramped, on those so far.
        assert np.isclose(scales[key].hi, max(caps))
        assert np.isclose(scales[key].data_range("series", 0)[1], max(caps))
        assert np.isclose(scales[key].data_range("ramped", 2)[1], caps[2])
    # The levels of one frame's own scale see the box alone.
    fig, ax = plt.subplots()
    with mock.patch.object(
        tsm, "contour_levels", wraps=tsm.contour_levels
    ) as levels:
        tsm.draw_map(ax, maps[0], units=options.units, xlim=xlim, ylim=ylim)
    assert np.array_equal(
        levels.call_args.args[0], maps[0].drawn(ylim)[1][:, 1:4]
    )
    plt.close(fig)
    # A front's colours are the box's times too.
    marginal = tsm.SeriesSpec("twin_yspectra", "e", "x", tsm.FRONT)
    fake = [
        replace(m, values=np.broadcast_to(np.arange(5.0), m.values.shape))
        for m in tsm.front_maps(series, "x", options)
    ]
    with (
        tempfile.TemporaryDirectory() as scratch,
        mock.patch.object(tsm, "front_maps", lambda *a: fake),
        mock.patch.object(tsm, "draw_front") as draw,
    ):
        style = tsm.PlotStyle(xlim=xlim, dpi=40)
        tsm.render_front(
            series,
            marginal,
            "front_x",
            Path(scratch),
            options=options,
            style=style,
            quiet=True,
        )
    assert draw.call_args.kwargs["data_range"] == (1.0, 3.0)
    assert tsm.front_symbol(0.5) == "t_{1/2}"
    assert "0.2" in tsm.front_symbol(0.2)
    (title,) = {
        m.title.split(" of ")[0]
        for m in tsm.front_maps(series, "x", options, 0.2)
    }
    assert "0.2" in title, title

    # A window wider than the axis is the mean of all of it, and one of
    # an even width is a centred one.
    row = np.array([[1.0, 2.0, 4.0, 9.0]])
    assert np.allclose(tsm._running_mean(row, 99), 4.0)
    assert np.allclose(tsm._running_mean(row, 2), [[1.5, 7.0 / 3.0, 5.0, 6.5]])
    print("scale clipping: OK")


def test_records_of_a_figure() -> None:
    """The k-sum check, an inferred sign, and what the files record."""
    options = tsm.MapOptions(tsm.Units(RE, RE_TAU))

    def law(t):
        return 1e-3 * np.exp(0.6 * np.asarray(t))

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        member = _known_member(root / "m", law, n_t=6)
        budget = tsm.open_series([member], "twin_ybudget")
        # Every stored density is checked, not the production alone.
        tsm.check_k_sum(budget)
        bad = np.array(budget.members[0].records)
        bad["T_self_z"] *= 1.01
        _raises(
            lambda: tsm.check_k_sum(
                _series("twin_ybudget", [_member(budget.meta, bad)])
            ),
            "marginals of T_self disagree",
        )
        # An inferred sign reaches the bands' colours, as a declared one
        # does: the production is positive throughout.
        spec = tsm.SeriesSpec("twin_ybudget", "", "", tsm.HISTORY)
        for declared in (True, False):
            with mock.patch.object(
                tsm, "band_colors", wraps=tsm.band_colors
            ) as colours:
                tsm.render_history(
                    budget,
                    spec,
                    "h",
                    root / "h",
                    options=options,
                    style=tsm.PlotStyle(dpi=40),
                    declared_signs=declared,
                    quiet=True,
                )
            families = {c.kwargs["non_negative"] for c in colours.mock_calls}
            assert families == {not declared}, families
        out = root / "out"
        _main(out, [member], "--decorr-k", "--spacetime", "--ylim", "20", "90")
        with np.load(out / "spacetime_decorr_k/spacetime_decorr_k.npz") as z:
            assert not z["volume_fac_applied"]
        with np.load(out / "spacetime_e/spacetime_e.npz") as z:
            assert z["volume_fac_applied"]
        for what in ("track", "moments"):
            path = out / f"spectra_e_x_track/spectra_e_x_{what}.npz"
            with np.load(path) as z:
                assert z["ylim"].tolist() == [20.0, 90.0]
                assert z["volume_fac_applied"]
        # A frame's name is the stream's, not the selection's.
        names = set()
        long = _known_member(root / "long", law, n_t=11)
        for last in ("3", "10"):
            _main(
                out / last,
                [long],
                "--frames",
                "--stride",
                "3",
                "--last",
                last,
                "--series",
                "budget_x",
            )
            names |= {p.name for p in (out / last / "budget_x").iterdir()}
        assert sorted(names) == [f"budget_x_{i:02d}.png" for i in (0, 3, 6, 9)]
    print("records of a figure: OK")


def _bands(ax) -> list:
    """The filled bands of an axes (``fill_between``)."""
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def _across(ax) -> list[float]:
    """The heights of an axes' horizontal lines (``axhline``), sorted."""
    return sorted(
        float(line.get_ydata()[0])
        for line in ax.get_lines()
        if line.get_linestyle() != "None"
        and len(line.get_ydata()) == 2
        and line.get_ydata()[0] == line.get_ydata()[1]
    )


def test_presented_units() -> None:
    r"""Time and rates in `$h$` and `$u_\tau$`, inner units beside."""
    units = tsm.Units(RE, RE_TAU)
    outer = tsm.Units(RE, RE_TAU, wall=False)
    t, rate = 12.5, 0.16
    for u in (units, outer):
        assert np.isclose(u.time(t), t * U_TAU)
        assert np.isclose(u.time_plus(t), RE_TAU * u.time(t))
        assert np.isclose(u.per_time(rate), rate / U_TAU)
        # A secondary axis is a factor of Re_tau either way: t+, and a
        # rate per t+ (gamma nu/u_tau^2 = gamma/(Re u_tau^2)).
        assert np.isclose(u.to_plus[0](u.time(t)), u.time_plus(t))
        assert np.isclose(
            u.rate_to_plus[0](u.per_time(rate)), rate / (RE * U_TAU**2)
        )
        assert u.t_label == r"$t\,u_\tau/h$"
    # An energy is E/u_tau^2 in both systems; a budget term B nu/u_tau^4
    # in wall units, B h/u_tau^3 = Re_tau B+ in outer ones.
    assert np.isclose(outer.energy(1.0), units.energy(1.0))
    assert np.isclose(units.energy(1.0), 1.0 / U_TAU**2)
    assert np.isclose(units.rate(1.0), 1.0 / (U_TAU**4 * RE))
    assert np.isclose(outer.rate(1.0), RE_TAU * units.rate(1.0))
    assert outer.norm_suffix("rate") == r"\,h/u_\tau^3"
    # The secondary length axis is the other system's.
    assert np.isclose(units.other_length[0](RE_TAU), 1.0)
    assert np.isclose(outer.other_length[0](1.0), RE_TAU)
    assert units.lambda_label("z", other=True) == r"$\lambda_{z}/h$"
    assert outer.lambda_label("z", other=True) == r"$\lambda_{z}^+$"
    assert (units.other_y_label, outer.other_y_label) == (
        r"$y/h$",
        r"$y^+$",
    )

    # Both headers state both times.
    clock = types.SimpleNamespace(t_rel=np.array([0.0, t]), n_members=2)
    frame = tsm._suptitle(clock, 1, units)
    assert rf"t\,u_\tau/h = {t * U_TAU:.4g}" in frame, frame
    assert rf"t^+ = {t * U_TAU * RE_TAU:.4g}" in frame, frame
    window = tsm._spacetime_suptitle(clock, units)
    assert window.startswith("$2$ member(s), "), window
    assert rf"= 0\ldots{t * U_TAU:.4g}" in window, window
    assert "U_" not in frame + window

    # --align-atol is read in h/u_tau, or in h/U_cl under
    # --input-code-units, and reaches the reader in code time.
    parser = tsm.build_parser()
    base = ["--members", "a", "--out", "o", "--re", str(RE)]
    base += ["--re-tau", str(RE_TAU)]
    code_atol = 0.4
    for argv in (
        ["--align-atol", str(code_atol * U_TAU)],
        ["--input-code-units", "--align-atol", str(code_atol)],
    ):
        args = parser.parse_args(base + argv)
        got = tsm.clock_tolerance(
            args.align_atol, units, code_units=args.input_code_units
        )
        assert np.isclose(got, code_atol), argv
    for argv in ([], ["--input-code-units"]):
        args = parser.parse_args(base + argv)
        got = tsm.clock_tolerance(
            args.align_atol, units, code_units=args.input_code_units
        )
        assert got == tsm._T_ATOL, argv
    print("presented units: OK")


def test_read_cap() -> None:
    """Under a read cap every read goes through the stand-in, unchanged."""
    meta = _meta("twin_yspectra")
    budget_meta = _meta("twin_ybudget")
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        members = []
        for index in range(2):
            start = 100.0 + 0.5 * index  # interleaved reference instants
            directory = root / f"m{index}"
            rec = _records(meta, "twin_yspectra", 5, t0=start, seed=30 + index)
            _write_member(
                directory, "twin_yspectra", meta, rec, parent_t=start
            )
            budget = _records(
                budget_meta, "twin_ybudget", 5, t0=start, seed=40 + index
            )
            _write_member(
                directory, "twin_ybudget", budget_meta, budget, parent_t=start
            )
            members.append(directory)

        def readings():
            spectra = tsm.open_series(members, "twin_yspectra")
            budget = tsm.open_series(members, "twin_ybudget")
            kinds = {
                type(records)
                for series in (spectra, budget)
                for member in series.members
                for records in (
                    member.records,
                    getattr(member.ref, "records", None),
                )
                if records is not None
            }
            values = [
                spectra.field("e_x"),
                spectra.field("r_z"),
                budget.field("prod_x"),
                tsm.k_summed(spectra, "e"),
                tsm.k_summed(budget, "prod"),
                spectra.reference_scale(),
                tsm.member_energies(spectra),
            ]
            return kinds, values

        kinds, plain = readings()
        assert kinds == {np.memmap}, kinds
        with streamio.capped(streamio.MAX_READ_CAP):
            kinds, capped = readings()
        assert kinds == {streamio.CappedRecords}, kinds
        for got, want in zip(capped, plain, strict=True):
            assert np.array_equal(got, want)

        argv = [
            "--members",
            *(str(m) for m in members),
            "--re",
            str(RE),
            "--re-tau",
            str(RE_TAU),
            "--stride",
            "1",
            "--usetex",
            "off",
            "--dpi",
            "50",
            "--no-frames",
            "--growth",
            "--front",
            "--moment-budget",
            "--spacetime",
            "--history",
            "--quiet",
        ]
        assert tsm.main([*argv, "--out", str(root / "plain")]) == 0
        real = np.memmap, np.fromfile

        def refuse(*args, **kwargs):
            raise AssertionError("a stream was read around the read cap")

        np.memmap = np.fromfile = refuse
        try:
            code = tsm.main(
                [
                    *argv,
                    "--out",
                    str(root / "capped"),
                    "--read-cap",
                    str(streamio.MAX_READ_CAP),
                ]
            )
        finally:
            np.memmap, np.fromfile = real
        assert code == 0
        assert streamio.throttle() is None, "the cap outlived main()"
        written = {
            label: sorted((root / label).rglob("*.npz"))
            for label in ("plain", "capped")
        }
        names = {
            label: [p.relative_to(root / label) for p in paths]
            for label, paths in written.items()
        }
        assert names["plain"] == names["capped"] and names["plain"]
        for a, b in zip(written["plain"], written["capped"], strict=True):
            with np.load(a) as za, np.load(b) as zb:
                assert za.files == zb.files, a.name
                for key in za.files:
                    x, y = za[key], zb[key]
                    nan = x.dtype.kind in "fc"
                    assert np.array_equal(x, y, equal_nan=nan), (a.name, key)
    print("the read cap changes nothing but the reads: OK")


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for case in tests:
        case()
        print(f"  PASS  {case.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
