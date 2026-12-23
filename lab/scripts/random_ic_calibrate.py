r"""Calibrate the random initial condition against a twin ensemble.

The random perturbation of :mod:`dnsjax.ic.random_field` has a shape
in `$(y, k)$` -- set by ``init.random_smoothness``,
``random_wall_smoothness`` and ``random_wall_confinement`` -- and a
turbulent difference field has one of its own, which it settles onto
within a few advective time units (a fraction of `$h/u_\tau$`)
whatever it started from.  The gap
between the two is a transient that every twin run pays before its
growth rate means anything.  This script measures the gap, so a
default can be *calibrated* rather than assumed.

**What it computes.**  The initial condition is built by the shipped
generator (:func:`dnsjax.ic.random_field.generate_random_state`) and
marginalized by the shipped stream function
(:func:`dnsjax_lab.twin.diagnostics.twin_yspectra`, evaluated against a
zero reference so the difference field *is* the perturbation) -- so
the map compared here and the `$t = 0$` record of a real
``twin_yspectra.bin`` are the same object, by construction rather
than by agreement.  The target is the ensemble- and time-averaged
shape of one or more recorded members over a window of their
exponential-growth phase.  The two are compared by
:func:`dnsjax_lab.analysis.twin.yspectra.shape_alignment`, the
`$y$`-weighted Bhattacharyya overlap `$A \in [0, 1]$`, with the
`$(0, 0)$` mode taken off both: it is the wall-parallel mean, not
part of the shape.

**What `$A$` buys, in time.**  Measured against the same target,
`$1 - A(t)$` of a recorded member decays exponentially at a rate
`$\mu$` that is a property of the flow, not of the initial condition.
So no calibration removes the alignment transient; it only starts it
further along, by

.. math::
    \Delta t = \frac{1}{\mu}\,
        \ln\frac{1 - A_{\text{old}}}{1 - A_{\text{new}}} .

The script fits `$\mu$` from the ensemble it was given and reports
`$\Delta t$` against the recorded members' own `$A(0)$`, so the answer
is a time rather than an abstract overlap.  It is printed as
``shape lead`` and not ``head start`` on purpose: it is how much sooner
this field would *look* settled, not how much sooner it grows (below:
"A(0) is a shape score, not a growth predictor").

**Units.**  Every time and rate is reported in outer units, `$h$` and
`$u_\tau$` -- `$\Delta t$` and `$1/\mu$` as `$t\,u_\tau/h$`,
`$\mu$` per `$h/u_\tau$` -- with wall units, `$t^+$` and
`$u_\tau^2/\nu$`, beside them.  `$u_\tau = Re_\tau/Re$` in the
code's velocity unit, from ``calib.re_tau``: the reference flow's
time-averaged friction Reynolds number, which a target requires and
nothing here measures.  ``calib.window`` is read in
`$t\,u_\tau/h$` too, or in the code's own time unit under
``calib.input_code_units``; unset, it is `$0.6 \ldots 1.2$`
`$h/u_\tau$` (14 to 28 code units in plane Poiseuille flow at
`$Re = 4200$`, `$Re_\tau = 179$`).

**Reading the output.**  A bare run reports one configuration --
whatever the surface resolved, which with no overrides is the
``init.random_*`` default.  That is the laminar-start value, not the
twin partner's: ``twin.smoothness`` defaults far lower
(:class:`dnsjax_lab.twin.driver.TwinParams`), so score a twin seed by
passing its value as ``--init.random_smoothness``.
``--calib.sweep_smoothness`` and its two siblings take comma-separated
lists and report their outer product, one line each, rebuilding the
field per entry (a per-mode host loop: seconds at a production
resolution, so a dozen entries take minutes).  The seed is
``init.random_seed`` as usual (unset: drawn, and printed with its
source), and `$A$` is nearly seed-independent -- it averages over every
resolved mode, and moves by under 0.005 across seeds at a production
box -- so a sweep needs one seed, not an ensemble.

**A(0) is a shape score, not a growth predictor.**  At the
Hamilton-Kim-Waleffe minimal plane-Couette box (`$Re = 400$`) the score
peaks at ``random_smoothness`` `$\approx 0.15$` and calls it worth
thirteen code time units, yet the difference energy grows less there
than at the default 0.4, and at `$s = 0.04$` decays outright for the
first five units (two seeds, both; the decades measured and the reason:
:mod:`dnsjax.ic.random_field`, Design notes "Shape is not growth").
Read `$A(0)$` as "how much of this field is in the wrong part of
`$(y, k)$`", and confirm any change of ``random_smoothness`` with a
growth run before adopting it.  ``random_wall_confinement``, whose
optimum this tool also reports, is the default on the strength of being
*neutral* in that same growth measurement (the same Design notes, "The
scale-dependent window, measured").

**Scope.**  Cartesian wall-bounded flows, like ``dnsjax-twin`` itself:
the target has to come from a recorded twin stream, and those exist
only there.  The measure itself
(:func:`~dnsjax_lab.analysis.twin.yspectra.shape_alignment`) is
geometry-general and lives with the readers.

Usage::

    python lab/scripts/random_ic_calibrate.py \
        --phys.system plane-poiseuille --phys.re 4200 \
        --geo.lx 12.566370614 --geo.lz 6.283185307 \
        --res.nx 192 --res.ny 215 --res.nz 160 \
        --init.random_seed 1 --init.random_mean_flow True \
        --calib.target ensemble/ --calib.re_tau 178.6 \
        --calib.window "0.6,1.2" \
        --calib.sweep_smoothness "0.4,0.06,0.04,0.03" \
        --calib.sweep_wall_confinement "0,0.11,0.14,0.20"

``--calib.target`` is either one member directory or a tree of them
(``--calib.members`` is the glob, default ``*``: every subdirectory
that holds a ``twin_yspectra`` stream, ``build-twin``'s ``m0000`` and
the like).  Flow, box, resolution and grid must match the recorded
stream's -- a mismatch is refused rather than interpolated, because the
two maps would not be on the same axes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from dnsjax.extensions import ParamExtension, register_extension
from dnsjax.flows.registry import cartesian_systems

_PROG = "python lab/scripts/random_ic_calibrate.py"

#: Records whose alignment feeds the ``mu`` fit, on the **rise** only:
#: below the first the shape is still in its initial burst, and above
#: the second it has arrived.  The prefix matters -- ``A(t)`` climbs to
#: ~1 across the target window and then drifts back down as the field
#: saturates, so a band alone would fit both slopes at once and return
#: about zero.
_FIT_RANGE = (0.5, 0.98)


class CalibParams(BaseModel):
    r"""Calibration-run knobs (``[calib]``), this script only.

    Everything else -- the flow, the box, the resolution, the grid and
    the three ``init.random_*`` shape knobs -- comes from the ordinary
    per-flow surface (:func:`dnsjax.bootstrap.resolve_parameters`), so
    a calibration is configured exactly like the run it is calibrating.
    """

    model_config = ConfigDict(extra="forbid")

    target: Path | None = Field(
        default=None,
        description=(
            "Recorded twin member directory, or a tree of them, whose "
            "twin_yspectra stream provides the target shape."
        ),
    )
    members: str = Field(
        default="*",
        description=(
            "Glob selecting member directories under a target tree "
            "(those without a twin_yspectra stream are skipped)."
        ),
    )
    window: str | None = Field(
        default=None,
        description=(
            "Time window of the target, as 'lo,hi' since each member's "
            "perturbation, in t u_tau/h (in the code's time unit under "
            "calib.input_code_units); unset, 0.6,1.2 in t u_tau/h."
        ),
    )
    re_tau: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "The reference flow's time-averaged friction Reynolds number, "
            "supplied (never measured here); required with calib.target. "
            "u_tau = re_tau/phys.re sets the outer units h/u_tau every "
            "time is read and reported in."
        ),
    )
    input_code_units: bool = Field(
        default=False,
        description=(
            "Read calib.window in the code's time unit instead of h/u_tau."
        ),
    )
    marginal: Literal["x", "z"] = Field(
        default="x",
        description=(
            "Which stored marginal to compare: 'x' is resolved in k_z "
            "(summed over k_x), 'z' resolved in k_x."
        ),
    )
    sweep_smoothness: str | None = Field(
        default=None,
        description=(
            "Comma-separated init.random_smoothness values to report "
            "instead of the resolved one."
        ),
    )
    sweep_wall_smoothness: str | None = Field(
        default=None,
        description=("Comma-separated init.random_wall_smoothness values."),
    )
    sweep_wall_confinement: str | None = Field(
        default=None,
        description=(
            "Comma-separated init.random_wall_confinement values; "
            "zero is the unnarrowed wall window."
        ),
    )


def _validate_calib(values: CalibParams, params) -> None:
    if values.target is None:
        return
    if params.phys.system not in cartesian_systems:
        raise ValueError(
            "calib.target: the calibration compares against a "
            "dnsjax-twin stream, so it supports the Cartesian "
            f"wall-bounded flows only (system {params.phys.system!r})."
        )
    if values.window is not None:
        _parse_window(values.window)
    for name in (
        "sweep_smoothness",
        "sweep_wall_smoothness",
        "sweep_wall_confinement",
    ):
        raw = getattr(values, name)
        if raw is not None:
            _parse_floats(raw, f"calib.{name}")


CALIB_EXTENSION = register_extension(
    ParamExtension(
        name="calib",
        model=CalibParams,
        relevant=lambda system: system in cartesian_systems,
        summary="Random-IC calibration target (this script's knobs).",
        validate=_validate_calib,
        # A measurement run, not trajectory state.
        record_in_metadata=False,
    )
)

#: Live ``[calib]`` values (resolved by ``resolve_parameters``).
calib_params: CalibParams = CALIB_EXTENSION.values


# ── Argument parsing ─────────────────────────────────────────────


def _parse_window(raw: str) -> tuple[float, float]:
    """``"lo,hi"`` as a pair, refusing anything else."""
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"calib.window {raw!r}: expected 'lo,hi'")
    try:
        lo, hi = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError(f"calib.window {raw!r}: {exc}") from exc
    if not hi > lo:
        raise ValueError(f"calib.window {raw!r}: needs hi > lo")
    return lo, hi


#: ``calib.window`` when unset, in `$t\,u_\tau/h$`: the exponential
#: phase of plane Poiseuille flow at `$Re_\tau = 179$` and `$512$`.
_DEFAULT_WINDOW: tuple[float, float] = (0.6, 1.2)


def window_on_clock(
    raw: str | None, u_tau: float, *, code_units: bool = False
) -> tuple[float, float]:
    r"""``calib.window`` on the streams' clock, in code time.

    *raw* is ``"lo,hi"`` in `$t\,u_\tau/h$`, or in code time under
    *code_units*; unset, it is :data:`_DEFAULT_WINDOW`, in
    `$t\,u_\tau/h$` whatever *code_units* says.  *u_tau* is in the
    code's velocity unit.
    """
    if raw is None:
        lo, hi = _DEFAULT_WINDOW
    else:
        lo, hi = _parse_window(raw)
        if code_units:
            return lo, hi
    return lo / u_tau, hi / u_tau


def _parse_floats(raw: str, label: str) -> list[float]:
    """A comma-separated sweep list."""
    out: list[float] = []
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError as exc:
            raise ValueError(f"{label}: {tok!r} is not a number") from exc
    if not out:
        raise ValueError(f"{label}: empty list")
    return out


# ── The target ───────────────────────────────────────────────────


def member_dirs(target: Path, glob: str) -> list[Path]:
    """The member directories *target* names.

    *target* itself if it holds a stream, else its *glob* children that
    do.
    """
    if (target / "twin_yspectra.json").is_file():
        return [target]
    found = sorted(
        d for d in target.glob(glob) if (d / "twin_yspectra.json").is_file()
    )
    if not found:
        raise SystemExit(
            f"{_PROG}: error: no twin_yspectra stream under {target} "
            f"(glob {glob!r})"
        )
    return found


def _member_shapes(
    directory: Path, marginal: str
) -> tuple[dict, np.ndarray, np.ndarray]:
    r"""``(meta, t_rel, shapes)`` for one member.

    *shapes* is ``(n_t, n_y, n_k)``, component-summed, the `$(0, 0)$`
    mode removed, each record normalized to unit total -- the shape
    alone.  Read through a memory map, which touches only the two fields
    used of every record (the target window and the `$\mu$` fit read
    them all), where the eager reader would load every field: a gigabyte
    per member (:func:`dnsjax_lab.analysis.twin.yspectra.record_dtype`
    exists for exactly this).
    """
    from dnsjax_lab.analysis.twin.series import kept_rows
    from dnsjax_lab.analysis.twin.spectra import read_sidecar
    from dnsjax_lab.analysis.twin.yspectra import (
        FLOORS,
        mean_free_spectrum,
        mean_mode_name,
        mean_mode_profile,
        record_dtype,
    )

    meta = read_sidecar(
        directory / "twin_yspectra.json", FLOORS["twin_yspectra"]
    )
    dtype = record_dtype(meta, "twin_yspectra")
    records = np.memmap(directory / "twin_yspectra.bin", dtype=dtype, mode="r")
    weights = np.asarray(meta["y_weights"], dtype=np.float64)
    name00 = mean_mode_name(meta, "e")

    parent_t = None
    sidecar = directory / "twin.json"
    if sidecar.is_file():
        parent_t = json.loads(sidecar.read_text()).get("parent_t")
    times = np.asarray(records["t"], dtype=np.float64)
    rows = kept_rows(times, str(directory / "twin_yspectra.bin"))
    times = times[rows]
    if parent_t is None:
        parent_t = float(times[0])
    t_rel = times - float(parent_t)

    out = np.empty((rows.size, int(meta["ny"]), _n_k(meta, marginal)))
    for i, row in enumerate(rows):
        field = records[f"e_{marginal}"][row].astype(np.float64).sum(0)
        mean = mean_mode_profile(
            records[name00][row].astype(np.float64), name00
        ).sum(0)
        field = mean_free_spectrum(field, mean)
        out[i] = field / float(np.einsum("j,jk->", weights, field))
    del records
    return meta, t_rel, out


def _n_k(meta: dict, marginal: str) -> int:
    return int(meta["n_kz"] if marginal == "x" else meta["n_kx"])


def build_target(
    members: list[Path], marginal: str, window: tuple[float, float]
) -> tuple[dict, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    r"""The averaged target shape, plus each member's own series.

    Returns ``(meta, target, series)``: *target* is the mean of every
    record whose time since the perturbation lies in *window*, over
    every member, renormalized; *series* pairs each member's `$t$`
    with its per-record shapes, for the `$\mu$` fit.
    """
    meta0 = None
    total = None
    count = 0
    series: list[tuple[np.ndarray, np.ndarray]] = []
    for directory in members:
        meta, t_rel, shapes = _member_shapes(directory, marginal)
        if meta0 is None:
            meta0, total = meta, np.zeros_like(shapes[0])
        elif (meta["ny"], _n_k(meta, marginal)) != (
            meta0["ny"],
            _n_k(meta0, marginal),
        ):
            raise SystemExit(
                f"{_PROG}: error: {directory} stores "
                f"({meta['ny']}, {_n_k(meta, marginal)}) where the "
                "first member stores "
                f"({meta0['ny']}, {_n_k(meta0, marginal)}); an "
                "ensemble must share its axes."
            )
        picked = (t_rel >= window[0]) & (t_rel <= window[1])
        total += shapes[picked].sum(axis=0)
        count += int(picked.sum())
        series.append((t_rel, shapes))
    if count == 0:
        raise SystemExit(
            f"{_PROG}: error: no records in the window {window} (code "
            "time); the members cover "
            f"[{series[0][0][0]:.3g}, {series[0][0][-1]:.3g}]"
        )
    weights = np.asarray(meta0["y_weights"], dtype=np.float64)
    target = total / float(np.einsum("j,jk->", weights, total))
    return meta0, target, series


def fit_mu(
    series: list[tuple[np.ndarray, np.ndarray]],
    target: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    r"""``(mu, A0, t, A)`` of the recorded members.

    `$A(t)$` is the ensemble mean overlap with *target* and `$\mu$`
    the decay rate of `$1 - A$` over :data:`_FIT_RANGE`, least squares
    in `$\ln(1 - A)$`.  `$A_0$` is the members' own starting overlap,
    i.e. what the initial condition they were run with was worth.
    """
    from dnsjax_lab.analysis.twin.yspectra import shape_alignment

    grid = series[0][0]
    for times, _ in series[1:]:
        if times.shape != grid.shape or not np.allclose(times, grid):
            raise SystemExit(
                f"{_PROG}: error: the members' samples lie at different "
                "times after the "
                "perturbation; run them with one horizon and one "
                "spectra cadence"
            )
    stack = np.array(
        [
            [shape_alignment(s, target, weights) for s in shapes]
            for _, shapes in series
        ]
    )
    align = stack.mean(axis=0)
    arrived = np.flatnonzero(align > _FIT_RANGE[1])
    end = int(arrived[0]) if arrived.size else align.size
    band = np.zeros(align.shape, dtype=bool)
    band[:end] = align[:end] >= _FIT_RANGE[0]
    if band.sum() < 3:
        return float("nan"), float(align[0]), grid, align
    slope = np.polyfit(grid[band], np.log1p(-align[band]), 1)[0]
    return -float(slope), float(align[0]), grid, align


# ── The candidate initial condition ──────────────────────────────


def ic_shape(marginal: str) -> tuple[np.ndarray, np.ndarray]:
    r"""``(y_weights, shape)`` of the perturbation the ``init`` knobs build.

    Marginalized by :func:`dnsjax_lab.twin.diagnostics.twin_yspectra`
    against a zero reference (module docstring, "What it computes").
    """
    import jax.numpy as jnp
    from dnsjax_lab.twin.diagnostics import flow, twin_yspectra

    from dnsjax.ic.random_field import generate_random_state
    from dnsjax.parameters import params

    delta = generate_random_state(
        params.init.random_amplitude,
        params.init.random_smoothness,
        params.init.random_wall_smoothness,
        params.init.random_wall_confinement,
        params.init.random_seed,
        params.init.random_mean_flow,
    )
    spectra = twin_yspectra(jnp.zeros_like(delta), delta, ref=False, x0=False)
    field = np.asarray(spectra[f"e_{marginal}"], dtype=np.float64).sum(0)
    mean = np.asarray(spectra["e_xz00"], dtype=np.float64).sum(0)
    field = field.copy()
    field[:, 0] -= mean
    weights = np.asarray(flow.y_weights, dtype=np.float64)
    return weights, field / float(np.einsum("j,jk->", weights, field))


# ── CLI ──────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    from dnsjax_lab.analysis.twin.yspectra import shape_alignment

    from dnsjax.bootstrap import (
        configure_jax_platform,
        resolve_parameters,
        resolve_run_seeds,
    )
    from dnsjax.parameters import params, update_parameters

    setup = resolve_parameters(argv, extensions=(CALIB_EXTENSION,), prog=_PROG)
    if calib_params.target is None:
        raise SystemExit(f"{_PROG}: error: --calib.target is required")
    if calib_params.re_tau is None:
        raise SystemExit(
            f"{_PROG}: error: --calib.re_tau is required: the reference "
            "flow's time-averaged friction Reynolds number, which sets "
            "the units h/u_tau (it is never measured here)"
        )
    if params.dist.np0 * params.dist.np1 != 1:
        raise SystemExit(f"{_PROG}: error: single-device (np0*np1 = 1)")

    re_tau = calib_params.re_tau
    u_tau = re_tau / params.phys.re
    window = window_on_clock(
        calib_params.window, u_tau, code_units=calib_params.input_code_units
    )
    marginal = calib_params.marginal
    members = member_dirs(calib_params.target, calib_params.members)
    print(
        f"Target: {len(members)} member(s), t u_tau/h in "
        f"({window[0] * u_tau:.4g}, {window[1] * u_tau:.4g}), t+ in "
        f"({window[0] * u_tau * re_tau:.4g}, "
        f"{window[1] * u_tau * re_tau:.4g}); Re_tau = {re_tau:g}",
        flush=True,
    )
    meta, target, series = build_target(members, marginal, window)
    weights = np.asarray(meta["y_weights"], dtype=np.float64)
    mu, a_recorded, _, align = fit_mu(series, target, weights)
    # mu per h/u_tau, and per t+ beside it; 1/mu the other way round.
    mu_outer = mu / u_tau
    print(
        f"Recorded members: A(0) = {a_recorded:.4f}, "
        f"mu = {mu_outer:.4g} u_tau/h ({mu_outer / re_tau:.4g} "
        f"u_tau^2/nu), 1/mu = {1.0 / mu_outer:.4g} h/u_tau "
        f"({re_tau / mu_outer:.4g} t+)",
        flush=True,
    )

    configure_jax_platform(params.dist.platform, double_precision=True)
    # An unset ``init.random_seed`` means "draw one", as for the solver:
    # resolved (and printed with its source) before any IC is built.
    for note in resolve_run_seeds(setup):
        print(note, flush=True)
    from dnsjax_lab.twin.diagnostics import flow  # noqa: F401  (builds it)

    from dnsjax.parameters import derived_params

    y_run = np.asarray(derived_params.wall_normal_grid, dtype=np.float64)
    y_rec = np.asarray(meta["y"], dtype=np.float64)
    mismatch = [
        name
        for name, same in (
            ("system", meta["system"] == params.phys.system),
            (
                "resolution",
                (int(meta["ny"]), _n_k(meta, marginal))
                == (
                    params.res.ny,
                    params.res.nz // 2
                    if marginal == "x"
                    else params.res.nx // 2,
                ),
            ),
            ("lx", np.isclose(float(meta["lx"]), params.geo.lx)),
            ("lz", np.isclose(float(meta["lz"]), params.geo.lz)),
            (
                "wall-normal grid",
                y_run.shape == y_rec.shape
                and np.allclose(y_run, y_rec, rtol=0, atol=1e-6),
            ),
        )
        if not same
    ]
    if mismatch:
        raise SystemExit(
            f"{_PROG}: error: this run's {', '.join(mismatch)} does not "
            "match the recorded stream's; the two maps would not share "
            "axes."
        )

    sweeps = {
        "random_smoothness": _parse_floats(
            calib_params.sweep_smoothness, "calib.sweep_smoothness"
        )
        if calib_params.sweep_smoothness
        else [params.init.random_smoothness],
        "random_wall_smoothness": _parse_floats(
            calib_params.sweep_wall_smoothness,
            "calib.sweep_wall_smoothness",
        )
        if calib_params.sweep_wall_smoothness
        else [params.init.random_wall_smoothness],
        "random_wall_confinement": _parse_floats(
            calib_params.sweep_wall_confinement,
            "calib.sweep_wall_confinement",
        )
        if calib_params.sweep_wall_confinement
        else [params.init.random_wall_confinement],
    }
    print(
        f"\n{'smoothness':>12} {'wall_smooth':>12} {'wall_conf':>13}"
        f" {'A(0)':>8} {'shape lead':>15} {'':>10}",
        flush=True,
    )
    for s_h in sweeps["random_smoothness"]:
        for s_w in sweeps["random_wall_smoothness"]:
            for conf in sweeps["random_wall_confinement"]:
                # Through ``update_parameters``: a direct assignment to
                # a materialized field is overwritten on the next pass
                # (its docstring).
                params.init.random_smoothness = s_h
                params.init.random_wall_smoothness = s_w
                params.init.random_wall_confinement = conf
                update_parameters(params)
                _, shape = ic_shape(marginal)
                a_new = shape_alignment(shape, target, weights)
                # The shape lead in t u_tau/h, and in t+ beside it.
                gain = (
                    np.log((1.0 - a_recorded) / (1.0 - a_new)) / mu_outer
                    if np.isfinite(mu) and a_new < 1.0
                    else float("nan")
                )
                print(
                    f"{s_h:12.4g} {s_w:12.4g} {conf:13.4g}"
                    f" {a_new:8.4f} {gain:+7.3f} h/u_tau"
                    f" {gain * re_tau:+7.1f} t+",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
