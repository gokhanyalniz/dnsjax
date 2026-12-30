#!/usr/bin/env python3
"""Entry point for the dnsjax DNS solver.

Import order
------------
The :mod:`dnsjax.bootstrap` order holds here (the parameters final and
JAX configured before ``sharding`` or a geometry module builds its
import-time singleton, ``sharding`` or ``fourier``): all setup runs in
:func:`main`, and ``import jax`` and every flow-module import wait
until the CLI / TOML configuration is applied.

Execution phases
----------------
1. **Initialization** (:func:`main`, via :mod:`dnsjax.bootstrap`):
   parse CLI arguments (``--help`` exits here, side-effect
   free), apply the configuration layers, configure the
   distributed JAX runtime, print the final parameter set.
   :func:`main` is both the ``dnsjax`` console-script target
   and the ``python -m dnsjax`` guard target.

2. **Main loop** (:func:`run`):
   initialize velocity (the start modes and their precedence: the
   :class:`~dnsjax.parameters.Initiation` docstring), then iterate:

   - One step: the flow module's fused predictor + corrector
     (``predict_and_fully_correct``, iterative CN) or, under
     ``step.scheme = "cnab2"``, one CN/AB2 step (``step_cnab2``,
     after an iterative-CN first step); for triply-periodic flows
     the post-step divergence correction + mean-mode zeroing is
     fused into the step itself (``finalize_fn`` in
     :mod:`dnsjax.timestep`)
   - Periodic diagnostic output (the flow module's ``get_stats``)

   When the loop ends, how a non-finite value aborts it, when the
   streams are flushed and what the closing lines report:
   :mod:`dnsjax.run_control`, whose
   :class:`~dnsjax.run_control.RunControl` this loop shares with a
   plugin's.

Diagnostic streams
------------------
Each stream is a buffered text file (:mod:`dnsjax.dat_stream`).
``stats.dat`` takes one row of ``get_stats`` every ``it_stats`` steps.
The flush points and the guard against non-finite values:
:mod:`dnsjax.run_control`.  The CFL that the adaptive controller reads
is guarded here.

Under ``phys.driving = "constant_bulk_velocity"`` or
``phys.block_mean_spanwise_velocity``, the last ``stats.dat`` columns
hold the applied mean-mode driving: a *step* quantity, the converged
body force the corrector applied, threaded out of the implicit solve
because the accepted state cannot recover it (its bulk is zero by
construction).  The row at time ``t`` carries the value applied by
the step that *produced* that state; the ``t = t0`` row has no such
step and carries the flow's wall-shear inference of the same quantity
instead (its ``get_driving``), the one inferred entry in the column.

``profile.dat`` takes the mean streamwise velocity profile every
``it_profile`` steps, at the points of the loop where ``stats.dat``
takes its row (:mod:`dnsjax.mean_profile`).

``steps.dat`` records the CFL diagnostic every ``it_steps``
steps with the same buffering and file format.  Each row is
measured from the pre-step state `$u^n$` inside the step's
first nonlinear-term evaluation
(:func:`predict_and_fully_correct_measured`; no extra Fourier
transforms, see :mod:`dnsjax.measurements`), so its timestamp
is the time *before* that step.  Column names come from the
measurement dict keys of a warm-up call, which also compiles
the measured program outside the benchmark window (its
outputs are discarded).  Unlike stats, no extra row is
recorded after the final step.  The ``dt`` column always
records the step's live time step.

With ``step.adaptive`` the measured stepper additionally runs
every ``step.cfl_cadence`` steps and the loop host-syncs
``meas["CFL"]`` there: an accepted
:func:`dnsjax.adaptive.propose_dt` proposal switches the live
``dt`` -- the flow module's ``set_dt`` rebuilds the
``dt``-dependent operator/IMM pytree leaves on device (no
stepper recompilation), ``params.step.dt`` is mutated (time
accounting, snapshot embedding, and resume all read it), one
``[adaptive] ...`` line is printed, and the next CN/AB2 step
runs with the ratio-weighted AB2 history
(``reset_ab2_kappa`` after exactly one step).  Semantics and
knobs: the ``TimeStepping`` docstring.

``corrector.dat`` records the corrector diagnostic every
``it_corrector`` steps (same buffering and file format): the
corrector iteration count ``c`` and the final corrector error
``error``, both already returned by every step, timestamped at
the pre-step time.  ``outs.it_error_check`` must not exceed
``it_corrector`` (:func:`dnsjax.parameters.validate_parameters`).

A configured extension section can add a stream, or a modification
of the state, of its own (``ParamExtension.runtime``; where in the
loop each of its hooks runs, and how its records are flushed and
checked: the :class:`dnsjax.extensions.RunHooks` docstring).

Snapshots and resume
--------------------
Snapshots are named ``state{isnap}.tar`` (``isnap`` zero-padded to
``outs.snapshot_pad_width``), where ``isnap`` is a per-run counter
(start ``init.isnap0``) bumped on every write by
:func:`_save_numbered_snapshot`.  By default the IC is saved as
``state00000.tar`` for any non-continuation start and the final state
is saved on termination (both independent of ``outs.it_snapshot``,
deduped against a periodic write at the same ``it``); the periodic save
runs at the **top** of the loop so it shares the ``it_stats``
computation.  Each snapshot embeds the state's ``get_stats`` as
``_dnsjax_stats.json`` (``outs.snapshot_embed_stats``).

A resume from ``init.snapshot`` (the format: :mod:`dnsjax.snapshot`)
takes the snapshot's embedded parameters as a layer
(:func:`dnsjax.bootstrap.resolve_parameters`; what it never inherits:
:func:`dnsjax.parameters.read_snapshot_params`).  The
:class:`~dnsjax.parameters.Initiation` docstring says when it continues
the trajectory (``t`` / ``it`` / ``isnap`` inherited) or starts a NEW
one, and when a recorded section nothing installed here registers
refuses it; the banner names a section resumed past under
``init.force_resume``.  What the solver carries from step to step
beyond the state (the pipe's two extra fields, ``cnab2``'s previous
nonlinear term) comes from the snapshot too, and one line says whether
it did (:mod:`dnsjax.snapshot`, "Solver-carried fields").  When the
current wall-normal grid differs from the snapshot's,
:func:`dnsjax.snapshot.regrid_if_needed` interpolates the state at load
time (the interpolation methods: :mod:`dnsjax.fd`).

Run status
----------
:func:`main` runs everything after the JAX setup inside a
:class:`dnsjax.run_status.RunStatus`, whose module docstring holds the
status files, the exit codes, a stop request's closing path, the MPI
rules, the stall watch ("A stalled run") and what no file can record.
A corrector that failed to converge exits 4 after the final snapshot,
which is the post-mortem state.

Benchmarking
------------
The first time step is excluded from wall-clock statistics
because it includes JAX's JIT compilation overhead.

Design notes
------------
Measurements and rejected alternatives: ``docs/design/runs-and-snapshots.md``.
"""

import math
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter_ns

from .adaptive import propose_dt
from .bootstrap import (
    configure_jax_runtime,
    print_banner,
    resolve_parameters,
    resolve_run_seeds,
)
from .dat_stream import DatStream, PositiveColumns, stats_row
from .extensions import (
    build_run_hooks,
    runtime_extensions,
)
from .flows.registry import (
    annular_systems,
    cylindrical_systems,
    stored_value,
    walled_systems,
)
from .parameters import (
    params,
    random_ic_selected,
    trajectory_defining_changes,
)
from .run_status import (
    Outcome,
    RunStatus,
    install_stop_signal,
)


def run(wall_time_start: int, status: RunStatus) -> Outcome:
    """Run the time-stepping loop after parameters and JAX are initialized.

    *wall_time_start* is the ``perf_counter_ns`` timestamp taken at
    process start (:func:`main`) -- the reference for the
    ``stop.max_wall_time`` budget and the shutdown diagnostics.
    *status* is the run directory's status file (entered by
    :func:`main`): the loop polls it for a stop request and reports
    each snapshot and abort reason to it.  Returns how the loop ended
    (:func:`dnsjax.run_status.loop_outcome`); an abort exits instead.
    """
    import importlib

    import jax
    from jax import numpy as jnp

    from .flows.registry import spec_for
    from .run_control import RunControl
    from .sharding import sharding

    # --- Flow dispatch -------------------------------------------------------
    # Registry-driven: the flow spec names its runtime module
    # (``FlowSpec.flow_module``), so registering a spec is the whole
    # dispatch, with no per-system branch here.

    _spec = spec_for(params.phys.system)
    if _spec.flow_module is None:
        sharding.print(
            f"System '{params.phys.system}' is not yet implemented."
        )
        sharding.exit(code=1)
    _flow_mod = importlib.import_module(_spec.flow_module)
    get_perturbation_energy = _flow_mod.get_perturbation_energy
    get_stats = _flow_mod.get_stats
    # Optional: the applied mean-mode driving's column names and its
    # ``t = t0`` row (``FlowSpec``).
    get_driving = getattr(_flow_mod, "get_driving", None)
    init_state = _flow_mod.init_state
    predict_and_fully_correct = _flow_mod.predict_and_fully_correct
    predict_and_fully_correct_measured = (
        _flow_mod.predict_and_fully_correct_measured
    )
    step_cnab2 = _flow_mod.step_cnab2
    step_cnab2_measured = _flow_mod.step_cnab2_measured
    set_dt = _flow_mod.set_dt
    reset_ab2_kappa = _flow_mod.reset_ab2_kappa

    # --- Component-basis boundary --------------------------------------------
    # The cylindrical/annular solver basis meets the physical components
    # here (the boundary: ``_base.to_pm_basis``; the exported pair and
    # the identity fallback: ``FlowSpec``).  A given state crosses it at
    # most once and never crosses back: the physical form is a *view*
    # built for the consumers and dropped, so nothing is re-encoded.
    def _identity_basis(state):
        return state

    # The fallback cannot tell a flow with no solver basis from one that
    # forgot to re-export the pair, whose physical state would step with
    # no error, only wrong answers.  Every flow on the cylindrical and
    # annular geometries carries one (the geometry lists span them), so
    # require it there and let the fallback serve the rest.
    _needs_basis = params.phys.system in (
        *cylindrical_systems,
        *annular_systems,
    )
    if _needs_basis:
        missing = [
            name
            for name in ("to_solver_basis", "from_solver_basis")
            if not hasattr(_flow_mod, name)
        ]
        if missing:
            raise RuntimeError(
                f"{_spec.flow_module} does not export "
                f"{' / '.join(missing)}; a cylindrical or annular "
                "flow must re-export the pair (see the "
                "existing flow modules) or its state would enter the "
                "stepper in the wrong basis."
            )
    to_solver_basis = getattr(_flow_mod, "to_solver_basis", _identity_basis)
    from_solver_basis = getattr(
        _flow_mod, "from_solver_basis", _identity_basis
    )

    # The ``E'`` read crosses the boundary in two dispatches, the map
    # already jitted by the geometry, never re-jitted here; the identity
    # stays bare (Design notes: "Crossing the basis boundary in the
    # loop").
    if from_solver_basis is not _identity_basis:

        def _perturbation_energy_solver(s):
            return get_perturbation_energy(from_solver_basis(s))
    else:
        _perturbation_energy_solver = get_perturbation_energy

    # --- Initial condition ---------------------------------------------------
    from .snapshot_meta import is_snapshot_file

    # The start modes in the precedence of the ``Initiation`` docstring.
    # A *continuation* resume inherits t/it/isnap and does not re-save
    # the IC; every other start saves it (the IC-save block below), its
    # isnap from init.isnap0, or 0 for a new trajectory off a snapshot.
    resumed_continuation: bool = False
    # Whether a snapshot's stored solver-carried fields may replace the
    # re-derived ones (no trajectory-defining change; see below).
    carry_restorable: bool = False
    history_restorable: bool = False
    isnap_start: int = params.init.isnap0

    if params.init.snapshot is not None and is_snapshot_file(
        params.init.snapshot
    ):
        # single-file (tar-wrapped zarr3) snapshot
        from .snapshot import (
            SnapshotMismatchError,
            load_snapshot,
            read_metadata,
            regrid_if_needed,
            validate_snapshot_params,
        )

        # The one resume refusal the parameter layers cannot make
        # (precision is chosen per run, components per flow version):
        # presented like theirs, one line, not a traceback.
        try:
            validate_snapshot_params(params.init.snapshot)
        except SnapshotMismatchError as exc:
            raise SystemExit(f"dnsjax: error: {exc}") from None
        state, t_snap, it_snap = load_snapshot(params.init.snapshot)
        meta = read_metadata(params.init.snapshot)

        # Continuation vs new trajectory (the ``Initiation`` docstring).
        changes = trajectory_defining_changes(meta["params"])
        carry_restorable = not changes
        # The CN/AB2 history further needs the split of the linear
        # coupling it was formed under.
        history_restorable = carry_restorable and (
            stored_value(
                meta["params"],
                params.phys.system,
                "step",
                "implicit_mean_coupling",
            )
            in (None, params.step.implicit_mean_coupling)
        )
        if changes and not params.init.force_resume:
            sharding.print(
                "Resume: trajectory-defining parameters changed; "
                "starting a NEW trajectory (t=it=isnap=0). Set "
                "init.force_resume=True to continue. Changes: "
                + "; ".join(changes)
            )
            params.init.t0 = 0.0
            params.init.it0 = 0
            isnap_start = 0
        else:
            if changes:
                sharding.print(
                    "Resume: force_resume set; continuing despite "
                    "changes (" + "; ".join(changes) + ")."
                )
            params.init.t0 = t_snap
            params.init.it0 = it_snap
            isnap_start = meta["isnap"] + 1
            resumed_continuation = True
        sharding.print(
            f"Resumed from snapshot: t={params.init.t0:.6e}, "
            f"it={params.init.it0}"
        )

        # --- Wall-normal grid interpolation ---
        if params.phys.system in walled_systems:
            state = regrid_if_needed(state, params.init.snapshot)
    elif params.init.snapshot is not None:
        # A path that is not a dnsjax snapshot is refused on purpose,
        # never fallen through (the ``Initiation`` docstring says why; a
        # typo'd path is the common case).
        if Path(params.init.snapshot).exists():
            why = (
                "is not a dnsjax snapshot file: expected an uncompressed "
                "tar wrapping a zarr3 store."
            )
        else:
            why = f"does not exist (working directory: {Path.cwd()})."
        sharding.print(f"init.snapshot ({params.init.snapshot}) {why}")
        sharding.exit(code=1)
    elif params.init.start_from_laminar:
        # Laminar / closed-form base state (snapshot is None here).
        state = init_state()
    elif params.init.localized_rolls:
        # In-process deterministic localized-rolls ("spot") IC; like the
        # random IC below, it consumes the geometry ``fourier`` singleton
        # the flow dispatch above built.
        from .ic.localized_rolls import generate_localized_rolls

        state = generate_localized_rolls(
            params.init.localized_rolls_amplitude,
            params.init.localized_rolls_width,
            params.init.localized_rolls_wavelength,
        )
        sharding.print(
            "Started from an in-process localized-rolls IC: "
            f"amplitude={params.init.localized_rolls_amplitude}, "
            f"width={params.init.localized_rolls_width}, "
            f"wavelength={params.init.localized_rolls_wavelength}."
        )
    elif random_ic_selected():
        # In-process random divergence-free IC, the default start mode.
        from .ic.random_field import generate_random_state

        state = generate_random_state(
            params.init.random_amplitude,
            params.init.random_smoothness,
            params.init.random_wall_smoothness,
            params.init.random_wall_confinement,
            params.init.random_seed,
            params.init.random_mean_flow,
        )
        sharding.print(
            "Started from an in-process random IC: "
            f"amplitude={params.init.random_amplitude}, "
            f"smoothness={params.init.random_smoothness}, "
            f"wall_smoothness={params.init.random_wall_smoothness}, "
            f"wall_confinement={params.init.random_wall_confinement}, "
            f"seed={params.init.random_seed}."
        )
    else:
        # No snapshot and all in-process modes disabled.
        sharding.print(
            "Provide an initial condition: no snapshot given and all "
            "in-process init modes are disabled."
        )
        sharding.exit(code=1)

    # --- Run control ---------------------------------------------------------
    # When the run ends, the flushes, the aborts, the clocks and the
    # closing lines (:mod:`dnsjax.run_control`).
    control = RunControl(wall_time_start, status, _perturbation_energy_solver)

    it: int = params.init.it0
    t: float = params.init.t0

    # Snapshot lineage counter: the index of the *next* snapshot file
    # (state{isnap}.tar).  ``last_saved_it`` is the iteration of the most
    # recent write, used to avoid writing the final state twice.
    isnap: int = isnap_start
    last_saved_it: int | None = None

    # The solver state's carried slots past its physical components
    # (``CARRIED_FIELDS``, ``FlowSpec``), absent on most flows.
    n_physical: int = _spec.n_components
    carried_names: tuple[str, ...] = tuple(
        getattr(_flow_mod, "CARRIED_FIELDS", ())
    )
    # Under ``cnab2`` the solver also carries the previous step's
    # nonlinear term, ``rhs_prev`` below, and that step's ``dt``, which
    # is ``None`` until there is one.
    from .snapshot import cnab2_history_names

    is_cnab2: bool = params.step.scheme == "cnab2"
    history_names: tuple[str, ...] = cnab2_history_names(n_physical)
    rhs_prev = None
    previous_dt: float | None = None

    def _save_numbered_snapshot(
        state, t, it, snap_stats, isnap, solver_state=None
    ):
        """Write ``state{isnap}.tar`` and return the next ``isnap``.

        Stats are embedded per ``outs.*``.  *state* is the physical
        view -- the on-disk basis is physical components (see the
        component-basis boundary); *solver_state* the same state in the
        solver basis, whose carried fields go into the ``carry/``
        member with the CN/AB2 history (``outs.snapshot_embed_carry``;
        ``None``: no member).
        """
        from .snapshot import save_snapshot

        width = params.outs.snapshot_pad_width
        name = f"state{isnap:0{width}d}.tar"
        save_snapshot(
            state,
            t,
            it,
            name,
            stats=(snap_stats if params.outs.snapshot_embed_stats else None),
            isnap=isnap,
            **(
                _carried(solver_state)
                if solver_state is not None
                and params.outs.snapshot_embed_carry
                else {}
            ),
        )
        status.snapshot_written(name, t, it)
        return isnap + 1

    def _carried(solver_state) -> dict:
        """``save_snapshot``'s arguments for what the solver carries."""
        names, fields = (), []
        if solver_state.shape[0] > n_physical:
            names += carried_names
            fields.append(solver_state[n_physical:])
        if previous_dt is not None:
            names += history_names
            fields.append(rhs_prev)
        if not fields:
            return {}
        return {
            "carry": fields[0]
            if len(fields) == 1
            else jnp.concatenate(fields),
            "carry_names": names,
            "previous_dt": previous_dt,
        }

    # Reduced-resolution snapshots (``[lowres]``, :mod:`dnsjax.lowres`):
    # built once and only when enabled, since the pressure operator it
    # may hold is resident for the run.  A file is written for every
    # state the run holds at a multiple of the cadence -- the start
    # included, the final state when aligned -- and an existing one is
    # replaced (a resume rewrites its first sample).
    lowres_writer = None
    last_lowres_it: int | None = None
    if params.lowres.it_lowres is not None:
        from .lowres import LowResWriter

        lowres_writer = LowResWriter()
        sharding.print(
            f"Reduced-resolution snapshots every {params.lowres.it_lowres} "
            f"steps in lowres/ at {lowres_writer.target_public}"
            + (", static pressure" if lowres_writer.pressure else "")
        )

    def _save_lowres(state_phys, t, it):
        """Write ``lowres/lowres_{it}.tar`` from the physical view."""
        from .lowres import LOWRES_DIR, lowres_path

        lowres_writer.write_state(
            state_phys, t, it, lowres_path(LOWRES_DIR, "lowres", it)
        )

    dt_first: float = params.step.dt

    # Adaptive CFL controller (``step.adaptive``; the module docstring,
    # "Diagnostic streams").  ``kappa_pending`` tracks the one step that
    # runs with the AB2 ratio ``dt_new/dt_old`` before
    # ``reset_ab2_kappa`` restores 1 (see ``TimeStepping``), after an
    # adaptive change or a resume at another ``dt``.
    adaptive: bool = params.step.adaptive
    cfl_cadence: int = params.step.cfl_cadence
    kappa_pending: bool = False

    # Warm-up call so that JIT compilation does not affect benchmarks
    stats = get_stats(state)

    sharding.print(
        f"t = {t:.2f}",
        *[f"{x}={y:.3e}" for x, y in stats.items()],
    )

    control.require_finite("initial", stats, t)

    # Columns the equations keep positive (``FlowSpec.positive_stats``):
    # the initial state here, the later rows as the stream writes them.
    positive = PositiveColumns(_spec.positive_stats)
    if (warning := positive.warning(stats, t)) is not None:
        sharding.print(warning)

    if params.stop.check_laminarization:
        # Compile the E' kernel outside the benchmark window; it is
        # read at the it_error_check cadence in the main loop.  The
        # control reads it through ``_perturbation_energy_solver`` on a
        # *solver-basis* state, so warm that pair -- warming the bare
        # physical read here would leave the conversion to compile
        # inside the timed region.  ``state`` is still physical at
        # this point, so the warm-up value is meaningless and is
        # discarded; only the trace matters.
        jax.block_until_ready(_perturbation_energy_solver(state))

    # Save the initial condition (state00000.tar) unless this run is a
    # continuation of a dnsjax snapshot trajectory (whose IC is already
    # on disk as that snapshot).  ``stats`` here is the IC's stats.
    if params.outs.snapshot_save_initial and not resumed_continuation:
        isnap = _save_numbered_snapshot(state, t, it, stats, isnap)
        last_saved_it = it
    if lowres_writer is not None and lowres_writer.due(it):
        _save_lowres(state, t, it)
        last_lowres_it = it

    # Applied mean-mode driving, the last ``stats.dat`` column(s); the
    # ``t = t0`` row carries the wall-shear inference (the module
    # docstring, "Diagnostic streams").  Read here, on the **physical**
    # side of the basis boundary below, because that is
    # ``get_driving``'s contract, as it is ``get_stats``'s.  Every
    # current driving reads only the axial/streamwise component, which
    # the basis change leaves alone, so a later read would not show; a
    # key reading u_r or u_theta would read u_+/- instead, silently.
    driving = get_driving(state) if get_driving is not None else {}
    driving_names = list(driving.keys())
    last_driving = dict(driving)

    # --- Into the solver -----------------------------------------------------
    # Every start mode above (snapshot resume + regrid, ``init_state``,
    # localized rolls, random field) builds the state in physical
    # components, and so did the diagnostics, the IC snapshot and the
    # driving read taken from it.  This is where it enters the
    # solver, once (see the component-basis boundary above); from here
    # on ``state`` is in the solver basis until a consumer asks for the
    # physical view.
    state = to_solver_basis(state)

    # What the solver carries beyond the state's physical components
    # comes from the snapshot's ``carry/`` member, only when no
    # trajectory-defining parameter changed (why: the
    # :mod:`dnsjax.snapshot` docstring, "Solver-carried fields");
    # :func:`dnsjax.snapshot.load_snapshot_carry` re-checks the grid.
    # Without it ``to_solver_basis`` has derived the slots from the
    # velocity.  The CN/AB2 history follows below, after the priming call.
    from .snapshot import load_snapshot_carry

    if params.init.snapshot is not None and state.shape[0] > n_physical:
        stored = (
            load_snapshot_carry(params.init.snapshot, carried_names)
            if carry_restorable
            else None
        )
        if stored is not None:
            state = jnp.concatenate([state[:n_physical], stored])
            sharding.print(
                "Resume: solver-carried fields restored from the snapshot."
            )
        else:
            sharding.print(
                "Resume: solver-carried fields re-derived from the "
                "velocity (the snapshot stores none, or it was written "
                "on another grid or trajectory)."
            )

    # --- Diagnostic streams --------------------------------------------------
    # A non-finite message from a record of the initial state (possible
    # here only at ``nbuffer == 1``) waits for ``control.start``.
    stats_stream = profile_stream = steps_stream = corr_stream = None
    t0_verdicts: list[str | None] = []
    if params.outs.it_stats is not None:
        stats_stream = DatStream(
            "stats.dat", list(stats) + driving_names, positive
        )
        t0_verdicts.append(stats_stream.push(stats_row(stats, driving), t))
    if params.outs.it_profile is not None:
        from .mean_profile import MeanProfile

        mean_profile = MeanProfile()
        profile_stream = DatStream("profile.dat", mean_profile.names)
        t0_verdicts.append(profile_stream.push(mean_profile.row(state), t))

    # --- CN/AB2 scheme: seed the Adams-Bashforth history ---------------
    # ``step.scheme == "cnab2"`` carries a nonlinear-RHS history across
    # steps (``rhs_prev``; what it holds per family, and the error and
    # count each family reports: ``step_cnab2`` in ``timestep.py``).
    # The priming call (state discarded) computes that history at
    # ``u^0`` and compiles ``step_cnab2`` outside the benchmark window;
    # the first *time step* is then iterative CN, which is
    # self-starting.  A resume that finds the previous step's term in
    # its snapshot takes that instead: its first step is ``cnab2`` like
    # the next, at the ratio of its ``dt`` to that step's.  It is read
    # after the priming call, so that the call never holds both.  The
    # steppers donate their array arguments, so every pre-loop call
    # that must keep ``state`` / ``rhs_prev`` alive passes
    # ``jnp.copy``-ies; the main loop rebinds and needs none.
    self_start: bool = is_cnab2
    if is_cnab2:
        # RHS-shaped: the RHS has the flow's physical components only,
        # not the state's carried slots.
        _, rhs_prev, *_ = step_cnab2(
            jnp.copy(state), jnp.zeros_like(state[:n_physical])
        )
    if is_cnab2 and params.init.snapshot is not None:
        stored = (
            load_snapshot_carry(params.init.snapshot, history_names)
            if history_restorable
            else None
        )
        if stored is not None:
            self_start = False
            rhs_prev = stored
            previous_dt = meta["previous_dt"]
            if params.step.dt != previous_dt:
                reset_ab2_kappa(params.step.dt / previous_dt)
                kappa_pending = True
            sharding.print("Resume: cnab2 history restored from the snapshot.")
        else:
            sharding.print(
                "Resume: no usable cnab2 history in the snapshot (it "
                "stores none, or was written on another grid, trajectory "
                "or step.implicit_mean_coupling); the first step is "
                "iterative-cn."
            )
        del stored

    # --- Measured stepper and the steps.dat stream ----------------------
    # The measured stepper serves two consumers: the ``steps.dat``
    # record (``outs.it_steps``) and the adaptive-dt controller's CFL
    # read (``step.cfl_cadence``); either enables it.  ``steps.dat``
    # itself stays tied to ``outs.it_steps`` alone.
    measure_steps: bool = params.outs.it_steps is not None
    needs_measured: bool = measure_steps or adaptive
    if needs_measured:
        # Warm-up call (all ranks; collective FFTs): provides the
        # measurement names and compiles the measured program
        # outside the benchmark window.  Outputs are discarded; the
        # donated inputs are copies so ``state`` / ``rhs_prev`` stay
        # alive.  The t0 row itself is recorded by the first loop
        # iteration when it0 % it_steps == 0.
        if is_cnab2:
            *_, meas = step_cnab2_measured(jnp.copy(state), jnp.copy(rhs_prev))
        else:
            *_, meas = predict_and_fully_correct_measured(jnp.copy(state))
        first_measured = (
            measure_steps and it % params.outs.it_steps == 0
        ) or (adaptive and it % cfl_cadence == 0)
        every_measured = (measure_steps and params.outs.it_steps == 1) or (
            adaptive and cfl_cadence == 1
        )
        if first_measured and not every_measured:
            # The first loop iteration (excluded from benchmarks)
            # runs the measured variant, so the unmeasured program
            # would otherwise compile on the second iteration,
            # inside the benchmark window.  Pre-compile it here.
            if is_cnab2:
                step_cnab2(jnp.copy(state), jnp.copy(rhs_prev))
            else:
                predict_and_fully_correct(jnp.copy(state))
    if measure_steps:
        steps_stream = DatStream("steps.dat", list(meas))

    # ``corrector.dat`` (the module docstring): every step returns ``c``
    # and the error, so it needs no measured stepper variant.
    if params.outs.it_corrector is not None:
        corr_stream = DatStream("corrector.dat", ["c", "error"])

    # --- Extension run hooks --------------------------------------------
    # A configured extension section with a run-loop part
    # (``ParamExtension.runtime``) gets one ``RunHooks``, called at the
    # fixed points the ``dnsjax.extensions.RunHooks`` docstring lists,
    # in registration order.  Each records on the initial state here.
    def _explicit_terms(state, rhs_prev):
        """The explicit terms of ``cnab2`` at *state* (a discarded step).

        The step returns what the next one carries, which depends on its
        *state* alone; *rhs_prev* is there for its corrector to converge
        as the run's own does.
        """
        return step_cnab2(jnp.copy(state), jnp.copy(rhs_prev))[1]

    @partial(jax.jit, donate_argnums=0)
    def _add_jump(rhs_prev, after, before):
        return rhs_prev + (after - before)

    # Iterations at which a hook modified the state, and those of them
    # before the clock starts.
    n_modified = modified_first = 0
    run_hooks = []
    for ext in runtime_extensions(params.phys.system):
        hooks = build_run_hooks(ext, state, t)
        t0_verdicts.append(hooks.start(state, t))
        run_hooks.append(hooks)

    control.start(
        (stats_stream, profile_stream, steps_stream, corr_stream, *run_hooks),
        t0_verdicts,
    )

    # --- Main time-stepping loop ---------------------------------------------
    while control.running(t):
        if it == params.init.it0 + 1:
            control.first_step_done(t, it, state)
            modified_first = n_modified

        # Physical view of u^n, built at most once per iteration and
        # shared by every full-field consumer below (the component-basis
        # boundary; the profile and an extension stream convert their
        # own extracted columns instead, far smaller than the field).
        # ``None`` on an ordinary step, and the identity on the
        # geometries whose solver basis *is* the physical one.
        do_stats = (
            params.outs.it_stats is not None
            and it % params.outs.it_stats == 0
            and it > params.init.it0
        )
        do_profile = (
            profile_stream is not None
            and it % params.outs.it_profile == 0
            and it > params.init.it0
        )
        do_snapshot = (
            params.outs.it_snapshot is not None
            and it % params.outs.it_snapshot == 0
            and it > params.init.it0
        )
        do_lowres = (
            lowres_writer is not None
            and lowres_writer.due(it)
            and it > params.init.it0
        )
        state_phys = (
            from_solver_basis(state)
            if (do_stats or do_snapshot or do_lowres)
            else None
        )

        # Periodic diagnostic output -> device buffer
        if do_stats:
            # ``last_driving`` is the driving applied by the step that
            # produced this state (the previous iteration's), which is
            # what this row's time stamp refers to.
            stats = get_stats(state_phys)
            control.abort_on(
                stats_stream.push(stats_row(stats, last_driving), t)
            )
        if do_profile:
            control.abort_on(profile_stream.push(mean_profile.row(state), t))

        # Extension samples of the pre-step state (the same state the
        # stats row above and a periodic snapshot below record).
        for hooks in run_hooks:
            control.abort_on(hooks.sample(it, state, t))

        # Periodic snapshot save (top of loop: same (state, it, t) as the
        # stats row above, so a fresh ``it_stats`` computation is reused;
        # the final state after the last step is covered by the
        # final-snapshot block after the loop).
        if do_snapshot:
            # ``stats`` was computed above for this same state.
            snap_stats = stats if do_stats else get_stats(state_phys)
            # Flush first, checked: a buffered non-finite row aborts
            # before this snapshot is written.
            control.flush()
            isnap = _save_numbered_snapshot(
                state_phys, t, it, snap_stats, isnap, state
            )
            last_saved_it = it
        if do_lowres:
            _save_lowres(state_phys, t, it)
            last_lowres_it = it

        # Release the physical view before the step: it is a
        # field-sized array, and holding it across the step would add
        # to the step's peak allocation for nothing.
        state_phys = None

        # Extension modifications (``RunHooks.modify``), immediately
        # before the step: every saved state precedes them, so a resumed
        # continuation never applies one twice.  Under ``cnab2`` the
        # carried history takes the jump of the explicit terms as well
        # (``RunHooks``), the first step's included: the priming call
        # above evaluated it at the unmodified ``u^0``.
        modifying = [hooks for hooks in run_hooks if hooks.modifies(it)]
        if modifying:
            n_modified += 1
            if is_cnab2:
                explicit = _explicit_terms(state, rhs_prev)
            for hooks in modifying:
                state = hooks.modify(it, state, t)
            if is_cnab2:
                rhs_prev = _add_jump(
                    rhs_prev, _explicit_terms(state, rhs_prev), explicit
                )
                del explicit

        # Time step (single JIT scope): iterative Crank-Nicolson
        # corrector, or one CN/AB2 step carrying the nonlinear-RHS
        # history.  The measured variant also records the CFL of the
        # pre-step state u^n, timestamped at the current t; it runs
        # for the steps.dat record and/or the adaptive controller.
        do_record = measure_steps and it % params.outs.it_steps == 0
        do_cfl = adaptive and it % cfl_cadence == 0
        do_measure = do_record or do_cfl
        # CN/AB2 self-start: without a history, take the first step
        # with the iterative-CN corrector (it needs none and is not
        # advective-CFL bound), then switch to CN/AB2 with the
        # ``rhs_prev`` the priming call above seeded at ``u^0``.
        if is_cnab2 and not (self_start and it == params.init.it0):
            if do_measure:
                (
                    state,
                    rhs_prev,
                    error_dev,
                    c_dev,
                    last_driving,
                    meas,
                ) = step_cnab2_measured(state, rhs_prev)
            else:
                state, rhs_prev, error_dev, c_dev, last_driving = step_cnab2(
                    state, rhs_prev
                )
        elif do_measure:
            (
                state,
                error_dev,
                c_dev,
                last_driving,
                meas,
            ) = predict_and_fully_correct_measured(state)
        else:
            state, error_dev, c_dev, last_driving = predict_and_fully_correct(
                state
            )

        if do_record:
            control.abort_on(
                steps_stream.push(jnp.stack(list(meas.values())), t)
            )

        # Corrector diagnostic -> device buffer: this step's iteration
        # count and final error, timestamped at the pre-step time.
        if corr_stream is not None and it % params.outs.it_corrector == 0:
            row = [v.astype(sharding.float_type) for v in (c_dev, error_dev)]
            control.abort_on(corr_stream.push(jnp.stack(row), t))

        t += params.step.dt
        it += 1
        if is_cnab2:
            previous_dt = params.step.dt

        # Adaptive-dt controller (the module docstring): consume the CFL
        # measured at the completed step's pre-step state (that step is
        # booked at the old dt above) and, on an accepted proposal,
        # switch the live dt.
        changed = False
        if do_cfl:
            cfl_host = float(meas["CFL"])  # host sync
            if not math.isfinite(cfl_host):
                control.abort(
                    f"non-finite CFL ({cfl_host}) at t = {t:.6e}, it = {it}"
                )
            new_dt = propose_dt(
                cfl_host,
                params.step.dt,
                cfl_target=params.step.cfl_target,
                dt_min=params.step.dt_min,
                dt_max=params.step.dt_max,
                dt_min_change=params.step.dt_min_change,
                dt_max_change=params.step.dt_max_change,
                dt_threshold=params.step.dt_threshold,
            )
            if new_dt != params.step.dt:
                set_dt(new_dt)
                sharding.print(
                    f"[adaptive] t = {t:.6e}, it = {it}: "
                    f"CFL = {cfl_host:.3f}, dt "
                    f"{params.step.dt:.4e} -> {new_dt:.4e}"
                )
                params.step.dt = new_dt
                changed = True
        # The ratio belongs to one step, after an adaptive change or a
        # resume at another ``dt``.
        if kappa_pending and not changed:
            reset_ab2_kappa()
        kappa_pending = changed

        control.book((error_dev,), (c_dev,))
        # ``state`` is the fully updated post-step field, which the
        # laminarization check crosses into physical components itself.
        control.check(t, it, state)

    # --- Post-processing -----------------------------------------------------
    control.stop(t, it)

    # Out of the solver, once, for the final state: the physical view
    # shared by the final stats and the final snapshot below (an
    # extension stream converts its own columns).
    state_phys = from_solver_basis(state)

    # Final-state stats: computed once when the run stepped, reused by
    # the final row, the final snapshot and the closing summary below.
    if it > params.init.it0:
        stats = get_stats(state_phys)
        # Catches a blow-up in the last steps between error checks,
        # before the final snapshot below could write it.
        control.require_finite("final", stats, t, it)
        # The final state's row, whatever the cadence (the loop samples
        # each state before its step, so never this one), buffered
        # before the final snapshot's flush so the stream holds it when
        # that snapshot is written.
        if stats_stream is not None:
            control.abort_on(
                stats_stream.push(stats_row(stats, last_driving), t)
            )
        elif (warning := positive.warning(stats, t)) is not None:
            sharding.print(warning)
        if profile_stream is not None:
            control.abort_on(profile_stream.push(mean_profile.row(state), t))

    # Extension records of the final state: the loop samples *before*
    # each step, so the post-step final state is never sampled there.
    for hooks in run_hooks:
        control.abort_on(hooks.finish(it, state, t))

    # Final snapshot (default-on, independent of it_snapshot); skipped
    # when the final state was already written (a periodic or IC write at
    # this same iteration).
    if (
        params.outs.snapshot_save_final
        and it > params.init.it0
        and it != last_saved_it
    ):
        # Flush first, checked, as before a periodic snapshot.
        control.flush()
        isnap = _save_numbered_snapshot(state_phys, t, it, stats, isnap, state)
        last_saved_it = it
    # The final state's reduced snapshot, when it falls on the cadence.
    if (
        lowres_writer is not None
        and it > params.init.it0
        and it != last_lowres_it
        and lowres_writer.due(it)
    ):
        _save_lowres(state_phys, t, it)

    wall_time = control.close(t, it)
    if wall_time is not None:
        wall_time_per_sim_time = wall_time / (t - dt_first - params.init.t0)
        # Nonlinear/FFT evaluations within the benchmark window,
        # excluding the first (JIT-heavy) step.  iterative-cn: 2 per
        # step plus 1 per extra corrector iteration.  cnab2: one per
        # step -- its base-flow-coupling corrector iterations (counted
        # in c) are FFT-free -- and two per iteration at which a hook
        # modified the state.
        timed_steps = control.n_steps - 1
        extra = control.corrections - control.first_corrections
        rhs_tot = (
            timed_steps + 2 * (n_modified - modified_first)
            if is_cnab2
            else extra + 2 * timed_steps
        )
        wall_time_per_rhs = wall_time / rhs_tot

        # Final diagnostic output (``stats`` was computed above for the
        # final state).
        c_per_it = control.corrections / control.n_steps

        sharding.print(
            f"t = {t:.2f}",
            *[f"{x}={y:.3e}" for x, y in stats.items()],
            f"c/it = {c_per_it:.2f}",
            f"err = {control.last_error:.3e}",
        )

        if sharding.n_devices > 1:
            sharding.print(
                f"Ran for {wall_time:.2f}s with {sharding.n_devices} devices,",
                f"{sharding.n_devices * wall_time:.3e} NP x s:",
                f"{wall_time_per_sim_time:.3e} s/t,",
                f"{sharding.n_devices * wall_time_per_sim_time:.3e} NP x s/t,",
                f"{wall_time_per_rhs:.3e} s/rhs,",
                f"{sharding.n_devices * wall_time_per_rhs:.3e} NP x s/rhs.",
            )
        else:
            sharding.print(
                f"Ran for {wall_time:.2f}s with 1 device.",
                f"{wall_time_per_sim_time:.3e} s/t,",
                f"{wall_time_per_rhs:.3e} s/rhs.",
            )

    return control.finish(t, it)


def main(argv: list[str] | None = None) -> int:
    """Production entry point (console script / ``python -m dnsjax``).

    Resolves the configuration layers
    (:func:`dnsjax.bootstrap.resolve_parameters`; ``--help`` exits
    here with the full CLI reference and no side effects), configures
    the distributed JAX runtime
    (:func:`dnsjax.bootstrap.configure_jax_runtime`), draws and agrees
    any seed this run needs but was not given
    (:func:`dnsjax.bootstrap.resolve_run_seeds`), prints the final
    configuration on the main process, and runs the simulation
    (:func:`run`) inside the run directory's status file
    (:class:`dnsjax.run_status.RunStatus`).  Returns the exit code of
    the run's outcome: 0, or
    :data:`~dnsjax.run_status.EXIT_CORRECTOR` when the corrector
    failed to converge (every other failure exits on its own).  *argv*
    defaults to ``sys.argv``.
    """
    wall_time_start = perf_counter_ns()
    # Before anything slow: until it is installed, a SIGUSR1 (the stop
    # request) would kill the process.
    install_stop_signal()

    # Parameters resolve first (fast, pre-JAX): --help / --sample-toml
    # exit in there with clean output (no banner prefix).
    setup = resolve_parameters(argv)
    # Per-rank lifecycle heartbeats bracket the whole process; this one
    # fires before the main device is known, so it is not gated.  They
    # go to *stderr*, keeping the main rank the sole writer of stdout:
    # ``mpirun``'s stream merging could otherwise splice a peer's
    # ``Shutdown at`` into the main rank's final summary line.  No
    # barrier: the buffer-scan non-finite abort exits the main rank
    # alone (the launcher tears down the peers), so a collective would
    # deadlock.
    print("Alive at", datetime.now(), flush=True, file=sys.stderr)
    main_device = configure_jax_runtime()

    # The status file (``RUNNING`` until the end; :mod:`dnsjax.run_status`)
    # brackets everything from here, so a refusal or a crash in the setup
    # below is recorded too, and from it a SIGTERM or SIGINT ends the run
    # in ``TERMINATED`` (``run`` adds the flush of its streams).  Every
    # rank enters it: entering is a collective on a multi-process run.
    import jax

    with RunStatus(jax.process_index(), jax.process_count()) as status:
        # Every rank: an unset seed is drawn on process 0 and broadcast,
        # so the ranks build one random field rather than one each.
        # Before the gate below -- a collective inside it would deadlock.
        seed_notes = resolve_run_seeds(setup)
        if main_device:
            print_banner(setup, seed_notes)
        status.outcome = run(wall_time_start, status)

    # Per-rank shutdown heartbeat -- stderr, see the "Alive at" note
    # above (keeps the main rank's stdout summary line un-spliced).
    print("Shutdown at", datetime.now(), flush=True, file=sys.stderr)
    return status.outcome.exit_code


if __name__ == "__main__":
    sys.exit(main())
