r"""White-in-time stochastic mode forcing (state kicks) + coefficient log.

Adds, every ``force.it_force`` steps, a random superposition of
wall-normal channel profiles to each ``force.modes`` spectral mode
(the ``force`` extension section; :mod:`dnsjax.extensions`): a
sequence of independent state increments ("kicks"), the discrete-time
realization of white-in-time forcing localized at the chosen modes.
The drawn coefficients stream to ``forcing.bin``/``forcing.json`` next
to the ``.dat`` diagnostics, keeping the run's full forcing history
for any offline analysis; cross-correlating the probe stream against
it identifies the mode's linear operator without any hypothesis on the
turbulent background (:mod:`dnsjax_lab.analysis.response.ssi`, which
also holds the JAX-free reader).  On ``curved-pipe`` the component-0
profile is added to the carried `$w_s = h\,u_s$`, not to `$u_s$`
(:class:`dnsjax_lab.extensions.ForceParams`).

Why kicks, not a body-force term
--------------------------------
A forcing term inside the nonlinear RHS would be traced into the
jitted steppers and integrated by the scheme: ``cnab2`` would
AB2-extrapolate the random sequence (``1.5 f^n - 0.5 f^{n-1}``,
colouring white noise), and the iterative-CN corrector would iterate
on it.  A loop-level state increment keeps both schemes untouched
and makes the per-kick response the solver's own propagator -- the
quantity the transient-growth export encodes, there in the laboratory
frame (:mod:`dnsjax_lab.analysis.response`'s ``README.md``) -- at
the price of one fused scatter-add per ``it_force`` steps.

Both schemes are second-order accurate in this response.
``iterative-cn`` evaluates both ends of the step.  ``cnab2`` carries the
nonlinear term of the step before, which lacks the kick; the run loop
adds the kick's part to it (:class:`~dnsjax.extensions.RunHooks`,
:meth:`ForceHooks.modifies`), at the price of two evaluations of the
explicit terms per kick.  Without that part the step would integrate the
kick's explicit terms with the weight 3/2 in place of 1, a relative
error `$O(\Delta t)$` of the response.

A kick's increment is generally **not** discretely solenoidal, and what happens
to that part depends on the scheme.  Under the default ``res.consistent_imm``
there is no pressure Poisson to absorb it: it lands in the carried state intact
and is **discarded** one step later, when the reconstruction rebuilds the
tangential pair from the wall-normal velocity and vorticity alone (stage 7 in
every geometry), so it reaches exactly one step's nonlinear evaluation -- two
under ``cnab2``, which carries that evaluation forward -- and never a solve.
The legacy primitive IMM instead feeds it into the pressure Poisson RHS and
*damps* it over the following steps.  Either way it is a bounded, per-event,
truncation-class effect, not an accumulating one; keep injected profiles
solenoidal if the distinction matters for the response being identified.

Timing conventions (shared with the readers and resume)
-------------------------------------------------------
- A kick fires at the **top** of the loop for every iteration with
  ``it % it_force == 0`` -- after the equal-``t`` probe sample and
  any snapshot write (both therefore record the *pre-kick* state; a
  probe sample at a kick time correlates with **earlier** kicks
  only, giving the identification a clean zero-lag causality check)
  and immediately before the step.
- The coefficients of the kick at step ``it`` are draw number
  ``it / it_force`` of the seed's sequence, whatever step the stream
  starts at (``it_start`` in the sidecar): 0 for a run forced from its
  beginning, and ``init.it0`` when forcing begins on a snapshot
  (``init.force_resume``) or goes on in a directory without the stream.
- Snapshots are never post-kick, so a resumed continuation applies
  the kick belonging to its first iteration itself: no kick is lost
  or doubled across a resume.
- The coefficient PRNG is host-side, rank-identical, and seeded by
  ``force.seed`` -- drawn from the system entropy pool when unset
  (:mod:`dnsjax.seeding`), and recorded here and in the snapshot, so an
  append-resume inherits it and skips the already-recorded draws: the
  coefficient stream continues exactly as if the run had never stopped.

Amplitude guidance: each kick adds `$\varepsilon\sum_j w_j\,
\mathbf{p}_j$` per mode with `$w_j \sim \mathcal{CN}(0,1)$` i.i.d.
and profiles of unit norm in the operator export's energy
coordinates, so the expected injected `$E'$` is
`$\varepsilon^2/V$` per channel per kick, `$V$` the bundle's
``volume_fac`` (2 in a channel, 1/2 in the pipe,
`$(1+\eta)/(2(1-\eta))$` in an annulus), and the stationary
forced level, in those coordinates, follows from the operator's
Lyapunov equation (``predicted_forced_variance`` in the ``ssi``
module).  Pick `$\varepsilon$` in the linear-response window: halving
it must leave
the identified operator unchanged.

File format
-----------
``forcing.bin`` is a flat sequence of fixed-size records,

.. code-block:: python

    numpy.dtype([("t", "<f8"), ("w", "<f8", (K, m, 2))])

with ``K`` forced modes, ``m`` channels, and the trailing axis the
``(re, im)`` of the `$\mathcal{CN}(0,1)$` coefficients `$w$` exactly as
applied (unscaled by ``amplitude``, which is in the sidecar; the kick
was ``amplitude * sum_j w_j profile_j``).  Coefficients are
host-generated float64 regardless of the state precision (the volume
is tiny).  The ``forcing.json`` sidecar carries the schema: modes (and
the wavenumbers they denote -- a resume may change ``res.nx`` /
``res.nz``, which moves what a negative-block `$k_z$` index means),
channel count, amplitude, cadence, seed, the profile bundle's path and
SHA-256, the step the stream starts at, and the full resolved parameter
dump.  An append-resume must match all of these but the path, the start
and the dump, plus ``dt`` and the system (:data:`_MATCH_KEYS`): changing
the basis mid-experiment invalidates the stream.  No non-finite scan is
needed: the coefficients are finite by construction and the state itself
is guarded by the regular diagnostics.

As for the probe stream (:mod:`dnsjax_lab.extensions.probes`), the
fixed record layout leaves :data:`FORMAT_VERSION` the only guard
against a silent misread: bump it whenever the stored meaning changes
(the injection basis, the partner rule), and raise the reader's
``MIN_FORMAT_VERSION`` with it.

Sharded scatter
---------------
:func:`build_mode_injector` is the scatter dual of
:func:`dnsjax_lab.extensions.probes.build_mode_extractor`: inside a
``shard_map``, the device owning each static global mode index (found
from the local shard shape, as there) adds the replicated column into
its local shard (everyone else adds zeros), so no global sharded axis
is ever indexed.  The real-FFT conjugate partner (``i3 = 0``) is one
more scatter target; its column -- the plain conjugate (every physical
component is the transform of a real field) -- is built on the host
(the placement rules of ``transient_growth.single_mode_state``, here
in sharded form).  The injector is generic: any loop-level state
modification (feedback control, another forcing scheme) can reuse it
as is.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path

import jax
import numpy as np
from jax import Array, lax, shard_map
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from dnsjax.extensions import RunHooks
from dnsjax.flows.registry import cartesian_systems, spec_for
from dnsjax.harmonics import (
    complex_harmonics,
    parse_mode_pairs,
)
from dnsjax.param_surface import recorded_params_dump
from dnsjax.parameters import derived_params, params
from dnsjax.sharding import sharding
from dnsjax.snapshot_meta import git_hash
from dnsjax_lab.analysis.response.operator_tools import (
    box_lengths,
    profiles_sha256,
)
from dnsjax_lab.extensions import force_params
from dnsjax_lab.extensions._stream import (
    cut_advice,
    mode_harmonics,
    open_stream,
)
from dnsjax_lab.extensions.probes import _component_labels

#: Sidecar schema version.  Bumped whenever the stored *meaning*
#: changes at fixed layout -- the physical basis of the injected
#: profiles (and the real-FFT conjugate-partner rule that goes with
#: it), the physical (`$m = m_0 j$`) azimuthal wavenumber labels --
#: so a stale coefficient log cannot be silently replayed against a
#: newer profile bundle.  The reader's floor is
#: ``analysis.response.ssi.MIN_FORMAT_VERSION``.
FORMAT_VERSION: int = 3

#: Sidecar keys that must match for an append (resume) to proceed.
_MATCH_KEYS: tuple[str, ...] = (
    "format_version",
    "modes",
    # The wavenumbers, not the indices alone (module docstring, "File
    # format").
    "wavenumbers",
    "n_channels",
    "amplitude",
    "it_force",
    "seed",
    "dt",
    "system",
    "profiles_sha256",
)


def build_mode_injector(
    mode_pairs: list[tuple[int, int]],
    carried_fn: Callable[..., Array] | None = None,
) -> Callable[..., Array]:
    r"""Build a jitted scatter-add of columns into the probed layout.

    Returns a function ``(state, cols, *carry_args) -> state`` adding
    ``cols[k]`` (``(K, C, N_y)`` complex, replicated) into the
    wall-bounded spectral ``state`` at the static global mode
    ``mode_pairs[k]`` for every ``k`` (the scatter: module docstring,
    "Sharded scatter").  ``state`` is donated (the caller rebinds).

    *cols* are given in **physical** components -- the basis of the
    injection profiles and of the plain-conjugate partner rule -- and
    converted to the solver basis here, mapped over the mode axis so
    each ``(C, N_y)`` column goes through the ordinary
    component-axis-leading map.  Like the extractor's, this touches
    only the injected columns, never the field.  Cartesian carries
    physical components under both ``res.consistent_imm``
    formulations, so there the kick is a plain scatter-add.

    On the pipe family the state also carries its pass's spin-quad
    differences, which a kick must move by its own: *carried_fn*
    (``_cylindrical_stepping.column_differences``) turns the
    solver-basis columns into their contribution to those slots, and
    *carry_args* are its remaining arguments (the columns'
    wavenumbers and the flow -- arguments, never closed over, so the
    flow's global arrays stay jit arguments).
    """
    pairs = tuple((int(i2), int(i3)) for i2, i3 in mode_pairs)
    if params.phys.system in cartesian_systems:
        to_solver = None
    else:  # cylindrical / annular (viscoelastic rejects [force])
        from dnsjax.geometries.wall_bounded._base import to_pm_basis

        to_solver = jax.vmap(to_pm_basis)
    # Owner masks only over mesh axes of size > 1: a size-1 axis has
    # owner 0 by construction, and querying its ``axis_index`` would stamp
    # the output as varying over an axis the (then axis-free)
    # ``out_specs`` declares replicated -- shard_map's vma check
    # rejects that.  (The extractor's ``psum`` re-replicates and
    # never hits this.)
    mesh_shape = dict(sharding.mesh.shape)

    def _local(shard: Array, cols: Array) -> Array:
        n2_loc, n3_loc = shard.shape[2], shard.shape[3]
        for k, (i2, i3) in enumerate(pairs):
            owner0, l2 = divmod(i2, n2_loc)
            owner1, l3 = divmod(i3, n3_loc)
            conds = []
            if mesh_shape["np0"] > 1:
                conds.append(lax.axis_index("np0") == owner0)
            if mesh_shape["np1"] > 1:
                conds.append(lax.axis_index("np1") == owner1)
            add = cols[k]
            if conds:
                is_owner = conds[0]
                for cond in conds[1:]:
                    is_owner = is_owner & cond
                add = jnp.where(is_owner, add, jnp.zeros_like(add))
            shard = shard.at[:, :, l2, l3].add(add)
        return shard

    injector = shard_map(
        _local,
        mesh=sharding.mesh,
        in_specs=(sharding.spec_vector_shard, P(None, None, None)),
        out_specs=sharding.spec_vector_shard,
    )

    def inject(state: Array, cols: Array, *carry_args: object) -> Array:
        if to_solver is not None:
            cols = to_solver(cols)
        if carried_fn is not None:
            cols = jnp.concatenate(
                [cols, carried_fn(cols, *carry_args)], axis=1
            )
        return injector(state, cols)

    return jax.jit(inject, donate_argnums=0)


class StochasticForcer:
    r"""Kick generator + buffered coefficient writer (one per run).

    Construct once with the initial state (shape/dtype source) after
    the ``force`` extension section is validated; then let the main
    loop call :meth:`kick` at the ``it_force`` cadence and :meth:`flush`
    at the run's flush points.  All randomness is host-side and
    rank-identical; disk I/O is main-process only, with the buffer
    cleared on all ranks in lockstep (the ``.dat``-stream state
    machine).
    """

    def __init__(self, state: Array, directory: str | Path = ".") -> None:
        f = force_params
        self.modes = parse_mode_pairs(f.modes)
        self.amplitude: float = float(f.amplitude)
        self.nbuffer: int = params.outs.nbuffer
        # The flow's physical component count (as in ``ProbeStream``).
        n_components = spec_for(params.phys.system).n_components
        ny = int(state.shape[1])
        self._profiles = self._load_profiles(f, n_components, ny)
        self.m: int = self._profiles[0].shape[0]

        # Scatter placements: per forced mode its target column and,
        # on the real-FFT plane (i3 = 0; validation excludes (0,0)),
        # the conjugate partner at the mirrored true index, the plain
        # conjugate in every geometry (module docstring, "Sharded
        # scatter").
        n2_true = params.res.nz - 1
        placements: list[tuple[int, int]] = []
        self._partner_slot: list[int | None] = []
        for i2, i3 in self.modes:
            placements.append((i2, i3))
            if i3 == 0:
                self._partner_slot.append(len(placements))
                placements.append((n2_true - i2, 0))
            else:
                self._partner_slot.append(None)
        self._n_slots = len(placements)
        carried_fn, self._carry_args = self._carried_kick(
            placements, int(state.shape[0]) > n_components
        )
        self._inject = build_mode_injector(placements, carried_fn)
        # Compile outside the benchmark window, on a discarded
        # placeholder state (it is donated).
        jax.block_until_ready(
            self._inject(
                jnp.zeros_like(state), self._device_cols(), *self._carry_args
            )
        )

        self._rows: list[tuple[float, np.ndarray]] = []
        self.record_dtype = np.dtype(
            [("t", "<f8"), ("w", "<f8", (len(self.modes), self.m, 2))]
        )
        self._sidecar = {
            "format_version": FORMAT_VERSION,
            "modes": [[i2, i3] for i2, i3 in self.modes],
            "wavenumbers": mode_harmonics(self.modes),
            "n_channels": self.m,
            "amplitude": self.amplitude,
            "it_force": f.it_force,
            "seed": f.seed,
            "dt": params.step.dt,
            "system": params.phys.system,
            "n_components": n_components,
            "ny": ny,
            "component_labels": _component_labels(n_components),
            "wall_normal_grid": derived_params.wall_normal_grid,
            "profiles": str(f.profiles),
            "profiles_sha256": profiles_sha256(self._profiles),
            "convention": (
                "kicks fire at loop top when it % it_force == 0, after "
                "the equal-t probe sample and any snapshot (both "
                "pre-kick) and before the step; each kick adds "
                "amplitude * sum_j w_j profile_j (+ the conjugate "
                "partner) with the recorded w ~ CN(0,1)"
            ),
            "git_hash": git_hash(),
            "params": recorded_params_dump(params),
        }
        self.bin_path = Path(directory) / "forcing.bin"
        self.json_path = Path(directory) / "forcing.json"
        # Forcing may begin on a snapshot of an unforced run, or go on in
        # a new directory: the stream says at which step it starts (0
        # where a sidecar does not).
        start = params.init.it0
        if self.json_path.exists():
            start = json.loads(self.json_path.read_text()).get("it_start", 0)
        self._sidecar["it_start"] = start
        # The record count must equal the kicks the state has been
        # through since: one at every multiple of it_force from it_start
        # on and below it0 (a kick fires before the step of its
        # iteration, it = 0 included), so the difference of the two
        # ``ceil(it / it_force)``, for a snapshot off the kick cadence (a
        # final one) as well.  Resuming off an earlier snapshot than
        # the stream was written up to (a parent run to it = 1000 with
        # snapshots at 500 and 1000, resumed from 500), deleting
        # ``forcing.bin`` but not its sidecar, or a fresh start
        # (``it0 == 0``) that finds records would each append records
        # duplicating times already present -- silently, since
        # ``_MATCH_KEYS`` compares only the (identical) configuration.
        n_before = -(-start // f.it_force)
        n_taken = -(-params.init.it0 // f.it_force) - n_before
        n_existing = open_stream(
            self.bin_path,
            self.json_path,
            self._sidecar,
            _MATCH_KEYS,
            self.record_dtype.itemsize,
            "force",
            n_taken if n_taken > 0 else None,
        )
        if n_existing > n_taken > 0:
            # The seed and the number of draws taken fix the later
            # ones, so the resumed run writes the same records again.
            raise ValueError(
                f"forcing.bin holds {n_existing} kick record(s) but a "
                f"resume at init.it0 = {params.init.it0} with "
                f"force.it_force = {f.it_force} has taken {n_taken}: the "
                "stream was written past this snapshot. "
                + cut_advice(
                    self.bin_path, n_taken, self.record_dtype.itemsize
                )
                + "\nThe run then draws the same later kicks again."
            )
        if n_taken < 0:
            raise ValueError(
                f"forcing.bin starts at it = {start}, after this resume's "
                f"init.it0 = {params.init.it0}.  Move the existing "
                "forcing.bin / forcing.json aside to start a new stream."
            )
        if n_existing != n_taken:
            where = (
                f"a resume at init.it0 = {params.init.it0}"
                if params.init.it0 > 0
                else "a fresh start (init.it0 = 0)"
            )
            raise ValueError(
                f"forcing.bin holds {n_existing} kick record(s) but "
                f"{where} with force.it_force = {f.it_force} has "
                f"taken {n_taken}: the coefficient stream does not "
                "belong to this state.  Resume from the snapshot the "
                "stream was written up to, or move the existing "
                "forcing.bin / forcing.json aside to start a new "
                "stream."
            )
        # Rank-identical; skip the draws of the earlier multiples of
        # it_force, one fixed-shape draw per kick as in ``kick`` (module
        # docstring, "Timing conventions").
        self._rng = np.random.default_rng(f.seed)
        for _ in range(n_before + n_existing):
            self._rng.standard_normal((len(self.modes), self.m, 2))

    def _load_profiles(
        self, f, n_components: int, ny: int
    ) -> list[np.ndarray]:
        """Per-mode ``(m, C, Ny)`` channel profiles, checked and cut."""
        path = Path(f.profiles)
        if not path.exists():
            raise SystemExit(f"[force] profiles npz {path} not found")
        profiles: list[np.ndarray] = []
        with np.load(path, allow_pickle=False) as npz:
            npz_system = str(np.asarray(npz["system"]))
            if npz_system != params.phys.system:
                raise SystemExit(
                    f"[force] {path} was computed for system "
                    f"{npz_system!r}; this run is "
                    f"{params.phys.system!r}"
                )
            # The bundle records the basis its rows are in; a stale
            # one written in the solver's decoupled `$u_\pm$` basis
            # has the right shape and grid, so nothing else here
            # would catch it -- it would be injected as if it were
            # physical.  ``FORMAT_VERSION`` guards readers of
            # ``forcing.bin``, not this input.
            want_labels = _component_labels(n_components)
            if "component_labels" in npz.files:
                got_labels = [
                    str(v) for v in np.asarray(npz["component_labels"])
                ]
                if got_labels != want_labels:
                    raise SystemExit(
                        f"[force] {path} holds profiles in components "
                        f"{got_labels}; this run injects "
                        f"{want_labels}.  Regenerate the bundle with "
                        "the current dnsjax."
                    )
            grid = np.asarray(npz["code_grid"], dtype=float)
            run_grid = np.asarray(derived_params.wall_normal_grid)
            # A single-precision run holds its nodes rounded to float32.
            tol = 1e-12 if params.res.double_precision else 1e-6
            if grid.shape != run_grid.shape or not np.allclose(
                grid,
                run_grid,
                rtol=0,
                atol=tol * max(1.0, float(np.abs(run_grid).max())),
            ):
                raise SystemExit(
                    f"[force] {path} profiles live on a different "
                    "wall-normal grid than this run; regenerate them "
                    "on this grid (or regrid offline via "
                    "scripts/snapshot_perturb.py's source machinery)."
                )
            nz = params.res.nz
            if "params_json" in npz.files:
                nz = self._check_box(path, str(np.asarray(npz["params_json"])))
            for i2, i3 in self.modes:
                key = f"profiles_{i2}_{i3}"
                if key not in npz:
                    have = [k for k in npz.files if k.startswith("profiles")]
                    raise SystemExit(
                        f"[force] {path} has no {key!r} for forced "
                        f"mode ({i2},{i3}) (available: {have})"
                    )
                there = complex_harmonics(nz)[i2]
                here = complex_harmonics(params.res.nz)[i2]
                if there != here:
                    raise SystemExit(
                        f"[force] mode ({i2},{i3}) is harmonic {there} of "
                        f"axis 2 in {path} (res.nz = {nz}) and {here} in "
                        f"this run (res.nz = {params.res.nz})"
                    )
                arr = np.asarray(npz[key], dtype=complex)
                if arr.shape[1:] != (n_components, ny):
                    raise SystemExit(
                        f"[force] {key} has shape {arr.shape}; expected "
                        f"(m, {n_components}, {ny})"
                    )
                if f.n_channels is not None:
                    if f.n_channels > arr.shape[0]:
                        raise SystemExit(
                            f"[force] n_channels = {f.n_channels} > the "
                            f"{arr.shape[0]} stored channels of {key}"
                        )
                    arr = arr[: f.n_channels]
                profiles.append(arr)
        counts = {p.shape[0] for p in profiles}
        if len(counts) != 1:
            raise SystemExit(
                f"[force] unequal channel counts across modes {counts}; "
                "set force.n_channels to their minimum"
            )
        return profiles

    def _check_box(self, path: Path, params_json: str) -> int:
        """Refuse profiles of another box; the ``res.nz`` they index.

        *params_json* is the exporting run's parameter dump: in another
        box the same index is in general another wavenumber.  The test is
        stricter than the profiles need, which depend on the mode's
        physical wavenumbers alone: those of a mode with `$k_x = 0$`
        serve any ``lx``, and those of one with `$k_z = 0$` any ``lz``.
        """
        export = json.loads(params_json)
        differ = [
            f"geo.{public} = {theirs:g} there, {ours:g} here"
            for public, internal in box_lengths(
                params.phys.system in cartesian_systems
            )
            for theirs, ours in [
                (export["geo"][internal], getattr(params.geo, internal))
            ]
            if not np.isclose(theirs, ours, rtol=1e-12, atol=0)
        ]
        if differ:
            raise SystemExit(
                f"[force] {path} holds profiles of another box "
                f"({'; '.join(differ)}); export the operator in this "
                "run's box."
            )
        return int(export["res"]["nz"])

    def _carried_kick(
        self, placements: list[tuple[int, int]], carries: bool
    ) -> tuple[Callable[..., Array] | None, tuple]:
        """The injector's carried-slot hook for this flow, and its args.

        ``(None, ())`` unless *carries* -- the solver state handed to the
        forcer has slots past the flow's physical components (the pipe
        family, default scheme): then the kick's own contribution to
        them, per injected column, from the columns' physical
        wavenumbers (``_cylindrical_stepping.ModeColumns``).
        """
        if not carries:
            return None, ()
        import importlib

        flow = importlib.import_module(
            spec_for(params.phys.system).flow_module
        ).flow
        from dnsjax.geometries.wall_bounded._cylindrical_stepping import (
            ModeColumns,
            column_differences,
        )

        m, q3 = np.array(mode_harmonics(placements), dtype=float).T
        kz = 2.0 * np.pi * q3 / params.geo.lx
        rep = NamedSharding(sharding.mesh, P(None, None, None))

        def put(a: np.ndarray, dtype) -> Array:
            return sharding.distribute(a.reshape(1, -1, 1).astype(dtype), rep)

        ftype = sharding.float_type
        columns = ModeColumns(
            m=put(m, ftype),
            kz=put(kz, ftype),
            kz2=put(kz**2, ftype),
            m_is_even=put((np.mod(m, 2) == 0).astype(float), ftype),
            mean_mask=put(np.zeros_like(m, dtype=bool), bool),
        )
        return column_differences, (columns, flow)

    def _device_cols(self, cols: np.ndarray | None = None) -> Array:
        """Replicate the ``(n_slots, C, Ny)`` kick columns on devices."""
        if cols is None:
            n_c, ny = self._profiles[0].shape[1:]
            cols = np.zeros((self._n_slots, n_c, ny), dtype=complex)
        return sharding.distribute(
            cols.astype(
                np.complex128
                if sharding.complex_type == jnp.complex128
                else np.complex64
            ),
            P(None, None, None),
        )

    def kick(self, state: Array, t: float) -> Array:
        r"""Apply one kick at time *t*; buffer its coefficients.

        Draws `$w \sim \mathcal{CN}(0,1)$` per (mode, channel), adds
        `$\varepsilon \sum_j w_j \mathbf{p}_j$` (+ conjugate partner)
        to every forced mode in one fused scatter, and returns the
        new state (the input is donated).
        """
        draw = self._rng.standard_normal((len(self.modes), self.m, 2))
        # CN(0,1): real/imag ~ N(0, 1/2), so E|w|^2 = 1 per channel.
        # The *coefficients* (not the raw draws) are what the sidecar
        # documents and the record stores -- the SSI estimator's
        # E[w w^H] = I normalization depends on it.
        coeff = (draw[..., 0] + 1j * draw[..., 1]) / np.sqrt(2.0)
        n_c, ny = self._profiles[0].shape[1:]
        cols = np.zeros((self._n_slots, n_c, ny), dtype=complex)
        slot = 0
        for k in range(len(self.modes)):
            prof = self.amplitude * (
                coeff[k] @ self._profiles[k].reshape(self.m, -1)
            ).reshape(n_c, ny)
            cols[slot] = prof
            slot += 1
            if self._partner_slot[k] is not None:
                cols[slot] = np.conj(prof)
                slot += 1
        state = self._inject(state, self._device_cols(cols), *self._carry_args)

        self._rows.append((t, coeff))
        if len(self._rows) >= self.nbuffer:
            self.flush()
        return state

    def flush(self) -> None:
        """Append the buffered coefficient records, durably.

        Main-process write + ``fsync``; all ranks clear the buffer.
        No non-finite scan (host-drawn Gaussians are always finite).
        """
        if not self._rows:
            return
        if sharding.main_device:
            rec = np.zeros(len(self._rows), dtype=self.record_dtype)
            for i, (t, coeff) in enumerate(self._rows):
                rec["t"][i] = t
                rec["w"][i, ..., 0] = coeff.real
                rec["w"][i, ..., 1] = coeff.imag
            with open(self.bin_path, "ab") as f:
                f.write(rec.tobytes())
                f.flush()
                os.fsync(f.fileno())
        self._rows.clear()


class ForceHooks(RunHooks):
    r"""The ``[force]`` section's part in the solver's run loop.

    The section's ``runtime`` factory
    (:class:`~dnsjax.extensions.RunHooks`).  Kicks the state every
    ``it_force`` steps in ``modify`` (when, and why no kick is lost or
    doubled across a resume: the module docstring's "Timing
    conventions").  The coefficient log flushes with the other streams,
    unchecked (:meth:`StochasticForcer.flush`).
    """

    def __init__(self, state: Array, t: float) -> None:
        self.forcer = StochasticForcer(state)

    def modifies(self, it: int) -> bool:
        return it % force_params.it_force == 0

    def modify(self, it: int, state: Array, t: float) -> Array:
        return self.forcer.kick(state, t)

    def flush(self, check: bool) -> str | None:
        self.forcer.flush()
        return None
