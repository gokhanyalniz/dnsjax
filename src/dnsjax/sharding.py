r"""JAX multi-device mesh setup, precision types, and partition specs.

Initialized at import time from the global ``params``.  The singleton
``sharding`` exposes the device mesh, data-type choices, partition specs
for spectral/physical arrays, and convenience helpers (``print``, ``exit``).

Two-axis decomposition
----------------------
The device mesh has shape ``(np0, np1)`` with axes ``"np0"`` and
``"np1"``.

- ``np0`` distributes the wall-normal axis (`$y$` / `$r$`) in
  physical space and the spanwise-wavenumber axis (`$k_z$` / `$m$`)
  in spectral space.
- ``np1`` distributes the spanwise axis (`$z$`) in physical space
  and the streamwise-wavenumber axis (`$k_x$`) in spectral space.
- Each device holds the full wall-normal extent in spectral space,
  so FD solves are unchanged.

When ``np0 == 1`` the ``"np0"`` axis has size 1 and all
partition specs collapse to a 1D decomposition on `$k_x$` / `$z$`.
Which device sits where on the mesh, across nodes included:
:func:`device_grid`.

Array layout convention
-----------------------
Physical arrays have shape

- ``(ny_padded, nz_padded, nx_padded)`` for triply-periodic,
- ``(ny + ny_y_pad, nz_padded, nx_padded)`` for wall-bounded (the
  ``ny_y_pad`` rows round ``ny`` up to a multiple of ``np0``; zero
  where ``np0`` divides it),

with axes ``[y, z, x]``.  ``y`` is sharded by ``np0``, ``z`` by
``np1``, ``x`` is local.

Spectral arrays have shape

- ``(ny-1, nz_spec, nx_spec)`` ``[ky, kz, kx]`` for triply-periodic,
- ``(ny, nz_spec, nx_spec)`` ``[y, kz, kx]`` for wall-bounded.

``kz`` is sharded by ``np0``, ``kx`` by ``np1``, and ``y`` / ``ky``
are local.  ``nz_spec`` and ``nx_spec`` may exceed the true mode
counts (``nz - 1`` and ``nx // 2``) by up to ``np0 - 1`` or
``np1 - 1`` zero-valued padding modes; see :mod:`dnsjax.fft`.

Per-geometry physical meaning of the internal ``[y, z, x]`` axes
(the code keeps the internal names; the flow surface aliases
translate them):

- triply-periodic / Cartesian: ``y`` wall-normal (Cartesian) or
  shear (periodic), ``z`` spanwise, ``x`` streamwise.
- cylindrical / annular: ``y`` = radial ``r``, ``z`` = azimuthal
  ``theta``, ``x`` = axial (public ``z``); so spectral ``kz`` is the
  azimuthal ``m`` (np0) and ``kx`` the axial ``k_z`` (np1).

Velocity components are stored ``(u_x, u_y, u_z)`` (periodic /
Cartesian) and ``(u_z, u_r, u_theta)`` (cylindrical / annular).  This
is (streamwise, wall-normal, spanwise) order for every geometry
except the annulus, whose azimuthal (streamwise) velocity is
component 2 -- the ``annular.py`` docstring covers why.

Design notes
------------
**Warming the MPI communicators.**  XLA's MPI collectives open one
communicator per device group, the first time a program runs a
collective over that group, and refuse unless they are on the thread
that initialized MPI: ``MPI: Communicator requested from a thread that
is not the one MPI was initialized from``.  The error is fatal: the
failed ranks leave the run while the others wait in the collective,
until the teardown bound of an abnormal end
(:mod:`dnsjax.run_status`) lets the launcher end them.  The
inline dispatch :func:`dnsjax.bootstrap._select_cpu_collectives` turns
on keeps a program's launch on the calling thread, not every
collective in it: a program whose input is still being written when it
is dispatched runs on the runtime's own thread pool, and a program's
collectives can run off the launching thread anyway.  The banded
factorization with its cross-device maxima taken inside the same
program (``solvers._factor_checked`` has the history) failed on every
rank of every launch on a ``(2, 2)`` mesh, its inputs ready; on
ARCHER2 the wall-bounded influence-matrix setup program failed on 81
of 128 ranks, once in about 30 launches.  A communicator, once open,
serves any thread and any kind of collective over its group, so
:func:`_warm_communicators` opens each one first, from this thread.
The group of ``jax.experimental.multihost_utils`` -- used by
:meth:`Sharding.any_process`, the snapshot barrier and the closing
memory line -- gathers over every device in id order, on a mesh of its
own, and XLA keys a communicator by the group's devices *in order*:
where :func:`device_grid` keeps the ids' order (one node, or ranks
numbered node by node) that is the whole mesh's group; where it
reorders them (ranks interleaved across nodes) it is another
communicator, opened too.  Those programs read host values, which are
copied at once, so they would open it on this thread anyway; opening
it here does not rest on that.  ``tests/test_mpi_communicators.py``
runs both failing patterns, on one host and on an interleaved two-host
layout.  Over a group nothing opened, a rank may still open its
communicator on the launching thread and then wait there for a peer
that was refused (observed in 5 of 8 four-rank launches with JAX 0.11.2
and Open MPI 5.0.11 on macOS), so one refusal is what its controls ask
for.

**Keeping the communicators alive at exit.**  The mesh is held in
JAX's global state (``jax.set_mesh``) for the life of the process,
which keeps XLA's MPI communicators alive past interpreter teardown.
Without that, a multi-process run on the MPI collectives aborts at
exit (exit 1, though the run completed): JAX finalizes MPI from an
``atexit`` handler, and each communicator released afterwards calls
``MPI_Comm_free``.  The launch's exit code in
``tests/test_mpi_communicators.py`` guards it.

**The device banner.**  The startup banner reports the platform and
kind of the live devices, not the requested ``params.dist.platform``,
so it cannot contradict the hardware (a banner built from the request
would read "1 cpu devices ... cuda:0" for a script leaving the
requested platform at its default while JAX selects a GPU); the
requested platform is shown alongside, so a genuine mismatch stays
visible.  It is rank-gated like every print here, because
``jax.devices()`` is the global list and every rank would otherwise
print the same long line.

**Why not ``jax.device_put``.**  Onto a sharding that spans several
processes, ``jax.device_put`` checks a host value first by gathering
every process's copy onto each
(``jax.experimental.multihost_utils.assert_equal``, unconditional in
JAX 0.12.1), then concatenating the local copy as often to compare.
Measured on two and four processes, each one's peak rises by `$2.125\,W$`
times the array (float64), `$W$` being the process count, and each call
compiles and runs that gather.  On ARCHER2, at 128 processes a node,
the two dense wall-normal derivative matrices at ``ny = 383`` (1.12 MiB
each) took every rank to 1.46 GiB in setup on 4 nodes, the peak of
every layout there; the same law gives about 340 GiB a node on 8, over
the 222 GiB a job step gets.  :meth:`Sharding.distribute` cuts each
device's shard from the process's own copy instead.
"""

import dataclasses
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import numpy as np
from jax import numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from .flows.registry import periodic_systems
from .parameters import (
    padded_res,
    params,
    round_up_padded,
)


class _Unset:
    """Aux-data marker: a dataclass field not assigned yet."""

    def __repr__(self) -> str:
        return "<unset>"


_UNSET = _Unset()


def register_dataclass_pytree[T](cls: type[T]) -> type[T]:
    """Register a dataclass as a JAX pytree.

    All fields except strings, ``None``, and callables become tree
    children (traced / donated / transformed by JAX) -- including plain
    ``int`` / ``float`` fields, which are therefore tracers inside
    ``jit`` and unusable for static slicing (read an array's ``.shape``
    instead).  String, ``None``, and callable fields are stored as
    static aux_data (embedded in the trace as constants).

    A field not assigned yet -- an object part-way through its
    ``__post_init__`` -- flattens to nothing and is left unassigned by
    the unflatten, so a constructor can hand the object it is building
    to a jitted step: the wall-bounded geometries run their
    influence-matrix setup as one program that way (each geometry's
    ``_imm_leaves``), where an eager pass compiles every operation
    separately.  A fully built object is unaffected, and reading an
    unassigned field inside the step still raises ``AttributeError``.

    Why every array-carrying object is one: a global (multi-device)
    array reaches a jitted function as an argument, never through a
    closure or ``static_argnames``.  A baked-in global is legal in one
    process and fails at trace time in two (``Closing over jax.Array
    that spans non-addressable (non process local) devices``), and an
    outer ``jit`` around a function that hands module globals to an
    inner ``jit`` bakes them in all the same.  Only a real
    multi-process run catches a slip: the ``*-mpi-pad`` rows of
    ``tests/test_random_smoke.py``.

    Used by the geometry base dataclasses (``TriplyPeriodicFlow``,
    ``CartesianFlow``, ``CylindricalFlow``, ``AnnularFlow``), their
    flow subclasses, the geometry-specific ``Fourier`` classes and the
    solver dataclasses (``DenseJAXSolver``,
    ``PerModeBandedPallasOperator``).

    Only ``dataclasses.fields`` are visited, so methods and
    ``ClassVar``s add nothing to the tree -- which is what lets a flow
    carry an adapter surface as methods at zero memory cost.
    """

    def _tree_flatten(obj: T) -> tuple[tuple[object, ...], dict[str, object]]:
        children: list[object] = []
        aux_data: dict[str, object] = {}
        for f in dataclasses.fields(cls):
            val = getattr(obj, f.name, _UNSET)
            if val is _UNSET:
                aux_data[f.name] = _UNSET
            elif (
                isinstance(val, (str, type(None)))
                or callable(val)
                and not isinstance(val, (jax.Array, jnp.ndarray))
            ):
                aux_data[f.name] = val
            else:
                children.append(val)
                aux_data[f.name] = True
        return (tuple(children), aux_data)

    def _tree_unflatten(
        aux_data: dict[str, object], children: tuple[object, ...]
    ) -> T:
        obj = object.__new__(cls)
        child_idx = 0
        for f in dataclasses.fields(cls):
            val_or_flag = aux_data.get(f.name)
            if val_or_flag is _UNSET:
                continue
            if val_or_flag is True:
                setattr(obj, f.name, children[child_idx])
                child_idx += 1
            else:
                setattr(obj, f.name, val_or_flag)
        return obj

    jax.tree_util.register_pytree_node(cls, _tree_flatten, _tree_unflatten)
    return cls


def _node(device: object) -> int:
    """A device's node: its ``slice_index``, 0 where it has none."""
    return getattr(device, "slice_index", 0)


def device_grid(
    devices: Sequence[jax.Device], np0: int, np1: int
) -> np.ndarray:
    r"""The ``(np0, np1)`` array of *devices* the mesh is laid out on.

    Row-major over the devices ordered by node, then by id.  The node is
    the device's ``slice_index``, which the distributed runtime assigns
    one per host, telling hosts apart by their boot id
    (``/proc/sys/kernel/random/boot_id``); a device carrying none (a
    lone CPU process's) counts as node 0.  On one node this is
    ``jax.make_mesh``'s own CPU and GPU layout (device ids, which group
    a multi-process run's devices by rank).  The mesh is not built *by*
    ``make_mesh`` because that refuses any device set spanning several
    slices -- its placement models a single TPU slice -- which is every
    multi-node launch.

    Ordering by node first keeps each node's devices contiguous whatever
    order the launcher numbers the ranks in.  With ``np1`` dividing the
    devices per node, every ``np1`` group (a row) lies on one node; with
    ``np1`` a multiple of it, every group spans whole nodes.  Those are
    the layouts the ``Distribution`` docstring's rule for a run across
    nodes produces, and on them this is JAX's
    ``create_hybrid_device_mesh``, without needing a per-node shape and
    without refusing nodes that hold unequal device counts.
    """
    ordered = sorted(devices, key=lambda d: (_node(d), d.id))
    return np.asarray(ordered, dtype=object).reshape(np0, np1)


def node_spans(grid: np.ndarray) -> tuple[int, int, int]:
    """Nodes *grid* covers, and the most any ``np0`` / ``np1`` group spans.

    A ``np0`` group is a column of the grid, a ``np1`` group a row; the
    node is the one :func:`device_grid` orders by.
    """
    node = np.vectorize(_node, otypes=[int])(grid)

    def widest(groups: np.ndarray) -> int:
        return max(len(set(group)) for group in groups)

    return len(set(node.flat)), widest(node.T), widest(node)


def _warm_communicators(mesh: Mesh) -> None:
    r"""Open every MPI communicator *mesh* needs, now, on this thread.

    One small ``psum`` per group the solver's collectives use runs
    here, before any other program: the whole mesh (which a
    ``ppermute`` along either axis also uses) and, when both axes
    exceed 1, each ``np0`` group and each ``np1`` group (otherwise the
    one non-trivial axis's group is the whole mesh); plus the
    process-ordered group of ``jax.experimental.multihost_utils`` when
    :func:`device_grid` reorders the device ids.  Each runs on a ready
    input and is waited for, so it cannot itself leave this thread.
    Only multi-process CPU runs on the MPI collectives need it: XLA
    opens a communicator on first use and refuses off the thread that
    initialized MPI, which kills and hangs the run (Design notes:
    "Warming the MPI communicators").
    """
    if (
        jax.process_count() == 1
        or mesh.devices.flat[0].platform != "cpu"
        or jax.config.jax_cpu_collectives_implementation != "mpi"
    ):
        return
    groups: list[tuple[str, ...]] = [("np0", "np1")]
    if min(mesh.devices.shape) > 1:
        groups += [("np0",), ("np1",)]
    _open_groups(mesh, groups)
    devices = jax.devices()
    if [d.id for d in devices] != [d.id for d in mesh.devices.flat]:
        # multihost_utils' own mesh, built as it builds it.
        by_process = Mesh(
            np.asarray(devices, dtype=object).reshape(
                jax.process_count(), jax.local_device_count()
            ),
            ("processes", "local_devices"),
            axis_types=(AxisType.Explicit, AxisType.Explicit),
        )
        _open_groups(by_process, [("processes",)])


def _open_groups(mesh: Mesh, groups: list[tuple[str, ...]]) -> None:
    """Run one small ``psum`` over each of *groups*, axes of *mesh*.

    On an input made ready first, and each waited for, so every one
    runs on this thread (:func:`_warm_communicators`).
    """
    shape = mesh.devices.shape
    spec = P(*mesh.axis_names)
    ones = jax.make_array_from_callback(
        shape,
        NamedSharding(mesh, spec),
        lambda index: np.ones(shape, np.float32)[index],
    )
    ones.block_until_ready()
    with jax.set_mesh(mesh):
        for axes in groups:
            warm = jax.jit(
                jax.shard_map(
                    lambda block, axes=axes: jax.lax.psum(block, axes),
                    mesh=mesh,
                    in_specs=spec,
                    out_specs=spec,
                )
            )
            warm(ones).block_until_ready()


@dataclass
class Sharding:
    r"""Device mesh, precision, partition specs, and array shapes.

    All class-level attributes are computed eagerly at dataclass
    definition time, so this acts as a module-level singleton once
    ``sharding = Sharding()`` is executed.

    Auto-padding
    ~~~~~~~~~~~~
    When the spectral mode count (``nz - 1`` for `$k_z$` or ``nx // 2``
    for `$k_x$`) is not evenly divisible by the corresponding mesh axis
    (``np0`` or ``np1``), the dimension is padded to the next multiple
    with zero-valued (physics-neutral) padding modes.  The padding
    amount is stored in ``nz_spec_pad`` and ``nx_spec_pad``; the total
    stored mode count in ``nz_spec`` and ``nx_spec``.  Padding and
    stripping are handled inside :mod:`dnsjax.fft`.

    For the physical `$y$` axis (sharded by ``np0``): for wall-bounded
    flows, ``ny_y_pad`` zero rows are appended before the
    `$y \leftrightarrow k_z$` reshard and stripped afterwards
    (analogous to spectral padding, handled in :mod:`dnsjax.fft`).  The
    padded physical sizes -- ``nz_padded`` (sharded by ``np1``) and,
    for periodic flows, ``ny_padded`` (sharded by ``np0``) -- are
    rounded up for mesh divisibility by ``padded_res.apply_rounding``:
    normally already done by ``set_padded_resolution``, re-applied here,
    idempotently, for entry points that set ``params.dist`` after (or
    without) calling it.  Every recorded adjustment is printed once on
    the main process, so no padding is ever silent.
    """

    np0: int = params.dist.np0
    np1: int = params.dist.np1
    n_devices: int = params.dist.np0 * params.dist.np1
    main_device: bool = bool(jax.process_index() == 0)

    devices = jax.devices()
    n_devices_reported: int = len(devices)
    if n_devices_reported != n_devices:
        if main_device:
            print(
                f"# of devices visible ({n_devices_reported}) "
                f"is not equal to np0*np1 = {n_devices}.",
                flush=True,
            )
        sys.exit(1)

    # The banner reports the live devices beside the requested
    # platform (Design notes: "The device banner").  ``Device.platform``
    # is 'cpu'/'gpu'/'tpu' ('gpu' for a CUDA device); the device reprs
    # and ``device_kind`` name the concrete hardware.
    actual_platform: str = devices[0].platform if devices else "?"
    device_kind: str = (
        getattr(devices[0], "device_kind", "?") if devices else "?"
    )
    if main_device:
        print(
            f"Working with {n_devices} '{actual_platform}' device(s) "
            f"[{device_kind}] (requested platform "
            f"'{params.dist.platform}', np0={np0}, np1={np1}):",
            *devices,
            flush=True,
        )

    # ── 2D device mesh ────────────────────────────────────────
    mesh = Mesh(
        device_grid(devices, np0, np1),
        axis_names=("np0", "np1"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    # Set globally for the life of the process, which also keeps the
    # MPI communicators alive at exit (Design notes).
    jax.set_mesh(mesh)
    _warm_communicators(mesh)
    # Across nodes, say how the grid lies on them: a group spanning
    # nodes runs its exchange over the network.
    n_nodes, _span0, _span1 = node_spans(mesh.devices)
    if n_nodes > 1 and main_device:
        print(
            f"Device grid on {n_nodes} nodes: each np0 group spans up to "
            f"{_span0}, each np1 group up to {_span1}.",
            flush=True,
        )

    # Axis-name helpers: None for a size-1 axis, so that P(a0, ...) becomes
    # P(None, ...) = replicated, avoiding any size-1 collective overhead.
    a0: str | None = "np0" if np0 > 1 else None
    a1: str | None = "np1" if np1 > 1 else None

    # ── Physical y-axis padding (auto) ──────────────────────────
    _is_periodic: bool = params.phys.system in periodic_systems

    ny_y_pad: int = 0
    if not _is_periodic and np0 > 1 and params.res.ny % np0 != 0:
        _ny_phys: int = round_up_padded(params.res.ny, np0)
        ny_y_pad = _ny_phys - params.res.ny
        if main_device:
            print(
                f"Physical y padded from {params.res.ny} to "
                f"{_ny_phys} (+{ny_y_pad} zeros) for np0 "
                f"divisibility.",
                flush=True,
            )

    # ── Padded physical sizes (divisibility rounding) ───────────
    # Re-applied, then reported (the docstring, "Auto-padding").
    padded_res.apply_rounding(params)
    if main_device:
        for _note in padded_res.notes:
            print(_note, flush=True)

    # ── Spectral mode counts (auto-padded for divisibility) ───
    nz_spec: int = round_up_padded(params.res.nz - 1, np0)
    nx_spec: int = round_up_padded(params.res.nx // 2, np1)
    nz_spec_pad: int = nz_spec - (params.res.nz - 1)
    nx_spec_pad: int = nx_spec - (params.res.nx // 2)

    if nz_spec_pad and main_device:
        print(
            f"Spectral kz padded from {params.res.nz - 1} to "
            f"{nz_spec} modes (+{nz_spec_pad} zeros) for np0 "
            f"divisibility.",
            flush=True,
        )
    if nx_spec_pad and main_device:
        print(
            f"Spectral kx padded from {params.res.nx // 2} to "
            f"{nx_spec} modes (+{nx_spec_pad} zeros) for np1 "
            f"divisibility.",
            flush=True,
        )

    # ── FFT-internal partition specs ──────────────────────────
    # Three stages of the FFT pipeline in [y, z/kz, x/kx] order:
    #   phys:  [y_np0, z_np1, x]      P(a0, a1, None)
    #   mid:   [y_np0, z,     kx_np1] P(a0, None, a1)
    #   spec:  [y,     kz_np0, kx_np1] P(None, a0, a1)
    _fft_phys_scalar_shard = P(a0, a1, None)
    _fft_mid_scalar_shard = P(a0, None, a1)
    _fft_spec_scalar_shard = P(None, a0, a1)

    # ── Spectral partition specs ──────────────────────────────
    # Spectral layout [ky, kz, kx] (periodic) or [y, kz, kx]
    # (wall-bounded): the leading axis is fully local either way,
    # kz by np0, kx by np1.
    spec_vector_shard = P(None, None, a0, a1)
    spec_scalar_shard = P(None, a0, a1)

    # ── Physical partition specs ──────────────────────────────
    # [C, y, z, x]: y by np0, z by np1, x fully local.
    phys_vector_shard = P(None, a0, a1, None)

    no_shard = P(None)

    # ── IMM partition specs (wall-bounded) ────────────────────
    # Leading spectral axes [kz, kx, ...]:
    spec_imm_corr_shard = NamedSharding(mesh, P(a0, a1, None))

    # ── Precision ─────────────────────────────────────────────
    if params.res.double_precision:
        float_type = jnp.float64
        complex_type = jnp.complex128
    else:
        float_type = jnp.float32
        complex_type = jnp.complex64

    # ── Array shapes ──────────────────────────────────────────
    if _is_periodic:
        # Spectral [ky, kz, kx] — ky is unpadded (not sharded).
        spec_shape: tuple[int, ...] = (
            params.res.ny - 1,
            nz_spec,
            nx_spec,
        )
        # Physical [y, z, x]
        phys_shape: tuple[int, ...] = (
            padded_res.ny_padded,
            padded_res.nz_padded,
            padded_res.nx_padded,
        )
        vector_mean_mode: tuple[slice, ...] = tuple(
            [slice(None)] + [slice(0, 1)] * 3
        )
        scalar_mean_mode: tuple[slice, ...] = tuple([slice(0, 1)] * 3)
    else:
        # Spectral [y, kz, kx] — y is unpadded (not sharded).
        spec_shape = (
            params.res.ny,
            nz_spec,
            nx_spec,
        )
        # Physical [y, z, x]
        phys_shape = (
            params.res.ny,
            padded_res.nz_padded,
            padded_res.nx_padded,
        )
        vector_mean_mode: tuple[slice, ...] = tuple(
            [slice(None)] * 2 + [slice(0, 1)] * 2
        )
        scalar_mean_mode: tuple[slice, ...] = tuple(
            [slice(None)] + [slice(0, 1)] * 2
        )

    def exit(self, code: int = 1) -> None:
        """Terminate all processes."""
        sys.exit(code)

    def print(self, *args: object, **kwargs: object) -> None:
        """Print only on the main device (process index 0)."""
        if self.main_device:
            print(*args, **kwargs, flush=True)

    def distribute(self, host: object, spec: P | NamedSharding) -> jax.Array:
        r"""Place *host*, which every process holds alike, on the mesh.

        Returns the global array of sharding *spec* (a ``PartitionSpec``
        on :attr:`mesh`, or a ``NamedSharding``), each device's shard cut
        from this process's own copy of *host* -- a NumPy array, or
        anything ``np.asarray`` takes.  Every process must pass the same
        values; dnsjax builds them from the same parameters, and nothing
        here checks that they agree.

        Not ``jax.device_put``, which onto a multi-process sharding
        first gathers every process's copy onto each, raising every
        process's peak by about twice the array times the process count
        (Design notes: "Why not jax.device_put").
        """
        host = np.asarray(host)
        if not isinstance(spec, NamedSharding):
            spec = NamedSharding(self.mesh, spec)
        return jax.make_array_from_callback(
            host.shape, spec, lambda index: host[index]
        )

    def any_process(self, flag: bool) -> bool:
        """*flag* OR-ed over the processes: one answer on every process.

        A host-side decision that can come out differently on
        different processes -- a wall-clock budget, each process
        reading its own clock -- goes through here, or the processes
        part ways: some leave a loop of collectives while the rest
        enter one more round of them, and all of them wait forever.  A
        collective on a multi-process run, so every process must call
        it at the same point; free on a single process.
        """
        return self.any_process_each((flag,))[0]

    def any_process_each(self, flags: Sequence[bool]) -> tuple[bool, ...]:
        """Each of *flags* OR-ed over the processes, in one collective.

        :meth:`any_process` for several decisions at once (the stop
        poll's wall-clock budget and stop request,
        :meth:`dnsjax.run_status.RunStatus.stop_flags`): one gather of
        an ``int32`` vector rather than one per flag.  The same
        contract: every process calls it at the same point, with the
        same number of flags.
        """
        if jax.process_count() == 1:
            return tuple(bool(f) for f in flags)
        from jax.experimental.multihost_utils import process_allgather

        rows = np.asarray(process_allgather(np.asarray(flags, np.int32)))
        return tuple(bool(v) for v in rows.reshape(-1, len(flags)).any(0))


sharding: Sharding = Sharding()
