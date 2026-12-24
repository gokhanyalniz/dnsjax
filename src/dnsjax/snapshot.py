r"""Snapshot save/load for simulation checkpointing.

A snapshot is a **single uncompressed tar archive** wrapping a
zarr3 store plus a JSON metadata member::

    snapshot.tar                 (uncompressed tar; format_version 6)
      _dnsjax_meta.json          plain JSON metadata
      _dnsjax_stats.json         plain JSON stats (optional)
      state/zarr.json            zarr3 array metadata
      state/c/0/0/0/0            component 0 chunk: raw LE complex
      state/c/1/0/0/0            component 1 chunk
      state/c/2/0/0/0            component 2 chunk
      carry/zarr.json            (optional) solver-carried fields
      carry/c/0/0/0/0            ... one chunk per carried field

The spectral state is stored as **per-component zarr3 chunks** (one
chunk per state component), each **byte-identical to the solver's
in-memory spectral layout** at true (unpadded) mode counts -- no
transpose exists between memory and disk.  Zero-valued padding modes
added for 2D mesh divisibility are stripped on save and re-introduced
on load.  Because each chunk holds the full mode range, a snapshot
can be resumed at **any** ``(np0, np1)`` configuration (np-agnostic).

Because the tar is uncompressed and each chunk is stored
contiguously, the archive is readable with standard tools and no
dnsjax: ``tar xf snapshot.tar`` yields a directory whose ``state/``
is a valid zarr3 store (open with zarr-python or TensorStore), with
``_dnsjax_meta.json`` describing the axis interpretation.  Worst
case (no zarr library) each chunk is raw little-endian complex with
shape/dtype from ``state/zarr.json`` -- ``numpy.fromfile`` plus a
reshape.

On-disk layout
--------------
Per component, in the :mod:`dnsjax.sharding` spectral layout:

===============  =======================  ================
family           component shape          axes
===============  =======================  ================
wall-bounded     ``(ny, nz-1, nx//2)``    ``(y,  kz, kx)``
triply-periodic  ``(ny-1, nz-1, nx//2)``  ``(ky, kz, kx)``
===============  =======================  ================

`$k_x$` (the real-FFT axis, Nyquist omitted) is innermost; the
wall-normal / `$k_y$` axis is outermost.  The components are the
physical ones in every family (cylindrical/annular `$u_r$`,
`$u_\theta$`, and any further component a flow stores): the caller
converts the solver's decoupled `$u_\pm$` / spin working basis, so
these functions stay basis-agnostic.

I/O granularity and memory
--------------------------
Every transfer is one C-contiguous **slab**: a device's whole range of
the chunk's slowest axis, for one component.  The chunk is the
C-ordered global array ``(A, kz, kx)`` (``A`` = the wall-normal /
`$k_y$` axis), and the solver layout shards its two *fastest* axes
(`$k_z$` by ``np0``, `$k_x$` by ``np1``), which fragments a device's
bytes into ``local_kx``-element pieces
(Design notes: "Why an I/O layout").

So the state is resharded once per save onto an **I/O layout**
(:func:`_io_spec`) that cuts ``A`` instead: each device takes a
contiguous slab of ``A`` and holds `$k_z$`/`$k_x$` whole, and its bytes
become one contiguous range per component -- at most
``n_components * ndev`` transfers of tens of MiB (a device whose slab is
empty makes none).  That bound holds on **every** mesh because
the reshard also trims the solver layout's divisibility padding: the
I/O buffer carries the *true* mode counts, so it **is** the device's
byte range rather than a padded superset of it
(:func:`_to_io_layout_core`, :func:`_io_local_shape`).  Reads take the
mirror path (read the slabs, reshard back).  The cost is one exchange
per save/load -- **one jitted program**, routed one mesh axis at a
time (:func:`_via_mid`) -- plus a transient second copy of the state,
distributed one local shard per device.  A single-device mesh already
*is* the I/O layout and pays neither.

**Extra memory per device by I/O engine** (beyond the resident
state):

=======================  ===============  =====================
engine                   GPU extra        host extra
=======================  ===============  =====================
GDS (write and read)     one local shard  --
Host + cupy (w and r)    one local shard  one slab (a component
                                          of a shard)
Host, no cupy (w and r)  one local shard  one shard
=======================  ===============  =====================

The "one local shard" column is the reshard's transient second copy,
which every engine pays (none on a single-device mesh).  The padding
trim inside the reshard adds nothing in the usual case -- it replaces
the leading-axis pad's buffer -- and costs a second such transient only
when the device count divides ``A`` exactly *and* a mode axis is
padded.

I/O engine
----------
Data is written and read with **raw offset I/O** on both backends
(TensorStore writes at chunk granularity, so per-device sub-range
writes to a shared chunk would race / read-modify-write).  Process
0 lays out the whole archive once -- the tar headers plus
sparse-reserved (zero-filled) component data regions -- and every
device then writes its disjoint byte ranges directly into the one
file at ``component_offset + within_component_offset``.  That
layout is built under a ``.partial`` name and renamed once every
write has landed (:data:`_PARTIAL_SUFFIX`), because until then the
file is a valid archive full of zeros.  The component base offsets
are the tar members' ``offset_data``, read back via ``tarfile`` by
process 0 alone and broadcast, so a device whose slab is empty never
touches the file: 512-aligned (a tar block) but not generally
4096-aligned (Design notes: "cuFile alignment").  Every write is
``fsync``-ed before the rename, and a step that fails with a
transient filesystem error is retried after a pause (Design notes:
"Retrying an archive write").  TensorStore is used only to generate
the ``zarr.json`` bytes (in a throwaway temporary directory);
compression is never used (it would break random-access streaming).

- **GDS** (NVIDIA GPUDirect Storage): when ``kvikio``, ``cupy`` and
  the nvidia-fs driver are usable (:func:`_gds_available`), slabs move
  directly between GPU memory and disk; untested with that driver
  loaded.
- **Host + cupy** (NVIDIA GPU, no GDS): slabs are transferred one
  at a time with ``cupy.asnumpy`` (write) or ``cupy.ndarray.set``
  (read).
- **Host, no cupy** (CPU runs, non-NVIDIA GPUs): the full shard
  is copied between device and host at once with ``np.asarray``
  (write) or ``jax.device_put`` (read).

Write modes (``params.outs.snapshot_write_mode``):

- ``"concurrent"`` (default): all processes write their disjoint
  byte ranges at once.  Fast, and safe on POSIX/parallel
  filesystems.
- ``"serial"``: rank-ordered (token-passing) writes, one process
  at a time, for filesystems such as NFS where concurrent writes
  can corrupt data.  No effect for single-process runs.

Metadata and versioning
-----------------------
The ``_dnsjax_meta.json`` member embeds ``t``, ``it``, ``isnap`` (the
snapshot-lineage index this file was written with), the global (true,
unpadded) ``native_shape`` -- which **is** the on-disk array shape,
the per-component chunk shape being ``native_shape[1:]`` --
``wall_normal_grid`` (the wall-normal grid points as a float array
for wall-bounded flows, ``None`` for periodic), and the
flow-relevant, public-named, resolved parameter dump
(:func:`dnsjax.param_surface.recorded_params_dump`) for resume
validation.  It is read with the standard library (no JAX) via
:mod:`dnsjax.snapshot_meta`, shared with
:func:`dnsjax.parameters.read_snapshot_params`; a snapshot of a format
version below 6 is rejected there
(:func:`dnsjax.snapshot_meta.read_snapshot_meta`), never translated.

When stats are supplied, an optional ``_dnsjax_stats.json`` member
holds the state's physical diagnostics (the ``get_stats`` dict as
``{name: value}``); readers that do not need it ignore it.

Solver-carried fields (optional ``carry/``)
-------------------------------------------
A second zarr3 array beside ``state``, in the same native layout and
per-component chunking, holds state the **solver** carries beyond the
velocity.  The metadata key ``carried`` names its fields, in order:

- under ``step.scheme = "cnab2"``, the nonlinear term of the step
  before the state (``previous_nonlinear_{i}``, one per component, in
  the solver basis), which the scheme's Adams-Bashforth part weights by
  that step's size, the key ``previous_dt``;
- on the pipe family under its default scheme, the two spin-quad
  difference halves it evolves rather than re-derives (``d_phi``,
  ``d_omega``; ``_cylindrical_stepping._imm_iteration_vw``).

They are solver-internal: the stored state is the physical velocity,
and nothing outside the solver's resume reads ``carry/``.  With it a
resumed run continues its trajectory to round-off.  Without it -- an
initial condition, an older snapshot, one a script rewrote, or
``outs.snapshot_embed_carry = False`` -- the resume starts without a
history, by one ``iterative-cn`` step (``TimeStepping``), and re-derives
the pipe's two fields from the velocity, a one-off truncation-sized
change.  So does a resume that changes any trajectory-defining parameter
(``__main__``): the stored fields belong to the trajectory they were
evolved on, and a re-grid or an index-preserving ``geo.lz`` / ``geo.m0``
change would pair them with a velocity whose modes now mean something
else.  The history also belongs to the ``step.implicit_mean_coupling``
it was formed under, since that decides which terms it holds.  A changed
``step.dt`` keeps it: the first step weights it by the ratio of the two.

Resolution changes at load
--------------------------
A resume may change **any** resolution axis.  The per-device slabs are
sized and offset from the stored ``native_shape``, and
:func:`_from_io_layout_core` then regrids each axis on the layout
where that axis is local, at no extra collective: the real-FFT
`$k_x$` half axis by a plain truncate-or-append, the wrap-ordered
`$k_z$` (and, for the periodic family, the leading `$k_y$`) by
:func:`_resize_wrapped_axis`, which inserts or drops modes at the
high-`$|k|$` end so every surviving mode keeps its wavenumber and the
`$k_x = 0$` plane stays Hermitian-symmetric.  The wall-bounded leading
axis is the FD wall-normal one and is left at the stored length for
:func:`regrid_if_needed`.  Wavenumbers are **not** re-interpreted: a
`$L_x$` / `$L_z$` change alongside a mode change rescales
`$k = 2\pi q / L$` for the survivors too.

Design notes
------------
Measurements and rejected alternatives: ``docs/design/runs-and-snapshots.md``.
"""

import errno
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from .flows.registry import periodic_systems
from .parameters import derived_params, params
from .sharding import sharding
from .snapshot_meta import (
    checkpoint_refusal,
    git_hash,
    read_snapshot_meta,
    snapshot_carry_offsets,
    snapshot_component_offsets,
    snapshot_pressure_offsets,
)


class SnapshotMismatchError(Exception):
    """Snapshot parameters conflict with current config."""


#: Suffix of the file a snapshot is built in before it is renamed
#: into place (``os.replace``, atomic within a filesystem).  The
#: archive is laid out full-length with **zero-filled** component
#: regions and only then filled in, and zeros are a legal state: an
#: interrupted save under the final name would load without complaint,
#: blank wherever the writes did not reach.  A killed job therefore
#: leaves a ``.partial`` beside the last good snapshot, outside every
#: ``*.tar`` glob (so nothing that selects snapshots by name loads a
#: half-written one), for one metadata operation per save.
_PARTIAL_SUFFIX = ".partial"


# ── Runtime detection ─────────────────────────────────────


#: The GDS kernel driver's procfs entry.  It ships with the GDS
#: package and is required for any real GPUDirect transfer.
_NVFS_STATS = Path("/proc/driver/nvidia-fs/stats")


@cache
def _gds_available() -> bool:
    """True when kvikIO + GDS can transfer GPU buffers.

    Four things must hold (Design notes: "Detecting GDS"):

    - **kvikIO imports.**  ``kvikio.defaults`` is a *submodule*, not
      an attribute of the package, so the submodule itself is bound
      (``import kvikio.defaults as ...``, a ``sys.modules`` lookup).
    - **The nvidia-fs driver is loaded.**  Without it kvikIO still
      imports and accepts every call, servicing them through its
      *compat* shim, which is not GDS and is slower than the host
      path.  ``AUTO`` -- the default compat mode -- is exactly the case
      that would otherwise be mistaken for "GDS is on".
    - **Compat mode is not explicitly ``ON``.**
      ``defaults.get("compat_mode")`` returns a ``CompatMode`` enum
      (``OFF`` / ``ON`` / ``AUTO``), not a bool; a bare truth test
      would read ``AUTO`` as "compat" and demote every run.  Compare
      against the enum member.
    - **cupy imports.**  Both GDS engines wrap their device buffers
      with it; without cupy, answering "GDS" would turn the run's first
      snapshot into an ``ImportError`` instead of a fallback.

    Cached: the answer cannot change within a process, and the
    rejection line would otherwise print on every snapshot.
    """
    try:
        import cupy  # noqa: F401  the GDS engines' buffer wrapper
        import kvikio.defaults as kvikio_defaults
    except ImportError:
        return False
    if not _NVFS_STATS.exists():
        sharding.print(
            "Snapshot: kvikIO is installed but nvidia-fs is not loaded, "
            "so it would run its compat shim rather than GDS; using the "
            "host path."
        )
        return False
    try:
        mode = kvikio_defaults.get("compat_mode")
        available = mode is not type(mode).ON
    except (AttributeError, KeyError, TypeError) as exc:  # API moved
        sharding.print(
            f"Snapshot: kvikIO present but its compat-mode setting is "
            f"unreadable ({exc}); using the host path."
        )
        return False
    if not available:
        sharding.print(
            f"Snapshot: kvikIO compat mode is {mode!r}; using the host "
            "path (set KVIKIO_COMPAT_MODE=off or =auto for GDS)"
        )
    return available


def _require_dense(vec) -> None:
    """Reject a non-C-contiguous device view before it is written.

    The slab each device transfers is a leading-axis prefix slice,
    contiguous only if the array it slices is dense row-major.  kvikIO
    reads ``__cuda_array_interface__`` and cupy's dlpack import honours
    whatever strides it is handed, so a non-default XLA layout would
    transfer the *wrong bytes* with no error: silent corruption of a
    snapshot, the one artefact a run cannot reconstruct.  The check is
    cheap and turns that into a crash.
    """
    if not vec.flags.c_contiguous:
        raise ValueError(
            "snapshot I/O requires a dense row-major device buffer, "
            f"got strides {vec.strides} for shape {vec.shape}; the "
            "slab offsets assume C-contiguous storage."
        )


def _cuda_ordinal(device) -> int:
    """CUDA ordinal backing a JAX device.

    ``jax.local_devices()`` order is not guaranteed to be the CUDA
    ordinal order, and the read engines allocate cupy buffers whose
    byte ranges were computed from the *JAX* device, so the two are
    tied explicitly: by ``local_hardware_id``, else by ``id`` on
    backends that do not expose it.
    """
    ordinal = getattr(device, "local_hardware_id", None)
    return int(ordinal if ordinal is not None else device.id)


def _is_periodic() -> bool:
    return params.phys.system in periodic_systems


def _kz_true() -> int:
    """True `$k_z$` mode count (unpadded)."""
    return params.res.nz - 1


def _kx_true() -> int:
    """True `$k_x$` mode count (unpadded)."""
    return params.res.nx // 2


def _true_spec_shape() -> tuple[int, ...]:
    """Unpadded spectral shape (what goes on disk)."""
    if _is_periodic():
        return (params.res.ny - 1, _kz_true(), _kx_true())
    return (params.res.ny, _kz_true(), _kx_true())


def _device_ranges(
    flat_idx: int,
) -> tuple[int, int, int, int]:
    r"""True `$k_z$` and `$k_x$` ranges for a device.

    Parameters
    ----------
    flat_idx:
        Flat index in ``mesh.devices.flat`` (row-major,
        ``i0 * np1 + i1``).

    Returns
    -------
    kz_start:
        First true `$k_z$` mode owned by the device.
    local_kz_true:
        Number of true `$k_z$` modes (may be fewer than
        the padded count on the last np0-block device).
    kx_start:
        First true `$k_x$` mode owned by the device.
    local_kx_true:
        Number of true `$k_x$` modes.
    """
    i0 = flat_idx // sharding.np1
    i1 = flat_idx % sharding.np1
    local_kz_pad = sharding.nz_spec // sharding.np0
    kz_start = i0 * local_kz_pad
    kz_true = _kz_true()
    local_kz_true = max(0, min(kz_start + local_kz_pad, kz_true) - kz_start)
    local_kx_pad = sharding.nx_spec // sharding.np1
    kx_start = i1 * local_kx_pad
    kx_true = _kx_true()
    local_kx_true = max(0, min(kx_start + local_kx_pad, kx_true) - kx_start)
    return kz_start, local_kz_true, kx_start, local_kx_true


# ── The I/O layout and its slabs ──────────────────────────


def _n_devices() -> int:
    """Devices in the mesh (``np0 * np1``)."""
    return sharding.np0 * sharding.np1


def _io_spec():
    r"""Partition spec of the snapshot **I/O layout**.

    It splits the leading, *slowest*-varying axis of the stored chunk
    ``(A, kz_true, kx_true)`` (the wall-normal `$y$` / `$k_y$` axis,
    unsharded in the solver layout) across every device and keeps
    `$k_z$` and `$k_x$` whole at the true mode counts
    (:func:`_to_io_layout_core` trims the padding), so each device's
    bytes are one contiguous file range per component.
    :func:`_to_io_layout` reshards onto it once per save and
    :func:`load_snapshot` back after the read
    (module docstring, "I/O granularity and memory").
    """
    axes = tuple(a for a in (sharding.a0, sharding.a1) if a is not None)
    # ``(a0, a1)`` splits the axis a0-major, so the slab index is the
    # row-major flat mesh index ``i0 * np1 + i1`` that
    # :func:`_shard_device_index` reports.
    return P(None, axes or None, None, None)


def _a_local(a_true: int, ndev: int) -> int:
    """Padded per-device extent of the leading axis (ceil division).

    ``a_true`` is rarely divisible by the device count (wall-normal
    grids are odd), and a :class:`NamedSharding` cannot split an axis
    unevenly -- so the array is zero-padded to ``_a_local * ndev``
    before resharding and the trailing rows are never written
    or read (:func:`_a_ranges` clamps to ``a_true``).
    """
    return -(-a_true // ndev)


def _a_ranges(flat_idx: int, a_true: int, ndev: int) -> tuple[int, int]:
    """``(a_start, n_rows)`` of the leading-axis slab of a device.

    The ranges tile ``[0, a_true)`` exactly.  ``n_rows`` is 0 for a
    device whose slab is entirely padding, which happens whenever
    ``a_true <= (ndev - 1) * _a_local`` -- e.g. 5 rows over 4 devices.
    """
    a_local = _a_local(a_true, ndev)
    a_start = flat_idx * a_local
    return a_start, max(0, min(a_start + a_local, a_true) - a_start)


def _io_local_shape(
    a_true: int, kz_true: int, kx_true: int, n_comp: int | None = None
) -> tuple[int, ...]:
    r"""Per-device buffer shape in the I/O layout.

    The leading axis is this device's (padded) slab; `$k_z$` and
    `$k_x$` are whole and at the **true** mode counts, the solver
    layout's divisibility padding trimmed inside the reshard
    (:func:`_to_io_layout_core`).  So the buffer *is* the device's byte
    range in the file: one contiguous slab per component, whatever the
    mesh pads.

    The mode counts are passed in rather than read from ``params``
    because a read's are the **stored** ones, which a resolution-change
    resume leaves differing from the current run's: the buffer has to
    match the file (the offsets come from the same stored
    ``native_shape``), and :func:`_from_io_layout_core` regrids the
    modes afterwards.  A save's are the counts the file stores
    (:func:`_to_io_layout_core`).  *n_comp* is the component count of
    the array being moved: the state's by default, the carried fields'
    for the ``carry/`` member.
    """
    return (
        _n_components() if n_comp is None else n_comp,
        _a_local(a_true, _n_devices()),
        kz_true,
        kx_true,
    )


def _a_offset(a_start: int, kz_true: int, kx_true: int) -> int:
    r"""First element index of a leading-axis slab in a component chunk.

    The chunk is the C-ordered ``(A, kz_true, kx_true)`` global array
    and a device owns whole `$(k_z, k_x)$` planes at the true mode
    counts, so its slab is the single contiguous element range
    ``[off, off + na * kz_true * kx_true)`` starting here -- the same
    range in the file and in the local buffer, in the same order.  The
    one place the arithmetic is written down; ``native_shape``, the
    shape it is derived from, is cross-checked against the chunks in
    :func:`dnsjax.snapshot_meta.snapshot_component_offsets`.
    """
    return a_start * kz_true * kx_true


def _trim_axis(state: Array, axis: int, n_true: int) -> Array:
    """Slice *axis* down to its true mode count (no-op when unpadded)."""
    if state.shape[axis] == n_true:
        return state
    idx = [slice(None)] * state.ndim
    idx[axis] = slice(0, n_true)
    return state[tuple(idx)]


def _pad_axis(state: Array, axis: int, n_padded: int) -> Array:
    """Zero-pad *axis* up to *n_padded* (no-op when already there)."""
    if state.shape[axis] == n_padded:
        return state
    pad = [(0, 0)] * state.ndim
    pad[axis] = (0, n_padded - state.shape[axis])
    return jnp.pad(state, pad)


def _resize_wrapped_axis(
    state: Array, axis: int, m_src: int, m_dst: int
) -> Array:
    r"""Regrid a stored full-complex axis from *m_src* to *m_dst* modes.

    The spectral half of a resolution-change resume: growing the axis
    inserts zeros at the high-`$|k|$` end (between the non-negative and
    negative blocks of the FFT wrap order), shrinking drops the
    outermost modes of both blocks.  Every surviving mode keeps its
    wavenumber, so a mode's *meaning* is preserved -- unless the box
    length changed with it, which re-scales `$k = 2\pi q / L$` for all
    of them.  The block split comes from the JAX-free
    :func:`dnsjax.harmonics.stored_mode_counts`, the same leaf that
    defines the ordering.

    A no-op when the counts agree, so it adds nothing to an
    unchanged-resolution program.  *axis* must be **local** on the
    caller's layout (a sharded axis cannot be sliced); the zeros come
    from :func:`_pad_axis`, so they inherit the surrounding array's
    sharding rather than needing a spec of their own.
    """
    if m_src == m_dst:
        return state
    from .harmonics import stored_mode_counts

    pos_src, neg_src = stored_mode_counts(m_src)
    pos_dst, neg_dst = stored_mode_counts(m_dst)
    keep_pos, keep_neg = min(pos_src, pos_dst), min(neg_src, neg_dst)

    idx = [slice(None)] * state.ndim
    idx[axis] = slice(0, keep_pos)
    # ``_pad_axis`` appends the zeros; growing puts them exactly where
    # the wrap order wants them, between the two kept blocks.
    head = _pad_axis(state[tuple(idx)], axis, m_dst - keep_neg)
    if keep_neg == 0:
        return head
    idx[axis] = slice(m_src - keep_neg, m_src)
    return jnp.concatenate([head, state[tuple(idx)]], axis=axis)


# ── Wall-normal regrid (resume, reduced snapshots) ────────


def stored_component_parity() -> tuple[bool, ...]:
    """The axis-parity class of each of this run's stored components.

    The flow's ``FlowSpec.component_parity``, else the velocity's
    (:data:`dnsjax.flow_spec.VELOCITY_PARITY`).  Read by the pipe's
    parity-aware regrid; the annular and Cartesian geometries have no
    axis and ignore it.
    """
    from .flow_spec import VELOCITY_PARITY
    from .flows.registry import spec_for

    parity = spec_for(params.phys.system).component_parity
    return parity if parity is not None else VELOCITY_PARITY


def wall_regrid_geometry() -> str:
    """This run's :func:`dnsjax.fd.build_interpolation_matrix` geometry.

    A flow storing more than the velocity regrids with its geometry's
    operators too.
    """
    from .flows.registry import annular_systems, cylindrical_systems

    if params.phys.system in cylindrical_systems:
        return "cylindrical"
    if params.phys.system in annular_systems:
        return "annular"
    return "cartesian"


def wall_grid_nodes(
    ny: int, grid_type: str | None, grid_stretch: float
) -> np.ndarray:
    r"""This run's geometry's standard grid at *ny* points, in float64.

    :func:`dnsjax.fd.grid_nodes` for :func:`wall_regrid_geometry` with
    the run's radii, in float64 whatever the run's precision, so that
    a CGL grid passes the detection behind
    :func:`dnsjax.fd.build_interpolation_matrix`; the grid a
    single-precision run holds (``derived_params.wall_normal_grid``)
    is float32-rounded and does not.  A custom ``geo.wall_grid`` has
    no formula and is not handled here.
    """
    from .fd import grid_nodes

    return grid_nodes(
        wall_regrid_geometry(),
        ny,
        grid_type,
        grid_stretch,
        r_inner=derived_params.r_inner,
        r_outer=derived_params.r_outer,
    )


def _sharpened(held, ny, grid_type, grid_stretch, custom) -> np.ndarray:
    """*held* in float64, rebuilt exactly where its formula reproduces it.

    *held* is a recorded or a built grid; *ny*, *grid_type*,
    *grid_stretch* and *custom* (``geo.wall_grid``) are its
    parameters.  :func:`wall_grid_nodes` replaces it when that agrees
    with it to float32 rounding (a ``1e-5`` relative tolerance) and it
    is no custom grid; otherwise, or when the parameters build no grid
    (a type this version lacks), *held* is returned as it is.
    """
    held = np.asarray(held, dtype=np.float64)
    if custom is not None or ny is None:
        return held
    if grid_stretch is None:
        grid_stretch = params.geo.grid_stretch
    try:
        exact = wall_grid_nodes(ny, grid_type, grid_stretch)
    except ValueError:
        return held
    tol = 1e-5 * max(1.0, float(np.abs(held).max()))
    if len(exact) == len(held) and np.allclose(exact, held, rtol=0, atol=tol):
        return exact
    return held


def run_wall_grid() -> np.ndarray:
    """This run's wall-normal grid (``derived_params``), in float64.

    A standard grid is rebuilt from its formula (:func:`_sharpened`),
    so that a single-precision run's CGL grid is recognized as one; a
    custom ``geo.wall_grid`` is what the run holds.
    """
    return _sharpened(
        derived_params.wall_normal_grid,
        params.res.ny,
        params.geo.grid_type,
        params.geo.grid_stretch,
        params.geo.wall_grid,
    )


def resume_wall_grids(meta: dict) -> tuple[np.ndarray, np.ndarray]:
    r"""The two grids of a resume from the snapshot *meta* describes.

    ``(y_old, y_new)`` in float64: the wall-normal grid the stored
    state lives on (``wall_normal_grid`` of the metadata) and the one
    this run holds (:func:`run_wall_grid`), for
    :func:`wall_regrid_matrix` and :func:`same_wall_grid`.  Each goes
    through :func:`_sharpened` with its own ``res.ny`` /
    ``geo.grid_type`` / ``geo.grid_stretch`` / ``geo.wall_grid`` (the
    recorded ones, the live ones), so a single-precision run's
    float32-rounded grids, recorded and held, still take the spectral
    route; a custom grid is never rebuilt.
    """
    from .flows.registry import stored_value

    stored = meta.get("params", {})
    system = meta["system"]
    y_old = _sharpened(
        meta["wall_normal_grid"],
        stored_value(stored, system, "res", "ny"),
        stored_value(stored, system, "geo", "grid_type"),
        stored_value(stored, system, "geo", "grid_stretch"),
        stored_value(stored, system, "geo", "wall_grid"),
    )
    return y_old, run_wall_grid()


def same_wall_grid(meta: dict) -> bool:
    """Whether the state *meta* describes needs no wall-normal regrid.

    The two grids of :func:`resume_wall_grids` have the same count and
    agree to ``1e-12``: the one judgement ``__main__`` and the carried
    fields' loader (:func:`load_snapshot_carry`) share.
    """
    y_old, y_new = resume_wall_grids(meta)
    return len(y_old) == len(y_new) and bool(
        np.allclose(y_old, y_new, atol=1e-12)
    )


def wall_velocity_rows() -> tuple[int, ...]:
    """The wall rows whose velocity a regrid resets to zero.

    The pipe's one wall at `$r = 1$`; both walls elsewhere.
    """
    return (-1,) if wall_regrid_geometry() == "cylindrical" else (0, -1)


def wall_regrid_matrix(y_old, y_new) -> Array | tuple[Array, Array]:
    r"""The regrid from *y_old* to *y_new*, as replicated device arrays.

    :func:`dnsjax.fd.build_interpolation_matrix` for this run's
    geometry and ``fd_order`` -- Chebyshev for a CGL pair, the
    ``(T_even, T_odd)`` parity pair for the pipe's radial CGL grids,
    the local stencil otherwise -- cast to the run's real precision and
    placed by ``sharding.distribute``.  Real, because
    :func:`apply_wall_normal_regrid` applies it as a real GEMM.  The
    grids come from :func:`resume_wall_grids` or :func:`wall_grid_nodes`,
    in float64: a float32-rounded CGL grid misses the CGL detection.
    """
    from .fd import build_interpolation_matrix

    T = build_interpolation_matrix(
        np.asarray(y_old, dtype=np.float64),
        np.asarray(y_new, dtype=np.float64),
        wall_regrid_geometry(),
        params.res.fd_order,
    )

    def put(matrix) -> Array:
        return sharding.distribute(
            np.asarray(matrix, dtype=sharding.float_type), sharding.no_shard
        )

    if isinstance(T, tuple):
        return tuple(put(m) for m in T)
    return put(T)


def apply_wall_normal_regrid(
    state: Array,
    T: Array | tuple[Array, Array],
    *,
    m_even: Array | None = None,
    parity_even: tuple[bool, ...] = (),
    zero_velocity_walls: tuple[int, ...] = (),
) -> Array:
    r"""Interpolate axis 1 of a spectral field with :func:`wall_regrid_matrix`.

    The wall-normal axis is local in the solver layout, so this is a
    device-local GEMM -- ``_base.apply_y_matrix``, a real GEMM on the
    split real and imaginary parts.  A parity pair *T* is applied per
    azimuthal mode by component class: *parity_even* holds one
    :func:`stored_component_parity` entry per component of *state*,
    *m_even* is ``cylindrical.fourier.m_is_even`` -- the parity of the
    **physical** `$m = m_0 h$` over the padded axis, so the regrid has
    to run before any `$m$` truncation.  Both contractions run on every
    mode and the mask selects.

    *zero_velocity_walls* lists the new grid's wall rows whose
    velocity (the first three components) is reset to zero: a
    downsampling is a projection and does not reproduce the wall
    values exactly, and an upsampling's wall rows are only zero to
    rounding.  Nothing else is touched -- a further stored component
    has no Dirichlet wall condition, nor has a pressure.

    Pure and traceable: :mod:`dnsjax.lowres` runs it inside ``jit``
    with every array an argument, the resume regrid eagerly.
    """
    from .geometries.wall_bounded._base import apply_y_matrix

    if isinstance(T, tuple):
        if len(parity_even) != state.shape[0]:
            raise ValueError(
                f"a parity regrid needs one parity class per component "
                f"({state.shape[0]}), got {len(parity_even)}."
            )
        T_even, T_odd = T
        state = jnp.stack(
            [
                jnp.where(
                    m_even,
                    apply_y_matrix(a, state[c]),
                    apply_y_matrix(b, state[c]),
                )
                for c, (a, b) in enumerate(
                    (T_even, T_odd) if even else (T_odd, T_even)
                    for even in parity_even
                )
            ]
        )
    else:
        state = apply_y_matrix(T, state)
    for row in zero_velocity_walls:
        state = state.at[:3, row].set(0.0)
    return state


def regrid_if_needed(state: Array, path: str | Path) -> Array:
    r"""Interpolate a loaded state if the wall-normal grid changed.

    *state* is :func:`load_snapshot`'s, from the snapshot at *path*,
    whose wall-normal grid is compared with the current one
    (:func:`same_wall_grid`: both in float64 from
    :func:`resume_wall_grids`, so a single-precision run's
    float32-rounded grids still count as CGL).  When they differ -- in
    point count or in point locations -- applies the geometry's regrid
    (:func:`wall_regrid_matrix`: spectral between CGL grids, the local
    ``fd_order`` stencil otherwise, the route named in the printed
    line) and resets the wall velocity to zero.

    After interpolation, the first corrector iteration projects
    out any `$O(\varepsilon)$` divergence introduced by the
    changed `$\partial/\partial y$` operator.
    """
    from .fd import interpolation_route

    meta = read_metadata(Path(path))
    if same_wall_grid(meta):
        return state
    y_old, y_new = resume_wall_grids(meta)
    route = interpolation_route(y_old, y_new, wall_regrid_geometry())
    T = wall_regrid_matrix(y_old, y_new)
    parity = stored_component_parity()
    m_even = None
    if isinstance(T, tuple):
        # Spectral parity-aware cylindrical interpolation: the even / odd
        # radial matrix per azimuthal mode m by component parity.  A
        # component's axis parity is `$(-1)^{m+s}$` with `$s$` its spin
        # weight, i.e. it is set by how many of its indices are
        # radial/azimuthal (each flips sign under the axis reflection);
        # the flow declares it per **stored physical** component
        # (:func:`stored_component_parity`).
        #
        # The mask is the geometry's own ``Fourier.m_is_even``, which
        # is the parity of the **physical** `$m = m_0 j$` (the wedge
        # factor matters: with an even ``geo.m0`` every physical mode
        # is even) and which spans the **padded** m axis -- the axis
        # the loaded state is laid out on.  (Re-deriving it
        # from ``complex_harmonics`` would disagree with both.)
        from .geometries.wall_bounded.cylindrical import fourier

        n_comp = state.shape[0]
        if n_comp > len(parity):
            raise ValueError(
                "parity-aware radial interpolation needs the axis parity "
                f"of every stored component: {n_comp} components, "
                f"{len(parity)} declared; the flow's spec declares them "
                "(FlowSpec.component_parity)."
            )
        m_even = fourier.m_is_even.astype(bool)
    # Enforce the wall boundary condition on the *velocity* only (the
    # first 3 components): further components carry boundary conditions
    # of their own, not a Dirichlet zero.
    state = apply_wall_normal_regrid(
        state,
        T,
        m_even=m_even,
        parity_even=parity[: state.shape[0]],
        zero_velocity_walls=wall_velocity_rows(),
    )

    by = {
        "chebyshev": "Chebyshev coefficient map",
        "parity": "radial parity maps",
        "stencil": f"local order-{params.res.fd_order} stencil",
    }[route]
    sharding.print(
        f"Interpolated the wall-normal grid, {len(y_old)} -> {len(y_new)} "
        f"points, by the {by}; the first corrector step projects out any "
        "residual divergence."
    )
    return state


def _via_mid(
    state: Array, target, mid_fn: Callable[[Array], Array] | None = None
) -> Array:
    r"""Reshard *state* to *target*, moving one mesh axis per step.

    **Trace-time only** -- both callers wrap it in :func:`jax.jit`,
    for the reason in :func:`_to_io_layout`.

    Going straight between the solver layout ``P(-, -, a0, a1)`` and
    the I/O layout ``P(-, (a0, a1), -, -)`` relocates **both** mesh
    axes onto a different array axis at once, which XLA's SPMD
    partitioner cannot express as an exchange.  It says so and takes
    its "last resort": *replicate* the whole array on every device,
    then slice -- ``ndev`` times the traffic and ``ndev`` times the
    peak memory of the exchange it replaces, with an
    "Involuntary full rematerialization" warning at ``np0 > 1, np1 > 1``.

    Routing through ``P(-, a0, -, a1)`` makes each leg a single-mesh-
    axis move, which SPMD expresses as an all-to-all.  On a 1D mesh
    one of the two legs is the identity (the intermediate spec equals
    the source or the target), so this costs nothing there.

    *mid_fn* is applied **on** the intermediate layout, the one point
    in either direction where `$k_z$` is local; the callers use it to
    trim and restore the mode padding (:func:`_to_io_layout_core`).
    """
    mid = P(None, sharding.a0, None, sharding.a1)
    state = jax.sharding.reshard(state, NamedSharding(sharding.mesh, mid))
    if mid_fn is not None:
        state = mid_fn(state)
    return jax.sharding.reshard(state, NamedSharding(sharding.mesh, target))


@partial(jax.jit, static_argnums=(1, 2))
def _to_io_layout_core(state: Array, kz_out: int, kx_out: int) -> Array:
    r"""Pad the leading axis, reshard, and cut the modes to the file's.

    **One** jitted program, and *where* each trim sits is what makes it
    free.  The solver layout pads `$k_z$` to a multiple of ``np0`` and
    `$k_x$` to a multiple of ``np1``, neither of which the file has;
    trimming them here rather than in the writers leaves every device
    one contiguous slab per component on **every** mesh (module
    docstring).  A sharded axis cannot be sliced, so each trim goes
    where its axis is local -- `$k_z$` on the mid layout, `$k_x$` on
    the I/O layout -- which is also immediately before the next
    collective, so the trimmed array *replaces* the untrimmed one in
    the liveness window instead of adding to it.

    A trim is a no-op exactly when its mesh axis is 1
    (``round_up_padded(n, 1) == n``), i.e. exactly when the leg it
    follows is the identity: a grid that pads nothing compiles to the
    reshard alone.

    *kz_out* / *kx_out* are the mode counts the file stores: the run's
    true ones for a snapshot, fewer for a reduced-resolution one
    (:mod:`dnsjax.lowres`), whose high-`$|k|$` modes are dropped at the
    same two points and at no extra collective -- `$k_z$` by
    :func:`_resize_wrapped_axis` (the wrap order), `$k_x$` by a prefix
    slice of the half axis.  At the true counts the resize is the
    identity and adds nothing to a snapshot's program.
    """
    ndev = _n_devices()
    state = _pad_axis(state, 1, _a_local(state.shape[1], ndev) * ndev)
    state = _via_mid(
        state,
        _io_spec(),
        lambda x: _resize_wrapped_axis(
            _trim_axis(x, 2, _kz_true()), 2, _kz_true(), kz_out
        ),
    )
    return _trim_axis(state, 3, kx_out)


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def _from_io_layout_core(
    state: Array,
    a_true: int,
    kz_src: int,
    kx_src: int,
    ky_dst: int | None,
) -> Array:
    r"""Restore the mode padding, reshard back, drop the slab padding.

    The mirror of :func:`_to_io_layout_core`: each mode axis is
    re-padded where it is local (`$k_x$` on the I/O layout, `$k_z$` on
    the mid one), and the leading-axis slice follows the reshard
    because that axis is sharded until then -- slicing a sharded axis
    is the ``ShardingTypeError`` trap.

    A **resolution-change** resume regrids the Fourier axes here too
    (module docstring, "Resolution changes at load"): *kz_src* /
    *kx_src* are the snapshot's stored mode counts, and each axis is
    resized to the current run's on the layout that then re-pads it --
    `$k_x$` by :func:`_trim_axis` / :func:`_pad_axis`, `$k_z$` by
    :func:`_resize_wrapped_axis`.  *ky_dst* is the periodic family's
    third Fourier axis (``res.ny - 1``), local only after the final
    reshard; ``None`` for wall-bounded, whose leading axis is left at
    the stored length.
    """
    state = _pad_axis(
        _trim_axis(state, 3, min(kx_src, _kx_true())), 3, sharding.nx_spec
    )
    state = _via_mid(
        state,
        sharding.spec_vector_shard,
        lambda x: _pad_axis(
            _resize_wrapped_axis(x, 2, kz_src, _kz_true()),
            2,
            sharding.nz_spec,
        ),
    )
    state = state if state.shape[1] == a_true else state[:, :a_true]
    if ky_dst is None:
        return state
    return _resize_wrapped_axis(state, 1, a_true, ky_dst)


@partial(jax.jit, static_argnums=(1, 2))
def _resize_modes_local(state: Array, kz_out: int, kx_out: int) -> Array:
    """The mode cut of :func:`_to_io_layout_core`, on one device."""
    state = _resize_wrapped_axis(
        _trim_axis(state, 2, _kz_true()), 2, _kz_true(), kz_out
    )
    return _trim_axis(state, 3, kx_out)


@jax.jit
def _replicated_to_io_layout_core(array: Array) -> Array:
    """Pad the leading axis and slice it onto the I/O layout."""
    ndev = _n_devices()
    array = _pad_axis(array, 1, _a_local(array.shape[1], ndev) * ndev)
    return jax.sharding.reshard(
        array, NamedSharding(sharding.mesh, _io_spec())
    )


def replicated_to_io_layout(array: Array) -> Array:
    r"""Place a replicated ``(C, A, ...)`` array on the I/O layout.

    For an array every device already holds whole -- a reduction a
    ``psum`` leaves replicated, such as a 3-D spectrum -- the I/O
    layout is a local slice, not an exchange: each device
    keeps its slab of the leading axis, padded to a multiple of the
    device count exactly as for a state (:func:`_a_local`), and
    :func:`write_archive` writes it like any state slab.
    """
    if _n_devices() == 1:
        return array
    return _replicated_to_io_layout_core(array)


def _to_io_layout(
    state: Array, kz_out: int | None = None, kx_out: int | None = None
) -> Array:
    r"""Reshard *state* onto the I/O layout, padding the leading axis.

    Its cost, one exchange and a transient second copy of the state:
    the module docstring ("I/O granularity and memory").  A
    single-device mesh already *is* the I/O layout down to the padding
    (``np0 = np1 = 1`` pads no axis, so the trims and the slab pad in
    :func:`_to_io_layout_core` are all no-ops), so it reshards nothing
    and pays neither.

    **The exchange must be one jitted program**: expressed eagerly, a
    :func:`jax.device_put` per leg, the runtime redistributes piece by
    piece instead of emitting a collective
    (Design notes: "One jitted reshard").

    *kz_out* / *kx_out* (default: the run's true counts) are the mode
    counts the file stores (:func:`_to_io_layout_core`).  A single
    device holds no padding, so there a reduced count is cut in place
    (:func:`_resize_modes_local`) rather than by the reshard it skips.
    """
    kz_out = _kz_true() if kz_out is None else kz_out
    kx_out = _kx_true() if kx_out is None else kx_out
    if _n_devices() == 1:
        if (kz_out, kx_out) == (_kz_true(), _kx_true()):
            return state
        return _resize_modes_local(state, kz_out, kx_out)
    return _to_io_layout_core(state, kz_out, kx_out)


# ── Geometry / shape helpers ──────────────────────────────


def _n_components() -> int:
    """Number of stacked state components for the current system.

    The flow spec's ``n_components`` (3 velocity components unless
    the flow carries more).  ``validate_snapshot_params`` enforces the
    ``phys.system`` match, so a resumed snapshot's component count
    always equals this: the single source of truth for save and load.
    """
    from .flows.registry import spec_for

    return spec_for(params.phys.system).n_components


def _padded_local_shape(n_components: int) -> tuple[int, ...]:
    """Padded per-device shape of *n_components* fields on the mesh.

    The buffers :func:`assemble_local_shards` fills.  Each sharded axis
    (``kz`` by ``np0``, ``kx`` by ``np1``) is divided by its mesh axis
    size; unsharded axes keep their full (potentially padded) extent.
    """
    local_kz = sharding.nz_spec // sharding.np0
    local_kx = sharding.nx_spec // sharding.np1
    if _is_periodic():
        return (n_components, params.res.ny - 1, local_kz, local_kx)
    return (n_components, params.res.ny, local_kz, local_kx)


def _shard_device_index(shard) -> int:
    """Mesh position of a shard's device."""
    devices = list(sharding.mesh.devices.flat)
    return devices.index(shard.device)


def _mesh_device_index(device) -> int:
    """Mesh position of a JAX device."""
    devices = list(sharding.mesh.devices.flat)
    return devices.index(device)


def _zarr3_dtype_name() -> str:
    """Sharding complex type as a zarr3 data-type name."""
    if sharding.complex_type == jnp.complex128:
        return "complex128"
    return "complex64"


def _np_dtype(name: str) -> np.dtype:
    """Numpy dtype from a zarr3 data-type name."""
    return np.dtype(name)


# ── In-memory per-device assembly ─────────────────────────


def assemble_local_shards(
    fill_local: Callable[[np.ndarray, int, int, int, int], None],
    n_components: int | None = None,
) -> Array:
    r"""Assemble a sharded spectral state from per-device-generated shards.

    Builds a state directly in the **solver** layout, for the
    in-process IC generators: a generator can fill whichever block it
    is asked for, whereas :func:`load_snapshot`'s shards come from the
    file, whose axis order is fixed, so it assembles on the I/O layout
    and reshards.  Each local device's padded shard is allocated
    zero-filled (shape
    :func:`_padded_local_shape`) and handed to
    ``fill_local(buf, kz_start, nkz, kx_start, nkx)``, which fills
    ``buf[:, :, :nkz, :nkx]`` with that device's **true** modes -- the
    global axis-2 (`$k_z$` / `$m$`, ``np0``) range
    ``[kz_start, kz_start + nkz)`` and the global axis-3 (`$k_x$` /
    `$k_{z,\mathrm{ax}}$`, ``np1``) range ``[kx_start, kx_start + nkx)``;
    the trailing padding modes stay zero.  Shards are placed onto
    ``sharding.spec_vector_shard`` with
    ``jax.make_array_from_single_device_arrays`` -- np-agnostic, and
    **no full array is ever materialized** on any device.

    Parameters
    ----------
    fill_local:
        Callback filling one device's local buffer, of the configured
        complex type, in place.
    n_components:
        Fields to assemble: the flow's whole state when ``None``; 3 for
        a velocity alone, whatever else the flow evolves.
    """
    if n_components is None:
        n_components = _n_components()
    dtype = _np_dtype(_zarr3_dtype_name())
    local_shape = _padded_local_shape(n_components)
    per_device: list[Array] = []
    for device in jax.local_devices():
        flat_idx = _mesh_device_index(device)
        kz_start, nkz, kx_start, nkx = _device_ranges(flat_idx)
        buf = np.zeros(local_shape, dtype=dtype)
        fill_local(buf, kz_start, nkz, kx_start, nkx)
        per_device.append(jax.device_put(buf, device))
    return jax.make_array_from_single_device_arrays(
        (n_components, *sharding.spec_shape),
        NamedSharding(sharding.mesh, sharding.spec_vector_shard),
        per_device,
    )


# ── Barrier ───────────────────────────────────────────────


def _barrier(tag: str) -> None:
    """Global device barrier (no-op for single process)."""
    if jax.process_count() > 1:
        from jax.experimental.multihost_utils import (
            sync_global_devices,
        )

        sync_global_devices(tag)


# ── Zarr3 metadata + tar skeleton ─────────────────────────


def _create_store(
    store_path: Path,
    shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    dtype: str,
) -> None:
    """Create a zarr3 store (metadata only) with TensorStore."""
    import tensorstore as ts

    spec = {
        "driver": "zarr3",
        "kvstore": {
            "driver": "file",
            "path": str(store_path),
        },
        "metadata": {
            "shape": list(shape),
            "data_type": dtype,
            "chunk_grid": {
                "name": "regular",
                "configuration": {
                    "chunk_shape": list(chunk_shape),
                },
            },
            "codecs": [
                {
                    "name": "bytes",
                    "configuration": {"endian": "little"},
                },
            ],
            # A complex fill value is a [re, im] pair; a real array
            # takes a scalar.
            "fill_value": [0, 0] if dtype.startswith("complex") else 0.0,
        },
    }
    ts.open(spec, create=True, delete_existing=True).result()


def _zarr_json_bytes(
    on_disk: tuple[int, ...], chunk_shape: tuple[int, ...], dtype: str
) -> bytes:
    """Generate the zarr3 ``zarr.json`` bytes for the component store.

    TensorStore only writes metadata to a *directory* kvstore, so the
    store is created in a throwaway temporary directory and its
    ``zarr.json`` is read back.  This keeps the embedded zarr3 metadata
    spec-valid without hand-rolling the schema.
    """
    import shutil
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="dnsjax_zarr_"))
    try:
        _create_store(tmp / "state", on_disk, chunk_shape, dtype)
        return (tmp / "state" / "zarr.json").read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _tar_header(name: str, size: int) -> bytes:
    """Deterministic 512-byte (or PAX multi-block) tar header.

    ``mtime``/ownership are pinned to ``0`` so the skeleton is
    byte-reproducible (the ``serial`` vs ``concurrent`` write modes must
    yield identical archives).  PAX format keeps the ``size`` field
    exact for components larger than 8 GiB.
    """
    import tarfile

    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    return info.tobuf(format=tarfile.PAX_FORMAT)


def _write_tar_skeleton(
    tar_path: Path,
    comp_shape: tuple[int, ...],
    itemsize: int,
    meta_bytes: bytes,
    members: list[tuple[str, int, bytes]],
    stats_bytes: bytes | None = None,
) -> None:
    """Lay out the whole uncompressed tar (process 0 only).

    *members* is ``[(name, n_components, zarr_json_bytes), ...]``,
    ``state`` first.  Small members (metadata, the optional stats JSON,
    then each member's ``zarr.json``) are written in full; each chunk
    member -- every member's components in turn, ``{name}/c/{i}/0/0/0``
    -- gets a correct header followed by a sparse-reserved, zero-filled
    data region padded to the 512-byte block boundary.  The archive
    ends with the two zero blocks tar expects.  After this the file is
    full-length and ``fsync``-ed, so every device can safely write its
    disjoint byte ranges into the chunk regions.
    """
    comp_nbytes = math.prod(comp_shape) * itemsize
    comp_padded = comp_nbytes + (-comp_nbytes) % 512
    headers = [("_dnsjax_meta.json", meta_bytes)]
    if stats_bytes is not None:
        headers.append(("_dnsjax_stats.json", stats_bytes))
    headers += [(f"{name}/zarr.json", zarr) for name, _, zarr in members]
    chunks = [
        f"{name}/c/{c}/0/0/0"
        for name, n_comp, _ in members
        for c in range(n_comp)
    ]
    with open(tar_path, "wb") as f:
        for name, data in headers:
            f.write(_tar_header(name, len(data)))
            f.write(data)
            f.write(b"\x00" * ((-len(data)) % 512))
        for name in chunks:
            f.write(_tar_header(name, comp_nbytes))
            # Sparse-reserve the (zeroed) data + block padding.
            f.seek(comp_padded - 1, 1)
            f.write(b"\x00")
        f.write(b"\x00" * 1024)  # end-of-archive marker
        _flush_to_disk(f)


# ── Snapshot metadata ─────────────────────────────────────


@dataclass(frozen=True)
class StoredLayout:
    r"""What a tar stores when it is not the live run's own state.

    A reduced-resolution snapshot (:mod:`dnsjax.lowres`) holds a field
    at counts the run does not: ``a`` points / modes on the leading
    axis, ``kz`` and ``kx`` stored modes on the other two (the file's
    ``native_shape[1:]``).  Its ``wall_normal_grid`` and its ``params``
    dump describe *that* field -- the grid it lives on, ``res`` at the
    reduced counts under the flow's public names -- because every
    reader takes the shapes from the dump and the grid from the
    metadata (:func:`dnsjax.analysis._core.geometry_info`).  ``extra``
    is merged into the metadata last (the ``lowres`` and ``pressure``
    entries).
    """

    a: int
    kz: int
    kx: int
    wall_normal_grid: list[float] | None
    params: dict
    extra: dict = field(default_factory=dict)


def _metadata(
    t: float,
    it: int,
    isnap: int | None = 0,
    carried: tuple[str, ...] = (),
    *,
    previous_dt: float | None = None,
    layout: StoredLayout | None = None,
    n_components: int | None = None,
) -> dict:
    r"""Serialize the ``_dnsjax_meta.json`` member content.

    The keys and the format: the module docstring ("On-disk layout",
    "Metadata and versioning").  ``git_hash`` records the code
    revision that wrote the snapshot (provenance only -- never read
    back on load).  Additive keys like it need no ``format_version``
    bump: readers use targeted lookups and ignore unknown keys.
    ``params`` is the recorded dump with the relevant extension
    sections (:func:`dnsjax.param_surface.recorded_params_dump`),
    mapped back by readers via
    :func:`dnsjax.flows.registry.internalize_stored` /
    ``stored_value``.  *carried* names the optional ``carry/`` fields
    (key ``carried``, present only with them), and *previous_dt* is the
    step a CN/AB2 history among them belongs to.

    With *layout* the shape, grid and dump are the layout's (and
    *n_components* the stored array's), and its ``extra`` entries are
    appended.
    """
    from .param_surface import recorded_params_dump

    if layout is None:
        shape = _true_spec_shape()
        grid = derived_params.wall_normal_grid
        dump = recorded_params_dump(params)
    else:
        shape = (layout.a, layout.kz, layout.kx)
        grid = layout.wall_normal_grid
        dump = layout.params
    meta = {
        "format_version": 6,
        "git_hash": git_hash(),
        "t": t,
        "it": it,
        "isnap": isnap,
        "geometry": ("triply_periodic" if _is_periodic() else "wall_bounded"),
        "system": params.phys.system,
        "native_shape": [n_components or _n_components(), *shape],
        "dtype": _zarr3_dtype_name(),
        "n_devices": sharding.n_devices,
        "wall_normal_grid": grid,
        "params": dump,
    }
    if carried:
        meta["carried"] = list(carried)
    if previous_dt is not None:
        meta["previous_dt"] = previous_dt
    if layout is not None:
        meta.update(layout.extra)
    return meta


def read_metadata(path: Path) -> dict:
    """Read the ``_dnsjax_meta.json`` member of a snapshot tar."""
    return read_snapshot_meta(path)


def _stats_json_bytes(stats: dict) -> bytes:
    """The ``_dnsjax_stats.json`` bytes of a ``get_stats`` dict.

    The (replicated) device scalars become host floats.
    """
    return json.dumps(
        {k: float(v) for k, v in stats.items()}, indent=2
    ).encode("utf-8")


# ── GDS I/O ───────────────────────────────────────────────


def _write_chunks_gds(
    state: Array,
    tar_path: Path,
    comp_offsets: dict[int, int],
    comp_shape: tuple[int, ...],
    itemsize: int,
) -> None:
    """Stream each local shard to the tar slab-by-slab via kvikIO.

    *state* is in the I/O layout at the true mode counts
    (:func:`_to_io_layout`), so a device writes one slab per component,
    at ``comp_offsets[comp]`` plus the in-component byte offset,
    directly from GPU memory (the slab is a contiguous view of the
    shard -- no staging, no copies).
    """
    import cupy as cp
    import kvikio

    a_true, kz_true, kx_true = comp_shape
    for shard in state.addressable_shards:
        a_start, na = _a_ranges(
            _shard_device_index(shard), a_true, _n_devices()
        )
        if na == 0:
            continue
        cp_vec = cp.from_dlpack(shard.data)
        _require_dense(cp_vec)
        off = _a_offset(a_start, kz_true, kx_true) * itemsize
        with cp_vec.device, kvikio.CuFile(str(tar_path), "r+") as f:
            for comp in range(len(comp_offsets)):
                slab = cp_vec[comp][:na]
                n = f.write(slab, file_offset=comp_offsets[comp] + off)
                # A short write would leave the skeleton's
                # sparse-reserved zeros in place: a snapshot that loads
                # fine and is blank in the middle (a slab is tens of
                # MiB).
                if n != slab.nbytes:
                    raise OSError(
                        f"short GDS write to {tar_path}: {n} of "
                        f"{slab.nbytes} bytes (component {comp}); "
                        "the archive is incomplete."
                    )
        # A CuFile has no fsync; one on any descriptor of the file
        # flushes what kvikIO's compat path left in the page cache.
        with open(tar_path, "rb") as f:
            _flush_to_disk(f)


def _read_chunks_gds(
    tar_path: Path,
    comp_offsets: dict[int, int],
    comp_shape: tuple[int, ...],
    dtype: np.dtype,
) -> list[Array]:
    r"""Read each device's leading-axis slab via kvikIO.

    Each slab is read directly into GPU memory, onto a contiguous view
    of an I/O-layout shard (np-agnostic; no staging buffers), one read
    per component.  The caller reshards the assembled array back to
    the solver layout.
    """
    import cupy as cp
    import kvikio

    itemsize = dtype.itemsize
    a_true, kz_true, kx_true = comp_shape
    local_shape = _io_local_shape(a_true, kz_true, kx_true, len(comp_offsets))
    per_device: list[Array] = []
    for device in jax.local_devices():
        a_start, na = _a_ranges(
            _mesh_device_index(device), a_true, _n_devices()
        )
        # Bind cupy to *this* device's hardware ordinal, not to its
        # position in ``local_devices()``.  The byte ranges below come
        # from ``_mesh_device_index(device)``, so allocating on a
        # different GPU would hand each device another one's slab --
        # and ``make_array_from_single_device_arrays`` would accept it
        # (one array per device either way), silently.
        with cp.cuda.Device(_cuda_ordinal(device)):
            vec = cp.zeros(local_shape, dtype=dtype)
            if na > 0:
                off = _a_offset(a_start, kz_true, kx_true) * itemsize
                with kvikio.CuFile(str(tar_path), "r") as f:
                    for comp in range(len(comp_offsets)):
                        slab = vec[comp][:na]
                        n = f.read(slab, file_offset=comp_offsets[comp] + off)
                        # The buffer is zero-allocated: a short read
                        # would leave the tail of the state silently
                        # blank.
                        if n != slab.nbytes:
                            raise OSError(
                                f"short GDS read from {tar_path}: "
                                f"{n} of {slab.nbytes} bytes "
                                f"(component {comp}); the archive "
                                "is truncated."
                            )
            per_device.append(jnp.from_dlpack(vec))
    return per_device


# ── Host I/O ──────────────────────────────────────────────


def _write_serialized(
    write_fn: Callable,
    state: Array,
    tar_path: Path,
    comp_offsets: dict[int, int],
    comp_shape: tuple[int, ...],
    itemsize: int,
) -> None:
    """Rank-ordered (token-passing) write across processes.

    Process ``r`` writes its shards only on its turn, so no two
    processes hold the archive open for writing at the same time, and
    each opens, writes and *closes* the file within its turn, so the
    next sees flushed bytes (close-to-open consistency): safe on
    filesystems such as NFS where concurrent disjoint-range writes can
    corrupt data.

    All processes call the same ordered sequence of barrier tags;
    only the write itself is gated on ``process_index``, so the
    collectives stay matched.  For a single process this reduces to
    one write and a no-op barrier (identical to ``concurrent``).
    """
    me = jax.process_index()
    for r in range(jax.process_count()):
        if me == r:
            write_fn(state, tar_path, comp_offsets, comp_shape, itemsize)
        _barrier(f"snapshot_serial_{r}")


def _write_chunks_host(
    state: Array,
    tar_path: Path,
    comp_offsets: dict[int, int],
    comp_shape: tuple[int, ...],
    itemsize: int,
) -> None:
    """Stream each local shard to the tar slab-by-slab via host I/O.

    *state* is in the I/O layout at the true mode counts
    (:func:`_to_io_layout`), so a device's slab is one write per
    component.  With cupy (NVIDIA GPU platforms) each slab is staged
    through ``cupy.asnumpy``: one slab of host memory, a whole
    component (``shard / n_components``) rather than a plane, the price
    of a handful of big writes.  Otherwise (CPU runs, non-NVIDIA GPUs)
    the full shard is copied once with ``np.asarray`` and the slabs are
    written directly from it (the module docstring's memory table).
    The file is ``fsync``-ed before it is closed, so a write the
    filesystem loses raises here (:func:`write_archive`).
    """
    a_true, kz_true, kx_true = comp_shape
    try:
        import cupy as cp
    except ImportError:
        cp = None
    for shard in state.addressable_shards:
        a_start, na = _a_ranges(
            _shard_device_index(shard), a_true, _n_devices()
        )
        if na == 0:
            continue
        if cp is not None:
            try:
                vec = cp.from_dlpack(shard.data)
            except Exception:
                cp = None
        if cp is None:
            vec = np.asarray(shard.data)
        else:
            _require_dense(vec)
        off = _a_offset(a_start, kz_true, kx_true) * itemsize
        with open(tar_path, "r+b") as f:
            for comp in range(len(comp_offsets)):
                slab = vec[comp][:na]
                f.seek(comp_offsets[comp] + off)
                buf = cp.asnumpy(slab) if cp is not None else slab
                n = f.write(buf)
                if n != buf.nbytes:
                    raise OSError(
                        f"short write to {tar_path}: {n} of "
                        f"{buf.nbytes} bytes (component {comp}); "
                        "the archive is incomplete."
                    )
            _flush_to_disk(f)


def _read_chunks_host(
    tar_path: Path,
    comp_offsets: dict[int, int],
    comp_shape: tuple[int, ...],
    dtype: np.dtype,
) -> list[Array]:
    r"""Read each device's leading-axis slab via host I/O.

    Each slab lands in an I/O-layout shard (np-agnostic).  With cupy
    (NVIDIA GPU platforms) the output buffer is allocated on GPU and
    each component's slab is copied onto its contiguous view via
    ``cupy.ndarray.set``, through one slab of host memory.  Otherwise
    (CPU runs, non-NVIDIA GPUs) the shard is assembled on the host with
    ``readinto`` (no temporaries) and transferred at the end via
    ``jax.device_put``.  The caller reshards the assembled array back
    to the solver layout.
    """
    itemsize = dtype.itemsize
    a_true, kz_true, kx_true = comp_shape
    local_shape = _io_local_shape(a_true, kz_true, kx_true, len(comp_offsets))
    try:
        import cupy as cp
    except ImportError:
        cp = None
    per_device: list[Array] = []
    for device in jax.local_devices():
        a_start, na = _a_ranges(
            _mesh_device_index(device), a_true, _n_devices()
        )
        if cp is not None:
            try:
                # This device's hardware ordinal -- see the GDS reader.
                with cp.cuda.Device(_cuda_ordinal(device)):
                    vec = cp.zeros(local_shape, dtype=dtype)
                    if na > 0:
                        off = _a_offset(a_start, kz_true, kx_true) * itemsize
                        with open(tar_path, "rb") as f:
                            for comp in range(len(comp_offsets)):
                                dst = vec[comp][:na]
                                f.seek(comp_offsets[comp] + off)
                                raw = f.read(dst.nbytes)
                                # A short read raises here, in
                                # ``reshape`` (see the plain branch).
                                dst.set(
                                    np.frombuffer(raw, dtype=dtype).reshape(
                                        dst.shape
                                    )
                                )
                    per_device.append(jnp.from_dlpack(vec))
                continue
            except Exception:
                cp = None
        vec = np.zeros(local_shape, dtype=dtype)
        if na > 0:
            off = _a_offset(a_start, kz_true, kx_true) * itemsize
            with open(tar_path, "rb") as f:
                for comp in range(len(comp_offsets)):
                    dst = vec[comp][:na]
                    f.seek(comp_offsets[comp] + off)
                    n = f.readinto(dst)
                    if n != dst.nbytes:
                        # Without this a short read would silently leave
                        # the tail of the state as the zeros it was
                        # allocated with (the cupy branch raises on its
                        # own, via frombuffer's reshape).
                        raise OSError(
                            f"short read from {tar_path}: {n} of "
                            f"{dst.nbytes} bytes (component "
                            f"{comp}); the archive changed "
                            "while it was read."
                        )
        per_device.append(jax.device_put(vec, device))
    return per_device


# ── Committing an archive ─────────────────────────────────


#: The ``errno`` values of an ``OSError`` that :func:`write_archive`
#: retries: what a Lustre client returns while its connection to a
#: server is lost or being re-established (a client eviction, a server
#: failover), not a fault of the archive.  ``EIO`` and ``ESHUTDOWN``
#: are the observed ones (Design notes: "Retrying an archive write").
_TRANSIENT_ERRNOS = frozenset(
    {errno.EIO, errno.ESHUTDOWN, errno.ENOTCONN, errno.ETIMEDOUT}
)

#: Seconds :func:`_retry_transient` waits before each re-attempt,
#: 15.5 min in all: past the 10 min outage observed (Design notes:
#: "Retrying an archive write"), short of a job's remaining budget.
_IO_RETRY_WAITS = (30.0, 60.0, 120.0, 240.0, 480.0)


def _flush_to_disk(f) -> None:
    """Flush the open file *f* and ``fsync`` it.

    On return the filesystem has acknowledged every byte written
    through *f*.  A write it drops before then (a client eviction
    discards the pages not yet sent, the ``write`` having returned)
    raises here, rather than leaving zeros in an archive that is then
    committed.
    """
    f.flush()
    os.fsync(f.fileno())


def _retry_transient[T](step: Callable[[bool], T], what: str) -> T:
    """Return ``step(retried)``, re-running it on a transient error.

    An ``OSError`` whose ``errno`` is in :data:`_TRANSIENT_ERRNOS` is
    reported on stderr with this process's index and *what* it was
    doing, and *step* runs again, with ``retried=True``, after each
    wait of :data:`_IO_RETRY_WAITS` in turn; any other exception, or a
    transient one once the waits are spent, propagates.  *step* must
    be idempotent (each of :func:`write_archive`'s rewrites its whole
    byte range or file).  Local to this process: the others wait in
    the next collective meanwhile.
    """
    for attempt, wait in enumerate((*_IO_RETRY_WAITS, None)):
        try:
            return step(attempt > 0)
        except OSError as error:
            if wait is None or error.errno not in _TRANSIENT_ERRNOS:
                raise
            print(
                f"[process {jax.process_index()}] {what}: {error}; "
                f"retrying in {wait:.0f} s (retry {attempt + 1} of "
                f"{len(_IO_RETRY_WAITS)})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait)
    raise AssertionError("unreachable: the last attempt returns or raises")


def _broadcast_offsets(offsets: list[int]) -> list[int]:
    """Process 0's byte *offsets* on every process (a collective).

    Every process passes a list of the same length; only process 0's
    values matter.  They travel as ``int32`` pairs of 30-bit digits:
    an offset passes ``2**31`` in any archive above 2 GiB, and an
    ``int64`` would be narrowed while ``jax_enable_x64`` is off.
    """
    if jax.process_count() == 1:
        return offsets
    from jax.experimental.multihost_utils import broadcast_one_to_all

    pairs = [divmod(o, 1 << 30) for o in offsets]
    digits = np.array(pairs, np.int32).reshape(-1, 2)
    out = np.asarray(
        broadcast_one_to_all(digits, is_source=sharding.main_device)
    )
    return [(int(hi) << 30) | int(lo) for hi, lo in out]


def _commit(partial: Path, path: Path, retried: bool) -> None:
    """Rename *partial* onto *path* (``os.replace``, atomic).

    A retried rename whose earlier attempt reached the server, its
    reply lost, finds *partial* gone and *path* in place: done.
    """
    if retried and not partial.exists() and path.exists():
        return
    partial.replace(path)


# ── Public API ────────────────────────────────────────────


#: Each member a tar may hold, with the reader of its chunk offsets.
_MEMBER_OFFSETS: dict[str, Callable[[Path], dict[int, int] | None]] = {
    "state": snapshot_component_offsets,
    "carry": snapshot_carry_offsets,
    "pressure": snapshot_pressure_offsets,
}


def write_archive(
    members: list[tuple[str, Array]],
    comp_shape: tuple[int, ...],
    dtype_name: str,
    path: str | Path,
    *,
    meta: Callable[[], dict],
    stats: dict | None = None,
) -> None:
    r"""Write one dnsjax tar and commit it under *path*.

    The container every snapshot, reduced-resolution snapshot
    (:mod:`dnsjax.lowres`) and other array output is written in, so all
    of them share one I/O path: process 0 lays out
    the archive under a ``.partial`` name, every device writes its
    disjoint byte ranges, and the rename commits it (module
    docstring).

    *members* is ``[(name, array), ...]`` from :data:`_MEMBER_OFFSETS`,
    ``state`` first, each *array* already on the I/O layout
    (:func:`_to_io_layout` / :func:`replicated_to_io_layout`) with
    ``comp_shape = (A, kz, kx)`` true extents per component; one zarr3
    array per member, one chunk per component, in *dtype_name*.
    *meta* builds the ``_dnsjax_meta.json`` content and runs on the
    main process only.  Collective: every process calls it, in the
    same order as every other collective.

    Process 0 alone reads the chunk offsets back from the layout and
    broadcasts them, so a process holding no slab never opens the
    file; every write is ``fsync``-ed before the commit, and each
    step (the layout, a process's slabs, the rename) is retried on a
    transient filesystem error (:func:`_retry_transient`; Design
    notes: "Retrying an archive write").
    """
    path = Path(path)
    # The sibling the archive is built in (:data:`_PARTIAL_SUFFIX`).
    partial = path.with_name(path.name + _PARTIAL_SUFFIX)
    itemsize = _np_dtype(dtype_name).itemsize
    n_comps = [int(array.shape[0]) for _, array in members]

    flat = [0] * sum(n_comps)
    if sharding.main_device:
        meta_bytes = json.dumps(meta(), indent=2, default=str).encode()
        layout = [
            (
                name,
                n,
                _zarr_json_bytes(
                    (n, *comp_shape), (1, *comp_shape), dtype_name
                ),
            )
            for (name, _), n in zip(members, n_comps, strict=True)
        ]
        stats_bytes = None if stats is None else _stats_json_bytes(stats)

        def lay_out(_retried: bool) -> list[int]:
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_tar_skeleton(
                partial,
                comp_shape,
                itemsize,
                meta_bytes,
                layout,
                stats_bytes,
            )
            return [
                offsets[c]
                for (name, _), n in zip(members, n_comps, strict=True)
                for offsets in [_MEMBER_OFFSETS[name](partial)]
                for c in range(n)
            ]

        flat = _retry_transient(lay_out, f"laying out {partial}")
    # Also the barrier: no process writes before the layout exists.
    flat = _broadcast_offsets(flat)
    member_offsets, start = {}, 0
    for (name, _), n in zip(members, n_comps, strict=True):
        member_offsets[name] = dict(enumerate(flat[start : start + n]))
        start += n

    use_gds = _gds_available()
    if use_gds:
        sharding.print("Snapshot: using GDS path")
    engine = _write_chunks_gds if use_gds else _write_chunks_host

    def write_fn(*args) -> None:
        _retry_transient(lambda _retried: engine(*args), f"writing {partial}")

    for name, array in members:
        args = (array, partial, member_offsets[name], comp_shape, itemsize)
        if params.outs.snapshot_write_mode == "serial":
            _write_serialized(write_fn, *args)
        else:
            write_fn(*args)
    # Every write has landed, been fsync-ed and its file handle closed
    # (the engines all use ``with``): the archive is complete.
    _barrier("snapshot_write")
    if sharding.main_device:
        _retry_transient(
            lambda retried: _commit(partial, path, retried),
            f"committing {path}",
        )
    # Only after this does the snapshot exist for a reader, on every
    # process -- so a rank that returns early cannot report a
    # checkpoint the run has not committed.
    _barrier("snapshot_commit")


def save_snapshot(
    state: Array,
    t: float,
    it: int,
    path: str | Path,
    *,
    stats: dict | None = None,
    isnap: int | None = 0,
    carry: Array | None = None,
    carry_names: tuple[str, ...] = (),
    previous_dt: float | None = None,
    layout: StoredLayout | None = None,
    pressure: Array | None = None,
) -> None:
    r"""Save the spectral state to a single-file snapshot.

    The format and write path: the module docstring.  The archive is
    built under a ``.partial`` sibling and renamed into place once
    complete (:func:`write_archive`), so *path* never names a
    half-written snapshot and an interrupted save leaves the previous
    one intact.  On a multi-device mesh the state is first resharded
    onto the I/O layout (:func:`_to_io_layout`); the caller's array is
    left untouched (no buffer donation -- the solver keeps stepping the
    state it has snapshotted).

    Parameters
    ----------
    state:
        Spectral state, shape ``(n_components, *spec_shape)``, complex
        dtype: the perturbation velocity for the base-flow systems,
        the **total** field for the force-driven ones
        (``FlowSpec.total_field``), with any further component a flow
        carries after the velocity (``FlowSpec.n_components``).
    t:
        Current simulation time.
    it:
        Current iteration count.
    path:
        Output path for the snapshot tar file.
    stats:
        Optional ``get_stats`` dict embedded as the
        ``_dnsjax_stats.json`` member (``None`` omits the member).
    isnap:
        Snapshot-lineage index recorded in the metadata.
    carry, carry_names:
        Optional solver-carried fields, ``(len(carry_names),
        *spec_shape)`` in the state's own sharding, written as the
        ``carry/`` member (module docstring); ``None`` writes none.
    previous_dt:
        The time step before *t*, which a CN/AB2 history among *carry*
        needs to be weighted by; ``None`` with no history.
    layout:
        ``None`` (a snapshot of this run) or the
        :class:`StoredLayout` of a reduced-resolution one: *state* is
        then already on the reduced leading axis (wall-normal grid or
        periodic `$k_y$`) at the run's own `$k_z$` / `$k_x$` layout,
        and the reshard drops its high modes down to the layout's
        counts.
    pressure:
        Optional ``(1, *...)`` scalar field in the same layout as
        *state*, written as the ``pressure/`` member; *layout*'s
        ``extra`` must then carry its ``pressure`` entry, which is how
        a reader finds the member.
    """
    n_carry = 0 if carry is None else len(carry_names)
    if layout is None:
        comp_shape = _true_spec_shape()
        modes: tuple[int | None, int | None] = (None, None)
        n_components = None
    else:
        comp_shape = (layout.a, layout.kz, layout.kx)
        modes = (layout.kz, layout.kx)
        n_components = int(state.shape[0])
    if pressure is not None and (
        layout is None or "pressure" not in layout.extra
    ):
        raise ValueError(
            "a pressure member needs a layout whose extra metadata "
            "carries its 'pressure' entry (the reader's key to it)."
        )

    # One reshard per member: collective, so issued by every process
    # alike, before the serial write mode's rank-ordered section.
    members = [("state", _to_io_layout(state, *modes))]
    if n_carry:
        members.append(("carry", _to_io_layout(carry, *modes)))
    if pressure is not None:
        members.append(("pressure", _to_io_layout(pressure, *modes)))

    def meta() -> dict:
        return _metadata(
            t,
            it,
            isnap,
            carry_names if n_carry else (),
            previous_dt=previous_dt if n_carry else None,
            layout=layout,
            n_components=n_components,
        )

    write_archive(
        members,
        comp_shape,
        _zarr3_dtype_name(),
        path,
        meta=meta,
        stats=stats,
    )


def load_snapshot(
    path: str | Path,
) -> tuple[Array, float, int]:
    r"""Load a spectral state from a single-file snapshot.

    Each current device reads a contiguous slab of the file's
    *slowest* axis (the I/O layout, :func:`_io_spec`) and the
    assembled array is resharded back to the solver layout -- an
    exchange of whole planes, not a transpose -- so a snapshot can be
    resumed at any ``(np0, np1)`` configuration.

    Parameters
    ----------
    path:
        Path to the snapshot tar file.

    Returns
    -------
    state:
        Spectral state, shape ``(n_components, *spec_shape)``, in the
        solver layout: the stored field of :func:`save_snapshot`, the
        perturbation velocity or the total field by flow.  The Fourier
        axes are regridded to the current resolution; a wall-bounded
        leading axis keeps the stored length, for
        :func:`regrid_if_needed` (module docstring, "Resolution changes
        at load").
    t:
        Simulation time at snapshot.
    it:
        Iteration count at snapshot.
    """
    path = Path(path)
    meta = read_metadata(path)
    # The stored chunk shape, which the read must match byte for byte.
    # Any of the three axes may differ from the current run's: the
    # leading one because ``res.ny`` changed, the two mode axes because
    # ``res.nx`` / ``res.nz`` did.
    comp_shape = tuple(meta["native_shape"][1:])
    a_src, kz_src, kx_src = comp_shape
    dtype = _np_dtype(meta["dtype"])

    # The leading axis: a Fourier axis for the periodic family (regridded
    # below, like the other two), else the FD wall-normal one, kept at
    # the stored length (the docstring).
    ky_dst = params.res.ny - 1 if _is_periodic() else None
    a_out = a_src if ky_dst is None else ky_dst

    comp_offsets = snapshot_component_offsets(path)
    if _gds_available():
        sharding.print("Snapshot: using GDS path")
        per_device = _read_chunks_gds(path, comp_offsets, comp_shape, dtype)
    else:
        per_device = _read_chunks_host(path, comp_offsets, comp_shape, dtype)

    # The read lands in the I/O layout: contiguous leading-axis slabs
    # zero-padded to a divisible length, carrying the stored true mode
    # counts rather than the solver's padded ones.
    # ``_from_io_layout_core`` undoes all three -- and regrids any axis
    # whose resolution changed -- each where its axis is local.
    io_shape = (
        _n_components(),
        _a_local(a_src, _n_devices()) * _n_devices(),
        kz_src,
        kx_src,
    )
    state = jax.make_array_from_single_device_arrays(
        io_shape,
        NamedSharding(sharding.mesh, _io_spec()),
        per_device,
    )
    solver_shape = (
        _n_components(),
        a_out,
        sharding.nz_spec,
        sharding.nx_spec,
    )
    if _n_devices() > 1 or io_shape != solver_shape:
        state = _from_io_layout_core(state, a_src, kz_src, kx_src, ky_dst)
    return state, meta["t"], meta["it"]


def cnab2_history_names(n_components: int) -> tuple[str, ...]:
    """The ``carried`` names of the CN/AB2 history, one per component."""
    return tuple(f"previous_nonlinear_{i}" for i in range(n_components))


def load_snapshot_carry(
    path: str | Path, names: tuple[str, ...]
) -> Array | None:
    r"""The snapshot's solver-carried fields *names*, or ``None``.

    ``None`` when the archive's ``carry/`` member does not hold them
    all (it may hold others, or not exist), and when any axis differs
    from the current run's: the stored fields were evolved on the old
    grid, so a re-gridded resume does without them (the module
    docstring; ``__main__`` also declines them on any
    trajectory-defining change).  Otherwise the fields in the solver
    layout, ``(len(names), *spec_shape)``, through the same engines and
    reshard as :func:`load_snapshot`.
    """
    path = Path(path)
    offsets = snapshot_carry_offsets(path)
    meta = read_metadata(path)
    held = meta.get("carried") or []
    if offsets is None or not set(names) <= set(held):
        return None
    offsets = {i: offsets[held.index(name)] for i, name in enumerate(names)}
    comp_shape = tuple(meta["native_shape"][1:])
    # The judgement ``regrid_if_needed`` makes for the state
    # (``same_wall_grid``), so the two never disagree about a regrid.
    same_grid = comp_shape == _true_spec_shape() and (
        _is_periodic()
        or (meta.get("wall_normal_grid") is not None and same_wall_grid(meta))
    )
    if not same_grid:
        return None
    a_src, kz_src, kx_src = comp_shape
    dtype = _np_dtype(meta["dtype"])
    if _gds_available():
        per_device = _read_chunks_gds(path, offsets, comp_shape, dtype)
    else:
        per_device = _read_chunks_host(path, offsets, comp_shape, dtype)
    n_carry = len(offsets)
    io_shape = (
        n_carry,
        _a_local(a_src, _n_devices()) * _n_devices(),
        kz_src,
        kx_src,
    )
    carry = jax.make_array_from_single_device_arrays(
        io_shape,
        NamedSharding(sharding.mesh, _io_spec()),
        per_device,
    )
    solver_shape = (n_carry, a_src, sharding.nz_spec, sharding.nx_spec)
    if _n_devices() > 1 or io_shape != solver_shape:
        carry = _from_io_layout_core(carry, a_src, kz_src, kx_src, None)
    return carry


def validate_snapshot_params(
    path: str | Path,
) -> None:
    r"""Check that snapshot metadata matches current parameters.

    Raises :class:`SnapshotMismatchError` when the archive is not a
    checkpoint (:func:`dnsjax.snapshot_meta.checkpoint_refusal`) and on
    critical mismatches: precision, flow system, or a component count
    the flow spec does not give.  Neither the device count nor the
    **resolution** is a reason: every spectral axis is auto-padded to
    divide the mesh (``round_up_padded``), which makes resume
    np-agnostic, and every axis is re-gridded at load -- the Fourier
    ones by :func:`_from_io_layout_core` (zero-padding or truncating
    modes), the wall-normal one by :func:`regrid_if_needed`.
    A changed resolution is still *trajectory-defining*, so it starts a
    new trajectory unless ``init.force_resume`` -- a decision that
    belongs to :func:`dnsjax.parameters.trajectory_defining_changes`,
    not to this function.  Prints warnings for non-critical
    differences, one info line per re-gridded axis, and one when the
    device count differs.  Stored metadata records the *public* field
    names; comparisons run in internal space
    (:func:`dnsjax.flows.registry.internalize_stored`) and messages
    name the public alias.

    Parameters
    ----------
    path:
        Path to the snapshot tar file.
    """
    from .flows.registry import internalize_stored, spec_for

    meta = read_metadata(Path(path))
    refusal = checkpoint_refusal(meta, path)
    if refusal is not None:
        raise SnapshotMismatchError(refusal)
    stored = meta.get("params", {})
    system = meta.get("system") or stored.get("phys", {}).get("system")
    spec = spec_for(system or params.phys.system)
    snap_params = internalize_stored(stored, spec.system)
    current = params.model_dump(mode="json")

    def _public(section: str, key: str) -> str:
        return spec.alias(section, key)

    # Critical: must match exactly.
    critical = {
        ("res", "double_precision"): "precision",
        ("phys", "system"): "flow system",
    }
    for (section, key), label in critical.items():
        snap_val = snap_params.get(section, {}).get(key)
        curr_val = current.get(section, {}).get(key)
        if snap_val is not None and snap_val != curr_val:
            name = _public(section, key)
            raise SnapshotMismatchError(
                f"{label}: snapshot {name}={snap_val}, "
                f"current {name}={curr_val}"
            )

    # The component count is the one shape axis with no regrid: it is
    # fixed by ``phys.system`` (rejected above), so a mismatch here
    # means the metadata and the flow spec disagree.
    native = meta.get("native_shape")
    expected = [_n_components(), *_true_spec_shape()]
    if native is not None and native[0] != expected[0]:
        raise SnapshotMismatchError(
            f"Component count: snapshot {native[0]}, expected {expected[0]}"
        )

    # Resolution changes are re-gridded at load, each axis by its own
    # mechanism; report which, under the flow's public field (internal
    # ``res.nx`` is the axial ``nz`` on the annular flows).  ``ny`` is
    # the FD wall-normal axis for wall-bounded flows and the third
    # Fourier axis for the periodic ones, so its message depends on the
    # family.
    def _resolution_note(key: str, fourier: bool) -> None:
        snap_val = snap_params.get("res", {}).get(key)
        curr_val = current.get("res", {}).get(key)
        if snap_val is None or snap_val == curr_val:
            return
        if fourier:
            how = (
                "spectral zero-padding"
                if curr_val > snap_val
                else "spectral truncation"
            )
        else:
            how = "wall-normal interpolation"
        sharding.print(
            f"Info: {_public('res', key)} changed: {snap_val} -> "
            f"{curr_val} (will regrid by {how})"
        )

    _resolution_note("nx", True)
    _resolution_note("nz", True)
    _resolution_note("ny", _is_periodic())

    # Warnings
    warn_fields = {
        ("phys", "re"): "Reynolds number",
        ("step", "dt"): "time step",
        ("step", "implicitness"): "implicitness",
        ("geo", "lx"): "domain extent",
        ("geo", "lz"): "domain extent",
        ("geo", "tilt_degree"): "tilt angle",
        ("res", "fd_order"): "FD accuracy order",
        ("solver", "backend"): "solver backend",
    }
    for (section, key), label in warn_fields.items():
        snap_val = snap_params.get(section, {}).get(key)
        curr_val = current.get(section, {}).get(key)
        if (section, key, snap_val) == ("solver", "backend", "pallas"):
            snap_val = "banded"  # a former name of the same backend
        if (
            snap_val is not None
            and curr_val is not None
            and snap_val != curr_val
        ):
            sharding.print(
                f"Warning: {label} {_public(section, key)} changed: "
                f"{snap_val} -> {curr_val}"
            )

    snap_np = meta.get("n_devices")
    if snap_np is not None and snap_np != sharding.n_devices:
        sharding.print(
            f"Info: device count {snap_np} -> {sharding.n_devices} "
            f"(np0={sharding.np0}, np1={sharding.np1}; "
            f"np-agnostic resume)"
        )
