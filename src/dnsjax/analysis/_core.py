r"""Shared engine for the JAX-free snapshot analysis API.

Backs :mod:`dnsjax.analysis.snapshot_export` and
:mod:`dnsjax.analysis.snapshot_ops`.  It depends only on NumPy, the
standard library, dnsjax's JAX-free leaf modules
(:mod:`dnsjax.snapshot_meta`, :mod:`dnsjax.harmonics`, :mod:`dnsjax.fd`)
and the JAX-free flow-spec registry (:mod:`dnsjax.flows.registry`, which
pulls :mod:`dnsjax.flow_spec`, every ``flows/*/specs/*`` module and each
installed plugin's spec module), so importing it never pulls in JAX;
every module on that list must stay JAX-free to keep the guarantee.
It holds only while ``src/dnsjax/__init__.py`` stays empty: importing
any ``dnsjax.*`` submodule runs the package ``__init__`` first.
``tests/test_snapshot_export.py`` asserts it.

Snapshot-native layout
----------------------
A component chunk read straight off disk and reshaped to
``(a_size, n_kz, n_kx)`` *is* the snapshot-native layout, the solver's
own (the :mod:`dnsjax.snapshot` module docstring, "On-disk layout"), and
this reader never transposes it.  Axis 2 is always the real-FFT axis
(``n_kx = nx // 2``).  Per family:

==================  =======================  =================
family              spectral axes (as read)  physical axes
==================  =======================  =================
cartesian           (y, kz, kx)              (y, z, x)
cylindrical/annular (r, m, k_axial)          (r, θ, z)
triply-periodic     (ky, kz, kx)             (y, z, x)
==================  =======================  =================

Components are ``(u_x, u_y, u_z)`` for cartesian / triply-periodic and
``(u_z, u_r, u_θ)`` for cylindrical / annular: the stored components *are*
these physical components, each the transform of a real field.  A
flow storing further components, or naming its axes otherwise, labels
them in its spec (``FlowSpec.components``, ``FlowSpec.axis_names``).
Returned components are stored components, one-to-one
(:func:`geometry_info`).

Component order is (streamwise, wall-normal, spanwise) for the
cartesian, triply-periodic, and cylindrical (pipe) families, but
**not** for the annulus: it reuses the pipe's axial-first
``(u_z, u_r, u_θ)`` order, so its streamwise (azimuthal) velocity is
component 2 and its spanwise (axial) is component 0.

Transforms reinstate the omitted Nyquist mode as zero and use NumPy
``ifft`` / ``irfft`` with ``norm="forward"`` (the inverse of the
solver's forward-normalized transform), differentiating in place along
the stored axes -- no transpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy import ndarray

from ..fd import build_diff_matrices
from ..flow_spec import VELOCITY_PARITY, FlowSpec
from ..flows import registry as _registry
from ..harmonics import complex_harmonics, real_harmonics
from ..snapshot_meta import (
    STATE_KIND,
    is_snapshot_file,
    read_snapshot_meta,
    read_snapshot_stats,
    snapshot_component_offsets,
    snapshot_kind,
)

# Flow systems per geometry family, from the JAX-free flow-spec
# registry: a new flow spec extends these automatically.
CARTESIAN_SYSTEMS = frozenset(_registry.cartesian_systems)
CYLINDRICAL_SYSTEMS = frozenset(_registry.cylindrical_systems)
ANNULAR_SYSTEMS = frozenset(_registry.annular_systems)
PERIODIC_SYSTEMS = frozenset(_registry.periodic_systems)
#: Systems whose stored field is the **total** field rather than the
#: perturbation about the laminar profile (``FlowSpec.total_field``):
#: another axis cutting across the geometry sets.
TOTAL_FIELD_SYSTEMS = frozenset(_registry.total_field_systems)

#: Triply-periodic shear-direction box length (fixed length reference):
#: a JAX-free mirror of ``dnsjax.geometries.triply_periodic``'s ``ly``,
#: to change with it.
LY_PERIODIC = 4.0

_NP_DTYPES = {
    "complex128": np.dtype("<c16"),
    "complex64": np.dtype("<c8"),
    # Real chunks: outputs of another kind sharing the container
    # (:func:`dnsjax.snapshot_meta.snapshot_kind`).
    "float64": np.dtype("<f8"),
    "float32": np.dtype("<f4"),
}


# ── Object-like access to embedded params / stats ────────────


class Namespace:
    r"""Recursive read-only view over a nested dict.

    Gives both attribute access (``params.phys.re``) and item access
    (``stats["E'"]`` -- stats keys such as ``E'`` or ``tau'_s,b`` are
    not valid identifiers).  No pydantic dependency.
    """

    __slots__ = ("_data",)

    def __init__(self, data: dict) -> None:
        object.__setattr__(self, "_data", dict(data))

    def _wrap(self, value):
        return Namespace(value) if isinstance(value, dict) else value

    def __getattr__(self, name: str):
        data = object.__getattribute__(self, "_data")
        if name in data:
            return self._wrap(data[name])
        raise AttributeError(name)

    def __getitem__(self, key: str):
        return self._wrap(object.__getattribute__(self, "_data")[key])

    def __contains__(self, key: str) -> bool:
        return key in object.__getattribute__(self, "_data")

    def get(self, key: str, default=None):
        """``self[key]``, or *default* when the key is absent."""
        data = object.__getattribute__(self, "_data")
        return self._wrap(data[key]) if key in data else default

    def keys(self):
        """The keys of the wrapped dict."""
        return object.__getattribute__(self, "_data").keys()

    def items(self):
        """``(key, value)`` pairs, nested dicts wrapped as above."""
        for k in self.keys():
            yield k, self[k]

    def __iter__(self):
        return iter(self.keys())

    def __repr__(self) -> str:
        keys = ", ".join(map(str, self.keys()))
        return f"Namespace({keys})"


def params_namespace(meta: dict) -> Namespace:
    """Internal-named parameter view over snapshot metadata.

    Maps the stored flow-relevant **public** names back to internal
    names and rehydrates the hidden-derived internal fields, the
    internalization :func:`dnsjax.parameters.trajectory_defining_changes`
    applies (:func:`dnsjax.flows.registry.internalize_stored`), so
    downstream code reads ``params.res.nx`` / ``params.geo.lz`` exactly
    as the solver's live singleton would hold them.
    """
    stored = meta["params"]
    system = meta.get("system") or stored.get("phys", {}).get("system")
    return Namespace(
        _registry.internalize_stored(stored, system, rehydrate=True)
    )


# ── Geometry descriptor ──────────────────────────────────────


@dataclass(frozen=True)
class GeometryInfo:
    r"""Axis semantics of a snapshot, in the native axis order.

    The native order is the same on disk and in the solver's spectral
    state; all tuples are indexed by the on-disk axis (0, 1, 2).
    """

    family: str  # "cartesian" | "cylindrical" | "annular" | "triply_periodic"
    walled: bool
    kind: tuple[str, str, str]  # per axis: "grid" | "real" | "complex"
    name: tuple[str, str, str]  # direction name per axis
    n: tuple[int, int, int]  # full physical size per axis
    length: tuple[float | None, ...]  # physical length (None for grid axis)
    # Returned component labels (axis-0 order; ``FlowSpec.components``).
    components: tuple[str, ...]
    wall_normal_axis: int  # physical axis carrying the wall-normal direction
    grid_axis: int | None  # spectral axis stored as a grid (None if periodic)
    # Azimuthal wedge fundamental (``geo.m0``; 1 = full circle, and for
    # every family without an azimuthal direction).  The stored
    # harmonics are the *multiples* ``m = m0 * h``: the physical `$m$`,
    # not the harmonic index ``h``, sets the pipe's axis parity class
    # (:func:`radial_derivative`).
    azimuthal_m0: int = 1
    # Axis-parity class of each component, ``True`` for the `$(-1)^m$`
    # class (``FlowSpec.component_parity``): the cylindrical and
    # annular families; ``None`` elsewhere.
    component_parity: tuple[bool, ...] | None = None
    # The scale factor of the axial direction (axis 2), for a
    # cylindrical flow bent along it (``FlowSpec.analysis_metric``);
    # ``None`` where it is 1.
    metric: AxialMetric | None = None

    def axis_of(self, direction: str) -> int:
        """On-disk axis index of a named direction."""
        try:
            return self.name.index(direction)
        except ValueError:
            raise ValueError(
                f"{self.family} has no direction {direction!r}; "
                f"valid directions are {self.name}."
            ) from None


class AxialMetric(Protocol):
    r"""Scale factor `$h(r, \theta)$` of a cylindrical axial direction.

    A cylindrical flow bent along its axis has the orthogonal scale
    factors `$(1, r, h)$` along `$(r, \theta, z)$`, with `$h$`
    independent of `$z$`; `$h = 1$` is the straight cylinder.  The flow
    supplies one through ``FlowSpec.analysis_metric``, and the operators
    of :mod:`dnsjax.analysis.snapshot_ops` read it through these two
    methods.
    """

    def scale(self, r: ndarray, theta: ndarray) -> ndarray:
        r"""`$h$` at the points *r*, *theta* (broadcast together)."""
        ...

    def product(
        self, field: ndarray, grid, info: GeometryInfo, power: int
    ) -> ndarray:
        r"""A spectral *field* times `$h^p$`, *power* `$p$` 1, -1 or -2.

        *field* and the result are in the stored layout of *info*: the
        radii of *grid* on axis 0, the azimuthal modes on axis 1.  The
        result keeps the stored modes and drops what lies beyond them,
        as the solver's own truncating product does, and every power
        keeps the radial parity class of its input.
        """
        ...


def _axial_metric(spec: FlowSpec, params) -> AxialMetric | None:
    """The flow's :class:`AxialMetric` for *params*, or ``None``."""
    if spec.analysis_metric is None:
        return None
    module, _, attr = spec.analysis_metric.partition(":")
    return getattr(import_module(module), attr)(params)


def geometry_info(params: Namespace) -> GeometryInfo:
    """Build the :class:`GeometryInfo` for a snapshot's parameters.

    The geometry gives the axes; the flow's spec labels the components
    and axes where they differ from the geometry's velocity
    (``FlowSpec.components``, ``axis_names``, ``component_parity``,
    ``analysis_metric``).

    *params* is the :class:`Namespace` view over a snapshot's embedded
    parameters, or the live pydantic ``params`` singleton (the in-process
    tests): both are read through **plain attribute access only**, since a
    pydantic model has no mapping API.  A field that may be absent on one
    of the two takes ``getattr(section, name, default)``.
    """
    system = str(params.phys.system)
    spec = _registry.spec_for(system)
    nx, ny, nz = int(params.res.nx), int(params.res.ny), int(params.res.nz)
    lx, lz = float(params.geo.lx), float(params.geo.lz)

    if system in CARTESIAN_SYSTEMS:
        return GeometryInfo(
            family="cartesian",
            walled=True,
            kind=("grid", "complex", "real"),
            name=spec.axis_names or ("y", "z", "x"),
            n=(ny, nz, nx),
            length=(None, lz, lx),
            components=spec.components or ("u_x", "u_y", "u_z"),
            wall_normal_axis=0,
            grid_axis=0,
        )
    if system in CYLINDRICAL_SYSTEMS or system in ANNULAR_SYSTEMS:
        family = "cylindrical" if system in CYLINDRICAL_SYSTEMS else "annular"
        # Azimuthal length is the wedge extent lz = 2*pi/m0 (m0 = 1 full
        # circle; stored in geo.lz); the real axis (2) is axial (lx).
        return GeometryInfo(
            family=family,
            walled=True,
            kind=("grid", "complex", "real"),
            name=spec.axis_names or ("r", "theta", "z"),
            n=(ny, nz, nx),
            length=(None, lz, lx),
            components=spec.components or ("u_z", "u_r", "u_theta"),
            wall_normal_axis=0,
            grid_axis=0,
            # ``getattr``, not ``Namespace.get`` (the docstring).
            azimuthal_m0=int(getattr(params.geo, "m0", 1) or 1),
            component_parity=spec.component_parity or VELOCITY_PARITY,
            metric=_axial_metric(spec, params),
        )
    if system in PERIODIC_SYSTEMS:
        return GeometryInfo(
            family="triply_periodic",
            walled=False,
            kind=("complex", "complex", "real"),
            name=spec.axis_names or ("y", "z", "x"),
            n=(ny, nz, nx),
            length=(LY_PERIODIC, lz, lx),
            components=spec.components or ("u_x", "u_y", "u_z"),
            wall_normal_axis=0,
            grid_axis=None,
        )
    raise ValueError(
        f"system {system!r} has geometry {spec.geometry!r}, which this "
        "reader has no axis schema for (a new geometry needs a "
        "geometry_info branch)."
    )


# ── Metadata / stats access ──────────────────────────────────


def read_meta(path: str | Path) -> dict:
    """Parsed ``_dnsjax_meta.json`` of a dnsjax snapshot.

    A non-snapshot file raises a ``ValueError`` naming it, not a tar
    parse error.
    """
    path = Path(path)
    if not is_snapshot_file(path):
        raise ValueError(
            f"{path} is not a dnsjax snapshot (an uncompressed tar "
            "with a _dnsjax_meta.json member)."
        )
    return read_snapshot_meta(path)


def read_state_meta(path: str | Path) -> dict:
    """:func:`read_meta`, refusing a tar that holds no solver state.

    Outputs of another kind may share the snapshot container but not
    its meaning (a ``kind`` of their own,
    :func:`dnsjax.snapshot_meta.snapshot_kind`), so the field readers
    turn them away by name rather than misread them as a velocity.
    """
    meta = read_meta(path)
    kind = snapshot_kind(meta)
    if kind != STATE_KIND:
        raise ValueError(
            f"{path} is a {kind!r} file, not a state snapshot; read it "
            "with the reader of the package that wrote it."
        )
    return meta


def read_stats(path: str | Path) -> dict | None:
    """Parsed ``_dnsjax_stats.json`` of a snapshot, or ``None``."""
    return read_snapshot_stats(path)


# ── Diagnostic streams (.dat) ────────────────────────────────


def read_dat(path: str | Path) -> dict[str, ndarray]:
    """Read one ``.dat`` stream into ``{column name: values}``.

    The ``.dat`` streams (``stats.dat``, ``steps.dat``, ...) are
    whitespace-aligned text: a ``#``-commented header row of column
    names, then one row per sample, so parse by **name**, never by
    position.  The first column is always ``t``.  Rows are returned as
    written (including the duplicate a resume leaves at its seam);
    shape ``(n_rows,)`` per column.  Where a resume recorded other
    columns than the run before it, a further header row starts its
    rows, and a column is NaN over the rows that do not record it.
    Values carry
    the ``outs.stats_precision`` significant digits the solver wrote,
    so ``t`` is never a key to align rows across streams on: count
    steps instead.
    """
    path = Path(path)
    blocks: list[tuple[list[str], list[str]]] = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                blocks.append((line.lstrip("#").split(), []))
            elif not blocks:
                raise ValueError(
                    f"{path}: no header row; not a dnsjax .dat stream."
                )
            else:
                blocks[-1][1].append(line)
    parts: list[dict[str, ndarray]] = []
    for header, rows in blocks:
        data = np.loadtxt(rows, ndmin=2) if rows else np.empty((0, 0))
        if rows and data.shape[1] != len(header):
            raise ValueError(
                f"{path}: {data.shape[1]} columns but {len(header)} header "
                "names; the file is truncated or not a dnsjax .dat stream."
            )
        parts.append(
            {
                name: data[:, i] if rows else np.empty(0)
                for i, name in enumerate(header)
            }
        )
    if len(parts) == 1:
        return parts[0]
    names = dict.fromkeys(name for part in parts for name in part)
    return {
        name: np.concatenate(
            [part.get(name, np.full(part["t"].size, np.nan)) for part in parts]
        )
        for name in names
    }


def read_profile(path: str | Path) -> tuple[ndarray, ndarray, ndarray]:
    """Read a ``profile.dat`` stream into ``(t, y, u)``.

    *u*, shape ``(n_rows, n_points)``, is the mean streamwise velocity
    at the times *t* and at the wall-normal points *y*, ascending
    (:mod:`dnsjax.mean_profile`).  Rows and times are
    :func:`read_dat`'s.  Where a resume changed the grid, *y* holds the
    points of both, and a row is NaN at those its own grid lacks.
    """
    columns = read_dat(path)
    t = columns.pop("t")
    names = sorted(columns, key=float)
    y = np.array([float(name) for name in names])
    return t, y, np.stack([columns[name] for name in names], axis=1)


# ── Raw chunk reading (no transpose, minimal I/O) ────────────


def _np_dtype(name: str) -> np.dtype:
    try:
        return _NP_DTYPES[name]
    except KeyError:
        raise ValueError(f"Unsupported snapshot dtype {name!r}.") from None


def read_chunks(
    path: str | Path,
    meta: dict,
    components,
    slab_indices: ndarray | None = None,
    *,
    offsets: dict[int, int] | None = None,
) -> dict[int, ndarray]:
    r"""Read native spectral chunks straight off disk (no transpose).

    Each returned component has the native shape
    ``(a_size, n_kz, n_kx)`` (or ``(len(slab_indices), n_kz, n_kx)``
    when *slab_indices* selects outer-axis slabs).

    *slab_indices* is only valid for the wall-bounded families, whose
    outer axis is the wall-normal direction (a slab is contiguous on
    disk, so each is a single ``seek`` + ``read``) -- and for any other
    output that keeps that axis outermost.

    *offsets* selects another member than ``state/`` -- the
    ``pressure/`` chunk of a reduced snapshot
    (:func:`~dnsjax.snapshot_meta.snapshot_pressure_offsets`); every
    member shares ``native_shape[1:]`` and ``dtype``.
    """
    if offsets is None:
        offsets = snapshot_component_offsets(path)
    _, a_size, n_kz, n_kx = meta["native_shape"]
    dtype = _np_dtype(meta["dtype"])
    itemsize = dtype.itemsize
    plane = n_kz * n_kx

    out: dict[int, ndarray] = {}
    with open(path, "rb") as f:
        for c in components:
            base = offsets[c]
            if slab_indices is None:
                f.seek(base)
                raw = f.read(a_size * plane * itemsize)
                out[c] = (
                    np.frombuffer(raw, dtype=dtype)
                    .reshape(a_size, n_kz, n_kx)
                    .copy()
                )
            else:
                slabs = []
                for i in slab_indices:
                    f.seek(base + int(i) * plane * itemsize)
                    raw = f.read(plane * itemsize)
                    slabs.append(
                        np.frombuffer(raw, dtype=dtype).reshape(n_kz, n_kx)
                    )
                out[c] = np.stack(slabs, axis=0)
    return out


# ── Nearest wall-normal grid points ──────────────────────────


def nearest_unique_indices(grid, points) -> ndarray:
    """Sorted, de-duplicated nearest-grid-point indices for *points*."""
    grid = np.asarray(grid, dtype=float)
    pts = np.atleast_1d(np.asarray(points, dtype=float))
    idx = sorted({int(np.argmin(np.abs(grid - p))) for p in pts})
    return np.array(idx, dtype=int)


# ── Spectral <-> physical transforms (no transpose) ──────────


def _insert_nyquist(a: ndarray, axis: int, n: int) -> ndarray:
    """Reinstate the omitted Nyquist mode (zero) on a full-FFT axis."""
    return np.insert(a, n // 2, 0, axis=axis)


def _append_real_nyquist(a: ndarray, axis: int) -> ndarray:
    """Append the omitted Nyquist mode (zero) on the real-FFT axis."""
    shape = list(a.shape)
    shape[axis] = 1
    return np.concatenate([a, np.zeros(shape, dtype=a.dtype)], axis=axis)


def inverse_transform(field: ndarray, info: GeometryInfo) -> ndarray:
    """Spectral -> physical for one component, in place (no transpose).

    Returns a real array of the physical-space shape.
    """
    out = np.asarray(field)
    real_axis = -1
    for ax in range(3):
        if info.kind[ax] == "complex":
            out = _insert_nyquist(out, ax, info.n[ax])
            out = np.fft.ifft(out, axis=ax, norm="forward")
        elif info.kind[ax] == "real":
            real_axis = ax
    out = _append_real_nyquist(out, real_axis)
    return np.fft.irfft(
        out, n=info.n[real_axis], axis=real_axis, norm="forward"
    )


def forward_transform(field: ndarray, info: GeometryInfo) -> ndarray:
    """Physical -> spectral for one component (inverse of the above)."""
    arr = np.asarray(field)
    real_axis = next(ax for ax in range(3) if info.kind[ax] == "real")
    out = np.fft.rfft(arr.real, axis=real_axis, norm="forward")
    out = np.take(out, np.arange(info.n[real_axis] // 2), axis=real_axis)
    for ax in range(3):
        if info.kind[ax] == "complex":
            out = np.fft.fft(out, axis=ax, norm="forward")
            out = np.delete(out, info.n[ax] // 2, axis=ax)
    return out


def to_physical(field, params: Namespace):
    """Inverse transform a component (or tuple) given a params view."""
    info = geometry_info(params)
    if isinstance(field, (tuple, list)):
        return tuple(inverse_transform(f, info) for f in field)
    return inverse_transform(field, info)


def to_spectral(field, params: Namespace):
    """Forward transform a component (or tuple) given a params view."""
    info = geometry_info(params)
    if isinstance(field, (tuple, list)):
        return tuple(forward_transform(f, info) for f in field)
    return forward_transform(field, info)


# ── Coordinate builders (axis order matches the data) ────────


def physical_grids(info: GeometryInfo, wall_normal_grid) -> tuple:
    """Physical-space coordinates, one array per axis (axis order)."""
    grids = []
    for ax in range(3):
        if info.kind[ax] == "grid":
            grids.append(np.asarray(wall_normal_grid, dtype=float))
        else:
            n, length = info.n[ax], info.length[ax]
            grids.append(np.arange(n) * (length / n))
    return tuple(grids)


def spectral_coords(info: GeometryInfo, wall_normal_grid) -> tuple:
    """Spectral coordinates, one array per axis (axis order).

    Wavenumbers on the Fourier axes, and the wall-normal grid on the
    grid axis of a wall-bounded geometry.
    """
    coords = []
    for ax in range(3):
        kind = info.kind[ax]
        if kind == "grid":
            coords.append(np.asarray(wall_normal_grid, dtype=float))
        elif kind == "real":
            coords.append(
                real_harmonics(info.n[ax]) * (2.0 * np.pi / info.length[ax])
            )
        else:
            coords.append(
                complex_harmonics(info.n[ax]) * (2.0 * np.pi / info.length[ax])
            )
    return tuple(coords)


# ── Differentiation / integration primitives (used by ops) ───


def _broadcast_along(vec: ndarray, axis: int) -> ndarray:
    """*vec* shaped to multiply a 3D field along *axis*."""
    shape = [1, 1, 1]
    shape[axis] = -1
    return np.asarray(vec).reshape(shape)


def fourier_derivative(field: ndarray, axis: int, wavenumber) -> ndarray:
    r"""Exact spectral derivative ``× i k`` along a Fourier *axis*."""
    kvec = 1j * _broadcast_along(np.asarray(wavenumber), axis)
    return np.asarray(field) * kvec


def _matmul_axis(mat: ndarray, field: ndarray, axis: int) -> ndarray:
    """Contract an FD matrix *mat* against *field* along *axis*."""
    moved = np.moveaxis(field, axis, 0)
    m = mat.astype(field.dtype) if np.iscomplexobj(field) else mat
    out = np.tensordot(m, moved, axes=([1], [0]))
    return np.moveaxis(out, 0, axis)


def parity_radial_d1(grid, fd_order: int) -> tuple[ndarray, ndarray]:
    r"""Parity-reduced radial ``D1`` pair ``(even, odd)``.

    Mirrors the solver's construction in
    :mod:`dnsjax.geometries.wall_bounded.cylindrical`: ``D1`` is built
    on the auxiliary mirrored grid ``{-r[::-1], r}`` and reduced with
    the axis parity relation ``u(-r) = (-1)^{m_eff} u(r)``::

        D1_even = D1_pos + D1_ghost_flipped
        D1_odd  = D1_pos - D1_ghost_flipped

    Used for the pipe (cylindrical), whose radial grid reaches the axis
    ``r -> 0``; the annulus has no axis and uses a plain ``D1``.
    """
    rs = np.asarray(grid, dtype=float)
    nr = len(rs)
    aux = np.concatenate([-rs[::-1], rs])
    d1_full, _ = build_diff_matrices(aux, int(fd_order))
    pos = d1_full[nr:, nr:]
    ghost_flipped = d1_full[nr:, :nr][:, ::-1]
    return pos + ghost_flipped, pos - ghost_flipped


def radial_derivative(
    field: ndarray,
    grid,
    fd_order: int,
    info: GeometryInfo,
    parity: str | None = None,
) -> ndarray:
    r"""First derivative along the wall-normal/radial grid axis (axis 0).

    *parity* is ``None`` for the cartesian wall-normal axis and the
    annular radius (a plain ``D1`` matmul).  For the pipe it selects the
    parity-reduced operator per azimuthal mode ``m`` (axis 1):
    ``"even"`` for the ``(-1)^m`` class (``u_z``); ``"odd"`` for the
    ``(-1)^{m+1}`` class (``u_r`` / ``u_θ``).  Callers map component
    labels to the class through :attr:`GeometryInfo.component_parity`
    (``snapshot_ops._parity_classes``).

    The class is set by the **physical** azimuthal wavenumber
    ``m = m0 * h``: axis regularity is a statement about the field on
    the full circle, so an ``m0``-wedge snapshot
    (:attr:`GeometryInfo.azimuthal_m0`) must fold the wedge
    fundamental in exactly as ``cylindrical.Fourier.m_is_even`` does.
    Classifying by the harmonic index ``h`` alone agrees only for odd
    ``m0``; at ``m0 = 2`` it picks the wrong operator for every odd
    ``h`` (measured: 4 % error against the solver's own curl).
    """
    field = np.asarray(field)
    if parity is None:
        gr = np.asarray(grid, dtype=float)
        d1, _ = build_diff_matrices(gr, int(fd_order))
        return _matmul_axis(d1, field, 0)
    if parity not in ("even", "odd"):
        raise ValueError(
            f"parity={parity!r} invalid; use 'even', 'odd' or None. "
            "(A component's label is resolved by snapshot_ops.derivative.)"
        )
    d1_even, d1_odd = parity_radial_d1(grid, fd_order)
    m_even = (complex_harmonics(info.n[1]) * info.azimuthal_m0) % 2 == 0
    use_even = m_even if parity == "even" else ~m_even
    # One matmul per parity class on its own m-subset (not both
    # operators on the full field and a select).
    out = np.empty_like(field)
    out[:, use_even, :] = _matmul_axis(d1_even, field[:, use_even, :], 0)
    out[:, ~use_even, :] = _matmul_axis(d1_odd, field[:, ~use_even, :], 0)
    return out


def derivative_axis(
    field: ndarray,
    axis: int,
    info: GeometryInfo,
    coord: ndarray,
    fd_order: int,
    parity: str | None = None,
) -> ndarray:
    r"""First derivative of a spectral field along one on-disk *axis*.

    Fourier axis: ``× i k`` (exact, per stored mode).  Grid axis
    (always axis 0 for wall-bounded families): the finite-difference
    ``D1`` on *coord*, parity-reduced for the pipe when *parity* is
    set.
    """
    if info.kind[axis] in ("real", "complex"):
        return fourier_derivative(field, axis, coord)
    return radial_derivative(
        field,
        coord,
        fd_order,
        info,
        parity=parity,
    )
