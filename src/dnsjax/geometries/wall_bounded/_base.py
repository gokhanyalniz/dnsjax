r"""Shared infrastructure for wall-bounded geometries.

What the wall-bounded geometry modules (Cartesian, cylindrical,
annular, and any a plugin builds on them) share; geometry-specific
code (operator assembly, IMM iteration, curl, etc.) stays in each
geometry module.

Design notes
------------
Measurements and rejected alternatives: ``docs/design/wall-bounded.md``.
"""

import copy
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial

import jax
import numpy as np
from jax import Array, jit, lax, shard_map
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from ...fd import (
    local_grid_spacing,
    positive_quadrature,
    stencil_decomposition,
)
from ...flows.registry import total_field_systems
from ...operators import (
    complex_harmonics,
    pad_harmonics,
    phys_to_spec_2d,
    real_harmonics,
    spec_to_phys_2d,
)
from ...parameters import derived_params, params
from ...sharding import register_dataclass_pytree, sharding
from ...solvers import _build_banded_operator, _factor_banded_operator
from ...timestep import make_stepper

# ── Spectral transform aliases ──────────────────────────────────


phys_to_spec = phys_to_spec_2d
spec_to_phys = spec_to_phys_2d


# ── Wall-normal matrix application ──────────────────────────────


@register_dataclass_pytree
@dataclass
class YMatrix:
    r"""A square wall-normal FD operator, held for both ways of applying it.

    ``dense`` is the full `$(N, N)$` matrix: the GEMM path of
    :func:`apply_y_matrix`, and what every operator builder, profile
    derivative and host-side reader takes (``.dense``).  ``inner``,
    ``top`` and ``bottom`` are its stencil storage
    (:func:`dnsjax.fd.stencil_decomposition`): the interior band
    ``(N - q_lo - q_hi, q_lo + q_hi + 1)`` and the two near-wall
    corner blocks ``(q_lo, c_lo)`` / ``(q_hi, c_hi)``, all of whose
    sizes are read back from the shapes -- an ``int`` field would be a
    traced leaf (:func:`~dnsjax.sharding.register_dataclass_pytree`).
    Which path a call takes is ``solver.wall_normal_matvec``'s
    (:func:`apply_y_matrix`).

    The FD matrices of the three geometries are held this way (``D1``,
    ``D2``, the annulus's ``A_base``, the pipe's ``D1_pos`` /
    ``A_base_pos``); interpolation matrices, wall rows and the pipe's
    trimmed ghost corners stay plain arrays and always take the GEMM.
    It is not an array: ``np.asarray`` on one raises (a raw use left
    unconverted would otherwise become a silent 0-d object array).
    """

    dense: Array
    inner: Array
    top: Array
    bottom: Array

    @classmethod
    def from_dense(cls, mat: object) -> "YMatrix":
        """Build from a **process-local** square matrix.

        Each part is placed replicated (``sharding.no_shard``) by
        ``sharding.distribute``, and canonicalized to the run's
        precision alike.  The decomposition reads the host values, so
        pass the matrix before it is distributed (every process builds
        the same one).
        """
        mat_np = np.asarray(mat)
        inner, top, bottom = stencil_decomposition(mat_np)
        return cls(
            *(
                sharding.distribute(part, sharding.no_shard)
                for part in (mat_np, inner, top, bottom)
            )
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """The dense shape ``(N, N)``."""
        return self.dense.shape

    def __array__(self, *args: object, **kwargs: object) -> np.ndarray:
        raise TypeError(
            "YMatrix is not an array: take .dense for the (N, N) matrix, "
            "or apply it with apply_y_matrix"
        )


def _wall_normal_stencil() -> bool:
    """Whether a :class:`YMatrix` is applied as a stencil.

    ``solver.wall_normal_matvec``, read at trace time: ``"auto"`` is
    the stencil on CPU and the GEMM elsewhere (the GPU choice is
    unmeasured; :func:`apply_y_matrix`).
    """
    choice = params.solver.wall_normal_matvec
    if choice == "auto":
        return jax.default_backend() == "cpu"
    return choice == "banded"


def _stencil_apply(mat: YMatrix, field: Array, component_axis: int) -> Array:
    """The stencil path of :func:`apply_y_matrix` (same contract).

    Shifted slices of *field* along its wall-normal axis times broadcast
    band columns: the interior band over the rows it covers, each edge
    block as a short sum over its own columns, concatenated.  No padding
    and no transpose, and one pass over a complex *field*: the products
    are element-wise, where JAX keeps a real factor real.
    """
    ax = 0 if field.ndim == 3 or component_axis == 1 else 1
    n = field.shape[ax]
    q_lo, c_lo = mat.top.shape
    q_hi, c_hi = mat.bottom.shape
    m, w = mat.inner.shape

    def col(v: Array) -> Array:
        shape = [1] * field.ndim
        shape[ax] = v.shape[0]
        return v.reshape(shape)

    def rows(start: int, size: int) -> Array:
        return lax.slice_in_dim(field, start, start + size, axis=ax)

    parts = []
    if q_lo:
        top = col(mat.top[:, 0]) * rows(0, 1)
        for j in range(1, c_lo):
            top = top + col(mat.top[:, j]) * rows(j, 1)
        parts.append(top)
    if m:
        mid = col(mat.inner[:, 0]) * rows(0, m)
        for d in range(1, w):
            mid = mid + col(mat.inner[:, d]) * rows(d, m)
        parts.append(mid)
    if q_hi:
        first = n - c_hi
        bottom = col(mat.bottom[:, 0]) * rows(first, 1)
        for j in range(1, c_hi):
            bottom = bottom + col(mat.bottom[:, j]) * rows(first + j, 1)
        parts.append(bottom)
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=ax)


def apply_y_matrix(
    mat: Array | YMatrix, field: Array, component_axis: int = 0
) -> Array:
    r"""Left-multiply along the wall-normal axis with a real matrix.

    Computes ``einsum("ij, jzx -> izx", mat, field)`` for a 3-d
    *field*, or a component-batched contraction for a 4-d *field*.

    **Two paths for an FD matrix.**  A :class:`YMatrix` is applied
    either as the dense GEMM below or as a stencil
    (:func:`_stencil_apply`), per ``solver.wall_normal_matvec``
    (``"auto"``: the stencil on CPU, the GEMM elsewhere); a plain array
    always takes the GEMM.  The two agree to machine precision.  The
    GEMM costs `$2 N_y$` FLOPs per
    output point, almost all of them on structural zeros; the stencil
    costs two per term of the row's own stencil, about 10 terms at
    ``fd_order = 8``, which decides it on CPU, where the GEMM is
    compute-bound (Design notes: "The wall-normal stencil").

    **Layout / transposes (GEMM path).**  When the wall-normal axis is
    **leading** (the 3-d case, or 4-d with ``component_axis == 1`` so
    *field* is `$(N_y, C, N_1, N_2)$`) it is already in GEMM
    contraction position and **no transpose is emitted**.  With
    ``component_axis == 0`` (*field* `$(C, N_y, N_1, N_2)$`) the
    wall-normal axis is interior, so XLA moves it into contraction
    position: a field-sized transpose per call (one emitted for
    ``cuda``, below).  The batched
    IMM/RHS matvecs therefore stack their inputs **y-leading** and pass
    ``component_axis=1``; this keeps the single batched GEMM (one per
    ``D1``/``D2``) yet emits zero transposes (confirmed:
    ``ij, jczx -> iczx`` lowers transpose-free for ``cuda``, vs one
    transpose for ``ij, cjzx -> cizx``).

    A complex *field* is first split into a real trailing re/im axis so
    the contraction runs as a real GEMM: half the FLOPs of the complex
    GEMM that dtype promotion would otherwise produce (a real-by-complex
    ``einsum`` upcasts and runs 4-real-multiply complex arithmetic).
    The split and merge are field-sized elementwise passes that fuse
    with neighbouring ops; the win grows with `$N_y$` (GEMM FLOPs scale
    as `$N_y$` per element, the passes do not).

    Parameters
    ----------
    mat:
        A square FD operator (:class:`YMatrix`), or a plain real matrix
        ``(M, N_y)``, which always takes the GEMM: an interpolation
        matrix, or ``M < N_y`` for partial-row corrections.
    field:
        Real or complex field of shape ``(N_y, N_1, N_2)`` (3-d), or
        4-d with the wall-normal axis at position ``component_axis + 1``
        (so ``(C, N_y, N_1, N_2)`` for ``component_axis == 0``, the
        default, or the transpose-free ``(N_y, C, N_1, N_2)`` for
        ``component_axis == 1``).
    component_axis:
        Position of the leading batch (component) axis of a 4-d
        *field*: ``0`` (wall-normal interior) or ``1`` (wall-normal
        leading, transpose-free).  Ignored for a 3-d *field*.  The
        output preserves the input layout.
    """
    if isinstance(mat, YMatrix):
        if _wall_normal_stencil():
            return _stencil_apply(mat, field, component_axis)
        mat = mat.dense
    if jnp.iscomplexobj(field) and not jnp.iscomplexobj(mat):
        f = jnp.stack([field.real, field.imag], axis=-1)
        if field.ndim == 3:
            out = jnp.einsum("ij, jzxr -> izxr", mat, f)
        elif component_axis == 1:
            out = jnp.einsum("ij, jczxr -> iczxr", mat, f)
        else:
            out = jnp.einsum("ij, cjzxr -> cizxr", mat, f)
        return lax.complex(out[..., 0], out[..., 1])
    if field.ndim == 3:
        return jnp.einsum("ij, jzx -> izx", mat, field)
    if component_axis == 1:
        return jnp.einsum("ij, jczx -> iczx", mat, field)
    return jnp.einsum("ij, cjzx -> cizx", mat, field)


# ── Linear coupling to a profile (FFT-free) ─────────────────────


def has_base_profile() -> bool:
    r"""Whether the configured flow evolves a perturbation about a profile.

    ``False`` for a total-field flow (``FlowSpec.total_field``, collected
    in :data:`dnsjax.flows.registry.total_field_systems`), whose
    ``base_flow`` and ``curl_base_flow`` are zero, so that it forms no
    base-flow coupling at all.  A trace-time Python ``bool`` read off the
    configuration, never a flow field: a field would be a traced pytree
    leaf.
    """
    return params.phys.system not in total_field_systems


def base_shear(
    base_flow: Array,
    curl_base_flow: Array,
    inv_r: Array | None = None,
    padded: bool = True,
) -> tuple[Array, Array | None, Array]:
    r"""The profiles of the base-flow coupling's pointwise part.

    The linear base-flow coupling is taken in the convective form
    `$L(\mathbf{U}; \mathbf{u}') = -(\mathbf{U}\cdot\nabla)\mathbf{u}'
    - (\mathbf{u}'\cdot\nabla)\mathbf{U}$`, for a parallel profile
    `$\mathbf{U} = (U_0, 0, U_2)$`, a function of the wall-normal
    coordinate alone, in the triad `$(x, y, z)$` or `$(z, r, \theta)$`,
    the wall-normal direction second.  With `$\mathbf{c} =
    \nabla\times\mathbf{U}$` it is

    .. math::
        L = -\mathrm{i}a\,\mathbf{u}' + (u_1 g_0,\ u_2 g_1,\ u_1 g_2),
        \qquad a = k_0 U_0 + k_2 U_2, \qquad g = (c_2,\ 2U_2/r,\ -c_0),

    `$k_0$` and `$k_2$` the wavenumbers along components 0 and 2
    (`$k_2 = m/r$` in the cylindrical family, whose metric term `$g_1$`
    is; it is absent without *inv_r*).  Per Fourier mode it is pointwise
    in the wall-normal coordinate: no transform, no wall-normal
    derivative of `$\mathbf{u}'$`, and so no product-rule defect (module
    docstring, Design notes: "The base-flow coupling's form").  Its
    contract is the parallel profile, `$U_1 = c_1 = 0$`, which every
    base flow and every ``frozen_profile_flow`` builder delivers, and
    which this reads nowhere.

    This returns `$g$`; :func:`add_base_advection` adds the rest.  A
    profile commutes with the wall-parallel transforms and their
    truncation, so :func:`dnsjax.rhs.get_nonlin` forms the `$g$` part in
    its physical product (its *base_shear*): to rounding the spectral
    product, which is what :func:`linear_coupling` forms, at no pass
    over a field.

    Parameters
    ----------
    base_flow, curl_base_flow:
        `$\mathbf{U}$` and `$\nabla\times\mathbf{U}$`, ``(3, N, 1, 1)``.
    inv_r:
        `$1/r$`, ``(N, 1, 1)``, in the cylindrical family; ``None`` in
        the Cartesian one.
    padded:
        Whether to return the profiles on the physical grid's
        wall-normal rows (``N + sharding.ny_y_pad``, zero on the
        padding) or on the spectral fields' ``N``.

    Returns
    -------
    :
        `$(g_0, g_1, g_2)$`, each ``(rows, 1, 1)``; `$g_1$` is ``None``
        without *inv_r*.
    """

    def rows(profile: Array) -> Array:
        if not (padded and sharding.ny_y_pad):
            return profile
        return jnp.pad(profile, ((0, sharding.ny_y_pad), (0, 0), (0, 0)))

    swirl = None if inv_r is None else rows(2.0 * base_flow[2] * inv_r)
    return rows(curl_base_flow[2]), swirl, rows(-curl_base_flow[0])


def frame_term(state: Array, k0: Array) -> Array | None:
    r"""The moving frame's term on *state*; ``None`` in the laboratory frame.

    `$+\mathrm{i}k_0 U_{grid}\,\mathbf{u}'$`, the advection by the
    frame velocity ``derived_params.u_grid`` along component 0
    (Cartesian `$x$`, cylindrical `$z$`).  It is diagonal in the modes
    and in the components, hence the same expression on the physical
    triad, on the solver basis and on a tensor slot (module docstring,
    Design notes: "The moving frame's convective form").  Each
    geometry's ``_get_rhs_core`` and ``_l_bf`` add it on a line of
    their own, apart from the base-flow coupling: a total-field flow
    forms no coupling (:func:`has_base_profile`) and keeps this term.

    Parameters
    ----------
    state:
        The spectral slots to advect, ``(n, N, ...)``: a state without
        the pipe's trailing carried slots, which have no right-hand
        side.
    k0:
        The wavenumber along component 0, broadcastable against a slot.

    Returns
    -------
    :
        The term, shaped as *state*, or ``None`` when the frame
        velocity is zero.  The branch is taken at trace time: a jitted
        caller keeps the frame it was traced in.
    """
    u_grid = derived_params.u_grid
    if u_grid == 0:
        return None
    return (1j * u_grid) * k0 * state


def add_base_advection(
    rhs: Array,
    state: Array,
    base_flow: Array,
    k0: Array,
    k2: Array,
    frame: Array | None = None,
    barrier: bool = True,
) -> Array:
    r"""*rhs* plus the advection of *state* by the profile, one array.

    `$\mathrm{rhs} - \mathrm{i}(k_0 U_0 + k_2 U_2)\,\mathbf{u}'$`: the
    part of the convective coupling that :func:`base_shear` (which
    states it) leaves.  It is diagonal in the modes and in
    the components, hence the same expression on the physical triad and
    on the solver basis (:func:`to_pm_basis` commutes with it).  Each
    geometry's ``_get_rhs_core`` calls it, only for a flow with a
    profile (:func:`has_base_profile`), on the right-hand side it has
    otherwise finished (basis conversion and body force included) and on
    the state it was handed; :func:`linear_coupling` does on the rest of
    the linear coupling.

    The sum is elementwise in *rhs* and in *state*, so it joins the pass
    that forms *rhs* from the forward transforms' output rather than
    make one of its own.  The coefficient is applied as
    `$(k_0 U_0)\,\mathbf{u}' + (k_2 U_2)\,\mathbf{u}'$`, each factor a
    product of two one-dimensional arrays, never as the full field
    `$k_0 U_0 + k_2 U_2$`.  The sum passes one
    :func:`jax.lax.optimization_barrier`, so that its consumers read
    one array, unless *barrier* is off.  Measurements, and what each of
    these choices is worth: the module docstring, Design notes, "The
    base-flow coupling's cost".

    Parameters
    ----------
    rhs:
        The right-hand side without the advection, ``(3, N, ...)``.
    state:
        The spectral velocity, ``(3, N, ...)``, in the basis of *rhs*.
    base_flow:
        `$\mathbf{U}$`, ``(3, N, 1, 1)``.
    k0, k2:
        The wavenumbers along components 0 and 2: Cartesian `$k_x$`,
        `$k_z$`; cylindrical the axial `$k_z$` and `$m/r$`.  Arguments,
        since ``fourier.kz`` names a different axis in the two families.
    frame:
        A further spectral term for the same pass
        (:func:`frame_term`'s), or ``None``.
    barrier:
        Off in the right-hand side that also takes the physical-space
        measurements (the first of a measured step), where the barrier
        costs the pipe one field and saves the other flows next to none.
    """
    advection = (k0 * base_flow[0]) * state + (k2 * base_flow[2]) * state
    total = rhs - 1j * advection
    if frame is not None:
        total = total + frame
    return lax.optimization_barrier(total) if barrier else total


def zero_coupling() -> Array:
    """A zero three-component spectral field.

    What :func:`linear_coupling` returns when it has no term to form (a
    total-field flow with the mean-flow coupling off, in the laboratory
    frame): allocated on the mesh, never broadcast from a host value.
    """
    return jnp.zeros(
        shape=(3, *sharding.spec_shape),
        dtype=sharding.complex_type,
        out_sharding=sharding.spec_vector_shard,
    )


def base_flow_coupling(
    u: Array,
    omega: Array,
    base_flow: Array,
    curl_base_flow: Array,
    shear: tuple[Array, Array | None, Array] | None = None,
) -> Array:
    r"""The linear coupling to a profile in the rotational form.

    `$\mathbf{u}' \times \nabla\times\mathbf{U} + \mathbf{U} \times
    \boldsymbol{\omega}'$`: the two linear cross-product terms of the
    rotational nonlinear form (:mod:`dnsjax.rhs`), as a component-wise
    expression in a local orthonormal basis -- Cartesian `$(x, y, z)$` or the
    cylindrical `$(z, r, \theta)$` triad (both right-handed, so the standard
    cross-product formula applies).  All inputs are in the **same**
    representation; *base_flow* / *curl_base_flow* are the wall-normal (or
    radial) profiles `$(3, N, 1, 1)$`, broadcast over the Fourier axes.
    Evaluated with `$\boldsymbol{\omega}'$` already in hand (spectral curl),
    this needs **no Fourier transform**.  :func:`linear_coupling` uses it
    for the instantaneous mean-flow coupling
    (``step.implicit_mean_coupling``), the mean profile in place of
    `$\mathbf{U}$`, the mean part of the solver's rotational
    self-advection.  The base-flow coupling is the convective one
    (:func:`base_shear`): this form's gradient part,
    `$\nabla(\mathbf{U}\cdot\mathbf{u}')$` in the continuum, is a discrete
    gradient only to the finite-difference product-rule error (module
    docstring, Design notes: "The base-flow coupling's form").  Its
    pointwise part joins the same expression through *shear*,
    :func:`base_shear`'s unpadded profiles `$g$`, as
    `$(u_1 g_0,\ u_2 g_1,\ u_1 g_2)$`.
    """
    u0, u1, u2 = u[0], u[1], u[2]
    w0, w1, w2 = omega[0], omega[1], omega[2]
    U0, U1, U2 = base_flow[0], base_flow[1], base_flow[2]
    c0, c1, c2 = curl_base_flow[0], curl_base_flow[1], curl_base_flow[2]
    terms = [
        (u1 * c2 - u2 * c1) + (U1 * w2 - U2 * w1),
        (u2 * c0 - u0 * c2) + (U2 * w0 - U0 * w2),
        (u0 * c1 - u1 * c0) + (U0 * w1 - U1 * w0),
    ]
    if shear is not None:
        terms = [
            term if g is None else term + v * g
            for term, g, v in zip(terms, shear, (u1, u2, u1), strict=True)
        ]
    return jnp.array(terms)


def linear_coupling(
    state: Array,
    curl_fn: Callable[[Array], Array],
    k0: Array,
    profile: tuple[Array, Array, Array, Array | None] | None,
    solver_basis: bool = False,
) -> Array:
    r"""The linear coupling of every geometry's ``_l_bf``, FFT-free.

    Up to three terms, each formed only where the configuration has it:

    - the base-flow coupling in the convective form (:func:`base_shear`
      states it), for a flow with a *profile*;
    - with ``params.step.implicit_mean_coupling`` (default on) the
      coupling to the instantaneous mean flow,
      `$\mathbf{u}'\times\nabla\times\bar{\mathbf{u}}' +
      \bar{\mathbf{u}}'\times\boldsymbol{\omega}'$`
      (:func:`base_flow_coupling`), the mean part of the rotational
      self-advection.  It costs one *curl_fn* and one collective for the
      two mean profiles (:func:`extract_mean_modes`):
      `$\nabla\times\bar{\mathbf{u}}' = \overline{\boldsymbol{\omega}}'$`,
      the curl being linear and mode-diagonal;
    - the moving-frame term (:func:`frame_term`).

    They are formed as the right-hand side forms them, the pointwise part
    in the products and the advection after the basis change
    (:func:`add_base_advection`), so one pass over the fields makes all
    three.  With a profile or without, one barrier hands the consumers
    one array (module docstring, Design notes: "The base-flow coupling's
    cost").

    Parameters
    ----------
    state:
        The spectral velocity, ``(3, N, ...)``, in the geometry's own
        basis, without the pipe's trailing carried slots.
    curl_fn:
        The geometry's spectral curl, on the physical triad.
    k0:
        The wavenumber along component 0.
    profile:
        ``(base_flow, curl_base_flow, k2, inv_r)``, *inv_r* ``None`` in
        the Cartesian family; ``None`` for a total-field flow
        (:func:`has_base_profile`).
    solver_basis:
        Whether *state* is on the `$(u_z, u_+, u_-)$` basis
        (:func:`to_pm_basis`).

    Returns
    -------
    :
        The coupling, ``(3, N, ...)``, in the basis of *state*; zeros
        for a flow with nothing to form.
    """
    shear = None
    if profile is not None:
        base_flow, curl_base_flow, k2, inv_r = profile
        shear = base_shear(base_flow, curl_base_flow, inv_r, padded=False)
    out = None
    if params.step.implicit_mean_coupling or shear is not None:
        u = from_pm_basis(state) if solver_basis else state
        if params.step.implicit_mean_coupling:
            # One collective for the pair: this runs once per corrector
            # iteration under cnab2 / the split corrector, and the psum
            # is latency-bound.
            omega = curl_fn(u)
            mean_u, mean_om = extract_mean_modes(u, omega)
            out = base_flow_coupling(
                u,
                omega,
                mean_u[:, :, None, None],
                mean_om[:, :, None, None],
                shear,
            )
        else:
            g0, g1, g2 = shear
            swirl = jnp.zeros_like(u[1]) if g1 is None else u[2] * g1
            out = jnp.array([u[1] * g0, swirl, u[1] * g2])
        if solver_basis:
            out = to_pm_basis(out)
    frame = frame_term(state, k0)
    if profile is not None:
        return add_base_advection(out, state, base_flow, k0, k2, frame)
    if frame is not None:
        out = frame if out is None else out + frame
    return zero_coupling() if out is None else lax.optimization_barrier(out)


# ── Decoupled u± solver basis (cylindrical / annular) ───────────


def to_pm_basis(state: Array) -> Array:
    r"""Physical components `$\to$` decoupled solver basis.

    Maps `$(u_z, u_r, u_\theta)$` to the solver's decoupled form
    `$(u_z, u_+, u_-)$` with `$u_\pm = u_r \pm i\,u_\theta$` -- the
    basis that diagonalizes the cylindrical/annular vector Laplacian
    per azimuthal mode (the geometry module docstrings), in which the
    whole time stepper works.

    This is the boundary between the two representations: physical
    outside the solver (snapshots, diagnostics, extension streams,
    initial conditions, analysis), decoupled inside it, crossed at most
    once per state (:mod:`dnsjax.__main__`).  Elementwise on the
    leading, unsharded component axis, so it needs no collective and
    applies unchanged to a single mode column ``(3, N_y)``.  A flow
    carrying more components supplies its own map covering them;
    inverse: :func:`from_pm_basis`.
    """
    u_r, u_theta = state[1], state[2]
    return jnp.stack([state[0], u_r + 1j * u_theta, u_r - 1j * u_theta])


def from_pm_basis(state: Array) -> Array:
    r"""Decoupled solver basis `$\to$` physical components.

    Inverse of :func:`to_pm_basis`: `$u_r = (u_+ + u_-)/2$`,
    `$u_\theta = (u_+ - u_-)/(2i)$`.
    """
    u_plus, u_minus = state[1], state[2]
    return jnp.stack(
        [
            state[0],
            (u_plus + u_minus) / 2,
            -1j * (u_plus - u_minus) / 2,
        ]
    )


# ── Base-flow padding ───────────────────────────────────────────


def pad_base_flow(flow: object) -> None:
    r"""Precompute the y-padded advecting profile of the CFL diagnostic.

    Sets ``flow.base_flow_adv_padded``, the base velocity *as seen in the
    moving frame of reference*, `$\mathbf{U} - U_{grid}\,
    \hat{\mathbf{e}}_0$` (``derived_params.u_grid``; component 0 is the
    grid-translation direction -- streamwise `$x$` for Cartesian, axial
    `$z$` for cylindrical / annular), zero-padded along the wall-normal
    axis by ``sharding.ny_y_pad`` rows to match the physical-space fields
    of :mod:`dnsjax.fft`, so the CFL needs no per-call ``jnp.pad``.  When
    no padding is needed and `$U_{grid} = 0$` it aliases ``base_flow``.
    It is read **only** by the CFL diagnostic
    (:func:`dnsjax.measurements.get_cfl` via each geometry's
    ``_get_rhs_measured``), so the reported CFL is the frame-relative
    advection.  The base-flow coupling reads the unpadded laboratory-frame
    ``base_flow`` / ``curl_base_flow`` (:func:`base_shear` pads the
    profiles its pointwise part takes into the physical product), and
    the frame term is its own convective term,
    `$+ i k_0 U_{grid} \mathbf{u}'$` (:func:`frame_term`), added in
    each geometry's ``_get_rhs_core`` / ``_l_bf`` (Design notes: "The
    moving frame's convective form").

    Called by each flow subclass at the end of its
    ``__post_init__``, after ``base_flow`` is set.
    """
    # Shift component 0 (grid direction) on the unpadded profile so
    # the wall-normal padding rows stay zero.
    u_grid = derived_params.u_grid
    base_flow_adv = (
        flow.base_flow if u_grid == 0 else flow.base_flow.at[0].add(-u_grid)
    )
    if sharding.ny_y_pad:
        ypad = ((0, 0), (0, sharding.ny_y_pad), (0, 0), (0, 0))
        flow.base_flow_adv_padded = jnp.pad(base_flow_adv, ypad)
    else:
        flow.base_flow_adv_padded = base_flow_adv


def frozen_profile_flow(
    flow: object, base_flow: Array, curl_base_flow: Array
) -> object:
    r"""Return a flow copy with the base profile replaced (TG hook).

    Linearize the solver around an arbitrary wall-normal *total*
    profile `$\mathbf{U}(y)$` by swapping the base flow that the linear
    coupling `$L(\mathbf{U}; \mathbf{u}') =
    -(\mathbf{U}\cdot\nabla)\mathbf{u}' -
    (\mathbf{u}'\cdot\nabla)\mathbf{U}$` reads
    (:func:`base_shear`, each geometry's ``_get_rhs_core``
    and ``_l_bf``).  Only ``base_flow`` / ``curl_base_flow`` (and the
    CFL's padded profile, refreshed by :func:`pad_base_flow`) depend on
    the profile; the viscous `$H_k$`, pressure `$L_k$` and
    influence-matrix operators are profile-independent, so the returned
    shallow copy shares them.

    Used by :mod:`dnsjax.analysis.transient_growth`; each wall-bounded
    flow module wraps it in a ``frozen_profile_flow(profile)`` builder
    that constructs the geometry's ``(3, Ny, 1, 1)`` profile pair.  A
    flow is a registered pytree, so a stepper built once retraces on
    neither the copy nor a later profile swap.

    Parameters
    ----------
    flow:
        The module-level flow singleton to copy.
    base_flow, curl_base_flow:
        The replacement `$\mathbf{U}$` and `$\nabla\times\mathbf{U}$`,
        shape ``(3, Ny, 1, 1)`` in the geometry's local basis
        (Cartesian `$(x, y, z)$`, cylindrical / annular `$(z, r,
        \theta)$`) -- matching the layout the flow's own base-flow
        constructor produces.
    """
    new = copy.copy(flow)
    new.base_flow = base_flow
    new.curl_base_flow = curl_base_flow
    pad_base_flow(new)
    return new


# ── Mean-mode extraction ───────────────────────────────────────


def extract_mean_modes(*states: Array) -> tuple[Array, ...]:
    r"""Extract the mean Fourier mode of several states in one collective.

    The variadic form of :func:`extract_mean_mode`: each argument is
    sliced at `$k_z = k_x = 0$` **inside** one ``shard_map`` body, the
    resulting `$(C_i, N_y)$` columns are concatenated, and a single
    ``psum`` replicates the lot.  Returns one array per argument, in
    order, each shaped ``(C_i, N_y)``.

    Use it wherever two mean modes are wanted at the same point.  It
    saves collectives, not arithmetic (the slice is `$O(C N_y)$` either
    way), and collectives bound this function: the payload is a few kB,
    so an all-reduce of it is pure latency, per *call*, not per byte.
    Halving the call count halves the cost, the more so with more ranks
    and a slower interconnect (a gloo/TCP CPU run being the extreme).

    Nor need a caller **stack** two fields to make one call, which
    would materialize a field-sized copy, written, read once and
    discarded on every call: a ``shard_map`` operand crosses a
    manual-sharding boundary, so XLA cannot sink the interior
    ``[:, :, 0, 0]`` slice back out into the producer.  Separate fields
    cost nothing (each is an array the caller already holds; a bare
    ``x[None]`` on a `$(N_y, N_{k_z}, N_{k_x})$` field is a degenerate
    reshape, not a copy).

    **Bit-identical to the same number of separate calls**, and
    independent of the collective's reduction order: exactly one device
    contributes a non-zero column and every other contributes exact
    zeros, and adding zeros is exact.  What it saves: Design notes, "One
    collective for several mean modes".

    Parameters
    ----------
    *states:
        Spectral states, each ``(C_i, N_y, N_{k_z}, N_{k_x})`` on
        ``sharding.spec_vector_shard``.  They must agree on `$N_y$` and
        on the two sharded extents; `$C_i$` may differ.

    Returns
    -------
    :
        One ``(C_i, N_y)`` array per argument, replicated across
        devices.
    """

    def _local(*shards: Array) -> Array:
        # A single-argument call must compile to the bare slice and
        # psum (``extract_mean_mode``), so no 1-element concatenate.
        firsts = (
            shards[0][:, :, 0, 0]
            if len(shards) == 1
            else jnp.concatenate([s[:, :, 0, 0] for s in shards], axis=0)
        )
        is_source = (lax.axis_index("np0") == 0) & (lax.axis_index("np1") == 0)
        return lax.psum(
            jnp.where(is_source, firsts, jnp.zeros_like(firsts)),
            ("np0", "np1"),
        )

    stacked = shard_map(
        _local,
        mesh=sharding.mesh,
        in_specs=(sharding.spec_vector_shard,) * len(states),
        out_specs=P(None, None),
    )(*states)

    out: list[Array] = []
    start = 0
    for state in states:
        n = state.shape[0]
        out.append(stacked[start : start + n])
        start += n
    return tuple(out)


def extract_mean_mode(state: Array) -> Array:
    r"""Extract the mean Fourier mode from a spectral state.

    Given a wall-bounded spectral state of shape
    ``(C, N_y, N_{k_z}, N_{k_x})`` where `$k_z$` is sharded
    by ``np0`` and `$k_x$` by ``np1``, returns the
    `$k_z = k_x = 0$` mode of shape ``(C, N_y)`` in
    `$O(N_y)$` work per device via ``shard_map`` + ``psum``.

    The one-argument case of :func:`extract_mean_modes`, which skips its
    concatenate at ``n = 1``.  Reach for the variadic form whenever two
    mean modes are wanted at once (:func:`extract_mean_modes` says
    why).

    For a quantity derived from the mean mode, extract first and
    operate on the ``(C, N_y)`` column whenever the two commute: the
    extraction is `$O(N_y)$` per device, the field-wide operation is
    not.

    Parameters
    ----------
    state:
        Shape ``(C, N_y, N_{k_z}, N_{k_x})``.

    Returns
    -------
    :
        Shape ``(C, N_y)``, replicated across devices.
    """
    return extract_mean_modes(state)[0]


@partial(jit, static_argnames=("direction", "to_physical"))
def streamwise_profile(
    state: Array,
    base_flow: Array,
    direction: tuple[float, float, float],
    to_physical: Callable[[Array], Array] | None = None,
) -> Array:
    r"""The mean streamwise velocity of the total field, ``(N_y,)``.

    The `$k_x = k_z = 0$` mode of `$\mathbf{d}\cdot(\mathbf{U} +
    \mathbf{u})$` on the wall-normal grid, real: what the flow modules'
    ``get_streamwise_profile`` returns.  *state* is in the **solver**
    basis, its leading three slots the velocity, and *to_physical*
    (:func:`from_pm_basis` in the curvilinear geometries) takes those
    three to physical components after the extraction, on one column
    and not on the field.  *base_flow* is the flow's ``(3, N_y, 1, 1)``
    `$\mathbf{U}$`, zero where the total field is integrated;
    *direction* is the streamwise unit vector `$\mathbf{d}$` in physical
    components.
    """
    # Every slot, then the three: a slice of the field ahead of the
    # extraction would be a copy of it (``extract_mean_modes``).
    mean = extract_mean_mode(state)[:3]
    if to_physical is not None:
        mean = to_physical(mean)
    total = mean.real + base_flow[:, :, 0, 0]
    return jnp.asarray(direction, dtype=total.dtype) @ total


# ── The factors' vanishing pivot ────────────────────────────────


def report_vanishing_pivot(second: np.ndarray, fd_order: int) -> None:
    r"""Name the wavenumbers a stretched grid's factors cannot take.

    *second* is a channel's `$D_2$` or an annulus' `$D_2 + D_1/r$`.
    Where its first interior diagonal entry `$\alpha$` is positive, the
    no-pivot LU of `$\alpha' I - D_2$` meets a vanishing pivot at
    `$\alpha' = \alpha$` (``docs/design/solvers.md``, "Element growth of
    the no-pivot factors").  One startup line then says so (main
    process); there is none on a CGL grid, below ``fd_order`` 8, or
    with ``solver.backend = "dense"``, which pivots.
    """
    alpha = float(second[1, 1])
    if alpha <= 0 or params.solver.backend == "dense":
        return
    sharding.print(
        f"This stretched grid at res.fd_order = {fd_order} has a "
        "vanishing pivot in the banded solves for a mode with k^2, or "
        f"k^2 + 1/(c nu dt), near {alpha:.4g}. A run that has one at its "
        "start is refused; the operators an adaptive dt rebuilds are not "
        "checked. res.fd_order 6 or geo.grid_type 'cgl' avoids it."
    )


# ── Norms and integration ───────────────────────────────────────


#: Non-CGL grids whose quadrature order was already reported, as
#: ``(label, n, order)``: the IC builders build the grid again, and one
#: startup line per grid is enough.
_quadrature_order_reported: set[tuple[str, int, int]] = set()


def quadrature_weights(
    build: Callable[[int], np.ndarray], fd_order: int, label: str, n: int
) -> np.ndarray:
    r"""A non-CGL grid's weights: the highest positive order up to *fd_order*.

    :func:`dnsjax.fd.positive_quadrature` of *build* (an order ->
    weights map: the composite rule on the grid, or the pipe's
    axis-augmented one), so every energy and corrector norm stays
    definite.  When the order falls below *fd_order*, one startup line
    names it (main process, once per *label* and *n*).
    """
    w, order = positive_quadrature(build, fd_order)
    key = (label, n, order)
    if order < fd_order and key not in _quadrature_order_reported:
        _quadrature_order_reported.add(key)
        sharding.print(
            f"{label} quadrature: order {order}, the highest up to "
            f"fd_order = {fd_order} whose weights are all positive."
        )
    return w


def integrate_scalar(scalar_data: Array, y_weights: Array) -> Array:
    r"""Quadrature integral using precomputed weights.

    Returns `$\sum_j w_j\,f(y_j)$` where `$w_j$` are the geometry's
    precomputed quadrature weights (its grid builder's ``y_weights``:
    spectral on the CGL grids, :func:`quadrature_weights` otherwise).

    Parameters
    ----------
    scalar_data:
        1-D array of function values at grid points,
        shape ``(N,)``.
    y_weights:
        Precomputed quadrature weights, shape ``(N,)``.
    """
    return jnp.dot(y_weights, scalar_data)


def get_inprod(
    vector_spec_1: Array,
    vector_spec_2: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""Volume-averaged L2 inner product in spectral space.

    Fourier modes on the two periodic axes are summed first,
    then the resulting wall-normal profile is integrated with
    precomputed quadrature weights.

    Parameters
    ----------
    vector_spec_1, vector_spec_2:
        Spectral velocity fields, shape
        ``(C, N_wall, N_mode1, N_mode2)``.
    k_metric:
        Hermitian-symmetry weight for the real FFT axis.
    y_weights:
        Quadrature weights for wall-normal integration.
    """
    return (
        integrate_scalar(
            jnp.sum(
                jnp.conj(vector_spec_1) * k_metric * vector_spec_2,
                axis=(0, 2, 3),
            ).real,
            y_weights,
        )
        / derived_params.volume_fac
    )


def get_norm2(
    vector_spec: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""Squared L2 norm `$\|u\|^2 = \langle u, u \rangle$`."""
    return get_inprod(vector_spec, vector_spec, k_metric, y_weights)


def get_norm(
    vector_spec: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""L2 norm `$\|u\| = \sqrt{\langle u, u \rangle}$`."""
    return jnp.sqrt(get_norm2(vector_spec, k_metric, y_weights))


def mean_mode_energy(profile: Array, y_weights: Array) -> Array:
    r"""Energy `$\langle \bar u^2 \rangle / 2$` of a mean profile.

    *profile* ``(N,)`` is one component of a field's
    `$k_x = k_z = 0$` mode, real (:func:`extract_mean_mode`), and the
    result is that component's share of the mode in the field's
    ``get_norm2 / 2``.  The wall-normal component of the mode vanishes
    by continuity, so the field's energy less the streamwise and the
    spanwise share is that of the fluctuations about the mean over the
    two periodic directions.  *y_weights* are the norm's: on the pipe
    those of an even integrand, which a square is for either component.
    """
    return integrate_scalar(profile**2, y_weights) / (
        2 * derived_params.volume_fac
    )


def get_pert_enstrophy(
    state: Array,
    D1: YMatrix,
    k2: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""Perturbation enstrophy for Cartesian wall-bounded flows.

    Uses the identity
    `$\Omega' = \langle |\nabla \mathbf{u}'|^2 \rangle$`,
    split into horizontal and wall-normal contributions:

    .. math::
        \Omega' = \langle (k_x^2 + k_z^2)\,|\mathbf{u}'|^2
        \rangle
        + \langle |\partial_y \mathbf{u}'|^2 \rangle

    Parameters
    ----------
    state:
        Spectral velocity, shape ``(3, Ny, Nkz, Nkx)``.
    D1:
        First-derivative FD matrix (:class:`YMatrix`, ``(Ny, Ny)``).
    k2:
        `$k_x^2 + k_z^2$`, shape ``(1, Nkz, Nkx)``.
    k_metric:
        Hermitian-symmetry weight for the real FFT axis.
    y_weights:
        Quadrature weights for wall-normal integration.

    Notes
    -----
    This is the *physical* definition, and it is positive-definite by
    construction (a Gram form in positive quadrature weights), so it
    can never report a negative dissipation -- the right property for
    a monitoring stream.  It is **not** the operator the implicit
    viscous update applies: the two differ by the wall-normal
    integration-by-parts defect
    `$\mathbf{u}'^{T}(D_1^{T} W D_1 + W D_2)\,\mathbf{u}'$`, a
    truncation error of the *resolved* field (measured at
    ``fd_order = 8``: `$<10^{-4}$` for a decaying wall-normal
    spectrum, but `$\sim 40\,\%$` for content at half the grid scale,
    and *not* convergent for a field that re-populates the grid scale
    under refinement).  ``tests/test_energy_budget.py`` pins it inert
    in `$dE/dt = I - D$` for resolved stepped states.  A **discrete**
    budget instead closes only against the operator form
    `$-\langle \mathbf{u}' \cdot (\nabla_h^2 + D_2)\,\mathbf{u}'
    \rangle$`, which gives up the positivity.  The same holds for the
    cylindrical and annular counterparts of this function.
    """
    horiz = get_norm2(state, k2 * k_metric, y_weights)
    dy_state = apply_y_matrix(D1, state)
    wall_normal = get_norm2(dy_state, k_metric, y_weights)
    return horiz + wall_normal


def curvilinear_enstrophy(
    dr_state: Array,
    state: Array,
    inv_r: Array,
    m: Array,
    kz2: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""`$\langle |\nabla \mathbf{u}|^2 \rangle$` in `$(u_z, u_r, u_\theta)$`.

    The radial derivative *dr_state* `$= \partial_r \mathbf{u}$` comes
    from the caller, whose geometry decides how it is taken.  To its
    norm this adds the axial term `$k_z^2 |\mathbf{u}|^2$` and the
    covariant azimuthal gradient,

    .. math::
        \frac{|im\,u_z|^2 + |im\,u_r - u_\theta|^2
        + |im\,u_\theta + u_r|^2}{r^2},

    pointwise equal to the `$m_{\mathrm{eff}}$`-diagonal form of the
    solver-interior decoupled basis
    (`$|m u_z|^2 + \tfrac{1}{2}|(m{+}1)u_+|^2 +
    \tfrac{1}{2}|(m{-}1)u_-|^2$`).

    Parameters
    ----------
    dr_state, state:
        Shape ``(3, Nr, Nm, Nkz)``.
    inv_r:
        `$1/r$` on the radial grid.
    m:
        Azimuthal mode number, shape ``(1, Nm, 1)``.
    kz2:
        `$k_z^2$`, shape ``(1, 1, Nkz)``.
    k_metric:
        Hermitian-symmetry weight for the real FFT axis.
    y_weights:
        Radial integration weights `$w_j r_j$`.
    """
    inv_r_3d = inv_r[:, None, None]
    im = 1j * m
    dtheta_state = jnp.stack(
        [
            im * inv_r_3d * state[0],
            inv_r_3d * (im * state[1] - state[2]),
            inv_r_3d * (im * state[2] + state[1]),
        ]
    )
    return (
        get_norm2(dr_state, k_metric, y_weights)
        + get_norm2(dtheta_state, k_metric, y_weights)
        + get_norm2(state, kz2 * k_metric, y_weights)
    )


# ── Set-up shared by the three geometries ───────────────────────


def wavenumber_axes() -> tuple[Array, Array, Array, Array]:
    r"""The wall-parallel spectral axes in the field layout.

    Returns
    -------
    kx:
        `$2\pi n/l_x$` along the real-FFT axis (streamwise, or axial),
        ``(1, 1, Nkx)``, replicated on the mesh.
    n_z:
        The integer harmonics of the complex-FFT axis (spanwise, or
        azimuthal), ``(1, Nkz, 1)``, replicated on the mesh: the caller
        scales them.
    k_metric:
        1 at ``kx = 0`` and 2 elsewhere, on the mesh.
    mean_mask:
        One-hot at the mean mode, on the mesh.  The true modes precede
        the padding, so that mode is the global index ``(0, 0)``.

    The padding slots of both axes hold the nonzero placeholders of
    :func:`~dnsjax.operators.pad_harmonics`.
    """
    a0, a1 = sharding.a0, sharding.a1
    res = params.res
    n_x = pad_harmonics(
        real_harmonics(res.nx), res.nx, sharding.nx_spec_pad
    ).reshape(1, 1, -1)
    n_z = pad_harmonics(
        complex_harmonics(res.nz), res.nz, sharding.nz_spec_pad
    ).reshape(1, -1, 1)
    kx = (n_x * 2 * np.pi / params.geo.lx).astype(sharding.float_type)
    mean = np.zeros((1, n_z.shape[1], n_x.shape[2]), dtype=bool)
    mean[0, 0, 0] = True
    # Built in NumPy, so placed by ``distribute``; the wavenumbers are
    # JAX arrays on the mesh already, for the caller to ``device_put``.
    k_metric = sharding.distribute(
        np.where(kx == 0, 1, 2).astype(sharding.float_type), P(None, None, a1)
    )
    return kx, n_z, k_metric, sharding.distribute(mean, P(None, a0, a1))


def cfl_inverse_spacing(
    nodes: Array, inv_metric: np.ndarray | float = 1.0
) -> Array:
    r"""Inverse local advection lengths, ``(3, Ny_padded, 1, 1)``.

    For :func:`dnsjax.measurements.get_cfl`, per component in the order
    (streamwise or axial, wall-normal, spanwise or azimuthal) and zero
    in the ``ny_y_pad`` rows.  *inv_metric* is `$1/r$` on a curved
    geometry, whose azimuthal length is the arc
    `$r\,\Delta\theta$`, with `$\Delta\theta = l_z/n_z$` also on a wedge.
    Uniform directions use the spectral-resolution spacing
    `$\Delta = L/n$`; ``padded_res.nx_padded`` / ``nz_padded`` in its
    place would give the dealiased-grid convention.
    """
    ny = params.res.ny
    inv_sp = np.zeros((3, ny + sharding.ny_y_pad), dtype=sharding.float_type)
    inv_sp[0, :ny] = params.res.nx / params.geo.lx
    inv_sp[1, :ny] = 1.0 / local_grid_spacing(np.asarray(nodes))
    inv_sp[2, :ny] = inv_metric * params.res.nz / params.geo.lz
    return sharding.distribute(inv_sp[:, :, None, None], sharding.no_shard)


def build_helmholtz_operator(
    bands: Callable[[float, object, object], Iterable[Array]],
    fourier: object,
    flow: object,
) -> object:
    """Factor the banded Helmholtz group ``bands(dt, fourier, flow)``.

    Under ``step.adaptive`` the no-pivot LU is first verified at
    ``step.dt_max``, where the Helmholtz diagonal is least dominant:
    the rebuilds at ``dt <= dt_max`` then skip the check
    (:func:`dnsjax.solvers._factor_banded_operator`).
    """
    if params.step.adaptive:
        _build_banded_operator(
            bands(params.step.dt_max, fourier, flow), "Hk(dt_max)"
        )
    return _build_banded_operator(bands(params.step.dt, fourier, flow), "Hk")


def rebuild_dt_leaves(
    dt: Array,
    fourier: object,
    flow: object,
    bands: Callable[[Array, object, object], Iterable[Array]],
    dense: Callable[[Array, object, object], object],
    imm_leaves: Callable[[object, object], dict[str, object]],
) -> dict[str, object]:
    r"""Rebuild every ``dt``-dependent flow leaf at the traced *dt*.

    The pure counterpart of the ``__post_init__`` operator/IMM setup,
    jitted by the builder's ``set_dt``: assemble the geometry's
    `$H_k$` group at *dt* (*bands*, or *dense* on the dense backend),
    factor it **unchecked** (:func:`dnsjax.solvers._factor_banded_operator`
    -- the checked build ran at setup, and under ``step.adaptive``
    additionally at ``dt_max``, the dominance-weakest point), then re-run
    the unmodified IMM derivation, *imm_leaves*, on a trace-local shallow
    copy of *flow*.  The returned leaves match the stored ones in
    shape/dtype/sharding, so swapping them onto the flow singleton
    retraces nothing.  ``Lk_op`` is ``dt``-independent under every
    scheme and deliberately absent.
    """
    new = copy.copy(flow)
    new.dt = dt
    if params.solver.backend == "banded":
        new.Hk_op = _factor_banded_operator(
            bands(dt, fourier, new), like=flow.Hk_op
        )
    else:
        new.Hk_op = dense(dt, fourier, new)
    return {"dt": new.dt, "Hk_op": new.Hk_op, **imm_leaves(fourier, new)}


def no_force_response(ny: int) -> tuple[Array, Array]:
    """``(h_bulk_response, H_bulk_inv)`` of a run that holds no bulk."""
    return (
        jnp.zeros(
            ny, dtype=sharding.float_type, out_sharding=sharding.no_shard
        ),
        jnp.zeros((), dtype=sharding.float_type),
    )


def mean_force_response(
    helmholtz: object,
    mean_mask: Array,
    ny: int,
    walls: tuple[int, ...],
    slot: tuple[int, int] | None = None,
) -> Array:
    r"""The mean mode's response `$h$` to a unit uniform body force.

    Solves `$H_k\,h = \mathbf{1}$` at the `$(0, 0)$` mode, zero on the
    *walls* rows: the velocity profile that force produces over one
    implicit step.  `$H_k = I/\Delta t - c\nu L$` takes accelerations on
    its right-hand side, so a force `$G$` that adds `$G\,h$` to the mean
    velocity is `$-\partial p/\partial s = -\Pi$`, not `$+\Pi$`: the
    sign the driving columns of ``stats.dat`` report.

    *slot* is ``(index, count)`` when *helmholtz* stacks several
    operators: the one that acts on the mean velocity component.
    Returns shape ``(ny,)``, replicated.
    """
    unit = jnp.ones(ny, dtype=sharding.float_type)
    for row in walls:
        unit = unit.at[row].set(0.0)
    # The mean mode only (``mean_mask``): all other modes, padding
    # included, get a zero right-hand side.
    rhs = jnp.where(mean_mask, unit[:, None, None], 0.0)
    if slot is None:
        response = helmholtz.solve(rhs)[None]
    else:
        index, count = slot
        zeros = jnp.zeros_like(rhs)
        stack = [rhs if i == index else zeros for i in range(count)]
        response = helmholtz.solve(jnp.stack(stack))[index][None]
    # ``reshard`` (not ``device_put``): this also runs inside the jitted
    # ``set_dt`` rebuild, where placing a traced value is expressed as a
    # resharding.
    return jax.sharding.reshard(
        extract_mean_mode(response)[0], sharding.no_shard
    )


def wall_unit_column(n0: int, n1: int, ny: int, row: int) -> Array:
    """1 at wall row *row*, 0 elsewhere, for every mode: ``(n0, n1, ny)``.

    The set-up's mode-outer layout, sharded over the modes.
    """
    return (
        jnp.zeros(
            (n0, n1, ny),
            dtype=sharding.float_type,
            out_sharding=sharding.spec_imm_corr_shard,
        )
        .at[..., row]
        .set(1.0)
    )


def influence_inverse(
    D1_bnd: Array, columns: Sequence[Array], is_mean: Array
) -> Array:
    r"""Closed-form inverse of the two-wall influence matrix, per mode.

    `$M_{jb} = D_{1,\mathrm{wall}_j} \cdot v_b$` for the wall-normal
    velocity responses `$v_b$` (*columns*, mode-outer ``(n0, n1, Ny)``)
    to a unit datum at wall `$b$`; *D1_bnd* holds the two wall rows of
    `$D_1$`.  Returns ``(n0, n1, 2, 2)``, zero at the mean mode, whose
    wall-normal velocity vanishes by continuity and needs no correction.
    """
    (M00, M01), (M10, M11) = (
        [jnp.einsum("j, abj -> ab", row, v) for v in columns]
        for row in (D1_bnd[0], D1_bnd[-1])
    )
    det = M00 * M11 - M01 * M10
    safe_det = jnp.where(is_mean, 1.0, det)
    inverse = [[M11, -M01], [-M10, M00]]
    return jnp.stack(
        [
            jnp.stack(
                [jnp.where(is_mean, 0.0, m / safe_det) for m in row], axis=-1
            )
            for row in inverse
        ],
        axis=-2,
    )


def influence_reciprocal(
    D1_wall: Array, column: Array, is_mean: Array
) -> Array:
    r"""The one-wall case of :func:`influence_inverse`, per mode.

    `$1 / (D_{1,\mathrm{wall}} \cdot v)$` for the response `$v$`
    (*column*, mode-outer ``(n0, n1, Ny)``) to a unit wall datum;
    *D1_wall* is the wall row of `$D_1$`.  Returns ``(n0, n1)``, zero at
    the mean mode.
    """
    M = jnp.einsum("j, abj -> ab", D1_wall, column)
    return jnp.where(is_mean, 0.0, 1.0 / jnp.where(is_mean, 1.0, M))


# ── Flow state initialization ───────────────────────────────────


def init_state() -> Array:
    """The ``start_from_laminar`` state: zero spectral perturbation.

    Snapshot resume and the in-process random / localized-rolls modes
    are dispatched in ``__main__``; this is called only for the
    laminar start (the perturbation about the base flow is zero).
    """
    return zero_coupling()


# ── Stepper factory ─────────────────────────────────────────────


def build_wall_bounded_stepper(
    get_rhs_fn: Callable,
    predict_fn: Callable,
    correct_fn: Callable,
    norm_fn: Callable,
    fourier: object,
    flow: object,
    get_rhs_measured_fn: Callable,
    l_bf_fn: Callable | None = None,
    *,
    dt_leaves_fn: Callable,
) -> tuple[
    Callable[[], Array],
    Callable[[Array], tuple[Array, Array, Array, dict[str, Array]]],
    Callable[
        [Array], tuple[Array, Array, Array, dict[str, Array], dict[str, Array]]
    ],
    Callable[
        [Array, Array], tuple[Array, Array, Array, Array, dict[str, Array]]
    ],
    Callable[
        [Array, Array],
        tuple[Array, Array, Array, Array, dict[str, Array], dict[str, Array]],
    ],
    Callable[[float], None],
    Callable[[], None],
]:
    r"""Build time-stepping functions for a wall-bounded flow.

    Returns ``(init_state_bound, predict_and_fully_correct,
    predict_and_fully_correct_measured, step_cnab2,
    step_cnab2_measured, set_dt, reset_ab2_kappa)`` with the
    *fourier* and *flow* singletons already bound.  ``step_cnab2``
    and ``step_cnab2_measured`` are the CN/AB2 scheme
    (``step.scheme == "cnab2"``); ``set_dt`` / ``reset_ab2_kappa``
    are the adaptive-dt hooks (``step.adaptive``).

    Parameters
    ----------
    get_rhs_fn, predict_fn, correct_fn, norm_fn:
        Geometry-specific callables passed to
        :func:`~dnsjax.timestep.make_stepper`.
    fourier:
        Geometry-specific ``Fourier`` singleton.
    flow:
        Geometry-specific flow dataclass instance.
    get_rhs_measured_fn:
        Measured RHS variant (returns the RHS plus a dict of
        physical-space measurements; see
        :mod:`dnsjax.measurements`).
    l_bf_fn:
        FFT-free linear coupling ``state -> L_bf`` (the geometry's
        ``_l_bf``: the base-flow coupling, the moving-frame term and,
        under ``step.implicit_mean_coupling``, the instantaneous
        mean-flow coupling), treated implicitly by the CN/AB2 scheme so
        that neither the base flow's nor the mean flow's advective CFL
        bounds the time step.  Passed through to
        :func:`~dnsjax.timestep.make_stepper`.
    dt_leaves_fn:
        The geometry's pure ``(dt, fourier, flow) -> {name: leaf}``
        rebuild of every ``dt``-dependent flow leaf (each geometry's
        ``_build_dt_leaves``); jitted here and driven by ``set_dt``.

    Notes
    -----
    ``set_dt(new_dt)`` runs the jitted leaf rebuild on device (a few
    implicit solves, no FFTs) and assigns the returned leaves onto
    the *flow* singleton in place -- the stepper closures bind the
    instance and pytree flattening reads the current attributes on
    every call, so the change is visible to the next step with **no**
    recompilation (identical shapes/dtypes/shardings).  It also sets
    ``flow.ab2_kappa`` to the step ratio
    `$\kappa = \Delta t_{new}/\Delta t_{old}$` for the *next* CN/AB2
    step; the caller resets it to 1 with ``reset_ab2_kappa()`` after
    exactly one step at the new ``dt``.  The rebuild donates nothing
    (rare path): old and new factors briefly coexist, the same
    transient class as the setup peak.
    """

    def _step_scales(fourier_: object, flow_: object) -> tuple:
        """Live ``(dt, kappa)`` from the flow leaves (adaptive dt)."""
        return flow_.dt, flow_.ab2_kappa

    (
        _predict_and_fully_correct_jit,
        _predict_and_fully_correct_measured_jit,
        _step_cnab2_jit,
        _step_cnab2_measured_jit,
    ) = make_stepper(
        get_rhs_fn,
        predict_fn,
        correct_fn,
        norm_fn,
        get_rhs_measured_fn,
        l_bf_fn,
        step_scales_fn=_step_scales,
    )

    def predict_and_fully_correct(
        state: Array,
    ) -> tuple[Array, Array, Array, dict[str, Array]]:
        """Fused predict + corrector loop with bound singletons.

        Returns ``(state, error, num_c, aux)``; *aux* carries the
        converged corrector's own diagnostics -- for a wall-bounded
        flow, the mean-mode driving it applied (see ``correct_fn`` in
        ``timestep.py``), empty when it applies none."""
        return _predict_and_fully_correct_jit(state, fourier, flow)

    def predict_and_fully_correct_measured(
        state: Array,
    ) -> tuple[Array, Array, Array, dict[str, Array], dict[str, Array]]:
        """Fused step + physical-space measurements (at `$u^n$`)."""
        return _predict_and_fully_correct_measured_jit(state, fourier, flow)

    def step_cnab2(
        state: Array, carry: Array
    ) -> tuple[Array, Array, Array, Array, dict[str, Array]]:
        """One CN/AB2 step with bound singletons.

        Returns ``(state_next, carry, error, num_c, aux)``; feed ``carry``
        back unchanged.  ``error``/``num_c`` are the FFT-free base-flow
        coupling corrector's, and ``aux`` its converged diagnostics
        (see ``step_cnab2`` in ``timestep.py``)."""
        return _step_cnab2_jit(state, carry, fourier, flow)

    def step_cnab2_measured(
        state: Array, carry: Array
    ) -> tuple[Array, Array, Array, Array, dict[str, Array], dict[str, Array]]:
        """CN/AB2 step + physical-space measurements (at `$u^n$`)."""
        return _step_cnab2_measured_jit(state, carry, fourier, flow)

    def init_state_bound() -> Array:
        """Initialize the flow state."""
        return init_state()

    _dt_leaves_jit = jax.jit(dt_leaves_fn)
    _dt_box = [float(params.step.dt)]

    def set_dt(new_dt: float) -> None:
        """Switch the live time step to *new_dt* (adaptive dt).

        The jitted on-device leaf rebuild, assigned in place, and
        ``ab2_kappa = new_dt / dt_prev`` of the builder's Notes; no
        stepper recompiles.
        """
        kappa = new_dt / _dt_box[0]
        leaves = _dt_leaves_jit(
            jnp.asarray(new_dt, dtype=sharding.float_type), fourier, flow
        )
        for name, val in leaves.items():
            setattr(flow, name, val)
        flow.ab2_kappa = jnp.asarray(kappa, dtype=sharding.float_type)
        _dt_box[0] = new_dt

    def reset_ab2_kappa(ratio: float = 1.0) -> None:
        """Set the AB2 step ratio: 1 one step after ``set_dt``.

        *ratio* is ``dt`` over the previous step's, for a resume whose
        ``dt`` differs from that of the history it restored.
        """
        flow.ab2_kappa = jnp.asarray(ratio, dtype=sharding.float_type)

    return (
        init_state_bound,
        predict_and_fully_correct,
        predict_and_fully_correct_measured,
        step_cnab2,
        step_cnab2_measured,
        set_dt,
        reset_ab2_kappa,
    )
