r"""Geometry-independent linear solver infrastructure.

Provides the two solver backends used by wall-bounded geometries: the
Pallas per-mode banded production solver
(:class:`PerModeBandedPallasOperator`, ``solver.backend = "pallas"``,
the default) and the batched dense LU reference solver
(:class:`DenseJAXSolver`, ``"dense"`` -- full `$(N_y, N_y)$` pivoted
factors per Fourier mode, kept for mathematical readability and as
the regression reference for the banded path).  Both solver classes
support a leading batch axis (e.g. the 3 velocity components)
transparently via an extra ``vmap``.

The banded path factors each per-mode operator with a **no-pivot**
banded LU (:func:`_banded_factor_mode_inner`, every mode at once,
straight into the stored mode-inner layout).  The Helmholtz- and
Poisson-like operators solved here are not diagonally dominant on every
row (an eighth-order `$D_2$` row's off-diagonals outweigh its diagonal),
yet on a CGL grid, and on every grid of the pipe, no-pivot elimination
lets no element grow.  A stretched Cartesian or annular grid is the
exception: a pivot vanishes for a few values of
`$k^2 + 1/(c \nu \Delta t)$`, from ``fd_order`` 8 on with Dirichlet wall
rows and from 4 on with a pressure operator's Neumann rows (Design
notes: "Element growth of the no-pivot factors").  So
:func:`_build_pallas_operator`
measures every mode at setup (solve-residual probe + LU element-growth
check, computed with the factorization: :func:`_factor_checked`) and
hard-errors with an actionable message on a genuinely unstable
factorization instead of proceeding silently.

Differentiability
-----------------
The Pallas sweep is opaque to reverse mode, so
:func:`_pallas_banded_solve_core` carries a :func:`jax.custom_vjp`
whose backward pass runs :func:`_banded_kernel_call_t` -- the mirrored
sweep on the *same stored factors*, with no un-inversion and no second
factorization.  The rule is complete (cotangents for ``L`` and ``U``
as well as the right-hand side), and it is derived in that function's
docstring; do not re-derive it elsewhere.  The two pure-JAX sweeps,
the mode-outer :func:`_banded_solve_batched` and the mode-inner
:func:`_banded_solve_mode_inner` (the CPU solve, which
``solver.pallas_kernel = False`` selects on a GPU), are left
differentiating through their own loops **deliberately**: they
are the independent references the custom rule is checked against
(``test_pallas_adjoint_matches_portable_sweep``), so neither may be
replaced by a call into the rule.

Complex right-hand sides
------------------------
All operators here are **real**; only the RHS may be complex.  To
avoid promoting the (large) factors to complex on every solve --
which `jax.scipy.linalg.lu_solve` would do, tripling the factor
memory traffic and doubling the triangular-solve FLOPs -- the CPU
sweep multiplies element by element, where JAX keeps a real factor
real, and the dense LU and the Pallas kernel split a complex
RHS into a real array with a re/im axis of length 2,
solve two real RHS columns, and recombine: a trailing axis for
the dense LU (`$\ldots, N_y$` complex `$\to \ldots, N_y, 2$` real),
axis 1 of the kernel's mode-inner RHS (`$N_y, N_{k_z}, N_{k_x} \to
N_y, 2, N_{k_z}, N_{k_x}$`, :func:`_banded_mode_solve`).  The split
and merge are single fused elementwise passes over the RHS, far
cheaper than the factor-sized conversion they replace.  The dense
LU's permutations are precomputed at factorization time so its solve
path (:func:`_permuted_tri_solve`: permutation gather + two
batched :func:`jax.lax.linalg.triangular_solve` calls) needs no
per-call pivot conversion.

The Pallas backend's solve is a communication-free ``shard_map``-local
region over each device's mode-plane block, mirroring the
:mod:`dnsjax.fft` pipeline (:meth:`PerModeBandedPallasOperator.solve`).

Design notes
------------
Measurements and rejected alternatives: ``docs/design/solvers.md``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import jax
import jax.scipy.linalg as sla
import numpy as np
from jax import Array, lax, shard_map
from jax import numpy as jnp
from jax.lax import linalg as lax_linalg
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike

from .parameters import TRITON_PLATFORMS, params
from .sharding import register_dataclass_pytree, sharding


def _real_rhs_view(rhs: Array) -> Array:
    r"""Split a complex array into real with a trailing re/im axis.

    A complex array of shape ``(..., N)`` becomes a real array of
    shape ``(..., N, 2)``.  One fused elementwise pass (XLA has
    no zero-copy complex bitcast); the inverse is
    :func:`_complex_from_view`.
    """
    return jnp.stack([rhs.real, rhs.imag], axis=-1)


def _complex_from_view(x: Array) -> Array:
    """Inverse of :func:`_real_rhs_view`: the re/im axis to complex."""
    return lax.complex(x[..., 0], x[..., 1])


def _permuted_tri_solve(lu: Array, perm: Array, b: Array) -> Array:
    """LU solve from factors and precomputed permutations.

    Row-permutes *b*, then runs two batched triangular solves.
    Equivalent to ``lu_solve`` but takes permutations instead of
    pivots, skipping the per-call pivot conversion.

    Parameters
    ----------
    lu:
        LU factors, ``(..., m, m)``.
    perm:
        Permutation indices, ``(..., m)``.
    b:
        Right-hand side with a trailing column axis,
        ``(..., m, k)``.  Leading batch dims must match *lu*.
    """
    x = jnp.take_along_axis(b, perm[..., None], axis=-2)
    x = lax_linalg.triangular_solve(
        lu, x, left_side=True, lower=True, unit_diagonal=True
    )
    return lax_linalg.triangular_solve(lu, x, left_side=True, lower=False)


# ── Dense LU solver ───────────────────────────────────────────────


@jax.jit
def _lu_solve(lu_perm: tuple[Array, Array], b: Array) -> Array:
    """Batched LU solve across 2D `$(k_z, k_x)$` Fourier modes.

    The factors are real; a complex *b* is solved as two real
    RHS columns via a re/im split (see module docstring), so no
    complex copy of the factors is ever made.
    """
    lu, perm = lu_perm
    if jnp.iscomplexobj(b):
        x = _permuted_tri_solve(lu, perm, _real_rhs_view(b))
        return _complex_from_view(x)
    return _permuted_tri_solve(lu, perm, b[..., None])[..., 0]


@register_dataclass_pytree
@dataclass
class DenseJAXSolver:
    """Batched dense LU cache for per-mode operators.

    On construction, the input matrix is LU-factored over all
    `$(k_z, k_x)$` modes by a batched pivoted LU (cuSOLVER on GPU; the
    input buffer is donated, so the factors reuse its memory), then
    discarded.  Pivots are converted to permutations once so the
    solve path needs no per-call pivot conversion.

    Two storage layouts are supported:

    - **Standard** (``lu.ndim == 4``): one operator shared across
      all RHS components, shape ``(Nkz, Nkx, Ny, Ny)``.
    - **Batched operators** (``lu.ndim == 5``): ``C`` distinct
      operators stacked along a leading axis, shape
      ``(C, Nkz, Nkx, Ny, Ny)``.  Each component of a
      ``(C, Nkz, Nkx, Ny)`` RHS is solved with its own operator.
      Use :meth:`from_factors` to construct from pre-factored
      arrays.
    """

    matrix: Array
    lu: Array = field(init=False)
    perm: Array = field(init=False)

    def __post_init__(self) -> None:
        """Batch LU-factor over all ``(kz, kx)`` modes."""

        @partial(jax.jit, donate_argnums=0)
        def batched_lu_factor(A: Array) -> tuple[Array, Array]:
            lu, piv = jax.vmap(jax.vmap(sla.lu_factor))(A)
            perm = lax_linalg.lu_pivots_to_permutation(piv, A.shape[-1])
            return lu, perm

        self.lu, self.perm = batched_lu_factor(self.matrix)
        self.matrix = None

    @classmethod
    def from_factors(cls, lu: Array, perm: Array) -> DenseJAXSolver:
        """Construct from pre-factored LU arrays.

        Bypasses the ``__post_init__`` factorization, useful for
        building a combined solver from individually factored
        operators (e.g. stacking cylindrical
        ``Hk_plus``, ``Hk_minus``, ``Hk_z``).

        Parameters
        ----------
        lu:
            LU factors, shape ``(Nkz, Nkx, Ny, Ny)`` or
            ``(C, Nkz, Nkx, Ny, Ny)`` for batched operators.
        perm:
            Permutation indices matching *lu*.
        """
        obj = object.__new__(cls)
        obj.matrix = None
        obj.lu = lu
        obj.perm = perm
        return obj

    @classmethod
    def stacked(cls, matrices: Iterable[Array]) -> DenseJAXSolver:
        """The batched-operator solver of ``(Nkz, Nkx, Ny, Ny)`` *matrices*.

        Factored one after the other, so a generator holds one
        unfactored operator at a time.
        """
        ops = [cls(matrix) for matrix in matrices]
        return cls.from_factors(
            lu=jnp.stack([op.lu for op in ops]),
            perm=jnp.stack([op.perm for op in ops]),
        )

    def solve(self, rhs: Array, component_axis: int = 0) -> Array:
        """Batched LU solve.

        Dispatch:

        - ``lu.ndim == 5``: batched operators — ``vmap`` over
          both the operator and RHS leading axis.
        - ``rhs.ndim == 4``: shared operator — ``vmap`` over
          the RHS leading axis only.
        - Otherwise: single operator, single RHS.

        Parameters
        ----------
        rhs:
            Right-hand side, **mode-inner** shape ``(Ny, Nkz, Nkx)``
            or ``(C, Ny, Nkz, Nkx)`` for a leading batch axis ``C``
            (the velocity field's native layout).  May be real or
            complex; complex RHS are solved in real arithmetic via a
            re/im split.
        component_axis:
            The batched RHS axis: ``0`` (default, ``(C, Ny, ...)``) or
            ``1`` (``(Ny, C, ...)``, the IMM Hk construction's
            y-leading layout).

        Returns
        -------
        :
            Solution array, same shape and dtype as *rhs*.

        Notes
        -----
        The dense LU is inherently mode-outer (``Ny`` on the matrix
        axes), so the mode-inner field is moved to ``(Nkz, Nkx, Ny)``
        on entry and back on exit -- a pure axis permutation, done here
        rather than at the call sites so the Pallas backend can
        drop it (see :func:`_banded_mode_solve`).  Either
        *component_axis* takes one ``moveaxis`` to bring ``Ny`` to the
        block axis (this backend is mode-outer regardless -- the Pallas
        backend is the one that stays transpose-free).
        """
        if component_axis == 1:  # y-leading (Ny, C, Nkz, Nkx) stacked RHS
            b = jnp.moveaxis(rhs, 0, -1)  # -> (C, Nkz, Nkx, Ny)
        else:
            b = jnp.moveaxis(rhs, -3, -1)  # mode-inner -> (.., Nkz, Nkx, Ny)
        if self.lu.ndim == 5:
            x = jax.vmap(_lu_solve)((self.lu, self.perm), b)
        elif b.ndim == 4:
            x = jax.vmap(_lu_solve, in_axes=(None, 0))((self.lu, self.perm), b)
        else:
            x = _lu_solve((self.lu, self.perm), b)
        if component_axis == 1:
            return jnp.moveaxis(x, -1, 0)  # -> (Ny, C, Nkz, Nkx)
        return jnp.moveaxis(x, -1, -3)  # -> mode-inner (.., Ny, Nkz, Nkx)


# ── Pallas per-mode banded solver ────────────────────────────────
#
# One independent banded system per Fourier mode, swept along N_y by a
# Pallas (Triton) kernel on a CUDA or ROCm GPU and by pure-JAX scans
# elsewhere (Design notes: "Why a Pallas kernel", "The Pallas mode
# tile").
#
# Factors are stored banded: ``L`` carries the ``p`` strict sub-diagonals
# of the unit-lower factor (``L[i, i-p+d]``, ``d = 0..p-1``); ``U`` carries
# the diagonal + ``p`` super-diagonals (``U[i, i+d]``, ``d = 0..p``).  The
# operator band uses ``A[i, i-p+d]``, ``d = 0..2p`` (``d = p`` the
# diagonal), out-of-range entries zero.


def _lu_row(
    a: Array, i: Array, n: int, window: tuple[Array, ...]
) -> tuple[Array, Array]:
    r"""Row *i* of *n* of the no-pivot banded LU, every mode at once.

    *a* is the operator's row, ``a[d] = A[i, i-p+d]`` (``(2p+1, ...)``);
    ``window[e]`` is row ``i-p+e`` of ``U`` (zero before row 0).  Returns
    ``(L[i], U[i])``, ``(p, ...)`` and ``(p+1, ...)``.  A column outside
    the matrix is an exact zero in both, whatever *a* holds there: the
    leading rows never form ``0/0``, and the CPU sweep, which reads some
    row of the solution for every slot, relies on it.  A zero pivot
    still yields non-finite factors, which
    :func:`_build_pallas_operator` reports as a breakdown.
    """
    p = len(window)
    # L[i, j] with j = i-p+d, d = 0..p-1; U[i-p+e, j] sits at offset
    # d-e of window row e.
    lrow = []
    for d in range(p):
        s = a[d]
        for e in range(d):
            s = s - lrow[e] * window[e][d - e]
        valid = i - p + d >= 0
        lrow.append(
            jnp.where(valid, s / jnp.where(valid, window[d][0], 1.0), 0.0)
        )
    # U[i, i+d], d = 0..p; window row e reaches column i+d at offset
    # p+d-e, which is inside its band only for e >= d.
    urow = []
    for d in range(p + 1):
        s = a[p + d]
        for e in range(d, p):
            s = s - lrow[e] * window[e][p + d - e]
        urow.append(jnp.where(i + d < n, s, 0.0))
    return jnp.stack(lrow), jnp.stack(urow)


def _band_row(a_band: Array, i: Array) -> Array:
    """Row *i* of a mode-outer band ``(..., N, 2p+1)``, as ``(2p+1, ...)``.

    One small in-cache transpose, so the arithmetic runs on contiguous
    mode planes.
    """
    return jnp.moveaxis(lax.dynamic_index_in_dim(a_band, i, -2, False), -1, 0)


def _banded_factor_mode_inner(a_band: Array) -> tuple[Array, Array]:
    r"""No-pivot banded LU of every mode at once, into the stored layout.

    Doolittle factorization `$A = L U$` per Fourier mode, `$L$`
    unit-lower (``p`` sub-diagonals) and `$U$` upper (diagonal + ``p``
    super-diagonals); no fill-in because there is no pivoting.
    *a_band* is the operator as the builders assemble it, mode-outer
    ``(Nkz, Nkx, N, 2p+1)`` with ``a_band[..., i, d] = A[i, i-p+d]``.
    The factors come out **mode-inner**: ``L`` ``(N, p, Nkz, Nkx)``
    with ``L[i, d] = L_{i, i-p+d}``, ``U`` ``(N, p+1, Nkz, Nkx)`` with
    ``U[i, d] = U_{i, i+d}``, diagonal first and plain -- the layout
    :class:`PerModeBandedPallasOperator` stores and solves.

    One ``fori_loop`` over the rows reads row ``i`` of every mode in
    place (:func:`_band_row`), updates them all at once
    (:func:`_lu_row`) and writes the factor rows into the loop-carried
    outputs; the previous ``p`` rows of ``U`` ride along as a tuple
    window.  Reading the rows in place keeps the factorization fast and
    its temporaries small (Design notes: "Factorizing in the stored
    layout").
    """
    N = a_band.shape[-2]
    p = (a_band.shape[-1] - 1) // 2
    # Zeros in the factors' mode-inner layout, derived from the band so
    # they inherit its mode sharding (a plain ``jnp.zeros`` would be
    # replicated and mismatch under the Explicit mesh).
    row0 = jnp.zeros_like(_band_row(a_band, 0))  # (2p+1, Nkz, Nkx)
    L0 = jnp.broadcast_to(row0[None, :p], (N, p, *row0.shape[1:]))
    U0 = jnp.broadcast_to(row0[None, : p + 1], (N, p + 1, *row0.shape[1:]))

    def body(i, carry):
        L, U, window = carry
        lrow, urow = _lu_row(_band_row(a_band, i), i, N, window)
        L = lax.dynamic_update_index_in_dim(L, lrow, i, 0)
        U = lax.dynamic_update_index_in_dim(U, urow, i, 0)
        return L, U, (*window[1:], urow)

    L, U, _ = lax.fori_loop(0, N, body, (L0, U0, (row0[: p + 1],) * p))
    return L, U


def _banded_factor(a_band: Array) -> tuple[Array, Array]:
    """Mode-outer factors ``(Nkz, Nkx, N, p)`` / ``(Nkz, Nkx, N, p+1)``.

    The layout :func:`_banded_solve_batched` and
    :meth:`PerModeBandedPallasOperator.from_banded_factors` take, kept
    for the tests and diagnostic scripts that work mode-outer; a run
    factors with :func:`_banded_factor_mode_inner` and never builds it.
    """
    L, U = _banded_factor_mode_inner(a_band)
    return (
        jnp.moveaxis(L, (0, 1), (-2, -1)),
        jnp.moveaxis(U, (0, 1), (-2, -1)),
    )


def _banded_solve_batched(L: Array, U: Array, b: Array, p: int) -> Array:
    r"""Banded forward/back substitution, arbitrary leading batch.

    Solves `$L U x = b$` from banded factors.  Sequential along the
    `$N_y$` axis (axis ``-2``); vectorized over the leading batch dims
    and the trailing RHS-column axis ``k``.  This is the **mode-outer**
    sweep, for factors as :func:`_banded_factor` returns them: the
    independent reference the kernel's adjoint is tested against.  A run
    solves -- and the setup check probes
    (:func:`_factor_checked`) -- through :func:`_banded_solve_mode_inner`
    (CPU) or the Pallas kernel (GPU), which read the stored mode-inner
    factors.

    Parameters
    ----------
    L:
        Strict-lower factor band, ``(..., N, p)``.
    U:
        Upper factor band (diagonal first), ``(..., N, p+1)``.
    b:
        Right-hand side, ``(..., N, k)`` (real; complex RHS are
        carried as ``k = 2`` real columns by the caller).
    p:
        Half-bandwidth.
    """
    p_w = p  # sliding-window depth

    # Forward: L y = b (unit lower).  The carry window holds the last p
    # solved values ``[y[i-p], ..., y[i-1]]``; deriving it via
    # ``zeros_like`` makes it inherit the RHS sharding (a plain
    # ``jnp.zeros`` would be replicated and mismatch under the Explicit
    # mesh).
    L_scan = jnp.moveaxis(L, -2, 0)  # (N, ..., p)
    b_scan = jnp.moveaxis(b, -2, 0)  # (N, ..., k)
    win0 = jnp.zeros_like(b[..., :p_w, :])

    def fwd(window, xs):
        Li, bi = xs
        yi = bi - jnp.einsum("...d,...dk->...k", Li, window)
        window = jnp.concatenate(
            [window[..., 1:, :], yi[..., None, :]], axis=-2
        )
        return window, yi

    _, ys = lax.scan(fwd, win0, (L_scan, b_scan))
    y = jnp.moveaxis(ys, 0, -2)  # (..., N, k)

    # Back: U x = y (upper band).  Process i = N-1..0; the window holds
    # ``[x[i+1], ..., x[i+p]]`` (zero past the last row).
    U_scan = jnp.moveaxis(U, -2, 0)[::-1]  # (N, ..., p+1), reversed in i
    y_scan = jnp.moveaxis(y, -2, 0)[::-1]
    winx0 = jnp.zeros_like(y[..., :p_w, :])

    def back(window, xs):
        Ui, yi = xs
        s = yi - jnp.einsum("...d,...dk->...k", Ui[..., 1:], window)
        xi = s / Ui[..., 0:1]
        window = jnp.concatenate(
            [xi[..., None, :], window[..., :-1, :]], axis=-2
        )
        return window, xi

    _, xs = lax.scan(back, winx0, (U_scan, y_scan))
    return jnp.moveaxis(xs[::-1], 0, -2)  # (..., N, k)


def _forward_rows(L: Array, y: Array, first: int, axis: int) -> Array:
    r"""Forward-substitute the rows *L* holds, in place on *y*.

    Row ``j`` of *L*, ``(rows, ..., q, Nkz, Nkx)``, is the operator's row
    ``i = first + j`` and holds `$L_{i, i-q+d}$` in band slot ``d``; the
    wall-normal axis of *y* is *axis*, and its rows before *first* are
    solved.  A band slot left of the matrix is a constant zero, so the
    clamped row that a dynamic index reads for it adds nothing, and the
    cotangent reverse mode forms for it reaches nothing.
    """
    q = L.shape[-3]

    def body(j: Array, y: Array) -> Array:
        i = first + j
        li = lax.dynamic_index_in_dim(L, j, 0, keepdims=False)
        yi = lax.dynamic_index_in_dim(y, i, axis, keepdims=False)
        for d in range(q):
            solved = lax.dynamic_index_in_dim(
                y, i - q + d, axis, keepdims=False
            )
            yi = yi - li[..., d, :, :] * solved
        return lax.dynamic_update_index_in_dim(y, yi, i, axis)

    return lax.fori_loop(0, L.shape[0], body, y)


def _backward_rows(U: Array, x: Array, first: int, axis: int) -> Array:
    r"""Back-substitute the rows *U* holds, last row first, in place on *x*.

    The mirror of :func:`_forward_rows`: row ``j`` of *U*,
    ``(rows, ..., q + 1, Nkz, Nkx)``, is the operator's row
    ``i = first + j`` and holds `$U_{i, i+d}$` in slot ``d``, the plain
    diagonal first; the rows of *x* after the last one are solved.
    """
    n = U.shape[0]
    q = U.shape[-3] - 1

    def body(t: Array, x: Array) -> Array:
        j = n - 1 - t
        i = first + j
        ui = lax.dynamic_index_in_dim(U, j, 0, keepdims=False)
        xi = lax.dynamic_index_in_dim(x, i, axis, keepdims=False)
        for d in range(1, q + 1):
            solved = lax.dynamic_index_in_dim(x, i + d, axis, keepdims=False)
            xi = xi - ui[..., d, :, :] * solved
        xi = xi / ui[..., 0, :, :]
        return lax.dynamic_update_index_in_dim(x, xi, i, axis)

    return lax.fori_loop(0, n, body, x)


def _banded_solve_mode_inner(
    L: Array,
    U: Array,
    b: Array,
    L_end: Array | None = None,
    U_end: Array | None = None,
    axis: int = 0,
) -> Array:
    r"""Banded forward/back substitution on mode-inner arrays (CPU).

    The pure-JAX sweep a run takes off the kernel path.  It reads the
    factors as :class:`PerModeBandedPallasOperator` stores them, trimmed
    (:func:`_trim_factors`) or whole, and overwrites a copy of the
    right-hand side row by row, each row for all modes and components at
    once.  Reading the solved rows where they lie, on the complex field,
    is what makes it fast: no window of previous rows is carried along,
    and no split into real and imaginary parts or recombination passes
    over the field (Design notes: "The CPU sweep works in place").

    Parameters
    ----------
    L:
        Strict-lower factor band, ``(rows, q, Nkz, Nkx)``:
        ``L[i, d] = L_{i, i-q+d}``.  A stacked operator has its family
        axis second, ``(rows, C, q, Nkz, Nkx)``.
    U:
        Upper factor band, ``(rows, q'+1, Nkz, Nkx)`` (stacked as *L*):
        ``U_{i, i+d}`` in slot ``d``, the diagonal plain, not
        reciprocated.
    b:
        Right-hand side, real or complex, ``(N, Nkz, Nkx)`` or with one
        more axis, which a stacked operator pairs with its families and
        a single one broadcasts over.
    L_end, U_end:
        The rows that *L* lacks at the end and *U* at the start, each
        sweep's last ones, at the full half-bandwidth.  ``None``: *L*
        and *U* hold every row.
    axis:
        The wall-normal axis of *b*: ``0``, or ``1`` for ``(C, N, ...)``.
    """
    y = _forward_rows(L, b, 0, axis)
    if L_end is not None:
        y = _forward_rows(L_end, y, L.shape[0], axis)
    x = _backward_rows(U, y, 0 if U_end is None else U_end.shape[0], axis)
    return x if U_end is None else _backward_rows(U_end, x, 0, axis)


class _BandTrim(NamedTuple):
    """The rows and columns whole factors are cut to.

    ``L`` keeps ``lower`` sub-diagonals but for its last ``lower_rows``
    rows, ``U`` ``upper`` super-diagonals but for its first
    ``upper_rows``.  Those rows, which each sweep reaches last, keep the
    full half-bandwidth.
    """

    lower: int
    lower_rows: int
    upper: int
    upper_rows: int


@jax.jit
def _row_reach(L: Array, U: Array) -> tuple[Array, Array]:
    """How far from the diagonal each row of whole factors is nonzero.

    Two ``(N,)`` integer arrays, below (*L*) and above (*U*) the
    diagonal, over all modes.
    """
    p = L.shape[1]
    below = jnp.arange(p, 0, -1)[None, :, None, None]
    above = jnp.arange(p + 1)[None, :, None, None]
    return (
        jnp.max(jnp.where(L != 0, below, 0), axis=(1, 2, 3)),
        jnp.max(jnp.where(U != 0, above, 0), axis=(1, 2, 3)),
    )


def _least_trim(below: np.ndarray, above: np.ndarray, p: int) -> _BandTrim:
    """The trim that stores least, for row reaches (:func:`_row_reach`)."""

    def best(reach: np.ndarray) -> tuple[int, int]:
        """``(q, rows)`` for one factor, *reach* in the sweep's order."""
        n = len(reach)
        choices = []
        for q in range(1, p + 1):
            wide = np.flatnonzero(reach > q)
            rows = n - int(wide[0]) if wide.size else 1
            choices.append(((n - rows) * (p - q), q, rows))
        return max(choices)[1:]

    return _BandTrim(*best(below), *best(above[::-1]))


@partial(jax.jit, static_argnums=2)
def _trim_factors(L: Array, U: Array, trim: _BandTrim) -> tuple[Array, ...]:
    """Whole factors cut to ``(L, U, L_end, U_end)`` (:class:`_BandTrim`)."""
    p = L.shape[1]
    n = L.shape[0] - trim.lower_rows
    return (
        L[:n, p - trim.lower :],
        U[trim.upper_rows :, : trim.upper + 1],
        L[n:],
        U[: trim.upper_rows],
    )


@partial(jax.jit, static_argnums=1)
def _banded_from_dense(A: Array, p: int) -> Array:
    r"""Extract banded storage from a (banded) dense operator.

    ``A`` is ``(..., N, N)`` with half-bandwidth `$\le p$`; returns
    ``(..., N, 2p+1)`` with ``band[..., i, d] = A[..., i, i-p+d]``
    (``d = p`` the diagonal, out-of-range entries zero).  Used to build
    per-mode banded operators from the shared base operator without ever
    forming an ``(N, N)`` per mode.

    Jitted, like the other band helpers here, because the setup calls
    them eagerly: one compiled program per shape instead of
    ``3 (2p+1)`` separately compiled operations, every build (inside a
    jitted caller, such as the ``set_dt`` rebuild, it inlines).
    """
    N = A.shape[-1]
    cols = []
    for d in range(2 * p + 1):
        off = d - p
        diag = jnp.zeros(A.shape[:-1], A.dtype)  # (..., N)
        dvals = jnp.diagonal(A, offset=off, axis1=-2, axis2=-1)
        if off >= 0:
            diag = diag.at[..., : N - off].set(dvals)
        else:
            diag = diag.at[..., -off:].set(dvals)
        cols.append(diag)
    return jnp.stack(cols, axis=-1)


def _banded_diag_column(p: int, dtype: DTypeLike) -> Array:
    r"""One-hot band column at the diagonal (band offset 0).

    Returns a ``(2p+1,)`` vector that is ``1`` at index ``p`` (the
    diagonal slot ``A[i, i]``) and ``0`` elsewhere.  Doubles as the
    identity row in banded storage, and -- scaled by a per-mode
    diagonal and added to an operator band -- applies a diagonal shift
    without a scatter, so the result inherits the operand's mode
    sharding (a ``jnp.zeros`` + ``.at[].set`` would replicate under the
    Explicit mesh).  See :func:`_assemble_banded_operator`.
    """
    return jnp.zeros(2 * p + 1, dtype).at[p].set(1.0)


@partial(jax.jit, static_argnums=(1, 2))
def _banded_wall_row(dense_row: Array, i: int, p: int) -> Array:
    r"""Banded form of a full matrix row at a (static) boundary row.

    Given the ``i``-th row ``dense_row`` of an `$(N, N)$` operator
    (e.g. a `$D_1$` Neumann wall row) and its static index ``i``,
    returns the ``(2p+1,)`` band slice
    ``band[d] = dense_row[i - p + d]`` (``d = 0..2p``, out-of-range
    entries zero) -- the same convention as :func:`_banded_from_dense`.
    The gather is a static Python loop (``i`` and ``N`` are static):
    the inner wall ``i = 0`` lands in band columns ``p..2p``, the outer
    wall ``i = N-1`` in columns ``0..p``.
    """
    N = dense_row.shape[0]
    cols = []
    for d in range(2 * p + 1):
        j = i - p + d
        if 0 <= j < N:
            cols.append(dense_row[j])
        else:
            cols.append(jnp.zeros((), dense_row.dtype))
    return jnp.stack(cols)


def _assemble_banded_operator(
    base_band: Array,
    scale: float,
    diag: Array,
    walls: list[tuple[int, Array]],
) -> Array:
    r"""Assemble a per-mode banded operator from a shared base band.

    Computes ``scale * base_band + diag[..., None] * e`` (with ``e``
    the diagonal one-hot, :func:`_banded_diag_column`, so the result
    inherits the per-mode sharding of *diag*), then overwrites each
    boundary row ``(idx, row)`` in *walls* via
    ``band.at[..., idx, :].set(row)``.  Shared by the wall-bounded
    geometries' ``_build_{Lk,Hk}_band_gpu`` builders.

    The caller pre-broadcasts *base_band* (``(..., N, 2p+1)``; e.g. a
    parity-selected band may carry a leading mode axis) and *diag*
    (``(..., N)`` per radial point, or a row-constant ``(..., 1)``) to
    the operator's mode layout; *walls* rows may be mode-dependent
    (e.g. a mean-mode identity pin via ``jnp.where``).

    One jitted program (the row indices static): the setup assembles
    each operator eagerly, where the shift and the row overrides would
    otherwise each be an operator-sized pass of their own.

    Parameters
    ----------
    base_band:
        Base operator in banded storage, ``(..., N, 2p+1)``.
    scale:
        Scalar multiplying *base_band* (``1`` for `$L_k$`,
        `$-c\nu$` for `$H_k$`).
    diag:
        Per-mode diagonal shift, broadcast over the band axis.
    walls:
        ``(row_index, band_row)`` overrides for the boundary rows
        (one per wall; ``band_row`` is ``(..., 2p+1)``).
    """
    return _assemble_banded_jit(
        base_band,
        scale,
        diag,
        tuple(row for _, row in walls),
        rows_at=tuple(idx for idx, _ in walls),
    )


@partial(jax.jit, static_argnames=("rows_at",))
def _assemble_banded_jit(
    base_band: Array,
    scale: float,
    diag: Array,
    rows: tuple[Array, ...],
    *,
    rows_at: tuple[int, ...],
) -> Array:
    """The body of :func:`_assemble_banded_operator`."""
    p = (base_band.shape[-1] - 1) // 2
    e = _banded_diag_column(p, base_band.dtype)
    band = scale * base_band + diag[..., None] * e
    for idx, row in zip(rows_at, rows, strict=True):
        band = band.at[..., idx, :].set(row)
    return band


# Never set by a run: run the Pallas kernels in interpret mode wherever
# they are reached (read at trace time).  With
# :data:`_force_kernel_path` it lets a machine without a GPU *execute*
# the whole ``.solve`` composition, the one way to check that the
# adjoint composes
# (``test_pallas_adjoint_composes_in_solve`` says why lowering cannot).
_force_interpret: bool = False


def _tile_pad_planes(
    L: Array, U: Array, b: Array
) -> tuple[Array, Array, Array, int, int]:
    """Pad factors and RHS to a shared whole-``(bm0, bm1)``-tile plane.

    Stored factors are normally padded already
    (``from_mode_inner_factors``), so only the RHS is padded,
    true-plane factors as a fallback; why, and why the zero fill is
    NaN-safe: :func:`_pallas_banded_solve`, "Why the plane is padded".
    Returns ``(L, U, b, Nkz, Nkx)`` with the original RHS plane, which
    is the crop the caller applies to the result.
    """
    Nkz, Nkx = b.shape[2], b.shape[3]
    bm0 = params.solver.pallas_block_m0
    bm1 = params.solver.pallas_block_m1
    # The plane is the roundup of the larger of the RHS plane and the
    # factor plane: factors padded under a larger tile grow, never
    # shrink (a negative ``jnp.pad`` raises), their extra rows valid
    # zero-solving modes.
    Nkz_need = max(Nkz, L.shape[2])
    Nkx_need = max(Nkx, L.shape[3])
    Nkz_pad = ((Nkz_need + bm0 - 1) // bm0) * bm0
    Nkx_pad = ((Nkx_need + bm1 - 1) // bm1) * bm1
    if (L.shape[2], L.shape[3]) != (Nkz_pad, Nkx_pad):
        fac_pad = [
            (0, 0),
            (0, 0),
            (0, Nkz_pad - L.shape[2]),
            (0, Nkx_pad - L.shape[3]),
        ]
        L = jnp.pad(L, fac_pad)
        U = jnp.pad(U, fac_pad)
    if (Nkz_pad, Nkx_pad) != (Nkz, Nkx):
        b = jnp.pad(
            b, [(0, 0), (0, 0), (0, Nkz_pad - Nkz), (0, Nkx_pad - Nkx)]
        )
    return L, U, b, Nkz, Nkx


def _pallas_banded_solve(
    L: Array, U: Array, b: Array, p: int, interpret: bool = False
) -> Array:
    r"""Pallas (Triton) per-mode banded solve, mode-tiled and coalesced.

    Solves `$L U x = b$` for every `$(k_z, k_x)$` Fourier mode.  The grid
    covers the mode plane in ``(bm0, bm1)`` tiles (one Pallas program per
    tile); each program runs the sequential banded sweep **vectorized
    across its mode tile**, filling ``bm0 * bm1 * k`` SIMD lanes instead of
    only ``k`` (one mode's ``k`` re/im columns).  ``interpret`` runs the
    same kernel in pure JAX on CPU (correctness; the GPU path uses
    ``interpret=False``).

    Arrays are **mode-inner**: the ``(k_z, k_x)`` axes are the two trailing
    (innermost-contiguous) axes, so the per-step band loads
    ``l_ref[i, d]`` -- a ``(bm0, bm1)`` tile at dynamic row ``i`` and
    static band offset ``d`` -- coalesce along the contiguous ``k_x`` axis.
    The sweep is two ``fori_loop`` passes (forward `$L y = b$`, back
    `$U x = y$`) reading the band **by index** (no whole-band load) and
    keeping the ``p``-deep sliding window in the loop carry (registers);
    the host-side :func:`_banded_solve_batched` (whole-band loads,
    ``[1:]`` window slices, reversed scan) cannot run on Triton (Design
    notes: "Why a Pallas kernel").  ``bm0``/``bm1`` are powers of two so
    the tile loads are legal, and the mode plane is **padded up to whole
    ``(bm0, bm1)`` tiles** (below).

    The ``U`` **diagonal is pre-inverted** (stored as `$1/U_{ii}$`), so the
    backward pass multiplies instead of dividing (`$N$` divisions ->
    `$N$` multiplies per mode -- divisions are far costlier on GPU).

    Each ``y[i]`` is stashed in the output ref between the passes.
    Triton-Pallas has **no scratch / shared memory** ("scratch memory not
    implemented in the Triton backend"), so ``y`` cannot move to fast
    storage; it must round-trip a GMEM ref.  The mode-inner layout makes
    that round-trip coalesced (and L2-hot -- written then re-read soon, in
    reverse).  A ``pltriton.debug_barrier()`` is emitted between the two
    passes on the real-GPU path (it has no CPU lowering) as a defensive
    multi-warp fence -- so that, when a tile spans more than one warp, every
    forward store is globally visible before the backward reads.

    **Why the plane is padded.**  When the tile does not divide the mode
    plane, the boundary tile is partial and Triton masks its loads, and
    that **masked partial-tile path is observed to miscompile on a real
    GPU**, corrupting results *across the grid*, while interpret mode
    and the CUDA lowering both accept it
    (Design notes: "The partial-tile miscompile").  So the kernel only
    ever runs whole tiles; the padded modes get zero ``L``/``U``/``b``
    and -- the ``U`` diagonal being pre-inverted, so the backward sweep
    multiplies, never divides -- solve to a clean zero (no NaN) and are
    cropped off the result.
    The **factors are padded once at construction**
    (:meth:`PerModeBandedPallasOperator.from_mode_inner_factors` says
    why), so only the RHS is padded here per call (with a fallback
    factor pad for direct callers passing true-plane factors).  The
    sequential `$N$`-loop itself is an intrinsic recurrence (no
    Triton-lowerable parallel scan); the only parallelism is across
    modes, which the tiling and grid maximize.

    **Differentiation.**  :func:`_pallas_banded_solve_core` -- this
    function minus the pad and crop, where all three arrays share one
    whole-tile plane -- carries the :func:`jax.custom_vjp` (module
    docstring, "Differentiability"; the rule's derivation:
    :func:`_banded_kernel_call_t`).  The pad and crop stay outside it
    as ordinary differentiable ops, which transpose to each other, so
    the rule needs no shape bookkeeping.

    Parameters
    ----------
    L, U:
        Mode-inner banded factors, ``(N, p, Nkz*, Nkx*)`` (strict lower,
        ``L[i, d] = L_{i, i-p+d}``) / ``(N, p+1, Nkz*, Nkx*)`` (diagonal
        first and **reciprocated**: ``U[i, 0] = 1/U_{i,i}``,
        ``U[i, d] = U_{i, i+d}`` for ``d >= 1``).  The mode plane is
        normally already padded to whole tiles (the stored form); a
        true-plane factor pair is padded here as a fallback.
    b:
        Mode-inner right-hand side, ``(N, k, Nkz, Nkx)`` (real), at the
        **true** mode plane (its trailing dims set the crop of the
        result).
    p:
        Half-bandwidth.
    interpret:
        Run the kernel in Pallas interpret mode (CPU).
    """
    interpret = interpret or _force_interpret
    L, U, b, Nkz, Nkx = _tile_pad_planes(L, U, b)
    out = _pallas_banded_solve_core(L, U, b, p, interpret)
    # Crop the padded modes off (no-op when the plane tiled evenly).
    return out[:, :, :Nkz, :Nkx]


def _banded_kernel_call(
    L: Array, U: Array, b: Array, p: int, interpret: bool
) -> Array:
    """The forward Pallas sweep, at one shared whole-tile mode plane.

    The kernel of :func:`_pallas_banded_solve`, which owns the
    explanation; this is only the ``pallas_call``.  Every array's
    ``(k_z, k_x)`` plane must already tile evenly.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    N = L.shape[0]
    k = b.shape[1]
    Nkz_pad, Nkx_pad = b.shape[2], b.shape[3]
    bm0 = params.solver.pallas_block_m0
    bm1 = params.solver.pallas_block_m1
    assert Nkz_pad % bm0 == 0 and Nkx_pad % bm1 == 0

    def kernel(l_ref, u_ref, b_ref, x_ref):
        # Window row of zeros, vectorized over the (bm0, bm1) mode tile.
        zero = jnp.zeros((k, bm0, bm1), b.dtype)

        # Forward: L y = b (unit lower).  window[d] = y[i-p+d] (zero
        # before row 0); y[i] is stashed in x_ref for the backward pass.
        def fwd(i, window):
            yi = b_ref[i]  # (k, bm0, bm1)
            for d in range(p):
                yi = yi - l_ref[i, d][None] * window[d]
            x_ref[i] = yi
            return window[1:] + (yi,)

        lax.fori_loop(0, N, fwd, (zero,) * p)

        # When a tile spans more than one warp, the forward store and the
        # backward load of ``y[i]`` need not share a thread-to-element
        # layout: make every forward store visible first (lowers to
        # ``__syncthreads()``; GPU only).  A defensive fence (Design notes:
        # "The partial-tile miscompile").
        if not interpret:
            pltriton.debug_barrier()

        # Back: U x = y (upper).  Walk i = N-1..0; window[d] = x[i+1+d]
        # (zero past the last row), read y[i] back from x_ref.  The
        # diagonal is pre-inverted, so the divide becomes a multiply.
        def back(t, window):
            i = N - 1 - t
            s = x_ref[i]  # y[i]
            for d in range(p):
                s = s - u_ref[i, d + 1][None] * window[d]
            xi = s * u_ref[i, 0][None]
            x_ref[i] = xi
            return (xi,) + window[:-1]

        lax.fori_loop(0, N, back, (zero,) * p)

    grid = (Nkz_pad // bm0, Nkx_pad // bm1)

    def idx(i, j):
        return (0, 0, i, j)

    out = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((N, p, bm0, bm1), idx),
            pl.BlockSpec((N, p + 1, bm0, bm1), idx),
            pl.BlockSpec((N, k, bm0, bm1), idx),
        ],
        out_specs=pl.BlockSpec((N, k, bm0, bm1), idx),
        out_shape=jax.ShapeDtypeStruct((N, k, Nkz_pad, Nkx_pad), b.dtype),
        # No ``input_output_aliases`` (Design notes: "No input-output
        # aliasing in the kernel").
        # Force Triton: JAX's default Pallas GPU backend (Mosaic GPU,
        # via jax_pallas_use_mosaic_gpu=True) rejects f64 in its TMA
        # gmem->smem copy ("unsupported TMA dtype f64").  Triton (this
        # kernel's intended backend, also the ROCm path) has no such
        # limit. ``pltriton.CompilerParams`` selects Triton.
        compiler_params=pltriton.CompilerParams(),
        interpret=interpret,
    )(L, U, b)
    return out


def _banded_kernel_call_t(
    L: Array, U: Array, xbar: Array, p: int, interpret: bool
) -> tuple[Array, Array]:
    r"""The transposed Pallas sweep, at one shared whole-tile mode plane.

    The transposed twin of :func:`_banded_kernel_call`: solves
    `$A^T \bar b = \bar x$` for every Fourier mode **on the stored
    factors**, with no un-inversion and no second factorization:
    `$A = LU$` with no pivoting, so
    `$A^T = U^T L^T$` -- forward-substitute with `$U^T$` (lower, its
    diagonal the same reciprocated `$1/U_{ii}$` slot, so a multiply),
    then back-substitute with `$L^T$` (upper, unit diagonal, no
    division anywhere).  Returns ``(bbar, z)`` with
    `$z = U^{-T}\bar x$`, which the backward rule (:func:`_core_bwd`)
    needs as well.

    **Scatter, not gather.**  Written the obvious way this sweep would
    read the band off *other* rows: `$(U^T)_{i, i-d} = U_{i-d, i}$` is
    ``u_ref[i - d, d]`` and `$(L^T)_{i, i+d} = L_{i+d, i}$` is
    ``l_ref[i + d, p - d]``.  Both are row-shifted, so they would need
    a clamped index plus a mask at the ends -- the masked-load shape
    observed to miscompile on GPU.  Instead each pass carries a
    ``p``-deep window of **accumulators for the rows ahead** and
    scatters into it as soon as a value is known, which reads every
    coefficient at the current row and mirrors the forward kernel's
    window of solved values exactly:

    .. math::

        z_i = R_i\,(\bar x_i + w_0), \quad
        w'_t = w_{t+1} - U[i, t{+}1]\,z_i, \quad
        w'_{p-1} = -\,U[i, p]\,z_i

    ascending for `$U^T$`, and

    .. math::

        \bar b_m = z_m + w_0, \quad
        w'_t = w_{t+1} - L[m, p{-}1{-}t]\,\bar b_m, \quad
        w'_{p-1} = -\,L[m, 0]\,\bar b_m

    descending for `$L^T$`.  Same tiling, same whole-tile plane
    padding, same NaN-safety: a padded mode has zero ``L``, ``U`` and
    reciprocal, so both sweeps produce clean zeros.

    **The adjoint rule this serves.**  With `$y = L^{-1}b$`,
    `$x = U^{-1}y$` and a cotangent `$\bar x$`:
    `$\bar b = A^{-T}\bar x$` (this function), and differentiating
    `$Ly = b$`, `$Ux = y$` gives the *dense* cotangents
    `$\bar L_{ij} = -\bar b_i y_j$` and `$\bar U_{ij} = -z_i x_j$`,
    restricted to the stored band and summed over the `$k$` right-hand
    columns (one factor pair serves them all).  The diagonal slot
    stores `$R_i = 1/U_{ii}$` rather than `$U_{ii}$`, so it carries the
    reciprocal's chain rule and flips sign:
    `$\bar R_i = -\bar U_{ii}/R_i^2 = z_i x_i / R_i^2$`.  Deriving that
    slot directly off the kernel recursion is where a factor `$R_i$`
    goes missing -- `$z_i$` itself depends on `$R_i$` -- so it is
    checked numerically against a finite difference in
    ``tests/test_banded_solver.py``
    (``test_pallas_adjoint_matches_portable_sweep``), not trusted.

    Only ever differentiated once (it *is* a backward pass), so it
    carries no rule of its own.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    N = L.shape[0]
    k = xbar.shape[1]
    Nkz_pad, Nkx_pad = xbar.shape[2], xbar.shape[3]
    bm0 = params.solver.pallas_block_m0
    bm1 = params.solver.pallas_block_m1
    assert Nkz_pad % bm0 == 0 and Nkx_pad % bm1 == 0

    def kernel(l_ref, u_ref, xb_ref, b_ref, z_ref):
        zero = jnp.zeros((k, bm0, bm1), xbar.dtype)

        # Forward: U^T z = xbar (lower, diagonal 1/R_i -> a multiply,
        # exactly as the forward sweep's backward pass).  ``window[t]``
        # accumulates the contributions already scattered into row
        # ``i + t``, so every band read is at the *current* row -- see
        # the docstring on why this is a scatter and not a gather.
        def fwd(i, window):
            zi = (xb_ref[i] + window[0]) * u_ref[i, 0][None]
            z_ref[i] = zi
            return tuple(
                window[t + 1] - u_ref[i, t + 1][None] * zi
                for t in range(p - 1)
            ) + (-u_ref[i, p][None] * zi,)

        lax.fori_loop(0, N, fwd, (zero,) * p)

        # ``z`` round-trips a GMEM ref between the passes, like ``y`` in
        # the forward kernel -- here it is the second output rather than
        # a stash, since the adjoint rule wants it.  Same defensive
        # multi-warp fence (GPU-only; no CPU lowering).
        if not interpret:
            pltriton.debug_barrier()

        # Back: L^T bbar = z (upper, unit diagonal, so no division at
        # all).  Descending; ``window[t]`` accumulates for row ``m - t``.
        def back(t_, window):
            m = N - 1 - t_
            bm = z_ref[m] + window[0]
            b_ref[m] = bm
            return tuple(
                window[t + 1] - l_ref[m, p - 1 - t][None] * bm
                for t in range(p - 1)
            ) + (-l_ref[m, 0][None] * bm,)

        lax.fori_loop(0, N, back, (zero,) * p)

    grid = (Nkz_pad // bm0, Nkx_pad // bm1)

    def idx(i, j):
        return (0, 0, i, j)

    out_spec = pl.BlockSpec((N, k, bm0, bm1), idx)
    out_struct = jax.ShapeDtypeStruct((N, k, Nkz_pad, Nkx_pad), xbar.dtype)
    return pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((N, p, bm0, bm1), idx),
            pl.BlockSpec((N, p + 1, bm0, bm1), idx),
            out_spec,
        ],
        out_specs=(out_spec, out_spec),
        out_shape=(out_struct, out_struct),
        compiler_params=pltriton.CompilerParams(),
        interpret=interpret,
    )(L, U, xbar)


def _banded_upper_matvec(U: Array, x: Array, p: int) -> Array:
    r"""`$y = Ux$` from the reciprocated-diagonal banded ``U``.

    Recovers the forward sweep's intermediate `$y$` for the adjoint
    rule in `$O(Np)$`, rather than stashing it: the kernel overwrites
    its ``y`` scratch during the backward pass, and recomputing needs
    no kernel change.  Mode-inner ``(N, p+1, Nkz, Nkx)`` times
    ``(N, k, Nkz, Nkx)``.

    The diagonal term is `$x_i / R_i$`, and a **padded mode has
    `$R_i = 0$` and `$x_i = 0$`** -- a genuine ``0/0`` -- so it takes
    the same guarded-denominator form as :func:`_lu_row`.
    """
    N = x.shape[0]
    r = U[:, 0:1]
    ok = r != 0
    y = jnp.where(ok, x / jnp.where(ok, r, 1.0), 0.0)
    xpad = jnp.pad(x, ((0, p), (0, 0), (0, 0), (0, 0)))
    for d in range(1, p + 1):
        y = y + U[:, d : d + 1] * lax.slice_in_dim(xpad, d, d + N, axis=0)
    return y


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _pallas_banded_solve_core(
    L: Array, U: Array, b: Array, p: int, interpret: bool
) -> Array:
    """The differentiation boundary of the Pallas banded solve.

    :func:`_pallas_banded_solve` minus its pad and crop, so all three
    arrays share one whole-tile mode plane and the ``custom_vjp`` rule
    needs no shape bookkeeping.  The rule is derived in
    :func:`_banded_kernel_call_t`.
    """
    return _banded_kernel_call(L, U, b, p, interpret)


def _core_fwd(
    L: Array, U: Array, b: Array, p: int, interpret: bool
) -> tuple[Array, tuple[Array, Array, Array]]:
    """Forward pass: the solve, keeping ``L``, ``U`` and the solution.

    ``b`` is not kept -- the backward pass needs `$y$`, which
    :func:`_banded_upper_matvec` recovers from ``x`` more cheaply than
    a second triangular sweep on ``b`` would.
    """
    x = _banded_kernel_call(L, U, b, p, interpret)
    return x, (L, U, x)


def _core_bwd(
    p: int,
    interpret: bool,
    res: tuple[Array, Array, Array],
    xbar: Array,
) -> tuple[Array, Array, Array]:
    """Backward pass: the rule derived in :func:`_banded_kernel_call_t`."""
    L, U, x = res
    N = x.shape[0]
    bbar, z = _banded_kernel_call_t(L, U, xbar, p, interpret)
    y = _banded_upper_matvec(U, x, p)

    # L[i, d] = L_{i, i-p+d}: Lbar[i, d] = -sum_k bbar[i, k] y[i-p+d, k].
    ypad = jnp.pad(y, ((p, 0), (0, 0), (0, 0), (0, 0)))
    lbar = -jnp.stack(
        [
            (bbar * lax.slice_in_dim(ypad, d, d + N, axis=0)).sum(axis=1)
            for d in range(p)
        ],
        axis=1,
    )

    # U[i, 0] = 1/U_ii (the reciprocal's chain rule, hence the sign and
    # the square); U[i, d] = U_{i, i+d} for d >= 1.
    xpad = jnp.pad(x, ((0, p), (0, 0), (0, 0), (0, 0)))
    r = U[:, 0]
    ok = r != 0
    cols = [
        jnp.where(ok, (z * x).sum(axis=1) / jnp.where(ok, r * r, 1.0), 0.0)
    ]
    cols += [
        -(z * lax.slice_in_dim(xpad, d, d + N, axis=0)).sum(axis=1)
        for d in range(1, p + 1)
    ]
    ubar = jnp.stack(cols, axis=1)
    return lbar, ubar, bbar


_pallas_banded_solve_core.defvjp(_core_fwd, _core_bwd)


# Never set by a run: force the solve onto the Pallas
# kernel branch while tracing on a machine without a GPU (the branch
# condition is trace-time Python).  Lets the tests, and an offline
# memory measurement, *lower* the ``shard_map(pallas_call)``
# composition for cuda -- the composition
# whose trace-time failures (e.g. the ``check_vma`` out-shape rule) are
# otherwise reachable only on a real GPU, because the CPU branch never
# calls ``pallas_call``.  See ``test_pallas_cuda_lowering_sharded_solve``.
_force_kernel_path: bool = False


def _kernel_path() -> bool:
    r"""Whether this run solves through the Pallas kernel.

    The single predicate behind both the storage choice
    (:func:`_pack_banded_factors`) and the solve dispatch
    (:meth:`PerModeBandedPallasOperator.solve`), so the two can never
    disagree about what the stored factors mean.  Host-side Python
    either way -- the backend is fixed once ``bootstrap`` has run.

    Three inputs, in order:

    1. :data:`_force_kernel_path`, the **trace-only** override
       (its comment): *lowering* the ``shard_map(pallas_call)``
       composition for cuda is a different job from choosing a sweep,
       so it stays first and stays out of the parameter surface.
    2. ``solver.pallas_kernel``, the user's pin: ``False`` takes the
       portable pure-JAX sweep even on GPU (differentiable without the
       custom adjoint, and the reference that adjoint is checked
       against), ``True`` forces the kernel.  ``None`` (the default)
       defers to
    3. ``dist.platform``, which ``bootstrap`` makes the live backend:
       the kernel on :data:`~dnsjax.parameters.TRITON_PLATFORMS` (CUDA
       and ROCm), the portable sweep everywhere else, Intel GPUs
       (``oneapi``) and TPUs included.

    A test flipping :data:`_force_kernel_path` must flip it **before
    building the operator**, not merely before solving.
    """
    if _force_kernel_path:
        return True
    if params.solver.pallas_kernel is not None:
        return params.solver.pallas_kernel
    return params.dist.platform in TRITON_PLATFORMS


def _family_axis() -> int:
    r"""Axis of the band families in a stacked operator's stored factors.

    A stacked operator (:func:`_stack_pallas_operators`) holds one band
    family per solved component, and where that axis sits is part of
    the per-backend storage (:func:`_kernel_path` decides it, as it
    decides the rest):

    - **kernel path:** ``0``, ``(C, N, p, Nkz*, Nkx*)``, the layout the
      kernel's GPU measurements were taken with.  Mapping the
      ``pallas_call`` over the families adds them to the kernel's grid.
    - **CPU:** ``1``, ``(N, C, q, Nkz, Nkx)``: the sweep walks the
      leading axis, a row of every family at once.

    :meth:`PerModeBandedPallasOperator.solve` and
    :func:`_stack_pallas_operators` both read it, so storage and solve
    agree on either path.
    """
    return 0 if _kernel_path() else 1


def _banded_mode_solve(L: Array, U: Array, rhs: Array) -> Array:
    r"""Solve one banded operator over a ``(Nkz, Nkx)`` block (kernel).

    **Local body** of the ``shard_map`` region in
    :meth:`PerModeBandedPallasOperator.solve`: every argument is a
    device-local block (on one device, local = global).  ``L``/``U``
    are the **mode-inner** factors ``(N, p, nkz*, nkx*)`` /
    ``(N, p+1, nkz*, nkx*)`` in the kernel's form (the class docstring's
    table), and ``rhs`` is the **mode-inner** spectral block
    ``(N, nkz, nkx)`` at the true local plane.  The kernel takes no
    complex array, so a complex RHS is split into ``k = 2`` real
    columns, solved, and recombined.

    The split is the **only** layout touch: stacking the real and
    imaginary parts on a new axis 1 lands directly in the
    ``(N, k, Nkz, Nkx)`` layout the kernel reads, with no transpose, and
    the recombine reads the two columns back.  Because the contract is
    mode-inner the hot path feeds this with no transpose at all; a
    mode-outer contract would round-trip ``(N,Nkz,Nkx) <-> (Nkz,Nkx,N)``
    around every ``.solve`` instead (a round-trip XLA does not fuse
    away, ~half this memory-bound solve's HBM traffic).

    The split and recombine stay per solve: carrying the field
    split-real from one solve to the next measured slower (Design notes:
    "No split-real hoist").
    """
    p = L.shape[1]
    is_complex = jnp.iscomplexobj(rhs)
    # (N, Nkz, Nkx) complex -> (N, k, Nkz, Nkx) real, re/im on axis 1.
    b = jnp.stack([rhs.real, rhs.imag], axis=1) if is_complex else rhs[:, None]
    x = _pallas_banded_solve(L, U, b, p)  # (N, k, Nkz, Nkx)
    return lax.complex(x[:, 0], x[:, 1]) if is_complex else x[:, 0]


# Tile-padding diagnostics already reported (one entry per distinct
# local-plane/tile geometry): every operator built for a run shares the
# same mode plane, so Lk/Hk/Hc would otherwise repeat the same note.
_tile_pad_reported: set[tuple[int, int, int, int]] = set()


@register_dataclass_pytree
@dataclass
class PerModeBandedPallasOperator:
    r"""Banded operator solved per-mode via a Pallas sweep.

    Holds the no-pivot banded LU factors (real) in **mode-inner** storage
    (the ``(k_z, k_x)`` mode axes trailing/innermost, for coalesced GPU
    loads); the solve is the banded substitution over that layout
    (mode-tiled Pallas/Triton on GPU, the pure-JAX
    :func:`_banded_solve_mode_inner` on CPU).  A run builds it through
    :func:`_build_pallas_operator`; :meth:`from_mode_inner_factors`
    takes whole factors (:func:`_banded_factor_mode_inner`), and
    :meth:`from_banded_factors` mode-outer ones
    (:func:`_banded_factor`).  The public
    ``.solve`` contract takes the **mode-inner** ``(N, Nkz, Nkx)``
    spectral field, the velocity's native layout -- see :meth:`solve`
    for the component-axis dispatch.

    **The layout is shared by both backends; four transforms on top
    of it are per-backend** (:func:`_kernel_path` decides, and is the
    single predicate behind both the storage and the sweep, so the two
    cannot disagree):

    ==================  ==================  ====================
    stored form         kernel path (GPU)   CPU run
    ==================  ==================  ====================
    ``U`` diagonal      reciprocated        plain
    mode plane          whole-tile padded   the true plane
    stacked families    leading axis        after the ``N`` axis
    structural zeros    stored              trimmed
    ==================  ==================  ====================

    A CPU run never reaches the kernel, so both kernel transforms would
    only be undone again on every solve (Design notes: "Per-backend
    storage").

    **Trimmed factors.**  A finite-difference row reaches about half as
    far from the diagonal in the interior as next to a wall, where the
    stencil is one-sided, and elimination without pivoting fills nothing
    outside a row's own reach.  At ``fd_order`` 8 an interior row of the
    factors has 5 sub- and 4 super-diagonals, against 8 and 8 at the
    walls, so 40 % of the whole factors are zeros (Design notes: "The
    structural zeros of the factors").  The rows that need the full
    half-bandwidth are the last ones each sweep reaches, and they go
    into arrays of their own, ``L_end`` and ``U_end``.

    Attributes
    ----------
    L:
        Strict-lower factor band, mode-inner, ``(N, p, Nkz*, Nkx*)``;
        a stacked operator adds its family axis ``C``
        (:func:`_family_axis`): ``(C, N, p, Nkz*, Nkx*)`` on the kernel
        path, ``(N, C, p, Nkz, Nkx)`` on CPU.  Trimmed, it holds the
        first ``N - e`` rows at a smaller ``p``.
    U:
        Upper factor band, mode-inner, ``(N, p+1, Nkz*, Nkx*)``, with
        ``C`` placed as in *L*; diagonal first, **reciprocated on the
        kernel path only** (plain on CPU -- see the table above).
        Trimmed, it holds the last ``N - e'`` rows at a smaller ``p``.
    L_end, U_end:
        The last ``e`` rows of the lower and the first ``e'`` rows of
        the upper band at the full half-bandwidth; ``None`` where *L*
        and *U* are whole.

    ``Nkz* x Nkx*`` is the stored mode plane: on the kernel path the
    true plane rounded up to whole Pallas tiles **per device shard** at
    construction (zero-filled padded modes; see
    :meth:`from_mode_inner_factors`), and on CPU the true plane itself
    (``Nkz* x Nkx* == Nkz x Nkx``).  Either way ``.solve`` takes and
    returns the **true** mode plane and runs as a ``shard_map``-local
    region.
    """

    L: Array
    U: Array
    L_end: Array | None = None
    U_end: Array | None = None

    @property
    def half_bandwidth(self) -> int:
        """The half-bandwidth of the factored band, a static ``int``."""
        return (self.L if self.L_end is None else self.L_end).shape[-3]

    @classmethod
    def from_banded_factors(
        cls, L: Array, U: Array
    ) -> PerModeBandedPallasOperator:
        r"""Build from mode-outer banded factors.

        Transposes the factors from the mode-outer layout of
        :func:`_banded_factor` (``(Nkz, Nkx, N, p)`` /
        ``(..., N, p+1)``) to the mode-inner storage solved here
        (``(N, p, Nkz, Nkx)`` / ``(N, p+1, Nkz, Nkx)``), then stores
        them through :meth:`from_mode_inner_factors`.  Mirrors
        :meth:`DenseJAXSolver.from_factors`.  The tests and diagnostic
        scripts build this way; a run factors straight into the stored
        layout and never transposes a factor.
        """
        return cls.from_mode_inner_factors(
            jnp.moveaxis(L, (-2, -1), (0, 1)),  # (N, p, Nkz, Nkx)
            jnp.moveaxis(U, (-2, -1), (0, 1)),  # (N, p+1, Nkz, Nkx)
        )

    @classmethod
    def from_mode_inner_factors(
        cls, Li: Array, Ui: Array
    ) -> PerModeBandedPallasOperator:
        r"""Store mode-inner factors in this backend's form.

        *Li* / *Ui* are ``(N, p, Nkz, Nkx)`` / ``(N, p+1, Nkz, Nkx)``
        at the true mode plane with a plain ``U`` diagonal, as
        :func:`_banded_factor_mode_inner` returns them, which the CPU
        sweep takes as they are (trimming them is
        :func:`_pack_banded_factors`').

        **The layout is shared by both backends; two transforms on top
        of it are done here**, two rows of the class docstring's table.
        Only when the run will reach
        the kernel (:func:`_kernel_path`) does this additionally
        reciprocate the ``U`` diagonal -- so the GPU backward sweep
        multiplies instead of dividing, see :func:`_pallas_banded_solve`
        -- and **pre-pad the mode plane up to whole ``(pallas_block_m0,
        pallas_block_m1)`` tiles** with zeros (zero factor rows solve
        padded modes to a clean zero).  A CPU run needs neither (the
        class docstring; Design notes: "Per-backend storage").

        Padding here trades memory for memory (and time): the persistent
        factors grow by the tile-roundup fraction (typically one ``k_z``
        row -- ``Nkz = nz - 1`` is odd, so the plane virtually never
        tiles evenly -- and up to ``bm1 - 1`` ``k_x`` columns), but no
        per-solve ``jnp.pad`` of the factors is needed, which would
        re-copy them into a transient duplicate on every solve of every
        step.  Paying once here shrinks both the step's HBM traffic and
        its transient peak.

        The padding is **per device shard**, in a ``shard_map`` region
        like the FFT pipeline (:func:`_kernel_storage`): the whole-tile
        requirement applies to each device's *local* mode plane -- the
        plane its kernel grid covers -- so each local block is padded to
        ``(ceil(nkz_loc / bm0) * bm0, ceil(nkx_loc / bm1) * bm1)``,
        entirely locally (no communication, no Explicit-mesh sharding
        rules involved).  Local plane sizes are uniform across devices
        (``sharding.nz_spec`` / ``nx_spec`` are divisibility-padded to
        the mesh), so the stored global plane is well-formed:
        ``np0 * nkz_loc_pad x np1 * nkx_loc_pad`` -- the **sum of local
        roundups**, not the global roundup.  On one device local =
        global and this reduces to the plain whole-tile pad.  Any
        nonzero round-up is reported once at startup (main process),
        since the padded modes cost solve work and memory.

        That ``shard_map`` is also load-bearing as a **compilation
        barrier** between the no-pivot factorization and the
        reciprocate-and-pad (Design notes: "The compilation barrier"):
        keep any future **kernel-storage** layout work inside it.
        """
        if not _kernel_path():
            # The shared layout, plain diagonal, true plane.
            return cls(L=Li, U=Ui)
        bm0 = params.solver.pallas_block_m0
        bm1 = params.solver.pallas_block_m1

        # Report the whole-tile round-up once per distinct geometry
        # (host-side; the pad itself happens per shard and per solve
        # for the RHS, both inside traced regions).
        nkz_loc = Li.shape[2] // sharding.np0
        nkx_loc = Li.shape[3] // sharding.np1
        pad_kz = -nkz_loc % bm0
        pad_kx = -nkx_loc % bm1
        if pad_kz or pad_kx:
            key = (nkz_loc, nkx_loc, bm0, bm1)
            if key not in _tile_pad_reported:
                _tile_pad_reported.add(key)
                sharding.print(
                    f"Pallas mode plane: local ({nkz_loc} x "
                    f"{nkx_loc}) modes padded to ({nkz_loc + pad_kz} "
                    f"x {nkx_loc + pad_kx}) for whole ({bm0} x {bm1}) "
                    "tiles."
                )
        Li, Ui = _kernel_storage(Li, Ui, bm0, bm1)
        return cls(L=Li, U=Ui)

    def solve(self, rhs: Array, component_axis: int = 0) -> Array:
        r"""Batched banded solve across ``(kz, kx)`` modes.

        ``rhs`` is **mode-inner** -- ``(N, Nkz, Nkx)`` or
        ``(C, N, Nkz, Nkx)`` for a leading batch axis ``C`` -- the
        velocity field's native spectral layout
        (``sharding.spec_scalar_shard`` / ``spec_vector_shard``); the
        result has the same shape and dtype.  This is the layout the
        Pallas kernel stores its factors in, so the GPU path feeds the
        kernel with no transpose (see :func:`_banded_mode_solve`).

        A stacked operator pairs its families with the RHS components; a
        single operator solves every component of a batched RHS.  The
        CPU sweep takes the component axis as it comes, and the kernel is
        ``vmap``-ped over it, and over the factors' family axis
        (:func:`_family_axis`).

        The whole solve is one ``shard_map`` region (mirroring the FFT
        pipeline): the per-mode systems are independent, so each device
        runs the kernel (GPU) or sweep (CPU) on its **local** mode-plane
        block with zero communication.  The component dispatch
        and all tile pad/crop bookkeeping happen *inside* the body on
        local arrays, where no Explicit-mesh sharding rules apply --
        this is what makes the per-shard factor pre-padding and the
        true-plane crop legal on sharded mode axes, and what carries the
        Pallas path across several GPUs.

        *component_axis* is the position of that batched RHS axis:
        ``0`` (default, ``(C, N, ...)``) or ``1`` (``(N, C, ...)``,
        the y-leading layout the IMM's Hk construction uses so the
        matvecs stay transpose-free -- see ``apply_y_matrix``).  The
        Pallas kernel is per-mode, so *component_axis* only picks the
        ``vmap`` axis; the kernel itself never transposes and the
        output preserves the input layout.  The stacked
        ``component_axis=1`` solve leaves one output transpose, a net
        win (Design notes: "The one remaining IMM transpose").
        """
        ca = component_axis
        fa = _family_axis()
        ends = (self.L_end, self.U_end)

        def _local(
            L_l: Array,
            U_l: Array,
            ends_l: tuple[Array | None, Array | None],
            rhs_l: Array,
        ) -> Array:
            if not _kernel_path():
                axis = 1 if rhs_l.ndim == 4 and ca == 0 else 0
                return _banded_solve_mode_inner(
                    L_l, U_l, rhs_l, *ends_l, axis=axis
                )
            if L_l.ndim == 5:
                return jax.vmap(
                    _banded_mode_solve, in_axes=(fa, fa, ca), out_axes=ca
                )(L_l, U_l, rhs_l)
            if rhs_l.ndim == 4:
                return jax.vmap(
                    _banded_mode_solve, in_axes=(None, None, ca), out_axes=ca
                )(L_l, U_l, rhs_l)
            return _banded_mode_solve(L_l, U_l, rhs_l)

        # kz/kx are the two trailing axes of every operand rank and of
        # the result, for either component_axis.
        fac_spec = P(*(None,) * (self.L.ndim - 2), sharding.a0, sharding.a1)
        rhs_spec = P(*(None,) * (rhs.ndim - 2), sharding.a0, sharding.a1)
        # ``check_vma=False``: with varying-mesh-axes checking on, the
        # ``pallas_call`` out-shape inside a shard_map needs a
        # ``manual_axis_type`` annotation or tracing raises (GPU only:
        # the CPU branch never reaches ``pallas_call``).  The body is
        # communication-free, so the check guards nothing, and without
        # it ``_pallas_banded_solve`` also runs standalone, where no mesh
        # axes exist to annotate.  Guard:
        # ``test_pallas_cuda_lowering_sharded_solve``.
        return shard_map(
            _local,
            mesh=sharding.mesh,
            in_specs=(
                fac_spec,
                fac_spec,
                jax.tree.map(lambda _: fac_spec, ends),
                rhs_spec,
            ),
            out_specs=rhs_spec,
            check_vma=False,
        )(self.L, self.U, ends, rhs)


@partial(jax.jit, static_argnums=(2, 3))
def _kernel_storage(
    Li: Array, Ui: Array, bm0: int, bm1: int
) -> tuple[Array, Array]:
    """The kernel path's two storage transforms, as one program.

    Reciprocate the ``U`` diagonal slot, then pad each device's local
    mode plane to whole ``(bm0, bm1)`` tiles inside the ``shard_map``
    that :meth:`PerModeBandedPallasOperator.from_mode_inner_factors`
    explains (the barrier and the per-shard pad).  Jitted so a setup
    build compiles it once instead of operation by operation, as an
    eager ``shard_map`` would on every call; inside the jitted ``set_dt``
    rebuild it inlines, keeping that barrier where it was.
    """
    Ui = Ui.at[:, 0].set(1.0 / Ui[:, 0])  # reciprocate diagonal slot

    def _pad_local(L_l: Array, U_l: Array) -> tuple[Array, Array]:
        pad_kz = -L_l.shape[2] % bm0
        pad_kx = -L_l.shape[3] % bm1
        if not (pad_kz or pad_kx):
            return L_l, U_l
        pad = [(0, 0), (0, 0), (0, pad_kz), (0, pad_kx)]
        return jnp.pad(L_l, pad), jnp.pad(U_l, pad)

    spec = P(None, None, sharding.a0, sharding.a1)
    return shard_map(
        _pad_local,
        mesh=sharding.mesh,
        in_specs=(spec, spec),
        out_specs=(spec, spec),
    )(Li, Ui)


def _stack_pallas_operators(
    *ops: PerModeBandedPallasOperator,
) -> PerModeBandedPallasOperator:
    """Stack Pallas banded operators along the family axis.

    One band family per operator, on :func:`_family_axis`: leading on
    the kernel path, right after the wall-normal axis on CPU.
    """
    axis = _family_axis()
    return jax.tree.map(lambda *parts: jnp.stack(parts, axis=axis), *ops)


def _pack_banded_factors(
    factors: list[tuple[Array, Array]], trim: _BandTrim | None
) -> PerModeBandedPallasOperator:
    """Assemble factored band pairs into one Pallas operator.

    *factors* are mode-inner pairs, as :func:`_banded_factor_mode_inner`
    returns them, stored whole where *trim* is ``None`` (the kernel path)
    and cut to it otherwise.  One pair becomes a plain operator; several
    are stacked along the family axis (:func:`_stack_pallas_operators`).
    Shared tail of the checked
    :func:`_build_pallas_operator` and the unchecked
    :func:`_factor_pallas_operator`.
    """
    if trim is None:
        ops = [
            PerModeBandedPallasOperator.from_mode_inner_factors(L, U)
            for (L, U) in factors
        ]
    else:
        ops = [
            PerModeBandedPallasOperator(*_trim_factors(L, U, trim))
            for (L, U) in factors
        ]
    return ops[0] if len(ops) == 1 else _stack_pallas_operators(*ops)


def _factor_pallas_operator(
    a_bands: list[Array], like: PerModeBandedPallasOperator
) -> PerModeBandedPallasOperator:
    r"""Factor one operator group for the Pallas backend, unchecked.

    The jittable counterpart of :func:`_build_pallas_operator`: the
    same no-pivot banded LU (:func:`_banded_factor_mode_inner`) and
    operator assembly, with **no** setup-time residual/growth
    verification (no host syncs, no raise) -- so it can run inside
    ``jit``, e.g. the adaptive-``dt`` operator rebuild (the flow
    builders' ``set_dt``).  *like* is the checked operator it replaces,
    whose storage, trim included, it takes: only shapes are read.

    The adaptive setup runs the checked build on the same band
    structure at ``step.dt_max``, where the Helmholtz diagonal
    `$1/\Delta t + c\,\nu\,k^2$` is least dominant.  Where no pivot can
    vanish (CGL grids, the pipe) that settles every rebuild, the growth
    being the same at any step.  On a stretched Cartesian or annular grid
    at ``fd_order`` 8 or more it does not, unless
    `$1/(c\nu\,\Delta t_{\max})$` lies above the highest such value: a
    smaller step can bring a mode next to a vanishing pivot, whose solve
    then loses digits with no message (Design notes: "Element growth of
    the no-pivot factors").
    """
    trim = None
    if like.L_end is not None:
        trim = _BandTrim(
            lower=like.L.shape[-3],
            lower_rows=like.L_end.shape[0],
            upper=like.U.shape[-3] - 1,
            upper_rows=like.U_end.shape[0],
        )
    return _pack_banded_factors(
        [_banded_factor_mode_inner(A) for A in a_bands], trim
    )


@jax.jit
def _factor_checked(a_band: Array) -> tuple[Array, ...]:
    r"""Factor one band and measure it, mode by mode.

    The device half of :func:`_build_pallas_operator`, compiled once
    per band shape -- a group's bands, and a run's ``Lk``,
    ``Hk(dt_max)`` and ``Hk`` builds, share the program.  *a_band* is
    in the builders' mode-outer layout.  Returns ``(L, U, residual,
    max_u, max_a)``: the factors in the stored layout
    (:func:`_banded_factor_mode_inner`), then three ``(Nkz, Nkx)``
    per-mode planes the host reduces to the two stability measures --

    - the solve residual `$\max |A x - b|$` with `$b = 1$`
      (`$\|b\| = 1$`) through the factors (:func:`_probe_residual`);
    - the element growth `$\max |U| / \max |A|$`, from the per-mode
      ``max_u`` and ``max_a``.

    The reductions across devices run as separate small programs, the
    host reducing the planes (:func:`_build_pallas_operator`), and both
    loops read the band in place, so the program holds no band-sized
    temporary (Design notes: "The setup check's programs").  A pure
    function of its argument, so a module-level ``jit`` is safe to
    share.
    """
    L, U = _banded_factor_mode_inner(a_band)
    max_u = jnp.max(jnp.abs(U), axis=(0, 1))
    max_a = jnp.max(jnp.abs(a_band), axis=(-2, -1))
    return L, U, _probe_residual(a_band, L, U), max_u, max_a


def _probe_residual(a_band: Array, L: Array, U: Array) -> Array:
    r"""Per-mode `$\max_i |(A x - b)_i|$` with `$b = 1$` through the factors.

    Every mode at once: *a_band* is the operator in the builders'
    mode-outer layout, *L* / *U* its plain stored factors, and `$x$`
    comes from the CPU sweep :func:`_banded_solve_mode_inner`; the
    result is the ``(Nkz, Nkx)`` plane of each mode's largest row
    residual.  `$\|b\| = 1$`, so its maximum is the relative residual
    :func:`_build_pallas_operator` judges.  The matvec runs row by row
    on the band in place, keeping the running maximum, so it makes no
    band-sized temporary.
    """
    N, p = L.shape[:2]
    # ``ones_like`` a slice of the (mode-sharded) factors so the probe
    # inherits their sharding -- a plain ``jnp.ones`` is replicated and
    # mismatches under the Explicit mesh.
    x = _banded_solve_mode_inner(L, U, jnp.ones_like(L[:, 0]))
    xp = jnp.pad(x, [(p, p)] + [(0, 0)] * (x.ndim - 1))

    def row(i, worst):
        r = jnp.sum(
            _band_row(a_band, i) * lax.dynamic_slice_in_dim(xp, i, 2 * p + 1),
            axis=0,
        )
        return jnp.maximum(worst, jnp.abs(r - 1.0))

    return lax.fori_loop(0, N, row, jnp.zeros_like(x[0]))


# Element-growth bound for the setup-time stability check in
# :func:`_build_pallas_operator`.  It discriminates genuine no-pivot LU
# instability (element growth, explosive when it occurs) from mere
# ill-conditioning of the operator itself (solve residual above
# tolerance with `$O(1)$` growth, e.g. the near-singular Poisson `$L_k$`
# at the smallest nonzero `$k^2$` of a huge box), where pivoting would
# change nothing fundamental.  Growth passes ``1e3`` only next to a
# vanishing pivot, which CGL grids and the pipe do not have (Design
# notes: "Element growth of the no-pivot factors").
_NO_PIVOT_GROWTH_TOL: float = 1e3


def _build_pallas_operator(
    a_bands: list[Array],
    label: str,
) -> PerModeBandedPallasOperator:
    r"""Factor one operator group for the Pallas backend, with checks.

    For one operator group (``a_bands`` has one banded operator, or
    several that are stacked into one homogeneous operator): factor
    each with the no-pivot banded LU, then verify the group once at
    setup:

    - LU element growth ``max|U| / max|A|`` of any one mode above
      :data:`_NO_PIVOT_GROWTH_TOL`, or any non-finite factor or
      residual, means the no-pivot factorization itself is unstable:
      hard ``RuntimeError``, whose message names the remedies.
    - A solve residual above ``params.solver.pallas_stability_tol``
      with benign growth indicates an ill-conditioned operator, not an
      unstable factorization; pivoting would not help, so the build
      proceeds after printing a notice.

    A ``[pallas] {label}: ...`` line with the measured residual and
    growth is printed at setup for the group either way.

    The factorization and its per-mode measures are one compiled
    program per band (:func:`_factor_checked`), their cross-device
    maxima two small ones; only the two scalars cross to the host.

    Parameters
    ----------
    a_bands:
        Banded operators ``(Nkz, Nkx, N, 2p+1)`` forming the group.
    label:
        Operator-group name for the diagnostic (e.g. ``"Hk"``).
    """
    checked = [_factor_checked(A) for A in a_bands]
    # The cross-device maxima run here, outside the looping program
    # (Design notes: "The setup check's programs").
    resids = [float(jnp.max(r)) for _, _, r, _, _ in checked]
    # Per mode, then the worst mode: a mode whose |A| is small against
    # the group's largest would hide its growth in a ratio of maxima.
    growths = [float(jnp.max(mu / ma)) for _, _, _, mu, ma in checked]
    # The group's worst band -- and a NaN in *any* band, which ``max``
    # would drop unless it came first.
    resid = math.nan if any(map(math.isnan, resids)) else max(resids)
    growth = math.nan if any(map(math.isnan, growths)) else max(growths)

    # ``not (growth <= tol)`` also catches non-finite growth from a
    # no-pivot breakdown (``nan > tol`` would be False).
    if not (growth <= _NO_PIVOT_GROWTH_TOL) or not math.isfinite(resid):
        raise RuntimeError(
            f"[pallas] {label}: no-pivot banded LU is unstable "
            f"(element growth {growth:.1e}, residual {resid:.2e}). "
            "A pivot vanishes near one of this operator's modes, which "
            "happens on tanh and custom grids: use geo.grid_type 'cgl', "
            "another number of wall-normal points, a lower res.fd_order "
            "(6 suffices unless this is a pressure operator, Lp, or Lk "
            "with res.consistent_imm off), or solver.backend 'dense', "
            "which factors with pivoting."
        )
    tol = params.solver.pallas_stability_tol
    if resid > tol:
        sharding.print(
            f"[pallas] {label}: residual {resid:.2e} > tol {tol:.0e}, "
            f"growth {growth:.1e} benign -> ill-conditioned operator, "
            "not LU instability; proceeding (raise "
            "solver.pallas_stability_tol to silence)"
        )
    else:
        sharding.print(
            f"[pallas] {label}: no-pivot banded LU "
            f"(residual {resid:.2e}, growth {growth:.1e})"
        )
    factors = [(L, U) for L, U, *_ in checked]
    if _kernel_path():
        return _pack_banded_factors(factors, None)
    # The group shares one trim: the widest reach of any member, row by row.
    reach = np.max([_row_reach(L, U) for L, U in factors], axis=0)
    return _pack_banded_factors(
        factors, _least_trim(*reach, factors[0][0].shape[1])
    )
