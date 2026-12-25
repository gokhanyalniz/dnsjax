r"""Geometry-independent linear solver infrastructure.

Provides the two solver backends used by wall-bounded geometries: the
per-mode banded production solver
(:class:`PerModeBandedOperator`, ``solver.backend = "banded"``,
the default) and the batched dense LU reference solver
(:class:`DenseJAXSolver`, ``"dense"`` -- full `$(N_y, N_y)$` pivoted
factors per Fourier mode, kept for mathematical readability and as
the regression reference for the banded path).  Both solver classes
support a leading batch axis (e.g. the 3 velocity components).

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
:func:`_build_banded_operator`
measures every mode at setup (solve-residual probe + LU element-growth
check, computed with the factorization: :func:`_factor_checked`) and
hard-errors with an actionable message on a genuinely unstable
factorization instead of proceeding silently.

Differentiability
-----------------
The GPU kernel is opaque to JAX, so :func:`_kernel_solve` tells it what
the kernel computes, through :func:`jax.lax.custom_linear_solve`: the
operator, a banded product with the stored factors
(:func:`_factored_matvec`), its solve, and the solve of its transpose,
the mirrored sweep on the *same stored factors*, with no un-inversion and
no second factorization.  Forward mode, reverse mode and their
compositions follow, for ``L`` and ``U`` as well as the right-hand side,
from differentiating `$L(Ux) = b$`: a derivative in one direction takes
one more kernel call.  The two pure-JAX sweeps, the mode-outer
:func:`_banded_solve_batched` and the mode-inner
:func:`_banded_solve_mode_inner` (the CPU solve, which
``solver.gpu_kernel = "none"`` selects on a GPU), are left
differentiating through their own loops **deliberately**: they are
independent of the kernel's rule, and of each other
(``tests/test_banded_solver.py``), so neither may be routed through
:func:`_kernel_solve`.  The kernel's own derivatives are checked against
dense solves (``tests/test_banded_kernels.py``).

Complex right-hand sides
------------------------
All operators here are **real**; only the RHS may be complex.  To
avoid promoting the (large) factors to complex on every solve --
which `jax.scipy.linalg.lu_solve` would do, tripling the factor
memory traffic and doubling the triangular-solve FLOPs -- the CPU
sweep multiplies element by element, where JAX keeps a real factor
real, and the dense LU and the GPU kernel split a complex
RHS into a real array with a re/im axis of length 2,
solve two real RHS columns, and recombine: a trailing axis for
the dense LU (`$\ldots, N_y$` complex `$\to \ldots, N_y, 2$` real),
the one before the mode plane for the kernel (`$N_y, N_{k_z}, N_{k_x}
\to N_y, 2, N_{k_z}, N_{k_x}$`, :func:`_banded_mode_solve`).  The split
and merge are single fused elementwise passes over the RHS, far
cheaper than the factor-sized conversion they replace.  The dense
LU's permutations are precomputed at factorization time so its solve
path (:func:`_permuted_tri_solve`: permutation gather + two
batched :func:`jax.lax.linalg.triangular_solve` calls) needs no
per-call pivot conversion.

The banded backend's solve is a communication-free ``shard_map``-local
region over each device's mode-plane block, mirroring the
:mod:`dnsjax.fft` pipeline (:meth:`PerModeBandedOperator.solve`).

Design notes
------------
Measurements and rejected alternatives: ``docs/design/solvers.md``.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from types import ModuleType
from typing import NamedTuple

import jax
import jax.scipy.linalg as sla
import numpy as np
from jax import Array, lax, shard_map
from jax import numpy as jnp
from jax.lax import linalg as lax_linalg
from jax.sharding import PartitionSpec as P
from jax.typing import DTypeLike

from .parameters import gpu_kernel, kernel_tile, params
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
        rather than at the call sites so the banded backend can
        drop it (see :func:`_banded_mode_solve`).  Either
        *component_axis* takes one ``moveaxis`` to bring ``Ny`` to the
        block axis (this backend is mode-outer regardless -- the banded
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


# ── Per-mode banded solver ───────────────────────────────────────
#
# One independent banded system per Fourier mode, swept along N_y by a
# custom kernel on a CUDA or ROCm GPU and by pure-JAX scans elsewhere
# (Design notes: "Why a custom kernel", "The kernel's mode tile").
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
    :func:`_build_banded_operator` reports as a breakdown.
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
    :class:`PerModeBandedOperator` stores and solves.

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
    :meth:`PerModeBandedOperator.from_banded_factors` take, kept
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
    (CPU) or the kernel (GPU), which read the stored mode-inner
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
    factors as :class:`PerModeBandedOperator` stores them, trimmed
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


@jax.tree_util.register_static
@dataclass(frozen=True)
class _Mirror:
    r"""How the factors at spanwise ``+k`` serve the modes at ``-k`` too.

    Family ``f`` at ``-k`` has the factors of family ``partners[f]`` at
    ``+k``: its own where the operator depends on `$k^2$` alone, and those
    of the other spin where, as in the pipe, it depends on
    `$(k \pm 1)^2$`.  The map is its own inverse, and static, so
    that a jitted solve compiles it in.

    A solve adds one row of padding after the spanwise rows ``0, 1, ...,
    -2, -1``.  Counted from the two ends, equal rows are then ``+k`` and
    ``-k``, and the padding is the image of ``k = 0``, a row that each
    family keeps for itself.
    """

    partners: tuple[int, ...]

    def expand(self, stored: Array) -> Array:
        """The whole padded plane of ``(F, rows, q, k >= 0, Nkx)`` factors."""
        behind = jnp.concatenate([stored[f : f + 1] for f in self.partners])
        return jnp.concatenate([stored, behind[..., ::-1, :]], axis=-2)


@jax.jit
def _mirror_images(
    one: tuple[Array, Array], other: tuple[Array, Array]
) -> Array:
    """Whether *one*'s factors at ``k`` are *other*'s at ``-k``, bit for bit.

    For every ``k`` but 0; both are mode-inner pairs of the whole plane,
    whose spanwise rows are ``0, 1, ..., -2, -1``.
    """
    return jnp.all(
        jnp.stack(
            [
                jnp.all(a[:, :, 1:] == b[:, :, :0:-1])
                for a, b in zip(one, other, strict=True)
            ]
        )
    )


def _find_mirror(factors: list[tuple[Array, Array]]) -> _Mirror | None:
    """The map by which a group's factors serve both spanwise signs.

    ``None`` where they cannot: a family has no mirror image in the group,
    a device does not hold both signs (``np0 > 1`` splits the spanwise
    modes into contiguous blocks), or there are more families than the
    kernels' map holds.
    """
    nkz = factors[0][0].shape[2]
    if sharding.np0 > 1 or nkz % 2 == 0 or nkz < 3 or len(factors) > 8:
        return None
    partners: dict[int, int] = {}
    for f in range(len(factors)):
        if f in partners:
            continue
        for g in range(f, len(factors)):
            if g not in partners and _mirror_images(factors[f], factors[g]):
                partners[f], partners[g] = g, f
                break
        else:
            return None
    return _Mirror(tuple(partners[f] for f in range(len(factors))))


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


def _upper_rows(U: Array, x: Array, first: int) -> Array:
    r"""Rows of `$y = Ux$`, from *first* on, as many as *U* holds.

    *U* is ``(F, rows, q+1, Nkz, Nkx)`` with its diagonal reciprocated,
    *x* ``(..., F, N, k, Nkz, Nkx)``.  A padded mode's stored reciprocal
    is zero, and so is its solution: ``0/0``, which takes the guarded
    denominator of :func:`_lu_row`.
    """
    rows, q = U.shape[1], U.shape[2] - 1
    r = U[:, :, :1]
    ok = r != 0
    here = lax.slice_in_dim(x, first, first + rows, axis=-4)
    y = jnp.where(ok, here / jnp.where(ok, r, 1.0), 0.0)
    pad = [(0, 0)] * x.ndim
    pad[-4] = (0, q)
    ahead = jnp.pad(x, pad)
    for d in range(1, q + 1):
        at = first + d
        y = y + U[:, :, d : d + 1] * lax.slice_in_dim(
            ahead, at, at + rows, axis=-4
        )
    return y


def _lower_rows(L: Array, y: Array, first: int) -> Array:
    r"""Rows of `$Ly$`, `$L$` unit lower, as :func:`_upper_rows`."""
    rows, q = L.shape[1:3]
    pad = [(0, 0)] * y.ndim
    pad[-4] = (q, 0)
    behind = jnp.pad(y, pad)
    out = lax.slice_in_dim(y, first, first + rows, axis=-4)
    for d in range(q):
        at = first + d
        out = out + L[:, :, d : d + 1] * lax.slice_in_dim(
            behind, at, at + rows, axis=-4
        )
    return out


def _factored_matvec(
    factors: tuple[Array, ...], x: Array, axis: int, mirror: _Mirror | None
) -> Array:
    r"""`$b = L(Ux)$` from the kernel's stored factors.

    The operator that :func:`_kernel_solve` differentiates; a solve alone
    never evaluates it.  Arguments as in :func:`_sweep`.
    """
    if mirror is not None:
        factors = tuple(map(mirror.expand, factors))
    L, U, *ends = factors
    x = jnp.moveaxis(x, axis, 0)
    shape = x.shape
    x = x.reshape(-1, L.shape[0], *shape[1:])  # c = m F + f
    y = _upper_rows(U, x, ends[1].shape[1] if ends else 0)
    if ends:
        y = jnp.concatenate([_upper_rows(ends[1], x, 0), y], axis=-4)
    b = _lower_rows(L, y, 0)
    if ends:
        b = jnp.concatenate([b, _lower_rows(ends[0], y, L.shape[1])], axis=-4)
    return jnp.moveaxis(b.reshape(shape), 0, axis)


#: The `$k_x$` modes of a program on shared factors.  It takes one spanwise
#: row and its mirror image, and Mosaic fills its 128 lanes with each.
_MIRROR_TILE_KX: dict[str, int] = {"triton": 32, "mosaic": 128}


def _kernel_tile(mirrored: bool = False) -> tuple[int, int]:
    """Modes per kernel program along `$k_z$` and `$k_x$`.

    *mirrored*: on shared factors, where the two spanwise rows are ``+k``
    and ``-k``.
    """
    kernel = _kernel()
    if mirrored:
        return 2, params.solver.tile_kx or _MIRROR_TILE_KX[kernel]
    return kernel_tile(kernel)


def _kernel_module() -> ModuleType:
    """The module of this run's GPU kernel (:func:`_kernel`).

    Imported here, on the first solve that reaches it, because it imports
    on a machine with GPU support only.
    """
    return importlib.import_module(f".banded_{_kernel()}", __package__)


def _sweep(
    factors: tuple[Array, ...],
    b: Array,
    axis: int,
    transpose: bool,
    mirror: _Mirror | None = None,
) -> Array:
    r"""One kernel call: solve `$LUx = b$`, or `$(LU)^T x = b$`.

    The kernel takes no ``vmap``, so the call carries a rule for it that
    folds the batch into the family axis, one kernel call for the whole
    batch.  Right-hand sides that share their operator go on
    sharing it, with no copy of the factors.

    Parameters
    ----------
    factors:
        ``(L, U)`` or ``(L, U, L_end, U_end)``, the stored blocks of one
        device with a leading axis of ``F`` operators.
    b:
        Real, ``(C, N, k, Nkz*, Nkx*)``, or ``(N, C, k, Nkz*, Nkx*)`` with
        *axis* 1, at the factors' whole-tile mode plane.  ``C`` is a
        multiple of ``F``: right-hand side ``c`` goes with operator
        ``c % F``.
    axis:
        The axis of *b* that ``C`` is.
    transpose:
        Solve with `$(LU)^T$`.
    mirror:
        Set, the factors hold the spanwise rows ``k >= 0`` alone, half of
        *b*'s padded plane.
    """
    kernel = _kernel_module()
    tile, plane = _kernel_tile(mirror is not None), b.shape[-2:]
    rows = factors[0].shape[-2]
    fits = plane[0] == 2 * rows if mirror else plane[0] % tile[0] == 0
    if not fits or plane[1] % tile[1]:
        raise ValueError(f"a {plane} mode plane holds no whole {tile} tiles")
    partners = None if mirror is None else mirror.partners

    @jax.custom_batching.custom_vmap
    def call(factors: tuple[Array, ...], b: Array) -> Array:
        return kernel.sweep(factors, b, axis, tile, transpose, partners)

    @call.def_vmap
    def fold(size, mapped, factors, b):
        if not mapped[1]:
            b = jnp.broadcast_to(b, (size, *b.shape))
        if any(mapped[0]):
            # Batch entry i's operators have to be those of its right-hand
            # sides under ``c % F``: one operator per right-hand side.
            copies = b.shape[1 + axis] // factors[0].shape[-5]

            def lead(factor: Array, is_mapped: bool) -> Array:
                if not is_mapped:
                    factor = jnp.broadcast_to(factor, (size, *factor.shape))
                factor = jnp.tile(factor, (1, copies, 1, 1, 1, 1))
                return factor.reshape(-1, *factor.shape[2:])

            factors = tuple(map(lead, factors, mapped[0]))
        b = jnp.moveaxis(b, 0, axis)
        shape = b.shape
        b = b.reshape(*shape[:axis], -1, *shape[axis + 2 :])
        x = _sweep(factors, b, axis, transpose, mirror).reshape(shape)
        return jnp.moveaxis(x, axis, 0), True

    return call(factors, b)


def _kernel_solve(
    factors: tuple[Array, ...], b: Array, axis: int, mirror: _Mirror | None
) -> Array:
    """:func:`_sweep`, differentiable (module docstring)."""
    return lax.custom_linear_solve(
        lambda x: _factored_matvec(factors, x, axis, mirror),
        b,
        solve=lambda _, r: _sweep(factors, r, axis, False, mirror),
        transpose_solve=lambda _, r: _sweep(factors, r, axis, True, mirror),
    )


def _tiled_solve(
    factors: tuple[Array, ...], b: Array, axis: int, mirror: _Mirror | None
) -> Array:
    r"""The kernel's solve at any mode plane: pad, solve, crop.

    *b* is at the true mode plane, its two trailing axes; the *factors*
    are stored at that plane rounded up to whole tiles
    (:meth:`PerModeBandedOperator.from_mode_inner_factors`), or, with a
    *mirror*, at its rows ``k >= 0``, rounded up along `$k_x$` alone.

    **Why the plane is padded.**  Where a tile overhangs the mode plane, a
    kernel has to mask its loads.  Triton has been observed to miscompile
    that path on a GPU, corrupting results across the whole grid, while
    the same program interpreted on a CPU is right and compiles without
    a complaint (Design notes: "The partial-tile miscompile").  So a
    kernel only ever runs whole tiles, and holds no mask.  A padded mode has
    zero factors and a zero right-hand side.  The `$U$` diagonal being
    stored as its reciprocal, the sweep never divides, and the mode solves
    to zeros, which are cropped off.

    The pad and the crop are ordinary operations outside
    :func:`_kernel_solve`, and transpose to each other.
    """
    nkz, nkx = b.shape[-2:]
    rows, columns = factors[0].shape[-2:]
    more = (2 * rows if mirror else rows) - nkz
    pad = [(0, 0)] * (b.ndim - 2) + [(0, more), (0, columns - nkx)]
    x = _kernel_solve(factors, jnp.pad(b, pad), axis, mirror)
    return x[..., :nkz, :nkx]


# Never set by a run: the kernel to take on a machine without a GPU (read
# at trace time).  With the kernel's module replaced by the stand-in of
# ``tests/_triton_on_numpy.py``, the tests execute the whole ``.solve``
# there; an offline lowering for ``cuda`` reaches the composition whose
# failures would otherwise show on a GPU only.
_force_kernel: str | None = None


def _kernel() -> str | None:
    r"""The GPU kernel this run solves through; ``None``: no kernel.

    The single choice behind the kernel's module (:func:`_kernel_module`),
    the storage (:meth:`PerModeBandedOperator.from_mode_inner_factors`)
    and the solve dispatch (:meth:`PerModeBandedOperator.solve`), so
    that they can never disagree about what the stored factors mean.
    Host-side Python: the backend is fixed once ``bootstrap`` has run.

    It is :data:`_force_kernel` on a machine without a GPU (its comment),
    and else what the parameters say
    (:func:`dnsjax.parameters.gpu_kernel`).

    A test setting :data:`_force_kernel` must set it **before building
    the operator**, not merely before solving.
    """
    return _force_kernel or gpu_kernel()


def _family_axis() -> int:
    r"""Axis of the band families in a stacked operator's stored factors.

    A stacked operator (:func:`_stack_banded_operators`) holds one band
    family per solved component, and where that axis sits is part of
    the per-backend storage (:func:`_kernel` decides it, as it
    decides the rest):

    - **kernel path:** ``0``, ``(C, N, p, Nkz*, Nkx*)``: the families
      are the first axis of the kernel's grid, a program each.
    - **CPU:** ``1``, ``(N, C, q, Nkz, Nkx)``: the sweep walks the
      leading axis, a row of every family at once.

    :meth:`PerModeBandedOperator.solve` and
    :func:`_stack_banded_operators` both read it, so storage and solve
    agree on either path.
    """
    return 0 if _kernel() else 1


def _banded_mode_solve(
    factors: tuple[Array, ...],
    rhs: Array,
    axis: int,
    mirror: _Mirror | None = None,
) -> Array:
    r"""Solve over one device's ``(Nkz, Nkx)`` block, through the kernel.

    **Local body** of the ``shard_map`` region in
    :meth:`PerModeBandedOperator.solve`: every argument is a
    device-local block (on one device, local = global).  *factors* and
    *mirror* are the operator's, as the class docstring says, and *rhs* is
    that method's, with its component axis, if it has one, at *axis*.

    The kernel takes no complex array, so a complex right-hand side is
    split into two real columns, solved, and recombined.  The split is
    the **only** layout touch: the new axis goes right before the mode
    plane, where the kernel reads it, for either *axis*, so nothing is
    transposed on the way in or out.  A mode-outer contract would
    round-trip ``(N, Nkz, Nkx) <-> (Nkz, Nkx, N)`` around every ``.solve``
    instead, a round-trip XLA does not fuse away, about half of this
    memory-bound solve's traffic.

    The split and recombine stay per solve: carrying the field
    split-real from one solve to the next brings no gain (Design notes:
    "No split-real hoist").
    """
    if factors[0].ndim == 4:
        factors = tuple(f[None] for f in factors)  # one operator
    single = rhs.ndim == 3
    if single:
        rhs, axis = rhs[None], 0
    if jnp.iscomplexobj(rhs):
        b = jnp.stack([rhs.real, rhs.imag], axis=-3)
        x = _tiled_solve(factors, b, axis, mirror)
        x = lax.complex(x[..., 0, :, :], x[..., 1, :, :])
    else:
        x = _tiled_solve(factors, rhs[..., None, :, :], axis, mirror)
        x = x[..., 0, :, :]
    return x[0] if single else x


# Whether the kernel path trims its factors as the CPU path does, against
# whole ones with their structural zeros.  A run stores them whole;
# ``lab/scripts/performance/kernel_ab.py`` times both.
_TRIM_KERNEL_FACTORS: bool = False

# Whether the kernel path keeps the factors of the spanwise modes k >= 0
# alone, where those serve -k too (:class:`_Mirror`).  Off in a run, and
# timed by the same script.
_SHARE_KERNEL_FACTORS: bool = False


# Tile-padding diagnostics already reported (one entry per distinct
# local-plane/tile geometry): every operator built for a run shares the
# same mode plane, so Lk/Hk/Hc would otherwise repeat the same note.
_tile_pad_reported: set[tuple[int, int, int, int]] = set()


@register_dataclass_pytree
@dataclass
class PerModeBandedOperator:
    r"""Banded operator solved by a sweep per Fourier mode.

    Holds the no-pivot banded LU factors (real) in **mode-inner** storage
    (the ``(k_z, k_x)`` mode axes trailing/innermost, for coalesced GPU
    loads); the solve is the banded substitution over that layout (the
    mode-tiled kernel on a GPU, the pure-JAX
    :func:`_banded_solve_mode_inner` on CPU).  A run builds it through
    :func:`_build_banded_operator`; :meth:`from_mode_inner_factors`
    takes whole factors (:func:`_banded_factor_mode_inner`), and
    :meth:`from_banded_factors` mode-outer ones
    (:func:`_banded_factor`).  The public
    ``.solve`` contract takes the **mode-inner** ``(N, Nkz, Nkx)``
    spectral field, the velocity's native layout -- see :meth:`solve`
    for the component-axis dispatch.

    **The layout is shared by both backends; four transforms on top
    of it are per-backend** (:func:`_kernel` decides, and is the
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
    stencil is one-sided.  Elimination without pivoting keeps that shape,
    because the last column of such a band never moves back from one row
    to the next: a row is filled only as far as an earlier one reached.
    At ``fd_order`` 8 an interior row of the factors has 5 sub- and 4
    super-diagonals, against 8 and 8 at the walls, so 40 % of the whole
    factors are zeros (Design notes: "The structural zeros of the
    factors").  The rows that need the full half-bandwidth are the last
    ones each sweep reaches, and they go into arrays of their own,
    ``L_end`` and ``U_end``.

    **Shared factors.**  An operator depends on the spanwise wavenumber
    through `$k^2$`, or, in the pipe's spin pair, through
    `$(k \pm 1)^2$`, so its factors at ``-k`` repeat those at ``+k`` of
    the same family or of the other one.  With a *mirror* only the rows
    ``k >= 0`` are stored, and a program solves both signs with one load
    of each entry.  It takes a kernel, a device that holds both signs
    (``np0 = 1``) and factors that are equal bit for bit, which the build
    measures (:func:`_find_mirror`; Design notes: "One set of factors for
    both spanwise signs").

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
    mirror:
        Which family's factors serve each family at ``-k``; ``None``
        where the factors hold both signs.

    ``Nkz* x Nkx*`` is the stored mode plane: on the kernel path the
    true plane rounded up to whole tiles **per device shard** at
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
    mirror: _Mirror | None = None

    @property
    def half_bandwidth(self) -> int:
        """The half-bandwidth of the factored band, a static ``int``."""
        return (self.L if self.L_end is None else self.L_end).shape[-3]

    @classmethod
    def from_banded_factors(cls, L: Array, U: Array) -> PerModeBandedOperator:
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
        cls,
        Li: Array,
        Ui: Array,
        trim: _BandTrim | None = None,
        shared: bool = False,
    ) -> PerModeBandedOperator:
        r"""Store mode-inner factors in this backend's form.

        *Li* / *Ui* are ``(N, p, Nkz, Nkx)`` / ``(N, p+1, Nkz, Nkx)``
        at the true mode plane with a plain ``U`` diagonal, as
        :func:`_banded_factor_mode_inner` returns them.  They are cut to
        *trim*, if one is given, which is all that the CPU sweep takes.
        *shared* (kernel path) keeps the spanwise rows ``k >= 0`` alone;
        the caller sets the operator's ``mirror``.

        **The layout is shared by both backends; two transforms on top
        of it are done here**, two rows of the class docstring's table.
        Only when the run will reach the kernel (:func:`_kernel`)
        does this additionally reciprocate the ``U`` diagonal, so that
        the backward sweep multiplies instead of dividing (a division
        costs a GPU far more), and **pre-pad the mode plane up to whole
        tiles** with zeros (:func:`_tiled_solve` says why).  A CPU run
        needs neither (Design notes: "Per-backend storage").

        Padding here trades memory for memory (and time): the persistent
        factors grow by the tile-roundup fraction (typically one ``k_z``
        row -- ``Nkz = nz - 1`` is odd, so the plane virtually never
        tiles evenly -- and up to a tile's width less one ``k_x``
        columns), but no per-solve ``jnp.pad`` of the factors is needed,
        which would re-copy them into a transient duplicate on every
        solve of every step.  Paying once here shrinks both the step's
        memory traffic and its transient peak.

        The padding is **per device shard**, in a ``shard_map`` region
        like the FFT pipeline (:func:`_kernel_storage`): the whole-tile
        requirement applies to each device's *local* mode plane -- the
        plane its kernel grid covers -- so each local block is padded to
        whole tiles entirely locally (no communication, no Explicit-mesh
        sharding rules involved).  Local plane sizes are uniform across
        devices (``sharding.nz_spec`` / ``nx_spec`` are
        divisibility-padded to the mesh), so the stored global plane is
        well-formed: ``np0 * nkz_loc_pad x np1 * nkx_loc_pad`` -- the
        **sum of local roundups**, not the global roundup.  On one device
        local = global and this reduces to the plain whole-tile pad.  Any
        nonzero round-up is reported once at startup (main process),
        since the padded modes cost solve work and memory.

        That ``shard_map`` is also load-bearing as a **compilation
        barrier** between the no-pivot factorization and the
        reciprocate-and-pad (Design notes: "The compilation barrier"):
        keep any future **kernel-storage** layout work inside it.
        """
        factors = (Li, Ui) if trim is None else _trim_factors(Li, Ui, trim)
        if not _kernel():
            return cls(*factors)

        # Report the whole-tile round-up once per distinct geometry
        # (host-side; the pad itself happens per shard and per solve
        # for the RHS, both inside traced regions).
        tile = _kernel_tile(shared)
        plane = Li.shape[2] // sharding.np0, Li.shape[3] // sharding.np1
        full = tuple(n + -n % m for n, m in zip(plane, tile, strict=True))
        if full != plane and (*plane, *tile) not in _tile_pad_reported:
            _tile_pad_reported.add((*plane, *tile))
            sharding.print(
                f"Banded kernel: local ({plane[0]} x {plane[1]}) modes "
                f"padded to ({full[0]} x {full[1]}) for whole "
                f"({tile[0]} x {tile[1]}) tiles."
            )
        return cls(*_kernel_storage(factors, tile, shared))

    def solve(self, rhs: Array, component_axis: int = 0) -> Array:
        r"""Batched banded solve across ``(kz, kx)`` modes.

        ``rhs`` is **mode-inner** -- ``(N, Nkz, Nkx)`` or
        ``(C, N, Nkz, Nkx)`` for a leading batch axis ``C`` -- the
        velocity field's native spectral layout
        (``sharding.spec_scalar_shard`` / ``spec_vector_shard``); the
        result has the same shape and dtype.  This is the layout the
        factors are stored in, so neither sweep transposes a field.

        A stacked operator pairs its families with the RHS components; a
        single operator solves every component of a batched RHS.  Both
        sweeps take the component axis where it is: the CPU's walks a row
        of every component at once, and the kernel's grid has an axis for
        them (:func:`_sweep`).

        The whole solve is one ``shard_map`` region (mirroring the FFT
        pipeline): the per-mode systems are independent, so each device
        runs the kernel (GPU) or sweep (CPU) on its **local** mode-plane
        block with zero communication.  The component dispatch
        and all tile pad/crop bookkeeping happen *inside* the body on
        local arrays, where no Explicit-mesh sharding rules apply --
        this is what makes the per-shard factor pre-padding and the
        true-plane crop legal on sharded mode axes, and what carries the
        kernel across several GPUs.

        *component_axis* is the position of that batched RHS axis:
        ``0`` (default, ``(C, N, ...)``) or ``1`` (``(N, C, ...)``,
        the y-leading layout the IMM's Hk construction uses so the
        matvecs stay transpose-free -- see ``apply_y_matrix``).
        """
        ends = (self.L_end, self.U_end)

        def _local(
            L_l: Array,
            U_l: Array,
            ends_l: tuple[Array | None, Array | None],
            rhs_l: Array,
        ) -> Array:
            if _kernel():
                factors = (L_l, U_l)
                if ends_l[0] is not None:
                    factors += ends_l
                return _banded_mode_solve(
                    factors, rhs_l, component_axis, self.mirror
                )
            axis = 1 if rhs_l.ndim == 4 and component_axis == 0 else 0
            return _banded_solve_mode_inner(
                L_l, U_l, rhs_l, *ends_l, axis=axis
            )

        # kz/kx are the two trailing axes of every operand rank and of
        # the result, for either component_axis.
        fac_spec = P(*(None,) * (self.L.ndim - 2), sharding.a0, sharding.a1)
        rhs_spec = P(*(None,) * (rhs.ndim - 2), sharding.a0, sharding.a1)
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
        )(self.L, self.U, ends, rhs)


@partial(jax.jit, static_argnums=(1, 2))
def _kernel_storage(
    factors: tuple[Array, ...], tile: tuple[int, int], shared: bool
) -> tuple[Array, ...]:
    """The kernel path's storage transforms, as one program.

    *factors* are one operator's, ``(L, U)`` or trimmed.  Reciprocate the
    ``U`` diagonal slot, then pad each device's local mode plane to whole
    tiles, or cut it to the spanwise rows ``k >= 0`` if *shared* and pad
    it along `$k_x$` alone, inside the ``shard_map`` that
    :meth:`PerModeBandedOperator.from_mode_inner_factors`
    explains (the barrier and the per-shard pad).  Jitted so a setup
    build compiles it once instead of operation by operation, as an
    eager ``shard_map`` would on every call; inside the jitted ``set_dt``
    rebuild it inlines, keeping that barrier where it was.
    """
    factors = tuple(
        f if i % 2 == 0 else f.at[:, 0].set(1.0 / f[:, 0])
        for i, f in enumerate(factors)
    )

    def _pad_local(*blocks: Array) -> tuple[Array, ...]:
        nkz, nkx = blocks[0].shape[2:]
        if shared:
            blocks = tuple(b[:, :, : (nkz + 1) // 2] for b in blocks)
        more = 0 if shared else -nkz % tile[0]
        pad = [(0, 0), (0, 0), (0, more), (0, -nkx % tile[1])]
        return tuple(jnp.pad(block, pad) for block in blocks)

    specs = (P(None, None, sharding.a0, sharding.a1),) * len(factors)
    return shard_map(
        _pad_local, mesh=sharding.mesh, in_specs=specs, out_specs=specs
    )(*factors)


def _released[T](items: list[T]) -> Iterator[T]:
    """Hand out the *items* in order, emptying their list on the way.

    A loop over arrays that nothing else holds frees each one when it
    moves on to the next, so that a setup step need not hold its whole
    input beside its whole output.
    """
    while items:
        yield items.pop(0)


def _stack_banded_operators(
    ops: Iterable[PerModeBandedOperator],
) -> PerModeBandedOperator:
    """Stack banded operators along the family axis.

    One band family per operator, on :func:`_family_axis`: leading on
    the kernel path, right after the wall-normal axis on CPU.  The
    factors are stacked array by array, each part freed before the next
    array, where the caller holds no reference (:func:`_released`).
    """
    axis = _family_axis()
    flat = [jax.tree.flatten(op) for op in ops]
    tree = flat[0][1]
    parts = list(zip(*(leaves for leaves, _ in flat), strict=True))
    del flat
    return jax.tree.unflatten(
        tree, [_stack_arrays(part, axis) for part in _released(parts)]
    )


@partial(jax.jit, static_argnums=1)
def _stack_arrays(parts: tuple[Array, ...], axis: int) -> Array:
    """``jnp.stack``, by a name that ``memory_budget.py`` can follow."""
    return jnp.stack(parts, axis=axis)


def _pack_banded_factors(
    factors: Iterable[tuple[Array, Array]],
    trim: _BandTrim | None,
    mirror: _Mirror | None = None,
) -> PerModeBandedOperator:
    """Assemble factored band pairs into one banded operator.

    *factors* are mode-inner pairs, as :func:`_banded_factor_mode_inner`
    returns them, stored whole where *trim* is ``None`` and cut to it
    otherwise, and with a *mirror* at the spanwise rows ``k >= 0``
    alone.  One pair becomes a plain operator; several are stacked
    along the family axis (:func:`_stack_banded_operators`).  Shared tail
    of the checked :func:`_build_banded_operator` and the unchecked
    :func:`_factor_banded_operator`.
    """
    ops = [
        PerModeBandedOperator.from_mode_inner_factors(
            L, U, trim, mirror is not None
        )
        for (L, U) in factors
    ]
    op = ops[0] if len(ops) == 1 else _stack_banded_operators(_released(ops))
    return replace(op, mirror=mirror)


def _factor_banded_operator(
    a_bands: Iterable[Array], like: PerModeBandedOperator
) -> PerModeBandedOperator:
    r"""Factor one operator group for the banded backend, unchecked.

    The jittable counterpart of :func:`_build_banded_operator`: the
    same no-pivot banded LU (:func:`_banded_factor_mode_inner`) and
    operator assembly, with **no** setup-time residual/growth
    verification (no host syncs, no raise) -- so it can run inside
    ``jit``, e.g. the adaptive-``dt`` operator rebuild (the flow
    builders' ``set_dt``).  *like* is the checked operator it replaces,
    whose storage, trim and mirror included, it takes: only shapes and
    static fields are read.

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
        # The wall-normal axis: past the families, where those lead.
        rows = like.L_end.ndim - 4 if _family_axis() == 0 else 0
        trim = _BandTrim(
            lower=like.L.shape[-3],
            lower_rows=like.L_end.shape[rows],
            upper=like.U.shape[-3] - 1,
            upper_rows=like.U_end.shape[rows],
        )
    return _pack_banded_factors(
        [_banded_factor_mode_inner(A) for A in a_bands], trim, like.mirror
    )


@jax.jit
def _factor_checked(a_band: Array) -> tuple[Array, ...]:
    r"""Factor one band and measure it, mode by mode.

    The device half of :func:`_build_banded_operator`, compiled once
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
    host reducing the planes (:func:`_build_banded_operator`), and both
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
    :func:`_build_banded_operator` judges.  The matvec runs row by row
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
# :func:`_build_banded_operator`.  It discriminates genuine no-pivot LU
# instability (element growth, explosive when it occurs) from mere
# ill-conditioning of the operator itself (solve residual above
# tolerance with `$O(1)$` growth, e.g. the near-singular Poisson `$L_k$`
# at the smallest nonzero `$k^2$` of a huge box), where pivoting would
# change nothing fundamental.  Growth passes ``1e3`` only next to a
# vanishing pivot, which CGL grids and the pipe do not have (Design
# notes: "Element growth of the no-pivot factors").
_NO_PIVOT_GROWTH_TOL: float = 1e3


def _build_banded_operator(
    a_bands: Iterable[Array],
    label: str,
) -> PerModeBandedOperator:
    r"""Factor one operator group for the banded backend, with checks.

    For one operator group (``a_bands`` yields one banded operator, or
    several that are stacked into one homogeneous operator): factor
    each with the no-pivot banded LU, then verify the group once at
    setup:

    - LU element growth ``max|U| / max|A|`` of any one mode above
      :data:`_NO_PIVOT_GROWTH_TOL`, or any non-finite factor or
      residual, means the no-pivot factorization itself is unstable:
      hard ``RuntimeError``, whose message names the remedies.
    - A solve residual above ``params.solver.stability_tol``
      with benign growth indicates an ill-conditioned operator, not an
      unstable factorization; pivoting would not help, so the build
      proceeds after printing a notice.

    A ``[banded] {label}: ...`` line with the measured residual and
    growth is printed at setup for the group either way.

    The factorization and its per-mode measures are one compiled
    program per band (:func:`_factor_checked`), their cross-device
    maxima two small ones; only the two scalars cross to the host.

    **Memory.**  A band is as large as its whole factors, and larger than
    the trimmed ones that a run may keep.  Bands from a generator are
    built one at a time, each freed once factored, and the whole factors
    are freed as the stored ones are made
    (``lab/scripts/performance/memory_budget.py`` compares the setup's
    peak with the step's).

    Parameters
    ----------
    a_bands:
        Banded operators ``(Nkz, Nkx, N, 2p+1)`` forming the group.
    label:
        Operator-group name for the diagnostic (e.g. ``"Hk"``).
    """
    checked = []
    for a_band in a_bands:
        checked.append(_factor_checked(a_band))
        del a_band  # before the loop asks for the next one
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
            f"[banded] {label}: no-pivot banded LU is unstable "
            f"(element growth {growth:.1e}, residual {resid:.2e}). "
            "A pivot vanishes near one of this operator's modes, which "
            "happens on tanh and custom grids: use geo.grid_type 'cgl', "
            "another number of wall-normal points, a lower res.fd_order "
            "(6 suffices unless this is a pressure operator, Lp, or Lk "
            "with res.consistent_imm off), or solver.backend 'dense', "
            "which factors with pivoting."
        )
    tol = params.solver.stability_tol
    if resid > tol:
        sharding.print(
            f"[banded] {label}: residual {resid:.2e} > tol {tol:.0e}, "
            f"growth {growth:.1e} benign -> ill-conditioned operator, "
            "not LU instability; proceeding (raise "
            "solver.stability_tol to silence)"
        )
    else:
        sharding.print(
            f"[banded] {label}: no-pivot banded LU "
            f"(residual {resid:.2e}, growth {growth:.1e})"
        )
    factors = [(L, U) for L, U, *_ in checked]
    del checked
    trim = None
    if not _kernel() or _TRIM_KERNEL_FACTORS:
        # One trim for the group: the widest reach of any member's rows.
        reach = np.max([_row_reach(L, U) for L, U in factors], axis=0)
        trim = _least_trim(*reach, factors[0][0].shape[1])
    mirror = None
    if _kernel() and _SHARE_KERNEL_FACTORS:
        mirror = _find_mirror(factors)
        said = "stored for k >= 0 alone" if mirror else "not shared"
        sharding.print(f"[banded] {label}: factors {said}")
    return _pack_banded_factors(_released(factors), trim, mirror)
