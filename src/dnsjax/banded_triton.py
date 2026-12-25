r"""The per-mode banded sweeps as Triton kernels (NVIDIA and AMD GPUs).

:func:`sweep` solves `$LUx = b$`, or `$(LU)^T x = b$`, for every Fourier
mode of a device's mode plane, from the no-pivot factors that
:class:`dnsjax.solvers.PerModeBandedOperator` stores.  The kernels
are written in Triton and called through ``jax-triton``, which compiles
them while JAX lowers the program.  Triton has no macOS build and is
installed with the GPU extras only, so :mod:`dnsjax.solvers` imports this
module when a run reaches the kernel, never before.

**Programs and tiles.**  A kernel's grid is (family, `$k_z$` tile,
`$k_x$` tile): a program takes one right-hand side through one tile of
modes, and runs the sequential sweep along the wall-normal axis for all
of the tile's modes and for the real and the imaginary column at once.
The mode axes are the innermost of every array, so the entries a program
loads for one row and one diagonal are contiguous along `$k_x$`.  The
mode plane must hold whole tiles: the kernels mask no load
(``dnsjax.solvers._tiled_solve`` pads, and says why).

**Rows and registers.**  Each sweep is two loops over the rows.  The
last `$p$` rows of the solution, `$p$` the half-bandwidth, stay in
registers as a window; the first loop writes its result to the output
array, and the second reads it back from there and overwrites it.
Triton gives a kernel no scratch memory to keep it in.  A
``debug_barrier`` between the loops makes every store of the first
visible to the second, should Triton ever map a row's elements to other
threads in one loop than in the other.

**Offsets are 64-bit.**  ``jax-triton`` passes a Python integer as an
``i32`` when it fits, and a row's offset in a large array does not, so
the kernels widen the size of the mode plane, a factor of every such
offset, before they use it.

**CUDA 13 for an H100.**  Triton writes its program for the newest
assembler it ships for a card, and the ``ptxas`` of the JAX installation
has to read it.  For Hopper cards (H100, H200) Triton 3.9.0 writes PTX
9.4, which takes CUDA 13.4 or newer: the ``cuda13`` extra brings that,
``cuda12`` does not, and with ``cuda13-local`` it is the machine's own.
For an A100 it writes PTX 8.8, which CUDA 12.9 reads.

**Trimmed factors.**  Factors stored whole hold every row at the full
half-bandwidth.  Trimmed (``dnsjax.solvers._trim_factors``), the rows of
the interior keep only their own reach, ``q_l`` entries of `$L$` and
``q_u`` of `$U$`, and the ``n_l`` last rows of `$L$` and ``n_u`` first of
`$U$` have arrays of their own.  Each loop over the rows is then two,
one per array; with whole factors ``n_l = n_u = 0`` and the second is
not compiled.

**Shared factors.**  With *partners* the factors hold the spanwise rows
``k >= 0`` alone (``dnsjax.solvers._Mirror``).  The two spanwise rows of a
program are then row ``k`` of the plane and its mirror image, row
``nkz - 1 - k``, which may belong to another component; each factor entry is
loaded once and serves both (:func:`_offsets`).  The plane ends in one row
of padding, the image of ``k = 0``: two lanes on one element would be a
race, since the second sweep overwrites what it reads.

Design notes
------------
Measurements and rejected alternatives: ``docs/design/solvers.md``.
"""

from __future__ import annotations

import jax
import jax_triton as jt
import triton
import triton.language as tl
from jax import Array

#: Warps per program (32 threads each).
NUM_WARPS: int = 4

#: What Triton compiles with.  A fused multiply-add rounds once.
BACKEND_OPTIONS: dict = {"enable_fp_fusion": True}

#: The CUDA compute capability to compile for, such as ``90``.  ``None``,
#: the value every run uses, asks the live device.  A machine without a
#: GPU sets it to lower a program for one.
COMPUTE_CAPABILITY: int | None = None


@triton.jit
def _offsets(
    c,
    plane,
    nkz,
    nkx,
    span,
    k: tl.constexpr,
    partners: tl.constexpr,
    families: tl.constexpr,
    tile_kz: tl.constexpr,
    tile_kx: tl.constexpr,
):
    # Where a program's modes lie: in a row of the stored factors, and in a
    # row of b, with its k columns, for right-hand side c.  Two right-hand
    # sides are *span* elements apart.
    kx = tl.program_id(2) * tile_kx + tl.arange(0, tile_kx)
    column = tl.arange(0, k)[:, None, None] * plane
    if families > 0:
        # Row kz and its image, counted from the plane's end.  The image of
        # family f is the f-th group of three bits of *partners*.
        kz = tl.program_id(1)
        f = c % families
        image = ((partners >> (3 * f)) & 7) - f
        side = tl.arange(0, 2)
        rows = kz + side * (nkz - 1 - 2 * kz)
        factors = kz * nkx + kx[None, :]
        mode = rows[:, None] * nkx + kx[None, :]
        column = column + (c + side * image)[None, :, None] * span
    else:
        rows = tl.program_id(1) * tile_kz + tl.arange(0, tile_kz)
        factors = rows[:, None] * nkx + kx[None, :]
        mode = factors
        column = column + c * span
    return factors, column + mode[None]


@triton.jit
def forward(
    L,
    U,
    L_end,
    U_end,
    b,
    out,
    N,
    plane,
    stored,
    nkz,
    nkx,
    C: tl.constexpr,
    F: tl.constexpr,
    axis: tl.constexpr,
    k: tl.constexpr,
    p: tl.constexpr,
    q_l: tl.constexpr,
    q_u: tl.constexpr,
    n_l: tl.constexpr,
    n_u: tl.constexpr,
    partners: tl.constexpr,
    families: tl.constexpr,
    tile_kz: tl.constexpr,
    tile_kx: tl.constexpr,
):
    # Solves L y = b, then U out = y.
    plane = tl.cast(plane, tl.int64)
    stored = tl.cast(stored, tl.int64)
    c = tl.program_id(0)
    span = k * plane * (1 if axis else N)
    mode, column = _offsets(
        c, plane, nkz, nkx, span, k, partners, families, tile_kz, tile_kx
    )
    f = c % F
    L = L + f * ((N - n_l) * q_l * stored) + mode
    U = U + f * ((N - n_u) * (q_u + 1) * stored) + mode
    L_end = L_end + f * (n_l * p * stored) + mode
    U_end = U_end + f * (n_u * (p + 1) * stored) + mode
    row = k * plane * (C if axis else 1)
    b = b + column
    out = out + column
    zero = tl.zeros([k, tile_kz, tile_kx], dtype=b.dtype.element_ty)

    # Unit lower factor, ascending: w[d] is y at row i - p + d.
    w = (zero,) * p
    for i in range(N - n_l):
        y = tl.load(b + i * row)
        for d in tl.static_range(q_l):
            entry = tl.load(L + (i * q_l + d) * stored)
            y = y - entry[None] * w[p - q_l + d]
        tl.store(out + i * row, y)
        w = w[1:] + (y,)
    if n_l > 0:
        for i in range(n_l):
            at = (N - n_l + i) * row
            y = tl.load(b + at)
            for d in tl.static_range(p):
                entry = tl.load(L_end + (i * p + d) * stored)
                y = y - entry[None] * w[d]
            tl.store(out + at, y)
            w = w[1:] + (y,)

    tl.debug_barrier()

    # Upper factor, descending: w[d] is the solution at row i + 1 + d.
    # The diagonal is stored as its reciprocal.
    w = (zero,) * p
    for i in range(N - n_u - 1, -1, -1):
        at = (n_u + i) * row
        y = tl.load(out + at)
        for d in tl.static_range(q_u):
            entry = tl.load(U + (i * (q_u + 1) + d + 1) * stored)
            y = y - entry[None] * w[d]
        y = y * tl.load(U + i * (q_u + 1) * stored)[None]
        tl.store(out + at, y)
        w = (y,) + w[:-1]
    if n_u > 0:
        for i in range(n_u - 1, -1, -1):
            y = tl.load(out + i * row)
            for d in tl.static_range(p):
                entry = tl.load(U_end + (i * (p + 1) + d + 1) * stored)
                y = y - entry[None] * w[d]
            y = y * tl.load(U_end + i * (p + 1) * stored)[None]
            tl.store(out + i * row, y)
            w = (y,) + w[:-1]


@triton.jit
def transposed(
    L,
    U,
    L_end,
    U_end,
    b,
    out,
    N,
    plane,
    stored,
    nkz,
    nkx,
    C: tl.constexpr,
    F: tl.constexpr,
    axis: tl.constexpr,
    k: tl.constexpr,
    p: tl.constexpr,
    q_l: tl.constexpr,
    q_u: tl.constexpr,
    n_l: tl.constexpr,
    n_u: tl.constexpr,
    partners: tl.constexpr,
    families: tl.constexpr,
    tile_kz: tl.constexpr,
    tile_kx: tl.constexpr,
):
    # Solves U^T z = b, then L^T out = z (the derivation: ``sweep``).
    plane = tl.cast(plane, tl.int64)
    stored = tl.cast(stored, tl.int64)
    c = tl.program_id(0)
    span = k * plane * (1 if axis else N)
    mode, column = _offsets(
        c, plane, nkz, nkx, span, k, partners, families, tile_kz, tile_kx
    )
    f = c % F
    L = L + f * ((N - n_l) * q_l * stored) + mode
    U = U + f * ((N - n_u) * (q_u + 1) * stored) + mode
    L_end = L_end + f * (n_l * p * stored) + mode
    U_end = U_end + f * (n_u * (p + 1) * stored) + mode
    row = k * plane * (C if axis else 1)
    b = b + column
    out = out + column
    zero = tl.zeros([k, tile_kz, tile_kx], dtype=b.dtype.element_ty)

    # Transposed upper factor, ascending: w[t] is what the rows solved so
    # far add to row i + t.
    w = (zero,) * p
    if n_u > 0:
        for i in range(n_u):
            z = tl.load(b + i * row) + w[0]
            z = z * tl.load(U_end + i * (p + 1) * stored)[None]
            tl.store(out + i * row, z)
            new = ()
            for t in tl.static_range(p):
                add = w[t + 1] if t + 1 < p else zero
                entry = tl.load(U_end + (i * (p + 1) + t + 1) * stored)
                new = new + (add - entry[None] * z,)
            w = new
    for i in range(N - n_u):
        at = (n_u + i) * row
        z = tl.load(b + at) + w[0]
        z = z * tl.load(U + i * (q_u + 1) * stored)[None]
        tl.store(out + at, z)
        new = ()
        for t in tl.static_range(p):
            add = w[t + 1] if t + 1 < p else zero
            if t < q_u:
                entry = tl.load(U + (i * (q_u + 1) + t + 1) * stored)
                add = add - entry[None] * z
            new = new + (add,)
        w = new

    tl.debug_barrier()

    # Transposed unit lower factor, descending: w[t] is what the rows
    # solved so far add to row i - t.
    w = (zero,) * p
    if n_l > 0:
        for i in range(n_l - 1, -1, -1):
            at = (N - n_l + i) * row
            z = tl.load(out + at) + w[0]
            tl.store(out + at, z)
            new = ()
            for t in tl.static_range(p):
                add = w[t + 1] if t + 1 < p else zero
                entry = tl.load(L_end + (i * p + p - 1 - t) * stored)
                new = new + (add - entry[None] * z,)
            w = new
    for i in range(N - n_l - 1, -1, -1):
        z = tl.load(out + i * row) + w[0]
        tl.store(out + i * row, z)
        new = ()
        for t in tl.static_range(p):
            add = w[t + 1] if t + 1 < p else zero
            if t < q_l:
                entry = tl.load(L + (i * q_l + q_l - 1 - t) * stored)
                add = add - entry[None] * z
            new = new + (add,)
        w = new


def sweep(
    factors: tuple[Array, ...],
    b: Array,
    axis: int,
    tile: tuple[int, int],
    transpose: bool,
    partners: tuple[int, ...] | None = None,
) -> Array:
    r"""Solve `$LUx = b$` for every mode, or `$(LU)^T x = b$`.

    The arrays are one device's blocks.  The call is not differentiable
    and takes no ``vmap``: ``dnsjax.solvers._kernel_solve`` adds both.

    **The transposed sweep scatters.**  `$A = LU$` without pivoting, so
    `$A^T = U^T L^T$` needs the stored factors alone: forward through
    `$U^T$`, whose diagonal is the stored reciprocal, then backward
    through `$L^T$`, whose diagonal is one.  Written as a sum over the
    rows solved before, it would read the band off *other* rows,
    `$(U^T)_{i, i-d} = U_{i-d, i}$`, with an index to clamp and a mask at
    the ends.  Instead each loop carries, for the `$p$` rows ahead, what
    the rows solved so far add to them, and reads the band at its own
    row only.  With `$R_i = 1/U_{ii}$`, ascending,

    .. math::

        z_i = R_i\,(b_i + w_0), \quad
        w'_t = w_{t+1} - U_{i, i+1+t}\,z_i, \quad w_p = 0,

    and descending,

    .. math::

        x_i = z_i + w_0, \quad
        w'_t = w_{t+1} - L_{i, i-1-t}\,x_i, \quad w_p = 0.

    Parameters
    ----------
    factors:
        ``(L, U)``, whole, or ``(L, U, L_end, U_end)``, trimmed; the
        layouts of :class:`dnsjax.solvers.PerModeBandedOperator` on
        the kernel path, with a leading axis of ``F`` operators.  The
        ``U`` diagonal is reciprocated.
    b:
        Real right-hand sides, ``(C, N, k, Nkz, Nkx)``, or
        ``(N, C, k, Nkz, Nkx)`` with *axis* 1.  Right-hand side ``c`` goes
        with operator ``c % F``.
    axis:
        The axis of *b* that ``C`` is.
    tile:
        Modes per program along `$k_z$` and `$k_x$`, powers of two that
        divide the plane.
    transpose:
        Solve with `$(LU)^T$`.
    partners:
        Set, the factors hold the first ``Nkz / 2`` spanwise rows, and row
        ``k`` of family ``partners[f]`` serves row ``Nkz - 1 - k`` of
        family ``f``, the operators being groups of ``len(partners)``, at
        most 8.  *tile* then takes two spanwise rows, one and its image.

    Returns
    -------
    :
        The solutions, in the layout of *b*.
    """
    L, U, *ends = factors
    N, C = b.shape[1 - axis], b.shape[axis]
    k, nkz, nkx = b.shape[2:]
    L_end, U_end = ends or (L, U)
    rows = L.shape[3]
    return jt.triton_call(
        L,
        U,
        L_end,
        U_end,
        b,
        kernel=transposed if transpose else forward,
        name="banded_transposed" if transpose else "banded_forward",
        out_type=jax.ShapeDtypeStruct(b.shape, b.dtype),
        grid=(C, rows if partners else nkz // tile[0], nkx // tile[1]),
        num_warps=NUM_WARPS,
        # Pipelining stages act on loads that feed a matrix product, and
        # there is none here (Design notes: "No pipelined loads").
        num_stages=1,
        compute_capability=COMPUTE_CAPABILITY,
        backend_options=BACKEND_OPTIONS,
        N=N,
        plane=nkz * nkx,
        stored=rows * nkx,
        nkz=nkz,
        nkx=nkx,
        C=C,
        F=L.shape[0],
        axis=axis,
        k=k,
        p=L_end.shape[2],
        q_l=L.shape[2],
        q_u=U.shape[2] - 1,
        n_l=L_end.shape[1] if ends else 0,
        n_u=U_end.shape[1] if ends else 0,
        partners=sum(g << (3 * f) for f, g in enumerate(partners or ())),
        families=len(partners or ()),
        tile_kz=tile[0],
        tile_kx=tile[1],
    )
