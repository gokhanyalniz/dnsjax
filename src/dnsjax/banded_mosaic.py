r"""The per-mode banded sweeps as Mosaic kernels (NVIDIA GPUs).

:func:`sweep` has the contract of :func:`dnsjax.banded_triton.sweep`, whose
docstring derives the transposed sweep, and the kernels run the same
arithmetic over the same grid, with the same window of `$p$` rows in
registers.  They are written in Pallas and compiled by Mosaic, both part
of JAX, whose documentation calls the interface experimental.  Mosaic
targets NVIDIA cards from Ampere on, so it has no AMD path.

**Warps and layouts.**  A Mosaic warp has 32 lanes and a warpgroup four
warps, and the kernels give every lane one mode: a tile holds a multiple
of 128 modes.  A lane loads the real and the imaginary column of its
mode, so each factor entry is read once for both.

**Barriers.**  The barriers that Mosaic puts between memory accesses, four
per wall-normal row, are switched off (:data:`AUTO_BARRIERS`).  JAX asks of
a kernel without them that no thread both reads and writes a region of
memory, since a layout may give an element to one lane on the way out and
to another on the way back.  The second sweep here does read the rows that
the first one wrote, but every load and store of a row has the one strided
layout, whose map from lanes to elements is the same in both directions.
So a lane reads back only what it wrote itself, which a GPU keeps in
order without a barrier.

Trimmed factors are not implemented here.
"""

from __future__ import annotations

import jax
from jax import Array, lax
from jax import numpy as jnp
from jax import pallas as pl
from jax.pallas import mosaic_gpu as pg

#: Whether Mosaic inserts its barriers (module docstring).
AUTO_BARRIERS: bool = False


def sweep(
    factors: tuple[Array, ...],
    b: Array,
    axis: int,
    tile: tuple[int, int],
    transpose: bool,
) -> Array:
    """As :func:`dnsjax.banded_triton.sweep`, for whole factors only.

    *tile* holds a multiple of 128 modes.
    """
    if len(factors) != 2:
        raise NotImplementedError("the Mosaic kernel takes whole factors only")
    L, U = factors
    F, N, p = L.shape[:3]
    C = b.shape[axis]
    k, nkz, nkx = b.shape[2:]
    m0, m1 = tile
    one = pg.Layout.WG_STRIDED((m0, m1), vec_size=1)
    columns = pg.Layout.WG_STRIDED((k, m0, m1), vec_size=1)

    def body(l_ref, u_ref, b_ref, x_ref):
        c, kz, kx = (lax.axis_index(name) for name in ("c", "kz", "kx"))
        f = c if F == C else c % F
        zeros = (jnp.zeros((k, m0, m1), b.dtype),) * p
        modes = pl.ds(kz * m0, m0), pl.ds(kx * m1, m1)

        def entry(ref, i, d):
            at = ref.at[(f, i, d, *modes)]
            return pg.load(at, layout=one, optimized=False)[None]

        def row(ref, i):
            at = (i, c) if axis else (c, i)
            return ref.at[(*at, slice(None), *modes)]

        def load(ref, i):
            return pg.load(row(ref, i), layout=columns, optimized=False)

        def store(i, value):
            pg.store(row(x_ref, i), value, optimized=False)

        # L y = b, w[d] being y at row i - p + d; then U x = y, w[d] being
        # x at row i + 1 + d.
        def down(i, w):
            y = load(b_ref, i)
            for d in range(p):
                y = y - entry(l_ref, i, d) * w[d]
            store(i, y)
            return (*w[1:], y)

        def up(t, w):
            i = N - 1 - t
            x = load(x_ref, i)
            for d in range(p):
                x = x - entry(u_ref, i, d + 1) * w[d]
            x = x * entry(u_ref, i, 0)
            store(i, x)
            return (x, *w[:-1])

        # U^T z = b, then L^T x = z, w[t] being what the rows solved so far
        # add to the row t further on.
        def down_t(i, w):
            z = (load(b_ref, i) + w[0]) * entry(u_ref, i, 0)
            store(i, z)
            w = (*w[1:], zeros[0])
            return tuple(w[t] - entry(u_ref, i, t + 1) * z for t in range(p))

        def up_t(t_, w):
            i = N - 1 - t_
            x = load(x_ref, i) + w[0]
            store(i, x)
            w = (*w[1:], zeros[0])
            return tuple(
                w[t] - entry(l_ref, i, p - 1 - t) * x for t in range(p)
            )

        lax.fori_loop(0, N, down_t if transpose else down, zeros)
        lax.fori_loop(0, N, up_t if transpose else up, zeros)

    return pg.kernel(
        body,
        out_type=jax.ShapeDtypeStruct(b.shape, b.dtype),
        grid=(C, nkz // m0, nkx // m1),
        grid_names=("c", "kz", "kx"),
        compiler_params=pg.CompilerParams(
            unsafe_no_auto_barriers=not AUTO_BARRIERS
        ),
    )(L, U, b)
