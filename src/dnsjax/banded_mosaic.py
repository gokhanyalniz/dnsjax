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

**Trimmed factors** are Triton's (:mod:`dnsjax.banded_triton`): each loop
over the rows is then two, one per array, and the window of `$p$` rows
passes from one to the next.  Whole factors take the one loop.  An array
without rows, such as the pipe's ``U_end``, is not passed to the kernel.

**Shared factors** are Triton's too.  A Mosaic load takes contiguous rows,
and row ``k`` is not next to its image, so a program loads and stores its two
spanwise rows one after the other, each filling the 128 lanes, and applies
every factor entry to both.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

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
    partners: tuple[int, ...] | None = None,
) -> Array:
    """As :func:`dnsjax.banded_triton.sweep`.

    *tile* holds a multiple of 128 modes, and with *partners* each of its
    two spanwise rows does.
    """
    L, U, *ends = factors
    F, p = L.shape[0], (ends or factors)[0].shape[2]
    q_l, q_u = L.shape[2], U.shape[2] - 1
    n_l, n_u = (end.shape[1] for end in ends) if ends else (0, 0)
    N, C = b.shape[1 - axis], b.shape[axis]
    k, nkz, nkx = b.shape[2:]
    m0, m1 = (1, tile[1]) if partners else tile
    one = pg.Layout.WG_STRIDED((m0, m1), vec_size=1)
    columns = pg.Layout.WG_STRIDED((k, m0, m1), vec_size=1)

    def body(l_ref, u_ref, *refs):
        *end_refs, b_ref, x_ref = refs
        l_end = end_refs.pop(0) if n_l else None
        u_end = end_refs.pop(0) if n_u else None
        c, kz, kx = (lax.axis_index(name) for name in ("c", "kz", "kx"))
        f = c if F == C else c % F
        modes = pl.ds(kz * m0, m0), pl.ds(kx * m1, m1)
        # The parts of b that this program solves: one tile of modes, or a
        # spanwise row and its image, counted from the plane's end.
        parts = [(c, modes)]
        if partners:
            family = c % len(partners)
            code = sum(g << (3 * f) for f, g in enumerate(partners))
            image = ((code >> (3 * family)) & 7) - family
            parts.append((c + image, (pl.ds(nkz - 1 - kz, 1), modes[1])))
        zeros = (([jnp.zeros((k, m0, m1), b.dtype)] * len(parts)),) * p

        def entry(ref, i, d):
            at = ref.at[(f, i, d, *modes)]
            return pg.load(at, layout=one, optimized=False)[None]

        def row(ref, i, part):
            c, modes = part
            at = (i, c) if axis else (c, i)
            return ref.at[(*at, slice(None), *modes)]

        def load(ref, i):
            return [
                pg.load(row(ref, i, part), layout=columns, optimized=False)
                for part in parts
            ]

        def store(i, values):
            for part, value in zip(parts, values, strict=True):
                pg.store(row(x_ref, i, part), value, optimized=False)

        # The arithmetic on a row, part by part.
        def less(x, a, y):
            return [xs - a * ys for xs, ys in zip(x, y, strict=True)]

        def plus(x, y):
            return [xs + ys for xs, ys in zip(x, y, strict=True)]

        def times(x, a):
            return [xs * a for xs in x]

        # Each factor by its arrays, ascending: the array, its rows' reach
        # off the diagonal, the row of b that its first one is, its rows.
        lower = ((l_ref, q_l, 0, N - n_l), (l_end, p, N - n_l, n_l))
        upper = ((u_end, p, 0, n_u), (u_ref, q_u, n_u, N - n_u))

        def loop(
            solve_row: Callable, parts: tuple[tuple, ...], descending: bool
        ) -> None:
            """Solve every row, the window *w* carried from row to row."""

            def step(part, t, w):
                ref, q, first, rows = part
                i = rows - 1 - t if descending else t
                at = first + i if first else i
                return solve_row(at, w, q, functools.partial(entry, ref, i))

            w = zeros
            for part in reversed(parts) if descending else parts:
                if part[-1]:
                    w = lax.fori_loop(
                        0, part[-1], functools.partial(step, part), w
                    )

        # L y = b, w[d] being y at row i - p + d; then U x = y, w[d] being
        # x at row i + 1 + d.
        def down(i, w, q, a):
            y = load(b_ref, i)
            for d in range(q):
                y = less(y, a(d), w[p - q + d])
            store(i, y)
            return (*w[1:], y)

        def up(i, w, q, a):
            x = load(x_ref, i)
            for d in range(q):
                x = less(x, a(d + 1), w[d])
            x = times(x, a(0))
            store(i, x)
            return (x, *w[:-1])

        # U^T z = b, then L^T x = z, w[t] being what the rows solved so far
        # add to the row t further on.
        def down_t(i, w, q, a):
            z = times(plus(load(b_ref, i), w[0]), a(0))
            store(i, z)
            w = (*w[1:], zeros[0])
            return tuple(
                less(w[t], a(t + 1), z) if t < q else w[t] for t in range(p)
            )

        def up_t(i, w, q, a):
            x = plus(load(x_ref, i), w[0])
            store(i, x)
            w = (*w[1:], zeros[0])
            return tuple(
                less(w[t], a(q - 1 - t), x) if t < q else w[t]
                for t in range(p)
            )

        if transpose:
            loop(down_t, upper, descending=False)
            loop(up_t, lower, descending=True)
        else:
            loop(down, lower, descending=False)
            loop(up, upper, descending=True)

    return pg.kernel(
        body,
        out_type=jax.ShapeDtypeStruct(b.shape, b.dtype),
        grid=(C, L.shape[3] // m0, nkx // m1),
        grid_names=("c", "kz", "kx"),
        compiler_params=pg.CompilerParams(
            unsafe_no_auto_barriers=not AUTO_BARRIERS
        ),
    )(L, U, *(end for end in ends if end.size), b)
