r"""The banded sweeps in Pallas over Triton: the reference of ``kernel_ab``.

The same arithmetic as :mod:`dnsjax.banded_triton`, written in Pallas, which
compiles through Triton up to JAX 0.12.1; with a later JAX the first call
fails on the import.  Only :mod:`kernel_ab` uses it, as the reference that
the solver's kernels are timed against.

:func:`sweep` has the solver's interface
(:func:`dnsjax.banded_triton.sweep`).  The kernel's grid is the mode tiles
alone, and ``jax.vmap`` maps it over the components.  Mapping the kernel alone
leaves the component axis where the solver has it; mapping the split into real
columns with it would move that axis to the front and back in every solve.
"""

from __future__ import annotations

import jax
from jax import Array, lax
from jax import numpy as jnp

#: Run the kernels in Pallas' interpret mode, on a CPU.
INTERPRET: bool = False


def _call(
    L: Array, U: Array, b: Array, tile: tuple[int, int], transpose: bool
) -> Array:
    """One operator, ``(N, k, Nkz, Nkx)`` right-hand sides."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    N, p = L.shape[:2]
    k, nkz, nkx = b.shape[1:]
    m0, m1 = tile

    def kernel(l_ref, u_ref, b_ref, x_ref):
        zeros = (jnp.zeros((k, m0, m1), b.dtype),) * p

        def down(i, w):
            y = b_ref[i]
            for d in range(p):
                y = y - l_ref[i, d][None] * w[d]
            x_ref[i] = y
            return w[1:] + (y,)

        def up(t, w):
            i = N - 1 - t
            x = x_ref[i]
            for d in range(p):
                x = x - u_ref[i, d + 1][None] * w[d]
            x = x * u_ref[i, 0][None]
            x_ref[i] = x
            return (x,) + w[:-1]

        def down_t(i, w):
            z = (b_ref[i] + w[0]) * u_ref[i, 0][None]
            x_ref[i] = z
            return tuple(
                w[t + 1] - u_ref[i, t + 1][None] * z for t in range(p - 1)
            ) + (-u_ref[i, p][None] * z,)

        def up_t(t_, w):
            i = N - 1 - t_
            x = x_ref[i] + w[0]
            x_ref[i] = x
            return tuple(
                w[t + 1] - l_ref[i, p - 1 - t][None] * x for t in range(p - 1)
            ) + (-l_ref[i, 0][None] * x,)

        lax.fori_loop(0, N, down_t if transpose else down, zeros)
        if not INTERPRET:
            pltriton.debug_barrier()
        lax.fori_loop(0, N, up_t if transpose else up, zeros)

    def spec(rows: int) -> pl.BlockSpec:
        return pl.BlockSpec((N, rows, m0, m1), lambda i, j: (0, 0, i, j))

    return pl.pallas_call(
        kernel,
        grid=(nkz // m0, nkx // m1),
        in_specs=[spec(p), spec(p + 1), spec(k)],
        out_specs=spec(k),
        out_shape=jax.ShapeDtypeStruct(b.shape, b.dtype),
        compiler_params=pltriton.CompilerParams(),
        interpret=INTERPRET,
    )(L, U, b)


def sweep(
    factors: tuple[Array, ...],
    b: Array,
    axis: int,
    tile: tuple[int, int],
    transpose: bool,
) -> Array:
    """As :func:`dnsjax.banded_triton.sweep`, for whole factors only."""
    L, U = factors
    own = L.shape[0] > 1
    if not own:
        L, U = L[0], U[0]
    return jax.vmap(
        lambda L, U, b: _call(L, U, b, tile, transpose),
        in_axes=(0 if own else None, 0 if own else None, axis),
        out_axes=axis,
    )(L, U, b)
