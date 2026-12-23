r"""Unit tests for the Cartesian geometry operators.

Tests cover:

1. Pallas band-vs-dense parity: the ``_build_{Lk,Hk,Lk_dir}_band_gpu``
   banded storage equals ``banded(dense)``, and the no-pivot banded
   solve equals the dense solve.
2. The wall-normal stencil (``solver.wall_normal_matvec``):
   ``fd.stencil_decomposition`` drops only zeros, at the interior
   widths; the stencil path of ``apply_y_matrix`` equals the dense
   GEMM in every layout; and a ``YMatrix`` refuses ``np.asarray``.

What a step does with these operators: ``test_dense_step.py``.

Run as a script via ``uv run python tests/test_cartesian.py``.
"""

from __future__ import annotations

import sys

# Select the JAX backend from --dist.platform (default cpu) and enable
# float64 before importing any dnsjax module that captures the platform
# (sharding does so at import).  ``--dist.platform cuda`` runs the Pallas
# band-vs-dense parity on a GPU.
from dnsjax.bootstrap import (
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import (
    params,
)

sys.stdout.reconfigure(line_buffering=True)

configure_jax_platform(platform_from_argv())

params.phys.system = "plane-couette"
params.res.nx = 4
params.res.ny = 16
params.res.nz = 4
params.res.fd_order = 4
params.res.double_precision = True

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import Array  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

from dnsjax.fd import (  # noqa: E402
    build_diff_matrices,
    matrix_half_bandwidth,
    stencil_decomposition,
    tanh_two_sided_grid,
)
from dnsjax.geometries.wall_bounded._base import (  # noqa: E402
    YMatrix,
    _stencil_apply,
    apply_y_matrix,
)
from dnsjax.geometries.wall_bounded._cartesian_primitive_imm import (  # noqa: E402
    _build_Lk_band_gpu,
    _build_Lk_dense_gpu,
)
from dnsjax.geometries.wall_bounded.cartesian import (  # noqa: E402
    _build_Hk_band_gpu,
    _build_Hk_dense_gpu,
    _build_Lk_dir_band_gpu,
    _build_Lk_dir_dense_gpu,
    fourier,
)
from dnsjax.sharding import sharding  # noqa: E402
from dnsjax.solvers import (  # noqa: E402
    DenseJAXSolver,
    PerModeBandedPallasOperator,
    _banded_factor,
    _banded_from_dense,
)

# ── helpers ──────────────────────────────────────────────────────────


# ── tests ────────────────────────────────────────────────────────────


def test_measured_band_half_width() -> None:
    r"""``matrix_half_bandwidth`` sizes the band correctly.

    The banded builders take the half-width from the *assembled*
    operator rather than assuming ``fd_order``
    (``CartesianFlow.__post_init__``).  Two properties matter: with the
    direct-fit `$D_2$` every operator in every geometry uses (both
    ``res.consistent_imm`` formulations) it must reproduce ``fd_order``
    exactly -- that is what pins the band -- and a composed
    `$D_1 D_1$`, which an operator-identity route would use, must
    measure wider, its boundary-adjacent rows reaching further than the
    direct fit.  Rows 0 and Ny-1 are excluded because every operator
    overwrites them with BC rows.
    """
    for ny in (25, 49):
        for p in (4, 6, 8):
            y = -np.cos(np.arange(ny) * np.pi / (ny - 1))
            D1, D2 = build_diff_matrices(y, p)
            assert matrix_half_bandwidth(D2, (0, -1)) == p, (ny, p)
            wide = matrix_half_bandwidth(D1 @ D1, (0, -1))
            assert wide > p, (ny, p, wide)
            # Nothing outside the measured band survives truncation.
            band = np.asarray(_banded_from_dense(jnp.asarray(D1 @ D1), wide))
            rebuilt = np.zeros_like(D1)
            for d in range(2 * wide + 1):
                for i in range(ny):
                    j = i - wide + d
                    if 0 <= j < ny:
                        rebuilt[i, j] = band[i, d]
            assert_allclose(rebuilt[1:-1], (D1 @ D1)[1:-1], atol=0.0)


def test_pallas_vs_dense_on_cartesian_operators() -> None:
    r"""``PerModeBandedPallasOperator`` matches ``DenseJAXSolver``.

    Validates the Pallas band assembly of all three Cartesian
    operators -- the Neumann `$L_k$`, the Dirichlet `$H_k$`, and the
    Dirichlet `$L_k$` the `$v$`-`$\omega_y$` scheme solves `$v$` with:
    each banded operator equals ``banded(dense)`` exactly, and the
    no-pivot banded sweep (CPU pure-JAX path) reproduces the dense
    solve on a complex RHS.

    Run twice: with the direct-fit `$D_2$` at the ``fd_order`` band
    that every solver operator uses, and with `$D_2 = D_1 D_1$` at its
    wider measured band -- the assembly, the no-pivot factorization and
    the Pallas sweep all have to hold at both widths, which is backend
    capability coverage rather than a solver configuration.
    """
    Ny = params.res.ny
    y = -jnp.cos(jnp.arange(Ny) * jnp.pi / (Ny - 1))
    D1, D2_fit = build_diff_matrices(y, params.res.fd_order)
    for D2 in (D2_fit, D1 @ D1):
        _check_band_vs_dense(D1, D2, matrix_half_bandwidth(D2, (0, -1)))


def _check_band_vs_dense(D1: Array, D2: Array, p: int) -> None:
    """One (operator pair, band width) case of the parity check."""
    Ny = params.res.ny
    dt, c, nu = 0.01, 0.5, 1.0 / 1000.0
    k2_s = fourier.k2[0, ..., None]
    mean_s = fourier.mean_mask[0, ..., None]

    Lk_band = _build_Lk_band_gpu(D1, D2, k2_s, mean_s, p)
    Hk_band = _build_Hk_band_gpu(D2, k2_s, dt, c, nu, p)
    Ld_band = _build_Lk_dir_band_gpu(D2, k2_s, p)
    Lk_full = _build_Lk_dense_gpu(D1, D2, k2_s, mean_s)
    Hk_full = _build_Hk_dense_gpu(D2, k2_s, dt, c, nu)
    Ld_full = _build_Lk_dir_dense_gpu(D2, k2_s)

    # Band assembly equals banded(dense).
    to_band = jax.vmap(jax.vmap(lambda A: _banded_from_dense(A, p)))
    for band, full in (
        (Lk_band, Lk_full),
        (Hk_band, Hk_full),
        (Ld_band, Ld_full),
    ):
        assert_allclose(
            np.asarray(band), np.asarray(to_band(full)), atol=1e-12
        )

    # No-pivot banded solve reproduces the dense solve.
    pallas_ops = [
        PerModeBandedPallasOperator.from_banded_factors(*_banded_factor(b))
        for b in (Lk_band, Hk_band, Ld_band)
    ]
    dense_ops = [DenseJAXSolver(f) for f in (Lk_full, Hk_full, Ld_full)]

    Nkz, Nkx = int(fourier.k2.shape[1]), int(fourier.k2.shape[2])
    rng = np.random.default_rng(21)
    b = rng.standard_normal((Ny, Nkz, Nkx)) + 1j * rng.standard_normal(
        (Ny, Nkz, Nkx)
    )
    rhs = jax.device_put(jnp.asarray(b), sharding.spec_scalar_shard)

    for pallas_op, dense_op in zip(pallas_ops, dense_ops, strict=True):
        assert_allclose(
            np.asarray(pallas_op.solve(rhs)),
            np.asarray(dense_op.solve(rhs)),
            atol=1e-9,
            rtol=1e-9,
        )


def _recompose(
    inner: np.ndarray, top: np.ndarray, bottom: np.ndarray, n: int
) -> np.ndarray:
    """The ``(n, n)`` matrix a stencil decomposition stores."""
    q_lo, c_lo = top.shape
    q_hi, c_hi = bottom.shape
    out = np.zeros((n, n))
    out[:q_lo, :c_lo] = top
    out[n - q_hi :, n - c_hi :] = bottom
    for k, row in enumerate(inner):
        out[q_lo + k, k : k + row.size] = row
    return out


def test_stencil_decomposition_is_exact() -> None:
    r"""``fd.stencil_decomposition`` keeps every nonzero, interior-narrow.

    FD matrices on CGL and tanh grids at orders 4, 6 and 8, from the
    smallest grid a stencil fits on: exact recomposition, and from
    `$N = 2p + 3$` up the interior half-widths `$(p/2, p/2)$` for
    ``D1`` and `$(p/2 + 1, p/2)$` for ``D2`` -- half the band
    :func:`matrix_half_bandwidth` measures.  ``N = 97`` is the case
    where the middle row alone under-reports ``D2``'s width (an
    exactly zero end weight on the symmetric grid).
    Random banded matrices, the fallback (an interior row wider than
    the middle row's band) and the degenerate cases recompose exactly
    too.
    """
    for p in (4, 6, 8):
        for n in (p + 2, p + 3, 2 * p + 3, 33, 97):
            grids = {
                "cgl": -np.cos(np.pi * np.arange(n) / (n - 1)),
                "tanh": tanh_two_sided_grid(n, 1.5),
            }
            for kind, y in grids.items():
                D1, D2 = build_diff_matrices(y, p)
                for name, M, widths in (
                    ("D1", D1, (p // 2, p // 2)),
                    ("D2", D2, (p // 2 + 1, p // 2)),
                ):
                    inner, top, bottom = stencil_decomposition(M)
                    msg = f"{name} p={p} n={n} {kind}"
                    assert np.array_equal(
                        _recompose(inner, top, bottom, n), M
                    ), msg
                    if n < 2 * p + 3:
                        continue  # a grid this small may keep wider blocks
                    assert (top.shape[0], bottom.shape[0]) == widths, msg
                    assert inner.shape[1] == sum(widths) + 1, msg

    rng = np.random.default_rng(7)
    n = 40
    offset = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    for p in (1, 4, 9, 11):
        M = np.where(offset <= p, rng.standard_normal((n, n)), 0.0)
        parts = stencil_decomposition(M)
        assert np.array_equal(_recompose(*parts, n), M), p
        assert parts[0].shape[1] == 2 * p + 1, p
    # A row the centre probe does not see (near the top, yet inside the
    # interior range the probe's widths imply) reaching wider: the full
    # half-bandwidth on both sides instead.
    M = np.where(offset <= 1, rng.standard_normal((n, n)), 0.0)
    M[2, 7] = 1.0
    parts = stencil_decomposition(M)
    assert np.array_equal(_recompose(*parts, n), M)
    assert parts[1].shape[0] == parts[2].shape[0] == 5
    for M in (np.zeros((7, 7)), rng.standard_normal((6, 6))):
        parts = stencil_decomposition(M)
        assert np.array_equal(_recompose(*parts, M.shape[0]), M)


def test_stencil_apply_matches_gemm() -> None:
    r"""The stencil path of ``apply_y_matrix`` equals the dense GEMM.

    Both paths called directly (no knob toggling), on FD and random
    banded matrices: 3-d fields and 4-d ones in both component layouts,
    real and complex.  They sum the same products in different orders,
    so they agree to machine precision, not bit for bit.
    """
    rng = np.random.default_rng(11)
    n, c, a, b = 33, 3, 5, 4
    y = -np.cos(np.pi * np.arange(n) / (n - 1))
    D1, D2 = build_diff_matrices(y, 8)
    offset = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    banded = np.where(offset <= 3, rng.standard_normal((n, n)), 0.0)
    for name, M in (("D1", D1), ("D2", D2), ("random", banded)):
        Y = YMatrix.from_dense(M)
        assert Y.shape == (n, n)
        for shape, axis in (
            ((n, a, b), 0),
            ((c, n, a, b), 0),
            ((n, c, a, b), 1),
        ):
            for cplx in (False, True):
                f = rng.standard_normal(shape)
                if cplx:
                    f = f + 1j * rng.standard_normal(shape)
                f = jnp.asarray(f)
                got = np.asarray(_stencil_apply(Y, f, axis))
                ref = np.asarray(apply_y_matrix(Y.dense, f, axis))
                scale = np.abs(ref).max()
                assert np.abs(got - ref).max() < 1e-13 * scale, (
                    name,
                    shape,
                    axis,
                    cplx,
                )


def test_ymatrix_is_not_an_array() -> None:
    """``np.asarray`` on a ``YMatrix`` raises rather than wrapping it.

    A raw use left unconverted would otherwise be a silent 0-d object
    array; ``.dense`` is the matrix.
    """
    y = -np.cos(np.pi * np.arange(17) / 16)
    D1, _ = build_diff_matrices(y, 4)
    Y = YMatrix.from_dense(D1)
    assert np.array_equal(np.asarray(Y.dense), D1)
    try:
        np.asarray(Y)
    except TypeError:
        pass
    else:
        raise AssertionError("np.asarray(YMatrix) did not raise")


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
