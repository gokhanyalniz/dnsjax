"""Unit tests for the geometry-independent banded solver.

What the CPU runs, and what every backend sets up.  The GPU kernels, the
solve and its derivatives through them included, are
``test_banded_kernels.py``'s.

1. The banded operator against ``np.linalg.solve`` over a sweep of
   half-bandwidths, real and complex right-hand sides, single and stacked
   (``test_banded_matches_dense``, ``test_stacked_operators``).
2. The two portable sweeps, mode-inner (what the CPU runs) and
   mode-outer, against each other, and their gradients, which JAX takes
   through each one's own loop
   (``test_portable_sweeps_differentiate_alike``).
3. The stored factors: whole tiles and a reciprocated diagonal on the
   kernel path, the true plane and a plain diagonal on a CPU
   (``test_factors_prepadded_to_tiles``); a CPU drops the factors'
   structural zeros and nothing else, for finite-difference and full
   bands, and the unchecked rebuild repeats it (``test_trimmed_factors``);
   a stacked CPU solve makes no factor-shaped copy
   (``test_stacked_cpu_solve_copies_no_factor``, the guard on the CPU
   family axis).
4. ``_build_banded_operator``: a healthy operator builds and solves;
   a no-pivot breakdown or genuine element growth hard-errors; an
   above-tolerance residual with benign growth prints the
   ill-conditioning notice and proceeds.  Its device half
   (``_factor_checked``): the stored-layout factors multiply back to
   each mode's operator, and the growth and residual it reports are
   NumPy's (the residual on perturbed factors, where it is far above
   round-off).  Where growth can occur at all: a scan of the operators'
   one shift, over the CGL and tanh grids.  The build holds no more than it
   must (``test_build_frees_its_arrays``).

Multi-device solve coverage (per-shard factor padding on a
(2, 2) mesh) lives in ``test_banded_solver_sharded.py``.

Geometry-specific operator tests live in ``test_cartesian.py``,
``test_cylindrical.py``, and ``test_annular.py``.

Run as a script via ``uv run python tests/test_banded_solver.py``.
"""

from __future__ import annotations

import sys

# Select the JAX backend from --dist.platform (default cpu) and enable
# float64 *before* any dnsjax module captures the platform
# (``sharding.Sharding``, at class definition) or any JAX array exists:
# a silent float32 downcast would fail the comparisons below.
from dnsjax.bootstrap import configure_jax_platform, platform_from_argv
from dnsjax.parameters import (
    kernel_tile,
    params,
)

sys.stdout.reconfigure(line_buffering=True)

configure_jax_platform(platform_from_argv())

# Mutate global ``params`` before importing any dnsjax module that
# captures values from it.
params.phys.system = "plane-couette"
params.res.nx = 4
params.res.ny = 16
params.res.nz = 4
params.res.fd_order = 4
params.res.double_precision = True

import contextlib  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

from dnsjax.solvers import (  # noqa: E402
    PerModeBandedOperator,
    _banded_factor,
    _banded_factor_mode_inner,
    _banded_from_dense,
    _banded_solve_batched,
    _banded_solve_mode_inner,
    _build_banded_operator,
    _factor_banded_operator,
    _factor_checked,
    _probe_residual,
    _stack_banded_operators,
)

# ── helpers ──────────────────────────────────────────────────────────


def _make_random_banded(Ny: int, p: int, seed: int) -> np.ndarray:
    """Random banded matrix (half-bandwidth *p*), well-conditioned."""
    rng = np.random.default_rng(seed)
    A = np.zeros((Ny, Ny))
    for i in range(Ny):
        j_lo = max(0, i - p)
        j_hi = min(Ny, i + p + 1)
        A[i, j_lo:j_hi] = rng.standard_normal(j_hi - j_lo)
    A += 10.0 * np.eye(Ny)
    return A


# ── banded backend ───────────────────────────────────────────────────


def _tile_modes(arr: np.ndarray, Nkz: int, Nkx: int) -> jnp.ndarray:
    """Tile a single operator/RHS over the ``(Nkz, Nkx)`` mode axes."""
    return jnp.tile(jnp.asarray(arr)[None, None], (Nkz, Nkx) + (1,) * arr.ndim)


def _banded_op_from_dense(
    A: np.ndarray, p: int, Nkz: int, Nkx: int
) -> PerModeBandedOperator:
    """Build a banded operator from one dense banded matrix."""
    band = _banded_from_dense(_tile_modes(A, Nkz, Nkx), p)
    L, U = _banded_factor(band)
    return PerModeBandedOperator.from_banded_factors(L, U)


def test_banded_matches_dense() -> None:
    """The banded operator matches ``np.linalg.solve``.

    Across a sweep of half-bandwidth ``p``, real and complex RHS.
    """
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    for p in (2, 4, 6):
        Ny = 5 * p
        A = _make_random_banded(Ny, p, seed=p)
        op = _banded_op_from_dense(A, p, Nkz, Nkx)
        rng = np.random.default_rng(100 + p)

        b = rng.standard_normal(Ny)
        rhs = jnp.tile(jnp.asarray(b)[:, None, None], (1, Nkz, Nkx))
        x = np.asarray(op.solve(rhs))[:, 0, 0]
        assert_allclose(x, np.linalg.solve(A, b), atol=1e-9, rtol=1e-9)

        bc = rng.standard_normal(Ny) + 1j * rng.standard_normal(Ny)
        rhs_c = jnp.tile(jnp.asarray(bc)[:, None, None], (1, Nkz, Nkx))
        x_c = np.asarray(op.solve(rhs_c))[:, 0, 0]
        assert_allclose(x_c, np.linalg.solve(A, bc), atol=1e-9, rtol=1e-9)


def test_mode_inner_sweep_matches_mode_outer() -> None:
    """The CPU sweep on mode-inner factors matches the mode-outer one.

    Against :func:`_banded_solve_batched`, mode by mode.

    Every mode gets its own operator (a single tiled one would hide a
    mode-axis mix-up), and the sweep runs over ``p`` from 1 (a one-slot
    window) to 8, real (``k = 1``) and re/im (``k = 2``) columns, and a
    mode plane whose axes differ in length.
    """
    rng = np.random.default_rng(31)
    for Nkz, Nkx in ((3, 2), (5, 8)):
        for p in (1, 2, 4, 8):
            Ny = 3 * p + 7
            seeds = 1000 * p + 10 * np.arange(Nkz)[:, None] + np.arange(Nkx)
            A = np.stack(
                [
                    np.stack([_make_random_banded(Ny, p, int(s)) for s in row])
                    for row in seeds
                ]
            )  # (Nkz, Nkx, Ny, Ny), one operator per mode
            Lo, Uo = _banded_factor(_banded_from_dense(jnp.asarray(A), p))
            Li = jnp.moveaxis(Lo, (-2, -1), (0, 1))  # (Ny, p, Nkz, Nkx)
            Ui = jnp.moveaxis(Uo, (-2, -1), (0, 1))  # plain diagonal
            for k in (1, 2):
                b = jnp.asarray(rng.standard_normal((Nkz, Nkx, Ny, k)))
                x_outer = _banded_solve_batched(Lo, Uo, b, p)
                bi = jnp.moveaxis(b, (0, 1), (-2, -1))  # (Ny, k, Nkz, Nkx)
                x_inner = _banded_solve_mode_inner(Li, Ui, bi)
                assert_allclose(
                    np.asarray(jnp.moveaxis(x_inner, (-2, -1), (0, 1))),
                    np.asarray(x_outer),
                    atol=1e-12,
                    rtol=1e-12,
                )
                # And against the dense solve of the last mode.
                x_dense = np.linalg.solve(A[-1, -1], np.asarray(b)[-1, -1])
                assert_allclose(
                    np.asarray(x_inner)[:, :, -1, -1],
                    x_dense,
                    atol=1e-9,
                    rtol=1e-9,
                )


def test_factors_prepadded_to_tiles() -> None:
    """Per-backend factor storage, under one ``.solve`` contract.

    The ``PerModeBandedOperator`` table: on the kernel path the
    stored mode plane is rounded up to whole ``(bm0, bm1)``
    tiles at construction (so no solve pads the factors:
    ``from_mode_inner_factors``) and the ``U`` diagonal reciprocated; a CPU
    run stores the true plane and the plain diagonal (why: the
    ``solvers`` Design notes, "Per-backend storage").  Either way
    ``.solve`` takes and returns the true (non-tiling) plane and
    matches the dense reference on its last true mode, adjacent to any
    padding.
    """
    import dnsjax.solvers as solvers_mod

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2  # (3, 2): no tile
    bm0, bm1 = kernel_tile("triton")
    assert Nkz % bm0 != 0 or Nkx % bm1 != 0  # plane must not tile
    p = 4
    Ny = 5 * p
    A = _make_random_banded(Ny, p, seed=11)

    # Kernel-path storage: padded to whole tiles, diagonal reciprocated.
    solvers_mod._force_kernel = "triton"
    try:
        op_gpu = _banded_op_from_dense(A, p, Nkz, Nkx)
    finally:
        solvers_mod._force_kernel = None
    assert op_gpu.L.shape[2] % bm0 == 0 and op_gpu.L.shape[3] % bm1 == 0
    assert op_gpu.U.shape[2] % bm0 == 0 and op_gpu.U.shape[3] % bm1 == 0
    assert op_gpu.L.shape[2] >= Nkz and op_gpu.L.shape[3] >= Nkx

    # CPU storage: the true plane, and a plain (non-reciprocated)
    # diagonal -- the two differ, or the sweep would divide by 1/d.
    op = _banded_op_from_dense(A, p, Nkz, Nkx)
    assert op.L.shape[2:] == (Nkz, Nkx)
    assert op.U.shape[2:] == (Nkz, Nkx)
    d_cpu = np.asarray(op.U[:, 0, 0, 0])
    d_gpu = np.asarray(op_gpu.U[:, 0, 0, 0])
    assert_allclose(d_cpu, 1.0 / d_gpu, atol=1e-12, rtol=1e-12)

    b = np.random.default_rng(12).standard_normal(Ny)
    rhs = jnp.tile(jnp.asarray(b)[:, None, None], (1, Nkz, Nkx))
    x = np.asarray(op.solve(rhs))
    assert x.shape == (Ny, Nkz, Nkx)
    assert_allclose(x[:, -1, -1], np.linalg.solve(A, b), atol=1e-9, rtol=1e-9)


def test_portable_sweeps_differentiate_alike() -> None:
    r"""The two portable sweeps' own gradients agree, in every argument.

    Neither carries a derivative rule, so JAX differentiates two
    different loops, over two layouts.  Finite differences check one
    in-band slot of each factor and the diagonal: ``L[i, d]`` addresses
    column ``i - p + d``, so a slot ``d < p - i`` is structurally zero and
    would "pass" while testing nothing, while ``d = p - 1``, the first
    sub-diagonal, is in band for every row but the first.
    """
    Nkz, Nkx, k = params.res.nz - 1, params.res.nx // 2, 2
    for p in (1, 3, 5):
        Ny = 5 * p + 2
        A = _make_random_banded(Ny, p, seed=20 + p)
        band = _banded_from_dense(_tile_modes(A, Nkz, Nkx), p)
        L, U = (
            jnp.moveaxis(f, (-2, -1), (0, 1)) for f in _banded_factor(band)
        )
        rng = np.random.default_rng(2000 + p)
        b = jnp.asarray(rng.standard_normal((Ny, k, Nkz, Nkx)))

        def mode_outer(L_, U_, b_, p=p):
            Lo, Uo = (jnp.moveaxis(f, (0, 1), (-2, -1)) for f in (L_, U_))
            bo = jnp.moveaxis(jnp.moveaxis(b_, 0, -1), 0, -1)
            return jnp.sum(_banded_solve_batched(Lo, Uo, bo, p) ** 2)

        # The mode-inner sweep's cotangents of the slots outside the
        # matrix, constant zeros of a factorization, mean nothing: masked.
        rows, slots = np.arange(Ny)[:, None], np.arange(p + 1)
        in_l = (rows - p + slots[:-1] >= 0)[..., None, None]
        in_u = (rows + slots < Ny)[..., None, None]

        def mode_inner(L_, U_, b_, in_l=in_l, in_u=in_u):
            x = _banded_solve_mode_inner(L_ * in_l, U_ * in_u, b_)
            return jnp.sum(x**2)

        args = (L, U, b)
        grads = jax.grad(mode_inner, argnums=(0, 1, 2))(*args)
        others = jax.grad(mode_outer, argnums=(0, 1, 2))(*args)
        for name, a, r in zip(("L", "U", "b"), grads, others, strict=True):
            assert_allclose(
                np.asarray(a),
                np.asarray(r),
                atol=1e-11,
                rtol=1e-9,
                err_msg=f"d/d{name} at p={p}",
            )

        eps = 1e-6
        for which, i, d in ((0, 2, p - 1), (1, 2, 1), (1, 2, 0)):

            def shift(v, which=which, i=i, d=d, args=args, f=mode_inner):
                moved = list(args)
                moved[which] = moved[which].at[i, d, 0, 0].add(v)
                return float(f(*moved))

            fd = (shift(eps) - shift(-eps)) / (2 * eps)
            label = f"d/d{'LU'[which]}[{i},{d}] at p={p}"
            assert abs(fd) > 1e-8, f"{label} is structurally zero"
            ad = float(grads[which][i, d, 0, 0])
            assert_allclose(fd, ad, rtol=1e-5, err_msg=label)


def test_stacked_operators() -> None:
    """A stacked operator solves each component with its own factors.

    For both ``component_axis`` layouts.
    """
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny = 4, 16
    As = [_make_random_banded(Ny, p, seed=s) for s in (1, 2, 3)]
    rng = np.random.default_rng(11)
    bs = [rng.standard_normal(Ny) for _ in range(3)]
    cols = [jnp.tile(jnp.asarray(b)[:, None, None], (1, Nkz, Nkx)) for b in bs]
    stk = _stack_banded_operators(
        [_banded_op_from_dense(A, p, Nkz, Nkx) for A in As]
    )
    for ca in (0, 1):
        X = np.asarray(stk.solve(jnp.stack(cols, axis=ca), component_axis=ca))
        for c in range(3):
            assert_allclose(
                (X[c] if ca == 0 else X[:, c])[:, 0, 0],
                np.linalg.solve(As[c], bs[c]),
                atol=1e-9,
                rtol=1e-9,
                err_msg=f"component_axis={ca} c={c}",
            )


def test_stacked_cpu_solve_copies_no_factor() -> None:
    """A stacked CPU solve reads its factors in place.

    A sweep that moves an axis of the factors, or copies them, gives the
    right result, so only the compiled program shows it: it makes no
    array of a factor's shape, for either ``component_axis`` (the
    influence-matrix ``Hk`` pairs take ``1``, the sPTT conformation
    ``Hc`` takes ``0``), with the factors passed as jit arguments, as
    the stepper passes them.
    """
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny, C = 4, 16, 2
    stk = _build_banded_operator(
        [
            _banded_from_dense(
                _tile_modes(_make_random_banded(Ny, p, seed=40 + c), Nkz, Nkx),
                p,
            )
            for c in range(C)
        ],
        "stacked",
    )
    factor_dims = {tuple(sorted(a.shape)) for a in jax.tree.leaves(stk)}
    produced = re.compile(r"= f64\[([\d,]+)\]\S* ([\w-]+)\(")
    for ca, shape in ((0, (C, Ny, Nkz, Nkx)), (1, (Ny, C, Nkz, Nkx))):
        rhs = jnp.ones(shape, dtype=jnp.complex128)
        hlo = (
            jax.jit(lambda op, r, ca=ca: op.solve(r, component_axis=ca))
            .lower(stk, rhs)
            .compile()
            .as_text()
        )
        made = [
            (op, dims)
            for dims, op in produced.findall(hlo)
            if tuple(sorted(int(d) for d in dims.split(","))) in factor_dims
            and op not in ("parameter", "get-tuple-element", "bitcast")
        ]
        assert not made, f"component_axis={ca}: factor-shaped {made}"


def test_factors_ignore_slots_outside_the_matrix() -> None:
    """What a band holds outside the matrix never reaches the factors.

    The CPU sweep multiplies those slots by a row of the solution that a
    clamped index picks, so they must be exact zeros.
    """
    N, p = 13, 3
    A = np.stack([_make_random_banded(N, p, seed=70 + m) for m in range(2)])
    band = np.array(_banded_from_dense(jnp.asarray(A[None]), p))
    column = np.arange(N)[:, None] + np.arange(-p, p + 1)
    outside = (column < 0) | (column >= N)
    assert outside.sum() == p * (p + 1) and not band[..., outside].any()
    clean = _banded_factor_mode_inner(jnp.asarray(band))
    band[..., outside] = 7.0
    for want, got in zip(
        clean, _banded_factor_mode_inner(jnp.asarray(band)), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_trimmed_factors() -> None:
    """The CPU storage drops structural zeros, and only those.

    A group of two operators, one narrower than the other and one of its
    modes wider than the rest, so that the shared trim must be the
    widest of all.  At ``fd_order`` 8 the finite-difference band leaves
    5 sub- and 4 super-diagonals beside 4 and 5 full rows; in a full
    random band only the corner slots outside the matrix can go.  The
    trimmed factors rebuild the whole ones exactly, their solve agrees
    bit for bit with the whole factors' on a complex right-hand side in
    either component layout, and the unchecked rebuild returns the same
    arrays.
    """
    from dnsjax.fd import build_diff_matrices, grid_nodes

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    Ny, p = 33, 8
    y = grid_nodes("cartesian", Ny, "cgl")

    def fd_modes(order: int) -> np.ndarray:
        """``D2 - k2`` with identity walls, one shift per mode."""
        d2 = build_diff_matrices(y, order)[1]
        k2 = 1.0 + np.arange(Nkz * Nkx).reshape(Nkz, Nkx, 1, 1)
        A = d2 - k2 * np.eye(Ny)
        A[..., [0, -1], :] = np.eye(Ny)[[0, -1]]
        return A

    narrow, wide = fd_modes(6), fd_modes(6)
    wide[1, 1] = fd_modes(8)[1, 1]
    full = np.stack(
        [_make_random_banded(Ny, p, seed=60 + m) for m in range(Nkz * Nkx)]
    ).reshape(Nkz, Nkx, Ny, Ny)
    rng = np.random.default_rng(61)
    b = rng.standard_normal((2, Ny, Nkz, Nkx, 2)) @ np.array([1.0, 1j])
    for group, shape in (
        ((narrow, wide), (5, 4, 4, 5)),
        ((full, full), (4, Ny - 5, 4, Ny - 5)),
    ):
        bands = [_banded_from_dense(jnp.asarray(A), p) for A in group]
        op = _build_banded_operator(bands, "trim")
        got = (
            op.L.shape[-3],
            op.L_end.shape[0],
            op.U.shape[-3] - 1,
            op.U_end.shape[0],
        )
        assert got == shape, (got, shape)
        assert op.half_bandwidth == p
        whole = _stack_banded_operators(
            [
                PerModeBandedOperator.from_mode_inner_factors(
                    *_banded_factor_mode_inner(band)
                )
                for band in bands
            ]
        )
        pad = p - op.L.shape[-3]
        L = np.pad(np.asarray(op.L), [(0, 0)] * 2 + [(pad, 0)] + [(0, 0)] * 2)
        pad = p + 1 - op.U.shape[-3]
        U = np.pad(np.asarray(op.U), [(0, 0)] * 2 + [(0, pad)] + [(0, 0)] * 2)
        np.testing.assert_array_equal(
            np.concatenate([L, op.L_end]), np.asarray(whole.L)
        )
        np.testing.assert_array_equal(
            np.concatenate([op.U_end, U]), np.asarray(whole.U)
        )
        for ca in (0, 1):
            rhs = jnp.asarray(np.moveaxis(b, 0, ca))
            x = np.asarray(op.solve(rhs, component_axis=ca))
            np.testing.assert_array_equal(
                x, np.asarray(whole.solve(rhs, component_axis=ca))
            )
            for c, A in enumerate(group):
                ref = np.linalg.solve(A[1, 1], b[c, :, 1, 1])
                assert_allclose(
                    np.moveaxis(x, ca, 0)[c, :, 1, 1], ref, rtol=1e-9
                )
        again = jax.jit(_factor_banded_operator)(bands, op)
        for a, r in zip(
            jax.tree.leaves(again), jax.tree.leaves(op), strict=True
        ):
            assert_allclose(np.asarray(a), np.asarray(r), rtol=1e-14)


def test_build_frees_its_arrays() -> None:
    """The build of a group drops each band, and then the whole factors.

    A band is gone once the generator is asked for the next one, and when
    the stored parts are stacked no whole factor is left, so that the
    setup needs less memory than a step.
    """
    import weakref

    import dnsjax.solvers as solvers

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny, C = 4, 37, 3  # an Ny of its own, to know its arrays by shape
    seen = []

    def bands():
        for c in range(C):
            A = _tile_modes(_make_random_banded(Ny, p, seed=80 + c), Nkz, Nkx)
            held = [_banded_from_dense(A, p)]
            seen.append(weakref.ref(held[0]))
            yield held.pop()
            assert seen[-1]() is None, f"band {c} is still held"

    stack, whole = solvers._stack_arrays, {(Ny, q, Nkz, Nkx) for q in (4, 5)}
    left = []

    def stacking(parts, axis):
        left.append(whole & {a.shape for a in jax.live_arrays()})
        return stack(parts, axis)

    solvers._stack_arrays = stacking
    try:
        op = _build_banded_operator(bands(), "freed")
    finally:
        solvers._stack_arrays = stack
    assert len(seen) == C and op.L.shape[1] == C
    assert len(left) == len(jax.tree.leaves(op)) and not any(left), left


def test_build_banded_operator_checks() -> None:
    """``_build_banded_operator``'s health checks.

    A healthy operator builds a working banded operator; a no-pivot
    breakdown (zero leading pivot) and genuine element growth (tiny
    leading pivot), in every mode or in one mode only, hard-error; an
    above-tolerance residual with benign growth prints the
    ill-conditioning notice and still builds.
    """
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny = 4, 16
    A = _make_random_banded(Ny, p, seed=0)
    band = _banded_from_dense(_tile_modes(A, Nkz, Nkx), p)
    rng = np.random.default_rng(5)
    b = rng.standard_normal(Ny)
    rhs = jnp.tile(jnp.asarray(b)[:, None, None], (1, Nkz, Nkx))
    ref = np.linalg.solve(A, b)

    op = _build_banded_operator([band], "auto")
    assert isinstance(op, PerModeBandedOperator)
    assert_allclose(np.asarray(op.solve(rhs))[:, 0, 0], ref, atol=1e-9)

    # Zero leading pivot: the no-pivot LU breaks down (non-finite
    # factors) -> hard error.
    A_bad = _make_random_banded(Ny, p, seed=0)
    A_bad[0, 0] = 0.0
    band_bad = _banded_from_dense(_tile_modes(A_bad, Nkz, Nkx), p)
    try:
        _build_banded_operator([band_bad], "breakdown")
    except RuntimeError as err:
        assert "unstable" in str(err)
    else:
        raise AssertionError("zero-pivot breakdown did not raise")

    # Tiny leading pivot: finite factors, but the elimination
    # multiplies through 1/A[0,0] -> explosive element growth.
    A_grow = _make_random_banded(Ny, p, seed=1)
    A_grow[0, 0] = 1e-12
    band_grow = _banded_from_dense(_tile_modes(A_grow, Nkz, Nkx), p)
    try:
        _build_banded_operator([band_grow], "growth")
    except RuntimeError as err:
        assert "unstable" in str(err)
    else:
        raise AssertionError("element growth did not raise")

    # Growth in one mode whose |A| is small against the group's: the
    # check is per mode, so a ratio of the group's maxima (about 1 here)
    # cannot hide it.
    modes = np.stack(
        [1e8 * _make_random_banded(Ny, p, seed=2)] * (Nkz * Nkx)
    ).reshape(Nkz, Nkx, Ny, Ny)
    modes[0, 0] = _make_random_banded(Ny, p, seed=2)
    modes[0, 0, 0, 0] = 1e-5
    try:
        _build_banded_operator(
            [_banded_from_dense(jnp.asarray(modes), p)], "mode"
        )
    except RuntimeError as err:
        assert "unstable" in str(err)
    else:
        raise AssertionError("one mode's element growth did not raise")

    # Residual above tolerance with benign growth (tolerance squeezed
    # below any attainable float64 residual): the ill-conditioning
    # notice is printed and a working banded operator is still built.
    tol0 = params.solver.stability_tol
    params.solver.stability_tol = 1e-300
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            op_cond = _build_banded_operator([band], "cond")
    finally:
        params.solver.stability_tol = tol0
    assert isinstance(op_cond, PerModeBandedOperator)
    assert "ill-conditioned" in buf.getvalue()
    assert_allclose(np.asarray(op_cond.solve(rhs))[:, 0, 0], ref, atol=1e-9)


def _dense_factors(L: np.ndarray, U: np.ndarray, z: int, x: int):
    """Mode ``(z, x)`` of stored-layout factors as dense ``(L, U)``."""
    N, p = L.shape[:2]
    Ld, Ud = np.eye(N), np.zeros((N, N))
    for i in range(N):
        for d in range(p):
            if i - p + d >= 0:
                Ld[i, i - p + d] = L[i, d, z, x]
        for d in range(p + 1):
            if i + d < N:
                Ud[i, i + d] = U[i, d, z, x]
    return Ld, Ud


def test_factor_checked_measures() -> None:
    """``_factor_checked``: stored-layout factors and their measures.

    Every mode gets its own operator, so a mode mix-up cannot hide
    behind a tiled one.  The factors come back mode-inner and multiply
    back to each mode's matrix; the growth planes are each mode's
    ``max|U|`` and ``max|A|`` exactly; the residual is the probe NumPy
    computes, checked on the real factors (round-off) and on factors
    with a perturbed diagonal, where the probe is far above round-off
    and must match NumPy's to many digits.
    """
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny = 4, 16
    A = np.stack(
        [_make_random_banded(Ny, p, seed=20 + m) for m in range(Nkz * Nkx)]
    ).reshape(Nkz, Nkx, Ny, Ny)
    band = _banded_from_dense(jnp.asarray(A), p)
    L, U, resid, max_u, max_a = (np.asarray(v) for v in _factor_checked(band))
    assert L.shape == (Ny, p, Nkz, Nkx) and U.shape == (Ny, p + 1, Nkz, Nkx)
    band_np = np.asarray(band)
    for z in range(Nkz):
        for x in range(Nkx):
            Ld, Ud = _dense_factors(L, U, z, x)
            assert_allclose(Ld @ Ud, A[z, x], atol=1e-12 * np.abs(A).max())
            assert max_u[z, x] == np.abs(U[..., z, x]).max()
            assert max_a[z, x] == np.abs(band_np[z, x]).max()
    assert resid.shape == (Nkz, Nkx) and resid.max() < 1e-12

    U_bad = U.copy()
    U_bad[:, 0] *= 1.001
    probe = float(
        jnp.max(_probe_residual(band, jnp.asarray(L), jnp.asarray(U_bad)))
    )
    ref = 0.0
    for z in range(Nkz):
        for x in range(Nkx):
            Ld, Ud = _dense_factors(L, U_bad, z, x)
            xs = np.linalg.solve(Ld @ Ud, np.ones(Ny))
            ref = max(ref, np.abs(A[z, x] @ xs - 1.0).max())
    assert ref > 1e-5
    assert_allclose(probe, ref, rtol=1e-9)


def test_element_growth_against_the_shift() -> None:
    """No pivot vanishes on a CGL grid; one can on a tanh grid.

    Every Cartesian ``Lk`` / ``Hk`` is ``alpha - D2`` up to a factor, so
    one scan of ``alpha`` covers every mode and step.  The setup check
    runs at ``step.dt_max`` alone, and an adaptive run's rebuilds rest
    on the CGL half of this.  The tanh half pins where the check has to
    refuse a run: next to ``alpha = D2[1, 1]`` at ``fd_order`` 8, and
    nowhere at 6, unless the wall rows are the ``D1`` rows of a pressure
    operator (the ``solvers`` Design notes on element growth).
    """
    from dnsjax.fd import build_diff_matrices, grid_nodes
    from dnsjax.solvers import (
        _NO_PIVOT_GROWTH_TOL,
        _assemble_banded_operator,
        _banded_diag_column,
        _banded_wall_row,
    )

    def growth(
        ny: int, grid: str, p: int, alpha: np.ndarray, neumann: bool = False
    ) -> float:
        d1, d2 = build_diff_matrices(grid_nodes("cartesian", ny, grid), p)
        walls = [(i, _banded_diag_column(p, jnp.float64)) for i in (0, ny - 1)]
        if neumann:
            walls = [
                (i, _banded_wall_row(jnp.asarray(d1)[i], i, p))
                for i in (0, ny - 1)
            ]
        band = _assemble_banded_operator(
            _banded_from_dense(jnp.asarray(d2), p),
            -1.0,
            jnp.asarray(alpha)[None, :, None],
            walls,
        )
        *_, max_u, max_a = _factor_checked(band)
        return float(jnp.max(max_u / max_a))

    scan = np.concatenate([[0.0], np.logspace(-1, 8, 400)])
    for ny in (33, 193):
        for p in (6, 8):
            assert growth(ny, "cgl", p, scan) <= 1.0 + 1e-12, (ny, p)
    assert growth(193, "tanh", 6, scan) < 3.0
    fine = np.geomspace(1e3, 1e5, 8000)
    for ny in (65, 129):
        assert growth(ny, "cgl", 6, fine, neumann=True) < 10.0
        assert growth(ny, "tanh", 6, fine, neumann=True) > _NO_PIVOT_GROWTH_TOL

    d2 = build_diff_matrices(grid_nodes("cartesian", 193, "tanh"), 8)[1]
    assert d2[1, 1] > 0
    near = np.array([d2[1, 1] * (1 + 1e-6)])
    assert growth(193, "tanh", 8, near) > _NO_PIVOT_GROWTH_TOL


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
