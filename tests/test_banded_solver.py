"""Unit tests for the geometry-independent linear solvers.

Pallas banded backend (``PerModeBandedPallasOperator``):

1. Pure-JAX banded-sweep path vs dense over an ``fd_order`` sweep,
   real + complex RHS, single + stacked operators (built via
   ``from_banded_factors`` into the mode-inner layout); Pallas
   interpret-mode parity vs the pure-JAX sweep ``_banded_solve_batched``
   (factors from ``_mode_inner_factors``), and vs dense for stacked
   operators (item 6).
2. The interpret-parity test sweeps two mode-plane sizes so the
   ``(bm0, bm1)`` tile does *not* divide the plane, exercising the
   kernel's pad-to-whole-tiles path (pad/crop checked against the
   mode-outer pure-JAX sweep ``_banded_solve_batched``).
3. ``test_pallas_cuda_lowering``: compile-only guard (no GPU needed)
   -- lowers the mode-tiled kernel for ``cuda`` and asserts a Triton
   custom call, catching the f64-TMA / non-power-of-two /
   value-slice lowering regressions and the padded-plane lowering at
   IR generation.
4. ``_build_pallas_operator``: a healthy operator builds and solves;
   a no-pivot breakdown or genuine element growth hard-errors; an
   above-tolerance residual with benign growth prints the
   ill-conditioning notice and proceeds.  Its device half
   (``_factor_checked``): the stored-layout factors multiply back to
   each mode's operator, and the growth and residual it reports are
   NumPy's (the residual on perturbed factors, where it is far above
   round-off).  Where growth can occur at all: a scan of the operators'
   one shift, over the CGL and tanh grids.
5. The reverse-mode rule: the transposed sweep solves `$A^T x = b$`
   (``test_pallas_transpose_identity``); the ``custom_vjp`` matches
   the portable sweep's own autodiff in all three cotangents, with
   finite differences on an in-band slot of each factor and on the
   reciprocated diagonal (``test_pallas_adjoint_matches_portable_sweep``
   -- the portable :func:`_banded_solve_batched` is the independent
   reference, so it must never be routed through the rule); and the
   adjoint composes inside ``.solve``'s ``shard_map``
   (``test_pallas_adjoint_composes_in_solve``).
6. Stacked operators solve on both paths, whose stored family axes
   differ (``test_pallas_stacked_operators``), and a stacked CPU solve
   makes no factor-shaped copy (``test_stacked_cpu_solve_copies_no_factor``,
   the guard on the CPU family axis).
7. The CPU storage drops the factors' structural zeros and nothing
   else, for finite-difference and full bands, and the unchecked
   rebuild repeats it (``test_trimmed_factors``).

The interpret/lowering tests call ``_pallas_banded_solve`` directly
with local, uncommitted factors (``_mode_inner_factors``; in
production the kernel runs only inside the ``.solve`` shard_map
region, where arrays are local by construction) and clear the
Explicit mesh (``jax.set_mesh(None)``): in interpret mode only, the
kernel's indexed ref stores discharge to a sharding-checked
``dynamic_update_slice``, which rejects the ``{Explicit}`` vs ``{}``
sharding pair under that mesh.  The real Triton path lowers the store
natively (no discharge), and the mesh here is a trivial 1-device one,
so clearing it leaves the numerics unchanged.  Real-GPU execution and
perf (tile tuning) are outside this suite: they are what the lab's
``lab/scripts/performance/solver_benchmark.py`` and
``pallas_solve_profile.py`` measure on a GPU node.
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
# ``--dist.platform cuda`` then executes the real Pallas kernels on a GPU.
from dnsjax.bootstrap import configure_jax_platform, platform_from_argv
from dnsjax.parameters import (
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

from dnsjax.sharding import sharding  # noqa: E402
from dnsjax.solvers import (  # noqa: E402
    PerModeBandedPallasOperator,
    _banded_factor,
    _banded_factor_mode_inner,
    _banded_from_dense,
    _banded_kernel_call_t,
    _banded_solve_batched,
    _banded_solve_mode_inner,
    _build_pallas_operator,
    _factor_checked,
    _factor_pallas_operator,
    _pallas_banded_solve,
    _probe_residual,
    _stack_pallas_operators,
    _tile_pad_planes,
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


# ── Pallas banded backend tests (CPU: pure-JAX path + interpret) ──────


def _tile_modes(arr: np.ndarray, Nkz: int, Nkx: int) -> jnp.ndarray:
    """Tile a single operator/RHS over the ``(Nkz, Nkx)`` mode axes."""
    return jnp.tile(jnp.asarray(arr)[None, None], (Nkz, Nkx) + (1,) * arr.ndim)


def _pallas_op_from_dense(
    A: np.ndarray, p: int, Nkz: int, Nkx: int
) -> PerModeBandedPallasOperator:
    """Build a Pallas banded operator from one dense banded matrix."""
    band = _banded_from_dense(_tile_modes(A, Nkz, Nkx), p)
    L, U = _banded_factor(band)
    return PerModeBandedPallasOperator.from_banded_factors(L, U)


def _mode_inner_factors(Lo: jnp.ndarray, Uo: jnp.ndarray):
    """Kernel-layout factors from the ``_banded_factor`` output, locally.

    Mode-inner, reciprocated-diagonal factors from the mode-outer
    output, as plain local arrays: bypasses ``from_banded_factors``,
    whose shard_map commits the result to the Explicit mesh, so the
    direct ``_pallas_banded_solve`` calls below unit-test the *local*
    kernel function (module docstring).  Leaving the factors unpadded
    also exercises the kernel's internal pad-to-whole-tiles fallback.
    """
    Li = jnp.moveaxis(Lo, (-2, -1), (0, 1))
    Ui = jnp.moveaxis(Uo, (-2, -1), (0, 1))
    return Li, Ui.at[:, 0].set(1.0 / Ui[:, 0])


def _transposed_solve(L, U, xbar, p: int, interpret: bool) -> jnp.ndarray:
    r"""`$A^{-T}\bar x$` through the transposed kernel, padded for it."""
    L, U, xbar, Nkz, Nkx = _tile_pad_planes(L, U, xbar)
    bbar, _z = _banded_kernel_call_t(L, U, xbar, p, interpret)
    return bbar[:, :, :Nkz, :Nkx]


# ── cuda lowering without a GPU ────────────────────────────────────────
# ``pl.pallas_call``'s Triton lowering resolves the target GPU's compute
# capability from the mesh context's abstract device
# (:class:`jax.sharding.AbstractDevice`); with no physical GPU *and* no
# abstract device in context it raises "No supported GPU devices found".
# The two compile-only guards below therefore lower under an abstract
# H100 mesh (the cluster target, ``sm_90``) via
# ``jax.sharding.use_abstract_mesh`` -- the recipe from that API's own
# docstring.  ``num_cores`` is unused by the lowering (the compute
# capability comes from ``device_kind``); the Explicit axis types are
# what let the context take effect at trace time.
_ABSTRACT_H100 = jax.sharding.AbstractDevice(
    device_kind="NVIDIA H100", num_cores=None, platform="cuda"
)


def _abstract_gpu_mesh(
    axis_sizes: tuple[int, ...], axis_names: tuple[str, ...]
) -> jax.sharding.AbstractMesh:
    """Abstract GPU mesh carrying the H100 device for cuda lowering."""
    return jax.sharding.AbstractMesh(
        axis_sizes,
        axis_names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(axis_names),
        abstract_device=_ABSTRACT_H100,
    )


def test_pallas_banded_matches_dense() -> None:
    """The Pallas banded operator (CPU path) matches ``np.linalg.solve``.

    Across a sweep of half-bandwidth ``p``, real and complex RHS.
    """
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    for p in (2, 4, 6):
        Ny = 5 * p
        A = _make_random_banded(Ny, p, seed=p)
        op = _pallas_op_from_dense(A, p, Nkz, Nkx)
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


def test_pallas_factors_prepadded_to_tiles() -> None:
    """Per-backend factor storage, under one ``.solve`` contract.

    The ``PerModeBandedPallasOperator`` table: on the kernel path the
    stored mode plane is rounded up to whole ``(bm0, bm1)`` Pallas
    tiles at construction (so no solve pads the factors:
    ``from_mode_inner_factors``) and the ``U`` diagonal reciprocated; a CPU
    run stores the true plane and the plain diagonal (measured: the
    ``solvers`` Design notes, "Per-backend storage").  Either way
    ``.solve`` takes and returns the true (non-tiling) plane and
    matches the dense reference on its last true mode, adjacent to any
    padding.
    """
    import dnsjax.solvers as solvers_mod

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2  # (3, 2): no tile
    bm0 = params.solver.pallas_block_m0
    bm1 = params.solver.pallas_block_m1
    assert Nkz % bm0 != 0 or Nkx % bm1 != 0  # plane must not tile
    p = 4
    Ny = 5 * p
    A = _make_random_banded(Ny, p, seed=11)

    # Kernel-path storage: padded to whole tiles, diagonal reciprocated.
    solvers_mod._force_kernel_path = True
    try:
        op_gpu = _pallas_op_from_dense(A, p, Nkz, Nkx)
    finally:
        solvers_mod._force_kernel_path = False
    assert op_gpu.L.shape[2] % bm0 == 0 and op_gpu.L.shape[3] % bm1 == 0
    assert op_gpu.U.shape[2] % bm0 == 0 and op_gpu.U.shape[3] % bm1 == 0
    assert op_gpu.L.shape[2] >= Nkz and op_gpu.L.shape[3] >= Nkx

    # CPU storage: the true plane, and a plain (non-reciprocated)
    # diagonal -- the two differ, or the sweep would divide by 1/d.
    op = _pallas_op_from_dense(A, p, Nkz, Nkx)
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


def test_pallas_interpret_matches_cpu_path() -> None:
    """The Pallas kernel (interpret mode) matches the pure-JAX CPU sweep.

    Swept over half-bandwidth ``p``, wall-normal size ``Ny``, real
    (``k=1``) / complex-as-real (``k=2``) RHS, and two mode-plane sizes --
    exercising the mode-tiled forward/back ``fori_loop`` sweep (band
    offsets, the reciprocated-diagonal vs super-band split-by-index, the
    y stash) and the **pad-to-full-tiles** path: the
    ``(bm0, bm1) = (2, 32)`` tile (the default, set explicitly here)
    divides neither ``(3, 2)`` nor ``(5, 40)``, so the kernel zero-pads
    the mode plane up to whole tiles, solves, and crops -- the pad/crop
    result is checked against the mode-outer pure-JAX sweep
    (``_banded_solve_batched``).  Factors are converted to the
    kernel's mode-inner layout (``_mode_inner_factors``); RHS/solution are
    moved between mode-outer and mode-inner around the kernel.  Run with
    the global Explicit mesh cleared (module docstring)."""
    rng = np.random.default_rng(3)
    orig_mesh = sharding.mesh
    orig_bm = (params.solver.pallas_block_m0, params.solver.pallas_block_m1)
    params.solver.pallas_block_m0 = 2
    params.solver.pallas_block_m1 = 32
    jax.set_mesh(None)
    try:
        mode_dims = [(params.res.nz - 1, params.res.nx // 2), (5, 40)]
        for Nkz, Nkx in mode_dims:
            for p in (2, 3, 4, 6):
                for Ny in (16, 20):
                    A = _make_random_banded(Ny, p, seed=7 + p)
                    Lo, Uo = _banded_factor(
                        _banded_from_dense(_tile_modes(A, Nkz, Nkx), p)
                    )
                    Li, Ui = _mode_inner_factors(Lo, Uo)
                    for k in (1, 2):
                        b = jnp.asarray(rng.standard_normal((Nkz, Nkx, Ny, k)))
                        x_cpu = _banded_solve_batched(Lo, Uo, b, p)
                        bi = jnp.moveaxis(b, (0, 1), (-2, -1))
                        x_pl = _pallas_banded_solve(
                            Li, Ui, bi, p, interpret=True
                        )
                        x_pl = jnp.moveaxis(x_pl, (0, 1), (-2, -1))
                        assert_allclose(
                            np.asarray(x_pl),
                            np.asarray(x_cpu),
                            atol=1e-12,
                            rtol=0,
                        )
    finally:
        jax.set_mesh(orig_mesh)
        params.solver.pallas_block_m0 = orig_bm[0]
        params.solver.pallas_block_m1 = orig_bm[1]


def _kernel_layout_case(Ny: int, p: int, Nkz: int, Nkx: int, seed: int):
    """One dense operator plus its kernel-layout factors."""
    A = _make_random_banded(Ny, p, seed=seed)
    Li, Ui = _mode_inner_factors(
        *_banded_factor(_banded_from_dense(_tile_modes(A, Nkz, Nkx), p))
    )
    return A, Li, Ui


def test_pallas_transpose_identity() -> None:
    r"""The transposed sweep solves `$A^T \bar b = \bar x$`.

    Two independent statements, both in interpret mode.  The dot-product
    identity `$\langle A^{-1}b, c\rangle = \langle b, A^{-T}c\rangle$`
    is what the adjoint rule rests on and holds at machine precision;
    and the transposed solution itself is compared against
    ``np.linalg.solve(A.T, c)``, which pins the *direction* of the
    transpose -- the identity alone is symmetric in a way that a
    consistently mirrored sign error could survive.

    Swept over ``p`` including ``p = 1``, where the window recurrence
    degenerates to a single slot and the ``range(p - 1)`` carry-over is
    empty.
    """
    Nkz, Nkx, k = params.res.nz - 1, params.res.nx // 2, 2
    orig_mesh = sharding.mesh
    jax.set_mesh(None)  # interpret-mode ref-store discharge; see above
    try:
        for p in (1, 3, 5):
            Ny = 5 * p + 2
            A, Li, Ui = _kernel_layout_case(Ny, p, Nkz, Nkx, seed=p)
            rng = np.random.default_rng(1000 + p)
            b = jnp.asarray(rng.standard_normal((Ny, k, Nkz, Nkx)))
            c = jnp.asarray(rng.standard_normal((Ny, k, Nkz, Nkx)))

            x = _pallas_banded_solve(Li, Ui, b, p, interpret=True)
            bt = _transposed_solve(Li, Ui, c, p, interpret=True)
            assert_allclose(
                float(jnp.sum(x * c)), float(jnp.sum(b * bt)), rtol=1e-12
            )
            assert_allclose(
                np.asarray(bt)[:, 0, 0, 0],
                np.linalg.solve(A.T, np.asarray(c)[:, 0, 0, 0]),
                atol=1e-9,
                rtol=1e-9,
            )
    finally:
        jax.set_mesh(orig_mesh)


def test_pallas_adjoint_matches_portable_sweep() -> None:
    r"""The kernel's ``custom_vjp`` matches the portable sweep's autodiff.

    In all three cotangents; an in-band slot of each factor, and the
    reciprocated diagonal, also survive a finite difference.

    The pure-JAX :func:`_banded_solve_batched` differentiates through
    its ``lax.scan`` with no custom rule, so it is an **independent**
    reference -- the one place a sign or a chain-rule slip in the
    hand-derived rule would show.  It is fed the same stored factors
    with the diagonal slot un-reciprocated inside the differentiated
    function, so its ``dU`` comes back in the stored (reciprocated)
    coordinates the kernel's rule reports.

    The finite differences are the second, weaker check, and pick their
    slots deliberately: ``L[i, d]`` addresses column ``i - p + d``, so
    any ``d < p - i`` is structurally zero and would "pass" while
    testing nothing; ``d = p - 1`` (the first sub-diagonal) is in band
    for every row.  The diagonal slot is checked separately because it
    stores `$1/U_{ii}$`, so its cotangent carries a reciprocal chain
    rule that no other slot exercises.
    """
    Nkz, Nkx, k = params.res.nz - 1, params.res.nx // 2, 2
    orig_mesh = sharding.mesh
    jax.set_mesh(None)
    try:
        for p in (1, 3, 5):
            Ny = 5 * p + 2
            _A, Li, Ui = _kernel_layout_case(Ny, p, Nkz, Nkx, seed=20 + p)
            rng = np.random.default_rng(2000 + p)
            b = jnp.asarray(rng.standard_normal((Ny, k, Nkz, Nkx)))

            def f_kernel(L_, U_, b_, p=p):
                x = _pallas_banded_solve(L_, U_, b_, p, interpret=True)
                return jnp.sum(x**2)

            def f_portable(L_, U_, b_, p=p):
                Lo = jnp.moveaxis(L_, (0, 1), (-2, -1))
                Uo = jnp.moveaxis(U_, (0, 1), (-2, -1))
                Uo = Uo.at[..., 0].set(1.0 / Uo[..., 0])
                bo = jnp.moveaxis(jnp.moveaxis(b_, 0, -1), 0, -1)
                return jnp.sum(_banded_solve_batched(Lo, Uo, bo, p) ** 2)

            # The sweep ``.solve`` runs off the kernel path (and on a
            # GPU under ``solver.pallas_kernel = False``): a second
            # reference with no custom rule, on the stored layout.
            # Its cotangents of the slots outside the matrix, constant
            # zeros of a factorization, mean nothing: masked.
            rows, slots = np.arange(Ny)[:, None], np.arange(p + 1)
            in_l = (rows - p + slots[:-1] >= 0)[..., None, None]
            in_u = (rows + slots < Ny)[..., None, None]

            def f_mode_inner(L_, U_, b_, in_l=in_l, in_u=in_u):
                L_, U_ = L_ * in_l, U_ * in_u
                Uu = U_.at[:, 0].set(1.0 / U_[:, 0])
                return jnp.sum(_banded_solve_mode_inner(L_, Uu, b_) ** 2)

            gk = jax.grad(f_kernel, argnums=(0, 1, 2))(Li, Ui, b)
            for oracle in (f_portable, f_mode_inner):
                go = jax.grad(oracle, argnums=(0, 1, 2))(Li, Ui, b)
                for name, a, o in zip(("L", "U", "b"), gk, go, strict=True):
                    (
                        assert_allclose(
                            np.asarray(a), np.asarray(o), atol=1e-11, rtol=1e-9
                        ),
                        f"d/d{name} at p={p} ({oracle.__name__})",
                    )

            # Finite differences, one in-band slot per stored array.
            eps = 1e-6
            for arr_i, arr, i, d in (
                (0, Li, 2, p - 1),  # L: first sub-diagonal, always in band
                (1, Ui, 2, 1),  # U: first super-diagonal
                (1, Ui, 2, 0),  # U: the reciprocated diagonal slot
            ):

                def shift(
                    v, arr=arr, arr_i=arr_i, i=i, d=d, Li=Li, Ui=Ui, b=b
                ):
                    args = [Li, Ui, b]
                    args[arr_i] = arr.at[i, d, 0, 0].add(v)
                    return float(f_kernel(*args))

                fd = (shift(eps) - shift(-eps)) / (2 * eps)
                ad = float(gk[arr_i][i, d, 0, 0])
                assert abs(fd) > 1e-8, (
                    f"slot ({i}, {d}) of {'LU'[arr_i]} is structurally "
                    f"zero at p={p}: the check would pass vacuously"
                )
                (
                    assert_allclose(fd, ad, rtol=1e-5),
                    (f"d/d{'LU'[arr_i]}[{i},{d}] at p={p}"),
                )
    finally:
        jax.set_mesh(orig_mesh)


def test_pallas_cuda_lowering() -> None:
    """The Triton kernel lowers for the GPU target (compile-only).

    Lowers ``_pallas_banded_solve(interpret=False)`` for ``cuda`` and
    asserts a Triton custom call is produced.  This compile stage
    rejects f64 TMA, non-power-of-two block loads, value slices,
    reversal and scan ``xs``, none of which the mode-tiled
    ``fori_loop`` kernel uses.  Triton IR generation needs no GPU, so
    this runs on any CPU-only machine and guards a class of errors
    otherwise seen only on a GPU.  ``Ny`` and ``p`` are
    deliberately non-powers-of-two (the band axes), and the
    ``(bm0, bm1) = (2, 32)`` tile (the default, set explicitly here)
    does not divide ``(Nkz, Nkx)``, so the kernel zero-pads the plane up to
    whole tiles; this guards the padded-plane lowering.  The factors are in
    the kernel's mode-inner layout; the Explicit mesh is cleared (module
    docstring) and the lowering runs under an abstract H100 mesh
    (:func:`_abstract_gpu_mesh`) so Triton can resolve the target GPU.

    Both sweeps are lowered: the forward one and the transposed one
    that backs the ``custom_vjp``, a distinct lowering (two output refs
    and its own window recurrence), not a variant of the first.

    ``p`` is a **static loop bound** in the kernel, so every band width
    a caller can produce needs its own lowering: ``p = 3`` for a typical
    geometry band and ``p = 11`` for a wide one.  No solver
    configuration needs 11 (every geometry is at ``fd_order`` under both
    ``res.consistent_imm`` settings); it stays as backend capability
    coverage."""
    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    Ny, k = 17, 2  # non-power-of-two
    orig_mesh = sharding.mesh
    orig_bm = (params.solver.pallas_block_m0, params.solver.pallas_block_m1)
    params.solver.pallas_block_m0 = 2
    params.solver.pallas_block_m1 = 32
    jax.set_mesh(None)
    try:
        for p in (3, 11):  # typical band, wide band
            A = _make_random_banded(Ny, p, seed=1)
            Li, Ui = _mode_inner_factors(
                *_banded_factor(
                    _banded_from_dense(_tile_modes(A, Nkz, Nkx), p)
                )
            )
            b = jnp.zeros((Ny, k, Nkz, Nkx))  # mode-inner RHS

            def solve(L: jnp.ndarray, U: jnp.ndarray, b: jnp.ndarray, p=p):
                return _pallas_banded_solve(L, U, b, p, interpret=False)

            def solve_t(L: jnp.ndarray, U: jnp.ndarray, c: jnp.ndarray, p=p):
                return _transposed_solve(L, U, c, p, interpret=False)

            for name, fn in (("fwd", solve), ("transposed", solve_t)):
                with jax.sharding.use_abstract_mesh(
                    _abstract_gpu_mesh((1,), ("x",))
                ):
                    lowered = (
                        jax.jit(fn)
                        .trace(Li, Ui, b)
                        .lower(lowering_platforms=("cuda",))
                    )
                assert "triton" in lowered.as_text().lower(), f"{name} p={p}"
    finally:
        jax.set_mesh(orig_mesh)
        params.solver.pallas_block_m0 = orig_bm[0]
        params.solver.pallas_block_m1 = orig_bm[1]


def test_pallas_cuda_lowering_sharded_solve() -> None:
    """The full ``.solve`` shard_map region lowers for cuda (no GPU).

    Forces the Pallas-kernel branch (``solvers._force_kernel_path``) so
    tracing on CPU reaches ``pallas_call`` *inside* the ``.solve``
    ``shard_map`` -- the composition ``test_pallas_cuda_lowering`` above
    cannot cover (it calls the kernel standalone), and where trace-time
    rules differ on the kernel path only, which no CPU run of the
    solver reaches: under shard_map's default ``check_vma=True`` the
    kernel's ``ShapeDtypeStruct`` out-shape must carry a
    ``manual_axis_type`` or tracing raises, so ``.solve`` opts out
    (its ``check_vma=False`` comment says why).  This guards the
    composition end to end -- stored pre-padded factors, complex re/im
    split, Explicit-mesh shard_map wiring.

    Because ``.solve``'s ``shard_map`` binds ``mesh=sharding.mesh``,
    the abstract H100 device that lets Triton lower without a GPU
    (see :func:`_abstract_gpu_mesh`) must live *inside* that mesh:
    ``sharding.mesh`` is swapped to the matching abstract GPU mesh for
    the lowering (shard_map also requires the context mesh to match its
    own), and restored afterwards.  The operator is built on the real
    Explicit mesh first, so its stored factors keep their concrete
    sharding.
    """
    import dnsjax.solvers as solvers_mod

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny = 4, 16
    A = _make_random_banded(Ny, p, seed=21)
    rng = np.random.default_rng(22)
    bc = rng.standard_normal(Ny) + 1j * rng.standard_normal(Ny)
    rhs = jnp.tile(jnp.asarray(bc)[:, None, None], (1, Nkz, Nkx))

    orig_mesh = sharding.mesh
    gpu_mesh = _abstract_gpu_mesh(
        orig_mesh.devices.shape, orig_mesh.axis_names
    )
    # The override must be set *before* the operator is built: the
    # stored factors are kernel-shaped only on the kernel path
    # (reciprocated diagonal, whole-tile plane -- ``_kernel_path``),
    # so building first would lower the kernel against CPU storage.
    solvers_mod._force_kernel_path = True
    try:
        op = _pallas_op_from_dense(A, p, Nkz, Nkx)
        sharding.mesh = gpu_mesh
        with jax.sharding.use_abstract_mesh(gpu_mesh):
            lowered = (
                jax.jit(lambda r: op.solve(r))
                .trace(rhs)
                .lower(lowering_platforms=("cuda",))
            )
        assert "triton" in lowered.as_text().lower()
    finally:
        sharding.mesh = orig_mesh
        solvers_mod._force_kernel_path = False


def test_pallas_adjoint_composes_in_solve() -> None:
    """The adjoint works *through* ``.solve``, not only standalone.

    ``test_pallas_adjoint_matches_portable_sweep`` checks the rule's
    numbers, but it calls the kernel directly -- and on CPU every
    end-to-end gradient takes the portable sweep, so nothing else
    exercises the ``custom_vjp`` in the shape production uses it:
    inside ``.solve``'s ``shard_map``, with the backward pass adding a
    *second* ``pallas_call`` to that region.  This forces the kernel
    branch and runs both sweeps in interpret mode
    (``solvers._force_interpret``), so the whole composition
    executes on CPU, and finite-differences the result.

    It is an execution check rather than a lowering one on purpose:
    ``shard_map``'s transpose compares cotangent *shardings*, and
    against the abstract GPU mesh the other cuda guards use they do not
    compare equal -- so the differentiated region cannot be lowered
    here at all.  The forward region's cuda lowering
    (``test_pallas_cuda_lowering_sharded_solve``) and the transposed
    kernel's (``test_pallas_cuda_lowering``) are checked separately;
    what stays unverified until a GPU runs
    ``lab/scripts/diagnostics/grad_probe.py --dist.platform cuda`` is
    Triton's real lowering of the two together.
    """
    import dnsjax.solvers as solvers_mod

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny = 4, 16
    A = _make_random_banded(Ny, p, seed=31)
    rng = np.random.default_rng(32)
    rhs = jnp.asarray(rng.standard_normal((Ny, Nkz, Nkx)))

    solvers_mod._force_kernel_path = True
    solvers_mod._force_interpret = True
    try:
        op = _pallas_op_from_dense(A, p, Nkz, Nkx)

        def energy(r):
            return jnp.sum(op.solve(r) ** 2)

        grad = jax.grad(energy)(rhs)
        eps = 1e-6
        for idx in ((3, 1, 0), (11, 0, 1)):
            direction = jnp.zeros_like(rhs).at[idx].set(1.0)
            fd = float(
                energy(rhs + eps * direction) - energy(rhs - eps * direction)
            ) / (2 * eps)
            ad = float(grad[idx])
            assert abs(fd) > 1e-8, f"entry {idx} has no sensitivity"
            assert_allclose(fd, ad, rtol=1e-6), f"d/db{idx}"
    finally:
        solvers_mod._force_kernel_path = False
        solvers_mod._force_interpret = False


def test_pallas_stacked_operators() -> None:
    """A stacked Pallas operator solves each component with its factors.

    On both paths, whose stored family axes differ
    (:func:`~dnsjax.solvers._family_axis`): the CPU sweep, and the
    kernel in interpret mode (``solvers._force_kernel_path`` and
    ``_force_interpret``, set before the operator is built), each for
    both ``component_axis`` layouts.
    """
    import dnsjax.solvers as solvers_mod

    Nkz, Nkx = params.res.nz - 1, params.res.nx // 2
    p, Ny = 4, 16
    As = [_make_random_banded(Ny, p, seed=s) for s in (1, 2, 3)]
    rng = np.random.default_rng(11)
    bs = [rng.standard_normal(Ny) for _ in range(3)]
    cols = [jnp.tile(jnp.asarray(b)[:, None, None], (1, Nkz, Nkx)) for b in bs]
    refs = [np.linalg.solve(A, b) for A, b in zip(As, bs, strict=True)]
    for kernel in (False, True):
        solvers_mod._force_kernel_path = kernel
        solvers_mod._force_interpret = kernel
        try:
            stk = _stack_pallas_operators(
                *[_pallas_op_from_dense(A, p, Nkz, Nkx) for A in As]
            )
            for ca in (0, 1):
                X = np.asarray(
                    stk.solve(jnp.stack(cols, axis=ca), component_axis=ca)
                )
                for c in range(3):
                    x = X[c] if ca == 0 else X[:, c]
                    assert_allclose(
                        x[:, 0, 0],
                        refs[c],
                        atol=1e-9,
                        rtol=1e-9,
                        err_msg=f"kernel={kernel} component_axis={ca} c={c}",
                    )
        finally:
            solvers_mod._force_kernel_path = False
            solvers_mod._force_interpret = False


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
    stk = _build_pallas_operator(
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
        op = _build_pallas_operator(bands, "trim")
        got = (
            op.L.shape[-3],
            op.L_end.shape[0],
            op.U.shape[-3] - 1,
            op.U_end.shape[0],
        )
        assert got == shape, (got, shape)
        assert op.half_bandwidth == p
        whole = _stack_pallas_operators(
            *[
                PerModeBandedPallasOperator.from_mode_inner_factors(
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
        again = jax.jit(_factor_pallas_operator)(bands, op)
        for a, r in zip(
            jax.tree.leaves(again), jax.tree.leaves(op), strict=True
        ):
            assert_allclose(np.asarray(a), np.asarray(r), rtol=1e-14)


def test_build_pallas_operator_checks() -> None:
    """``_build_pallas_operator``'s health checks.

    A healthy operator builds a working Pallas operator; a no-pivot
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

    op = _build_pallas_operator([band], "auto")
    assert isinstance(op, PerModeBandedPallasOperator)
    assert_allclose(np.asarray(op.solve(rhs))[:, 0, 0], ref, atol=1e-9)

    # Zero leading pivot: the no-pivot LU breaks down (non-finite
    # factors) -> hard error.
    A_bad = _make_random_banded(Ny, p, seed=0)
    A_bad[0, 0] = 0.0
    band_bad = _banded_from_dense(_tile_modes(A_bad, Nkz, Nkx), p)
    try:
        _build_pallas_operator([band_bad], "breakdown")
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
        _build_pallas_operator([band_grow], "growth")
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
        _build_pallas_operator(
            [_banded_from_dense(jnp.asarray(modes), p)], "mode"
        )
    except RuntimeError as err:
        assert "unstable" in str(err)
    else:
        raise AssertionError("one mode's element growth did not raise")

    # Residual above tolerance with benign growth (tolerance squeezed
    # below any attainable float64 residual): the ill-conditioning
    # notice is printed and a working Pallas operator is still built.
    tol0 = params.solver.pallas_stability_tol
    params.solver.pallas_stability_tol = 1e-300
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            op_cond = _build_pallas_operator([band], "cond")
    finally:
        params.solver.pallas_stability_tol = tol0
    assert isinstance(op_cond, PerModeBandedPallasOperator)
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
