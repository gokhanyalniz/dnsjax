r"""Unit tests for the cylindrical geometry operators.

Tests cover:

1. Radial CGL grid: rigged-CGL (g=1, default) vs half-CGL (g=0)
   innermost-point formula, ~2x r_0 ratio, and the g=0 closed form.
2. Parity-reduced FD matrices vs full auxiliary grid reference.
3. Pallas band-vs-dense parity (banded storage == ``banded(dense)``,
   no-pivot banded solve == dense solve) for ``Lk``/``Hk`` and the two
   ``res.consistent_imm`` operators -- also the guard on the
   parity-reduced builders' use of the shared
   ``solvers._assemble_banded_operator`` helpers.
4. ``dnsjax.analysis`` rebuilds the same parity-reduced radial ``D1``
   the solver uses.
5. The pipe's wall-normal FD storage: ``D1_pos`` / ``A_base_pos`` are
   ``YMatrix`` (GEMM or stencil, ``solver.wall_normal_matvec``), the
   stored ghosts are the full ghosts' nonzero corner with exact zeros
   outside it, and ``_parity_y_matvec`` equals the explicit even/odd
   matrices on both paths, in all three layouts.
6. ``to_solver_basis``/``from_solver_basis`` round-trip across the
   physical/solver component-basis boundary (``__main__``).
7. ``column_differences`` of single mode columns -- a kick's
   contribution to the carried spin-quad differences -- equals the
   field map's at the same modes.
8. Composite and full-disc integration weights on the radial CGL grid.
9. ``interpolate_to_axis``: polynomial exactness, parity paths,
   multi-dimensional/complex inputs.
10. Centreline mean axial velocity stays near the laminar value 1
    while a small random perturbation is stepped.

What a step does with these operators: ``test_dense_step.py``.

Run as a script via ``uv run python tests/test_cylindrical.py``.
"""

from __future__ import annotations

import sys

# Select the JAX backend from --dist.platform (default cpu) before the
# geometry import below builds sharding.  --dist.platform cuda runs the
# Pallas band-vs-dense parity on a GPU.
from dnsjax.bootstrap import (
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import (
    Parameters,
    padded_res,
    params,
    update_parameters,
)

sys.stdout.reconfigure(line_buffering=True)

configure_jax_platform(platform_from_argv())

update_parameters(
    Parameters(
        phys={"system": "pipe"},
        res={
            "nx": 4,
            "ny": 16,
            "nz": 4,
            "fd_order": 4,
            "double_precision": True,
        },
    )
)
padded_res.set_padded_resolution(params)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

from dnsjax.fd import (  # noqa: E402
    build_diff_matrices,
    build_integration_weights,
)
from dnsjax.flows.wall_bounded.pipe import flow as pipe_flow  # noqa: E402
from dnsjax.geometries.wall_bounded._cylindrical_primitive_imm import (  # noqa: E402
    _build_Lk_band_gpu,
    _build_Lk_dense_gpu,
)
from dnsjax.geometries.wall_bounded.cylindrical import (  # noqa: E402
    _build_A_base,
    _build_Hk_band_gpu,
    _build_Hk_dense_gpu,
    _build_Lv_dir_band_gpu,
    _build_Lv_dir_dense_gpu,
    _hk_vw_bands,
    _hk_vw_dense_mats,
    _parity_y_matvec,
    build_parity_reduced_matrices,
    build_radial_cgl_grid,
    extract_mean_mode,
    fourier,
    from_solver_basis,
    interpolate_to_axis,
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

# Group A: Grid and FD matrices


def test_radial_cgl_grid_rigged_vs_half() -> None:
    """Radial CGL grid: rigged (g=1, default) vs half-CGL (g=0)."""
    for Nr in [8, 16, 32]:
        # g = 0 reproduces the direct half-CGL expression bit-exactly
        # (identical formula: even auxiliary total 2 Nr).
        direct = -jnp.cos(
            jnp.arange(2 * Nr, dtype=jnp.float64) * jnp.pi / (2 * Nr - 1)
        )[Nr:]
        assert np.array_equal(
            np.asarray(build_radial_cgl_grid(Nr, axis_gap=0)),
            np.asarray(direct),
        ), f"Nr={Nr}: g=0 != direct half-CGL expression"

        for g in (0, 1):
            rs = np.asarray(build_radial_cgl_grid(Nr, g))
            assert rs.shape == (Nr,), f"g={g}: wrong shape {rs.shape}"
            assert np.all(rs > 0), f"Nr={Nr}, g={g}: non-positive"
            assert np.all(np.diff(rs) > 0), f"g={g}: not increasing"
            assert_allclose(rs[-1], 1.0, atol=1e-14)
            # Innermost point r_0 = sin(pi (g+1) / (2 (2 Nr + g - 1))).
            r0 = np.sin(np.pi * (g + 1) / (2 * (2 * Nr + g - 1)))
            assert_allclose(rs[0], r0, atol=1e-14, err_msg=f"g={g} r0")

        # Rigged r0 is ~2x the half-CGL r0 (the cnab2 CFL relief);
        # the ratio approaches 2 from below as Nr grows.
        r0_half = np.asarray(build_radial_cgl_grid(Nr, 0))[0]
        r0_rig = np.asarray(build_radial_cgl_grid(Nr, 1))[0]
        assert 1.8 < r0_rig / r0_half < 2.0, f"Nr={Nr}: ratio"

    # The default axis_gap is 1 (rigged-CGL).
    assert np.array_equal(
        np.asarray(build_radial_cgl_grid(16)),
        np.asarray(build_radial_cgl_grid(16, axis_gap=1)),
    )


def test_parity_reduced_matrices_vs_full_grid() -> None:
    """Parity-reduced matrices match the full auxiliary grid."""
    Nr = params.res.ny
    p = params.res.fd_order
    rs = build_radial_cgl_grid(Nr)

    D1_even, D2_even, D1_odd, D2_odd, D1_pos, D2_pos = (
        build_parity_reduced_matrices(rs, p)
    )

    # Reference: build full auxiliary grid explicitly.
    aux_grid = jnp.concatenate([-rs[::-1], rs])
    D1_full, D2_full = build_diff_matrices(aux_grid, p)

    D1_full_np = np.asarray(D1_full)
    D2_full_np = np.asarray(D2_full)

    D1_pos_ref = D1_full_np[Nr:, Nr:]
    D1_ghost_flipped = D1_full_np[Nr:, :Nr][:, ::-1]
    D2_pos_ref = D2_full_np[Nr:, Nr:]
    D2_ghost_flipped = D2_full_np[Nr:, :Nr][:, ::-1]

    assert_allclose(
        np.asarray(D1_pos),
        D1_pos_ref,
        atol=1e-14,
        err_msg="D1_pos mismatch",
    )
    assert_allclose(
        np.asarray(D2_pos),
        D2_pos_ref,
        atol=1e-14,
        err_msg="D2_pos mismatch",
    )
    assert_allclose(
        np.asarray(D1_even),
        D1_pos_ref + D1_ghost_flipped,
        atol=1e-14,
        err_msg="D1_even mismatch",
    )
    assert_allclose(
        np.asarray(D1_odd),
        D1_pos_ref - D1_ghost_flipped,
        atol=1e-14,
        err_msg="D1_odd mismatch",
    )
    assert_allclose(
        np.asarray(D2_even),
        D2_pos_ref + D2_ghost_flipped,
        atol=1e-14,
        err_msg="D2_even mismatch",
    )
    assert_allclose(
        np.asarray(D2_odd),
        D2_pos_ref - D2_ghost_flipped,
        atol=1e-14,
        err_msg="D2_odd mismatch",
    )


# Group B: Operators


def test_pallas_vs_dense_on_cylindrical_operators() -> None:
    r"""The banded Pallas operator matches the dense solver (cylindrical).

    ``PerModeBandedPallasOperator`` against ``DenseJAXSolver`` on
    Lk/Hk_plus/Hk_minus/Hk_z and the ``res.consistent_imm`` operators,
    guarding the parity-reduced band assembly
    (``_build_{Lk,Hk}_band_gpu``, on the shared
    ``solvers._assemble_banded_operator``): the banded operator equals
    ``banded(dense)`` exactly, and the no-pivot banded sweep reproduces
    the dense solve on a complex RHS.
    """
    Nr = params.res.ny
    p = params.res.fd_order

    m_s = fourier.m[0, ..., None]
    kz2 = fourier.kz2[0, ..., None]
    mean_mask = fourier.mean_mask[0, ..., None]
    m_is_even_s = fourier.m_is_even[0, ..., None]
    m_is_even_p = m_is_even_s
    m_is_even_v = 1.0 - m_is_even_s

    m_sq = m_s**2
    m_plus_1_sq = (m_s + 1) ** 2
    m_minus_1_sq = (m_s - 1) ** 2

    dt = params.step.dt
    c = params.step.implicitness
    nu = 1.0 / params.phys.re

    A_even = pipe_flow.A_base_even
    A_odd = pipe_flow.A_base_odd
    inv_r2 = pipe_flow.inv_r2
    D1_wall = pipe_flow.D1_wall.ravel()
    band_even = _banded_from_dense(A_even, p)
    band_odd = _banded_from_dense(A_odd, p)

    Nm = params.res.nz - 1
    Nkz = params.res.nx // 2
    rng = np.random.default_rng(71)
    b = rng.standard_normal((Nr, Nm, Nkz)) + 1j * rng.standard_normal(
        (Nr, Nm, Nkz)
    )
    rhs = jax.device_put(jnp.asarray(b), sharding.spec_scalar_shard)

    to_band = jax.vmap(jax.vmap(lambda A: _banded_from_dense(A, p)))

    def _check(label: str, band: jax.Array, full: jax.Array) -> None:
        assert_allclose(
            np.asarray(band),
            np.asarray(to_band(full)),
            atol=1e-12,
            err_msg=f"{label} assembly",
        )
        pallas = PerModeBandedPallasOperator.from_banded_factors(
            *_banded_factor(band)
        )
        dense = DenseJAXSolver(full)
        assert_allclose(
            np.asarray(pallas.solve(rhs)),
            np.asarray(dense.solve(rhs)),
            atol=1e-9,
            rtol=1e-9,
            err_msg=label,
        )

    _check(
        "Lk",
        _build_Lk_band_gpu(
            D1_wall,
            band_even,
            band_odd,
            m_is_even_p,
            m_sq,
            inv_r2,
            kz2,
            mean_mask,
            p,
        ),
        _build_Lk_dense_gpu(
            D1_wall,
            A_even,
            A_odd,
            m_is_even_p,
            m_sq,
            inv_r2,
            kz2,
            mean_mask,
        ),
    )
    for label, meff2, parity in [
        ("Hk_plus", m_plus_1_sq, m_is_even_v),
        ("Hk_minus", m_minus_1_sq, m_is_even_v),
        ("Hk_z", m_sq, m_is_even_p),
    ]:
        _check(
            label,
            _build_Hk_band_gpu(
                band_even,
                band_odd,
                parity,
                meff2,
                inv_r2,
                kz2,
                dt,
                c,
                nu,
                p,
            ),
            _build_Hk_dense_gpu(
                A_even,
                A_odd,
                parity,
                meff2,
                inv_r2,
                kz2,
                dt,
                c,
                nu,
            ),
        )

    # ``res.consistent_imm``: the dt-free Dirichlet recovery
    # L_v,mod on the velocity parity.  Its (D1 + 1/r) correction has to
    # come out of the *same* band as A_base -- the dense twin carries
    # the untruncated operator, so a band that lost an entry shows up
    # in the solve comparison.
    D1_even, _, D1_odd, _, _, _ = build_parity_reduced_matrices(
        pipe_flow.rs, p
    )
    _check(
        "Lv_dir",
        _build_Lv_dir_band_gpu(
            D1_even,
            D1_odd,
            band_even,
            band_odd,
            m_is_even_v,
            m_sq,
            pipe_flow.inv_r,
            inv_r2,
            kz2,
            mean_mask,
            p,
        ),
        _build_Lv_dir_dense_gpu(
            D1_even,
            D1_odd,
            A_even,
            A_odd,
            m_is_even_v,
            m_sq,
            pipe_flow.inv_r,
            inv_r2,
            kz2,
            mean_mask,
        ),
    )
    # The two-family spin pair, including the minus family's spliced
    # mean plane (the one structurally new banded-data pattern).
    for slot, (band, full) in enumerate(
        zip(
            _hk_vw_bands(dt, fourier, pipe_flow),
            _hk_vw_dense_mats(dt, fourier, pipe_flow),
            strict=True,
        )
    ):
        _check(f"Hk_vw[{slot}]", band, full)


def test_analysis_radial_d1_matches_the_solver() -> None:
    r"""``dnsjax.analysis`` rebuilds the solver's own radial `$D_1$` pair.

    The analysis package reconstructs the pipe's parity-reduced radial
    derivative from a snapshot's recorded parameters
    (``_core.parity_radial_d1``) and builds every exported operator --
    divergence, curl, gradient, enstrophy -- on it.  A disagreement
    with the solver fails *silently*: an exactly-solenoidal stepped
    state reads back as O(1) divergent and nothing raises.  This pins
    that ingredient, the one radial construction on each side;
    ``tests/test_snapshot_export.py`` pins the assembled divergence
    node-for-node against the solver's own.
    """
    from dnsjax.analysis._core import parity_radial_d1

    rs = np.asarray(build_radial_cgl_grid(24))
    for p in (4, 8):
        solver = build_parity_reduced_matrices(rs, p)
        mine = parity_radial_d1(rs, p)
        for got, want, label in (
            (mine[0], solver[0], "even"),
            (mine[1], solver[2], "odd"),
        ):
            assert_allclose(
                np.asarray(got),
                np.asarray(want),
                atol=1e-12,
                err_msg=f"D1_{label} fd_order={p}",
            )


# Group C: Solver basis


def test_pipe_fd_storage_and_parity_matvec_paths() -> None:
    r"""The pipe's FD storage, and ``_parity_y_matvec`` on both paths.

    The stored ghosts must be the full ghost matrices' nonzero corner
    with nothing but exact zeros outside it (the trim drops no entry),
    and the parity-reduced matvec -- GEMM and stencil alike, for a 3-d
    field and both 4-d layouts, with a random parity per mode -- must
    equal the explicit even/odd matrices.
    """
    p = params.res.fd_order
    rs = jnp.asarray(np.asarray(pipe_flow.rs))
    D1_even, D2_even, D1_odd, D2_odd, D1_pos, D2_pos = (
        build_parity_reduced_matrices(rs, p)
    )
    g, gc = pipe_flow.D1_ghost.shape
    assert pipe_flow.A_base_ghost.shape == (g, gc)
    for full in (np.asarray(D1_even - D1_pos), np.asarray(D2_even - D2_pos)):
        outside = full.copy()
        outside[:g, :gc] = 0.0
        assert not outside.any(), "the ghost trim dropped a nonzero entry"
    assert np.array_equal(
        np.asarray(pipe_flow.D1_ghost), np.asarray(D1_even - D1_pos)[:g, :gc]
    )
    assert np.array_equal(np.asarray(pipe_flow.D1_pos.dense), D1_pos)

    inv_r = 1.0 / rs
    cases = (
        ("D1", pipe_flow.D1_pos, pipe_flow.D1_ghost, D1_even, D1_odd),
        (
            "A_base",
            pipe_flow.A_base_pos,
            pipe_flow.A_base_ghost,
            _build_A_base(D1_even, D2_even, inv_r),
            _build_A_base(D1_odd, D2_odd, inv_r),
        ),
    )
    Nr, Nm, Nkz = params.res.ny, params.res.nz - 1, params.res.nx // 2
    rng = np.random.default_rng(23)
    even = rng.random(Nm) < 0.5
    sign = np.where(even, 1.0, -1.0)
    x3 = rng.standard_normal((Nr, Nm, Nkz)) + 1j * rng.standard_normal(
        (Nr, Nm, Nkz)
    )
    layouts = (
        (x3, sign[None, :, None], 0, "ij, jmz -> imz"),
        (
            np.stack([x3, 2 * x3, -x3]),
            sign[None, None, :, None],
            0,
            "ij, cjmz -> cimz",
        ),
        (
            np.stack([x3, 2 * x3, -x3], axis=1),
            sign[None, None, :, None],
            1,
            "ij, jcmz -> icmz",
        ),
    )
    try:
        for name, M_pos, M_ghost, M_even, M_odd in cases:
            for x, ps, axis, spec in layouts:
                pick = even.reshape(ps.shape)
                ref = np.where(
                    pick,
                    np.einsum(spec, np.asarray(M_even), x),
                    np.einsum(spec, np.asarray(M_odd), x),
                )
                for knob in ("dense", "banded"):
                    params.solver.wall_normal_matvec = knob
                    got = np.asarray(
                        _parity_y_matvec(
                            M_pos,
                            M_ghost,
                            jnp.asarray(x),
                            jnp.asarray(ps),
                            component_axis=axis,
                        )
                    )
                    err = np.abs(got - ref).max() / np.abs(ref).max()
                    assert err < 1e-12, (name, x.ndim, axis, knob, err)
    finally:
        params.solver.wall_normal_matvec = "auto"


def test_pm_basis_round_trip() -> None:
    r"""``to_solver_basis`` / ``from_solver_basis`` invert exactly.

    The pair is crossed once per state at the physical/solver boundary
    (``__main__``), so an inversion error would silently corrupt every
    snapshot, diagnostic and initial condition.  ``to_solver_basis``
    also appends the pass's carried slots (derived from the velocity),
    which ``from_solver_basis`` drops: the velocity round-trips exactly
    both ways.
    """
    from dnsjax.flows.wall_bounded.pipe import to_solver_basis

    Nm = params.res.nz - 1
    Nkz = params.res.nx // 2
    Nr = params.res.ny
    rng = np.random.default_rng(11)
    state = jnp.asarray(
        rng.standard_normal((3, Nr, Nm, Nkz))
        + 1j * rng.standard_normal((3, Nr, Nm, Nkz))
    )
    assert_allclose(
        np.asarray(from_solver_basis(to_solver_basis(state))),
        np.asarray(state),
        atol=1e-14,
        err_msg="phys->pm->phys",
    )
    assert_allclose(
        np.asarray(to_solver_basis(from_solver_basis(state))[:3]),
        np.asarray(state),
        atol=1e-14,
        err_msg="pm->phys->pm",
    )
    # u_z is untouched by the mixing.
    assert_allclose(
        np.asarray(to_solver_basis(state)[0]),
        np.asarray(state[0]),
        atol=0.0,
        err_msg="u_z must pass through",
    )


def test_column_differences_match_the_field_map() -> None:
    r"""Single mode columns move the carried differences as the field does.

    Anything that adds velocity columns to a pipe state (a forcing kick)
    must add their share of the two carried spin-quad differences as
    well: :func:`column_differences` over ``ModeColumns`` holding each
    column's `$m$` and `$k_z$`.  The map is linear, so per column it
    must equal :func:`kinematic_differences` of the whole field at that
    mode.
    """
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from dnsjax.geometries.wall_bounded._cylindrical_stepping import (
        ModeColumns,
        column_differences,
        kinematic_differences,
    )
    from dnsjax.harmonics import complex_harmonics, real_harmonics

    Nm = params.res.nz - 1
    Nkz = params.res.nx // 2
    Nr = params.res.ny
    rng = np.random.default_rng(13)
    field = jnp.asarray(
        rng.standard_normal((3, Nr, Nm, Nkz))
        + 1j * rng.standard_normal((3, Nr, Nm, Nkz))
    )
    whole = np.asarray(kinematic_differences(field, fourier, pipe_flow))
    pairs = [(1, 0), (2, 1), (0, 1), (Nm - 1, 1)]
    q2 = complex_harmonics(params.res.nz) * params.geo.m0
    q3 = real_harmonics(params.res.nx)
    m = np.array([float(q2[i2]) for i2, _ in pairs])
    kz = np.array([2.0 * np.pi * q3[i3] / params.geo.lx for _, i3 in pairs])
    rep = NamedSharding(sharding.mesh, P(None, None, None))

    def put(a: np.ndarray, dtype):
        return sharding.distribute(a.reshape(1, -1, 1).astype(dtype), rep)

    ftype = sharding.float_type
    columns = ModeColumns(
        m=put(m, ftype),
        kz=put(kz, ftype),
        kz2=put(kz**2, ftype),
        m_is_even=put((np.mod(m, 2) == 0).astype(float), ftype),
        mean_mask=put(np.zeros_like(m, dtype=bool), bool),
    )
    cols = jnp.stack([field[:, :, i2, i3] for i2, i3 in pairs])
    got = np.asarray(column_differences(cols, columns, pipe_flow))
    for k, (i2, i3) in enumerate(pairs):
        assert_allclose(
            got[k],
            whole[:, :, i2, i3],
            rtol=1e-13,
            atol=1e-13 * float(np.abs(whole).max()),
            err_msg=f"column ({i2}, {i3})",
        )


# Group D: Integration


def test_cylindrical_integration_weights() -> None:
    """Radial CGL grid weights: composite sum + exactness, full disc."""
    p = params.res.fd_order
    for Nr in [8, 16, 32]:
        rs = build_radial_cgl_grid(Nr)
        rs_np = np.asarray(rs)
        w = build_integration_weights(rs, p=p)
        w_np = np.asarray(w)

        r_min = rs_np[0]
        interval_length = 1.0 - r_min
        assert_allclose(
            np.sum(w_np),
            interval_length,
            atol=1e-12,
            err_msg=f"Nr={Nr}: weight sum",
        )

        for d in range(p + 1):
            computed = float(np.dot(w_np, rs_np**d))
            exact = (1.0 - r_min ** (d + 1)) / (d + 1)
            assert_allclose(
                computed,
                exact,
                atol=1e-10,
                err_msg=f"Nr={Nr}, degree={d}",
            )

    # Full-disc radial quadrature, half- and rigged-CGL: y_weights
    # (even) and y_weights_odd (odd), the parity-specific spectral pair
    # of fd.cgl_radial_quadrature_weights, are BOTH strictly positive
    # and exact for the moments int r^d * r dr = 1/(d+2): even d via
    # y_weights, odd d via y_weights_odd.
    from dnsjax.geometries.wall_bounded.cylindrical import (
        build_cylindrical_grid,
    )

    for gt, g in (("half-cgl", 0), (None, 1)):
        _, _, _, _, yw, yw_odd, _ = build_cylindrical_grid(16, p, grid_type=gt)
        rs_g = np.asarray(build_radial_cgl_grid(16, g))
        we = np.asarray(yw)
        wo = np.asarray(yw_odd)
        assert np.all(we > 0), f"grid_type={gt}: negative y_weights"
        assert np.all(wo > 0), f"grid_type={gt}: negative y_weights_odd"
        assert_allclose(float(we.sum()), 0.5, atol=1e-12)  # f=1 (even)
        assert_allclose(float(we @ rs_g**2), 0.25, atol=1e-12)  # r^2
        assert_allclose(float(wo @ rs_g), 1.0 / 3.0, atol=1e-12)  # r odd
        assert_allclose(
            float(wo @ rs_g**3),
            0.2,
            atol=1e-12,  # r^3 (odd)
        )
        # Spectral on a smooth integrand (vs fd_order for a composite).
        fine = np.linspace(0.0, 1.0, 2_000_001)
        ref = float(np.trapezoid(np.cos(2.0 * fine) * fine, fine))
        assert abs(float(we @ np.cos(2.0 * rs_g)) - ref) < 1e-10


# Group E: Centreline (r = 0) interpolation


def test_interpolate_to_axis_polynomials() -> None:
    """Axis (r = 0) evaluation is exact for polynomials.

    Both the one-sided Fornberg path and the spectral
    parity-constrained even path.
    """
    Nr = 16
    rs = np.asarray(build_radial_cgl_grid(Nr))
    order = params.res.fd_order

    # One-sided: exact for degree <= order.
    for d in range(order + 1):
        val = float(interpolate_to_axis(jnp.asarray(rs**d), rs))
        exact = 1.0 if d == 0 else 0.0
        assert_allclose(val, exact, atol=1e-11, err_msg=f"deg {d}")

    # The pipe base-flow profile 1 - r^2 has centreline value 1
    # (quadratic: exact one-sided and via the even path).
    prof = jnp.asarray(1.0 - rs**2)
    assert_allclose(float(interpolate_to_axis(prof, rs)), 1.0, atol=1e-12)
    assert_allclose(
        float(interpolate_to_axis(prof, rs, parity="even")),
        1.0,
        atol=1e-12,
    )

    # Even path on a detected CGL grid: the exact parity-constrained
    # fit in x = r^2 -- exact for even polynomials up to the full
    # degree 2 * (Nr - 1), far past the local rule's 2 * order.
    for d2 in (2 * order, 2 * (Nr - 1)):
        val = float(
            interpolate_to_axis(jnp.asarray(rs**d2), rs, parity="even")
        )
        assert_allclose(val, 0.0, atol=1e-11, err_msg=f"even r^{d2}")

    # Odd parity: identically zero on the axis.
    v = interpolate_to_axis(jnp.asarray(rs**3), rs, parity="odd")
    assert float(v) == 0.0

    try:
        interpolate_to_axis(prof, rs, parity="both")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown parity accepted")


def test_interpolate_to_axis_even_superconvergence() -> None:
    """Even-parity path (spectral in r^2 on CGL) beats one-sided."""
    Nr = 16
    rs = np.asarray(build_radial_cgl_grid(Nr))
    f = jnp.asarray(np.exp(-(rs**2)))  # even, f(0) = 1
    err_even = abs(float(interpolate_to_axis(f, rs, parity="even")) - 1.0)
    err_side = abs(float(interpolate_to_axis(f, rs)) - 1.0)
    assert err_even < 1e-12, f"even-path error {err_even:.3e}"
    assert err_side < 5e-3, f"one-sided error {err_side:.3e}"
    assert err_even < err_side


def test_interpolate_to_axis_multidim() -> None:
    """Any radial-axis position; complex data; matches manual dot."""
    from dnsjax.fd import fornberg_weights

    Nr = 16
    rs = np.asarray(build_radial_cgl_grid(Nr))
    rng = np.random.default_rng(7)
    a = rng.standard_normal((Nr, 3, 5)) + 1j * rng.standard_normal((Nr, 3, 5))
    v0 = np.asarray(interpolate_to_axis(jnp.asarray(a), rs, axis=0))
    assert v0.shape == (3, 5)
    v1 = np.asarray(
        interpolate_to_axis(jnp.asarray(np.moveaxis(a, 0, 1)), rs, axis=1)
    )
    assert_allclose(v1, v0, atol=1e-13)

    # Manual reference: interpolation weights on the innermost
    # order + 1 points.
    n = params.res.fd_order + 1
    w = fornberg_weights(0.0, rs[:n], 0)[:, 0]
    ref = np.tensordot(w, a[:n], axes=(0, 0))
    assert_allclose(v0, ref, atol=1e-13)


def test_axis_extrapolation_weights_shared_leaf() -> None:
    """``interpolate_to_axis`` and its JAX-free leaf agree on the axis.

    ``fd.axis_extrapolation_weights`` (the same spectral even weights
    behind the rigged completion) gives the same even-parity axis
    value; the spectral path is gated to detected CGL grids.
    """
    from dnsjax.fd import axis_extrapolation_weights, tanh_one_sided_grid

    Nr = 16
    rs = np.asarray(build_radial_cgl_grid(Nr))
    order = params.res.fd_order
    f = np.cos(0.7 * rs**2) + 0.2 * rs**2  # even in r
    via_leaf = float(axis_extrapolation_weights(rs, order, "even") @ f)
    via_interp = float(interpolate_to_axis(jnp.asarray(f), rs, parity="even"))
    assert_allclose(via_leaf, via_interp, atol=1e-13)
    # Odd parity: the leaf returns all-zero weights (f(0) = 0).
    assert np.all(axis_extrapolation_weights(rs, order, "odd") == 0.0)
    # CGL even path is the full-grid spectral fit (all weights live);
    # on a non-CGL (tanh) grid it stays on the local order + 1
    # stencil (a full-order global fit is ill-conditioned there).
    w_cgl = axis_extrapolation_weights(rs, order, "even")
    assert np.count_nonzero(w_cgl) == Nr
    rt = np.asarray(tanh_one_sided_grid(Nr, 2.0))
    wt = axis_extrapolation_weights(rt, order, "even")
    assert np.count_nonzero(wt) <= order + 1


def test_centerline_mean_axial_velocity() -> None:
    """Centreline mean axial velocity stays laminar while stepping.

    Steps a small random perturbation (iterative-cn) and interpolates
    the axially+azimuthally averaged axial velocity (base flow +
    mean-mode ``u_z`` perturbation, an even profile) to the missing
    ``r = 0`` point: it must stay near the laminar centreline value
    ``U_z(0) = 1`` while the perturbation is small.
    """
    from dnsjax.flows.wall_bounded.pipe import (
        predict_and_fully_correct,
        to_solver_basis,
    )
    from dnsjax.ic.random_field import generate_random_state

    amp = 1e-3
    # ICs are built in physical components; the stepper works in the
    # solver basis (``__main__`` performs this same single crossing).
    state = to_solver_basis(generate_random_state(amp, 0.4, 0.4, 0.14, 3))
    rs = np.asarray(pipe_flow.rs)

    def centreline(s) -> float:
        mean_uz = jnp.real(extract_mean_mode(s)[0])
        profile = pipe_flow.base_flow[0, :, 0, 0] + mean_uz
        return float(interpolate_to_axis(profile, rs, parity="even"))

    tol = 10.0 * amp
    v0 = centreline(state)
    assert abs(v0 - 1.0) < tol, f"t=0 centreline {v0}"
    for _ in range(20):
        # predict_and_fully_correct donates its argument; the loop
        # rebinds state, so nothing reuses the donated buffer.
        state, err, *_ = predict_and_fully_correct(state)
        assert float(err) < params.step.corrector_tolerance, (
            f"corrector not converged (err {float(err):.3e})"
        )
    v1 = centreline(state)
    assert abs(v1 - 1.0) < tol, f"t=0.2 centreline {v1}"


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
