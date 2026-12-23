r"""Unit tests for the annular (Taylor-Couette) geometry operators.

Tests cover:

1. Annular grid properties (spans ``[r1, r2]``, monotone, endpoints).
2. The annulus's FD matrices (``D1``, ``D2``, ``A_base``) give the same
   product on the stencil and the GEMM path, in every layout.
3. Pallas band-vs-dense parity for `$L_k$`, the three `$H_k$`
   operators and the two ``res.consistent_imm`` ones
   (`$L_{v,\mathrm{mod}}$` and the `$(\Phi, \omega_r)$` pair):
   banded storage == ``banded(dense)``, no-pivot banded solve ==
   dense solve.
4. Circular-Couette coefficients `$A_0$`, `$B_0$` vs the per-case
   reference forms and wall values.
5. Affine-mapped Clenshaw-Curtis integration weights (spectral) with
   the radial Jacobian on ``[r1, r2]``.
6. A custom ``geo.wall_grid`` file: its nodes, a file out of order
   refused, and the composite rule it takes instead.

What a step does with these operators: ``test_dense_step.py``.

Run as a script via ``uv run python tests/test_annular.py``.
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
    derived_params,
    params,
    update_parameters,
)

sys.stdout.reconfigure(line_buffering=True)

configure_jax_platform(platform_from_argv())

# Case 1 (inner-driven): re1 = 100, re2 = 0, eta = 0.5 -> r1 = 1, r2 = 2.
update_parameters(
    Parameters(
        phys={"system": "taylor-couette", "re1": 100.0, "re2": 0.0},
        geo={"eta": 0.5},
        res={
            "nx": 4,
            "ny": 16,
            "nz": 4,
            "fd_order": 4,
            "double_precision": True,
        },
    )
)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

from dnsjax.fd import matrix_half_bandwidth  # noqa: E402
from dnsjax.flows.wall_bounded.taylor_couette import (  # noqa: E402
    flow as tc_flow,
)
from dnsjax.geometries.wall_bounded._annular_primitive_imm import (  # noqa: E402
    _build_Lk_band_gpu,
    _build_Lk_dense_gpu,
)
from dnsjax.geometries.wall_bounded._base import (  # noqa: E402
    _stencil_apply,
    apply_y_matrix,
)
from dnsjax.geometries.wall_bounded.annular import (  # noqa: E402
    _build_Hk_band_gpu,
    _build_Hk_dense_gpu,
    _build_Lv_dir_band_gpu,
    _build_Lv_dir_dense_gpu,
    _vw_meff2,
    build_annular_grid,
    fourier,
)
from dnsjax.sharding import sharding  # noqa: E402
from dnsjax.solvers import (  # noqa: E402
    DenseJAXSolver,
    PerModeBandedPallasOperator,
    _banded_factor,
    _banded_from_dense,
)

R1 = derived_params.r_inner
R2 = derived_params.r_outer


# ── helpers ──────────────────────────────────────────────────────────


# ── tests ────────────────────────────────────────────────────────────

# Group A: Grid


def test_annular_grid_properties() -> None:
    """Annular grid: spans [r1, r2], strictly increasing, endpoints."""
    for ny in [8, 16, 33]:
        rs, _, _, _, _ = build_annular_grid(ny, 4, r_inner=R1, r_outer=R2)
        rs_np = np.asarray(rs)
        assert rs_np.shape == (ny,), f"ny={ny}: wrong shape"
        assert_allclose(rs_np[0], R1, atol=1e-14, err_msg=f"ny={ny}: r[0]")
        assert_allclose(rs_np[-1], R2, atol=1e-14, err_msg=f"ny={ny}: r[-1]")
        assert np.all(np.diff(rs_np) > 0), f"ny={ny}: not increasing"


# Group B: Operators


def test_fd_matrices_stencil_matches_gemm() -> None:
    r"""The annulus's FD matrices: stencil and GEMM paths agree.

    ``D1``, ``D2`` and the fused ``A_base`` are ``YMatrix``; their
    stencil product equals the dense GEMM for a 3-d field and both 4-d
    layouts (component-leading and component-second).
    """
    Nr, Nm, Nkz = params.res.ny, params.res.nz - 1, params.res.nx // 2
    rng = np.random.default_rng(12)
    x3 = rng.standard_normal((Nr, Nm, Nkz)) + 1j * rng.standard_normal(
        (Nr, Nm, Nkz)
    )
    layouts = (
        (x3, 0),
        (np.stack([x3, -2 * x3, x3.conj()]), 0),
        (np.stack([x3, -2 * x3, x3.conj()], axis=1), 1),
    )
    for name in ("D1", "D2", "A_base"):
        Y = getattr(tc_flow, name)
        for x, axis in layouts:
            got = np.asarray(_stencil_apply(Y, jnp.asarray(x), axis))
            ref = np.asarray(apply_y_matrix(Y.dense, jnp.asarray(x), axis))
            err = np.abs(got - ref).max() / np.abs(ref).max()
            assert err < 1e-13, (name, x.ndim, axis, err)


def test_pallas_vs_dense_on_annular_operators() -> None:
    r"""The banded Pallas operator matches the dense solver (annular).

    ``PerModeBandedPallasOperator`` against ``DenseJAXSolver`` on
    Lk/Hk_plus/Hk_minus/Hk_z and the ``res.consistent_imm`` operators
    (`$L_{v,\mathrm{mod}}$` and the `$(\Phi, \omega_r)$` pair),
    validating the Pallas band assembly (``_build_{Lk,Hk}_band_gpu``):
    the banded operator equals ``banded(dense)`` exactly, and the
    no-pivot banded sweep (CPU pure-JAX path) reproduces the dense
    solve on a complex RHS.  Both flags share one direct-fit
    `$A_{\mathrm{base}}$` at the ``fd_order`` band, so there is a
    single variant.
    """
    Nr = params.res.ny

    m_s = fourier.m[0, ..., None]
    kz2_s = fourier.kz2[0, ..., None]
    mean_s = fourier.mean_mask[0, ..., None]
    m_sq = m_s**2
    m_plus_1_sq = (m_s + 1) ** 2
    m_minus_1_sq = (m_s - 1) ** 2

    dt = params.step.dt
    c = params.step.implicitness
    nu = 1.0 / params.phys.re

    D1 = tc_flow.D1.dense
    inv_r2 = tc_flow.inv_r2
    A_base = tc_flow.A_base.dense
    p = matrix_half_bandwidth(np.asarray(A_base), (0, -1))

    Nm = params.res.nz - 1
    Nkz = params.res.nx // 2
    rng = np.random.default_rng(71)
    b = rng.standard_normal((Nr, Nm, Nkz)) + 1j * rng.standard_normal(
        (Nr, Nm, Nkz)
    )
    rhs = jax.device_put(jnp.asarray(b), sharding.spec_scalar_shard)

    def _check(label: str, p: int, band: jax.Array, full: jax.Array) -> None:
        to_band = jax.vmap(jax.vmap(lambda A: _banded_from_dense(A, p)))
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
        f"Lk (p={p})",
        p,
        _build_Lk_band_gpu(D1, A_base, m_sq, inv_r2, kz2_s, mean_s, p),
        _build_Lk_dense_gpu(D1, A_base, m_sq, inv_r2, kz2_s, mean_s),
    )
    for label, meff2 in [
        ("Hk_plus", m_plus_1_sq),
        ("Hk_minus", m_minus_1_sq),
        ("Hk_z", m_sq),
    ]:
        _check(
            f"{label} (p={p})",
            p,
            _build_Hk_band_gpu(A_base, meff2, inv_r2, kz2_s, dt, c, nu, p),
            _build_Hk_dense_gpu(A_base, meff2, inv_r2, kz2_s, dt, c, nu),
        )

    # ``res.consistent_imm`` operators: the dt-free Dirichlet recovery
    # L_v,mod, and the two-slot (Phi, omega_r) pair -- same band width
    # (the (D1 + 1/r) correction is a per-mode multiple of an operator
    # already inside the base band), same assembly contract.
    _check(
        f"Lv_dir (p={p})",
        p,
        _build_Lv_dir_band_gpu(
            D1, A_base, m_sq, tc_flow.inv_r, inv_r2, kz2_s, mean_s, p
        ),
        _build_Lv_dir_dense_gpu(
            D1, A_base, m_sq, tc_flow.inv_r, inv_r2, kz2_s, mean_s
        ),
    )
    for slot, meff2 in enumerate(_vw_meff2(fourier)):
        _check(
            f"Hk_vw[{slot}] (p={p})",
            p,
            _build_Hk_band_gpu(A_base, meff2, inv_r2, kz2_s, dt, c, nu, p),
            _build_Hk_dense_gpu(A_base, meff2, inv_r2, kz2_s, dt, c, nu),
        )


# Group C: Control parameters


def _check_ccf(re1: float, re2: float, eta: float) -> None:
    """Set the (re1, re2, eta) triple and verify A0, B0, wall values."""
    update_parameters(
        Parameters(
            phys={"system": "taylor-couette", "re1": re1, "re2": re2},
            geo={"eta": eta},
        )
    )
    A0 = derived_params.ccf_A
    B0 = derived_params.ccf_B
    re_ref = re1 if re1 > 0 else re2
    A0_ref = (re2 - eta * re1) / ((1 + eta) * re_ref)
    B0_ref = eta * (re1 - eta * re2) / ((1 + eta) * (1 - eta) ** 2 * re_ref)
    assert_allclose(A0, A0_ref, atol=1e-13, err_msg="A0")
    assert_allclose(B0, B0_ref, atol=1e-13, err_msg="B0")

    r1 = eta / (1 - eta)
    r2 = 1 / (1 - eta)
    # Wall values: U_theta(r1) = (re1>0 ? 1 : 0), U_theta(r2) =
    # (re1>0 ? re2/re1 : 1).
    u1 = A0 * r1 + B0 / r1
    u2 = A0 * r2 + B0 / r2
    if re1 > 0:
        assert_allclose(u1, 1.0, atol=1e-13, err_msg="U_theta(r1)")
        assert_allclose(u2, re2 / re1, atol=1e-13, err_msg="U_theta(r2)")
    else:
        assert_allclose(u1, 0.0, atol=1e-13, err_msg="U_theta(r1)")
        assert_allclose(u2, 1.0, atol=1e-13, err_msg="U_theta(r2)")


def test_ccf_coefficients() -> None:
    """Circular-Couette coefficients match the per-case forms."""
    _check_ccf(100.0, 0.0, 0.5)  # case 1, outer fixed
    _check_ccf(100.0, 50.0, 0.4)  # case 1, co-rotating
    _check_ccf(100.0, -30.0, 0.6)  # case 1, counter-rotating
    _check_ccf(0.0, 100.0, 0.5)  # case 2, outer-driven
    # Restore the module-level case-1 configuration.
    update_parameters(
        Parameters(
            phys={"system": "taylor-couette", "re1": 100.0, "re2": 0.0},
            geo={"eta": 0.5},
        )
    )


def test_narrow_gap_limit() -> None:
    r"""``I_lam`` reduces to the plane-Couette value as `$\eta \to 1$`.

    For pure inner rotation (``re2 = 0``) the laminar constant
    `$I_{\mathrm{lam}} = 4 B_0^2 / (\mathrm{Re}\,r_1^2 r_2^2)$` satisfies
    the closed form `$I_{\mathrm{lam}}\,\mathrm{Re} = 4/(1+\eta)^2$`
    (``ccf_B`` already carries the `$1/\mathrm{Re}$` factor, so this is
    Reynolds-independent), which tends to the plane-Couette value 1 as
    the gap narrows.
    """
    re = 100.0
    prev_err = None
    for eta in (0.9, 0.99, 0.999):
        update_parameters(
            Parameters(
                phys={"system": "taylor-couette", "re1": re, "re2": 0.0},
                geo={"eta": eta},
            )
        )
        B0 = derived_params.ccf_B
        r1 = derived_params.r_inner
        r2 = derived_params.r_outer
        I_lam_Re = 4.0 * B0**2 / (r1**2 * r2**2)  # = I_lam * Re
        assert_allclose(
            I_lam_Re,
            4.0 / (1 + eta) ** 2,
            rtol=1e-9,
            atol=1e-12,
            err_msg=f"eta={eta}: I_lam*Re closed form",
        )
        err = abs(I_lam_Re - 1.0)
        if prev_err is not None:
            assert err < prev_err, f"eta={eta}: I_lam*Re not converging to 1"
        prev_err = err
    assert prev_err < 2e-3, "eta=0.999: I_lam*Re not within 2e-3 of 1"

    # Restore the module-level case-1 configuration.
    update_parameters(
        Parameters(
            phys={"system": "taylor-couette", "re1": 100.0, "re2": 0.0},
            geo={"eta": 0.5},
        )
    )


# Group D: Integration


def test_annular_integration_weights() -> None:
    """Default annular grid uses affine-mapped Clenshaw-Curtis:
    ``y_weights`` integrate ``f * r`` spectrally -- exact for the
    radial measure and polynomial moments, and near machine precision
    for a smooth non-polynomial (an ``fd_order`` composite rule would
    be only ``~1e-7`` at this resolution)."""
    p = params.res.fd_order
    for ny in [8, 16, 33]:
        rs, _, _, y_weights, _ = build_annular_grid(
            ny, p, r_inner=R1, r_outer=R2
        )
        rs_np = np.asarray(rs)
        yw = np.asarray(y_weights)
        # sum(w_j r_j) = int_{r1}^{r2} r dr = (r2^2 - r1^2)/2 (exact).
        assert_allclose(
            np.sum(yw),
            (R2**2 - R1**2) / 2,
            atol=1e-12,
            err_msg=f"ny={ny}: radial measure",
        )
        # int r^2 * r dr = (r2^4 - r1^4)/4 (CC exact for this poly).
        assert_allclose(
            float(yw @ rs_np**2),
            (R2**4 - R1**4) / 4,
            atol=1e-12,
            err_msg=f"ny={ny}: r^3 moment",
        )
        # Smooth non-polynomial: affine CC is spectral, so near
        # machine precision once resolved.
        grid = np.linspace(R1, R2, 2_000_001)
        ref = np.trapezoid(np.cos(2.0 * grid) * grid, grid)
        err = abs(float(yw @ np.cos(2.0 * rs_np)) - ref)
        if ny == 33:
            assert err < 1e-9, f"ny={ny}: CC not spectral, err={err:.2e}"


def test_annular_custom_grid() -> None:
    r"""A ``geo.wall_grid`` file builds an annular grid.

    It keeps the file's nodes, refuses a file that does not descend
    strictly, and takes the ``fd_order`` composite rule times the
    Jacobian: exact for `$\int r^{d+1} dr$` up to `$d + 1 = p$`.
    """
    import tempfile
    from pathlib import Path

    from dnsjax.fd import build_integration_weights

    p = params.res.fd_order
    ny = 21
    x = np.linspace(0.0, 1.0, ny)
    grid = R1 + (R2 - R1) * (x + 0.05 * np.sin(2.0 * np.pi * x))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid.txt"
        np.savetxt(path, grid[::-1])  # wall-to-interior: r2 first
        rs, d1, _, y_weights, _ = build_annular_grid(
            ny, p, str(path), r_inner=R1, r_outer=R2
        )
        swapped = grid[::-1].copy()
        swapped[[8, 9]] = swapped[[9, 8]]
        repeated = grid[::-1].copy()
        repeated[8] = repeated[9]
        for bad in (grid, swapped, repeated):
            np.savetxt(path, bad)
            with np.testing.assert_raises_regex(ValueError, "must descend"):
                build_annular_grid(ny, p, str(path), r_inner=R1, r_outer=R2)
    rs_np = np.asarray(rs)
    yw = np.asarray(y_weights)
    assert_allclose(rs_np, grid, rtol=0, atol=1e-15)
    assert np.asarray(d1).shape == (ny, ny)
    assert_allclose(yw, build_integration_weights(grid, p) * grid)
    for d in (0, 2):
        assert_allclose(
            float(yw @ rs_np**d),
            (R2 ** (d + 2) - R1 ** (d + 2)) / (d + 2),
            atol=1e-12,
            err_msg=f"custom grid: r^{d + 1} moment",
        )


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
