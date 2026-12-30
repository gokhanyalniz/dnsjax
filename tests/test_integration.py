"""Unit tests for quadrature weights and interpolation matrices.

Tests cover:

1. Clenshaw-Curtis weights on CGL grids (``clenshaw_curtis_weights``):
   weight sum, polynomial exactness, even/odd ny, spectral convergence.
2. Composite polynomial weights on arbitrary non-uniform grids
   (``build_integration_weights``): weight sum, polynomial exactness,
   convergence rate.
3. The parity-free axis-augmented radial quadrature (non-CGL pipe
   grids): positivity and even+odd exactness; the wall-clustered
   one-sided tanh grid; and the positive-order rule every non-CGL grid
   takes (``positive_quadrature``): positive and exact at its order on
   the grids where ``fd_order = 8`` is not, unchanged where it is.
4. Interpolation matrices: Chebyshev, the ``cgl_axis_gap`` detector,
   the spectral ``cgl_parity_interpolation_matrices`` (half / rigged /
   mixed, both parities), and the local Fornberg fallback (bounded
   Lebesgue vs a global fit's blow-up).
5. ``grid_nodes`` against every geometry builder, and the fine ->
   coarse regrid the reduced-resolution snapshots apply.
6. ``centre_weights``: the grids that need the centre, exactness and
   the bounded weights, on every named grid of a channel and a pipe.

Run as a script via ``uv run python tests/test_integration.py``.
"""

from __future__ import annotations

import sys

sys.stdout.reconfigure(line_buffering=True)

# Select the JAX backend from --dist.platform (default cpu) before
# importing any dnsjax module that captures the platform (the geometry
# import below builds sharding).  This suite is quadrature / interpolation
# math -- device-agnostic -- but honours --dist.platform for consistency.
from dnsjax.bootstrap import (  # noqa: E402
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import (  # noqa: E402
    params,
)

configure_jax_platform(platform_from_argv())

params.phys.system = "plane-couette"
params.res.nx = 4
params.res.ny = 16
params.res.nz = 4
params.res.double_precision = True

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

from dnsjax.fd import (  # noqa: E402
    axis_augmented_weights,
    build_diff_matrices,
    build_integration_weights,
    build_interpolation_matrix,
    centre_weights,
    cgl_axis_gap,
    cgl_parity_interpolation_matrices,
    cgl_radial_quadrature_weights,
    chebyshev_interpolation_matrix,
    clenshaw_curtis_weights,
    grid_nodes,
    is_cgl_grid,
    local_grid_spacing,
    local_interpolation_matrix,
    positive_quadrature,
    tanh_one_sided_grid,
    tanh_two_sided_grid,
)


def _cgl_grid(ny: int) -> jnp.ndarray:
    """CGL grid on [-1, 1]."""
    return -jnp.cos(jnp.arange(ny, dtype=jnp.float64) * jnp.pi / (ny - 1))


def _exact_monomial_integral(d: int) -> float:
    r"""Exact :math:`\int_{-1}^{1} y^d\,dy`."""
    if d % 2 == 1:
        return 0.0
    return 2.0 / (d + 1)


# ── Clenshaw-Curtis tests ──────────────────────────────────────────


def test_cc_weight_sum():
    """CC weights must sum to 2 for any ny >= 2."""
    for ny in [3, 4, 5, 8, 17, 27, 28, 32, 33, 64]:
        w = clenshaw_curtis_weights(ny)
        assert_allclose(
            float(jnp.sum(w)),
            2.0,
            atol=1e-14,
            err_msg=f"ny={ny}",
        )


def test_cc_polynomial_exactness():
    """CC with ny points must be exact for degree <= ny - 1."""
    for ny in [3, 4, 5, 8, 17, 28, 32, 33]:
        ys = _cgl_grid(ny)
        w = clenshaw_curtis_weights(ny)
        for d in range(ny):
            computed = float(jnp.dot(w, ys**d))
            exact = _exact_monomial_integral(d)
            assert_allclose(
                computed,
                exact,
                atol=1e-12,
                err_msg=f"ny={ny}, degree={d}",
            )


def test_cc_spectral_convergence():
    """Error on exp(y) must decrease exponentially."""
    exact = np.exp(1.0) - np.exp(-1.0)
    prev_err = None
    for ny in [5, 9, 17, 33]:
        w = clenshaw_curtis_weights(ny)
        ys = _cgl_grid(ny)
        err = abs(float(jnp.dot(w, jnp.exp(ys))) - exact)
        if prev_err is not None and prev_err > 1e-15:
            assert err < prev_err * 0.01, (
                f"ny={ny}: error {err:.2e} not << {prev_err:.2e}"
            )
        prev_err = err
    assert err < 1e-14, f"final error {err:.2e} not < 1e-14"


# ── Composite polynomial quadrature tests ──────────────────────────


def _perturbed_grid(ny: int, seed: int = 42) -> jnp.ndarray:
    """Monotonically increasing non-uniform grid on [-1, 1]."""
    rng = np.random.default_rng(seed)
    pts = np.sort(rng.uniform(-1, 1, ny))
    pts[0] = -1.0
    pts[-1] = 1.0
    return jnp.asarray(pts, dtype=jnp.float64)


def test_composite_weight_sum():
    """Composite weights must sum to interval length."""
    for ny in [5, 8, 16, 33]:
        for grid_fn in [_cgl_grid, _perturbed_grid]:
            ys = grid_fn(ny)
            w = build_integration_weights(ys, p=4)
            interval_length = float(ys[-1] - ys[0])
            assert_allclose(
                float(jnp.sum(w)),
                interval_length,
                atol=1e-12,
                err_msg=f"ny={ny}, grid={grid_fn.__name__}",
            )


def test_composite_polynomial_exactness():
    """Order-p composite weights integrate degree <= p exactly.

    On non-uniform grids.
    """
    for p in [2, 4, 6]:
        ny = 20
        ys = _perturbed_grid(ny)
        w = build_integration_weights(ys, p=p)
        for d in range(p + 1):
            computed = float(jnp.dot(w, ys**d))
            exact = _exact_monomial_integral(d)
            assert_allclose(
                computed,
                exact,
                atol=1e-10,
                err_msg=f"p={p}, degree={d}",
            )


def test_composite_convergence_rate():
    """Error must decrease as O(h^{p+1})."""
    p = 4
    exact = np.exp(1.0) - np.exp(-1.0)
    errors = []
    nys = [11, 21, 41, 81]
    for ny in nys:
        ys = _cgl_grid(ny)
        w = build_integration_weights(ys, p=p)
        err = abs(float(jnp.dot(w, jnp.exp(ys))) - exact)
        errors.append(err)
    for i in range(1, len(errors)):
        ratio = errors[i - 1] / max(errors[i], 1e-16)
        assert ratio > 4, f"ny={nys[i]}: ratio {ratio:.1f} (expected >> 4)"


def test_composite_vs_cc_on_cgl():
    """On a CGL grid both methods agree for low-degree polynomials."""
    ny = 17
    p = 4
    ys = _cgl_grid(ny)
    w_cc = clenshaw_curtis_weights(ny)
    w_comp = build_integration_weights(ys, p=p)
    for d in range(p + 1):
        f = ys**d
        assert_allclose(
            float(jnp.dot(w_cc, f)),
            float(jnp.dot(w_comp, f)),
            atol=1e-12,
            err_msg=f"degree={d}",
        )


# ── Interpolation tests ──────────────────────────────────────────


def test_chebyshev_interp_identity():
    """CGL N -> N must give the identity matrix."""
    for ny in [5, 17, 33]:
        T = chebyshev_interpolation_matrix(ny, ny)
        assert_allclose(T, np.eye(ny), atol=1e-12, err_msg=f"ny={ny}")


def test_chebyshev_interp_polynomial():
    """Low-degree polynomials must survive CGL interpolation."""
    ny_old, ny_new = 17, 33
    T = chebyshev_interpolation_matrix(ny_old, ny_new)
    y_old = np.asarray(_cgl_grid(ny_old))
    y_new = np.asarray(_cgl_grid(ny_new))
    for d in range(ny_old):
        f_old = y_old**d
        f_new = T @ f_old
        assert_allclose(
            f_new,
            y_new**d,
            atol=1e-10,
            err_msg=f"degree={d}",
        )


def test_chebyshev_interp_truncation():
    """Downsampling must preserve low-degree content."""
    ny_old, ny_new = 33, 17
    T = chebyshev_interpolation_matrix(ny_old, ny_new)
    y_old = np.asarray(_cgl_grid(ny_old))
    y_new = np.asarray(_cgl_grid(ny_new))
    for d in range(ny_new):
        f_old = y_old**d
        f_new = T @ f_old
        assert_allclose(
            f_new,
            y_new**d,
            atol=1e-10,
            err_msg=f"degree={d}",
        )


def _radial_cgl_grid(nr, gap):
    """Cylindrical radial grid: the outer ``nr`` points of a CGL grid.

    The positive points of a ``2*nr + gap``-point grid (gap 0 =
    half-CGL, 1 = rigged-CGL).
    """
    n_full = 2 * nr + gap
    s = -np.cos(np.arange(n_full) * np.pi / (n_full - 1))
    return s[nr + gap :]


def test_augmented_axis_quadrature():
    """Parity-free axis-augmented radial quadrature (non-CGL pipe grids):
    strictly positive AND exact for even *and odd* monomials up to the
    interior order.  The rule integrates via the axis node g(0)=0,
    which holds for any bounded f, so no parity assumption enters (an
    even-parity gap rule would err O(r0^3) on odd integrands like the
    mean u_theta)."""
    p = 4
    for gap in (0, 1):
        for nr in (8, 16, 32):
            rs = _radial_cgl_grid(nr, gap)
            yw = axis_augmented_weights(rs, p)
            assert np.all(yw > 0), f"gap={gap} nr={nr}: negative weight"
            # int_0^1 r^d * r dr = 1/(d+2), exact for d+1 <= p, both
            # parities (odd d included -- the regression guard).
            for d in (0, 1, 2, 3):
                assert_allclose(
                    float(yw @ rs**d),
                    1.0 / (d + 2),
                    atol=1e-12,
                    err_msg=f"gap={gap} nr={nr} d={d}",
                )


def test_half_tanh_wall_clustered():
    """The pipe's ``half-tanh`` grid clusters at the wall ``r = 1``.

    Gaps shrink strictly from the axis to the wall, the outermost node
    is the wall and none sits on the axis.  A formula clustering at the
    axis instead would pass every other check in this file.
    """
    for nr in (8, 12, 24, 48):
        for s in (0.5, 1.0, 1.5, 2.0):
            r = tanh_one_sided_grid(nr, s)
            gaps = np.diff(np.concatenate([[0.0], r]))
            assert r[0] > 0.0 and r[-1] == 1.0, (nr, s)
            assert np.all(np.diff(gaps) < 0.0), f"nr={nr} s={s}: {gaps}"


def test_positive_quadrature():
    """Every non-CGL grid's weights are positive and exact at their order.

    At ``fd_order = 8`` the composite rule is not positive on the
    pipe's one-sided tanh grid (beside the axis), on a uniform radial
    grid, or on a smooth custom annular grid; the builders take the
    highest positive order instead, and a grid positive at 8 (the
    default-stretch Cartesian tanh) keeps its order-8 weights bit for
    bit.  At order 8 the radial builder would refuse each of these pipe
    grids at setup, and the annular one would run on an indefinite norm.
    """
    import tempfile
    from pathlib import Path

    from dnsjax.geometries.wall_bounded.annular import build_annular_grid
    from dnsjax.geometries.wall_bounded.cartesian import (
        build_cartesian_grid,
    )
    from dnsjax.geometries.wall_bounded.cylindrical import (
        build_cylindrical_grid,
    )

    p = 8
    uniform = [np.arange(1, n + 1) / n for n in (16, 33)]
    for rs in [tanh_one_sided_grid(n, 1.5) for n in (16, 24, 48)] + uniform:
        w, q = positive_quadrature(
            lambda q, rs=rs: axis_augmented_weights(rs, q), p
        )
        assert axis_augmented_weights(rs, p).min() < 0.0, len(rs)
        assert 4 <= q < p and np.all(w > 0.0), (len(rs), q)
        # int_0^1 r^d * r dr = 1/(d+2), exact for d + 1 <= q.
        for d in range(q):
            assert_allclose(
                float(w @ rs**d), 1.0 / (d + 2), atol=1e-13, err_msg=d
            )

    # The radial builder, with a named and a custom grid.
    yw = np.asarray(build_cylindrical_grid(24, p, None, "half-tanh", 1.5)[4])
    assert np.all(yw > 0.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid.txt"
        np.savetxt(path, uniform[0][::-1])  # wall-to-axis order
        yw = np.asarray(build_cylindrical_grid(16, p, str(path))[4])
    assert np.all(yw > 0.0)

    # A smooth custom annular grid (``tests/test_annular.py``'s shape).
    r1, r2 = 1.0, 2.0
    x = np.linspace(0.0, 1.0, 21)
    grid = r1 + (r2 - r1) * (x + 0.05 * np.sin(2.0 * np.pi * x))
    assert (build_integration_weights(grid, p) * grid).min() < 0.0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid.txt"
        np.savetxt(path, grid[::-1])
        rs, _, _, yw, _ = build_annular_grid(
            21, p, str(path), r_inner=r1, r_outer=r2
        )
    yw = np.asarray(yw)
    assert np.all(yw > 0.0)
    assert_allclose(float(yw.sum()), (r2**2 - r1**2) / 2, rtol=1e-12)

    # Positive at fd_order: the order-8 weights, unchanged.
    for ny in (17, 33, 65):
        y = tanh_two_sided_grid(ny, 1.5)
        assert_allclose(
            np.asarray(build_cartesian_grid(ny, p, None, "tanh", 1.5)[3]),
            build_integration_weights(y, p),
            rtol=0,
            atol=0,
        )


def test_cgl_radial_quadrature_weights():
    """Parity-specific spectral radial quadrature (the pipe's CC):
    (w_even, w_odd) are both strictly positive (definite energy norm)
    and each is spectral for its parity -- exact for the polynomial
    moments int r^d * r dr = 1/(d+2) (even d via w_even, odd d via
    w_odd) and machine precision on a smooth integrand.  None for a
    non-CGL grid (caller falls back to the composite rule)."""
    fine = np.linspace(0.0, 1.0, 2_000_001)
    ref_even = float(np.trapezoid(np.cos(2.0 * fine) * fine, fine))
    ref_odd = float(np.trapezoid(fine * np.cos(2.0 * fine) * fine, fine))
    for gap in (0, 1):
        for nr in (8, 16, 48):
            rs = _radial_cgl_grid(nr, gap)
            w_even, w_odd = cgl_radial_quadrature_weights(rs, 4)
            assert np.all(w_even > 0), f"gap={gap} nr={nr}: w_even<0"
            assert np.all(w_odd > 0), f"gap={gap} nr={nr}: w_odd<0"
            for d in (0, 2):  # even moments via w_even
                assert_allclose(
                    float(w_even @ rs**d), 1.0 / (d + 2), atol=1e-12
                )
            for d in (1, 3):  # odd moments via w_odd
                assert_allclose(
                    float(w_odd @ rs**d), 1.0 / (d + 2), atol=1e-12
                )
            # Spectral on smooth integrands (once resolved: nr=8 is too
            # coarse for cos(2r), but the polynomial moments are exact
            # at every nr).
            if nr >= 16:
                assert abs(w_even @ np.cos(2.0 * rs) - ref_even) < 1e-10
                assert abs(w_odd @ (rs * np.cos(2.0 * rs)) - ref_odd) < 1e-10
    assert cgl_radial_quadrature_weights(np.linspace(0.1, 1.0, 20), 4) is None


def test_exact_even_rule_on_a_rigged_grid():
    """The even rule exact to full degree has its closed form.

    Its wall weight is zero at an even nr, the reason the quadrature
    keeps the local axis rule (fd._cgl_completion_matrices docstring).
    The reference is built on the Chebyshev points of u = 2 r^2 - 1,
    apart from the completion and the half-range moments under test.
    """
    from dnsjax.fd import _cgl_completion_matrices, _halfrange_r_moments

    for nr in (8, 33, 48):
        n_full = 2 * nr + 1
        s = -np.cos(np.arange(n_full) * np.pi / (n_full - 1))
        e_even, _ = _cgl_completion_matrices(nr, 1)
        w = e_even.T @ _halfrange_r_moments(s)
        cc = clenshaw_curtis_weights(nr + 1)
        exact = (cc[1:] - 2 * (-1.0) ** np.arange(1, nr + 1) * cc[0]) / 4
        exact[-1] = (1 - (-1) ** nr) * cc[0] / 4
        assert_allclose(w, exact, rtol=0, atol=1e-15)
        assert np.all(exact[:-1] > 0)


def test_cgl_axis_gap_detector():
    """cgl_axis_gap: half-CGL -> 0, rigged-CGL -> 1, non-CGL -> None."""
    for nr in (12, 24, 48):
        assert cgl_axis_gap(_radial_cgl_grid(nr, 0)) == 0
        assert cgl_axis_gap(_radial_cgl_grid(nr, 1)) == 1
    assert cgl_axis_gap(np.linspace(0.1, 1.0, 24)) is None
    assert cgl_axis_gap(np.asarray(tanh_one_sided_grid(24, 1.5))) is None


def test_cgl_parity_interpolation_spectral():
    """Spectral parity interpolation between radial CGL grids is exact.

    Between half, rigged and mixed grids: machine precision for both
    parities -- the rigged axis node is reconstructed by the exact
    parity-constrained fit, so no fd_order-limited ingredient remains --
    and orders of magnitude better than the local fd_order fallback.
    """

    def even(r):  # sigma = +1
        return np.cos(0.6 * np.pi * r) + 0.3 * r**2

    def odd(r):  # sigma = -1
        return r * np.cos(2.0 * r)

    nr_old, nr_new = 20, 28
    for go, gn in [(0, 0), (1, 1), (1, 0), (0, 1)]:
        ro = _radial_cgl_grid(nr_old, go)
        rn = _radial_cgl_grid(nr_new, gn)
        t_even, t_odd = cgl_parity_interpolation_matrices(
            nr_old, nr_new, go, gn
        )
        e_even = np.max(np.abs(t_even @ even(ro) - even(rn)))
        e_odd = np.max(np.abs(t_odd @ odd(ro) - odd(rn)))
        assert e_even < 1e-12, f"gap {go}->{gn} even: {e_even:.2e}"
        assert e_odd < 1e-12, f"gap {go}->{gn} odd: {e_odd:.2e}"
        e_local = np.max(
            np.abs(local_interpolation_matrix(ro, rn, 4) @ even(ro) - even(rn))
        )
        assert e_local > 100 * e_even, (
            f"gap {go}->{gn}: spectral ({e_even:.2e}) not beating "
            f"local ({e_local:.2e})"
        )


# ── Grid nodes and the reduced-resolution regrid ───────────────────


def test_grid_nodes_match_builders():
    """``grid_nodes`` reproduces each geometry builder's nodes.

    A reduced snapshot is regridded onto them and records them, so a
    drift between the two formulas would label a field with the wrong
    grid; and its float64 CGL nodes pass the CGL detectors that pick
    the spectral regrid.
    """
    from dnsjax.geometries.wall_bounded.annular import build_annular_grid
    from dnsjax.geometries.wall_bounded.cartesian import (
        build_cartesian_grid,
    )
    from dnsjax.geometries.wall_bounded.cylindrical import (
        build_cylindrical_grid,
    )

    r1, r2 = 0.71 / 0.29, 1.0 / 0.29  # a radius pair float32 rounds
    for ny in (16, 17, 33):
        for gt in ("cgl", "tanh"):
            assert_allclose(
                grid_nodes("cartesian", ny, gt, 1.7),
                build_cartesian_grid(ny, 4, None, gt, 1.7)[0],
                rtol=0,
                atol=1e-14,
                err_msg=f"cartesian {gt} ny={ny}",
            )
            assert_allclose(
                grid_nodes("annular", ny, gt, 1.7, r1, r2),
                build_annular_grid(
                    ny, 4, None, gt, 1.7, r_inner=r1, r_outer=r2
                )[0],
                rtol=0,
                atol=1e-14,
                err_msg=f"annular {gt} ny={ny}",
            )
        for gt in ("half-cgl", "rigged-cgl", "half-tanh"):
            assert_allclose(
                grid_nodes("cylindrical", ny, gt, 1.7),
                build_cylindrical_grid(ny, 4, None, gt, 1.7)[0],
                rtol=0,
                atol=1e-14,
                err_msg=f"cylindrical {gt} ny={ny}",
            )
    for ny in (33, 65, 128, 129):
        assert is_cgl_grid(grid_nodes("cartesian", ny, "cgl"))
        assert cgl_axis_gap(grid_nodes("cylindrical", ny, "half-cgl")) == 0
        assert cgl_axis_gap(grid_nodes("cylindrical", ny, "rigged-cgl")) == 1
        t = build_interpolation_matrix(
            grid_nodes("annular", ny, "cgl", r_inner=r1, r_outer=r2),
            grid_nodes("annular", 17, "cgl", r_inner=r1, r_outer=r2),
            "annular",
        )
        assert_allclose(t, chebyshev_interpolation_matrix(ny, 17))


def test_regrid_downsampling():
    """The reduced snapshots' fine-to-coarse wall-normal regrid.

    As ``lowres.LowResWriter`` builds it (``build_interpolation_matrix``
    on ``grid_nodes``): the CGL paths reach a resolved profile's
    coarse-node values to machine precision -- Chebyshev truncation
    (Cartesian, annular) and the parity pair (pipe, every gap
    combination, both parities) -- while a tanh grid takes the local
    stencil, ``order``-accurate.
    """

    def smooth(y):
        return np.cos(0.6 * np.pi * y) + 0.3 * y**3

    for family, kw in (
        ("cartesian", {}),
        ("annular", {"r_inner": 1.0, "r_outer": 2.0}),
    ):
        y_old = grid_nodes(family, 49, "cgl", **kw)
        y_new = grid_nodes(family, 21, "cgl", **kw)
        t = build_interpolation_matrix(y_old, y_new, family)
        err = np.max(np.abs(t @ smooth(y_old) - smooth(y_new)))
        assert err < 1e-12, f"{family} cgl 49->21: {err:.2e}"

    def even(r):  # sigma = +1
        return np.cos(0.6 * np.pi * r) + 0.3 * r**2

    def odd(r):  # sigma = -1
        return r * np.cos(2.0 * r)

    grids = ("half-cgl", "rigged-cgl")
    for go in grids:
        for gn in grids:
            ro = grid_nodes("cylindrical", 40, go)
            rn = grid_nodes("cylindrical", 13, gn)
            pair = build_interpolation_matrix(ro, rn, "cylindrical")
            assert isinstance(pair, tuple), f"{go}->{gn}: no parity pair"
            t_even, t_odd = pair
            e_even = np.max(np.abs(t_even @ even(ro) - even(rn)))
            e_odd = np.max(np.abs(t_odd @ odd(ro) - odd(rn)))
            assert e_even < 1e-12, f"{go}->{gn} even: {e_even:.2e}"
            assert e_odd < 1e-12, f"{go}->{gn} odd: {e_odd:.2e}"

    y_old = grid_nodes("cartesian", 49, "tanh", 1.7)
    y_new = grid_nodes("cartesian", 21, "tanh", 1.7)
    t = build_interpolation_matrix(y_old, y_new, "cartesian", 4)
    assert_allclose(t, local_interpolation_matrix(y_old, y_new, 4))
    err = np.max(np.abs(t @ smooth(y_old) - smooth(y_new)))
    assert err < 1e-4, f"cartesian tanh 49->21: {err:.2e}"


def test_local_interp_polynomial_exactness():
    """Local ``order``-stencil interpolation is exact to degree ``order``.

    Each stencil is an ``order``-degree Lagrange fit.
    """
    order = 4
    y_old = np.asarray(_perturbed_grid(19))
    y_new = np.asarray(_perturbed_grid(27, seed=7))
    T = local_interpolation_matrix(y_old, y_new, order)
    for d in range(order + 1):
        assert_allclose(
            T @ y_old**d, y_new**d, atol=1e-10, err_msg=f"degree={d}"
        )


def test_local_interp_bounded_on_radial_grids():
    """The local Fornberg fallback stays well-conditioned on radial grids.

    Lebesgue ``O(10)`` on the lopsided radial CGL grids, in contrast to
    a *global* Lagrange fit whose Lebesgue constant blows up ``>=1e6``
    there (the reason the fallback is local, not global; detected CGL
    grids take the spectral parity path instead).
    """

    def global_lagrange_lebesgue(old, new):
        # Barycentric (global degree-N) interpolation Lebesgue const.
        w = np.array(
            [
                1.0 / np.prod(old[j] - np.delete(old, j))
                for j in range(len(old))
            ]
        )
        rows = []
        for x in new:
            d = x - old
            if np.any(np.abs(d) < 1e-14):  # x coincides with a node
                rows.append(1.0)
                continue
            t = w / d
            rows.append(np.abs(t / t.sum()).sum())
        return max(rows)

    for nr in (24, 32, 48):
        old = _radial_cgl_grid(nr, 0)  # half-CGL
        new = _radial_cgl_grid(nr, 1)  # rigged-CGL
        leb_loc = (
            np.abs(local_interpolation_matrix(old, new, 4)).sum(axis=1).max()
        )
        leb_global = global_lagrange_lebesgue(old, new)
        assert leb_loc < 20.0, f"nr={nr}: local Lebesgue {leb_loc:.2e}"
        assert leb_global >= 1e6, (
            f"nr={nr}: global Lebesgue {leb_global:.2e} "
            "(guard the motivating blow-up)"
        )


def test_local_interp_radial_convergence():
    """Local radial interpolation of a smooth field converges on refinement.

    Both interpolation and axis-ward extrapolation directions stay
    bounded and small.
    """

    def smooth(r):  # even near r = 0, u_z-like
        return np.cos(0.5 * np.pi * r) + 0.3 * r**2

    prev = {"up": np.inf, "down": np.inf}
    for nr in (16, 32, 64):
        old0, old1 = _radial_cgl_grid(nr, 0), _radial_cgl_grid(nr, 1)
        # half -> rigged (pure interpolation; new r_0 above old r_0)
        e_up = np.max(
            np.abs(
                local_interpolation_matrix(old0, old1, 4) @ smooth(old0)
                - smooth(old1)
            )
        )
        # rigged -> half (extrapolation toward the axis)
        e_down = np.max(
            np.abs(
                local_interpolation_matrix(old1, old0, 4) @ smooth(old1)
                - smooth(old0)
            )
        )
        assert e_up < prev["up"], f"nr={nr}: up err not decreasing"
        assert e_down < prev["down"], f"nr={nr}: down err not decreasing"
        prev = {"up": e_up, "down": e_down}
    assert prev["up"] < 1e-6 and prev["down"] < 1e-4


# ── Local grid spacing (CFL diagnostic) ────────────────────────────


def test_centre_weights():
    r"""The value at `$y = 0$` or `$r = 0$` from the nodes around it."""
    for ny, order in ((18, 8), (32, 6), (96, 8), (33, 5)):
        for kind in ("cgl", "tanh"):
            y = grid_nodes("cartesian", ny, kind)
            w = centre_weights(y, "cartesian", order)
            if ny % 2:  # the grid has the point
                assert w is None, (ny, kind)
                continue
            assert np.count_nonzero(w) == order + 2
            for d in range(order + 2):
                assert abs(w @ y**d - (d == 0)) < 1e-14, (ny, kind, d)
            assert abs(w @ np.sinh(9 * y)) < 1e-14  # odd
            assert np.abs(w).sum() < 2
            if ny == 96:
                assert abs(w @ np.exp(np.sin(2 * y)) - 1) < 1e-11, kind
        for kind in ("half-cgl", "rigged-cgl", "half-tanh"):
            r = grid_nodes("cylindrical", ny, kind)
            w = centre_weights(r, "cylindrical", order)
            for d in range(0, 2 * order + 1, 2):
                assert abs(w @ r**d - (d == 0)) < 1e-14, (ny, kind, d)
            assert np.abs(w).sum() < 6.5, (ny, kind)
            if ny == 96:
                assert abs(w @ np.exp(np.cos(3 * r) - 1) - 1) < 1e-13, kind
    # An odd order of a skewed grid, and one with no centre at all.
    y = grid_nodes("cartesian", 20, "cgl")
    y = np.r_[-1, 0.9 * y[1:-1] + 0.03, 1]
    w = centre_weights(y, "cartesian", 5)
    assert np.count_nonzero(w) == 6
    assert_allclose(
        [w @ y**d for d in range(6)], [1, 0, 0, 0, 0, 0], atol=1e-14
    )
    assert centre_weights(1 + np.arange(9) / 8, "annular", 8) is None


def test_local_grid_spacing():
    """Min-neighbour spacing, one-sided at the ends."""
    nodes = np.array([0.0, 1.0, 3.0, 4.0, 8.0])
    expected = np.array([1.0, 1.0, 1.0, 1.0, 4.0])
    assert_allclose(local_grid_spacing(nodes), expected)

    # Uniform grid: constant spacing everywhere.
    uniform = np.linspace(-1.0, 1.0, 9)
    assert_allclose(local_grid_spacing(uniform), 0.25)

    # CGL grid: finest near the walls, coarsest in the centre;
    # one-sided ends equal the first/last gap.
    cgl = np.asarray(_cgl_grid(11))
    sp = local_grid_spacing(cgl)
    gaps = np.diff(cgl)
    assert_allclose(sp[0], gaps[0])
    assert_allclose(sp[-1], gaps[-1])
    assert_allclose(sp[1:-1], np.minimum(gaps[:-1], gaps[1:]))
    assert np.argmax(sp) == 5  # centre of the grid


# ── Runner ─────────────────────────────────────────────────────────


def test_vanishing_pivot_criterion():
    r"""A pivot of the no-pivot LU vanishes only where `$D_2[1,1] > 0$`.

    The criterion of ``_base.report_vanishing_pivot``: over
    `$\alpha \ge 0$`, the pivots of `$\alpha I - D_2$` (identity wall
    rows) change sign on a grid whose first interior diagonal entry is
    positive, the last time at that entry, and on no other.
    """
    seen = set()
    for n, order, stretch in (
        (65, 8, None),
        (129, 8, 1.5),
        (193, 6, 1.5),
        (193, 8, 1.5),
        (97, 8, 1.0),
        (65, 10, 1.0),
    ):
        y = (
            -np.cos(np.arange(n) * np.pi / (n - 1))
            if stretch is None
            else tanh_two_sided_grid(n, stretch)
        )
        _, d2 = build_diff_matrices(y, order)
        diag = float(d2[1, 1])
        alphas = np.concatenate([[0.0], np.geomspace(1e-2, 1e6, 1500)])
        m = alphas[:, None, None] * np.eye(n) - d2
        m[:, [0, -1]] = np.eye(n)[[0, -1]]
        signs = []
        for k in range(n):
            pivot = m[:, k, k].copy()
            signs.append(np.sign(pivot))
            rows = slice(k + 1, min(n, k + order + 3))
            cols = slice(k, min(n, k + order + 3))
            factor = m[:, rows, k] / pivot[:, None]
            m[:, rows, cols] -= factor[..., None] * m[:, None, k, cols]
        flips = np.nonzero(np.any(np.diff(np.array(signs)) != 0, axis=0))[0]
        assert (diag > 0) == (len(flips) > 0), (n, order, stretch, diag)
        if len(flips):
            assert alphas[flips[-1]] <= diag <= alphas[flips[-1] + 1]
        seen.add(diag > 0)
    assert seen == {True, False}


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
