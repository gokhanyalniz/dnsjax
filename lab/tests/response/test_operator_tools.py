r"""Operator-tools tests (``dnsjax_lab.analysis.response.operator_tools``).

Two layers:

1. **Analytic units** (NumPy/SciPy, no solver): Lyapunov/Gramian
   closed forms (`$A = -aI \Rightarrow X = I/(2a)$`, from the SciPy
   solve and the tests' independent closed form, which also agree on
   a random stable non-normal `$A$`), controllability-mode ordering
   on a normal operator, stability rejection, growth curves against
   `$e^{2\lambda_{\max} t}$` (normal) and a dense
   ``scipy.linalg.expm`` reference (non-normal, whole and projected),
   a generator of large norm, the input-response
   curve of an eigenvector, full-rank ``restrict`` identity, and the
   non-orthonormal-restriction rejection.  The module import itself
   must not pull JAX (asserted first); the growth-curve calls then
   enable float64 JAX explicitly.

2. **Export faithfulness** (subprocess): a laminar plane-Poiseuille
   transient-growth run with ``--tg.save_operator`` (the real writer);
   the loaded bundle must satisfy the coordinate contract
   (``T_proj @ T_lift = I``), reproduce the stored resolved
   eigenvalues, and ``growth_curve(A, t_grid)`` must match the stored
   ``G`` curve *exactly* (rtol 1e-9), which also guards the CLI's
   resolved-eigenspace restriction; the exported ``A``'s Gramian
   solves its Lyapunov equation.  The controllability CLI then exports
   lifted modes whose energy Gram matrix is the identity, the
   propagator projected on them grows no faster than ``A``, and
   ``check_stream`` refuses a probe stream on other nodes, another
   harmonic or another box.

Usage::

    uv run python lab/tests/response/test_operator_tools.py
"""

from __future__ import annotations

import sys

from dnsjax_lab.analysis.response import operator_tools as ot

sys.stdout.reconfigure(line_buffering=True)

assert "jax" not in sys.modules, "importing operator_tools must not import JAX"

import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _repo  # noqa: E402, F401 -- the core suite's helpers
import numpy as np  # noqa: E402
from _live import run_live  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

NX, NY, NZ = 8, 33, 8


# ── Analytic units ───────────────────────────────────────────────────


def _gramian_closed_form(a: np.ndarray) -> np.ndarray:
    r"""The solution of `$AX + XA^H = -I$` in the eigenbasis of `$A$`.

    With `$A = E\Lambda E^{-1}$` and `$\tilde{X} = E^{-1} X E^{-H}$`:
    `$\tilde{X}_{ij} = -(E^{-1}E^{-H})_{ij} / (\lambda_i +
    \bar{\lambda}_j)$`.
    """
    e_val, e_vec = np.linalg.eig(a)
    g = np.linalg.inv(e_vec)
    x_t = -(g @ g.conj().T) / (e_val[:, None] + np.conj(e_val)[None, :])
    return e_vec @ x_t @ e_vec.conj().T


def test_gramian_closed_forms() -> None:
    r"""`$A = -aI \Rightarrow X = I/(2a)$`, by SciPy and the closed form.

    An unstable `$A$` is rejected.
    """
    r, a = 5, 0.7
    a_mat = -a * np.eye(r, dtype=complex)
    for x in (
        ot.controllability_gramian(a_mat),  # the SciPy solve
        _gramian_closed_form(a_mat),  # the independent closed form
    ):
        assert_allclose(x, np.eye(r) / (2 * a), atol=1e-12)

    # A random stable non-normal case: the SciPy solve and the closed
    # form agree, and satisfy the Lyapunov equation.
    rng = np.random.default_rng(0)
    m = rng.standard_normal((r, r)) + 1j * rng.standard_normal((r, r))
    a_mat = m - (np.max(np.linalg.eigvals(m).real) + 1.0) * np.eye(r)
    x1 = ot.controllability_gramian(a_mat)
    x2 = _gramian_closed_form(a_mat)
    assert_allclose(x1, x2, atol=1e-10)
    resid = a_mat @ x1 + x1 @ a_mat.conj().T + np.eye(r)
    assert np.max(np.abs(resid)) < 1e-12

    try:
        ot.controllability_gramian(np.eye(2))
    except ValueError as e:
        assert "not stable" in str(e)
    else:
        raise AssertionError("unstable A was accepted")


def test_controllability_modes_ordering() -> None:
    r"""Normal `$A = \mathrm{diag}(-1, -4)$` has leading mode `$e_1$`.

    `$X = \mathrm{diag}(1/2, 1/8)$`.
    """
    vals, p = ot.controllability_modes(np.diag([-1.0, -4.0]), 2)
    assert_allclose(vals, [0.5, 0.125], atol=1e-14)
    assert_allclose(np.abs(p), np.eye(2), atol=1e-12)
    assert np.max(np.abs(p.conj().T @ p - np.eye(2))) < 1e-13


def test_growth_curves() -> None:
    """Normal + non-normal growth curves and the input response."""
    from dnsjax.bootstrap import configure_jax_platform, platform_from_argv

    configure_jax_platform(platform_from_argv())

    ts = np.linspace(0.0, 2.0, 9)
    # Normal: G(t) = exp(2 lambda_max t).
    g = ot.growth_curve(np.diag([-1.0, -2.0]), ts, t_chunk=4)
    assert_allclose(g, np.exp(-2.0 * ts), rtol=1e-12)

    # Non-normal: dense scipy reference.
    from scipy.linalg import expm as scipy_expm

    a_mat = np.array([[-1.0, 5.0], [0.0, -2.0]], dtype=complex)
    g = ot.growth_curve(a_mat, ts)
    ref = np.array(
        [
            np.linalg.svd(scipy_expm(t * a_mat), compute_uv=False)[0] ** 2
            for t in ts
        ]
    )
    assert_allclose(g, ref, rtol=1e-11)
    assert g.max() > 1.5  # genuinely transient growth

    # Projected on one direction, against the same reference.
    p = np.array([[0.6], [0.8j]])
    ref = [
        abs((p.conj().T @ scipy_expm(t * a_mat) @ p)[0, 0]) ** 2 for t in ts
    ]
    assert_allclose(ot.projected_growth_curve(a_mat, p, ts), ref, rtol=1e-11)

    # A stiff generator: its 1-norm needs more squarings than expm's
    # default limit allows.
    stiff = np.array([[-1.0, 5.0], [0.0, -4.0e6]])
    assert_allclose(
        ot.growth_curve(stiff, [0.0, 1.0]), [1.0, np.exp(-2.0)], rtol=1e-6
    )
    assert ot.growth_curve(stiff, []).shape == (0,)
    try:
        ot.growth_curve(np.diag([-1.0, np.nan]), [1.0])
    except ValueError as e:
        assert "non-finite" in str(e), e
    else:
        raise AssertionError("a NaN operator gave a growth curve")

    # Input response of an eigenvector: exp(2 Re(lambda) t).
    r = ot.input_response_curve(
        np.diag([-1.0, -2.0]), np.array([0.0, 1.0]), ts
    )
    assert_allclose(r, np.exp(-4.0 * ts), rtol=1e-12)
    # That of any other input, against the dense reference; the optimal
    # one of a time reaches the envelope there and stays below elsewhere.
    _, _, vh = np.linalg.svd(scipy_expm(ts[3] * a_mat))
    for x in (np.array([0.3, 2.0j]), vh[0].conj()):
        want = [
            (np.linalg.norm(scipy_expm(t * a_mat) @ x) / np.linalg.norm(x))
            ** 2
            for t in ts
        ]
        r = ot.input_response_curve(a_mat, x, ts)
        assert_allclose(r, want, rtol=1e-11)
        assert np.all(r <= g * (1.0 + 1e-12))
    assert_allclose(r[3], g[3], rtol=1e-11)

    try:
        ot.input_response_curve(a_mat, np.zeros(2), ts)
    except ValueError:
        pass
    else:
        raise AssertionError("zero input was accepted")


def test_restrict() -> None:
    """Full-rank restriction is exact; non-orthonormal columns are refused."""
    rng = np.random.default_rng(1)
    a_mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    p_full, _ = np.linalg.qr(
        rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    )
    assert_allclose(
        ot.restrict(a_mat, p_full),
        p_full.conj().T @ a_mat @ p_full,
        atol=1e-14,
    )
    try:
        ot.restrict(a_mat, 2.0 * p_full[:, :2])
    except ValueError as e:
        assert "orthonormal" in str(e)
    else:
        raise AssertionError("non-orthonormal restriction was accepted")


# ── Export faithfulness (subprocess against the real writer) ─────────


def _run_tg_with_operator(tmp: Path) -> tuple[Path, Path]:
    """Laminar plane-Poiseuille TG run with ``--tg.save_operator``."""
    y = np.cos(np.pi * np.arange(NY) / (NY - 1))
    with open(tmp / "lam.txt", "w") as f:
        for yi, ui in zip(y, 1.0 - y**2, strict=True):
            f.write(f"{yi:+.17e} {ui:+.17e}\n")
    result = run_live(
        [
            sys.executable,
            "-m",
            "dnsjax.analysis.transient_growth",
            "--tg.profile",
            str(tmp / "lam.txt"),
            "--tg.out_dir",
            str(tmp),
            "--tg.modes",
            "1,0;3,0",
            "--tg.nt",
            "17",
            "--tg.save_operator",
            "True",
            "--phys.system",
            "plane-poiseuille",
            "--res.nx",
            str(NX),
            "--res.ny",
            str(NY),
            "--res.nz",
            str(NZ),
            "--res.fd_order",
            "4",
        ],
        cwd=tmp,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return tmp / "lam_tg.npz", tmp / "lam_tg_op.npz"


def test_export_faithfulness_and_cli() -> None:
    from dnsjax.bootstrap import configure_jax_platform, platform_from_argv

    configure_jax_platform(platform_from_argv())

    with tempfile.TemporaryDirectory() as tmpname:
        tmp = Path(tmpname)
        tg_npz, op_npz = _run_tg_with_operator(tmp)
        assert ot.available_modes(op_npz) == [(1, 0), (3, 0)]
        op = ot.load_operator(op_npz, 1, 0)
        assert op.system == "plane-poiseuille"
        assert op.family == "cartesian"
        assert op.k_metric == 1.0 and op.volume_fac == 2.0
        r_res = op.A.shape[0]
        assert op.Q.shape == (op.F.shape[0], r_res)
        assert op.V.shape == (3 * NY, op.F.shape[0])

        # Coordinate contract: projection is a left inverse of the
        # lift on the resolved subspace.
        assert np.max(np.abs(op.T_proj @ op.T_lift - np.eye(r_res))) < 1e-12

        # eig(A) reproduces the stored resolved eigenvalues
        # (assignment-free nearest matching; complex sorting cannot
        # pair reliably).
        eig_a = np.linalg.eigvals(op.A)
        for lam in op.lam:
            d = np.min(np.abs(eig_a - lam)) / (1.0 + np.abs(lam))
            assert d < 1e-8, (lam, d)

        # growth_curve(A) reproduces the stored G(t) exactly, not
        # approximately: the CLI measures growth on the same
        # resolved-eigenspace restriction it exports as ``A``, via its
        # eigenform rather than ``expm``.  Admitting the unresolved
        # modes into the reported G -- which turns the propagator into
        # a spectral projector at t = 0+ (step 5 of the
        # ``dnsjax.analysis.transient_growth`` module docstring) --
        # breaks this at small t by orders of magnitude.
        with np.load(tg_npz) as z:
            g_stored = z["G"][0]
            t_grid = z["t_grid"]
        g = ot.growth_curve(op.A, t_grid)
        assert g[0] == 1.0
        assert_allclose(g, g_stored, rtol=1e-9)

        # The Gramian of the exported operator solves its Lyapunov
        # equation.
        x = ot.controllability_gramian(op.A)
        resid = op.A @ x + x @ op.A.conj().T + np.eye(r_res)
        assert np.max(np.abs(resid)) < 1e-9

        # Controllability CLI: lifted modes are W-orthonormal.
        cont_npz = tmp / "cont.npz"
        result = run_live(
            [
                sys.executable,
                "-m",
                "dnsjax_lab.analysis.response.operator_tools",
                "--operator",
                str(op_npz),
                "--modes",
                "1,0",
                "--n-modes",
                "5",
                "--out",
                str(cont_npz),
            ]
        )
        assert result.returncode == 0, result.stdout + result.stderr
        with np.load(cont_npz) as z:
            lifted = z["profiles_1_0"]
            gram_eigvals = z["gram_eigvals_1_0"]
            assert str(np.asarray(z["system"])) == "plane-poiseuille"
            assert_allclose(z["code_grid"], op.y)
        assert lifted.shape == (5, 3, NY)
        assert np.all(np.diff(gram_eigvals) <= 0) and gram_eigvals[0] > 0
        flat = lifted.reshape(5, -1)
        gram = flat.conj() @ (op.w_diag[:, None] * flat.T)
        assert_allclose(gram, np.eye(5), atol=1e-10)

        # ||P^H e^{tA} P|| <= ||e^{tA}|| for orthonormal columns; the
        # restriction P^H A P has no such bound.
        _, p = ot.controllability_modes(op.A, 5)
        g_p = ot.projected_growth_curve(op.A, p, t_grid)
        assert np.all(g_p <= g * (1.0 + 1e-9))

        # A probe stream on the operator's coordinates passes; one on
        # other wall-normal nodes, whose (1, 0) is another harmonic, or
        # over another box, is refused (it would project silently).
        meta = {
            "wall_normal_grid": [float(v) for v in op.y],
            "modes": [[1, 0]],
            "wavenumbers": [[1, 0]],
            "params": {},
        }
        ot.check_stream(op, meta, "stream")
        uniform = [float(v) for v in np.linspace(-1.0, 1.0, NY)]
        for bad in (
            meta | {"wall_normal_grid": uniform},
            meta | {"wavenumbers": [[2, 0]]},
            meta | {"params": {"geo": {"lx": 99.0}}},
        ):
            try:
                ot.check_stream(op, bad, "stream")
            except ValueError:
                pass
            else:
                raise AssertionError(f"check_stream accepted {bad}")


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for tfun in tests:
        tfun()
        print(f"  PASS  {tfun.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
