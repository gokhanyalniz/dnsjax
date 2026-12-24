r"""LIM identification tests (``dnsjax_lab.analysis.response.lim``).

All offline (no solver runs; the probe streams are synthesized, the
operator bundle comes from a real transient-growth
``--tg.save_operator`` subprocess, ``_common.operator_artifacts``):

1. **Estimator exactness**: for noiseless linear data
   ``b_k = e^{k Delta L} b_0`` (``Delta`` the probe interval) the
   lag-consistent overlap estimator returns ``M(tau) = e^{tau L}`` to
   roundoff (single segment and pooled segments), and
   ``identify_generator`` recovers ``L``.  Ill-excited coordinates
   raise the conditioning error.
2. **Statistical recovery**: on an exactly discretized
   Ornstein-Uhlenbeck process (``_ou_series``) LIM recovers ``L`` to
   5 %, and the sample ``C(0)`` matches the controllability Gramian
   to 5 % (the stationary Lyapunov identity).  On two of its
   coordinates it converges to the regression limit, which is the
   projected propagator only on a basis invariant under ``C(0)``.
3. **File pipeline + CLI**: synthetic ``probes.bin`` streams built by
   lifting basis coordinates through a real operator bundle;
   ``identify_lim`` recovers a synthetic generator from a noiseless
   stream (to 1e-6, ``demean=False``), and the CLI, demeaning an OU
   stream of the restricted reference generator, writes a ``G_id``
   that departs from ``G_ref`` by less than a fifth of the growth.
4. **projected_fluctuations units**: ``t_min`` cut, demeaning, the
   projection on a complex basis, and the non-uniform-sample
   rejection.

Usage::

    uv run python lab/tests/response/test_lim.py
"""

from __future__ import annotations

import sys

from _common import (
    IT_PROBES,
    NX,
    NY,
    NZ,
    write_probe_stream,
)
from _common import (
    operator_artifacts as _operator_artifacts,
)
from _common import run as _run

from dnsjax.bootstrap import (
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import (
    Parameters,
    padded_res,
    params,
    update_parameters,
    validate_parameters,
)

update_parameters(
    Parameters(
        phys={"system": "plane-poiseuille"},
        res={
            "nx": NX,
            "ny": NY,
            "nz": NZ,
            "fd_order": 4,
            "double_precision": True,
        },
    )
)
validate_parameters()
padded_res.set_padded_resolution(params)
configure_jax_platform(platform_from_argv())

import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from dnsjax_lab.analysis.response import operator_tools as ot  # noqa: E402
from dnsjax_lab.analysis.response.ensemble import (  # noqa: E402
    identify_generator,
)
from dnsjax_lab.analysis.response.lim import (  # noqa: E402
    identify_lim,
    lagged_propagators,
    projected_fluctuations,
)
from dnsjax_lab.analysis.response.probes import ProbeData  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

DT = float(params.step.dt)
DELTA = IT_PROBES * DT


def _stable_generator(m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
    return a - (np.max(np.linalg.eigvals(a).real) + 1.0) * np.eye(m)


def _trajectory(l_mat: np.ndarray, b0: np.ndarray, nt: int) -> np.ndarray:
    from scipy.linalg import expm

    e_mat = expm(DELTA * l_mat)
    out = np.empty((nt, len(b0)), dtype=complex)
    out[0] = b0
    for k in range(1, nt):
        out[k] = e_mat @ out[k - 1]
    return out


def _ou_series(l_mat: np.ndarray, nt: int, seed: int) -> np.ndarray:
    """Exactly discretized OU samples of ``db = L b + xi``.

    Per-step noise covariance ``Q = X - E X E^H`` (``X`` the
    continuous unit-forcing Lyapunov solution), so the stationary
    covariance is ``X`` and ``C(l) = E^l X`` in expectation; the
    first sample has covariance ``Q``, so the series reaches that
    state after a short transient."""
    from scipy.linalg import expm

    m = l_mat.shape[0]
    e_mat = expm(DELTA * l_mat)
    x_cov = ot.controllability_gramian(l_mat)
    q = x_cov - e_mat @ x_cov @ e_mat.conj().T
    vals, vecs = np.linalg.eigh(0.5 * (q + q.conj().T))
    q_sqrt = vecs @ np.diag(np.sqrt(np.clip(vals, 0.0, None)))

    rng = np.random.default_rng(seed)
    noise = (
        rng.standard_normal((nt, m)) + 1j * rng.standard_normal((nt, m))
    ) / np.sqrt(2.0)
    b = np.empty((nt, m), dtype=complex)
    b[0] = q_sqrt @ noise[0]
    for k in range(1, nt):
        b[k] = e_mat @ b[k - 1] + q_sqrt @ noise[k]
    return b


# ── Estimator exactness ──────────────────────────────────────────────


def test_noiseless_exactness() -> None:
    """Noiseless linear data: M(tau) exact, L recovered, pooled too."""
    from scipy.linalg import expm

    m = 4
    l_true = _stable_generator(m, seed=1)
    rng = np.random.default_rng(2)
    seg1 = _trajectory(
        l_true, rng.standard_normal(m) + 1j * rng.standard_normal(m), 40
    )
    pairs, diag = lagged_propagators([seg1], [1, 3], DELTA)
    for (tau, m_mat), lag in zip(pairs, [1, 3], strict=True):
        assert np.isclose(tau, lag * DELTA)
        assert_allclose(m_mat, expm(tau * l_true), atol=1e-9)
    assert diag["n_samples"] == [39, 37]

    l_hat, _ = identify_generator(pairs)
    assert_allclose(l_hat, l_true, atol=1e-8)

    # Pooling two segments stays exact.
    seg2 = _trajectory(
        l_true, rng.standard_normal(m) + 1j * rng.standard_normal(m), 25
    )
    pairs2, _ = lagged_propagators([seg1, seg2], [2], DELTA)
    assert_allclose(pairs2[0][1], expm(2 * DELTA * l_true), atol=1e-9)


def test_conditioning_rejection() -> None:
    """A coordinate the data never excites raises the C(0) error."""
    m = 3
    l_true = _stable_generator(m, seed=3)
    seg = _trajectory(l_true, np.array([1.0, 0.5, 0.2]) + 0j, 30)
    seg[:, 2] = 0.0  # kill one coordinate
    try:
        lagged_propagators([seg], [1], DELTA)
    except ValueError as e:
        assert "condition" in str(e)
    else:
        raise AssertionError("rank-deficient C(0) was accepted")


# ── Statistical recovery (Ornstein-Uhlenbeck) ────────────────────────


def test_ou_recovery() -> None:
    """LIM on an exactly discretized OU process recovers L to 5 %."""
    m = 4
    l_true = _stable_generator(m, seed=4)
    b = _ou_series(l_true, nt=100_000, seed=5)

    pairs, _ = lagged_propagators([b], [1, 2, 4], DELTA)
    l_hat, _ = identify_generator(pairs)
    err = np.linalg.norm(l_hat - l_true) / np.linalg.norm(l_true)
    assert err < 0.05, err

    # Stationary sample covariance vs the Lyapunov solution.
    x_cov = ot.controllability_gramian(l_true)
    c0 = (b.T @ np.conj(b)) / b.shape[0]
    cov_err = np.linalg.norm(c0 - x_cov) / np.linalg.norm(x_cov)
    assert cov_err < 0.05, cov_err


def test_truncated_basis_limit() -> None:
    r"""On part of the coordinates the limit is a regression.

    `$P^H e^{\tau L} C_0 P (P^H C_0 P)^{-1}$`, which is far from
    `$P^H e^{\tau L} P$` here and equals it for a span invariant under
    `$C_0$` (``lim``'s module docstring).
    """
    from scipy.linalg import expm

    l_true = _stable_generator(5, seed=4)
    c_0 = ot.controllability_gramian(l_true)
    b = _ou_series(l_true, nt=100_000, seed=5)
    e_mat = expm(2 * DELTA * l_true)
    _, vecs = np.linalg.eigh(c_0)
    for p, coincide in ((np.eye(5)[:, :2], False), (vecs[:, -2:], True)):
        pairs, _ = lagged_propagators([b @ np.conj(p)], [2], DELTA)
        limit = (
            p.conj().T @ e_mat @ c_0 @ p @ np.linalg.inv(p.conj().T @ c_0 @ p)
        )
        plain = p.conj().T @ e_mat @ p
        err = np.linalg.norm(pairs[0][1] - limit) / np.linalg.norm(limit)
        gap = np.linalg.norm(plain - limit) / np.linalg.norm(limit)
        assert err < 0.03, err
        assert (gap < 1e-10) if coincide else (gap > 5 * err), (gap, err)


# ── projected_fluctuations units ─────────────────────────────────────


def _probe_data(t: np.ndarray, u: np.ndarray) -> ProbeData:
    """Minimal in-memory ProbeData for one probed mode (3, 0)."""
    return ProbeData(
        t=t,
        u=u,
        modes=np.asarray([[3, 0]]),
        wavenumbers=np.asarray([[3, 0]]),
        y=np.linspace(1.0, -1.0, NY),
        component_labels=["u_x", "u_y", "u_z"],
        meta={"it_probes": IT_PROBES, "dt": DT},
    )


def test_projected_fluctuations_units() -> None:
    n = 3 * NY
    t_proj = np.eye(4, n, dtype=complex)  # first 4 flat entries
    rng = np.random.default_rng(6)
    u = rng.standard_normal((10, 1, 3, NY)) + 1j * rng.standard_normal(
        (10, 1, 3, NY)
    )
    t = np.arange(10) * DELTA

    t_out, b = projected_fluctuations(_probe_data(t, u), t_proj, 3, 0)
    assert b.shape == (10, 4)
    assert_allclose(b.mean(axis=0), 0.0, atol=1e-14)  # demeaned
    flat = u[:, 0].reshape(10, -1)
    assert_allclose(b, flat[:, :4] - flat[:, :4].mean(axis=0), atol=1e-14)

    # On a complex basis: the coordinates P^H a.
    p, _ = np.linalg.qr(
        rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
    )
    _, b = projected_fluctuations(
        _probe_data(t, u), t_proj, 3, 0, p, demean=False
    )
    assert_allclose(b, (p.conj().T @ flat[:, :4].T).T, atol=1e-14)

    # t_min cut.
    t_out, b = projected_fluctuations(
        _probe_data(t, u), t_proj, 3, 0, t_min=4.5 * DELTA
    )
    assert len(t_out) == 5 and t_out[0] >= 4.5 * DELTA

    # Non-uniform samples (an overlapping resume) are rejected.
    t_bad = t.copy()
    t_bad[7:] += DELTA  # a gap
    try:
        projected_fluctuations(_probe_data(t_bad, u), t_proj, 3, 0)
    except ValueError as e:
        assert "uniform" in str(e)
    else:
        raise AssertionError("non-uniform samples were accepted")


# ── File pipeline + CLI on a real operator bundle ────────────────────


def _lifted_stream(
    directory: Path, op: ot.OperatorData, p: np.ndarray, b: np.ndarray
) -> None:
    """Write a probes.bin whose projection reproduces ``b`` exactly:
    ``u = T_lift (P b)`` and ``P^H T_proj u = b``."""
    coords = b @ p.T  # (nt, r_res): a_k = P b_k
    u = (coords @ op.T_lift.T).reshape(b.shape[0], 1, 3, NY)
    directory.mkdir(exist_ok=True)
    write_probe_stream(directory, u, DT)


def test_identify_lim_files_and_cli() -> None:
    """``identify_lim`` and its CLI on lifted synthetic streams (item 3)."""
    with tempfile.TemporaryDirectory() as tmpname:
        tmp = Path(tmpname)
        op_npz, cont_npz = _operator_artifacts(tmp)
        op = ot.load_operator(op_npz, 3, 0)
        p = ot.recover_basis(op, ot.load_modes_npz(cont_npz, 3, 0))
        a_r = ot.restrict(op.A, p)

        # Noiseless data through the full file pipeline: exact.  The
        # synthesized law is a mild synthetic generator, not the
        # physical a_r: a single decaying trajectory of the real
        # operator loses its fast controllability directions within
        # one probe interval and trips the conditioning guard -- LIM
        # needs persistent excitation (the OU stream below provides it
        # for the physical dynamics).
        rng = np.random.default_rng(7)
        l_syn = _stable_generator(4, seed=17)
        run_det = tmp / "run_det"
        _lifted_stream(
            run_det,
            op,
            p,
            _trajectory(
                l_syn,
                rng.standard_normal(4) + 1j * rng.standard_normal(4),
                48,
            ),
        )
        result = identify_lim(
            [run_det],
            3,
            0,
            op_npz,
            lags=[2 * DELTA, 5 * DELTA],
            modes_npz=cont_npz,
            demean=False,
        )
        err = np.linalg.norm(result["L"] - l_syn) / np.linalg.norm(l_syn)
        assert err < 1e-6, err
        assert max(result["residuals"]) < 1e-8

        # Two streams in different frames hold different generators.
        other = tmp / "other_frame"
        shutil.copytree(run_det, other)
        for run, u_grid in ((run_det, 0.0), (other, 0.5)):
            meta = json.loads((run / "probes.json").read_text())
            meta["params"] = {"phys": {"u_grid": u_grid}}
            (run / "probes.json").write_text(json.dumps(meta))
        try:
            identify_lim([run_det, other], 3, 0, op_npz, lags=[2 * DELTA])
        except ValueError as e:
            assert "one frame" in str(e), e
        else:
            raise AssertionError("streams of two frames were pooled")

        # Stationary OU stream through the CLI (default demeaning).
        run_ou = tmp / "run_ou"
        _lifted_stream(run_ou, op, p, _ou_series(a_r, nt=20_000, seed=8))
        out = tmp / "lim.npz"
        _run(
            [
                sys.executable,
                "-m",
                "dnsjax_lab.analysis.response.lim",
                "--probes",
                str(run_ou),
                "--mode",
                "3,0",
                "--operator",
                str(op_npz),
                "--modes-npz",
                str(cont_npz),
                "--lags",
                f"{2 * DELTA},{5 * DELTA}",
                "--out",
                str(out),
            ]
        )
        with np.load(out) as z:
            assert z["G_id"].shape == z["G_ref"].shape == z["t_grid"].shape
            assert bool(z["stable"])
            # G_ref rises by 2 % only, so the error is measured against
            # that rise: 0.005 to 0.13 over six seeds, 1 for G_id = 1.
            err = np.max(np.abs(z["G_id"] - z["G_ref"]))
            rel = err / (np.max(z["G_ref"]) - 1.0)
            assert rel < 0.2, rel


# ── Runner ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for tfun in tests:
        tfun()
        print(f"  PASS  {tfun.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
