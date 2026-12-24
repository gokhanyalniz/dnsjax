r"""Per-mode linear-operator tools on transient-growth exports.

Post-processing for the ``--tg.save_operator`` bundles written by the
transient-growth CLI (``<stem>_tg_op.npz``; storage layout and
coordinate contract: the ``_write_operator_npz`` docstring in
:mod:`dnsjax.analysis.transient_growth`): controllability Gramians
and modes, energy growth curves of **arbitrary** operator matrices
(exported, restricted, or identified), Galerkin restriction, and the
full-state lift used to inject basis vectors with
``scripts/snapshot_perturb.py``.

Coordinates
-----------
Every operator here lives in the export's **energy-orthonormal**
coordinates: a state ``a`` (length ``r_res``) satisfies
`$\lVert a\rVert_2^2 = q^H \mathrm{diag}(w)\, q$` for the full state
`$q = T_\mathrm{lift}\, a$`; conversely `$a = T_\mathrm{proj}\, q$`
(:class:`OperatorData` precomputes both maps).  Hence the plain
matrix 2-norm *is* the energy norm: `$G(t) = \lVert e^{tA}
\rVert_2^2$` (:func:`growth_curve`), a Galerkin restriction onto
orthonormal columns preserves the norm (:func:`restrict`), and the
controllability Gramian with unit-covariance forcing in the energy
inner product is the Lyapunov solution of `$(A, I)$`
(:func:`controllability_gramian`).

JAX and SciPy
-------------
The dense time sweeps (:func:`growth_curve`,
:func:`projected_growth_curve`, :func:`input_response_curve`) run
batched ``expm`` + SVD on the JAX default device -- GPU-capable; enable
float64 first, through
``bootstrap.configure_jax_platform(..., double_precision=True)``, or
they raise.  JAX is imported inside those functions only, so importing
this module (and the Gramian path, which is NumPy/SciPy) stays
JAX-free.  SciPy, a dependency of the lab (and of JAX), is likewise
imported lazily.

CLI
---
Compute and save leading controllability modes (the injection basis
for ensemble response experiments)::

    python -m dnsjax_lab.analysis.response.operator_tools \
        --operator U_mean_tg_op.npz --n-modes 30 --out U_mean_cont.npz

writes ``profiles_{i2}_{i3}`` (``(m, C, Ny)`` full-state profiles,
unit energy norm, consumable by ``snapshot_perturb.py
--perturb.modes_npz``) and ``gram_eigvals_{i2}_{i3}`` per mode present in the
operator bundle (or a ``--modes "i2,i3;..."`` subset).  NumPy/SciPy
only -- no JAX, no device.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "OperatorData",
    "available_modes",
    "load_operator",
    "controllability_gramian",
    "controllability_modes",
    "lift_modes",
    "load_modes_npz",
    "profiles_sha256",
    "recover_basis",
    "save_modes_npz",
    "generator_line",
    "growth_curve",
    "identified_growth",
    "input_response_curve",
    "projected_growth_curve",
    "restrict",
]


# ── Loading ──────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class OperatorData:
    """One mode's exported operator, with the coordinate maps.

    ``A`` (``r_res x r_res``) is the reduced generator in
    energy-orthonormal coordinates; ``lam = eig(A)``.  ``T_proj``
    (``r_res x n``) maps a full component-major state vector
    (``c*Ny + j``) to those coordinates; ``T_lift`` (``n x r_res``)
    is its right inverse onto the resolved subspace.  ``meta`` holds
    the bundle's global keys (system, grids, provenance JSON).
    """

    i2: int
    i3: int
    A: np.ndarray
    lam: np.ndarray
    Q: np.ndarray
    F: np.ndarray
    V: np.ndarray
    T_proj: np.ndarray
    T_lift: np.ndarray
    w_diag: np.ndarray
    y: np.ndarray
    system: str
    family: str
    k_metric: float
    volume_fac: float
    meta: dict
    #: The mode's physical wavenumbers (``mode_wn2`` / ``mode_wn3``):
    #: `$(k_z, k_x)$` Cartesian, `$(m, k_{ax})$` otherwise.
    wn: tuple[float, float] = (float("nan"), float("nan"))


def available_modes(path: str | Path) -> list[tuple[int, int]]:
    """The ``(i2, i3)`` modes present in an operator bundle."""
    with np.load(path) as npz:
        return [
            (int(a), int(b))
            for a, b in zip(npz["mode_i2"], npz["mode_i3"], strict=True)
        ]


def load_operator(path: str | Path, i2: int, i3: int) -> OperatorData:
    """Load one mode's operator from a ``<stem>_tg_op.npz`` bundle."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as npz:
        modes = list(
            zip(npz["mode_i2"].tolist(), npz["mode_i3"].tolist(), strict=True)
        )
        if (i2, i3) not in modes:
            raise KeyError(
                f"mode ({i2},{i3}) is not in {path} (modes: {modes})"
            )
        row = modes.index((i2, i3))
        sfx = f"_{i2}_{i3}"
        a_mat = np.asarray(npz["A" + sfx])
        q_mat = np.asarray(npz["Q" + sfx])
        f_mat = np.asarray(npz["F" + sfx])
        v_mat = np.asarray(npz["V" + sfx])
        lam = np.asarray(npz["lam" + sfx])
        meta = {
            k: npz[k]
            for k in (
                "readme",
                "system",
                "family",
                "params_json",
                "tg_config_json",
                "profile_file",
                "component_labels",
                "code_grid",
                "profile_on_grid",
                "energy_weights",
                "tg_dt",
                "volume_fac",
                "t_grid",
            )
        }
        k_metric = float(npz["mode_k_metric"][row])
        wn = (float(npz["mode_wn2"][row]), float(npz["mode_wn3"][row]))
    t_proj = q_mat.conj().T @ f_mat @ v_mat.conj().T
    t_lift = v_mat @ np.linalg.solve(f_mat, q_mat)
    return OperatorData(
        i2=i2,
        i3=i3,
        A=a_mat,
        lam=lam,
        Q=q_mat,
        F=f_mat,
        V=v_mat,
        T_proj=t_proj,
        T_lift=t_lift,
        w_diag=np.asarray(meta["energy_weights"], dtype=float),
        y=np.asarray(meta["code_grid"], dtype=float),
        system=str(meta["system"]),
        family=str(meta["family"]),
        k_metric=k_metric,
        volume_fac=float(meta["volume_fac"]),
        meta=meta,
        wn=wn,
    )


def box_lengths(cartesian: bool) -> list[tuple[str, str]]:
    """The ``geo`` fields that set the wavenumbers: ``(public, internal)``.

    A sidecar records the public names and an export the internal ones:
    the axial length is ``geo.lz`` on the pipe and the annulus.
    """
    if cartesian:
        return [("lx", "lx"), ("lz", "lz")]
    return [("lz", "lx"), ("m0", "m0")]


def check_stream(op: OperatorData, probe_meta: dict, source: str) -> None:
    r"""Refuse a probe stream whose coordinates *op* does not describe.

    ``T_proj`` acts on the operator's wall-normal nodes (``code_grid``)
    at one physical wavenumber pair, so a stream recorded on other
    nodes, or whose ``(i2, i3)`` names another wavenumber (another
    ``res.nz`` / ``res.nx``, another box), would project silently onto
    the wrong coordinates.  *probe_meta* is the stream's sidecar
    (``probes.json``): its nodes must be the operator's (as a set, to
    round-off), its integer harmonics at ``(op.i2, op.i3)`` the
    operator's wavenumbers over the export's box, and its own box, when
    it records one, the export's (also the length a mode with a zero
    wavenumber along it does not depend on).  *source* names the stream
    in the message.
    """
    import json

    y = np.sort(np.asarray(probe_meta["wall_normal_grid"], dtype=float))
    y_op = np.sort(op.y)
    tol = 1e-6 * max(1.0, float(np.abs(y_op).max()))
    if y.shape != y_op.shape or not np.allclose(y, y_op, rtol=0, atol=tol):
        raise ValueError(
            f"{source}: the probe stream's wall-normal grid differs from "
            "the operator bundle's (code_grid); export the operator on "
            "the run's grid"
        )
    modes = [tuple(m) for m in probe_meta["modes"]]
    q2, q3 = probe_meta["wavenumbers"][modes.index((op.i2, op.i3))]
    geo = json.loads(str(op.meta["params_json"]))["geo"]
    cartesian = op.family == "cartesian"
    h2 = op.wn[0] * geo["lz"] / (2 * np.pi) if cartesian else op.wn[0]
    h3 = op.wn[1] * geo["lx"] / (2 * np.pi)
    if not np.allclose([h2, h3], [q2, q3], rtol=0, atol=1e-6):
        raise ValueError(
            f"{source}: mode ({op.i2},{op.i3}) is the harmonic pair "
            f"({q2}, {q3}) in the probe stream but ({h2:.6g}, {h3:.6g}) "
            "in the operator bundle (another resolution or box)"
        )
    p_geo = probe_meta.get("params", {}).get("geo", {})
    for public, internal in box_lengths(cartesian):
        if public in p_geo and not np.isclose(
            float(p_geo[public]), float(geo[internal]), rtol=1e-12
        ):
            raise ValueError(
                f"{source}: geo.{public} = {p_geo[public]} in the probe "
                f"stream but {geo[internal]} in the operator bundle"
            )


# ── Controllability ──────────────────────────────────────────────


def controllability_gramian(a: np.ndarray) -> np.ndarray:
    r"""Controllability Gramian `$X$`: `$AX + XA^H + I = 0$`.

    In energy-orthonormal coordinates, with white forcing of unit covariance in
    the energy inner product, `$X$` is both the (infinite-horizon)
    controllability Gramian and the steady forced covariance -- the
    stochastic-forcing analysis of shear flows in Farrell & Ioannou, *Phys.
    Fluids A* **5**, 2600 (1993), and *J. Atmos. Sci.* **53**, 2025 (1996).
    Requires a stable `$A$`.  Solved by SciPy's Bartels-Stewart solver;
    the result is Hermitian-symmetrized.
    """
    a = np.asarray(a)
    abscissa = float(np.max(np.linalg.eigvals(a).real))
    if abscissa >= 0.0:
        raise ValueError(
            f"A is not stable (spectral abscissa {abscissa:+.3e}); "
            "the infinite-horizon Gramian does not exist"
        )
    from scipy.linalg import solve_continuous_lyapunov

    x = solve_continuous_lyapunov(a, -np.eye(a.shape[0], dtype=complex))
    return 0.5 * (x + x.conj().T)


def controllability_modes(
    a: np.ndarray, m: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Leading controllability modes of the generator ``a``.

    Returns ``(gram_eigvals, P)``: all Gramian eigenvalues in
    descending order, and the leading ``m`` orthonormal eigenvectors
    as columns of ``P`` (``r_res x m``; ``m = r_res`` when ``None``).
    Orthonormal in the energy inner product by construction.

    Pick ``m`` from the eigenvalue decay: the discarded tail's share
    of ``sum(gram_eigvals)`` is the neglected fraction of the
    white-forced steady variance, and downstream results (restricted
    growth curves, identified operators) should be insensitive to
    raising ``m`` further.  Each kept mode costs one ensemble tree in
    the direct-identification pipeline, so keep ``m`` as small as
    that insensitivity allows.
    """
    x = controllability_gramian(a)
    vals, vecs = np.linalg.eigh(x)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    if m is not None:
        if not (1 <= m <= vecs.shape[1]):
            raise ValueError(f"m = {m} out of range (1..{vecs.shape[1]})")
        vecs = vecs[:, :m]
    return vals, vecs


def lift_modes(op: OperatorData, p: np.ndarray) -> np.ndarray:
    """Lift basis columns to full-state profiles ``(m, C, Ny)``.

    Each column of *p* (energy-orthonormal coordinates) becomes a
    ``(C, Ny)`` complex profile in the stored component basis with
    unit energy norm -- directly consumable by
    ``snapshot_perturb.py`` (which rescales by its amplitude
    convention anyway).
    """
    ny = op.y.shape[0]
    full = (op.T_lift @ p).T  # (m, n)
    return full.reshape(full.shape[0], -1, ny)


def load_modes_npz(
    path: str | Path, i2: int, i3: int, n: int | None = None
) -> np.ndarray:
    """Lifted mode profiles from a :func:`save_modes_npz` bundle.

    Returns the ``profiles_{i2}_{i3}`` array (``(m, C, Ny)``
    full-state profiles), truncated to the leading *n* when given.
    Shared by the ensemble, LIM and SSI identifications; the runtime
    forcing reads and checks the bundle itself
    (:meth:`dnsjax_lab.extensions.forcing.StochasticForcer._load_profiles`).
    """
    path = Path(path)
    key = f"profiles_{i2}_{i3}"
    with np.load(path, allow_pickle=False) as npz:
        if key not in npz:
            have = [k for k in npz.files if k.startswith("profiles")]
            raise KeyError(f"{path} has no {key!r} (available: {have})")
        arr = np.asarray(npz[key])
    if n is not None:
        if not (1 <= n <= arr.shape[0]):
            raise ValueError(
                f"n = {n} out of range ({key} holds {arr.shape[0]} modes)"
            )
        arr = arr[:n]
    return arr


def profiles_sha256(profiles: Iterable[np.ndarray]) -> str:
    """SHA-256 of the channel profiles a forced run kicks with.

    *profiles* are the ``(m, C, Ny)`` arrays of the forced modes, in
    their order, cut to the channels used: what ``forcing.json``
    records and :mod:`.ssi` compares its basis with.
    """
    h = hashlib.sha256()
    for arr in profiles:
        h.update(np.ascontiguousarray(arr, dtype=complex).tobytes())
    return h.hexdigest()


def recover_basis(
    op: OperatorData, lifted: np.ndarray, atol: float = 1e-8
) -> np.ndarray:
    r"""Recover the orthonormal basis `$P$` from lifted profiles.

    *lifted* is ``(m, C, Ny)`` full-state profiles that were produced
    as `$T_\mathrm{lift} p_j$` (e.g. :func:`lift_modes` output stored
    by :func:`save_modes_npz`); since `$T_\mathrm{proj}
    T_\mathrm{lift} = I$`, projecting them recovers the coordinate
    columns exactly.  Returns `$P$` (``r_res x m``) and raises when
    `$P^H P$` deviates from the identity beyond *atol* -- the
    telltale of pairing the profiles with the wrong operator bundle
    (or a regridded / hand-altered basis).
    """
    lifted = np.asarray(lifted)
    m = lifted.shape[0]
    p = (lifted.reshape(m, -1) @ op.T_proj.T).T  # (r_res, m)
    gram_err = float(np.max(np.abs(p.conj().T @ p - np.eye(m))))
    if gram_err > atol:
        raise ValueError(
            f"basis recovery failed (max |P^H P - I| = {gram_err:.2e}); "
            "the profiles do not match this operator bundle"
        )
    return p


def save_modes_npz(
    path: str | Path,
    ops: list[OperatorData],
    n_modes: int,
    operator_file: str | Path,
) -> None:
    """Compute + save leading controllability modes for each *op*.

    Writes ``profiles_{i2}_{i3}`` (``(m, C, Ny)`` lifted profiles)
    and ``gram_eigvals_{i2}_{i3}`` per operator, with the grid /
    system keys ``snapshot_perturb.py --perturb.modes_npz`` checks.
    """
    if not ops:
        raise ValueError("no operators given")
    out: dict[str, Any] = {
        "readme": (
            "dnsjax controllability modes. profiles_{i2}_{i3}: "
            "(m, C, Ny) full-state profiles (stored component "
            "basis, unit energy norm), the leading eigenvectors of "
            "the controllability Gramian of the exported reduced "
            "generator; gram_eigvals_{i2}_{i3}: all Gramian "
            "eigenvalues, descending."
        ),
        "system": ops[0].system,
        "family": ops[0].family,
        "code_grid": ops[0].y,
        "component_labels": ops[0].meta["component_labels"],
        "operator_file": str(operator_file),
        "params_json": ops[0].meta["params_json"],
        "n_modes": int(n_modes),
        "mode_i2": np.asarray([op.i2 for op in ops]),
        "mode_i3": np.asarray([op.i3 for op in ops]),
    }
    for op in ops:
        vals, p = controllability_modes(op.A, n_modes)
        sfx = f"_{op.i2}_{op.i3}"
        out["profiles" + sfx] = lift_modes(op, p)
        out["gram_eigvals" + sfx] = vals
    np.savez(path, **out)
    print(f"[operator_tools] wrote {path}")


# ── Growth curves (JAX; batched expm + SVD) ──────────────────────


def _require_x64() -> None:
    import jax

    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "growth curves need float64: call bootstrap."
            "configure_jax_platform(..., double_precision=True) first"
        )


def _sweep_propagator(
    a: np.ndarray, ts: np.ndarray, t_chunk: int, measure: Callable[[Any], Any]
) -> np.ndarray:
    r"""*measure* of `$e^{tA}$` at each of *ts*, *t_chunk* at a time.

    ``jax.scipy.linalg.expm`` returns NaN once a matrix needs more
    squarings than its static ``max_squarings`` (16 by default, a
    1-norm of `$\sim 7\times 10^5$`), so the limit is what the largest
    `$\lVert tA\rVert_1$` here needs: JAX squares until the scaled norm
    is below 10.8, twice the double-precision Pade bound.
    """
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import expm

    _require_x64()
    a = np.asarray(a, dtype=complex)
    ts = np.asarray(ts, dtype=float)
    if ts.size == 0:
        return np.zeros(0, dtype=float)
    norm = float(np.max(np.abs(ts)) * np.linalg.norm(a, 1))
    if not math.isfinite(norm):
        raise ValueError("the operator or the times hold a non-finite value")
    squarings = math.ceil(math.log2(max(norm / 4.0, 1.0)))
    a_dev = jnp.asarray(a)

    @jax.jit
    def _chunk(ts_dev: Any) -> Any:
        return jax.vmap(
            lambda t: measure(expm(t * a_dev, max_squarings=squarings))
        )(ts_dev)

    return np.concatenate(
        [
            np.asarray(_chunk(jnp.asarray(ts[lo : lo + t_chunk])))
            for lo in range(0, len(ts), t_chunk)
        ]
    )


def growth_curve(
    a: np.ndarray, ts: np.ndarray, t_chunk: int = 16
) -> np.ndarray:
    r"""Optimal energy growth `$G(t) = \lVert e^{tA}\rVert_2^2$`.

    For **any** generator matrix in energy-orthonormal coordinates
    (an exported ``A``, a :func:`restrict` restriction, or an
    identified operator).  Batched ``expm`` + SVD on the JAX default
    device, ``t_chunk`` horizons at a time -- a batch-size/memory
    knob only (device memory scales with ``t_chunk * r_res**2``):
    raise it for throughput on long time grids with small operators,
    lower it if a large ``r_res`` runs out of device memory.
    """
    import jax.numpy as jnp

    return _sweep_propagator(
        a, ts, t_chunk, lambda e: jnp.linalg.svd(e, compute_uv=False)[0] ** 2
    )


def projected_growth_curve(
    a: np.ndarray, p: np.ndarray, ts: np.ndarray, t_chunk: int = 16
) -> np.ndarray:
    r"""Growth of the projected propagator, `$\lVert P^H e^{tA} P\rVert_2^2$`.

    What the ensemble and the forced (``ssi``) identification on the
    basis *p* (orthonormal columns) measure at each horizon in the
    noise-free linear limit: `$M(\tau) = P^H e^{\tau A} P$`.  The
    limit of the unforced one is another matrix, and this one only on a
    basis invariant under the covariance (:mod:`.lim`).
    `$P^H e^{\tau A} P$` is a semigroup, and so equals
    :func:`growth_curve` of :func:`restrict` (`$e^{\tau P^H A P}$`), when
    the span of *p* is invariant under *a* or its adjoint; on a general
    truncated basis the two differ, and the identified generator drifts
    with the horizon for that reason alone.  Batched like
    :func:`growth_curve` (*t_chunk*).
    """
    import jax.numpy as jnp

    p_dev = np.asarray(p, dtype=complex)
    return _sweep_propagator(
        a,
        ts,
        t_chunk,
        lambda e: (
            jnp.linalg.svd(p_dev.conj().T @ e @ p_dev, compute_uv=False)[0]
            ** 2
        ),
    )


def input_response_curve(
    a: np.ndarray, a0: np.ndarray, ts: np.ndarray, t_chunk: int = 16
) -> np.ndarray:
    r"""Energy growth of one input *a0* over the times *ts*.

    `$\lVert e^{tA}a_0\rVert_2^2 / \lVert a_0\rVert_2^2$`: the predicted growth
    of a specific injected input -- :func:`growth_curve` is only its envelope,
    and the two agree at the optimal input/horizon pair alone.  Same
    ``t_chunk`` batching knob as :func:`growth_curve`.
    """
    import jax.numpy as jnp

    a0 = np.asarray(a0, dtype=complex)
    norm0 = float(np.sum(np.abs(a0) ** 2))
    if norm0 == 0.0:
        raise ValueError("a0 is zero")
    return _sweep_propagator(
        a, ts, t_chunk, lambda e: jnp.sum(jnp.abs(e @ a0) ** 2) / norm0
    )


def restrict(a: np.ndarray, p: np.ndarray) -> np.ndarray:
    r"""Galerkin restriction `$P^H A P$` onto orthonormal columns.

    With *p* orthonormal (e.g. :func:`controllability_modes` output)
    the restricted operator lives in the same energy-orthonormal
    convention, so :func:`growth_curve` applies unchanged.
    """
    p = np.asarray(p)
    gram_err = float(np.max(np.abs(p.conj().T @ p - np.eye(p.shape[1]))))
    if gram_err > 1e-10:
        raise ValueError(
            f"restriction columns are not orthonormal (max "
            f"|P^H P - I| = {gram_err:.2e})"
        )
    return p.conj().T @ np.asarray(a) @ p


# ── An identified generator beside the exported one ──────────────


def identified_growth(
    l_id: np.ndarray, a: np.ndarray, basis: np.ndarray | None, ts: np.ndarray
) -> dict[str, np.ndarray]:
    r"""The three growth curves an identification saves.

    ``G_id`` is the identified *l_id*'s, ``G_ref`` that of the exported
    *a* restricted to *basis* (:func:`restrict`) and ``G_proj`` the
    projected propagator's (:func:`projected_growth_curve`), which the
    fit measures in its own limit.  Without a *basis* (``None``: the
    whole resolved space) the last two are one curve, that of *a*.
    """
    out = {"G_id": growth_curve(l_id, ts)}
    if basis is None:
        out["G_ref"] = out["G_proj"] = growth_curve(a, ts)
    else:
        out["G_ref"] = growth_curve(restrict(a, basis), ts)
        out["G_proj"] = projected_growth_curve(a, basis, ts)
    return out


def generator_line(result: dict, growth: dict[str, np.ndarray]) -> str:
    """An identified generator's stability and growth, for a summary.

    *result* is an identification's (``spectral_abscissa``, ``stable``),
    *growth* its :func:`identified_growth`.
    """
    off = np.abs(growth["G_id"] - growth["G_ref"]) / growth["G_ref"]
    return (
        f"spectral abscissa {result['spectral_abscissa']:+.4e} "
        f"({'stable' if result['stable'] else 'UNSTABLE'}), "
        f"max |G_id - G_ref|/G_ref = {float(np.max(off)):.3g}"
    )


# ── CLI ──────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """Controllability-mode export CLI (see the module docstring)."""
    p = argparse.ArgumentParser(
        prog="python -m dnsjax_lab.analysis.response.operator_tools",
        description="Controllability modes from a transient-growth "
        "operator bundle.",
        allow_abbrev=False,
    )
    p.add_argument("--operator", required=True, help="<stem>_tg_op.npz bundle")
    p.add_argument(
        "--modes",
        default="all",
        help='"all" (every mode in the bundle) or "i2,i3;..."',
    )
    p.add_argument(
        "--n-modes",
        type=int,
        default=30,
        help="leading controllability modes kept per mode (pick from "
        "the gram_eigvals decay; see controllability_modes)",
    )
    p.add_argument("--out", required=True, help="output npz path")
    args = p.parse_args(argv)

    have = available_modes(args.operator)
    if args.modes.strip() == "all":
        wanted = have
    else:
        from dnsjax.harmonics import parse_mode_pairs

        wanted = parse_mode_pairs(args.modes)
        missing = [m for m in wanted if m not in have]
        if missing:
            raise SystemExit(
                f"modes {missing} are not in {args.operator} "
                f"(available: {have})"
            )
    ops = [load_operator(args.operator, i2, i3) for i2, i3 in wanted]
    n_modes = min(args.n_modes, min(op.A.shape[0] for op in ops))
    if n_modes != args.n_modes:
        print(
            f"[operator_tools] n-modes reduced to {n_modes} (the "
            "smallest resolved rank)."
        )
    save_modes_npz(args.out, ops, n_modes, args.operator)
    for op in ops:
        print(
            f"  mode ({op.i2},{op.i3}): r_res = {op.A.shape[0]}, "
            f"spectral abscissa {float(np.max(op.lam.real)):+.4e}"
        )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(None))
