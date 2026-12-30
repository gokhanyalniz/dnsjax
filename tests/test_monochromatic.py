r"""First-principles checks of the Kolmogorov diagnostics and step.

Pins every stats column of the triply-periodic monochromatic flow, in a
box tilted by ``TILT``, against an independent full-spectrum NumPy
evaluation on a random divergence-free band-limited state:

- ``E'``: Parseval `$\sum_k \|\hat{u}'_k\|^2 / 2$` over the full
  (Hermitian-completed) mode set;
- ``E'_s,00``, ``E'_n,00``: the same sum over the `$k_x = k_z = 0$`
  modes alone, of the velocity along `$\hat{\mathbf{e}}$` (below) and
  across it;
- ``E``: the same sum for `$\mathbf{u}' + \mathbf{U}$` with the
  Kolmogorov base flow added spectrally;
- ``I``: `$\langle \mathbf{F}\cdot\mathbf{u}\rangle$` with the forcing
  `$\mathbf{F} = F\,\sin(2\pi y/L_y)\,\hat{\mathbf{e}}$`,
  `$\hat{\mathbf{e}} = (\cos\theta, 0, \sin\theta)$`, placed at its
  `$\pm q_f$` coefficients;
- ``D``: `$\nu\,\langle|\nabla \mathbf{u}|^2\rangle
  = \sum_k k^2 \|\hat{u}_k\|^2 / \mathrm{Re}$` -- the guard for the
  Hermitian real-FFT weight (2 for `$k_x > 0$`) in ``get_enstrophy``:
  dropping it under-counts a generic field's dissipation by ~2x.

The mean streamwise velocity of ``profile.dat`` is pinned on the same
state against its Fourier sum, the base flow added in physical space.

All references sum the *stored* modes with the ``k_metric`` weight,
which makes them equal both the full-spectrum Parseval sum and the
physical-space `$\langle|\nabla u|^2\rangle$`.  The laminar limit
(zero perturbation) is pinned too: `$E = E_{\mathrm{lam}}$`,
`$I = D = I_{\mathrm{lam}}$`, `$E' = 0$` and its parts too.

One converged ``iterative-cn`` step is pinned as well, at the launch
``dt`` and at another set by ``set_dt``, against the same
implicit equation solved here (``_reference_step``): the nonlinear and
base-flow terms in convective form, evaluated on a finer grid, where
the solver uses the rotational form on its padded one; the pressure by
projection.  It runs at an implicitness away from 1/2 (``IMPLICITNESS``),
since at 1/2 the weights of the two time levels are equal and
exchanging them would change nothing.

Offline, in-process, on one CPU device or, under ``--mesh``, on four
forced ones in a `$(2, 2)$` mesh.  The singletons are configured once at
module top (via ``update_parameters`` -- the tilt factors and the flow
derive hook only run there, and ``unit_force`` reads
``derived_params.cos_tilt``).

Run as a script::

    uv run python tests/test_monochromatic.py [--mesh]
"""

import os
import sys

import numpy as np

sys.stdout.reconfigure(line_buffering=True)

NP = 2 if "--mesh" in sys.argv else 1  # devices along each mesh axis
if NP > 1:  # before JAX starts
    os.environ["XLA_FLAGS"] = (
        f"--xla_force_host_platform_device_count={NP * NP}"
    )

from dnsjax.bootstrap import (  # noqa: E402
    configure_jax_platform,
    platform_from_argv,
)
from dnsjax.parameters import (  # noqa: E402
    Distribution,
    Geometry,
    Parameters,
    Physics,
    Resolution,
    TimeStepping,
    padded_res,
    params,
    update_parameters,
)

# ── Configure singletons (before importing sharding/geometry) ────────
NX, NY, NZ = 16, 16, 16
RE = 40.0
TILT = 30.0  # degrees
IMPLICITNESS, DT = 0.7, 0.01
update_parameters(
    Parameters(
        dist=Distribution(np0=NP, np1=NP),
        phys=Physics(system="kolmogorov", re=RE),
        geo=Geometry(lx=4.0, lz=4.0, tilt_degree=TILT),
        res=Resolution(nx=NX, ny=NY, nz=NZ, double_precision=True),
        step=TimeStepping(
            dt=DT,
            implicitness=IMPLICITNESS,
            corrector_tolerance=1e-14,
            max_corrector_iterations=40,
        ),
    )
)
padded_res.set_padded_resolution(params)

configure_jax_platform(platform_from_argv(), double_precision=True)

from dnsjax.flows.triply_periodic.monochromatic import (  # noqa: E402
    flow,
    get_stats,
    get_streamwise_profile,
    predict_and_fully_correct,
    set_dt,
)
from dnsjax.ic.random_field import generate_random_state  # noqa: E402

LY = 4.0  # fixed shear-direction box length (triply_periodic.ly)
#: The base flow's direction, `$(\cos\theta, 0, \sin\theta)$`.
DIRECTION = np.array([np.cos(np.radians(TILT)), 0.0, np.sin(np.radians(TILT))])


def _harmonics(n: int) -> np.ndarray:
    q = (np.arange(n) + n // 2) % n - n // 2
    return np.concatenate([q[: n // 2], q[n // 2 + 1 :]])


def _reference_stats(u: np.ndarray) -> dict[str, float]:
    """Full-spectrum reference of every column, for a stored layout."""
    ky = _harmonics(NY)[:, None, None] * (2 * np.pi / LY)
    kz = _harmonics(NZ)[None, :, None] * (2 * np.pi / params.geo.lz)
    kx = np.arange(NX // 2)[None, None, :] * (2 * np.pi / params.geo.lx)
    k2 = kx**2 + ky**2 + kz**2
    k_metric = np.where(kx == 0, 1.0, 2.0)

    # Base flow U = sin(2 pi y / L_y) along DIRECTION: -+0.5j at
    # ky-index of +-1, mean kz = kx = 0 slot.  Forcing F = nu k_f^2 U at
    # the same slots.
    base = np.zeros_like(u)
    base[:, 1, 0, 0] = -0.5j * DIRECTION
    base[:, NY - 2, 0, 0] = 0.5j * DIRECTION
    u_total = u + base
    f_hat = np.pi**2 / (4 * RE) * base

    def _parseval(a: np.ndarray, w: np.ndarray) -> float:
        return float(np.sum(w * np.abs(a) ** 2).real)

    e_pert = _parseval(u, k_metric) / 2
    e_tot = _parseval(u_total, k_metric) / 2
    energy_input = float(np.sum(k_metric * np.conj(f_hat) * u_total).real)
    dissipation = _parseval(u_total, k_metric * k2) / RE
    mean = u[:, :, 0, 0]
    across = np.array([-DIRECTION[2], 0.0, DIRECTION[0]])
    return {
        "E'": e_pert,
        "E'_s,00": float(np.sum(np.abs(DIRECTION @ mean) ** 2)) / 2,
        "E'_n,00": float(np.sum(np.abs(across @ mean) ** 2)) / 2,
        "E": e_tot,
        "I": energy_input,
        "D": dissipation,
    }


def _reference_step(u: np.ndarray, dt: float) -> np.ndarray:
    """One converged Crank-Nicolson step of *u*, stored layout."""
    n = 2 * NX  # products of two stored modes stay below its Nyquist
    k = np.stack(
        np.broadcast_arrays(
            np.arange(NX // 2)[None, None, :] * (2 * np.pi / params.geo.lx),
            _harmonics(NY)[:, None, None] * (2 * np.pi / LY),
            _harmonics(NZ)[None, :, None] * (2 * np.pi / params.geo.lz),
        )
    )
    k2 = np.sum(k**2, axis=0)
    slots = np.ix_(_harmonics(NY), _harmonics(NZ), np.arange(NX // 2))

    def to_phys(a: np.ndarray) -> np.ndarray:
        full = np.zeros((*a.shape[:-3], n, n, n // 2 + 1), dtype=complex)
        full[(..., *slots)] = a
        return np.fft.irfftn(full, s=(n, n, n), axes=(-3, -2, -1)) * n**3

    def rhs(a: np.ndarray) -> np.ndarray:
        y = np.arange(n) * (LY / n)
        kf = 2 * np.pi / LY
        base = DIRECTION[:, None, None, None] * np.sin(kf * y)[:, None, None]
        shear = (
            DIRECTION[:, None, None, None] * kf * np.cos(kf * y)[:, None, None]
        )
        vel = to_phys(a)
        grad = to_phys(1j * k[:, None] * a[None])  # [j, i] = d_j u_i
        adv = np.einsum("j...,ji...->i...", vel + base, grad) + vel[1] * shear
        out = -np.fft.rfftn(adv, axes=(-3, -2, -1))[(..., *slots)] / n**3
        k2_safe = np.where(k2 > 0, k2, 1.0)
        out -= k * np.sum(k * out, axis=0) / k2_safe
        out[:, 0, 0, 0] = 0.0  # the mean velocity is held
        return out

    explicit = u * (1 / dt - (1 - IMPLICITNESS) * k2 / RE)
    explicit = explicit + (1 - IMPLICITNESS) * rhs(u)
    new = u
    for _ in range(60):
        old = new
        new = (explicit + IMPLICITNESS * rhs(old)) / (
            1 / dt + IMPLICITNESS * k2 / RE
        )
        if np.max(np.abs(new - old)) < 1e-16:
            break
    return new


def main() -> None:
    failed = 0

    # Random divergence-free band-limited state, its mesh padding (the
    # spanwise axis has any under ``--mesh``) cut off for the reference.
    # (kolmogorov defers ``init.random_mean_flow``: the periodic mean
    # mode is a passive Galilean shift the solver re-zeroes anyway, so
    # the generator drops it unconditionally.)
    state = generate_random_state(1.0, 0.4, 0.4, 0.14, seed=7)
    assert len(state.sharding.device_set) == NP * NP
    stored = np.s_[:, :, : NZ - 1, : NX // 2]
    u = np.asarray(state)[stored]
    assert u.shape == (3, NY - 1, NZ - 1, NX // 2), u.shape

    stats = {k: float(v) for k, v in get_stats(state).items()}
    ref = _reference_stats(u)
    assert stats.keys() == ref.keys(), sorted(stats.keys() ^ ref.keys())
    for name in ref:
        rel = abs(stats[name] - ref[name]) / max(abs(ref[name]), 1e-300)
        ok = rel < 1e-12
        print(
            f"  {'PASS' if ok else 'FAIL'}  random-state {name}: "
            f"stats {stats[name]:+.12e}  ref {ref[name]:+.12e}  "
            f"rel {rel:.2e}"
        )
        failed += 0 if ok else 1

    y = np.arange(NY) * (LY / NY)
    waves = np.exp(2j * np.pi / LY * np.outer(y, _harmonics(NY)))
    want = (waves @ (DIRECTION @ u[:, :, 0, 0])).real
    want += np.sin(2 * np.pi * y / LY)
    err = np.max(np.abs(np.asarray(get_streamwise_profile(state)) - want))
    ok = err < 1e-14
    print(f"  {'PASS' if ok else 'FAIL'}  random-state profile: {err:.2e}")
    failed += 0 if ok else 1

    # Laminar limit: E = E_lam, I = D = I_lam, E' = 0.
    import jax.numpy as jnp

    zeros = jnp.zeros_like(state)
    lam = {k: float(v) for k, v in get_stats(zeros).items()}
    i_lam = float(np.pi**2 / (8 * RE))
    checks = {
        "E": (lam["E"], float(flow.ekin_lam)),
        "I": (lam["I"], i_lam),
        "D": (lam["D"], i_lam),
        "E'": (lam["E'"], 0.0),
        "E'_s,00": (lam["E'_s,00"], 0.0),
        "E'_n,00": (lam["E'_n,00"], 0.0),
    }
    for name, (got, want) in checks.items():
        ok = abs(got - want) < 1e-14
        print(
            f"  {'PASS' if ok else 'FAIL'}  laminar {name}: "
            f"got {got:+.12e}  want {want:+.12e}"
        )
        failed += 0 if ok else 1

    # One step, relative to the change it makes.  The stepper donates
    # its argument.
    for dt in (DT, 0.37 * DT):
        if dt != DT:
            set_dt(dt)
        want = _reference_step(u, dt)
        got = predict_and_fully_correct(jnp.copy(state))[0]
        got = np.asarray(got)[stored]
        rel = np.max(np.abs(got - want)) / np.max(np.abs(want - u))
        ok = rel < 1e-11
        print(f"  {'PASS' if ok else 'FAIL'}  step of {dt}: rel {rel:.2e}")
        failed += 0 if ok else 1

    if failed:
        print(f"\n{failed} check(s) failed.")
        sys.exit(1)
    print("\nAll monochromatic checks passed.")


if __name__ == "__main__":
    main()
