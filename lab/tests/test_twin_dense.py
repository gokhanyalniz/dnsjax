#!/usr/bin/env python3
r"""The twin diagnostics against sums written out in NumPy.

Every quantity that ``dnsjax-twin`` records of a pair, against its
definition: spectral fields differentiated with the solver's `$D_1$` and
`$D_2$`, products formed on a grid of four times the mode count
(:class:`_dense_step.Reference`), and no split into the classes of terms
that :mod:`dnsjax_lab.twin.diagnostics` evaluates apart.  Per case:

- the energies of the mean, streak and streamwise-varying bins;
- the three-bin budget: every triad
  `$-\langle \mathbf{a}\cdot(\mathbf{b}\cdot\nabla)\mathbf{c}\rangle$`
  with `$\mathbf{a}$` a bin of the difference and `$\mathbf{b}$`,
  `$\mathbf{c}$` bins of the difference or of the reference.  Those that
  the module tabulates equal their columns; every other one that enters
  the difference energy's budget is zero;
- the `$(k_z, k_x)$` spectra;
- the `$(y, k)$` spectra and budget terms: both marginals, the
  `$k_x = 0$` plane, the `$(0, 0)$` mode, and the cubes with every point
  kept and with a selection;
- the difference pressure, and the driving force that a held mean
  velocity adds to the work term;
- `$\sum_k T(y)$`, which is minus the divergence of the difference
  energy's flux `$\tfrac{1}{2}\langle v^{(2)} |\Delta\mathbf{u}|^2
  \rangle$`, and `$\int W_p\,\mathrm{d}y$`, which vanishes at every
  wavenumber.

The pair is solenoidal and vanishes at the walls, and is a polynomial in
`$y$` of a degree that the differences and the quadrature treat exactly,
so that the triads which vanish by an integration by parts do so to
round-off.

Offline: one process per case, on one to four forced CPU devices.

Run as a script::

    uv run python lab/tests/test_twin_dense.py [--only CASE ...]
"""

from __future__ import annotations

import _repo  # noqa: F401 -- the core suite's helpers
import numpy as np
from _dense_step import CBV, HOLD, LEGACY, Plane, configure, main, put

#: Bounds on the relative differences, in double and single precision;
#: the pressure's are looser by its solve's conditioning.
TOL, TOL_SOLVE = {8: 1e-11, 4: 2e-5}, {8: 1e-9, 4: 2e-3}

_GRID = (
    "--geo.lx 5 --geo.lz 3 --phys.re 80"
    " --res.nx 8 --res.ny 25 --res.nz 8 --res.fd_order 8"
)
_PCF = f"--phys.system plane-couette {_GRID}"
_PPF = f"--phys.system plane-poiseuille {_GRID}"

#: ``name: (mesh, flags, reference)``.
CASES = {
    "couette": ((2, 2), _PCF, Plane),
    "couette-tilted": ((2, 1), f"{_PCF} {HOLD} --geo.tilt_degree 24", Plane),
    "poiseuille-tilted": (
        (2, 2),
        f"{_PPF} {CBV} {HOLD} --geo.tilt_degree 35",
        Plane,
    ),
    "poiseuille-legacy": (
        (1, 2),
        f"{_PPF} {CBV} {LEGACY} --solver.rhs_transform_chunks 3",
        Plane,
    ),
    "poiseuille-single": (
        (2, 2),
        f"{_PPF} {CBV} --res.double_precision False",
        Plane,
    ),
}


def _solenoidal(ref: Plane, rng, amplitude: float) -> np.ndarray:
    r"""A real, solenoidal field, no-slip and polynomial in `$y$`.

    `$\hat v \propto (1 - y^2)^2$` and `$\hat\eta \propto 1 - y^2$`, each
    times a polynomial; `$\hat u$` and `$\hat w$` follow from continuity.
    The mean has no part along a held bulk velocity.
    """
    y, kx, kz = ref.y[:, None, None], ref.k0, ref.k2[:, None]

    def modes():
        c = rng.normal(size=ref.shape(1)[2:]) + 0j
        c += 1j * rng.normal(size=c.shape)
        for i in range(1, len(ref.k2) // 2 + 1):
            c[-i, 0] = c[i, 0].conj()
        return c * np.exp(-0.2 * np.hypot(kx, kz))

    v = (1 - y**2) ** 2 * (modes() + modes() * y)
    eta = (1 - y**2) * (modes() + modes() * y + modes() * y**2)
    ksq = kx**2 + kz**2
    ksq[0, 0] = 1
    dv = ref.normal(v, 1)
    a = np.stack(
        [1j * (kx * dv - kz * eta) / ksq, v, 1j * (kz * dv + kx * eta) / ksq]
    )
    window = 1 - ref.y**2
    mean = window * (rng.normal(size=(2, 3)) @ ref.y ** np.arange(3)[:, None])
    for d in ref.held.values():
        excess = ref.weights @ (d @ mean) / (ref.weights @ window)
        mean -= np.outer(d, excess * window)
    a[:, :, 0, 0] = 0
    a[0, :, 0, 0], a[2, :, 0, 0] = mean
    return amplitude * a


def _bins(a: np.ndarray) -> list[np.ndarray]:
    """The mean, the streaks (`$k_x = 0$`) and the rest."""
    mean, streak = np.zeros_like(a), a.copy()
    mean[:, :, 0, 0] = a[:, :, 0, 0]
    streak[..., 1:] = 0
    return [mean, streak - mean, a - streak]


def _worker(mesh, flags, reference) -> int:
    """Every comparison of one case; 1 if any exceeds its bound."""
    params, derived, mod = configure(mesh, flags)
    from dnsjax_lab.twin import diagnostics as td
    from dnsjax_lab.twin.pressure import DifferencePressure

    from dnsjax.geometries.wall_bounded.cartesian import fourier

    ref = reference(params, derived, mod.flow)
    size = 8 if params.res.double_precision else 4
    tol, tol_solve = TOL[size], TOL_SOLVE[size]
    failed = 0

    def check(what, got, want, bound=tol, scale=None):
        nonlocal failed
        got, want = np.asarray(got), np.asarray(want)
        assert got.shape == want.shape, (what, got.shape, want.shape)
        scale = np.max(np.abs(want)) if scale is None else scale
        rel = float(np.max(np.abs(got - want)) / scale)
        ok = rel < bound  # false for a NaN too
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {what}: {rel:.1e}")

    # The pair, and the reference with the laminar flow in its mean.
    rng = np.random.default_rng(5)
    u1 = _solenoidal(ref, rng, 0.3)
    u2 = u1 + _solenoidal(ref, rng, 0.1)
    one, two = put(u1), put(u2)
    if size == 4:  # the states the solver holds
        u1, u2 = (a.astype(np.complex64).astype(complex) for a in (u1, u2))
    delta, total = u2 - u1, u1.copy()
    total[0, :, 0, 0] += ref.base[0]
    total[2, :, 0, 0] += ref.base[1]
    ref.grid(4 * ref.n0, 4 * ref.n2)
    metric = np.where(ref.k0 > 0, 2.0, 1.0) / ref.volume
    ksq = ref.k0**2 + ref.k2[:, None] ** 2

    def advect(b, c):
        """`$-(b\\cdot\\nabla)c$`, transformed."""
        grad = ref.phys(ref.gradient(c))
        return -ref.spec(np.einsum("j...,ji...->i...", ref.phys(b), grad))

    def density(a, b):
        """The contribution of each mode to `$\\langle a\\cdot b\\rangle$`."""
        return np.einsum("i...,i...->...", a.conj(), b).real * metric

    def laplacian(a):
        return np.einsum("ij,cj...->ci...", ref.folded[1][1], a) - ksq * a

    def integral(d):
        return float(ref.weights @ d.sum((-1, -2)))

    # Bins: energies, dissipation and every triad.
    diff = dict(zip(("dU", "du1", "du2"), _bins(delta), strict=True))
    base = dict(zip(("rU", "ru1", "ru2"), _bins(total), strict=True))
    want = {f"E_{b}": integral(density(a, a)) / 2 for b, a in diff.items()}
    for i, c in enumerate("xyz"):
        part = diff["du1"][i : i + 1]
        want[f"E_du1_{c}"] = integral(density(part, part)) / 2
    want["E_d"] = integral(density(delta, delta)) / 2
    want["E_ref"] = integral(density(u1, u1)) / 2
    got = td.twin_energies(one, two, bins=True)
    assert set(got) == set(want), sorted(set(got) ^ set(want))
    for key, value in want.items():
        check(key, got[key], value)

    got = {k: float(v) for k, v in td.twin_budget(one, two).items()}
    scale = max(map(abs, got.values()))
    fields = diff | base
    flux = {(b, c): advect(fields[b], fields[c]) for b in fields for c in diff}
    flux |= {(b, c): advect(diff[b], base[c]) for b in diff for c in base}
    triads = {
        f"{'P' if c in base else 'T'}_{a}({b},{c})": integral(density(x, f))
        for a, x in diff.items()
        for (b, c), f in flux.items()
    }
    columns = {f"P_{a}({b},{c})" for a, b, c in td._PRODUCTION}
    columns |= {f"T_{a}({b},{c})" for a, b, c in td._TRANSPORT}
    for name in sorted(columns):
        check(name, got[name], triads[name], scale=scale)
    rest = np.array([triads[name] for name in triads.keys() - columns])
    check(f"{len(rest)} other triads", 0 * rest, rest, scale=scale)
    for b, a in diff.items():
        want = -ref.nu * integral(density(a, laplacian(a)))
        check(f"eps_{b}", got[f"eps_{b}"], want)
    for name, prefix in (("P_tot", "P_"), ("T_tot", "T_")):
        want = sum(v for k, v in triads.items() if k.startswith(prefix))
        check(name, got[name], want, scale=scale)
    grads = np.sum(np.abs(ref.gradient(delta)) ** 2, axis=(0, 1)) * metric
    check("eps_tot", got["eps_tot"], ref.nu * integral(grads))
    recorded = columns | {f"eps_{b}" for b in diff}
    recorded |= {"P_tot", "T_tot", "eps_tot"}
    assert set(got) == recorded, sorted(set(got) ^ recorded)

    # (k_z, k_x) spectra.
    got = td.twin_spectra_2d(one, two)
    halves = {"e_delta": delta, "e_ref": u1}
    for key, a in halves.items():
        want = np.einsum("j,j...->...", ref.weights, density(a, a)) / 2
        check(key, got[key], want)

    # The densities of the (y, k) budget.
    fluctuation, mean = _bins(total)[1:], _bins(total)[0]
    source = ref.convective(u2) - ref.convective(u1)
    pressure = ref.pressure(delta, source)
    gradient = ref.gradient(np.stack([pressure, 0 * pressure, 0 * pressure]))
    work = density(delta, -gradient[:, 0])
    for key, value in ref.driving(delta).items():
        along = ref.held[key] @ delta[[0, 2], :, 0, 0].real
        work[:, 0, 0] += value * along / ref.volume
    terms = {
        "P_U": density(delta, advect(delta, mean)),
        "P_r": density(delta, advect(delta, sum(fluctuation))),
        "T_ref": density(delta, advect(total, delta)),
        "T_self": density(delta, advect(delta, delta)),
        "V": ref.nu * density(delta, laplacian(delta)),
        "eps": ref.nu * grads,
        "Wp": work,
    }
    assert tuple(terms) == td.CONVECTIVE_TERMS
    n_y, n_kz = len(ref.y), len(ref.k2) // 2 + 1

    def fold(a):
        """`$k_z$` and `$-k_z$` together."""
        out = a[..., :n_kz, :].copy()
        out[..., 1:, :] += a[..., : n_kz - 1 : -1, :]
        return out

    def marginals(a):
        f = fold(a)
        return {
            "x": f.sum(-1),
            "z": a.sum(-2),
            "x0": f[..., 0],
            "xz00": a[..., 0, 0],
        }

    def cube(a, sel):
        """The two halves of the channel averaged, then the selection."""
        half = fold(a + a[..., ::-1, :, :])[..., : (n_y + 1) // 2, :, :] / 2
        return half[..., sel.iy, :, :][..., sel.kz_pos, :][..., sel.kx]

    solver = DifferencePressure(mod.flow, fourier)
    every = td.cube_selection(ref.y, None, None, None)
    some = td.cube_selection(ref.y, 5, 3, 3)
    got = td.twin_ybudget(one, two, solver, x0=True, cube=some)
    whole = td.twin_ybudget(one, two, solver, marginals=False, cube=every)
    largest = max(np.abs(d).max() for d in terms.values())
    for i, (name, d) in enumerate(terms.items()):
        bound = tol_solve if name == "Wp" else tol
        for key, m in marginals(d).items():
            # The mean's work is zero without a held velocity.
            scale = max(np.abs(m).max(), 1e-3 * largest)
            check(f"{name}_{key}", got[f"{name}_{key}"], m, bound, scale)
        check(f"{name}, cube", whole["cube"][i], cube(d, every), bound)
        check(
            f"{name}, cube at some points",
            got["cube"][i],
            cube(d, some),
            bound,
        )
    velocity = ref.phys(delta)
    carried = np.sum(velocity**2, axis=0) * ref.phys(u2)[1]
    carried = carried.mean((-1, -2)) / 2 / ref.volume
    # Of degree 15, beyond what D1 differentiates exactly.
    series = np.polynomial.Chebyshev.fit(ref.y, carried, 15, domain=[-1, 1])
    transfer = np.asarray(got["T_ref_x"]) + np.asarray(got["T_self_x"])
    check("sum_k T(y)", transfer.sum(-1), -series.deriv()(ref.y))
    # Up to truncation: the pressure is not a polynomial.
    for key in ("Wp_x", "Wp_z"):
        net = ref.weights @ np.asarray(got[key])
        check(f"int {key} dy", net, 0 * net, 1e-3, np.abs(work).max())

    # (y, k) energies and their cubes.
    got = td.twin_yspectra(one, two, x0=True)
    cubes = td.twin_spectra3d(one, two, some)
    for key, a in {"e": delta, "r": u1}.items():
        d = np.abs(a) ** 2 * metric / 2
        for name, m in marginals(d).items():
            check(f"{key}_{name}", got[f"{key}_{name}"], m)
        check(f"{key}, cube", cubes[key], cube(d, some))
    # Each half alone: what a sample of only one cadence asks for.
    for key, half in {"e": {"ref": False}, "r": {"delta": False}}.items():
        alone = td.twin_spectra3d(one, two, some, **half)
        assert list(alone) == [key], list(alone)
        check(f"{key}, cube alone", alone[key], np.asarray(cubes[key]))

    _, got = td.difference_pressure(one, two, solver)
    got = np.asarray(got)[..., : len(ref.k2), : len(ref.k0)]
    check(
        "difference pressure", got.reshape(pressure.shape), pressure, tol_solve
    )
    return int(failed > 0)


if __name__ == "__main__":
    main(__file__, CASES, _worker)
