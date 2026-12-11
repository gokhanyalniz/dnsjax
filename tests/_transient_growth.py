r"""Shared pieces of the transient-growth tests, core and lab.

The CLI driver (:func:`run_tg`, :func:`load`, :func:`close`), the
laminar profile files (:func:`write_profile` and the per-flow writers),
the per-system in-process :func:`worker` (the frozen-profile hook
against the builtin coupling, and block-diagonality), the per-system
:func:`cli_smoke`, and an independent circular-Couette eigenvalue solve
(:func:`ccf_spectrum`, :func:`ccf_critical_re`,
:func:`check_ccf_spectrum`).  Each script lists its own systems and
published values.

Design notes
------------

The independent circular-Couette solve.  :func:`ccf_critical_re` at
the 16 radius ratios of DiPrima, Eagles & Ng, Phys. Fluids 27, 2403
(1984), table I (outer cylinder at rest, `$m = 0$`, `$R_c$` minimized
over `$k$` by a golden-section search, 24 points), reproduces the
printed `$R_c$` to within 0.0045 (the table's last digit) and `$T_c$`
to its last digit in all 16 rows, and `$a_c$` to 1e-4 to 7e-4 (a unit
in its last digit) below the printed one; at `$\eta = 0.5$`, 68.18627
at `$k = 3.1625$` against the printed 68.19 at 3.163, the minimum flat
enough that `$R_c(3.163) - R_c(3.1625) = 1.4 \times 10^{-6}$`.  The one
outlier, `$\eta = 0.8$`, printed `$R_c$` 97.33, disagrees with the
row's own `$T_c = 2(1 - \eta) R_c^2 / (1 + \eta) = 1994.3$`, which gives
94.73, the reference's value.  Its eigenvalues are converged at 48
points on the cases the tests take (64 and 96 points move none of the
digits the bounds rest on).
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from _live import run_live

REPO = Path(__file__).resolve().parent.parent
MODULE = "dnsjax.analysis.transient_growth"

#: Appended by ``--legacy-imm`` to every CLI run of :func:`run_tg`, the
#: published values among them: the primitive `$(v, p)$` scheme
#: (``res.consistent_imm = False``) in *every* wall-bounded geometry.
#: By default the published-value runs use the default reconstruction
#: scheme and check it against the published digits -- the strongest
#: available statement that the reconstruction leaves the linear physics
#: unchanged (the eigenvalue content of the operator these runs measure
#: is exactly what an Orr-Sommerfeld/Squire check would test).  Measured
#: agreement between the two propagators: 4-6 significant figures on
#: every case, so ``--legacy-imm`` must hit the same published digits
#: too.
EXTRA_ARGS: list[str] = []


# ── laminar profile files (top-wall-first / descending) ──────────


def ccf(re1: float, re2: float, eta: float) -> tuple[float, float]:
    """Circular-Couette ``A0``, ``B0`` (``U_theta = A0 r + B0/r``)."""
    re_ref = re1 if re1 > 0 else re2
    a0 = (re2 - eta * re1) / ((1 + eta) * re_ref)
    b0 = eta * (re1 - eta * re2) / ((1 + eta) * (1 - eta) ** 2 * re_ref)
    return a0, b0


def write_profile(path: Path, x: np.ndarray, u: np.ndarray) -> None:
    """A two-column profile file, top wall first."""
    np.savetxt(path, np.column_stack([x, u]))


def write_ccf_laminar(path: Path, re1: float, re2: float, eta: float) -> None:
    """The circular-Couette laminar profile, outer wall first."""
    a0, b0 = ccf(re1, re2, eta)
    r = np.linspace(1.0 / (1 - eta), eta / (1 - eta), 401)  # r2 -> r1
    write_profile(path, r, a0 * r + b0 / r)


def ccf_profile(flow, derived) -> np.ndarray:
    """The circular-Couette laminar profile on a flow's code grid."""
    rs = np.asarray(flow.rs)
    return derived.ccf_A * rs + derived.ccf_B / rs


# ── independent circular-Couette spectrum (NumPy) ────────────────


def _cheb(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev-Gauss-Lobatto nodes on `[-1, 1]` and their `D`."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.ones(n + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(n + 1)
    dx = x[:, None] - x[None, :]
    d = (c[:, None] / c[None, :]) / (dx + np.eye(n + 1))
    return x, d - np.diag(d.sum(axis=1))


def _interp_diff(x: np.ndarray) -> np.ndarray:
    """Differentiation matrix of the polynomial interpolant through *x*."""
    dx = x[:, None] - x[None, :]
    np.fill_diagonal(dx, 1.0)
    w = 1.0 / dx.prod(axis=1)
    d = (w[None, :] / w[:, None]) / dx
    np.fill_diagonal(d, 0.0)
    return d - np.diag(d.sum(axis=1))


def ccf_spectrum(
    re1: float, re2: float, eta: float, m: int, k: float, n: int = 48
) -> np.ndarray:
    r"""Eigenvalues of circular Couette flow's linearization, independently.

    The linearized Navier-Stokes equations about `$V(r)\,\hat{\mathbf{e}}
    _\theta$`, `$V = a r + b/r$` from its wall values `$V(r_1) = 1$`,
    `$V(r_2) = \mathrm{re2}/\mathrm{re1}$` (``re1 > 0``), for a
    perturbation `$(u_r, u_\theta, u_z, p)(r)\,e^{\mathrm{i}(m\theta + k
    z) + \lambda t}$` in the solver's units (gap `$d = 1$`, inner wall
    speed 1, `$\nu = 1/\mathrm{re1}$`, `$r_1 = \eta/(1 - \eta)$`):

    .. math::
        \lambda u_r &= -\mathrm{i}m\Omega u_r + 2\Omega u_\theta - D p
            + \nu\,(\mathcal{L} u_r - u_r/r^2
            - 2\mathrm{i}m u_\theta/r^2), \\
        \lambda u_\theta &= -\mathrm{i}m\Omega u_\theta
            - (V' + V/r)\,u_r - \mathrm{i}m p/r
            + \nu\,(\mathcal{L} u_\theta - u_\theta/r^2
            + 2\mathrm{i}m u_r/r^2), \\
        \lambda u_z &= -\mathrm{i}m\Omega u_z - \mathrm{i}k p
            + \nu\,\mathcal{L} u_z, \qquad
        0 = D u_r + u_r/r + \mathrm{i}m u_\theta/r + \mathrm{i}k u_z ,

    `$\Omega = V/r$`, `$\mathcal{L} = D^2 + D/r - m^2/r^2 - k^2$`, no slip
    at both walls.  Chebyshev collocation on ``n + 1`` Gauss-Lobatto
    points carries the velocity; the pressure is the degree ``n - 2``
    interpolant through the interior points, where the momentum and
    continuity equations hold, so no spurious pressure mode arises.  The
    singular generalized problem `$A x = \lambda B x$` is solved shifted
    and inverted, `$(A - sB)^{-1} B$`, its infinite eigenvalues mapping
    to zero and dropped.  Nothing here is the solver's: another basis,
    another formulation (primitive variables, no `$u_\pm$`, no influence
    matrix), the profile from its wall values.  Its check against a
    published table: the module docstring's Design notes.

    Returns the eigenvalues by decreasing real part.
    """
    r1, r2 = eta / (1 - eta), 1 / (1 - eta)
    a, b = np.linalg.solve([[r1, 1 / r1], [r2, 1 / r2]], [1.0, re2 / re1])
    x, dx = _cheb(n)
    r = r1 + (x + 1) * (r2 - r1) / 2
    d1 = dx * 2 / (r2 - r1)
    v = a * r + b / r
    nu = 1.0 / re1
    n1 = n + 1
    eye = np.eye(n1)
    inv_r, inv_r2 = np.diag(1 / r), np.diag(1 / r**2)
    lap = d1 @ d1 + inv_r @ d1 - m**2 * inv_r2 - k**2 * eye
    adv = -1j * m * np.diag(v / r)
    dp = _interp_diff(r[1:-1])
    ur, ut, uz, p = 0, n1, 2 * n1, 3 * n1
    size = 3 * n1 + n - 1
    lhs = np.zeros((size, size), dtype=complex)
    rhs = np.zeros((size, size), dtype=complex)
    inner = slice(1, n)
    blocks = {
        (ur, ur): adv + nu * (lap - inv_r2),
        (ur, ut): np.diag(2 * v / r) - 2j * nu * m * inv_r2,
        (ut, ut): adv + nu * (lap - inv_r2),
        (ut, ur): -np.diag(a - b / r**2 + v / r) + 2j * nu * m * inv_r2,
        (uz, uz): adv + nu * lap,
    }
    for (row, col), block in blocks.items():
        lhs[row + 1 : row + n, col : col + n1] = block[inner]
    lhs[ur + 1 : ur + n, p:] = -dp
    lhs[ut + 1 : ut + n, p:] = -1j * m * np.diag(1 / r[1:-1])
    lhs[uz + 1 : uz + n, p:] = -1j * k * np.eye(n - 1)
    for row in (ur, ut, uz):
        rhs[row + 1 : row + n, row + 1 : row + n] = np.eye(n - 1)
        lhs[row, row] = lhs[row + n, row + n] = 1.0  # no slip
    lhs[p:, ur : ur + n1] = (d1 + inv_r)[inner]
    lhs[p:, ut : ut + n1] = (1j * m * inv_r)[inner]
    lhs[p:, uz : uz + n1] = 1j * k * eye[inner]
    shift = 0.3
    mu = np.linalg.eigvals(np.linalg.solve(lhs - shift * rhs, rhs))
    lam = shift + 1 / mu[np.abs(mu) > 1e-10]
    return lam[np.argsort(-lam.real)]


def check_ccf_spectrum(
    z: dict,
    re1: float,
    re2: float,
    eta: float,
    count: int,
    tol: float,
    label: str,
    n: int = 48,
) -> None:
    """A run's stored leading *count* eigenvalues against the reference.

    *z* is a loaded ``<stem>_tg.npz`` of a single circular-Couette mode,
    whose ``mode_wn2`` is the azimuthal `$m$` and ``mode_wn3`` the axial
    `$k$`; :func:`ccf_spectrum` at *n* gives the reference.  Each
    eigenvalue must agree to *tol* of its modulus.
    """
    got = np.asarray(z["eigvals"][0][:count])
    m, k = int(round(float(z["mode_wn2"][0]))), float(z["mode_wn3"][0])
    want = ccf_spectrum(re1, re2, eta, m, k, n)[:count]
    err = float(np.max(np.abs(got - want) / np.abs(want)))
    assert err <= tol, (
        f"{label}: leading {count} off the reference solve by {err:.2e} "
        f"relative (> {tol:.0e}): got {got}, want {want}"
    )
    print(
        f"    {label}: leading {count} to {err:.2e} of the reference "
        f"(bound {tol:.0e})  OK"
    )


def ccf_critical_re(
    eta: float, k: float, guess: float, m: int = 0, n: int = 32
) -> float:
    """Inner Reynolds number at which ``ccf_spectrum``'s abscissa vanishes.

    Outer cylinder at rest, at axial wavenumber *k* and azimuthal *m*: a
    secant iteration on the leading real part, started from 0.95 and 1.05
    times *guess*.
    """

    def sigma(re: float) -> float:
        return float(ccf_spectrum(re, 0.0, eta, m, k, n)[0].real)

    a, b = 0.95 * guess, 1.05 * guess
    fa, fb = sigma(a), sigma(b)
    for _ in range(40):
        a, fa, b = b, fb, b - fb * (b - a) / (fb - fa)
        fb = sigma(b)
        if abs(b - a) <= 1e-12 * abs(b):
            break
    return b


# ── CLI driver ───────────────────────────────────────────────────


def run_tg(profile: Path, out_dir: Path, args: list[str]) -> str:
    """Invoke the CLI; raise on failure.

    Runs in the profile's directory (always a temp dir here), not the
    repo root: the CLI loads a ``./parameters.toml`` when present, and
    a stray one must not leak into these runs.
    """
    cmd = [
        sys.executable,
        "-m",
        MODULE,
        "--tg.profile",
        str(profile),
        "--tg.out_dir",
        str(out_dir),
        *args,
        *EXTRA_ARGS,
    ]
    res = run_live(cmd, cwd=profile.parent)
    if res.returncode != 0 or "FAILED" in res.stdout:
        raise SystemExit(f"tg run failed: {' '.join(args)}")
    return res.stdout


def load(out_dir: Path, stem: str) -> dict:
    return dict(np.load(out_dir / f"{stem}_tg.npz", allow_pickle=True))


def close(got: float, want: float, rtol: float, name: str) -> None:
    if abs(got - want) > rtol * abs(want):
        raise SystemExit(
            f"{name}: got {got:.6g}, want {want:.6g} (rtol {rtol})"
        )
    print(f"    {name}: {got:.6g} (want ~{want:.6g})  OK")


# ── in-process worker: hooks + block-diagonality ─────────────────


def worker(
    system: str, phys: dict, geo: dict, profile, curl_tol: float
) -> None:
    """Per-system: hook == builtin coupling, and block-diagonality.

    *system* at its *phys* / *geo* parameters; *profile* ``(flow,
    derived_params) -> array`` is its laminar total profile on the code
    grid, and *curl_tol* the bound on the hook's curl against the
    builtin (FD-exact polynomial profiles meet ``1e-12``).
    """
    from dnsjax.bootstrap import configure_jax_platform, platform_from_argv
    from dnsjax.parameters import (
        Parameters,
        derived_params,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    update_parameters(
        Parameters(
            phys={"system": system, **phys},
            geo=geo,
            res={
                "nx": 8,
                "ny": 17,
                "nz": 8,
                "fd_order": 4,
                "double_precision": True,
            },
            step={
                "dt": 0.01,
                "implicitness": 1.0,
                "implicit_mean_coupling": False,
                "corrector_tolerance": 1e-12,
                "max_corrector_iterations": 60,
            },
        )
    )
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(platform_from_argv())

    import importlib

    import jax.numpy as jnp

    from dnsjax.flows.registry import spec_for
    from dnsjax.sharding import sharding
    from dnsjax.timestep import make_stepper

    spec = spec_for(system)
    fmod = importlib.import_module(spec.flow_module)
    gmod = importlib.import_module(
        f"dnsjax.geometries.wall_bounded.{spec.geometry}"
    )
    flow = fmod.flow

    # Laminar total profile on the code grid (relevant component).
    prof = profile(flow, derived_params)

    frozen = fmod.frozen_profile_flow(
        jnp.asarray(prof, dtype=sharding.float_type)
    )
    db = float(np.max(np.abs(np.asarray(frozen.base_flow - flow.base_flow))))
    dc = float(
        np.max(np.abs(np.asarray(frozen.curl_base_flow - flow.curl_base_flow)))
    )
    assert db < 1e-12, f"{system}: base_flow hook != builtin ({db:.2e})"
    assert dc < curl_tol, f"{system}: curl hook != builtin ({dc:.2e})"

    # Block-diagonality: a basis vector at all modes vs one mode gives
    # the identical column at that mode.  Everything here stays in the
    # geometry's solver basis (the property is about modes, not
    # components, and both runs use the same stepper); the physical
    # wrapper lives in ``transient_growth._linear_step``.
    raw = make_stepper(
        gmod._l_bf, gmod._predict, gmod._correct, gmod._norm, None, None
    )
    pfc = raw[0]
    ny = params.res.ny
    n2, n3 = sharding.spec_shape[1], sharding.spec_shape[2]
    i2, i3 = 1, 0

    # The raw stepper's own state shape: the velocity, plus the slots a
    # pipe's pass carries across steps (``flow.n_carried``).
    n_slots = 3 + getattr(flow, "n_carried", 0)

    def _state(all_modes: bool):
        st = jnp.zeros(
            (n_slots, ny, n2, n3),
            dtype=sharding.complex_type,
            out_sharding=sharding.spec_vector_shard,
        )
        if all_modes:
            st = st.at[0, ny // 2].set(1.0).at[:, :, 0, 0].set(0.0)
        else:
            st = st.at[0, ny // 2, i2, i3].set(1.0)
        return st

    col_all = np.asarray(pfc(_state(True), gmod.fourier, flow)[0])[
        :, :, i2, i3
    ]
    col_one = np.asarray(pfc(_state(False), gmod.fourier, flow)[0])[
        :, :, i2, i3
    ]
    bd = float(np.max(np.abs(col_all - col_one)))
    assert bd < 1e-9, f"{system}: not block-diagonal ({bd:.2e})"
    print(
        f"  {system}: hook==builtin (base {db:.1e}, curl {dc:.1e}); "
        f"block-diagonal ({bd:.1e})  OK"
    )


# ── CLI smoke ────────────────────────────────────────────────────


def cli_smoke(system: str, write_laminar, phys_args: list[str]) -> None:
    """A per-system tiny run: G(0)=1, stable, forced overrides applied.

    *write_laminar(path)* writes the system's laminar profile file and
    *phys_args* are its parameter flags.
    """
    from dnsjax.flows.registry import spec_for

    cyl_annular = spec_for(system).geometry in ("cylindrical", "annular")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        prof = p / "lam.txt"
        res_flags = (
            ["--res.nr", "20", "--res.nz", "8", "--res.ntheta", "8"]
            if cyl_annular
            else ["--res.ny", "20", "--res.nx", "8", "--res.nz", "8"]
        )
        extra = [
            "--phys.system",
            system,
            *res_flags,
            "--tg.t_max",
            "40",
            "--tg.nt",
            "12",
            "--tg.modes",
            "1,1",
        ]
        write_laminar(prof)
        extra += phys_args
        run_tg(prof, p, extra)
        z = load(p, "lam")
        assert abs(z["G"][0, 0] - 1.0) < 1e-9, "G(0) != 1"
        assert np.all(np.isfinite(z["G"])), "non-finite G"
        assert float(z["extraction_residual"][0]) < 1e-9, "eig residual"
        assert float(z["G_max"][0]) >= 1.0 - 1e-9, "G_max < 1"
        pj = json.loads(str(z["params_json"]))
        assert pj["phys"]["u_grid"] == 0.0, "u_grid not zeroed"
        assert pj["step"]["implicitness"] == 1.0, "theta != 1"
    print(f"  {system}: CLI smoke (G(0)=1, u_grid=0, theta=1)  OK")
