#!/usr/bin/env python3
r"""The lab flows' steps and diagnostics against dense solves and sums.

Every lab flow against its discrete equations written out in NumPy:
what is compared, and how, the runner's docstring
(``tests/_dense_step.py``).  What is particular to these flows:

- **quasi-Keplerian**: circular Couette flow, its outer Reynolds number
  solved from the definition of `$R_\Omega$`;
- **Dean**: the azimuthal body force, and the laminar profile that the
  deviation energy is measured from;
- **viscoelastic Dean and pipe** (:class:`Viscoelastic`): the
  conformation's transport, stretching and the polymer force are formed
  on **Cartesian** components, whose basis is constant, so that no
  curvature term, spin combination or axis parity of the tensor is
  written here; its diffusion is solved in physical components, coupled
  through the rotation of the basis;
- **curved pipe** (:class:`Toroidal`): the constraint couples the
  azimuthal modes, so that one step is a dense system over all of them,
  with the toroidal continuity as rows; the flux is an integral over the
  cross-section.  The right-hand side's metric terms are checked a second
  time on a polynomial field, where the solver's radial differences are
  exact, against derivatives of the velocity's Cartesian components in
  space, which hold no toroidal formula but the coordinates.

Run as a script::

    uv run python lab/tests/test_dense_step.py [--only CASE ...]
"""

from __future__ import annotations

import functools

import _repo  # noqa: F401 -- the core suite's helpers
import numpy as np
from _dense_step import (
    CBV,
    DENSE,
    HOLD,
    LEGACY,
    ROUND,
    CircularCouette,
    Reference,
    _Mode,
    main,
)


class QuasiKeplerian(CircularCouette):
    def wall_speeds(self) -> tuple[float, float]:
        # R_Omega (eta Re_o - Re_i) = (1 - eta) (Re_i + Re_o) / Re_i.
        rot, eta = self.params.phys.r_omega, self.params.geo.eta
        outer = np.linalg.solve(
            [[rot * eta - (1 - eta)]], [(1 - eta) + rot]
        ).item()
        return 1.0, outer


class ForcedAnnulus(Reference):
    """Total field between resting cylinders under a force `$C/r$`."""

    def body_force(self) -> np.ndarray:
        y, (r1, r2) = self.y, self.y[[0, -1]]
        # Mid-gap force 4/Re on the gap 1, 2/Re on the gap 2.
        self.strength = 2 * (r1 + r2) / (r2 - r1)
        out = np.zeros((3, self.n))
        out[2] = self.strength / (self.params.phys.re * y)
        return out

    def laminar(self) -> np.ndarray:
        """`$V'' + V'/r - V/r^2 = -C/r$`, `$V = 0$` on both walls."""
        y, walls = self.y, self.y[[0, -1]]
        a, b = np.linalg.solve(
            np.stack([walls, 1 / walls], axis=1), walls * np.log(walls)
        )
        return self.strength / 2 * (a * y + b / y - y * np.log(y))

    def flow_columns(self, a: np.ndarray, dissipation: str) -> dict:
        """The columns that Newtonian and viscoelastic flow share."""
        shear, bulk = self.mean_flow(a)
        out = self.energies(a)
        off = a[:3].copy()
        off[2, :, 0, 0] -= self.laminar()
        out["E'"] = self.energies(off)["E"]
        out["E'_z,00"] = self.mean_energy(off, 1, 0)
        out["E'_th,00"] = self.mean_energy(off, 0, 1)
        out[dissipation] = out.pop("D")
        work = self.force[2] * a[2, :, 0, 0].real
        out["I"] = self.weights @ work / self.volume
        for name, s in (("z", shear[0]), ("th", shear[1])):
            out[f"tau_{name},i"] = self.nu * s[0]
            out[f"tau_{name},o"] = self.nu * s[-1]
        return out | {"Ub_z": bulk[0], "Ub_th": bulk[1]}


class Dean(ForcedAnnulus):
    def stats(self, a: np.ndarray) -> dict[str, float]:
        return self.flow_columns(a, "D")


class ForcedPipe(Reference):
    """Total field in the pipe under the axial force 4/Re."""

    def body_force(self) -> np.ndarray:
        out = np.zeros((3, self.n))
        out[0] = 4 / self.params.phys.re
        return out

    def flow_columns(self, a: np.ndarray, dissipation: str) -> dict:
        shear, bulk = self.mean_flow(a)
        out = self.energies(a)
        off = a[:3].copy()
        off[0, :, 0, 0] -= 1 - self.y**2
        out["E'"] = self.energies(off)["E"]
        out["E'_z,00"] = self.mean_energy(off, 1, 0)
        out["E'_th,00"] = self.mean_energy(off, 0, 1)
        out[dissipation] = out.pop("D")
        return out | {
            "I": 4 / self.params.phys.re * bulk[0],
            "tau_z": self.nu * shear[0, -1],
            "tau_th": self.nu * shear[1, -1],
            "Ub_z": bulk[0],
            "Ub_th": bulk[1],
        }


#: Rows and columns in `$(r, \theta, z)$` of the stored conformation
#: components `$(c_{zz}, c_{rz}, c_{\theta z}, c_{rr}, c_{\theta\theta},
#: c_{r\theta})$`.
PLACES = ((2, 2), (0, 2), (1, 2), (0, 0), (1, 1), (0, 1))
#: `$\partial_\theta$` of the basis: `$\hat e_r' = \hat e_\theta$`,
#: `$\hat e_\theta' = -\hat e_r$`.
TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def _matrix(c: np.ndarray) -> np.ndarray:
    """The symmetric tensor of the six stored components."""
    out = np.zeros((3, 3, *c.shape[1:]), dtype=c.dtype)
    for one, (i, j) in zip(c, PLACES, strict=True):
        out[i, j] = out[j, i] = one
    return out


def _stored(c: np.ndarray) -> np.ndarray:
    return np.stack([c[i, j] for i, j in PLACES])


class Viscoelastic(Reference):
    """The velocity, and a conformation tensor in Cartesian components."""

    components = 9
    stepping = "dnsjax_lab.geometries.wall_bounded._viscoelastic_stepping"

    def __init__(self, params, derived, flow) -> None:
        super().__init__(params, derived, flow)
        phys = params.phys
        self.nu = phys.beta / phys.re
        self.coupling = (1 - phys.beta) / (phys.re * phys.wi)
        self.wi, self.eps, self.kappa = phys.wi, phys.epsilon, phys.kappa
        # The angular derivative of the six components at m = 0.
        self.turn = np.zeros((6, 6))
        for j, one in enumerate(np.eye(6)):
            c = _matrix(one[:, None])[..., 0]
            self.turn[:, j] = _stored((TURN @ c + c @ TURN.T)[..., None])[:, 0]
        # At a wall, the second difference on p + 1 points.
        self.narrow = {}
        p = params.res.fd_order
        for w in self.walls:
            at = slice(0, p + 1) if w == 0 else slice(self.n - p - 1, self.n)
            offset = self.y[at] - self.y[w]
            powers = offset[None] ** np.arange(p + 1)[:, None]
            row = np.zeros(self.n)
            row[at] = np.linalg.solve(powers, 2.0 * np.eye(p + 1)[2])
            self.narrow[w] = row

    def field(self, rng) -> np.ndarray:
        """A velocity, and a tensor that need not vanish at the walls."""
        c = self.noise(rng, 6)
        c *= 0.3 * np.exp(-0.3 * np.hypot(self.k0, self.k2[:, None]))
        c[[0, 3, 4], :, 0, 0] += 1
        return np.concatenate([super().field(rng), c])

    def to_solver(self, a: np.ndarray) -> np.ndarray:
        u = super().to_solver(a[:3])
        zz, rz, tz, rr, tt, rt = a[3:]
        flip = 1j * tz, 2j * rt
        c = [zz, rz + flip[0], rz - flip[0], rr + tt]
        return np.stack([*u, *c, rr - tt + flip[1], rr - tt - flip[1]])

    def from_solver(self, a: np.ndarray) -> np.ndarray:
        u = super().from_solver(a[:3])
        zz, zp, zm, trace, pp, mm = a[3:]
        rr, tt = trace / 2 + (pp + mm) / 4, trace / 2 - (pp + mm) / 4
        c = [zz, (zp + zm) / 2, (zp - zm) / 2j, rr, tt, (pp - mm) / 4j]
        return np.stack([*u, *c])

    # ── right-hand side ──────────────────────────────────────────────

    def radial(self, a: np.ndarray) -> np.ndarray:
        signs = (1, -1, -1, 1, -1, -1, 1, 1, 1)
        return np.stack(
            [self.normal(b, s) for b, s in zip(a, signs, strict=False)]
        )

    def cartesian_gradients(self, a: np.ndarray):
        r"""`$u$`, `$c$`, `$\partial_k u_i$`, `$\partial_k c_{ij}$`."""
        self.grid(4 * self.n0, 4 * self.n2)
        # The whole circle, a wedge repeated.
        points = 4 * self.n2 * self.params.geo.m0
        theta = 2 * np.pi / points * np.arange(points)
        self.wave2 = np.exp(1j * np.outer(theta, self.k2))
        cos, sin = np.cos(theta), np.sin(theta)
        q = np.array(
            [[cos, -sin, 0 * cos], [sin, cos, 0 * cos], [0 * cos] * 3]
        )
        q[2, 2] = 1
        self.q = q

        def turned(b):
            u = np.einsum("iaZ,a...Zx->i...Zx", q, b[[1, 2, 0]])
            c = _matrix(b[3:])
            return u, np.einsum("iaZ,jbZ,ab...Zx->ij...Zx", q, q, c)

        wave = np.fft.fftfreq(points, 1 / points)[:, None]

        def along_theta(f):
            return np.fft.ifft(1j * wave * np.fft.fft(f, axis=-2), axis=-2)

        u, c = turned(self.phys(a))
        radial = turned(self.phys(self.radial(a)))
        axial = turned(self.phys(1j * self.k0 * a))
        r = self.y[:, None, None]
        gradients = []
        for f, dr, dz in zip((u, c), radial, axial, strict=True):
            dt = along_theta(f).real / r
            lift = (slice(None), None)
            gradients.append(
                np.stack(
                    [
                        cos[lift] * dr - sin[lift] * dt,
                        sin[lift] * dr + cos[lift] * dt,
                        dz,
                    ]
                )
            )
        return u, c, *gradients

    def back(self, u: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Cartesian fields to spectral cylindrical components."""
        u = np.einsum("iaZ,i...Zx->a...Zx", self.q, u)[[2, 0, 1]]
        c = np.einsum("iaZ,jbZ,ij...Zx->ab...Zx", self.q, self.q, c)
        return self.spec(np.concatenate([u, _stored(c)]))

    @staticmethod
    def transport(u, gradu, c, gradc) -> np.ndarray:
        r"""`$-\mathbf{u}\cdot\nabla c + (\nabla u)^T c + c\nabla u$`."""
        stretch = np.einsum("ki...,kj...->ij...", gradu, c)
        carry = np.einsum("k...,kij...->ij...", u, gradc)
        return stretch + np.swapaxes(stretch, 0, 1) - carry

    @staticmethod
    def spin(u, gradu) -> np.ndarray:
        r"""`$u \times (\nabla \times u)$`."""
        return np.einsum("k...,ik...->i...", u, gradu) - np.einsum(
            "k...,ki...->i...", u, gradu
        )

    def rhs(self, a: np.ndarray) -> np.ndarray:
        u, c, gradu, gradc = self.cartesian_gradients(a)
        excess = c - np.eye(3)[..., None, None, None]
        trace = np.einsum("ii...->...", c)
        relax = (1 - 3 * self.eps + self.eps * trace) / self.wi * excess
        force = self.coupling * np.einsum("kki...->i...", gradc)
        out = self.back(
            self.spin(u, gradu) + force,
            self.transport(u, gradu, c, gradc) - relax,
        )
        out[:3, :, 0, 0] += self.force
        return out + 1j * self.k0 * self.frame * a

    def implicit_part(self, a: np.ndarray) -> np.ndarray:
        mean = np.zeros_like(a)
        mean[:, :, 0, 0] = a[:, :, 0, 0]
        um, _, gradm, _ = self.cartesian_gradients(mean)
        u, c, gradu, gradc = self.cartesian_gradients(a)
        excess = c - np.eye(3)[..., None, None, None]
        both = self.spin(u + um, gradu + gradm)
        coupling = both - self.spin(u, gradu) - self.spin(um, gradm)
        force = self.coupling * np.einsum("kki...->i...", gradc)
        out = self.back(
            coupling + force,
            self.transport(um, gradm, c, gradc)
            - (1 - 3 * self.eps) / self.wi * excess,
        )
        return out + 1j * self.k0 * self.frame * a

    # ── diagnostics ──────────────────────────────────────────────────

    def stats(self, a: np.ndarray) -> dict[str, float]:
        out = self.flow_columns(a[:3], "D_s")
        u, _, _, gradc = self.cartesian_gradients(a)
        work = np.einsum("i...,kki...->...", u, gradc)
        trace = a[[3, 6, 7], :, 0, 0].real.sum(0)
        mean_trace = self.weights @ trace / self.volume
        return out | {
            "c_eig_min": self.lowest(a[3:]),
            "W_p": self.coupling * self.average(work),
            "E_p": self.coupling / 2 * (mean_trace - 3),
            "TrC": mean_trace,
        }

    def lowest(self, c: np.ndarray) -> float:
        """Smallest eigenvalue on the grid of the solver's products."""
        from dnsjax.parameters import padded_res

        own = len(self.wave0), len(self.wave2)
        self.grid(padded_res.nx_padded, padded_res.nz_padded)
        rows = np.array([[3, 5, 1], [5, 4, 2], [1, 2, 0]])  # r, theta, z
        tensor = np.moveaxis(self.phys(c), 0, -1)[..., rows]
        self.grid(*own)
        return np.linalg.eigvalsh(tensor)[..., 0].min()

    def driving(self, a: np.ndarray) -> dict[str, float]:
        """Not inferred: the polymer's share is unknown to the solver."""
        return dict.fromkeys(self.held, 0.0)

    def cfl(self, a: np.ndarray, padded, dt: float) -> dict[str, float]:
        out = super().cfl(a[:3], padded, dt)
        trace = self.phys(a[[3, 6, 7]].sum(0))
        return out | {"TrC_max": trace.max()}

    # ── implicit step ────────────────────────────────────────────────

    def step(self, dt, state, force, carried=None):
        new, held, halves = super().step(dt, state[:3], force[:3], carried)
        c = np.empty_like(state[3:])
        n = self.n
        size = 6 * n
        even = np.array([True, False, False, True, True, True])
        for i2, m in enumerate(self.k2):
            # Radial part per component, on its parity across the axis.
            radial = np.zeros((size, size), dtype=complex)
            narrow = np.zeros((size, size), dtype=complex)
            for j, is_even in enumerate(even):
                sign = self.parity[i2] * (1 if is_even else -1)
                d1, d2 = self.folded[sign]
                at = slice(j * n, (j + 1) * n)
                curv = self.curv[:, None]
                radial[at, at] = d2 + curv * d1
                for w, row in self.narrow.items():
                    narrow[j * n + w, at] = row + self.curv[w] * d1[w]
            angular = 1j * m * np.eye(6) + self.turn
            angular = np.kron(angular @ angular, np.diag(self.curv**2))
            for i0, k0 in enumerate(self.k0):
                flat = angular - k0**2 * np.eye(size)
                lap = self.kappa * (radial + flat)
                old, source = (
                    f[3:, :, i2, i0].ravel() for f in (state, force)
                )
                lhs = np.eye(size) / dt - self.c * lap
                rhs = old / dt + (1 - self.c) * lap @ old + source
                if self.kappa:  # no diffusion through the walls
                    rows = np.tile(self.on_wall, 6)
                    lhs[rows], rhs[rows] = (narrow + flat)[rows], 0
                c[:, :, i2, i0] = np.linalg.solve(lhs, rhs).reshape(6, n)
        return np.concatenate([new, c]), held, halves


class ViscoelasticDean(Viscoelastic, ForcedAnnulus):
    """Flow between resting cylinders."""


class ViscoelasticPipe(Viscoelastic, ForcedPipe):
    """Pipe flow."""


class Toroidal(Reference):
    r"""The curved pipe, `$h = 1 + \kappa r\cos\theta$`.

    The evolved velocity is `$w = (h u_s, u_r, u_\theta)$`, whose straight
    curl is `$\Omega = (\omega_s, h\omega_r, h\omega_\theta)$`.
    """

    cnab2, lagged = False, True

    def __init__(self, params, derived, flow) -> None:
        super().__init__(params, derived, flow)
        self.kap = params.geo.curvature
        if self.bulk_held:
            self.held = {"-dPds'": self.along}
        modes = np.rint(self.k2).astype(int)
        # h f, truncated to the stored modes: (r, m, m').
        near = np.abs(modes[:, None] - modes) == 1
        self.hop = (
            np.eye(len(modes)) + self.kap / 2 * self.y[:, None, None] * near
        )
        # The flux over the area of the cross-section, of w_s.
        theta = 2 * np.pi / 512 * np.arange(512)
        h = 1 + self.kap * np.outer(self.y, np.cos(theta))
        wave = np.exp(1j * np.outer(theta, modes))
        self.flux = 2 * self.weights[:, None] * (1 / h @ wave / 512)

    def body_force(self) -> np.ndarray:
        out = np.zeros((3, self.n))
        out[0] = 0 if self.bulk_held else 4 * self.nu
        return out

    def _times_h(self, a: np.ndarray) -> np.ndarray:
        return np.einsum("rmn,...rnk->...rmk", self.hop, a)

    def carried(self, a: np.ndarray) -> np.ndarray:
        return np.stack([self._times_h(a[0]), a[1], a[2]])

    def _metric(self):
        r"""The grid, `$h$`, `$\kappa\cos\theta$` and `$\kappa\sin\theta$`."""
        points = 96
        self.grid(4 * self.n0, points)
        theta = 2 * np.pi / points * np.arange(points)[:, None]
        cos, sin = self.kap * np.cos(theta), self.kap * np.sin(theta)
        return 1 + self.y[:, None, None] * cos, cos, sin

    def rhs(self, a: np.ndarray) -> np.ndarray:
        r"""`$h(\mathbf{u}\times\omega)_s$` etc., and the viscous remainder.

        `$-\nu\,\mathrm{diag}(h, 1, 1)\nabla\times\omega$` less the same
        with `$h = 1$`: the derivatives of `$\Omega$` cancel but those
        along `$s$`, and those of the powers of `$h$` stay.
        """
        h, cos, sin = self._metric()
        curl = self.curl(a)
        w, rot = self.phys(a), self.phys(curl)
        drot = self.phys(1j * self.k0 * curl)
        u = np.stack([w[0] / h, w[1], w[2]])
        omega = np.stack([rot[0], rot[1] / h, rot[2] / h])
        out = np.cross(u, omega, axis=0)
        out[0] *= h
        rest = np.stack(
            [
                # -h [(1/r) d_r(r O_t/h) - (1/r) d_t(O_r/h)]
                rot[2] * cos / h + rot[1] * sin / h,
                # -[(1/(r h)) d_t(h O_s) - (1/h^2) d_s O_t]
                rot[0] * sin / h + (1 / h**2 - 1) * drot[2],
                # -[(1/h^2) d_s O_r - (1/h) d_r(h O_s)]
                rot[0] * cos / h - (1 / h**2 - 1) * drot[1],
            ]
        )
        spectral = self.spec(out + self.nu * rest)
        spectral[:, :, 0, 0] += self.force
        return spectral + 1j * self.k0 * self.frame * a

    def stats(self, a: np.ndarray) -> dict[str, float]:
        h, _, _ = self._metric()
        w = self.carried(a)
        rot = self.phys(self.curl(w))
        rot[1:] /= h
        omega = self.phys(self.spec(rot))  # on the stored modes
        u = self.phys(a)
        mean = u.mean(-1, keepdims=True)
        varying = u - mean
        bulk = np.sum(self.flux * w[0, :, :, 0]).real
        force = 4 * self.nu
        if self.bulk_held:
            force = self.driving(a)["-dPds'"]
        wall = self.folded[1][0][-1] @ a[0, :, 0, 0].real
        return {
            "E": self.average((u**2).sum(0) * h) / 2,
            "E'": self.average((varying**2).sum(0) * h) / 2,
            "E_s,0": self.average(mean[0] ** 2 * h) / 2,
            "D": self.nu * self.average((omega**2).sum(0) * h),
            "I": force * bulk,
            "Ub_s": bulk,
            "tau_s": self.nu * wall,
        }

    def driving(self, a: np.ndarray) -> dict[str, float]:
        """The uniform force that keeps the area mean of `$w_s$`."""
        w = self.carried(a)
        wall = self.folded[1][0][-1] @ w[0, :, 0, 0].real
        mean = 2 * self.weights @ self.rhs(w)[0, :, 0, 0].real
        return {"-dPds'": -mean - 2 * self.nu * wall}

    def cfl(self, a: np.ndarray, padded, dt: float) -> dict[str, float]:
        """Through the coordinates, in which `$ds/dt = u_s/h - U_{grid}$`."""
        out = super().cfl(a, padded, dt)
        self.grid(padded.nx_padded, padded.nz_padded)
        theta = 2 * np.pi / padded.nz_padded * np.arange(padded.nz_padded)
        h = 1 + self.kap * np.outer(self.y, np.cos(theta))[..., None]
        speed = np.abs(self.phys(a))
        speed[0] = np.abs(self.phys(a)[0] / h**2 - self.frame)
        gap = np.diff(self.y)
        gap = np.minimum(np.r_[gap[0], gap], np.r_[gap, gap[-1]])
        speed[0] *= dt * self.n0 / self.length[0]
        speed[1] *= dt / gap[:, None, None]
        speed[2] *= dt * self.n2 / self.length[1] / self.y[:, None, None]
        out["CFL_s"], out["CFL"] = speed[0].max(), speed.sum(0).max()
        out.pop("CFL_z", None)
        return out

    # ── implicit step ────────────────────────────────────────────────

    def _mode(self, i2: int, i0: int) -> _Mode:
        return _Mode(self, self.parity[i2], self.k0[i0], self.k2[i2], True)

    def halves(self, w: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape(2), dtype=complex)
        for i2 in range(len(self.k2)):
            for i0 in range(len(self.k0)):
                if i2 or i0:
                    mode, one = self._mode(i2, i0), w[:, :, i2, i0].ravel()
                    out[0, :, i2, i0] = 1j * mode.lap2 @ one
                    out[1, :, i2, i0] = 1j * mode.vort2 @ one
        return out

    @functools.cached_property
    def constraint(self) -> tuple[np.ndarray, np.ndarray]:
        r"""`$h\,[\partial_r(r h w_r) + \partial_\theta(h w_\theta)]$`.

        The matrices ``(m, r, m', r')`` of the two components.
        """
        n, modes = self.n, self.k2
        eye = np.eye(n)
        hop = np.einsum("rij,rs->irjs", self.hop, eye)
        radial = np.zeros((len(modes), n, len(modes), n))
        for i, parity in enumerate(self.parity):
            d1 = self.folded[-parity][0]
            radial[i, :, i] = self.y[:, None] * d1 + eye
        around = 1j * np.einsum(
            "i,ij,rs->irjs", modes, np.eye(len(modes)), eye
        )
        return tuple(
            np.einsum("irjs,jskt,ktlu->irlu", hop, part, hop, optimize=True)
            for part in (radial, around)
        )

    def step(self, dt, state, force, carried=None):
        """One dense system over the azimuthal modes per `$k_s$`."""
        n, n2 = self.n, len(self.k2)
        new, halves = np.zeros_like(state), np.zeros_like(carried)
        held = {}
        for i0, k0 in enumerate(self.k0):
            hold = self.bulk_held and i0 == 0
            size = 7 * n * n2
            lhs = np.zeros((size + hold,) * 2, dtype=complex)
            rhs = np.zeros(size + hold, dtype=complex)

            def at(i2, slot):
                return slice((7 * i2 + slot) * n, (7 * i2 + slot + 1) * n)

            for i2 in range(n2):
                mine = slice(7 * i2 * n, 7 * (i2 + 1) * n)
                one = (slice(None), slice(None), i2, i0)
                if i2 or i0:
                    lhs[mine, mine], rhs[mine] = self._mode(
                        i2, i0
                    ).spin_quad_system(
                        dt, state[one], force[one], carried[one]
                    )
                else:
                    lhs[mine, mine] = np.eye(7 * n)
                    for j, sign in ((0, 1), (2, -1)):
                        d1, d2 = self.folded[sign]
                        lap = d2 + self.curv[:, None] * d1
                        lap -= np.diag((j / 2) * self.curv**2)
                        rows = at(0, j)
                        lhs[rows, rows] = (
                            np.eye(n) / dt - self.c * self.nu * lap
                        )
                        rhs[rows] = (
                            force[j, :, 0, 0]
                            + (np.eye(n) / dt + (1 - self.c) * self.nu * lap)
                            @ state[j, :, 0, 0]
                        )
                        wall = rows.start + n - 1
                        lhs[wall], rhs[wall] = np.eye(len(lhs))[wall], 0
                # Continuity, in the last rows of a mode and in the
                # radial velocity's of the mean.
                rows = at(i2, 6 if i2 or i0 else 1)
                lhs[rows] = 0
                lhs[rows, at(i2, 0)] = np.diag(1j * k0 * self.y)
                for j2 in range(n2):
                    for slot, part in enumerate(self.constraint, 1):
                        lhs[rows, at(j2, slot)] += part[i2, :, j2]
                if not (i2 or i0):
                    wall = rows.start + n - 1
                    lhs[wall] = np.eye(len(lhs))[wall]
            if hold:
                lhs[: n - 1, -1] = -1
                for i2 in range(n2):
                    lhs[-1, at(i2, 0)] = self.flux[:, i2]
                rhs[-1] = 0.5
            size_of = np.abs(lhs).max(1)  # the rows' sizes span 1 to 1/dy^2
            x = np.linalg.solve(lhs / size_of[:, None], rhs / size_of)
            if hold:
                held["-dPds'"] = x[-1].real
            x = x[:size].reshape(n2, 7, n)
            for i2 in range(n2):
                new[:, :, i2, i0] = x[i2, :3]
                if i2 or i0:
                    halves[:, :, i2, i0] = _Mode.quad_halves(x[i2])
        return new, held, halves

    # ── the metric terms, in space ───────────────────────────────────

    def more(self, check, flow, fourier, get, a, rng) -> None:
        w = self.polynomial(rng)
        check(
            "metric terms in space",
            self.rhs(w),
            self.embedded_rhs(w),
            1e-10,
        )

    def polynomial(self, rng) -> np.ndarray:
        """A field of degree 5 in `$r$`, regular across the axis."""
        w = np.zeros(self.shape(3), dtype=complex)
        r = self.y[:, None]
        for j in range(3):
            for i, m in enumerate(np.rint(self.k2).astype(int)):
                odd = (m + (j > 0)) % 2
                c = rng.normal(size=(4, len(self.k0)))
                c = (c[:2] + 1j * c[2:]) * np.exp(-0.4 * abs(m))
                w[j, :, i] = r**odd * (1 - r**2) * (c[0] + c[1] * r**2)
        for i in range(1, len(self.k2) // 2 + 1):
            w[:, :, -i, 0] = w[:, :, i, 0].conj()
        w[:, :, 0, 0] = w[:, :, 0, 0].real
        return w

    def embedded_rhs(self, w: np.ndarray) -> np.ndarray:
        r"""The right-hand side from Cartesian components in space.

        On the torus `$x = (R\cos\Theta, R\sin\Theta, -r\sin\theta)$`
        with `$R = 1/\kappa + r\cos\theta$` and `$\Theta = \kappa s$`:
        `$\mathbf{u}\times\omega - \nu\nabla\times\omega$`, its first
        component times `$h$`, plus the straight pipe's `$\nu\nabla\times
        \nabla\times$` of `$w$`, which the implicit step takes away.
        """
        self.grid(4 * self.n0, 96)
        w = self.phys(w)

        def curl(kap, u):
            turn = self._torus(kap)[1]
            grad = np.einsum("ajt,a...tx->j...tx", turn, self._slopes(kap, u))
            cart = np.stack(
                [
                    grad[1, 2] - grad[2, 1],
                    grad[2, 0] - grad[0, 2],
                    grad[0, 1] - grad[1, 0],
                ]
            )
            return np.einsum("ijt,jrtx->irtx", turn, cart)

        h = self._torus(self.kap)[0][0]
        u = np.stack([w[0] / h, w[1], w[2]])
        omega = curl(self.kap, u)
        out = np.cross(u, omega, axis=0) - self.nu * curl(self.kap, omega)
        out[0] *= h
        out = self.spec(out + self.nu * curl(0.0, curl(0.0, w)))
        out[:, :, 0, 0] += self.force
        return out + 1j * self.k0 * self.frame * self.spec(w)

    def _torus(self, kap: float) -> tuple[np.ndarray, np.ndarray]:
        r"""`$h$`, and the unit vectors `$(s, r, \theta)$` at `$s = 0$`."""
        theta = 2 * np.pi / 96 * np.arange(96)
        cos, sin, nil = np.cos(theta), np.sin(theta), 0 * theta
        frame = [[nil, nil + 1, nil], [cos, nil, -sin], [-sin, nil, -cos]]
        h = 1 + kap * self.y[:, None, None] * cos[:, None]
        return h[None], np.array(frame)

    def _slopes(self, kap: float, u: np.ndarray) -> np.ndarray:
        r"""The Cartesian components' derivatives along `$s, r, \theta$`."""
        h, frame = self._torus(kap)
        cos = frame[1, 0]
        cart = np.einsum("ijt,irtx->jrtx", frame, u)
        # e_s' = -kappa X, X' = kappa e_s along s, X = e_R the first axis.
        turned = np.zeros_like(u)
        turned[0] = -kap * u[0]
        turned[1] = kap * (u[1] * cos[:, None] + u[2] * frame[2, 0][:, None])
        x = self.length[0]
        wave = 2j * np.pi / x * np.fft.fftfreq(u.shape[-1], 1 / u.shape[-1])
        along = np.fft.ifft(wave * np.fft.fft(cart)).real
        turn = 1j * np.fft.fftfreq(96, 1 / 96)[:, None]
        around = np.fft.ifft(turn * np.fft.fft(cart, axis=-2), axis=-2).real
        # Collocation on the diameter, where theta + pi is -r.
        whole = np.r_[-self.y[::-1], self.y]
        gaps = 2 * (whole[:, None] - whole) + np.eye(len(whole))
        c = gaps.prod(1)
        d = 2 * c[:, None] / c / gaps
        d -= np.diag(np.diag(d))
        d -= np.diag(d.sum(1))
        far = np.roll(cart, 48, axis=-2)[:, ::-1]
        both = np.concatenate([far, cart], axis=1)
        radial = np.einsum("ij,ajtx->aitx", d[self.n :], both)
        return np.stack(
            [
                (along + turned) / h,
                radial,
                around / self.y[:, None, None],
            ]
        )


_MODEL = "--phys.el 0.6 --phys.wi 2 --phys.beta 0.7 --phys.epsilon 0.05"
_QK = f"--phys.system quasi-keplerian --phys.re1 90 {ROUND}"
_DEAN = f"--phys.system dean --geo.eta 0.6 --phys.re 60 {ROUND}"
_VDEAN = (
    f"--phys.system viscoelastic-dean --geo.delta 3 {_MODEL} {ROUND}"
    " --phys.kappa 0.02"
)
_VPIPE = f"--phys.system viscoelastic-pipe {_MODEL} {ROUND} --phys.kappa 0.02"
_CURVED = f"--phys.system curved-pipe --geo.curvature 0.2 --phys.re 80 {ROUND}"

#: ``name: (mesh, flags, reference)``.
CASES: dict[str, tuple[tuple[int, int], str, type[Reference]]] = {
    "quasi-keplerian": (
        (2, 2),
        f"{_QK} --phys.r_omega -1.2 --geo.eta 0.7 --geo.m0 2",
        QuasiKeplerian,
    ),
    "dean": ((2, 2), f"{_DEAN} {HOLD} --geo.m0 2", Dean),
    "dean-legacy": ((1, 1), f"{_DEAN} {LEGACY} --phys.u_grid 0.3", Dean),
    "viscoelastic-dean": (
        (2, 2),
        f"{_VDEAN} {HOLD} --geo.m0 2",
        ViscoelasticDean,
    ),
    "viscoelastic-dean-legacy": (
        (2, 2),
        f"{_VDEAN} {LEGACY} --phys.u_grid 0.3 --phys.kappa 0",
        ViscoelasticDean,
    ),
    "viscoelastic-dean-dense": (
        (1, 1),
        f"{_VDEAN} {DENSE}",
        ViscoelasticDean,
    ),
    "viscoelastic-pipe": (
        (2, 2),
        f"{_VPIPE} --geo.m0 2 --phys.u_grid 0.3",
        ViscoelasticPipe,
    ),
    "viscoelastic-pipe-legacy": (
        (2, 2),
        f"{_VPIPE} {LEGACY}",
        ViscoelasticPipe,
    ),
    "viscoelastic-pipe-dense": (
        (1, 1),
        f"{_VPIPE} {DENSE}",
        ViscoelasticPipe,
    ),
    "curved-pipe": (
        (2, 2),
        f"{_CURVED} --phys.u_grid 0.4"
        " --phys.driving constant_pressure_gradient",
        Toroidal,
    ),
    "curved-pipe-bulk": ((1, 1), f"{_CURVED} {CBV}", Toroidal),
    # The straight pipe through the toroidal code: h = 1.
    "curved-pipe-straight": (
        (1, 1),
        f"{_CURVED} {CBV} --geo.curvature 0",
        Toroidal,
    ),
}


if __name__ == "__main__":
    main(__file__, CASES)
