r"""Geometry-free machinery shared by the viscoelastic (sPTT) flows.

The sPTT extension exists in two wall-bounded geometries -- the annulus
(:mod:`~dnsjax_lab.geometries.wall_bounded.annular_viscoelastic`) and the
pipe (:mod:`~dnsjax_lab.geometries.wall_bounded.cylindrical_viscoelastic`).
Both write the same equations in the **same** coordinate system
(cylindrical `$(z, r, \theta)$`), so everything that is not a radial
operator or a boundary/axis condition is identical between
them and lives here: the spin `$\leftrightarrow$` physical tensor
algebra, the basis boundary, the sPTT scalar root, the Frobenius
weights, the `$\nabla\cdot c$` curvature assembly, and the pointwise
physical-space RHS kernel.  The time integration both share is
:mod:`~dnsjax_lab.geometries.wall_bounded._viscoelastic_stepping`'s.

What is **not** here is exactly what the two geometries disagree on:
how a radial derivative is taken (a plain FD matrix on the annulus, a
parity-reduced pair on the pipe), how many walls carry a boundary row,
and the driving.  Each geometry module owns those.

The model
---------
Both geometries integrate, in cylindrical coordinates, the simplified
Phan-Thien--Tanner (sPTT) system of Lellep, Linkmann & Morozov,
*Proc. Natl. Acad. Sci. USA* **121**, e2318851121 (2024), eq. (1):

.. math::
    \partial_t \mathbf{c} + (\mathbf{u}\cdot\nabla)\mathbf{c}
      - (\nabla\mathbf{u})^{\mathsf T}\mathbf{c}
      - \mathbf{c}\,(\nabla\mathbf{u})
      = \kappa\nabla^2\mathbf{c}
      - \frac{1 - 3\epsilon + \epsilon\,\mathrm{tr}\,\mathbf{c}}
             {\mathrm{Wi}}\,(\mathbf{c} - \mathbf{I}),

    \partial_t \mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u}
      = -\nabla p + \frac{\beta}{\mathrm{Re}}\nabla^2\mathbf{u}
      + \frac{1 - \beta}{\mathrm{Re}\,\mathrm{Wi}}\nabla\cdot\mathbf{c}
      + \mathbf{f},
    \qquad \nabla\cdot\mathbf{u} = 0,

each with its own driving `$\mathbf{f}$`, and with that paper's
`$\beta = 0.8$`, `$\epsilon = 10^{-3}$`, `$\kappa = 5 \cdot 10^{-5}$` as
defaults.  The constitutive law is that of Phan-Thien & Tanner,
*J. Non-Newtonian Fluid Mech.* **2**, 353--365 (1977), and `$\kappa$` is
an artificial stress diffusivity (Sureshkumar & Beris, *J. Non-Newtonian
Fluid Mech.* **60**, 53--80, 1995).  For `$\kappa > 0$` the conformation
at a wall obeys the `$\kappa = 0$` equation (Thomas, Al-Mubaiyedh,
Sureshkumar & Khomami, *J. Non-Newtonian Fluid Mech.* **138**, 111--133,
2006), imposed in the equivalent form `$\nabla^2\mathbf{c} = 0$` as each
wall row of the conformation solve (:func:`narrow_abase_wall_row`); at
`$\kappa = 0$` the transport is hyperbolic and takes no wall condition.
All products are at most quadratic
(`$\mathrm{tr}(\mathbf{c})\,\mathbf{c}$`), so the 3/2-rule dealiasing
is exact.

State layout
------------
Solver (spin) basis, the stacked spectral array ``(9, N_r, N_m,
N_{kz})``:

.. math::
    [\,u_z,\; u_+,\; u_-,\;
      c_{zz},\; c_{z+},\; c_{z-},\; c_{+-},\; c_{++},\; c_{--}\,],

with `$u_\pm = u_r \pm i u_\theta$` and the tensor spin projections

.. math::
    c_{z\pm} = c_{rz} \pm i c_{\theta z}, \qquad
    c_{+-}   = c_{rr} + c_{\theta\theta}, \qquad
    c_{\pm\pm} = (c_{rr} - c_{\theta\theta}) \pm 2 i c_{r\theta}.

Physical basis, everything outside the time stepper (snapshots,
diagnostics, probes, initial conditions, the analysis package):

.. math::
    [\,u_z,\; u_r,\; u_\theta,\;
      c_{zz},\; c_{rz},\; c_{\theta z},\;
      c_{rr},\; c_{\theta\theta},\; c_{r\theta}\,].

A given state crosses between the two at most once
(:func:`to_spin_basis` / :func:`from_spin_basis`, driven by
:mod:`dnsjax.__main__`).

Spin weights
------------
The cylindrical Laplacian couples the physical tensor components
through `$1/r^2$` terms, as the vector Laplacian couples `$u_r$` and
`$u_\theta$`.  With `$\partial_\theta \to im$`, its angular part is
`$\tfrac{1}{r^2}(\mathcal R + im)^2$`, `$\mathcal R$` the basis-rotation
generator (the `$\partial_\theta$` action on the tensor basis).  Each
spin projection is an eigenvector of `$\mathcal R$` with eigenvalue
`$is$` (spin weight `$s$`), so `$(\mathcal R + im)^2 \to -(m + s)^2$`
and the tensor Laplacian **diagonalizes**:

.. math::
    (\nabla^2 \mathbf{c})_{\text{spin }s} =
    \Bigl[\partial_r^2 + \tfrac{1}{r}\partial_r
    - \tfrac{(m+s)^2}{r^2} - k_z^2\Bigr]\,\mathbf{c}_{\text{spin }s},

with `$s = 0$` for `$c_{zz}, c_{+-}$`, `$s = \pm1$` for `$c_{z\pm}$` and
`$s = \pm2$` for `$c_{\pm\pm}$`, i.e. `$m_{\mathrm{eff}} = m + s$`
(:data:`TENSOR_SPIN`).  Each spin component therefore diffuses through
a scalar Helmholtz solve with its own `$m_{\mathrm{eff}}$`, on the
geometry's dense/Pallas machinery.  The velocity is the same mechanism
at spin `$\pm1$` (`$u_\pm$`, `$m_{\mathrm{eff}} = m \pm 1$`) and `$0$`
(`$u_z$`).

In the pipe that spin weight also fixes the axis parity,
`$(-1)^{m+s}$` -- see the ``cylindrical_viscoelastic`` module
docstring.  The annulus has no axis and ignores it.
"""

from collections.abc import Callable
from math import pi

import numpy as np
from jax import Array, jit
from jax import numpy as jnp

from dnsjax.fd import fornberg_weights
from dnsjax.geometries.wall_bounded._base import (
    extract_mean_mode,
    get_norm2,
)
from dnsjax.harmonics import complex_harmonics, real_harmonics
from dnsjax.ic.random_field import (
    column_draw,
    hermitian_column,
    normalize_mode,
    real_product,
    scaled_wall_window,
)
from dnsjax.operators import phys_to_spec_2d, spec_to_phys_2d
from dnsjax.parameters import derived_params, params

# ── Component counts and spin weights ───────────────────────────────

#: Stacked state components: 3 velocity + 6 symmetric-tensor.
N_VE_COMPONENTS = 9
#: Independent symmetric conformation-tensor components.
N_TENSOR = 6

#: Spin weight `$s$` per tensor spin component, in the solver slot
#: order `$(c_{zz}, c_{z+}, c_{z-}, c_{+-}, c_{++}, c_{--})$`; the
#: Laplacian / Helmholtz uses `$m_{\mathrm{eff}} = m + s$` (and the
#: pipe's axis parity is `$(-1)^{m+s}$`).
TENSOR_SPIN = np.array([0, 1, -1, 0, 2, -2])

#: Spin weight of every slot of the **physical** tensor combo tuple
#: `$(c_{rr}, c_{\theta\theta}, c_{r\theta}, c_{rz}, c_{\theta z},
#: c_{zz})$`, in the sense that only its parity `$s \bmod 2$` is
#: meaningful: a physical component's axis parity is set by how many
#: of its indices are in `$\{r, \theta\}$` (each flips sign under the
#: axis reflection), which is what these entries encode.
PHYS_COMBO_SPIN = np.array([2, 2, 2, 1, 1, 0])

# Frobenius weights of the *physical* tensor components (c_zz, c_rz,
# c_theta_z, c_rr, c_theta_theta, c_r_theta): off-diagonals count
# twice in ||c||_F^2 = sum_ij |c_ij|^2.  Used by the diagnostic norm.
_C_FROB_WEIGHT = np.array([1.0, 2.0, 2.0, 1.0, 1.0, 2.0])
#: sqrt, precomputed (applied per component before the shared get_norm2).
C_FROB_SQRT = np.sqrt(_C_FROB_WEIGHT)

#: The same physical scalar expressed on the *spin* slots:
#: `$\|c\|_F^2 = |c_{zz}|^2 + |c_{z+}|^2 + |c_{z-}|^2 + |c_{+-}|^2/2 +
#: (|c_{++}|^2+|c_{--}|^2)/4$`.  Used by the correctors' ``_norm``,
#: whose arguments are solver-basis.
C_FROB_SQRT_SPIN = np.sqrt(np.array([1.0, 1.0, 1.0, 0.5, 0.25, 0.25]))


# ── Spin <-> physical tensor conversions (linear, any space) ────────


def spin_to_phys_combos(
    c_zz: Array,
    c_zp: Array,
    c_zm: Array,
    c_pm: Array,
    c_pp: Array,
    c_mm: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    r"""Spin components `$\to$` physical tensor components.

    Returned in the order `$(c_{rr}, c_{\theta\theta}, c_{r\theta},
    c_{rz}, c_{\theta z}, c_{zz})$`.
    """
    d = (c_pp + c_mm) / 2  # = c_rr - c_theta_theta
    c_rr = c_pm / 2 + d / 2
    c_thth = c_pm / 2 - d / 2
    c_rth = -0.5j * (c_pp - c_mm) / 2  # (c_++ - c_--)/(4i)
    c_rz = (c_zp + c_zm) / 2
    c_thz = -0.5j * (c_zp - c_zm)  # (c_z+ - c_z-)/(2i)
    return c_rr, c_thth, c_rth, c_rz, c_thz, c_zz


def phys_combos_to_spin(
    c_rr: Array,
    c_thth: Array,
    c_rth: Array,
    c_rz: Array,
    c_thz: Array,
    c_zz: Array,
) -> Array:
    r"""Physical tensor components `$\to$` stacked spin components.

    ``(6, ...)`` in the order `$(c_{zz}, c_{z+}, c_{z-}, c_{+-}, c_{++},
    c_{--})$`.
    """
    c_zp = c_rz + 1j * c_thz
    c_zm = c_rz - 1j * c_thz
    c_pm = c_rr + c_thth
    c_pp = (c_rr - c_thth) + 2j * c_rth
    c_mm = (c_rr - c_thth) - 2j * c_rth
    return jnp.array([c_zz, c_zp, c_zm, c_pm, c_pp, c_mm])


# ── Physical <-> solver basis (the 9-component boundary) ────────────


def to_spin_basis(state: Array) -> Array:
    r"""Physical 9-component state `$\to$` solver spin basis.

    Maps `$(u_z, u_r, u_\theta, c_{zz}, c_{rz}, c_{\theta z}, c_{rr},
    c_{\theta\theta}, c_{r\theta})$` to
    `$(u_z, u_+, u_-, c_{zz}, c_{z+}, c_{z-}, c_{+-}, c_{++},
    c_{--})$` -- the per-mode-diagonal basis of the `$H_k$`/`$H_c$`
    solves in which the whole time stepper works (every entry a spin
    projection: `$u_\pm$` are the spin-`$\pm1$` components of the
    velocity vector).  The 9-component counterpart of
    :func:`~dnsjax.geometries.wall_bounded._base.to_pm_basis`, and
    like it the boundary crossed at most once per state
    (:mod:`dnsjax.__main__`); elementwise on the unsharded component
    axis, so it needs no collective and applies unchanged to a single
    mode column ``(9, N_y)``.  Inverse: :func:`from_spin_basis`.
    """
    u_r, u_theta = state[1], state[2]
    vel = jnp.array([state[0], u_r + 1j * u_theta, u_r - 1j * u_theta])
    spin = phys_combos_to_spin(
        state[6], state[7], state[8], state[4], state[5], state[3]
    )
    return jnp.concatenate([vel, spin])


def from_spin_basis(state: Array) -> Array:
    r"""Solver spin basis `$\to$` physical 9-component state.

    Inverse of :func:`to_spin_basis`.
    """
    u_plus, u_minus = state[1], state[2]
    c_rr, c_thth, c_rth, c_rz, c_thz, c_zz = spin_to_phys_combos(
        state[3], state[4], state[5], state[6], state[7], state[8]
    )
    return jnp.array(
        [
            state[0],
            (u_plus + u_minus) / 2,
            -1j * (u_plus - u_minus) / 2,
            c_zz,
            c_rz,
            c_thz,
            c_rr,
            c_thth,
            c_rth,
        ]
    )


# ── sPTT scalar root (JAX-free, build-time) ─────────────────────────


def solve_ptt_f(g: np.ndarray) -> np.ndarray:
    r"""Solve `$f^3 - f^2 = g$` for `$f \ge 1$` (Newton, `$g \ge 0$`).

    `$g = 2\epsilon(\mathrm{Wi}\,S)^2$` is the sPTT extensibility term
    of the laminar (pointwise-equilibrium) conformation, with `$S$` the
    local laminar shear; `$f = 1$` for `$\epsilon = 0$` (or zero shear).
    """
    f = np.ones_like(g)
    for _ in range(100):
        num = f**3 - f**2 - g
        den = 3.0 * f**2 - 2.0 * f
        f = f - num / den
    return f


def sheared_equilibrium(
    wis: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""The sPTT conformation in equilibrium with a steady shear.

    *wis* is `$\mathrm{Wi}\,S$`, `$S$` the only nonzero velocity gradient.
    Returns the shear component `$x = \mathrm{Wi}\,S/f$`
    (:func:`solve_ptt_f`) and the normal one along the flow,
    `$1 + 2x^2$`; the other normal components are 1 and the rest zero.
    NumPy, build-time.
    """
    x = wis / solve_ptt_f(2.0 * eps * wis**2)
    return x, 1.0 + 2.0 * x**2


# ── Narrow (banded-storage-fitting) Laplacian BC wall row ───────────


def narrow_abase_wall_row(
    rs: np.ndarray, D1: np.ndarray, fd_order: int, *, inner: bool
) -> np.ndarray:
    r"""One full `$A_{\mathrm{base}}$` wall row using a **narrow** `$D_2$`.

    The regular `$D_2$` boundary row (:func:`dnsjax.fd.build_diff_matrices`)
    spans `$p+2$` points and does not fit banded storage (half-bandwidth
    `$p$`).  The `$\nabla^2 c = 0$` wall BC only needs the Laplacian
    *evaluated at the wall row*, so a `$(p+1)$`-point one-sided `$D_2$`
    stencil (accuracy `$p-1$`, acceptable for an artificial-diffusion BC)
    is used for the wall rows only, giving a row that fits the band
    (columns `$0..p$` at an inner wall, `$N-p-1..N-1$` at an outer one).
    The identical narrow row is used in every backend so all factor the
    same matrix.  `$D_1$` already fits (`$p+1$`-point), so only `$D_2$`
    is narrowed.

    Returns the full-length `$(N_r,)$` row
    `$A_{\mathrm{base}} = D_2 + (1/r) D_1$` at the inner wall
    (*inner*) or the outer one.  The annulus takes both; the pipe takes
    only the outer (its axis is closed by parity, not by a boundary
    row).  One-sided at a wall, the `$D_2$` stencil never crosses the
    pipe axis, so the row is parity-independent there.
    """
    N = len(rs)
    p = fd_order
    row = np.zeros(N)
    if inner:
        # Inner wall (row 0): narrow one-sided D2 on nodes 0..p.
        w = fornberg_weights(rs[0], rs[0 : p + 1], 2)[:, 2]
        row[0 : p + 1] = w + (1.0 / rs[0]) * D1[0, 0 : p + 1]
    else:
        # Outer wall (row N-1): narrow one-sided D2 on nodes N-p-1..N-1.
        w = fornberg_weights(rs[-1], rs[N - p - 1 :], 2)[:, 2]
        row[N - p - 1 :] = w + (1.0 / rs[-1]) * D1[-1, N - p - 1 :]
    return row


# ── Norms ───────────────────────────────────────────────────────────


def get_norm2_conformation(
    c_phys: Array, k_metric: Array, y_weights: Array
) -> Array:
    r"""Volume-averaged Frobenius norm `$\langle \|c\|_F^2 \rangle$`.

    From the **physical** components `$(c_{zz}, c_{rz}, c_{\theta z},
    c_{rr}, c_{\theta\theta}, c_{r\theta})$` (off-diagonal weights 2):
    the diagnostic form, applied outside the solver.  Its solver-basis
    counterpart is the spin weighting :data:`C_FROB_SQRT_SPIN` that the
    correctors' ``_norm`` applies.
    """
    w = jnp.asarray(C_FROB_SQRT, dtype=c_phys.real.dtype).reshape(
        N_TENSOR, 1, 1, 1
    )
    return get_norm2(c_phys * w, k_metric, y_weights)


# ── The polymer's statistics ────────────────────────────────────────


def smallest_eigenvalue(tensor: Array) -> Array:
    r"""Smallest eigenvalue of symmetric 3x3 tensors, elementwise.

    *tensor* is ``(6, ...)`` in the stored order, physical space; the
    result drops the leading axis.  Its error is round-off on the
    *largest* eigenvalue: where the two largest lie close the smallest is
    read off the characteristic cubic, elsewhere from the 2x2 block left
    over by the largest one's eigenvector, as the cubic alone loses half
    the digits there.  Elementwise arithmetic, so it needs no batched
    LAPACK call and runs on sharded fields as they are.
    """
    zz, rz, tz, rr, tt, rt = tensor
    third = (rr + tt + zz) / 3
    dr, dt, dz = rr - third, tt - third, zz - third
    size = jnp.sqrt((dr**2 + dt**2 + dz**2 + 2 * (rz**2 + tz**2 + rt**2)) / 6)
    tiny = jnp.finfo(size.dtype).tiny ** 0.25
    scale = jnp.maximum(size, tiny)
    det = (
        dr * (dt * dz - tz**2)
        - rt * (rt * dz - tz * rz)
        + rz * (rt * tz - dt * rz)
    )
    half_det = jnp.clip(det / (2 * scale**3), -1.0, 1.0)
    angle = jnp.arccos(half_det) / 3
    cubic = third + 2 * size * jnp.cos(angle + 2 * pi / 3)
    largest = third + 2 * size * jnp.cos(angle)

    # The largest one's eigenvector: the longest cross product of two
    # rows of the shifted tensor.
    rows = (
        (rr - largest, rt, rz),
        (rt, tt - largest, tz),
        (rz, tz, zz - largest),
    )
    crosses = [_cross(rows[i], rows[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    v, length = crosses[0], _dot(crosses[0], crosses[0])
    for other in crosses[1:]:
        longer = _dot(other, other) > length
        v = [jnp.where(longer, b, a) for a, b in zip(v, other, strict=True)]
        length = jnp.where(longer, _dot(other, other), length)
    v = _unit(v)
    # Two directions across it, and the tensor's block on them.
    zero = jnp.zeros_like(rr)
    along_r = jnp.abs(v[0]) > 0.6
    p = _unit(
        [
            jnp.where(along_r, -v[1], zero),
            jnp.where(along_r, v[0], -v[2]),
            jnp.where(along_r, zero, v[1]),
        ]
    )
    q = _cross(v, p)
    on_p = [_dot(row, p) for row in ((rr, rt, rz), (rt, tt, tz), (rz, tz, zz))]
    on_q = [_dot(row, q) for row in ((rr, rt, rz), (rt, tt, tz), (rz, tz, zz))]
    pp, pq, qq = _dot(p, on_p), _dot(q, on_p), _dot(q, on_q)
    block = (pp + qq) / 2 - jnp.sqrt(((pp - qq) / 2) ** 2 + pq**2)
    return jnp.where(size <= tiny, third, jnp.where(det > 0, block, cubic))


def _dot(a, b) -> Array:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b) -> tuple[Array, Array, Array]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _unit(a) -> list[Array]:
    length = jnp.sqrt(_dot(a, a))
    length = jnp.where(length > 0, length, 1.0)
    return [x / length for x in a]


def conformation_eig_min(conformation: Array) -> Array:
    """Smallest eigenvalue of the tensor over the nonlinear term's grid.

    *conformation* is spectral, physical components; six inverse
    transforms.  The wall-normal padding rows of that grid, zero in every
    field, are left out.
    """
    lowest = smallest_eigenvalue(spec_to_phys_2d(conformation))
    row = jnp.arange(lowest.shape[0])[:, None, None]
    return jnp.min(jnp.where(row < params.res.ny, lowest, jnp.inf))


def polymer_columns(
    state: Array,
    div_c: tuple[Array, Array, Array],
    k_metric: Array,
    y_weights: Array,
) -> dict[str, Array]:
    r"""The conformation's ``stats.dat`` columns.

    From the **physical** 9-component *state* and *div_c*, the
    `$(r, \theta, z)$` components of `$\nabla\cdot\mathbf{c}$`:

    - `$W_p = \tfrac{1-\beta}{\mathrm{Re}\,\mathrm{Wi}}
      \langle\mathbf{u}\cdot\nabla\cdot\mathbf{c}\rangle$`: the
      polymer's work on the velocity, so a steady state has
      `$I = D_s - W_p$` (`$W_p < 0$`: the polymer drains it).
    - `$\langle\mathrm{tr}\,\mathbf{c}\rangle$` and the elastic
      energy `$E_p = \tfrac{1-\beta}{2\,\mathrm{Re}\,\mathrm{Wi}}
      (\langle\mathrm{tr}\,\mathbf{c}\rangle - 3)$`;
    - with ``outs.conformation_eig_min``, ``c_eig_min``:
      :func:`conformation_eig_min`, which the equations keep positive.
    """
    volfac = derived_params.volume_fac
    coef = (1.0 - params.phys.beta) / (params.phys.re * params.phys.wi)
    div_r, div_th, div_z = div_c
    work = jnp.sum(
        jnp.conj(state[:3]) * k_metric * jnp.array([div_z, div_r, div_th]),
        axis=(0, 2, 3),
    ).real
    mean = extract_mean_mode(state[3:])  # (6, Nr)
    trace = (mean[0] + mean[3] + mean[4]).real  # c_zz + c_rr + c_thth
    mean_trace = jnp.dot(y_weights, trace) / volfac
    columns = {
        "W_p": coef * jnp.dot(y_weights, work) / volfac,
        "E_p": coef / 2.0 * (mean_trace - 3.0),
        "TrC": mean_trace,
    }
    if params.outs.conformation_eig_min:
        columns["c_eig_min"] = conformation_eig_min(state[3:])
    return columns


# ── Random start of the conformation ────────────────────────────────

#: Where the tensor's ``(i, j)`` entry, ``i, j`` over `$(r, \theta, z)$`,
#: sits in the stored order, and the entry each stored component is.
_ENTRY = ((3, 5, 1), (5, 4, 2), (1, 2, 0))
_STORED = ((2, 2), (0, 2), (1, 2), (0, 0), (1, 1), (0, 1))


@jit
def _stretched(tensor: Array, noise: Array) -> Array:
    r"""`$[\mathbf{c} + (I + \mathbf{n})\,\mathbf{c}\,(I + \mathbf{n})]/2$`.

    Spectral fields in and out.
    """
    c, n = spec_to_phys_2d(tensor), spec_to_phys_2d(noise)
    s = [[n[_ENTRY[i][j]] + (i == j) for j in range(3)] for i in range(3)]
    left = [
        [sum(s[i][k] * c[_ENTRY[k][j]] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    stretched = phys_to_spec_2d(
        jnp.stack(
            [sum(left[i][k] * s[k][j] for k in range(3)) for i, j in _STORED]
        )
    )
    return (tensor + stretched) / 2


def random_conformation(
    laminar: Array,
    amplitude: float,
    nodes: Array,
    y_weights: Array,
    k_metric: Array,
    window_base: np.ndarray,
    wn_filter: np.ndarray,
    smoothness: float,
    wall_confinement: float,
    seed: int,
    envelope: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> Array:
    r"""The laminar conformation under a random stretch.

    `$[\mathbf{c} + (I + \mathbf{n})\,\mathbf{c}\,(I + \mathbf{n})]/2$`
    for the *laminar* `$\mathbf{c}$` and a random symmetric
    `$\mathbf{n}$`.  The congruence is never indefinite, but singular
    where `$I + \mathbf{n}$` is; the average with `$\mathbf{c}$` keeps
    every eigenvalue above half of `$\mathbf{c}$`'s smallest there, so
    the result is positive definite at any *amplitude*.  `$\mathbf{n}$`
    holds the lower half of the stored modes, so the product lies in
    the stored ones and nothing is truncated: this holds at every
    `$(\theta, z)$`, not on the grid alone.

    *laminar* and the result are ``(6, N_r, N_m, N_kz)``, the physical
    components `$(c_{zz}, c_{rz}, c_{\theta z}, c_{rr},
    c_{\theta\theta}, c_{r\theta})$`.  Those of `$\mathbf{n}$` are each
    the transform of a real field, drawn, filtered (*wn_filter*) and
    windowed (*window_base* narrowed to the mode, squared) as the
    velocity's wall-normal component is (:mod:`dnsjax.ic.random_field`),
    then passed through *envelope* ``(column, m)``, if any.
    `$\mathbf{n}$` vanishes at the walls, which keep their laminar
    values, and :func:`get_norm2_conformation` of it is *amplitude*
    squared, so *amplitude* is a relative change.  Built per device; at
    *amplitude* 0 the result is *laminar* itself.
    """
    from dnsjax.snapshot import assemble_local_shards

    if amplitude == 0:
        return laminar
    n_theta, n = params.res.nz, len(nodes)
    half_m, half_kz = (n_theta // 2 - 1) // 2, (params.res.nx // 2 - 1) // 2
    if half_m == half_kz == 0:
        raise ValueError(
            "init.random_conformation_amplitude needs res.ntheta or res.nz "
            "of at least 6: the stretch takes the lower half of the modes."
        )
    weights = np.asarray(y_weights)
    kz = real_harmonics(params.res.nx) * (2 * pi / params.geo.lx)
    # Physical azimuthal wavenumbers m = m0 * harmonic over the wedge.
    harmonic = complex_harmonics(n_theta)
    m = params.geo.m0 * harmonic
    decay = 1.0 - smoothness

    def fill_local(buf, m_start, n_m, kz_start, n_kz):
        for li in range(n_m):
            for lj in range(n_kz):
                i, j = m_start + li, kz_start + lj
                if i == j == 0 or abs(harmonic[i]) > half_m or j > half_kz:
                    continue
                # A stream of its own, apart from the velocity's draw at
                # the same mode and seed.
                if j == 0:
                    col = hermitian_column(
                        seed, i, n_theta, n, rows=N_TENSOR, stream=(1,)
                    )
                else:
                    col = column_draw(
                        seed, i, j, n, rows=N_TENSOR, stream=(1,)
                    )
                window = scaled_wall_window(
                    window_base, np.hypot(kz[j], m[i]), wall_confinement
                )
                col = real_product(col, wn_filter.T) * window**2
                if envelope is not None:
                    col = envelope(col, int(m[i]))
                buf[:, :, li, lj] = normalize_mode(
                    col, weights, decay ** (abs(kz[j]) + abs(m[i]))
                )

    noise = assemble_local_shards(fill_local, N_TENSOR)
    norm2 = get_norm2_conformation(noise, k_metric, y_weights)
    return _stretched(laminar, noise * (amplitude / norm2**0.5))


# ── Spectral tensor divergence (the curvature terms) ────────────────


def div_c_assemble(
    dr: Array,
    c_rr: Array,
    c_thth: Array,
    c_rth: Array,
    c_rz: Array,
    c_thz: Array,
    c_zz: Array,
    im: Array,
    ikz: Array,
    inv_r: Array,
) -> tuple[Array, Array, Array]:
    r"""Assemble `$\nabla\cdot c$` from its radial derivatives.

    .. math::
        (\nabla\cdot c)_r &= \partial_r c_{rr}
            + \tfrac{im}{r}c_{r\theta} + ik_z c_{rz}
            + \tfrac{c_{rr}-c_{\theta\theta}}{r}, \\
        (\nabla\cdot c)_\theta &= \partial_r c_{r\theta}
            + \tfrac{im}{r}c_{\theta\theta} + ik_z c_{\theta z}
            + \tfrac{2 c_{r\theta}}{r}, \\
        (\nabla\cdot c)_z &= \partial_r c_{rz}
            + \tfrac{im}{r}c_{\theta z} + ik_z c_{zz}
            + \tfrac{c_{rz}}{r}.

    *dr* holds `$(\partial_r c_{rr}, \partial_r c_{r\theta},
    \partial_r c_{rz})$` -- the only geometry-dependent input, since
    the annulus differentiates with a plain `$D_1$` and the pipe with
    the parity-reduced pair.  Everything else (the `$1/r$` curvature
    terms) is common, and is single-sourced here so the two geometries
    cannot drift.
    """
    div_r = dr[0] + im * inv_r * c_rth + ikz * c_rz + inv_r * (c_rr - c_thth)
    div_th = dr[1] + im * inv_r * c_thth + ikz * c_thz + inv_r * 2 * c_rth
    div_z = dr[2] + im * inv_r * c_thz + ikz * c_zz + inv_r * c_rz
    return div_r, div_th, div_z


# ── Pointwise physical-space RHS kernel ─────────────────────────────


def pointwise_rhs(
    phys: Array, inv_r_padded: Array, wi: float, eps: float
) -> tuple[Array, Array, Array]:
    r"""The whole pointwise (physical-space) stage of the sPTT RHS.

    Pure, coordinate-level arithmetic on the 36 transformed fields --
    identical in every cylindrical-coordinate geometry, so both
    viscoelastic flows call this one kernel.

    *phys* is the batch produced by the inverse transform, in the
    fixed order

    ``[u_z, u_r, u_theta]`` (3),
    ``[L_rr, L_rth, L_rz, L_thr, L_thth, L_thz, L_zr, L_zth, L_zz]``
    (9, the velocity gradient `$L_{ij} = \partial_i u_j$`),
    ``[c_rr, c_thth, c_rth, c_rz, c_thz, c_zz]`` (6),
    then that same tensor order repeated for
    `$\partial_r c$`, `$\partial_\theta c$`, `$\partial_z c$`
    (18) -- 36 fields.  *inv_r_padded* is `$1/r$` on the padded
    physical grid.

    Returns ``(out_phys, om_phys, trc)``:

    - *out_phys* ``(9, ...)``, the nonlinear terms in the physical
      order ``[NL_z, NL_r, NL_th, N_rr, N_thth, N_rth, N_rz, N_thz,
      N_zz]``: the rotational velocity term
      `$\mathbf{u}\times\boldsymbol\omega$`, and the conformation
      transport
      `$-\mathbf{u}\cdot\nabla\mathbf{c}
      + (\nabla u)^{\!\top}c + c\,\nabla u
      - \tfrac{f(\mathrm{tr}\,c)}{\mathrm{Wi}}(c-\mathbb{I})$` with
      `$f = 1 - 3\epsilon + \epsilon\,\mathrm{tr}\,c$`.  The tensor
      advection carries the `$u_\theta/r$` basis-rotation
      (Christoffel) corrections, which is the only place the
      curvilinear frame enters pointwise.
    - *om_phys* `$(\omega_z, \omega_r, \omega_\theta)$`, taken free
      from the antisymmetric part of `$L$` (no separate curl).
    - *trc* `$\mathrm{tr}\,c$`, for the ``TrC_max`` measurement.

    The viscous / diffusive Laplacians, the driving, and the
    polymer-stress divergence are **not** here: they are FFT-free and
    each geometry adds them spectrally around this call.
    """
    uz_p, ur_p, uth_p = phys[0], phys[1], phys[2]
    Lrr_p, Lrth_p, Lrz_p = phys[3], phys[4], phys[5]
    Lthr_p, Lthth_p, Lthz_p = phys[6], phys[7], phys[8]
    Lzr_p, Lzth_p, Lzz_p = phys[9], phys[10], phys[11]
    crr, cthth, crth, crz, cthz, czz = (
        phys[12],
        phys[13],
        phys[14],
        phys[15],
        phys[16],
        phys[17],
    )
    drc = phys[18:24]
    dthc = phys[24:30]
    dzc = phys[30:36]

    uth_over_r = uth_p * inv_r_padded

    # ── Velocity nonlinear term u x omega (rotational form) ──
    # omega is free from the antisymmetric part of L.
    om_r = Lthz_p - Lzth_p
    om_th = Lzr_p - Lrz_p
    om_z = Lrth_p - Lthr_p
    NLu_r = uth_p * om_z - uz_p * om_th
    NLu_th = uz_p * om_r - ur_p * om_z
    NLu_z = ur_p * om_th - uth_p * om_r

    # ── Conformation nonlinear term N_c (advection + stretching +
    # relaxation), physical, per component ──
    # advection scalar part adv(f) = u_r d_r f + (u_th/r) d_th f + u_z d_z f
    def _adv(k: int) -> Array:
        return ur_p * drc[k] + uth_over_r * dthc[k] + uz_p * dzc[k]

    adv_rr, adv_thth, adv_rth = _adv(0), _adv(1), _adv(2)
    adv_rz, adv_thz, adv_zz = _adv(3), _adv(4), _adv(5)
    ucgrad_rr = adv_rr - 2 * uth_over_r * crth
    ucgrad_thth = adv_thth + 2 * uth_over_r * crth
    ucgrad_rth = adv_rth + uth_over_r * (crr - cthth)
    ucgrad_rz = adv_rz - uth_over_r * cthz
    ucgrad_thz = adv_thz + uth_over_r * crz
    ucgrad_zz = adv_zz

    # Stretching S = L^T c + c L (symmetric); L_ij = d_i u_j.
    S_rr = 2 * (Lrr_p * crr + Lthr_p * crth + Lzr_p * crz)
    S_thth = 2 * (Lrth_p * crth + Lthth_p * cthth + Lzth_p * cthz)
    S_zz = 2 * (Lrz_p * crz + Lthz_p * cthz + Lzz_p * czz)
    S_rth = (
        Lrr_p * crth
        + Lthr_p * cthth
        + Lzr_p * cthz
        + crr * Lrth_p
        + crth * Lthth_p
        + crz * Lzth_p
    )
    S_rz = (
        Lrr_p * crz
        + Lthr_p * cthz
        + Lzr_p * czz
        + crr * Lrz_p
        + crth * Lthz_p
        + crz * Lzz_p
    )
    S_thz = (
        Lrth_p * crz
        + Lthth_p * cthz
        + Lzth_p * czz
        + crth * Lrz_p
        + cthth * Lthz_p
        + cthz * Lzz_p
    )

    # Relaxation -(c - I)(1 - 3eps + eps tr c)/Wi.
    trc = crr + cthth + czz
    fac = (1.0 - 3.0 * eps + eps * trc) / wi
    R_rr = -(crr - 1.0) * fac
    R_thth = -(cthth - 1.0) * fac
    R_zz = -(czz - 1.0) * fac
    R_rth = -crth * fac
    R_rz = -crz * fac
    R_thz = -cthz * fac

    Nc_rr = -ucgrad_rr + S_rr + R_rr
    Nc_thth = -ucgrad_thth + S_thth + R_thth
    Nc_rth = -ucgrad_rth + S_rth + R_rth
    Nc_rz = -ucgrad_rz + S_rz + R_rz
    Nc_thz = -ucgrad_thz + S_thz + R_thz
    Nc_zz = -ucgrad_zz + S_zz + R_zz

    out_phys = jnp.array(
        [
            NLu_z,
            NLu_r,
            NLu_th,
            Nc_rr,
            Nc_thth,
            Nc_rth,
            Nc_rz,
            Nc_thz,
            Nc_zz,
        ]
    )
    om_phys = jnp.array([om_z, om_r, om_th])
    return out_phys, om_phys, trc


# ── FFT-free linear / mean conformation coupling (CN/AB2 scheme) ────


def conformation_coupling_core(
    combos: tuple[Array, Array, Array, Array, Array, Array],
    ident: Array,
    eps: float,
    wi: float,
    mean: tuple[Array, Array, Array, Array, Array, Array, Array] | None,
) -> Array:
    r"""The CN/AB2-implicit part of the conformation RHS, 6 spin slots.

    The spectral algebra, free of any radial operator:

    - the **linear relaxation** `$-(1-3\epsilon)(c-\mathbb{I})/
      \mathrm{Wi}$` -- **always** folded in (a linear reaction term,
      like the viscous Laplacian);
    - the instantaneous **mean-flow** coupling -- mean advection
      `$-\bar{\mathbf{u}}\cdot\nabla\mathbf{c}$` (the `$\bar u_\theta\,
      \partial_\theta$` / `$\bar u_z\,\partial_z$` parts with the
      curvilinear Christoffel corrections; `$\bar u_r \equiv 0$` at the
      mean mode) and mean-shear stretching `$\bar{L}^{\!\top}c + c\bar
      {L}$` with the mean velocity gradient `$\bar L$`
      (`$\bar L_{r\theta}=\partial_r\bar u_\theta$`,
      `$\bar L_{rz}=\partial_r\bar u_z$`,
      `$\bar L_{\theta r}=-\bar u_\theta/r$`; spin-mixing, fine for the
      Picard corrector) -- gated by ``params.step.implicit_mean_coupling``
      (default on), exactly as the velocity `$L_{mf}$` is.

    Written on the physical tensor *combos* (identical algebra to
    :func:`pointwise_rhs`, restricted to `$\bar{\mathbf{u}}$`), so the
    explicit remainder ``get_rhs - _l_bf`` is exactly the
    fluctuation-fluctuation advection / stretching and the nonlinear
    relaxation part.  No Fourier transform (mean profile x spectral
    field is a pointwise-in-`$r$` product).

    *ident* is the spectral image of `$\mathbb{I}$` (1 at the mean
    mode, 0 elsewhere) -- in physical space :func:`pointwise_rhs` gets
    that for free, but here the arithmetic is spectral.

    *mean* is ``None`` when the mean coupling is off (the caller then
    skips building it at all), or the tuple ``(mean_uz, mean_uth,
    dr_mean_uz, dr_mean_uth, im, ikz, inv_r)`` with the profiles
    already broadcast to ``(N_r, 1, 1)``: taking `$\partial_r$` of a
    mean profile is the one geometry-dependent step, so the caller
    owns it.  The moving-frame term is likewise the caller's (it needs
    `$k_z$` against the solver-basis state).
    """
    cs_rr, cs_thth, cs_rth, cs_rz, cs_thz, cs_zz = combos

    faclin = (1.0 - 3.0 * eps) / wi
    Nc_rr = -(cs_rr - ident) * faclin
    Nc_thth = -(cs_thth - ident) * faclin
    Nc_zz = -(cs_zz - ident) * faclin
    Nc_rth = -cs_rth * faclin
    Nc_rz = -cs_rz * faclin
    Nc_thz = -cs_thz * faclin

    if mean is not None:
        mean_uz, mean_uth, dr_mean_uz, dr_mean_uth, im, ikz, inv_r = mean
        uth_over_r = mean_uth * inv_r
        Lbar_rth = dr_mean_uth  # d_r u_theta
        Lbar_rz = dr_mean_uz  # d_r u_z
        Lbar_thr = -uth_over_r  # -u_theta / r

        # Mean advection (u_r == 0): (u_theta/r) d_theta + u_z d_z, with
        # the same Christoffel corrections as ``pointwise_rhs``.
        def _madv(x: Array) -> Array:
            return uth_over_r * (im * x) + mean_uz * (ikz * x)

        ucgrad_rr = _madv(cs_rr) - 2 * uth_over_r * cs_rth
        ucgrad_thth = _madv(cs_thth) + 2 * uth_over_r * cs_rth
        ucgrad_rth = _madv(cs_rth) + uth_over_r * (cs_rr - cs_thth)
        ucgrad_rz = _madv(cs_rz) - uth_over_r * cs_thz
        ucgrad_thz = _madv(cs_thz) + uth_over_r * cs_rz
        ucgrad_zz = _madv(cs_zz)

        # Mean-shear stretching L_bar^T c + c L_bar (spin-mixing).
        Nc_rr = Nc_rr - ucgrad_rr + 2 * Lbar_thr * cs_rth
        Nc_thth = Nc_thth - ucgrad_thth + 2 * Lbar_rth * cs_rth
        Nc_zz = Nc_zz - ucgrad_zz + 2 * Lbar_rz * cs_rz
        Nc_rth = Nc_rth - ucgrad_rth + Lbar_thr * cs_thth + cs_rr * Lbar_rth
        Nc_rz = Nc_rz - ucgrad_rz + Lbar_thr * cs_thz + cs_rr * Lbar_rz
        Nc_thz = Nc_thz - ucgrad_thz + Lbar_rth * cs_rz + cs_rth * Lbar_rz

    return phys_combos_to_spin(Nc_rr, Nc_thth, Nc_rth, Nc_rz, Nc_thz, Nc_zz)


# ── Corrector convergence norm ──────────────────────────────────────


def combined_norm(
    correction: Array, k_metric: Array, y_weights: Array
) -> Array:
    r"""Combined L2 convergence norm, `$\sqrt{\|u\|^2 + \|c\|_F^2}$`.

    Corrections live in the solver spin basis, so the `$u_\pm$` pair
    carries the 1/2 weight and the tensor slots the spin Frobenius
    weights (:data:`C_FROB_SQRT_SPIN`) -- the same physical scalar the
    diagnostic norms report for a physical-basis array.
    """
    pm2 = get_norm2(correction[1:3], k_metric, y_weights)
    uz2 = get_norm2(correction[:1], k_metric, y_weights)
    w = jnp.asarray(C_FROB_SQRT_SPIN, dtype=correction.real.dtype).reshape(
        N_TENSOR, 1, 1, 1
    )
    c2 = get_norm2(correction[3:] * w, k_metric, y_weights)
    return jnp.sqrt(uz2 + pm2 / 2 + c2)
