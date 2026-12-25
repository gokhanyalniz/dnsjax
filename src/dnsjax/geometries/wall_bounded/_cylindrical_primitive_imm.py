r"""Legacy primitive `$(u_\pm, p)$` influence-matrix path, cylindrical.

``res.consistent_imm`` is **on by default**; the pipe's implicit step is
then the spin-quad reformulation
(:func:`._cylindrical_stepping._imm_iteration_vw`), which never forms a
pressure.  Setting the flag to ``False`` selects the **legacy** scheme
kept here: the primitive Kleiser-Schumann influence-matrix method,
which solves `$(u_z, u_+, u_-)$` against a pressure Poisson solve and
enforces continuity only at the wall.  It is retained for reference
and for reproducing older trajectories; a state it steps carries a
truncation-level discrete divergence, amplified at the wall
(converging under refinement).  The full comparison and the measured
ledger: the :mod:`dnsjax.parameters` Design notes
("Consistent influence matrix") and the shared scheme record on
:func:`~dnsjax.geometries.wall_bounded.cartesian._imm_iteration`.

Everything here is reachable **only** when the flag is off, so
``cylindrical.py`` and ``_cylindrical_stepping.py`` import this module
lazily inside their flag-off branches and the default path never
imports it.  The dependency runs the other way at module scope -- this
module imports the shared `$H_k$` builders and types from
``cylindrical.py`` -- which is why the import must be deferred there.

Contents: the Neumann-BC pressure Poisson operator in both storage
backends (:func:`_build_Lk_band_gpu`, :func:`_build_Lk_dense_gpu`), the
three-family `$H_k$` group `$(+, -, z)$` this scheme needs
(:func:`_hk_bands`, :func:`_hk_dense_op` -- the default path builds the
two-family spin pair instead), the matrix-free applies
(:func:`_abase_matvec`, :func:`_lk_matvec`), the homogeneous-column /
influence-matrix derivation (:func:`derive_homogeneous_data`), and the
step itself (:func:`_imm_iteration_vp`).  The terms it has in common
with the annulus's legacy pass: :mod:`._curvilinear_primitive_imm`.
"""

from collections.abc import Iterator

from jax import Array
from jax import numpy as jnp

from ...parameters import derived_params, params
from ...solvers import (
    DenseJAXSolver,
    _assemble_banded_operator,
    _banded_diag_column,
    _banded_from_dense,
    _banded_wall_row,
)
from ._base import influence_reciprocal, wall_unit_column
from ._curvilinear_primitive_imm import (
    helmholtz_stage,
    remove_mean_radial,
    spin_divergence,
    spin_meff2,
    wall_pressure_response,
    zero_walls,
)
from .cylindrical import (
    CylindricalFlow,
    Fourier,
    _apply_bulk_correction,
    _build_Hk_band_gpu,
    _build_Hk_dense_gpu,
    _parity_y_matvec,
)

#: The one Dirichlet wall row, `$r = 1$`.
_WALLS = (-1,)

# ── Pressure Poisson operator (Neumann BC) ──────────────────


def _build_Lk_band_gpu(
    D1_wall: Array,
    band_even: Array,
    band_odd: Array,
    m_is_even: Array,
    m2: Array,
    inv_r2: Array,
    kz2: Array,
    mean_mask: Array,
    p: int,
) -> Array:
    r"""Build `$L_k$` in banded storage for the banded backend.

    Same operator as :func:`_build_Lk_dense_gpu`,
    but assembled directly in banded layout
    ``(Nm, Nkz, Nr, 2p+1)`` (``band[..., i, d] = L_k[..., i, i-p+d]``)
    from the base-operator bands, with no ``(Nr, Nr)`` per mode.

    Parameters
    ----------
    D1_wall:
        Last row of `$D_1$` (parity-independent), shape ``(Nr,)``.
    band_even, band_odd:
        Banded `$A_{\mathrm{base}}$` for even/odd parity,
        shape ``(Nr, 2p+1)``.
    m_is_even, m2:
        Pressure parity selector and `$m^2$`, shape ``(Nm, 1, 1)``.
    inv_r2:
        `$1/r_j^2$`, shape ``(Nr,)``.
    kz2:
        `$k_z^2$`, shape ``(1, Nkz, 1)``.
    mean_mask:
        Mean-mode boolean mask, shape ``(Nm, Nkz, 1)``.
    p:
        Band half-width (``fd_order`` for the direct-fit `$D_2$`).
    """
    Nr = band_even.shape[0]
    band_base = jnp.where(m_is_even, band_even[None], band_odd[None])
    diag = -(m2 * inv_r2 + kz2)  # (Nm, Nkz, Nr)
    # Single wall (r = 1): Neumann D1[-1, :] in band form, identity
    # (pin) at the mean mode; r = 0 regularity is built into the
    # parity-reduced base band, so no inner-wall row.
    neumann = _banded_wall_row(D1_wall, Nr - 1, p)
    wall = jnp.where(
        mean_mask, _banded_diag_column(p, band_base.dtype), neumann
    )  # (Nm, Nkz, 2p+1)
    return _assemble_banded_operator(
        band_base[:, None], 1.0, diag, [(Nr - 1, wall)]
    )


def _build_Lk_dense_gpu(
    D1_wall: Array,
    A_base_even: Array,
    A_base_odd: Array,
    m_is_even: Array,
    m2: Array,
    inv_r2: Array,
    kz2: Array,
    mean_mask: Array,
) -> Array:
    r"""Build dense `$L_k$` on the device (dense backend only).

    Returns the full ``(Nm, Nkz, Nr, Nr)`` pressure Poisson
    operator.  The parity-dependent row selection is handled
    by ``jnp.where`` on the ``m_is_even`` mask.
    """
    Nr = A_base_even.shape[0]
    dtype = A_base_even.dtype
    eye_Nr = jnp.eye(Nr, dtype=dtype)

    m2_over_r2 = m2 * inv_r2  # (Nm, 1, Nr)
    diag_shift = -(m2_over_r2 + kz2)  # (Nm, Nkz, Nr)

    Lk_even = A_base_even[None, None] + diag_shift[..., None] * eye_Nr
    Lk_odd = A_base_odd[None, None] + diag_shift[..., None] * eye_Nr
    Lk = jnp.where(m_is_even[..., None], Lk_even, Lk_odd)

    # Wall BC: Neumann D1[-1,:] for all modes, pin at the mean.
    D1_wall_1d = D1_wall.ravel()
    pin = eye_Nr[-1, :]
    wall_row = jnp.where(mean_mask, pin, D1_wall_1d)
    Lk = Lk.at[..., -1, :].set(wall_row)

    return Lk


# ── Three-family Helmholtz group (+, -, z) ───────────────────


def _hk_groups(fourier_: Fourier) -> list[tuple[Array, Array]]:
    r"""`$(\text{parity}, m_{\mathrm{eff}}^2)$` of the group (+, -, z).

    `$u_\pm$` carry the parity `$(-1)^{m+1}$`, `$u_z$` carries
    `$(-1)^m$`.
    """
    m_is_even = fourier_.m_is_even[0, ..., None]
    parities = (1.0 - m_is_even, 1.0 - m_is_even, m_is_even)
    return list(
        zip(parities, spin_meff2(fourier_.m[0, ..., None]), strict=True)
    )


def _hk_bands(
    dt: float | Array,
    fourier_: Fourier,
    flow_: CylindricalFlow,
) -> Iterator[Array]:
    r"""Assemble the banded `$H_k$` group (+, -, z) at *dt*.

    As :func:`.cartesian._hk_bands` -- single-sourced for the
    setup-checked build, the adaptive ``dt_max`` pre-check and the
    jitted ``set_dt`` rebuild (:func:`.cylindrical._build_dt_leaves`),
    the half-width read back from the factored `$L_k$` -- for the legacy
    group; banded backend only.
    The half-width is ``fd_order`` in **both** flag states:
    ``res.consistent_imm`` swaps in a band-preserving Dirichlet
    recovery operator, so no shipped configuration widens the band.
    """
    p_band = flow_.Lk_op.half_bandwidth
    kz2_s = fourier_.kz2[0, ..., None]
    band_even = _banded_from_dense(flow_.A_base_even, p_band)
    band_odd = _banded_from_dense(flow_.A_base_odd, p_band)
    return (
        _build_Hk_band_gpu(
            band_even,
            band_odd,
            parity,
            meff2,
            flow_.inv_r2,
            kz2_s,
            dt,
            params.step.implicitness,
            derived_params.nu,
            p_band,
        )
        for parity, meff2 in _hk_groups(fourier_)
    )


def _hk_dense_op(
    dt: float | Array,
    fourier_: Fourier,
    flow_: CylindricalFlow,
) -> DenseJAXSolver:
    r"""Factored dense stacked `$H_k$` (+, -, z) at *dt* (dense backend)."""
    kz2_s = fourier_.kz2[0, ..., None]
    return DenseJAXSolver.stacked(
        _build_Hk_dense_gpu(
            flow_.A_base_even,
            flow_.A_base_odd,
            parity,
            meff2,
            flow_.inv_r2,
            kz2_s,
            dt,
            params.step.implicitness,
            derived_params.nu,
        )
        for parity, meff2 in _hk_groups(fourier_)
    )


# ── Matrix-free matvecs ────────────────────────────────


def _abase_matvec(
    u: Array,
    flow_: CylindricalFlow,
    parity_sign: Array,
) -> Array:
    r"""Apply `$A_{\mathrm{base}}^{(\sigma)} u$` matrix-free.

    .. math::
        A_{\mathrm{base}}^{(\sigma)} u
        = \underbrace{(D_{2,\mathrm{pos}} + (1/r)\,
          D_{1,\mathrm{pos}})\,u}_{\text{common part}}
        + (-1)^{m_{\mathrm{eff}}}
          \underbrace{(\widetilde{D}_{2,\mathrm{ghost}}
          + (1/r)\,\widetilde{D}_{1,\mathrm{ghost}})
          \,u}_{\text{ghost correction}}

    The ghost corrections are stored as their nonzero ``(g, c)``
    corner near the pipe centre, where stencils cross `$r = 0$`, so
    the ghost GEMM reads only the first ``c`` radial points and lands
    on the first ``g`` rows (:func:`.cylindrical._parity_y_matvec`).

    Parameters
    ----------
    u:
        Field, shape ``(Nr, Nm, Nkz)``.
    flow_:
        Cylindrical flow data (uses ``A_base_pos``,
        ``A_base_ghost`` -- the combination above, precomputed).
    parity_sign:
        `$(-1)^{m_{\mathrm{eff}}}$`, shape
        ``(1, Nm, 1)``.
    """
    # `$A_{\mathrm{base}}$` is precomputed in the parity-reduced
    # ``pos``/``ghost`` pair, so this is one matvec rather than a
    # `$D_2$` and a `$D_1$` with a field-sized `$1/r$` multiply-add
    # between them (``CylindricalFlow.A_base_pos``).
    return _parity_y_matvec(
        flow_.A_base_pos, flow_.A_base_ghost, u, parity_sign
    )


def _lk_matvec(
    u: Array,
    flow_: CylindricalFlow,
    fourier_: Fourier,
) -> Array:
    r"""Apply `$L_k u$` for the pressure Poisson operator.

    Matrix-free evaluation:
    `$L_k u = A_{\mathrm{base}}^{(\sigma_p)} u
    - (m^2/r^2 + k_z^2) u$`, with Neumann wall row and
    mean-mode pin.

    Parity for pressure: `$(-1)^m$`, so parity_sign =
    ``m_is_even * 2 - 1`` (``+1`` for even, ``-1`` for odd).
    """
    parity_sign = fourier_.m_is_even * 2 - 1

    Abase_u = _abase_matvec(u, flow_, parity_sign)
    inv_r2 = flow_.inv_r2[:, None, None]
    out = Abase_u - (fourier_.m2 * inv_r2 + fourier_.kz2) * u

    # Wall row: Neumann D1[-1,:] for all modes, pin at the mean.
    D1_wall_row = flow_.D1_wall.ravel()
    wall_val = jnp.einsum("j, jmz -> mz", D1_wall_row, u)
    bot = jnp.where(fourier_.mean_mask[0], u[-1], wall_val)
    return out.at[-1].set(bot)


# ── Homogeneous columns and influence matrix ────────────────


def derive_homogeneous_data(
    flow_: CylindricalFlow, fourier_: Fourier, Nm: int, Nkz: int, Nr: int
) -> None:
    r"""Fill the homogeneous responses and the `$1 \times 1$` ``M_inv``.

    The legacy half of
    :meth:`~dnsjax.geometries.wall_bounded.cylindrical.CylindricalFlow._derive_imm_homogeneous_data`
    (the dispatcher, which calls this when ``res.consistent_imm`` is
    off).  A single unit-wall pressure `$L_k p_1 = e_{\mathrm{wall}}$`
    gives, through the pressure gradient and the Helmholtz solves, the
    `$u_\pm$` responses ``v_plus_1``/``v_minus_1`` and the axial
    potential ``q_z_1``; the influence "matrix" is the scalar
    `$M = D_{1,\mathrm{wall}} \cdot (v_+ + v_-)/2$` and ``M_inv`` its
    reciprocal (the pipe has one wall).
    """
    # The mode-outer (Nm, Nkz, Nr) setup layout: each mode-inner
    # ``.solve`` is wrapped by transposes, and the results go to field
    # layout (Nr, Nm, Nkz) at the end (run once; why:
    # ``CartesianFlow._derive_imm_homogeneous_data``).
    e_wall = wall_unit_column(Nm, Nkz, Nr, -1)
    p1_s = flow_.Lk_op.solve(e_wall.transpose(2, 0, 1)).transpose(1, 2, 0)

    # `$D_1 p_1$` with the pressure's parity.  The ghost matrix holds
    # only its nonzero (g, c) corner: it reads the first c radial
    # entries and lands in the first g.
    parity_sign_p_s = fourier_.m_is_even[0, ..., None] * 2 - 1
    g, gc = flow_.D1_ghost.shape
    ghost_p1 = jnp.einsum("ij, mzj -> mzi", flow_.D1_ghost, p1_s[..., :gc])
    D1_p1 = jnp.einsum("ij, mzj -> mzi", flow_.D1_pos.dense, p1_s)
    D1_p1 = D1_p1.at[..., :g].add(parity_sign_p_s * ghost_p1)

    vp1_s, vm1_s, qz1_s = wall_pressure_response(
        p1_s, D1_p1, flow_, fourier_, _WALLS
    )
    flow_.M_inv = influence_reciprocal(
        flow_.D1_wall.ravel(), (vp1_s + vm1_s) / 2, fourier_.mean_mask[0]
    )

    # Transpose to field layout (Nr, Nm, Nkz).
    flow_.v_plus_1 = vp1_s.transpose(2, 0, 1)
    flow_.v_minus_1 = vm1_s.transpose(2, 0, 1)
    flow_.q_z_1 = qz1_s.transpose(2, 0, 1)

    # Static aux-data (not traced leaves) here: the default
    # scheme's columns.
    flow_.ur_1 = None
    flow_.phi_1_diff = None
    flow_.phi_1_sum = None


# ── The step ─────────────────────────────────────────


def _imm_iteration_vp(
    velocity_n: Array,
    velocity_j: Array,
    nonlin_n: Array,
    nonlin_j: Array,
    fourier_: Fourier,
    flow_: CylindricalFlow,
) -> tuple[Array, Array, dict[str, Array]]:
    r"""Primitive `$(u_\pm, p)$` influence-matrix pass (legacy).

    The pipe's single wall at `$r = 1$` gives a `$1 \times 1$`
    influence matrix (scalar `$\alpha$` per mode).

    Six stages (plus mean-mode projections):

    1. **Poisson RHS**: the divergence of the momentum equation in
       `$(u_z, u_+, u_-)$` components
       (:func:`._curvilinear_primitive_imm.spin_divergence`).

    2. **Particular pressure**: `$L_k p_P = \hat{f}_P$` with
       zero Neumann wall row.
    3. **Helmholtz solves**: three separate solves with
       `$H_{k,+}$`, `$H_{k,-}$`, `$H_{k,z}$` against `$\nabla p_P$`
       (:func:`._curvilinear_primitive_imm.helmholtz_stage`).

    4. **Wall divergence residual**:
       `$d_{\mathrm{wall}} = D_{1,\mathrm{wall}}
       \cdot (u_{+,arb} + u_{-,arb})/2$`
    5. **Influence matrix**: `$\alpha = -M^{-1} d_{\mathrm{wall}}$`
    6. **Correction**:
       `$u_+ = u_{+,arb} + \alpha\,v_{+,1}$`,
       `$u_- = u_{-,arb} + \alpha\,v_{-,1}$`,
       `$u_z = u_{z,arb} - ik_z\,\alpha\,q_{z,1}$`.
    7. **Zero mean-mode** `$u_r$`, the `$u_\theta$` part preserved
       (:func:`._curvilinear_primitive_imm.remove_mean_radial`).
    8. *(optional)* If ``constant_bulk_velocity``, zero the
       mean-mode perturbation bulk `$u_z$`.
    """
    c = params.step.implicitness
    nu = derived_params.nu

    uz_n, up_n, um_n = velocity_n[0], velocity_n[1], velocity_n[2]
    NLp_n, NLm_n = nonlin_n[1], nonlin_n[2]
    NLp_j, NLm_j = nonlin_j[1], nonlin_j[2]

    inv_r = flow_.inv_r[:, None, None]

    # Parity signs for each component type.
    parity_sign_p = fourier_.m_is_even * 2 - 1  # (-1)^m
    parity_sign_v = -parity_sign_p  # (-1)^{m+1}

    # Batch all D1 y-derivatives with (-1)^{m+1} parity into one
    # parity-reduced matvec, stacked y-leading (N_r, 6, ...) so it runs
    # along the leading wall-normal axis transpose-free; the component
    # axis is 1.
    all_vparity = jnp.stack([up_n, um_n, NLp_j, NLp_n, NLm_j, NLm_n], axis=1)
    dy_all = _parity_y_matvec(
        flow_.D1_pos,
        flow_.D1_ghost,
        all_vparity,
        parity_sign_v,
        component_axis=1,
    )

    # Divergence of the velocity at time n and of the nonlinear terms at
    # times j and n.
    div_n = spin_divergence(
        dy_all[:, 0], dy_all[:, 1], velocity_n, fourier_, inv_r
    )
    div_NLj = spin_divergence(
        dy_all[:, 2], dy_all[:, 4], nonlin_j, fourier_, inv_r
    )
    div_NLn = spin_divergence(
        dy_all[:, 3], dy_all[:, 5], nonlin_n, fourier_, inv_r
    )

    Lk_d = _lk_matvec(div_n, flow_, fourier_)

    f_hat = (
        div_n / flow_.dt
        + c * div_NLj
        + (1 - c) * div_NLn
        + (1 - c) * nu * Lk_d
    )

    # Stage 2: particular pressure.
    pP = flow_.Lk_op.solve(zero_walls(f_hat, _WALLS))

    # Stage 3: the Helmholtz solves.  The pressure needs a bare `$D_1$`
    # (for its gradient); the three velocity components need only
    # `$A_{\mathrm{base}} = D_2 + (1/r) D_1$`, which is precomputed in
    # the parity-reduced ``pos``/``ghost`` pair.  So they do not share
    # one `$D_1$` batch: applying `$A_{\mathrm{base}}$` to the velocity
    # stack directly drops the separate `$D_2$` matvec and the
    # field-sized `$1/r$` multiply-add, taking the stage from a 4-wide
    # `$D_1$` plus a 3-wide `$D_2$` to a 3-wide `$A_{\mathrm{base}}$`
    # plus a 1-wide `$D_1$`.
    vel_n_stack = jnp.stack([up_n, um_n, uz_n], axis=1)  # (N_r, 3, ...)
    Abase_stack = _parity_y_matvec(
        flow_.A_base_pos,
        flow_.A_base_ghost,
        vel_n_stack,
        jnp.stack([parity_sign_v, parity_sign_v, parity_sign_p], axis=1),
        component_axis=1,
    )
    D1_pP = _parity_y_matvec(flow_.D1_pos, flow_.D1_ghost, pP, parity_sign_p)
    up_arb, um_arb, uz_arb = helmholtz_stage(
        vel_n_stack,
        Abase_stack,
        pP,
        D1_pP,
        nonlin_n,
        nonlin_j,
        flow_,
        fourier_,
        _WALLS,
    )

    # Stage 4: wall divergence residual.
    D1_wall_row = flow_.D1_wall.ravel()
    ur_arb = (up_arb + um_arb) / 2
    d_wall = jnp.einsum("j, jmz -> mz", D1_wall_row, ur_arb)

    # Mean mode: pressure is a gauge; zero the residual.
    d_wall = jnp.where(fourier_.mean_mask[0], 0.0, d_wall)

    # Stage 5: influence matrix correction (scalar per mode).
    alpha = (-flow_.M_inv * d_wall)[None]  # (1, Nm, Nkz)
    # Stage 6: corrected velocity.
    up_new = up_arb + alpha * flow_.v_plus_1
    um_new = um_arb + alpha * flow_.v_minus_1
    qz_corr = alpha * flow_.q_z_1

    # Stage 7: zero mean-mode u_r, preserving u_theta.
    up_new, um_new = remove_mean_radial(up_new, um_new, fourier_.mean_mask)

    # Constant-bulk-velocity enforcement, shared with the default scheme
    # (:func:`.cylindrical._apply_bulk_correction`, which says why
    # source and target differ): at the mean mode alpha = 0 and
    # ikz = 0, so ``uz_arb`` already equals the uncorrected ``uz_new``.
    uz_new, aux = _apply_bulk_correction(
        uz_arb - 1j * fourier_.kz * qz_corr,
        uz_arb,
        fourier_.mean_mask,
        flow_,
    )

    velocity_new = jnp.array([uz_new, up_new, um_new])
    correction = velocity_new - velocity_j

    return velocity_new, correction, aux
