r"""Legacy primitive `$(u_\pm, p)$` influence-matrix path, annular.

``res.consistent_imm`` is **on by default**; the annular implicit step
is then the `$u_r$`-`$\omega_r$` reformulation in :mod:`.annular`
(:func:`~dnsjax.geometries.wall_bounded.annular._imm_iteration_vw`),
which never forms a pressure.  Setting the flag to ``False`` selects the
**legacy** scheme kept here: the primitive Kleiser-Schumann
influence-matrix method, which solves `$(u_z, u_+, u_-)$` against a
pressure Poisson solve and enforces continuity only at the two walls.
It is retained for reference and for reproducing older trajectories; a
state it steps carries a truncation-level discrete divergence, amplified
at the walls (converging under refinement).  The full comparison and
the measured ledger: the :mod:`dnsjax.parameters` Design notes
("Consistent influence matrix") and the shared scheme record on
:func:`~dnsjax.geometries.wall_bounded.cartesian._imm_iteration`.

Everything here is reachable **only** when the flag is off, so
``annular.py`` imports this module lazily inside its flag-off branches
and the default path never imports it.  The dependency runs the other
way at module scope -- this module imports the shared `$H_k$` builders
and types from ``annular.py`` -- which is why the import must be
deferred there.

Contents: the Neumann-BC pressure Poisson operator in both storage
backends (:func:`_build_Lk_band_gpu`, :func:`_build_Lk_dense_gpu`), the
three-family `$H_k$` group `$(+, -, z)$` this scheme needs
(:func:`_hk_bands`, :func:`_hk_dense_op` -- the default path builds the
two-family spin pair instead), the matrix-free applies
(:func:`_abase_matvec`, :func:`_lk_matvec`), the homogeneous-column /
influence-matrix derivation (:func:`derive_homogeneous_data`), and the
step itself (:func:`_imm_iteration_vp`).  The terms it has in common
with the pipe's legacy pass: :mod:`._curvilinear_primitive_imm`.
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
from ._base import apply_y_matrix, influence_inverse, wall_unit_column
from ._curvilinear_primitive_imm import (
    helmholtz_stage,
    remove_mean_radial,
    spin_divergence,
    spin_meff2,
    wall_pressure_response,
    zero_walls,
)
from .annular import (
    AnnularFlow,
    Fourier,
    _apply_bulk_correction,
    _build_Hk_band_gpu,
    _build_Hk_dense_gpu,
)

#: The two Dirichlet wall rows.
_WALLS = (0, -1)

# ── Pressure Poisson operator (Neumann BCs) ─────────────────


def _build_Lk_band_gpu(
    D1: Array,
    A_base: Array,
    m2: Array,
    inv_r2: Array,
    kz2: Array,
    mean_mask: Array,
    p: int,
) -> Array:
    r"""Build `$L_k$` in banded storage for the banded backend.

    Same operator as :func:`_build_Lk_dense_gpu`
    (`$L_k = A_{\mathrm{base}} - (m^2/r^2 + k_z^2) I$`), assembled
    directly in banded layout ``(Nm, Nkz, Nr, 2p+1)`` from the base
    band ``_banded_from_dense(A_base, p)``, with no ``(Nr, Nr)`` per
    mode.  The two-wall row-setting mirrors the Cartesian builder:
    Neumann `$D_1$` rows at the inner (row 0) and outer (row Nr-1)
    walls, with a mean-mode identity pin at the outer wall.  No parity
    selection (single `$A_{\mathrm{base}}$`).
    """
    Nr = A_base.shape[0]
    band_base = _banded_from_dense(A_base, p)  # (Nr, 2p+1)
    diag = -(m2 * inv_r2 + kz2)  # (Nm, Nkz, Nr)
    inner = _banded_wall_row(D1[0], 0, p)  # Neumann, inner wall
    neumann_outer = _banded_wall_row(D1[-1], Nr - 1, p)  # Neumann, outer
    outer = jnp.where(
        mean_mask, _banded_diag_column(p, band_base.dtype), neumann_outer
    )  # (Nm, Nkz, 2p+1)
    return _assemble_banded_operator(
        band_base, 1.0, diag, [(0, inner), (Nr - 1, outer)]
    )


def _build_Lk_dense_gpu(
    D1: Array,
    A_base: Array,
    m2: Array,
    inv_r2: Array,
    kz2: Array,
    mean_mask: Array,
) -> Array:
    r"""Build dense `$L_k$` on the device (dense backend only)."""
    Nr = A_base.shape[0]
    dtype = A_base.dtype
    eye_Nr = jnp.eye(Nr, dtype=dtype)

    diag_shift = -(m2 * inv_r2 + kz2)  # (Nm, Nkz, Nr)
    Lk = A_base[None, None] + diag_shift[..., None] * eye_Nr

    Lk = Lk.at[..., 0, :].set(D1[0, :])  # Neumann inner
    pin = eye_Nr[-1, :]
    rowN = jnp.where(mean_mask, pin, D1[-1, :])  # Neumann outer / pin mean
    Lk = Lk.at[..., -1, :].set(rowN)
    return Lk


# ── Three-family Helmholtz group (+, -, z) ───────────────────


def _hk_bands(
    dt: float | Array,
    fourier_: Fourier,
    flow_: AnnularFlow,
) -> Iterator[Array]:
    r"""Assemble the banded `$H_k$` group (+, -, z) at *dt*.

    As :func:`.cartesian._hk_bands` -- single-sourced for the
    setup-checked build, the adaptive ``dt_max`` pre-check and the
    jitted ``set_dt`` rebuild (:func:`.annular._build_dt_leaves`), the
    half-width read back from the factored `$L_k$` -- for the legacy
    group; banded backend only.
    """
    kz2_s = fourier_.kz2[0, ..., None]
    # The (solvent) viscosity ``derived_params.nu``: 1/re unless the
    # flow's spec derives another (``FlowSpec.viscosity``).
    return (
        _build_Hk_band_gpu(
            flow_.A_base.dense,
            meff2,
            flow_.inv_r2,
            kz2_s,
            dt,
            params.step.implicitness,
            derived_params.nu,
            flow_.Lk_op.half_bandwidth,
        )
        for meff2 in spin_meff2(fourier_.m[0, ..., None])
    )


def _hk_dense_op(
    dt: float | Array,
    fourier_: Fourier,
    flow_: AnnularFlow,
) -> DenseJAXSolver:
    r"""Factored dense stacked `$H_k$` (+, -, z) at *dt* (dense backend)."""
    kz2_s = fourier_.kz2[0, ..., None]
    return DenseJAXSolver.stacked(
        _build_Hk_dense_gpu(
            flow_.A_base.dense,
            meff2,
            flow_.inv_r2,
            kz2_s,
            dt,
            params.step.implicitness,
            derived_params.nu,
        )
        for meff2 in spin_meff2(fourier_.m[0, ..., None])
    )


# ── Matrix-free matvecs ────────────────────────────────


def _abase_matvec(u: Array, flow_: AnnularFlow) -> Array:
    r"""Apply `$A_{\mathrm{base}} u = (D_2 + (1/r) D_1)\,u$`.

    One GEMM against the precomputed operator (``AnnularFlow.A_base``,
    which the implicit bands are already built from), not a `$D_2$` and
    a `$D_1$` with a field-sized `$1/r$` multiply-add between them.
    """
    return apply_y_matrix(flow_.A_base, u)


def _lk_matvec(
    u: Array,
    flow_: AnnularFlow,
    fourier_: Fourier,
) -> Array:
    r"""Apply `$L_k u = A_{\mathrm{base}} u - (m^2/r^2 + k_z^2) u$`.

    Neumann wall rows at both walls; the outer-wall row pins
    `$p_{N_r-1}$` at the mean mode (the only `$k^2 = 0$` system).
    """
    Abase_u = _abase_matvec(u, flow_)
    inv_r2 = flow_.inv_r2[:, None, None]
    out = Abase_u - (fourier_.m2 * inv_r2 + fourier_.kz2) * u

    inner = jnp.einsum("j, jmz -> mz", flow_.D1_bnd[0], u)
    outer_neumann = jnp.einsum("j, jmz -> mz", flow_.D1_bnd[1], u)
    outer = jnp.where(fourier_.mean_mask[0], u[-1], outer_neumann)
    return out.at[0].set(inner).at[-1].set(outer)


# ── Homogeneous columns and influence matrix ────────────────


def derive_homogeneous_data(
    flow_: AnnularFlow, fourier_: Fourier, Nm: int, Nkz: int, Nr: int
) -> None:
    r"""Fill the homogeneous responses and the `$2 \times 2$` ``M_inv``.

    The legacy half of
    :meth:`~dnsjax.geometries.wall_bounded.annular.AnnularFlow._derive_imm_homogeneous_data`
    (the dispatcher, which calls this when ``res.consistent_imm`` is
    off).

    Two unit-wall pressures (`$L_k p_i = e_i$`, `$e_1$` at the inner
    wall, `$e_2$` at the outer) give, via the pressure gradient and
    the Helmholtz solves, the `$u_\pm$` responses ``v_plus_i``,
    ``v_minus_i`` and the axial potentials ``q_z_i``.  The `$u_r$`
    part is zeroed at the mean mode (continuity forces `$u_r \equiv
    0$` there).  The influence matrix
    `$M_{ji} = D_{1,\mathrm{wall}_j} \cdot (v_{+,i} + v_{-,i})/2$`
    is `$2 \times 2$`; ``M_inv`` is its inverse, set to zero at the
    mean mode (where `$d_{\mathrm{wall}} = 0$`, so the correction
    vanishes regardless).
    """
    # The mode-outer (Nm, Nkz, Nr) setup layout: each mode-inner
    # ``.solve`` is wrapped by transposes, and the results go to field
    # layout (Nr, Nm, Nkz) at the end (run once; why:
    # ``CartesianFlow._derive_imm_homogeneous_data``).
    p1_s, p2_s = (
        flow_.Lk_op.solve(
            wall_unit_column(Nm, Nkz, Nr, row).transpose(2, 0, 1)
        ).transpose(1, 2, 0)
        for row in _WALLS
    )
    (vp1, vm1, qz1), (vp2, vm2, qz2) = (
        wall_pressure_response(
            p_s,
            jnp.einsum("ij, mzj -> mzi", flow_.D1.dense, p_s),
            flow_,
            fourier_,
            _WALLS,
        )
        for p_s in (p1_s, p2_s)
    )

    # M_{jb} = D1_wall_j . u_r of response b, zero at the mean mode
    # (where d_wall = 0 too).
    flow_.M_inv = influence_inverse(
        flow_.D1_bnd,
        ((vp1 + vm1) / 2, (vp2 + vm2) / 2),
        fourier_.mean_mask[0],
    )

    # Transpose to field layout (Nr, Nm, Nkz).
    flow_.v_plus_1 = vp1.transpose(2, 0, 1)
    flow_.v_minus_1 = vm1.transpose(2, 0, 1)
    flow_.q_z_1 = qz1.transpose(2, 0, 1)
    flow_.v_plus_2 = vp2.transpose(2, 0, 1)
    flow_.v_minus_2 = vm2.transpose(2, 0, 1)
    flow_.q_z_2 = qz2.transpose(2, 0, 1)

    # Static aux-data (not traced leaves) here: the default
    # scheme's columns.
    flow_.ur_1 = flow_.ur_2 = None


# ── The step ─────────────────────────────────────────


def _imm_iteration_vp(
    velocity_n: Array,
    velocity_j: Array,
    nonlin_n: Array,
    nonlin_j: Array,
    fourier_: Fourier,
    flow_: AnnularFlow,
) -> tuple[Array, Array, dict[str, Array]]:
    r"""Primitive `$(u_\pm, p)$` influence-matrix pass (legacy).

    Combines the cylindrical `$u_\pm$` divergence / pressure-gradient
    structure with the Cartesian two-wall `$2 \times 2$` influence
    matrix.  Stages (plus mean-mode projections):

    1. **Poisson RHS** from the divergence in spin components
       (:func:`._curvilinear_primitive_imm.spin_divergence`).
    2. **Particular pressure** `$L_k p_P = \hat f_P$` (both Neumann wall
       rows zeroed).
    3. **Helmholtz solves** for `$u_{+,-,z}$` against `$\nabla p_P$`
       (:func:`._curvilinear_primitive_imm.helmholtz_stage`; both
       Dirichlet wall rows zeroed, mean-mode `$u_r$` removed).
    4. **Wall divergence residual** (2-vector) `$d_{\mathrm{wall}} =
       D_{1,\mathrm{bnd}} \cdot (u_{+,arb} + u_{-,arb})/2$`.
    5. **Influence matrix** `$\boldsymbol\alpha = -M^{-1}
       d_{\mathrm{wall}}$`.
    6. **Correction** `$u_\pm = u_{\pm,arb} + \alpha_1 v_{\pm,1}
       + \alpha_2 v_{\pm,2}$`, `$u_z = u_{z,arb} - ik_z(\alpha_1 q_{z,1}
       + \alpha_2 q_{z,2})$`.
    7. **Zero mean-mode** `$u_r$` (preserve `$u_\theta$`).
    8. *(optional)* If ``block_mean_spanwise_velocity``, zero the
       mean-mode perturbation bulk axial velocity `$u_z$`.
    """
    c = params.step.implicitness
    nu = derived_params.nu  # solvent viscosity (update_parameters)

    uz_n, up_n, um_n = velocity_n[0], velocity_n[1], velocity_n[2]
    NLp_n, NLm_n = nonlin_n[1], nonlin_n[2]
    NLp_j, NLm_j = nonlin_j[1], nonlin_j[2]

    inv_r = flow_.inv_r[:, None, None]
    mean_mask = fourier_.mean_mask

    # Batch the D1 derivatives for the divergence and the explicit
    # Hk^- matvec (u_z included) into a single GEMM, stacked y-leading
    # (N_r, 7, ...) so it contracts the leading wall-normal axis
    # transpose-free (component axis 1); only the newly solved pP needs
    # a second D1 after the Poisson solve below.
    all_v = jnp.stack([up_n, um_n, uz_n, NLp_j, NLp_n, NLm_j, NLm_n], axis=1)
    dy_all = apply_y_matrix(flow_.D1, all_v, component_axis=1)

    div_n = spin_divergence(
        dy_all[:, 0], dy_all[:, 1], velocity_n, fourier_, inv_r
    )
    div_NLj = spin_divergence(
        dy_all[:, 3], dy_all[:, 5], nonlin_j, fourier_, inv_r
    )
    div_NLn = spin_divergence(
        dy_all[:, 4], dy_all[:, 6], nonlin_n, fourier_, inv_r
    )

    Lk_d = _lk_matvec(div_n, flow_, fourier_)
    f_hat = (
        div_n / flow_.dt
        + c * div_NLj
        + (1 - c) * div_NLn
        + (1 - c) * nu * Lk_d
    )

    # Stage 2: particular pressure (both Neumann wall rows zeroed).
    pP = flow_.Lk_op.solve(zero_walls(f_hat, _WALLS))

    # Stage 3: the Helmholtz solves.  `$A_{\mathrm{base}} u$` is kept as
    # `$D_2 + (1/r) D_1$` rather than the fused ``flow_.A_base`` the
    # other three sites use: here `$D_1$` of `$u_\pm$` is **shared** with
    # the divergence above, so fusing would add a 3-wide
    # `$A_{\mathrm{base}}$` GEMM to save a 3-wide `$D_2$` one and shrink
    # the shared batch by one -- 10 field-GEMMs to 9, against halving it
    # where `$D_1$` has no other consumer.
    vel_n_stack = jnp.stack([up_n, um_n, uz_n], axis=1)  # (N_r, 3, ...)
    D2_all = apply_y_matrix(flow_.D2, vel_n_stack, component_axis=1)
    up_arb, um_arb, uz_arb = helmholtz_stage(
        vel_n_stack,
        D2_all + inv_r[..., None] * dy_all[:, :3],
        pP,
        apply_y_matrix(flow_.D1, pP),
        nonlin_n,
        nonlin_j,
        flow_,
        fourier_,
        _WALLS,
    )

    # Stage 4: wall divergence residual (inner, outer).
    ur_arb = (up_arb + um_arb) / 2
    d_wall = jnp.einsum("bj, jmz -> mzb", flow_.D1_bnd, ur_arb)  # (Nm, Nkz, 2)
    d_wall = jnp.where(mean_mask[0][..., None], 0.0, d_wall)

    # Stage 5: influence-matrix algebra (2x2).
    alpha = -jnp.einsum("mzab, mzb -> mza", flow_.M_inv, d_wall)
    alpha1 = alpha[..., 0][None]  # (1, Nm, Nkz)
    alpha2 = alpha[..., 1][None]

    # Stage 6: corrected velocity.
    up_new = up_arb + alpha1 * flow_.v_plus_1 + alpha2 * flow_.v_plus_2
    um_new = um_arb + alpha1 * flow_.v_minus_1 + alpha2 * flow_.v_minus_2
    q_corr = alpha1 * flow_.q_z_1 + alpha2 * flow_.q_z_2

    # Stage 7: zero mean-mode u_r, preserving u_theta.
    up_new, um_new = remove_mean_radial(up_new, um_new, mean_mask)

    # Axial bulk blocking, shared with the default scheme
    # (:func:`.annular._apply_bulk_correction` and its uz_src / uz_new
    # split): at the mean mode alpha = 0 and ikz = 0, so ``uz_arb``
    # already equals the uncorrected uz.
    uz_new, aux = _apply_bulk_correction(
        uz_arb - 1j * fourier_.kz * q_corr, uz_arb, mean_mask, flow_
    )

    velocity_new = jnp.array([uz_new, up_new, um_new])
    correction = velocity_new - velocity_j

    return velocity_new, correction, aux
