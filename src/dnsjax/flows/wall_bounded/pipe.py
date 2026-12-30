r"""Pipe flow: pressure-driven flow through a circular pipe.

``PipeFlow`` adds the base flow to
:class:`~dnsjax.geometries.wall_bounded.cylindrical.CylindricalFlow`,
which holds the geometry (the radial grid, half-CGL under the default
``iterative-cn`` scheme and rigged-CGL under ``cnab2``; parity-reduced
FD matrices; influence-matrix operators and iteration; solvers).  The
module exports the flow-module surface of
:class:`~dnsjax.flow_spec.FlowSpec`, with the optional ``get_driving``,
the transient-growth hook ``frozen_profile_flow``, the basis pair
``to_solver_basis`` / ``from_solver_basis`` and ``CARRIED_FIELDS``
(the snapshot ``carry/`` member).

Base flow
---------
The Hagen-Poiseuille profile `$\mathbf{U} = (1 - r^2, 0, 0)$` in
`$(u_z, u_r, u_\theta)$` on `$r \in (0, 1]$`:

- `$dU_z/dr = -2r$`
- `$\nabla \times \mathbf{U} = (0,\; 0,\; 2r)$`
  (only `$\omega_\theta = -dU_z/dr = 2r$`)
- `$\mathbf{U} \times \nabla \times \mathbf{U}
  = (0,\; -2r(1 - r^2),\; 0)$`

Moving frame
------------
``phys.u_grid`` defaults to the laminar bulk velocity
`$U_{b,\mathrm{lam}} = 1/2$`, so a run evolves in the frame translating
axially at that speed (the frame term and the frame-relative CFL:
:func:`~dnsjax.geometries.wall_bounded._base.pad_base_flow`).
``--phys.u_grid 0`` selects the laboratory frame.
"""

from dataclasses import dataclass

from jax import Array, jit
from jax import numpy as jnp

from ...geometries.wall_bounded._base import from_pm_basis, to_pm_basis
from ...geometries.wall_bounded.cylindrical import (
    CARRIED_FIELDS,  # noqa: F401 — re-exported (snapshot carry/ member)
    CylindricalFlow,
    Fourier,
    build_cylindrical_stepper,
    extract_mean_mode,
    fourier,
    from_solver_basis,  # noqa: F401 — re-exported (basis boundary)
    get_norm2_cyl,
    get_pert_enstrophy_cyl,
    integrate_scalar,
    mean_driving,
    mean_mode_energy,
    pad_base_flow,
    streamwise_profile,
    with_carried,
)
from ...geometries.wall_bounded.cylindrical import (
    frozen_profile_flow as _frozen_flow_copy,
)
from ...ic.localized_rolls import generate_cylindrical_rolls
from ...ic.random_field import generate_cylindrical
from ...parameters import derived_params, params
from ...sharding import register_dataclass_pytree, sharding


@register_dataclass_pytree
@dataclass
class PipeFlow(CylindricalFlow):
    r"""Precomputed data for pipe flow.

    Laminar constants for `$U_z = 1 - r^2$` on `$(0, 1]$`:

    - `$I_{\mathrm{lam}} = D_{\mathrm{lam}} = 2/Re$`
    - `$E_{\mathrm{lam}} = 1/6$`
    - `$U_{b,\mathrm{lam}} = 1/2$`
    """

    I_lam: float = 0.0
    D_lam: float = 0.0
    E_lam: float = 1.0 / 6.0
    U_bulk_lam: float = 0.5

    def __post_init__(self) -> None:
        r"""Add the pipe base flow to the geometry's setup.

        :meth:`CylindricalFlow.__post_init__` builds the radial grid,
        the parity-reduced FD matrices and the factorized per-mode
        operators; this method adds the base flow `$U_z = 1 - r^2$` and
        its curl.
        """
        super().__post_init__()
        self.I_lam = 2.0 / params.phys.re
        self.D_lam = self.I_lam

        rs = self.rs  # (Nr,) on (0, 1]

        # Base flow: U = (1 - r^2, 0, 0) in (uz, ur, utheta).
        Uz = 1.0 - rs**2
        self.base_flow = (
            jnp.zeros(
                (3, params.res.ny),
                dtype=sharding.float_type,
                out_sharding=sharding.no_shard,
            )
            .at[0]
            .set(Uz)[:, :, None, None]
        )

        # curl(U) = (0, 0, 2r): omega_theta = -dUz/dr = 2r.
        omega_theta = 2.0 * rs
        self.curl_base_flow = (
            jnp.zeros(
                (3, params.res.ny),
                dtype=sharding.float_type,
                out_sharding=sharding.no_shard,
            )
            .at[2]
            .set(omega_theta)[:, :, None, None]
        )
        pad_base_flow(self)


flow: PipeFlow = PipeFlow()


@jit
def _to_solver_basis_jit(
    state: Array, fourier_: Fourier, flow_: PipeFlow
) -> Array:
    return with_carried(to_pm_basis(state), fourier_, flow_)


def to_solver_basis(state: Array) -> Array:
    r"""Physical `$(u_z, u_r, u_\theta)$` -> the solver state.

    The `$u_\pm$` rotation, followed -- under the default
    ``res.consistent_imm`` -- by the two spin-quad differences the pass
    carries, derived from this velocity
    (:func:`~dnsjax.geometries.wall_bounded._cylindrical_stepping.with_carried`).
    ``from_solver_basis`` drops them again.
    """
    return _to_solver_basis_jit(state, fourier, flow)


(
    init_state,
    predict_and_fully_correct,
    predict_and_fully_correct_measured,
    step_cnab2,
    step_cnab2_measured,
    set_dt,
    reset_ab2_kappa,
) = build_cylindrical_stepper(flow)


def frozen_profile_flow(uz: Array) -> PipeFlow:
    r"""Flow linearized around an arbitrary axial profile.

    Transient-growth hook (:mod:`dnsjax.analysis.transient_growth`):
    given the *total* axial profile `$U_z(r)$` on the code grid
    (``flow.rs``, shape ``(Nr,)``) in the `$(u_z, u_r, u_\theta)$`
    basis, build `$\mathbf{U} = (U_z, 0, 0)$` and
    `$\nabla\times\mathbf{U} = (0, 0, -dU_z/dr)$`.  The radial
    derivative uses the even-parity FD `$D_1$` (mean mode `$m = 0$`,
    parity `$(-1)^m = +1$`: the common `$D_{1,\mathrm{pos}}$` plus the
    near-axis ghost correction, exactly as ``_curl_fn`` differentiates
    `$u_z$`), so no `$r = 0$` grid point is needed.  Returns a flow copy
    carrying that base flow (all operators shared; see
    :func:`~dnsjax.geometries.wall_bounded._base.frozen_profile_flow`).
    """
    g, gc = flow.D1_ghost.shape
    duz = (flow.D1_pos.dense @ uz).at[:g].add(flow.D1_ghost @ uz[:gc])
    base = (
        jnp.zeros(
            (3, params.res.ny),
            dtype=sharding.float_type,
            out_sharding=sharding.no_shard,
        )
        .at[0]
        .set(uz)[:, :, None, None]
    )
    curl = (
        jnp.zeros(
            (3, params.res.ny),
            dtype=sharding.float_type,
            out_sharding=sharding.no_shard,
        )
        .at[2]
        .set(-duz)[:, :, None, None]
    )
    return _frozen_flow_copy(flow, base, curl)


# ── Diagnostic statistics ────────────────────────────────────────


def _perturbation_energy(
    state: Array, fourier_: Fourier, flow_: PipeFlow
) -> Array:
    r"""Perturbation kinetic energy `$E' = \|\mathbf{u}'\|^2 / 2$`.

    The single definition, shared by :func:`get_stats` (which reports
    it as ``E'``) and the laminarization read
    :func:`get_perturbation_energy`.
    """
    return get_norm2_cyl(state, fourier_.k_metric, flow_.y_weights) / 2


@jit
def _get_stats_jit(
    state: Array, fourier_: Fourier, flow_: PipeFlow
) -> dict[str, Array]:
    r"""Compute diagnostic statistics.

    *state* is the **physical** `$(u_z, u_r, u_\theta)$` view:
    diagnostics sit outside the solver, which works in the decoupled
    `$(u_z, u_+, u_-)$` basis (the ``cylindrical.py`` module docstring).

    - `$E'$`: perturbation kinetic energy (cylindrical norm
      with radial Jacobian `$r$`).
    - `$E'_{z,00}$`, `$E'_{\theta,00}$`: the parts of `$E'$` in the
      axial and the azimuthal component of the `$m = k_z = 0$` mode;
      `$E'$` less both is the energy of the fluctuations about the
      mean over `$\theta$` and `$z$` (:func:`mean_mode_energy`).
    - `$I$`: energy input rate.
    - `$D$`: energy dissipation rate.  For
      `$-\nabla^2 U = 4$` (constant), the cross-enstrophy
      reduces to `$4\,U'_{b,z}$`.
    - `$E$`: total kinetic energy.
    - `$\tau'_z$`, `$\tau'_\theta$`: perturbation wall
      shear stress `$(\partial_r u'_{z,\theta}) / Re$`
      at the pipe wall (`$r = 1$`).
    - `$U'_{b,z}$`, `$U'_{b,\theta}$`: perturbation bulk
      velocity in the axial and azimuthal directions.

    All total-field quantities are computed algebraically from
    perturbation norms and laminar constants, without constructing
    `$\mathbf{u}' + \mathbf{U}$`.
    """
    Re = params.phys.re
    perturbation_energy = _perturbation_energy(state, fourier_, flow_)

    # ── Mean velocity profiles ───────────────────────────────
    mean_state = extract_mean_mode(state)  # (3, Nr)
    mean_uz = mean_state[0].real  # (Nr,)
    mean_utheta = mean_state[2].real  # (Nr,)

    # ── Wall shear & bulk velocity ──────────────────────────
    D1_wall_row = flow_.D1_wall.ravel()
    tau_z = jnp.dot(D1_wall_row, mean_uz)
    tau_theta = jnp.dot(D1_wall_row, mean_utheta)
    # mean u_z is even in r (m=0, parity (-1)^m), mean u_theta is odd
    # (parity (-1)^{m+1}): integrate each with its parity's weights.
    U_bulk_z = (
        integrate_scalar(mean_uz, flow_.y_weights) / derived_params.volume_fac
    )
    U_bulk_theta = (
        integrate_scalar(mean_utheta, flow_.y_weights_odd)
        / derived_params.volume_fac
    )

    # ── Energy input rate I ─────────────────────────────────
    # CPG: I = I_lam + (4/Re) * Ub'_z
    # CBV: I = I_lam - U_bulk_lam * dPdz'
    dpdz_pert = 2 * tau_z / Re
    I_cpg = flow_.I_lam + 4 * U_bulk_z / Re
    I_cbv = flow_.I_lam - flow_.U_bulk_lam * dpdz_pert
    is_cbv = params.phys.driving == "constant_bulk_velocity"
    energy_input = jnp.where(is_cbv, I_cbv, I_cpg)

    # ── Dissipation D ───────────────────────────────────────
    # D = D_lam + 8 * Ub'_z / Re + Omega'/Re
    pert_enstrophy = get_pert_enstrophy_cyl(
        state,
        flow_.D1_pos,
        flow_.D1_ghost,
        fourier_.m_is_even,
        flow_.inv_r,
        fourier_.m,
        fourier_.kz2,
        fourier_.k_metric,
        flow_.y_weights,
    )
    dissipation = flow_.D_lam + 8 * U_bulk_z / Re + pert_enstrophy / Re

    # ── Total energy E ──────────────────────────────────────
    # E = E_lam + <U . u'> + E'
    # Only U_z contributes (base flow has no radial/azimuthal).
    base_uz = flow_.base_flow[0, :, 0, 0]  # (Nr,)
    cross = (
        integrate_scalar(base_uz * mean_uz, flow_.y_weights)
        / derived_params.volume_fac
    )
    total_energy = flow_.E_lam + cross + perturbation_energy

    return {
        "E'": perturbation_energy,
        "E'_z,00": mean_mode_energy(mean_uz, flow_.y_weights),
        "E'_th,00": mean_mode_energy(mean_utheta, flow_.y_weights),
        "I": energy_input,
        "D": dissipation,
        "E": total_energy,
        "tau'_z": tau_z / Re,
        "tau'_th": tau_theta / Re,
        "Ub'_z": U_bulk_z,
        "Ub'_th": U_bulk_theta,
    }


def get_stats(state: Array) -> dict[str, Array]:
    """The ``stats.dat`` columns of the physical-basis *state*."""
    return _get_stats_jit(state, fourier, flow)


def get_streamwise_profile(state: Array) -> Array:
    r"""The total mean `$u_z(r)$`, for ``profile.dat``."""
    return streamwise_profile(
        state, flow.base_flow, (1.0, 0.0, 0.0), from_pm_basis
    )


@jit
def _get_perturbation_energy_jit(
    state: Array, fourier_: Fourier, flow_: PipeFlow
) -> Array:
    r"""Perturbation kinetic energy `$E' = \|\mathbf{u}'\|^2 / 2$`."""
    return _perturbation_energy(state, fourier_, flow_)


def get_perturbation_energy(state: Array) -> Array:
    r"""Perturbation kinetic energy E' (for the laminarization check).

    Takes the **physical** `$(u_z, u_r, u_\theta)$` view, like
    :func:`get_stats`, which reports the same number as ``E'``.
    """
    return _get_perturbation_energy_jit(state, fourier, flow)


@jit
def _get_driving_jit(state: Array, flow_: PipeFlow) -> dict[str, Array]:
    r"""Wall-shear inference of the applied mean-mode driving."""
    return mean_driving(state, flow_)


def get_driving(state: Array) -> dict[str, Array]:
    """Applied mean-mode driving (:class:`~dnsjax.flow_spec.FlowSpec`)."""
    return _get_driving_jit(state, flow)


# ── Initial conditions ───────────────────────────────────────────


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: :func:`dnsjax.ic.random_field.generate_cylindrical`.

    The ``init_random_state`` hook of the flow-module surface
    (:class:`~dnsjax.flow_spec.FlowSpec`): the cylindrical draw.
    *mean_flow* is deferred for this flow, so always false.
    """
    return generate_cylindrical(
        amplitude, smoothness, wall_smoothness, wall_confinement, seed
    )


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The localized rolls of the flow-module surface's IC hooks.

    :func:`dnsjax.ic.localized_rolls.generate_cylindrical_rolls`, the
    ``init_localized_rolls`` hook.
    """
    return generate_cylindrical_rolls(amplitude, width, wavelength)
