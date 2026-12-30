r"""Dean flow: pressure-driven flow between two stationary cylinders.

A "simplified" Dean flow in the annular geometry: flow in the gap between
two **stationary** concentric cylinders, driven by an azimuthally- and
axially-uniform, radius-dependent **azimuthal body force** (a mean
azimuthal pressure gradient `$\Pi_\theta$`, whose force is
`$-\Pi_\theta$`)

.. math::
    -\vec{\Pi} = \frac{2\eta + 2}{r\,\mathrm{Re}\,(1 - \eta)}\,
    \hat{\boldsymbol{\theta}}, \qquad \eta = r_1/r_2,

with no-slip walls (all velocity components vanish at `$r_1$` and
`$r_2$`).  The geometry is
:class:`~dnsjax.geometries.wall_bounded.annular.AnnularFlow`'s.  The
module exports the flow-module surface of
:class:`~dnsjax.flow_spec.FlowSpec`, with the optional ``get_driving``
and the basis pair ``to_solver_basis`` / ``from_solver_basis``.

Total-field formulation
-----------------------
Like the curved pipe and the two viscoelastic flows, and unlike the
base-flow systems, Dean flow time-integrates the **total** velocity
field, not a perturbation around a base flow, with **no special
stepper**: it is the annular geometry's force-driven mode (the
:mod:`~dnsjax.geometries.wall_bounded.annular` module docstring,
"Driving: shear-driven and force-driven flows"), its body force set
on ``force_theta``.  Because there is no base flow, the reported
perturbation kinetic energy `$E'$` is the energy of the **deviation**
from the analytical laminar Dean profile,
`$\|\mathbf{u} - \mathbf{U}_{\mathrm{lam}}\|^2 / 2$`; ``get_stats``
also reports total quantities (`$E$`, `$I$`, `$D$`, and the wall
stresses).

Like the (shear-driven) Taylor-Couette flow, the "streamwise" direction
is azimuthal; the optional ``block_mean_spanwise_velocity`` zeroes the
mean **axial** velocity, inherited unchanged from ``AnnularFlow``.

Laminar state
-------------
``start_from_laminar`` uses the closed-form, Reynolds-independent laminar
profile `$U_\theta(r) = -(C/2) r\ln r + \alpha r + \beta/r$` (see
:func:`dean_laminar_u_theta`).
It is the steady solution of the *continuous* equations; on the FD grid
it is preserved up to truncation (the mean-mode centripetal term is
balanced by pressure and `$u_\theta$` by the viscous + forcing balance).
"""

from dataclasses import dataclass

from jax import Array, jit
from jax import numpy as jnp

from dnsjax.geometries.wall_bounded._base import from_pm_basis
from dnsjax.geometries.wall_bounded.annular import (
    AnnularFlow,
    Fourier,
    build_annular_stepper,
    fourier,
    from_solver_basis,  # noqa: F401 — re-exported (basis boundary)
    mean_driving,
    streamwise_profile,
    to_solver_basis,  # noqa: F401 — re-exported (basis boundary)
)
from dnsjax.ic.localized_rolls import generate_annular_rolls
from dnsjax.ic.random_field import generate_annular
from dnsjax.parameters import params
from dnsjax.sharding import register_dataclass_pytree, sharding
from dnsjax_lab.geometries.wall_bounded._annular_forced import (
    annular_columns,
    annular_forced_laminar_u_theta,
)
from dnsjax_lab.geometries.wall_bounded._total_field import (
    deviation_energy,
    laminar_field,
    zero_base_flow,
)


@register_dataclass_pytree
@dataclass
class DeanFlow(AnnularFlow):
    r"""Precomputed data for Dean flow (force-driven, total-field).

    Delegates the radial grid, FD matrices, and per-mode IMM operators to
    :meth:`AnnularFlow.__post_init__`, then sets the azimuthal body force
    `$-\Pi_\theta = (2\eta + 2)/(r\,\mathrm{Re}\,(1-\eta))$` on
    ``force_theta`` and zeros the base flow (the **total** velocity is
    integrated).
    """

    def __post_init__(self) -> None:
        r"""Build grid / operators, then set the azimuthal body force."""
        super().__post_init__()

        eta = params.geo.eta
        Re = params.phys.re

        # Azimuthal body force -Pi_theta = (2 eta + 2) / (r Re (1 - eta)),
        # applied at the mean mode by ``annular._get_rhs_core``.
        C = 2.0 * (eta + 1.0) / (1.0 - eta)
        self.force_theta = C / (self.rs * Re)

        # Total-field formulation: no base flow to subtract.
        zero_base_flow(self)


flow: DeanFlow = DeanFlow()

(
    _init_state_laminar_zero,  # overridden below (Dean laminar != 0)
    predict_and_fully_correct,
    predict_and_fully_correct_measured,
    step_cnab2,
    step_cnab2_measured,
    set_dt,
    reset_ab2_kappa,
) = build_annular_stepper(flow)


def dean_laminar_u_theta(rs: Array, eta: float) -> Array:
    r"""Analytical laminar Dean-flow azimuthal profile `$U_\theta(r)$`.

    Thin wrapper over
    :func:`~dnsjax_lab.geometries.wall_bounded._annular_forced.annular_forced_laminar_u_theta`
    for the Newtonian Dean body force
    `$-\Pi_\theta = (2\eta + 2)/(r\,\mathrm{Re}\,(1 - \eta))$`, i.e.
    `$C = 2(\eta + 1)/(1 - \eta) = 2(r_1 + r_2)$` on the gap-1 radii
    `$r_1 = \eta/(1-\eta)$`, `$r_2 = 1/(1-\eta)$`.

    Parameters
    ----------
    rs:
        Radial grid on `$[r_1, r_2]$`, shape ``(Nr,)``.
    eta:
        Radius ratio `$\eta = r_1/r_2$`.
    """
    C = 2.0 * (eta + 1.0) / (1.0 - eta)
    r1 = eta / (1.0 - eta)
    r2 = 1.0 / (1.0 - eta)
    return annular_forced_laminar_u_theta(rs, r1, r2, C)


def _build_laminar_profile() -> Array:
    r"""The laminar Dean state's mean-mode column, ``(3, N_r)``.

    The analytical azimuthal profile in `$(u_z, u_r, u_\theta)$` form
    (`$u_\theta = U_\theta$`, `$u_z = u_r = 0$`) -- the only nonzero
    column of the laminar state.
    """
    u_theta = dean_laminar_u_theta(flow.rs, params.geo.eta)  # (Nr,) real
    zeros = jnp.zeros_like(u_theta)
    return jnp.stack([zeros, zeros, u_theta]).astype(sharding.complex_type)


#: The laminar reference, kept as its mean-mode column rather than the
#: field it spans: the full ``(C, N_r, N_m, N_{k_z})`` array would hold
#: a whole state's worth of device memory for the run to carry
#: ``C N_r`` nonzero values.  :func:`.laminar_field` rebuilds the field
#: where it is needed -- inside the jitted diagnostics, fused into the
#: subtraction -- and ``init_state`` builds it on demand.  Physical
#: basis: ``init_state`` hands it to ``__main__``, which converts the
#: initial state once, so the deviations below are physical too.
_laminar_profile: Array = _build_laminar_profile()


def init_state() -> Array:
    """The ``start_from_laminar`` state: the laminar Dean profile.

    Not a zero array, since Dean integrates the **total** field; called
    for the laminar start only
    (:func:`~dnsjax.geometries.wall_bounded._base.init_state`).
    """
    return laminar_field(_laminar_profile, fourier.mean_mask)


# ── Diagnostic statistics ────────────────────────────────────────


@jit
def _get_stats_jit(
    state: Array,
    laminar_profile: Array,
    fourier_: Fourier,
    flow_: DeanFlow,
) -> dict[str, Array]:
    r"""The ``stats.dat`` columns (:func:`.annular_columns`).

    *state* and *laminar_profile* are physical: diagnostics sit outside
    the solver, whose working basis is the decoupled `$(u_z, u_+, u_-)$`
    (the ``annular.py`` module docstring).
    """
    return annular_columns(state, laminar_profile, fourier_, flow_)


def get_stats(state: Array) -> dict[str, Array]:
    """The ``stats.dat`` columns of the physical-basis *state*."""
    return _get_stats_jit(state, _laminar_profile, fourier, flow)


def get_streamwise_profile(state: Array) -> Array:
    r"""The mean `$u_\theta(r)$`, for ``profile.dat``."""
    return streamwise_profile(
        state, flow.base_flow, (0.0, 0.0, 1.0), from_pm_basis
    )


@jit
def _get_perturbation_energy_jit(
    state: Array,
    laminar_profile: Array,
    fourier_: Fourier,
    flow_: DeanFlow,
) -> Array:
    r"""Perturbation kinetic energy of the deviation from laminar."""
    return deviation_energy(
        state,
        laminar_profile,
        fourier_.mean_mask,
        fourier_.k_metric,
        flow_.y_weights,
    )


def get_perturbation_energy(state: Array) -> Array:
    r"""Perturbation kinetic energy E' (for the laminarization check).

    Takes the **physical** `$(u_z, u_r, u_\theta)$` view, like
    :func:`get_stats`, which reports the same number as ``E'``.
    """
    return _get_perturbation_energy_jit(state, _laminar_profile, fourier, flow)


@jit
def _get_driving_jit(state: Array, flow_: DeanFlow) -> dict[str, Array]:
    r"""Wall-shear inference of the applied mean-mode driving."""
    return mean_driving(state, flow_)


def get_driving(state: Array) -> dict[str, Array]:
    r"""Applied mean-mode driving (:class:`~dnsjax.flow_spec.FlowSpec`).

    The axial ``-dPdz'`` column; empty unless
    ``phys.block_mean_spanwise_velocity`` is on.
    """
    return _get_driving_jit(state, flow)


# ── Initial conditions ───────────────────────────────────────────


def add_dean_laminar(state: Array) -> Array:
    r"""Add the analytical laminar Dean profile to a perturbation.

    Dean flow integrates the **total** velocity, so a usable initial
    condition is the closed-form laminar azimuthal profile (placed at
    the mean mode) plus the divergence-free random perturbation from
    :func:`generate_annular`.  The laminar profile is axisymmetric and
    zero at both walls, so it preserves the perturbation's
    divergence-free and no-slip properties.  Returns the total spectral
    state in `$(u_z, u_r, u_\theta)$` form; the profile is
    :func:`init_state`'s.
    """
    return state + init_state()


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: the annular draw plus Dean's laminar profile.

    :func:`dnsjax.ic.random_field.generate_annular` and
    :func:`add_dean_laminar` (the flow integrates the total field).
    *mean_flow* is deferred for this flow, so always false.
    """
    return add_dean_laminar(
        generate_annular(
            amplitude, smoothness, wall_smoothness, wall_confinement, seed
        )
    )


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The localized rolls plus Dean's laminar profile.

    :func:`dnsjax.ic.localized_rolls.generate_annular_rolls` and
    :func:`add_dean_laminar`.
    """
    return add_dean_laminar(
        generate_annular_rolls(amplitude, width, wavelength)
    )
