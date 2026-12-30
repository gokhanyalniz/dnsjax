r"""Shared machinery of the plane shear flows (Couette, Poiseuille).

A unidirectional base flow
`$\mathbf{U} = U_s(y)\,(\cos\theta, 0, \sin\theta)$` between plates at
`$y = \pm 1$`, on the Cartesian geometry.  What such flow modules share
lives here once: the flow dataclass (base flow and curl from the
profile), the transient-growth ``frozen_profile_flow`` builder, the
jitted diagnostics and the IC hooks.  Each per-system module
(:mod:`.plane_couette`, :mod:`.plane_poiseuille`) stays the user-facing
surface: it subclasses :class:`PlaneShearFlow` with its profile, laminar
constants and energy rates, and binds its own ``flow`` singleton with
thin wrappers for ``__main__`` and the analysis drivers.
"""

from dataclasses import dataclass

from jax import Array, jit
from jax import numpy as jnp

from ...geometries.wall_bounded.cartesian import (
    CartesianFlow,
    Fourier,
    extract_mean_mode,
    get_norm2,
    get_pert_enstrophy,
    integrate_scalar,
    mean_driving,
    mean_mode_energy,
    pad_base_flow,
    streamwise_profile,
    tilted_profile_arrays,
)
from ...geometries.wall_bounded.cartesian import (
    frozen_profile_flow as _frozen_flow_copy,
)
from ...ic.localized_rolls import generate_cartesian_rolls
from ...ic.random_field import generate_cartesian
from ...parameters import derived_params, params
from ...sharding import register_dataclass_pytree


@register_dataclass_pytree
@dataclass
class PlaneShearFlow(CartesianFlow):
    r"""Precomputed data of a plane shear flow.

    A subclass gives the laminar constants (``I_lam`` in its
    ``__post_init__``, with `$D_{\mathrm{lam}} = I_{\mathrm{lam}}$`),
    :meth:`profile` and :meth:`energy_rates`.
    """

    I_lam: float = 0.0
    D_lam: float = 0.0
    E_lam: float = 0.0
    U_bulk_lam: float = 0.0

    def __post_init__(self) -> None:
        """Add the tilted base flow and its curl to the geometry's setup.

        :meth:`CartesianFlow.__post_init__` builds the wall-normal grid,
        the FD matrices and the factorized per-mode operators.
        """
        super().__post_init__()
        self.D_lam = self.I_lam
        self.base_flow, self.curl_base_flow = tilted_profile_arrays(
            *self.profile()
        )
        pad_base_flow(self)

    def profile(self) -> tuple[Array, Array]:
        """The laminar `$U_s$` and `$dU_s/dy$` on ``self.ys``."""
        raise NotImplementedError

    def energy_rates(
        self, shear: Array, bulk: Array
    ) -> tuple[Array | float, Array | float]:
        r"""Input rate and dissipation beyond the laminar values.

        From the mean streamwise perturbation's wall-normal derivative
        at the (bottom, top) wall and its bulk velocity: the change of
        `$I$`, and the cross term of `$D$`,
        `$2\,\langle\boldsymbol{\omega}_U\cdot
        \boldsymbol{\omega}'\rangle/Re$`.
        """
        raise NotImplementedError


def frozen_profile_flow(flow: PlaneShearFlow, us: Array) -> PlaneShearFlow:
    r"""Flow copy linearized around an arbitrary streamwise profile.

    Transient-growth hook (:mod:`dnsjax.analysis.transient_growth`):
    given the *total* streamwise profile `$U_s(y)$` on the code grid
    (``flow.ys``, shape ``(Ny,)``), tilt-split it exactly as the laminar
    profile (:func:`tilted_profile_arrays`), differentiate with the
    flow's FD `$D_1$` for `$\nabla\times\mathbf{U}$`, and return a copy
    of *flow* carrying that base flow (all operators shared; see
    :func:`~dnsjax.geometries.wall_bounded._base.frozen_profile_flow`).
    """
    dy_us = flow.D1.dense @ us
    base, curl = tilted_profile_arrays(us, dy_us)
    return _frozen_flow_copy(flow, base, curl)


# ── Diagnostic statistics ────────────────────────────────────────────────


def _perturbation_energy(
    state: Array, fourier_: Fourier, flow_: PlaneShearFlow
) -> Array:
    r"""Perturbation kinetic energy `$E' = \|\mathbf{u}'\|^2 / 2$`.

    The single definition, shared by :func:`_get_stats_jit` (which
    reports it as ``E'``) and the laminarization read
    ``get_perturbation_energy``.
    """
    return get_norm2(state, fourier_.k_metric, flow_.y_weights) / 2


@jit
def _get_stats_jit(
    state: Array, fourier_: Fourier, flow_: PlaneShearFlow
) -> dict[str, Array]:
    r"""Compute diagnostic statistics.

    - `$E'$`: perturbation kinetic energy `$\|\mathbf{u}'\|^2 / 2$`.
    - `$E'_{s,00}$`, `$E'_{n,00}$`: the parts of `$E'$` in the
      streamwise and the spanwise component of the `$k_x = k_z = 0$`
      mode; `$E'$` less both is the energy of the fluctuations about
      the wall-parallel mean (:func:`mean_mode_energy`).
    - `$I$`: energy input rate, the laminar one plus the change
      :meth:`PlaneShearFlow.energy_rates` gives.
    - `$D$`: energy dissipation rate
      `$\langle |\nabla \times (\mathbf{u}' + \mathbf{U})|^2 \rangle
      / Re = D_{\mathrm{lam}} + (\text{cross term}) + \Omega'/Re$`.
    - `$E$`: total kinetic energy
      `$\langle |\mathbf{u}' + \mathbf{U}|^2 \rangle / 2$`.
    - `$\tau'_{s,b/t}$`, `$\tau'_{n,b/t}$`: perturbation wall shear
      stress `$(\partial_y u'_{s,n}) / Re$` at the bottom (`$y=-1$`)
      and top (`$y=1$`) walls.
    - `$U'_{b,s}$`, `$U'_{b,n}$`: perturbation bulk velocity in the
      streamwise and spanwise directions.

    The total-field quantities are computed algebraically from
    perturbation norms and laminar constants, without constructing
    `$\mathbf{u}' + \mathbf{U}$`.
    """
    Re = params.phys.re
    perturbation_energy = _perturbation_energy(state, fourier_, flow_)

    # ── Mean velocity profiles ─────────────────────────────
    mean_u = extract_mean_mode(state).real  # (3, Ny)
    mean_us = (
        mean_u[0] * derived_params.cos_tilt
        + mean_u[2] * derived_params.sin_tilt
    )  # (Ny,)
    mean_un = (
        -mean_u[0] * derived_params.sin_tilt
        + mean_u[2] * derived_params.cos_tilt
    )  # (Ny,)

    # ── Wall shear & bulk velocity ─────────────────────────
    mean_us_shear = flow_.D1_bnd @ mean_us  # (2,)
    mean_un_shear = flow_.D1_bnd @ mean_un  # (2,)
    U_bulk_s = (
        integrate_scalar(mean_us, flow_.y_weights) / derived_params.volume_fac
    )
    U_bulk_n = (
        integrate_scalar(mean_un, flow_.y_weights) / derived_params.volume_fac
    )

    # ── Input rate I and dissipation D ──────────────────────
    input_change, cross_dissipation = flow_.energy_rates(
        mean_us_shear, U_bulk_s
    )
    energy_input = flow_.I_lam + input_change
    pert_enstrophy = get_pert_enstrophy(
        state,
        flow_.D1,
        fourier_.k2,
        fourier_.k_metric,
        flow_.y_weights,
    )
    dissipation = flow_.D_lam + cross_dissipation + pert_enstrophy / Re

    # ── Total energy E ──────────────────────────────────────
    # E = E_lam + <U . u'> + E'
    base = flow_.base_flow[:, :, 0, 0]  # (3, Ny)
    cross = (
        integrate_scalar(jnp.sum(base * mean_u, axis=0), flow_.y_weights)
        / derived_params.volume_fac
    )
    total_energy = flow_.E_lam + cross + perturbation_energy

    return {
        "E'": perturbation_energy,
        "E'_s,00": mean_mode_energy(mean_us, flow_.y_weights),
        "E'_n,00": mean_mode_energy(mean_un, flow_.y_weights),
        "I": energy_input,
        "D": dissipation,
        "E": total_energy,
        "tau'_s,b": mean_us_shear[0] / Re,
        "tau'_s,t": mean_us_shear[1] / Re,
        "tau'_n,b": mean_un_shear[0] / Re,
        "tau'_n,t": mean_un_shear[1] / Re,
        "Ub'_s": U_bulk_s,
        "Ub'_n": U_bulk_n,
    }


def _streamwise_profile(state: Array, flow: PlaneShearFlow) -> Array:
    """The total mean streamwise velocity: the tilted base's direction."""
    direction = (derived_params.cos_tilt, 0.0, derived_params.sin_tilt)
    return streamwise_profile(state, flow.base_flow, direction)


@jit
def _get_perturbation_energy_jit(
    state: Array, fourier_: Fourier, flow_: PlaneShearFlow
) -> Array:
    r"""Perturbation kinetic energy `$E' = \|\mathbf{u}'\|^2 / 2$`."""
    return _perturbation_energy(state, fourier_, flow_)


@jit
def _get_driving_jit(state: Array, flow_: PlaneShearFlow) -> dict[str, Array]:
    r"""Wall-shear inference of the applied mean-mode driving."""
    return mean_driving(state, flow_)


# ── Initial conditions ───────────────────────────────────────────


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: :func:`dnsjax.ic.random_field.generate_cartesian`.

    The ``init_random_state`` hook of the flow-module surface
    (:class:`~dnsjax.flow_spec.FlowSpec`): the Cartesian draw.
    """
    return generate_cartesian(
        amplitude,
        smoothness,
        wall_smoothness,
        wall_confinement,
        seed,
        mean_flow,
    )


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The localized rolls of the flow-module surface's IC hooks.

    :func:`dnsjax.ic.localized_rolls.generate_cartesian_rolls`, the
    ``init_localized_rolls`` hook.
    """
    return generate_cartesian_rolls(amplitude, width, wavelength)
