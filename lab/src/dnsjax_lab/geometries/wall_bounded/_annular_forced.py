r"""Flow between two fixed cylinders driven by an azimuthal body force.

What the Dean and viscoelastic Dean flows share: the closed-form laminar
profile (:func:`annular_forced_laminar_u_theta`) and the velocity's
``stats.dat`` columns (:func:`annular_columns`).
"""

import numpy as np
from jax import Array
from jax import numpy as jnp

from dnsjax.geometries.wall_bounded._base import (
    extract_mean_mode,
    get_norm2,
    mean_mode_energy,
)
from dnsjax.geometries.wall_bounded.annular import (
    AnnularFlow,
    Fourier,
    get_enstrophy_annular,
    integrate_scalar,
)
from dnsjax.parameters import derived_params
from dnsjax_lab.geometries.wall_bounded._total_field import deviation_energy


def annular_forced_laminar_u_theta(
    rs: Array, r1: float, r2: float, C: float
) -> Array:
    r"""Analytical laminar azimuthal profile for an annular body force.

    Closed-form steady solution of the azimuthal momentum balance
    `$(1/\mathrm{Re})\,(\nabla^2 \mathbf{U})_\theta - \Pi_\theta = 0$`
    for a radius-dependent azimuthal driving whose applied force is
    `$-\Pi_\theta = C/(r\,\mathrm{Re})$` -- `$\Pi_\theta$` being the
    mean-mode azimuthal gradient in the codebase convention, so the
    force is its negative (:mod:`dnsjax.ic.mean_mode`) -- with no-slip
    walls `$U_\theta(r_1) = U_\theta(r_2) = 0$`.  The `$1/\mathrm{Re}$`
    cancels, so the profile is **Reynolds-independent**:

    .. math::
        U_\theta(r) = -\tfrac{C}{2}\,r\ln r + \alpha\,r
        + \frac{\beta}{r},

    where the wall conditions fix

    .. math::
        \alpha = \frac{C}{2}\,
        \frac{r_1^2 \ln r_1 - r_2^2 \ln r_2}{r_1^2 - r_2^2},
        \qquad
        \beta = \frac{C}{2}\,
        \frac{(r_1 r_2)^2 (\ln r_2 - \ln r_1)}{r_1^2 - r_2^2}.

    `$C = 2(r_1 + r_2)$` for Newtonian Dean
    (:func:`dnsjax_lab.flows.wall_bounded.dean.dean_laminar_u_theta`),
    `$C = r_1 + r_2$` in half-gap units for the viscoelastic sPTT flow
    (whose mid-gap force is the plane channel's `$2/\mathrm{Re}$`;
    :mod:`~dnsjax_lab.flows.wall_bounded.viscoelastic_dean`).  Pure
    function (no flow construction), so it is importable both by the
    ``start_from_laminar`` state and by the flows' initial conditions
    (the total-field IC = laminar profile + perturbation).

    Parameters
    ----------
    rs:
        Radial grid on `$[r_1, r_2]$`, shape ``(Nr,)``.
    r1, r2:
        Inner / outer non-dim radii.
    C:
        Body-force coefficient: the applied force is
        `$-\Pi_\theta = C/(r\,\mathrm{Re})$`.
    """
    denom = r1**2 - r2**2
    alpha = (C / 2.0) * (r1**2 * np.log(r1) - r2**2 * np.log(r2)) / denom
    beta = (C / 2.0) * (r1 * r2) ** 2 * (np.log(r2) - np.log(r1)) / denom
    return -(C / 2.0) * rs * jnp.log(rs) + alpha * rs + beta / rs


def annular_columns(
    velocity: Array, profile: Array, fourier: Fourier, flow: AnnularFlow
) -> dict[str, Array]:
    r"""The velocity's ``stats.dat`` columns under an azimuthal force.

    *velocity* is the **physical** `$(u_z, u_r, u_\theta)$` view and
    *profile* the laminar state's mean-mode column in it.  With `$\nu$`
    the viscosity of the momentum equation (the solvent's in an sPTT
    flow):

    - `$E$`: total kinetic energy (norm with the radial Jacobian
      `$r$`); `$E'$`: :func:`deviation_energy`.
    - `$E'_{\theta,00}$`, `$E'_{z,00}$`: the parts of `$E'$` in the
      azimuthal (streamwise) and the axial component of the
      `$m = k_z = 0$` mode, of the deviation from *profile* like `$E'$`
      itself; `$E'$` less both is the energy of the fluctuations about
      the mean over `$\theta$` and `$z$` (:func:`.mean_mode_energy`),
      whatever *profile* is, a steady state or not.
    - `$I = -\langle u_\theta\,\Pi_\theta\rangle$`: the body force's
      input, from the mean mode alone as `$\Pi_\theta$` is uniform along
      `$\theta$` and `$z$`.
    - `$D = \nu\langle|\nabla\mathbf{u}|^2\rangle$`: viscous
      dissipation.
    - `$\tau_{\theta,i/o}$`, `$\tau_{z,i/o}$`: wall shear stresses at the
      inner / outer walls.
    - `$U_{b,\theta}$`, `$U_{b,z}$`: bulk velocities.
    """
    nu = derived_params.nu
    volfac = derived_params.volume_fac
    mean = extract_mean_mode(velocity)  # (3, Nr)
    mean_uz, mean_utheta = mean[0].real, mean[2].real
    tau_theta = flow.D1_bnd @ mean_utheta  # (2,) [inner, outer]
    tau_z = flow.D1_bnd @ mean_uz
    enstrophy = get_enstrophy_annular(
        velocity,
        flow.D1,
        flow.inv_r,
        fourier.m,
        fourier.kz2,
        fourier.k_metric,
        flow.y_weights,
    )
    return {
        "E": get_norm2(velocity, fourier.k_metric, flow.y_weights) / 2,
        "E'": deviation_energy(
            velocity,
            profile,
            fourier.mean_mask,
            fourier.k_metric,
            flow.y_weights,
        ),
        "E'_z,00": mean_mode_energy(mean_uz - profile[0].real, flow.y_weights),
        "E'_th,00": mean_mode_energy(
            mean_utheta - profile[2].real, flow.y_weights
        ),
        "I": integrate_scalar(mean_utheta * flow.force_theta, flow.y_weights)
        / volfac,
        "D": nu * enstrophy,
        "tau_th,i": nu * tau_theta[0],
        "tau_th,o": nu * tau_theta[1],
        "tau_z,i": nu * tau_z[0],
        "tau_z,o": nu * tau_z[1],
        "Ub_th": integrate_scalar(mean_utheta, flow.y_weights) / volfac,
        "Ub_z": integrate_scalar(mean_uz, flow.y_weights) / volfac,
    }
