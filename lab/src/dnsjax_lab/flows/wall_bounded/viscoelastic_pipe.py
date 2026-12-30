r"""Viscoelastic (sPTT) pipe flow, driven by an axial pressure gradient.

The flow
--------
Pressure-driven flow of an sPTT viscoelastic fluid through a circular
pipe, driven by a uniform axial body force
`$-\Pi_z = 4/\mathrm{Re}$`, i.e. a constant mean pressure gradient
`$\Pi_z = \partial p/\partial z = -4/\mathrm{Re}$`.  The velocity is
coupled to a symmetric conformation tensor `$\mathbf{c}$` via the
polymer-stress divergence: the governing equations, the 9-component
state layout and the spin diagonalization of the tensor Laplacian in
:mod:`~dnsjax_lab.geometries.wall_bounded._viscoelastic_common`, the
tensor's axis parity in
:mod:`~dnsjax_lab.geometries.wall_bounded.cylindrical_viscoelastic`.

Total-field formulation
-----------------------
The **total** velocity is integrated (base flow zero, so the rotational
nonlinear term evaluates the full field), with the axial body force
applied at the mean mode through ``force_z``.  The reported perturbation
energy `$E'$` is velocity-only: the kinetic energy of the deviation of
`$\mathbf{u}$` from the analytical laminar profile (the
laminarization-check quantity).  ``get_stats`` also reports polymer
diagnostics (mean trace, elastic energy, polymer work).

Laminar state
-------------
``start_from_laminar`` uses the analytical laminar pair: the
Hagen-Poiseuille profile `$W(r) = 1 - r^2$` (the exact balance of
`$-\Pi_z$` against the *total* solvent + polymer stress at
`$\epsilon = 0$`, where `$c_{rz} = \mathrm{Wi}\,W'$` makes the polymer
divergence `$\mathrm{Wi}\,\nabla^2 W$` and the two viscosities sum back
to `$1/\mathrm{Re}$`) and the pointwise sPTT-equilibrium conformation
on the **discrete** local shear `$S = D_1 W$`,

.. math::
    c_{rr} = c_{\theta\theta} = 1, \quad
    c_{rz} = \frac{\mathrm{Wi}\,S}{f}, \quad
    c_{zz} = 1 + \frac{2(\mathrm{Wi}\,S)^2}{f^2}, \quad
    f^3 - f^2 = 2\epsilon(\mathrm{Wi}\,S)^2,

with `$c_{r\theta} = c_{\theta z} = 0$`.  For `$\kappa = 0$` the
conformation slice of the full 9-component RHS vanishes to machine
precision at every `$\epsilon$` (the flow is unidirectional, so the
advection and all but one stretching term drop out algebraically); for
`$\kappa > 0$` it is an approximation (the diffusion of the
`$r$`-varying conformation is neglected, and the equilibrium profile
does not satisfy the `$\nabla^2 c = 0$` wall row `$H_c$` imposes).

**The velocity slice closes exactly only at** `$\epsilon = 0$`, where
`$W = 1 - r^2$` is the true profile -- at `$\epsilon > 0$` the polymer
shear-thins (the true balance is
`$S[\beta + (1-\beta)/f] = \mathrm{Re}\,\Pi_z r/2$`) and that correction is
neglected, as in ``viscoelastic-dean``, so the pair is **not** a steady state
there, and the defect is not small at the shipped defaults (Design notes: "The
laminar defect").  Consequences: ``start_from_laminar`` is not
laminar, and `$E'$` -- which is measured against *this* reference, hence the
``stop.check_laminarization`` quantity -- has a floor instead of decaying to
zero, so that stop cannot fire at the default `$\epsilon$`.  Fixing it needs a
fixed-point solve for `$W$` (invert `$\tau(S)$` through the cubic and
integrate), which is why the closed form is kept and the defect documented
instead.

``res.consistent_imm``
----------------------
The default reconstruction scheme is supported, as for every other
wall-bounded flow, and needs nothing viscoelastic (the geometry
docstring's "Time integration").  Guards: the ``viscoelastic-pipe``
and ``viscoelastic-pipe-legacy`` cases of
``lab/tests/test_dense_step.py``, one per scheme (the laminar smoke has
no nonlinear term to see).

Moving frame
------------
As for the Newtonian pipe (:mod:`~dnsjax.flows.wall_bounded.pipe`):
``phys.u_grid`` defaults to the laminar bulk velocity
`$U_{b,\mathrm{lam}} = 1/2$` (``--phys.u_grid 0`` for the lab frame),
with the convective frame term mode-diagonal on all 9 components.

Design notes
------------
Measurements and rejected alternatives: ``lab/docs/design/viscoelastic.md``.
"""

from dataclasses import dataclass

import numpy as np
from jax import Array, jit
from jax import numpy as jnp

from dnsjax.geometries.wall_bounded._base import (
    extract_mean_mode,
    from_pm_basis,
    mean_mode_energy,
    streamwise_profile,
)
from dnsjax.geometries.wall_bounded.cylindrical import (
    CARRIED_FIELDS,  # noqa: F401 — re-exported (snapshot carry/ member)
    get_norm2_cyl,
    get_pert_enstrophy_cyl,
    integrate_scalar,
    with_carried,
)
from dnsjax.ic.localized_rolls import generate_cylindrical_rolls
from dnsjax.ic.random_field import generate_cylindrical, wall_normal_filter
from dnsjax.parameters import derived_params, params
from dnsjax.sharding import register_dataclass_pytree, sharding
from dnsjax_lab.geometries.wall_bounded._total_field import (
    deviation_energy,
    laminar_field,
    zero_base_flow,
)
from dnsjax_lab.geometries.wall_bounded._viscoelastic_common import (
    TENSOR_SPIN,
    polymer_columns,
    random_conformation,
    spin_to_phys_combos,
    to_spin_basis,
)
from dnsjax_lab.geometries.wall_bounded.cylindrical_viscoelastic import (
    Fourier,
    ViscoelasticCylindricalFlow,
    _div_c,
    build_viscoelastic_stepper,
    fourier,
    from_solver_basis,  # noqa: F401 — re-exported (basis boundary)
    parity_d1_even,
    viscoelastic_laminar_profiles,
)


@register_dataclass_pytree
@dataclass
class ViscoelasticPipeFlow(ViscoelasticCylindricalFlow):
    r"""Precomputed data for viscoelastic (sPTT) pipe flow.

    Delegates the velocity grid / parity-reduced FD matrices / IMM
    operators (solvent viscosity `$\nu = \beta/\mathrm{Re}$`) and the
    conformation Helmholtz operator to
    :class:`ViscoelasticCylindricalFlow`, then sets the uniform axial
    body force `$-\Pi_z = 4/\mathrm{Re}$` and zeros the base flow
    (total-field integration).
    """

    def __post_init__(self) -> None:
        super().__post_init__()

        Re = params.phys.re

        # Uniform axial body force -Pi_z = 4 / Re, applied at the mean
        # mode by ``ViscoelasticCylindricalFlow.add_mean_body_force``
        # (the shared RHS's driving adapter).  The coefficient is fixed
        # by the epsilon = 0 laminar balance (module docstring): 4/Re
        # makes W = 1 - r^2 the total-stress solution, i.e. unit
        # centreline velocity.
        self.force_z = jnp.full(
            params.res.ny,
            4.0 / Re,
            dtype=sharding.float_type,
            out_sharding=sharding.no_shard,
        )

        # Total-field formulation: no base flow to subtract.
        zero_base_flow(self)


flow: ViscoelasticPipeFlow = ViscoelasticPipeFlow()


@jit
def _to_solver_basis_jit(
    state: Array, fourier_: Fourier, flow_: ViscoelasticPipeFlow
) -> Array:
    return with_carried(to_spin_basis(state), fourier_, flow_)


def to_solver_basis(state: Array) -> Array:
    r"""Physical 9-component state -> the solver state.

    The spin map (``_viscoelastic_common.to_spin_basis``), followed --
    under the default ``res.consistent_imm`` -- by the two spin-quad
    differences the velocity pass carries, derived from the velocity.
    ``from_solver_basis`` drops them again.
    """
    return _to_solver_basis_jit(state, fourier, flow)


(
    _init_state_laminar_zero,  # overridden below
    predict_and_fully_correct,
    predict_and_fully_correct_measured,
    step_cnab2,
    step_cnab2_measured,
    set_dt,
    reset_ab2_kappa,
) = build_viscoelastic_stepper(flow)


def _build_laminar_profile() -> Array:
    r"""The laminar state's mean-mode column, ``(9, N_r)``.

    The analytical laminar `$r$`-profiles (Hagen-Poiseuille velocity +
    sPTT-equilibrium conformation; see
    :func:`~dnsjax_lab.geometries.wall_bounded.cylindrical_viscoelastic.viscoelastic_laminar_profiles`)
    -- the only nonzero column of the laminar state.
    """
    rs = np.asarray(flow.rs)
    prof = viscoelastic_laminar_profiles(
        rs,
        parity_d1_even(rs, params.res.fd_order),
        params.phys.wi,
        params.phys.epsilon,
    )
    return sharding.distribute(
        np.asarray(prof, dtype=sharding.complex_type), sharding.no_shard
    )


#: The laminar reference as its mean-mode column, in the physical
#: basis (the comment on ``dean._laminar_profile`` says why).
_laminar_profile: Array = _build_laminar_profile()


def init_state() -> Array:
    """The ``start_from_laminar`` 9-component state.

    The analytical laminar velocity/conformation pair (this flow
    integrates the **total** field), called for the laminar start only
    (:func:`~dnsjax.geometries.wall_bounded._base.init_state`).
    """
    return laminar_field(_laminar_profile, fourier.mean_mask)


# ── Diagnostic statistics ────────────────────────────────────────


@jit
def _get_stats_jit(
    state: Array,
    laminar_profile: Array,
    fourier_: Fourier,
    flow_: ViscoelasticPipeFlow,
) -> dict[str, Array]:
    r"""Total-field diagnostics + polymer quantities.

    *state* and *laminar_profile* are the **physical** 9-component view
    `$(u_z, u_r, u_\theta, c_{zz}, c_{rz}, c_{\theta z}, c_{rr},
    c_{\theta\theta}, c_{r\theta})$` -- diagnostics sit outside the
    solver, whose working basis is the `$u_\pm$`/spin one (the
    ``_viscoelastic_common.py`` module docstring).

    - `$E$`: total kinetic energy; `$E'$`: velocity-only deviation from
      the laminar profile (laminarization quantity).
    - `$E'_{z,00}$`, `$E'_{\theta,00}$`: the parts of `$E'$` in the
      axial and the azimuthal component of the `$m = k_z = 0$` mode, of
      the same deviation; `$E'$` less both is the energy of the
      fluctuations about the mean over `$\theta$` and `$z$`
      (:func:`.mean_mode_energy`), whether or not the laminar profile
      is a steady state.
    - `$I = -\langle u_z \Pi_z \rangle$`: body-force input.
    - `$D_s = \nu\langle|\nabla u|^2\rangle$`: solvent dissipation
      (`$\nu = \beta/\mathrm{Re}$`).
    - `$W_p$`, `$E_p$`, `$\langle\mathrm{tr}\,c\rangle$`:
      :func:`.polymer_columns`.
    - wall shear stresses (solvent) at `$r = 1$`, bulk velocities.

    The bulk integrals are parity-matched: the mean `$u_z$` is even in
    `$r$` (`$m = 0$`, parity `$(-1)^m$`) and the mean `$u_\theta$` odd,
    so each uses the quadrature vector of its own parity -- as in the
    Newtonian pipe's ``get_stats``.
    """
    volfac = derived_params.volume_fac
    nu = derived_params.nu

    vel = state[:3]
    total_energy = get_norm2_cyl(vel, fourier_.k_metric, flow_.y_weights) / 2
    perturbation_energy = deviation_energy(
        vel,
        laminar_profile[:3],
        fourier_.mean_mask,
        fourier_.k_metric,
        flow_.y_weights,
    )

    # Mean velocity profiles.
    mean_vel = extract_mean_mode(vel)  # (3, Nr)
    mean_uz = mean_vel[0].real
    mean_utheta = mean_vel[2].real

    D1_wall_row = flow_.D1_wall.ravel()
    tau_z = jnp.dot(D1_wall_row, mean_uz)
    tau_theta = jnp.dot(D1_wall_row, mean_utheta)
    U_bulk_z = integrate_scalar(mean_uz, flow_.y_weights) / volfac
    U_bulk_theta = integrate_scalar(mean_utheta, flow_.y_weights_odd) / volfac

    energy_input = (
        integrate_scalar(mean_uz * flow_.force_z, flow_.y_weights) / volfac
    )
    enstrophy = get_pert_enstrophy_cyl(
        vel,
        flow_.D1_pos,
        flow_.D1_ghost,
        fourier_.m_is_even,
        flow_.inv_r,
        fourier_.m,
        fourier_.kz2,
        fourier_.k_metric,
        flow_.y_weights,
    )
    dissipation = nu * enstrophy

    div_c = _div_c(
        state[6],
        state[7],
        state[8],
        state[4],
        state[5],
        state[3],
        fourier_,
        flow_,
    )
    return {
        "E": total_energy,
        "E'": perturbation_energy,
        "E'_z,00": mean_mode_energy(
            mean_uz - laminar_profile[0].real, flow_.y_weights
        ),
        "E'_th,00": mean_mode_energy(
            mean_utheta - laminar_profile[2].real, flow_.y_weights
        ),
        "I": energy_input,
        "D_s": dissipation,
        "tau_z": nu * tau_z,
        "tau_th": nu * tau_theta,
        "Ub_z": U_bulk_z,
        "Ub_th": U_bulk_theta,
    } | polymer_columns(state, div_c, fourier_.k_metric, flow_.y_weights)


def get_stats(state: Array) -> dict[str, Array]:
    """The ``stats.dat`` columns of the physical-basis *state*."""
    return _get_stats_jit(state, _laminar_profile, fourier, flow)


def get_streamwise_profile(state: Array) -> Array:
    r"""The mean `$u_z(r)$`, for ``profile.dat``."""
    return streamwise_profile(
        state, flow.base_flow, (1.0, 0.0, 0.0), from_pm_basis
    )


@jit
def _get_perturbation_energy_jit(
    state: Array,
    laminar_profile: Array,
    fourier_: Fourier,
    flow_: ViscoelasticPipeFlow,
) -> Array:
    r"""Velocity-only deviation energy (laminarization check)."""
    return deviation_energy(
        state[:3],
        laminar_profile[:3],
        fourier_.mean_mask,
        fourier_.k_metric,
        flow_.y_weights,
    )


def get_perturbation_energy(state: Array) -> Array:
    r"""Velocity-only perturbation energy E' (laminarization check).

    Takes the **physical** 9-component view, like :func:`get_stats`,
    which reports the same number as ``E'``.
    """
    return _get_perturbation_energy_jit(state, _laminar_profile, fourier, flow)


# ── Initial conditions ───────────────────────────────────────────


def add_viscoelastic_pipe_laminar(velocity: Array) -> Array:
    """A velocity perturbation on the laminar pair of :func:`init_state`.

    Returns the 9-component total field, its conformation the laminar
    one.
    """
    return init_state().at[:3].add(velocity)


def _axis_envelope(col: np.ndarray, m: int) -> np.ndarray:
    r"""Axis regularity of one mode's tensor column, `$(6, N_r)$`.

    Each spin component `$s$` takes `$r^{|m+s|}$`, which carries its
    parity too.  Applied to the spin combinations and not to the
    physical components, as the velocity's envelope is
    (:func:`dnsjax.ic.random_field.generate_cylindrical`): the condition
    is a cancellation *between* physical components, so enveloping them
    separately would leave the high-spin combinations orders too large
    near the axis.
    """
    rs = np.asarray(flow.rs)
    c_zz, c_rz, c_thz, c_rr, c_thth, c_rth = col
    minus = c_rr - c_thth
    c_rr, c_thth, c_rth, c_rz, c_thz, c_zz = spin_to_phys_combos(
        *(
            c * rs ** abs(m + s)
            for c, s in zip(
                (
                    c_zz,
                    c_rz + 1j * c_thz,
                    c_rz - 1j * c_thz,
                    c_rr + c_thth,
                    minus + 2j * c_rth,
                    minus - 2j * c_rth,
                ),
                TENSOR_SPIN,
                strict=True,
            )
        )
    )
    return np.stack([c_zz, c_rz, c_thz, c_rr, c_thth, c_rth])


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: a noisy velocity and a randomly stretched tensor.

    The velocity is :func:`dnsjax.ic.random_field.generate_cylindrical`'s
    draw on the laminar profile, the tensor
    :func:`.random_conformation` at
    ``init.random_conformation_amplitude``.
    *mean_flow* is deferred for this flow, so always false.
    """
    velocity = generate_cylindrical(
        amplitude, smoothness, wall_smoothness, wall_confinement, seed
    )
    rs = np.asarray(flow.rs)
    laminar = init_state()
    conformation = random_conformation(
        laminar[3:],
        params.init.random_conformation_amplitude,
        flow.rs,
        flow.y_weights,
        fourier.k_metric,
        1.0 - rs,
        # In r^2, in which an axis-regular field is analytic.
        wall_normal_filter(rs**2, 1.0 - wall_smoothness),
        smoothness,
        wall_confinement,
        seed,
        _axis_envelope,
    )
    return jnp.concatenate([laminar[:3] + velocity, conformation])


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The pipe's localized rolls on the laminar pair.

    :func:`dnsjax.ic.localized_rolls.generate_cylindrical_rolls` and
    :func:`add_viscoelastic_pipe_laminar`.
    """
    return add_viscoelastic_pipe_laminar(
        generate_cylindrical_rolls(amplitude, width, wavelength)
    )
