r"""Viscoelastic (sPTT) Dean flow between two stationary cylinders.

Force-driven flow of an sPTT viscoelastic fluid in the annular gap
between two **stationary** concentric cylinders, driven by an azimuthal
body force `$-\Pi_\theta = (r_1 + r_2)/(\mathrm{Re}\,r)$` (half-gap
units, `$r_1 = \delta$`, `$r_2 = \delta + 2$`; at mid-gap the force is
the `$2/\mathrm{Re}$` that drives the plane channel of the sPTT system
this flow integrates).  The velocity is coupled to a symmetric
conformation tensor `$\mathbf{c}$` via the polymer-stress divergence:
the governing equations, the 9-component state layout and the spin
diagonalization of the tensor Laplacian in
:mod:`~dnsjax_lab.geometries.wall_bounded._viscoelastic_common`, the
annular half of the geometry in
:mod:`~dnsjax_lab.geometries.wall_bounded.annular_viscoelastic`.

Total-field formulation
-----------------------
As in Newtonian Dean flow and
:mod:`~dnsjax_lab.flows.wall_bounded.viscoelastic_pipe` (whose section
also defines the reported `$E'$` and polymer diagnostics), the
**total** velocity is integrated, here with the azimuthal body force
applied at the mean mode through ``force_theta``.

Laminar state
-------------
``start_from_laminar`` uses the analytical laminar pair: the azimuthal
velocity profile `$U_\theta(r)$` (solving the viscous + body-force
balance, `$C = r_1 + r_2$`) and the pointwise sPTT-equilibrium
conformation on the **discrete** local shear
`$S = D_1 U_\theta - U_\theta/r$`,

.. math::
    c_{rr} = c_{zz} = 1, \quad c_{r\theta} = \frac{\mathrm{Wi}\,S}{f},
    \quad c_{\theta\theta} = 1 + \frac{2(\mathrm{Wi}\,S)^2}{f^2},
    \quad f^3 - f^2 = 2\epsilon(\mathrm{Wi}\,S)^2,

with `$c_{rz} = c_{\theta z} = 0$`.  For `$\kappa = 0$` the
conformation slice of the full 9-component RHS vanishes to machine
precision at every `$\epsilon$` (the curvilinear advection and
stretching terms cancel algebraically); for `$\kappa > 0$` it is an
approximation twice over -- the diffusion of the `$r$`-varying
conformation is neglected, and the equilibrium profile does not satisfy
the `$\nabla^2 c = 0$` wall rows `$H_c$` imposes.

**The velocity slice closes exactly only at** `$\epsilon = 0$`, where
`$f \equiv 1$` and the polymer contributes a constant extra viscosity, so the
Newtonian `$U_\theta$` is also the sPTT one.  At `$\epsilon > 0$` the polymer
shear-thins (the true balance is
`$(1/r^2)\,\partial_r[r^2\tau] - \Pi_\theta = 0$` with
`$\tau = (S/\mathrm{Re})[\beta + (1-\beta)/f]$`) and that correction is
neglected, as in ``viscoelastic-pipe``, so the pair is **not** a steady state
there, and the defect is not small at the shipped defaults (Design notes: "The
laminar defect").  Consequences: ``start_from_laminar`` is not
laminar, and `$E'$` -- which is measured against *this* reference, hence the
``stop.check_laminarization`` quantity -- has a floor of a few percent of `$E$`
instead of decaying to zero.  Fixing it needs a shooting solve for `$U_\theta$`
(invert `$\tau(S)$` through the cubic, integrate, match both no-slip walls),
which is why the closed form is kept and the defect documented instead.

Design notes
------------
Measurements and rejected alternatives: ``lab/docs/design/viscoelastic.md``.
"""

from dataclasses import dataclass

import numpy as np
from jax import Array, jit
from jax import numpy as jnp

from dnsjax.geometries.wall_bounded._base import from_pm_basis
from dnsjax.geometries.wall_bounded.annular import (
    DRIVING_KEY_Z,
    streamwise_profile,
)
from dnsjax.ic.localized_rolls import generate_annular_rolls
from dnsjax.ic.random_field import generate_annular, wall_normal_filter
from dnsjax.parameters import derived_params, params
from dnsjax.sharding import register_dataclass_pytree, sharding
from dnsjax_lab.geometries.wall_bounded._annular_forced import (
    annular_columns,
)
from dnsjax_lab.geometries.wall_bounded._total_field import (
    deviation_energy,
    laminar_field,
    zero_base_flow,
)
from dnsjax_lab.geometries.wall_bounded._viscoelastic_common import (
    polymer_columns,
    random_conformation,
)
from dnsjax_lab.geometries.wall_bounded.annular_viscoelastic import (
    Fourier,
    ViscoelasticAnnularFlow,
    _div_c,
    build_viscoelastic_stepper,
    fourier,
    from_solver_basis,  # noqa: F401 — re-exported (basis boundary)
    to_solver_basis,  # noqa: F401 — re-exported (basis boundary)
    viscoelastic_laminar_profiles,
)


@register_dataclass_pytree
@dataclass
class ViscoelasticDeanFlow(ViscoelasticAnnularFlow):
    r"""Precomputed data for viscoelastic (sPTT) Dean flow.

    Delegates the velocity grid / IMM operators (solvent viscosity
    `$\nu = \beta/\mathrm{Re}$`) and the conformation Helmholtz operator
    to :class:`ViscoelasticAnnularFlow`, then sets the azimuthal body
    force `$-\Pi_\theta = (r_1 + r_2)/(\mathrm{Re}\,r)$` and zeros the base
    flow (total-field integration).
    """

    def __post_init__(self) -> None:
        super().__post_init__()

        r1 = derived_params.r_inner
        r2 = derived_params.r_outer
        Re = params.phys.re

        # Azimuthal body force -Pi_theta = (r1 + r2) / (Re r), applied
        # at the mean mode by
        # ``ViscoelasticAnnularFlow.add_mean_body_force`` (the shared
        # RHS's driving adapter).
        self.force_theta = (r1 + r2) / (self.rs * Re)

        # Total-field formulation: no base flow to subtract.
        zero_base_flow(self)


flow: ViscoelasticDeanFlow = ViscoelasticDeanFlow()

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

    The analytical laminar `$r$`-profiles (velocity + sPTT-equilibrium
    conformation; see
    :func:`~dnsjax_lab.geometries.wall_bounded.annular_viscoelastic.viscoelastic_laminar_profiles`)
    -- the only nonzero column of the laminar state.
    """
    prof = viscoelastic_laminar_profiles(
        flow.rs,
        flow.D1.dense,
        derived_params.r_inner,
        derived_params.r_outer,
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
    flow_: ViscoelasticDeanFlow,
) -> dict[str, Array]:
    r"""Total-field diagnostics and the polymer's.

    *state* and *laminar_profile* are the **physical** 9-component view
    -- diagnostics sit outside the solver, whose working basis is the
    `$u_\pm$`/spin one (the ``_viscoelastic_common.py`` module
    docstring).  The columns of :func:`.annular_columns`, with `$D$`
    named `$D_s$` (the solvent's), and of :func:`.polymer_columns`.
    """
    columns = annular_columns(state[:3], laminar_profile[:3], fourier_, flow_)
    columns["D_s"] = columns.pop("D")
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
    return columns | polymer_columns(
        state, div_c, fourier_.k_metric, flow_.y_weights
    )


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
    flow_: ViscoelasticDeanFlow,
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


def get_driving(state: Array) -> dict[str, Array]:
    r"""Applied mean-mode driving: **keys only**, value zero.

    The wall-shear inference that fills the ``t = t0`` row
    (:class:`~dnsjax.flow_spec.FlowSpec`) is Newtonian only
    (:func:`~dnsjax.geometries.wall_bounded.annular.mean_driving`): the
    polymer carries its own axial wall traction, so the Newtonian
    number (viscosity `$1/\mathrm{Re}$`) would be wrong rather than
    merely approximate.  The zero
    placeholder keeps the column present and correctly shaped from the
    first row; every later row carries the value the corrector applied,
    which is exact.  Empty unless ``phys.block_mean_spanwise_velocity``
    is on.
    """
    if not params.phys.block_mean_spanwise_velocity:
        return {}
    return {DRIVING_KEY_Z: jnp.zeros((), dtype=sharding.float_type)}


# ── Initial conditions ───────────────────────────────────────────


def add_viscoelastic_laminar(velocity: Array) -> Array:
    """A velocity perturbation on the laminar pair of :func:`init_state`.

    Returns the 9-component total field, its conformation the laminar
    one.
    """
    return init_state().at[:3].add(velocity)


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: a noisy velocity and a randomly stretched tensor.

    The velocity is :func:`dnsjax.ic.random_field.generate_annular`'s
    draw on the laminar profile, the tensor
    :func:`.random_conformation` at
    ``init.random_conformation_amplitude``.
    *mean_flow* is deferred for this flow, so always false.
    """
    velocity = generate_annular(
        amplitude, smoothness, wall_smoothness, wall_confinement, seed
    )
    rs = np.asarray(flow.rs)
    window = (rs - derived_params.r_inner) * (derived_params.r_outer - rs)
    laminar = init_state()
    conformation = random_conformation(
        laminar[3:],
        params.init.random_conformation_amplitude,
        flow.rs,
        flow.y_weights,
        fourier.k_metric,
        window / np.max(window),
        wall_normal_filter(rs, 1.0 - wall_smoothness),
        smoothness,
        wall_confinement,
        seed,
    )
    return jnp.concatenate([laminar[:3] + velocity, conformation])


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The annular localized rolls on the laminar pair.

    :func:`dnsjax.ic.localized_rolls.generate_annular_rolls` and
    :func:`add_viscoelastic_laminar`.
    """
    return add_viscoelastic_laminar(
        generate_annular_rolls(amplitude, width, wavelength)
    )
