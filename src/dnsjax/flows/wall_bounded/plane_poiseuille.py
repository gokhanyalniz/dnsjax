r"""Plane Poiseuille (channel) flow: pressure-driven flow between plates.

``PlanePoiseuilleFlow`` adds the base flow to
:class:`~dnsjax.geometries.wall_bounded.cartesian.CartesianFlow`, which
holds the geometry (wall-normal grid, FD matrices, influence-matrix
operators and iteration, solvers).  The module exports the flow-module
surface of :class:`~dnsjax.flow_spec.FlowSpec`, with the optional
``get_driving`` and the transient-growth hook ``frozen_profile_flow``.

Base flow
---------
`$U_s(y) = 1 - y^2$` on `$y \in [-1, 1]$`, along the streamwise
direction `$(\cos\theta, 0, \sin\theta)$` at tilt angle `$\theta$`:

- `$dU_s/dy = -2y$`
- `$\nabla \times \mathbf{U} = (-2y\sin\theta, 0, 2y\cos\theta)$`
- `$\mathbf{U} \times \nabla \times \mathbf{U}
  = (0,\; -2y(1-y^2),\; 0)$` (tilt-independent)

Moving frame
------------
``phys.u_grid`` defaults to the laminar bulk velocity
`$U_{b,\mathrm{lam}} = 2/3$`, so a run evolves in the frame translating
in `$x$` at that speed (the frame term and the frame-relative CFL:
:func:`~dnsjax.geometries.wall_bounded._base.pad_base_flow`).
``--phys.u_grid 0`` selects the laboratory frame.

Driving
-------
With ``driving = "constant_pressure_gradient"`` (default), a fixed
mean pressure gradient maintains the base flow and the bulk velocity
is free (``Ub'_s`` in ``stats.dat``).  With
``driving = "constant_bulk_velocity"``, each IMM iteration adjusts the
mean-mode streamwise velocity to hold the perturbation bulk velocity
at zero, and the force it applies is the diagnostic (``-dPds'`` in
``stats.dat``).

Spanwise blocking
-----------------
With ``block_mean_spanwise_velocity = True``, each IMM iteration
additionally zeroes the perturbation bulk velocity in the spanwise
direction `$(-\sin\theta, 0, \cos\theta)$`, as sidewalls preventing
net spanwise momentum would, independently of ``driving``
(:func:`~dnsjax.geometries.wall_bounded.cartesian._apply_bulk_corrections`).
"""

from dataclasses import dataclass

from jax import Array

from ...geometries.wall_bounded.cartesian import (
    build_cartesian_stepper,
    fourier,
)
from ...parameters import params
from ...sharding import register_dataclass_pytree
from ._plane_shear import (  # noqa: F401 -- the IC hooks
    PlaneShearFlow,
    _get_driving_jit,
    _get_perturbation_energy_jit,
    _get_stats_jit,
    _streamwise_profile,
    init_localized_rolls,
    init_random_state,
)
from ._plane_shear import (
    frozen_profile_flow as _frozen_shear_flow,
)


@register_dataclass_pytree
@dataclass
class PlanePoiseuilleFlow(PlaneShearFlow):
    r"""Precomputed data for plane Poiseuille flow.

    Laminar constants for `$U_s = 1 - y^2$` on `$[-1, 1]$`:

    - `$I_{\mathrm{lam}} = D_{\mathrm{lam}} = 4/(3\,Re)$`
    - `$E_{\mathrm{lam}} = 4/15$`
    - `$U_{b,\mathrm{lam}} = 2/3$`
    """

    E_lam: float = 4.0 / 15.0
    U_bulk_lam: float = 2.0 / 3.0

    def __post_init__(self) -> None:
        r"""Set `$I_{\mathrm{lam}}$` and build the base flow."""
        self.I_lam = 4.0 / (3.0 * params.phys.re)
        super().__post_init__()

    def profile(self) -> tuple[Array, Array]:
        """`$U_s = 1 - y^2$` and its derivative."""
        return 1.0 - self.ys**2, -2.0 * self.ys

    def energy_rates(
        self, shear: Array, bulk: Array
    ) -> tuple[Array | float, Array | float]:
        r"""The driving force's extra work, and the cross dissipation.

        `$I = \langle (\mathbf{u}' + \mathbf{U}) \cdot
        (-\Pi_\mathrm{tot}\,\hat{\mathbf{s}}) \rangle
        = -\Pi_\mathrm{tot}\,U_{b,\mathrm{tot}}$`, the driving force
        `$-\Pi$` being the negative of the mean pressure gradient
        (:mod:`dnsjax.ic.mean_mode`).  With `$-\nabla^2 U = 2$`,
        constant, the cross enstrophy is
        `$\langle \boldsymbol{\omega}_U \cdot \boldsymbol{\omega}'
        \rangle = 2\,U'_{b,s}$`, so the cross term of `$D$` is
        `$4\,U'_{b,s}/Re$`.

        Under ``constant_bulk_velocity`` the driving work is the whole of
        `$I - I_\mathrm{lam}$`.  The **exact** input rate is
        `$-U_{b,\mathrm{lam}}\Pi$`, with `$-\Pi$` the force the corrector
        applied (``stats.dat``'s ``-dPds'``); this state-only function
        cannot see that force, so it estimates `$\Pi$` from the wall shear,
        low by `$\mathrm{bulk}(\bar N_s)$`: zero continuously, a wall-normal
        truncation residual discretely, and convergent.

        Substituting the exact value makes `$dE/dt = I - D$` close **worse**
        (measured: ``tests/test_energy_budget.py``'s
        ``_check_applied_vs_inferred``), because the two-term form omits the
        discrete `$\langle u\cdot N(u)\rangle$`, zero continuously, whose
        dominant part is `$-U_b\,\mathrm{bulk}(\bar N_s)$`; the estimate's
        error is that quantity with the opposite sign, so it absorbs the
        omission.  `$I$` is therefore the budget-consistent input rate, not
        the applied power; the two converge.
        """
        Re = params.phys.re
        # CPG: I - I_lam = (2/Re) * Ub'_s
        # CBV: I - I_lam = -U_bulk_lam * Pi, with Pi the perturbation
        # mean pressure gradient dP/ds (the force being -Pi).
        dpds_pert = (shear[1] - shear[0]) / (2 * Re)
        is_cbv = params.phys.driving == "constant_bulk_velocity"
        change = -self.U_bulk_lam * dpds_pert if is_cbv else 2 * bulk / Re
        return change, 4 * bulk / Re


flow: PlanePoiseuilleFlow = PlanePoiseuilleFlow()

(
    init_state,
    predict_and_fully_correct,
    predict_and_fully_correct_measured,
    step_cnab2,
    step_cnab2_measured,
    set_dt,
    reset_ab2_kappa,
) = build_cartesian_stepper(flow)

# No basis pair (FlowSpec): the state is physical `(u, v, w)` under
# either ``res.consistent_imm`` formulation, the default's evolved
# scalars never leaving ``cartesian._imm_iteration_vw``.


def frozen_profile_flow(us: Array) -> PlaneShearFlow:
    r"""Flow linearized around a streamwise profile `$U_s(y)$`.

    The transient-growth hook; see
    :func:`~dnsjax.flows.wall_bounded._plane_shear.frozen_profile_flow`.
    """
    return _frozen_shear_flow(flow, us)


def get_stats(state: Array) -> dict[str, Array]:
    """The ``stats.dat`` columns of *state*."""
    return _get_stats_jit(state, fourier, flow)


def get_streamwise_profile(state: Array) -> Array:
    """The total mean streamwise velocity, for ``profile.dat``."""
    return _streamwise_profile(state, flow)


def get_perturbation_energy(state: Array) -> Array:
    """Perturbation kinetic energy E' (for the laminarization check)."""
    return _get_perturbation_energy_jit(state, fourier, flow)


def get_driving(state: Array) -> dict[str, Array]:
    """Applied mean-mode driving (:class:`~dnsjax.flow_spec.FlowSpec`)."""
    return _get_driving_jit(state, flow)
