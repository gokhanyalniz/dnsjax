r"""Plane Couette flow: wall-bounded shear between two moving plates.

``PlaneCouetteFlow`` adds the base flow to
:class:`~dnsjax.geometries.wall_bounded.cartesian.CartesianFlow`, which
holds the geometry (wall-normal grid, FD matrices, influence-matrix
operators and iteration, solvers).  The module exports the flow-module
surface of :class:`~dnsjax.flow_spec.FlowSpec`, with the optional
``get_driving`` and the transient-growth hook ``frozen_profile_flow``.

The influence-matrix method enforces the no-slip wall BCs and the
*wall-row* divergence exactly at every time step; under the default
``res.consistent_imm`` the interior discrete divergence vanishes
algebraically too, leaving a truncation-level residual only on the
legacy primitive path.  No post-step projection is fused into the
stepper, as the triply-periodic geometry fuses one: a wall-bounded
state-side projection is unstable
(:func:`~dnsjax.geometries.wall_bounded.cartesian._imm_iteration_vw`).

Base flow
---------
`$U(y) = y$` on `$y \in [-1, 1]$`, the walls moving at `$\pm 1$`:

- `$dU_x/dy = 1$`
- `$\nabla \times \mathbf{U} = (0, 0, -1)$`
- `$\mathbf{U} \times \nabla \times \mathbf{U} = (0, y, 0)$`

Spanwise blocking
-----------------
With ``block_mean_spanwise_velocity = True``, each IMM iteration
zeroes the perturbation bulk velocity in the spanwise direction
`$(-\sin\theta, 0, \cos\theta)$`, as sidewalls preventing net
spanwise momentum would, independently of ``driving``
(:func:`~dnsjax.geometries.wall_bounded.cartesian._apply_bulk_corrections`).
"""

from dataclasses import dataclass

from jax import Array
from jax import numpy as jnp

from ...geometries.wall_bounded.cartesian import (
    build_cartesian_stepper,
    fourier,
)
from ...parameters import params
from ...sharding import register_dataclass_pytree, sharding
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
class PlaneCouetteFlow(PlaneShearFlow):
    r"""Precomputed data for plane Couette flow.

    Laminar constants for `$U_s = y$` on `$[-1, 1]$`:

    - `$I_{\mathrm{lam}} = D_{\mathrm{lam}} = 1/Re$`
    - `$E_{\mathrm{lam}} = 1/6$`
    - `$U_{b,\mathrm{lam}} = 0$`
    """

    E_lam: float = 1.0 / 6.0
    U_bulk_lam: float = 0.0

    def __post_init__(self) -> None:
        r"""Set `$I_{\mathrm{lam}}$` and build the base flow."""
        self.I_lam = 1.0 / params.phys.re
        super().__post_init__()

    def profile(self) -> tuple[Array, Array]:
        """`$U_s = y$` and its derivative."""
        dy_us = jnp.ones(params.res.ny, dtype=sharding.float_type)
        return self.ys.copy(), dy_us

    def energy_rates(
        self, shear: Array, bulk: Array
    ) -> tuple[Array | float, Array | float]:
        r"""The walls' extra work; no cross dissipation.

        `$I - I_{\mathrm{lam}} = (\partial_y u'_s|_{y=1}
        + \partial_y u'_s|_{y=-1}) / (2\,Re)$`, and
        `$\nabla^2 U = 0$` leaves no cross term in `$D$`.
        """
        return (shear[1] + shear[0]) / (2 * params.phys.re), 0.0


flow: PlaneCouetteFlow = PlaneCouetteFlow()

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
