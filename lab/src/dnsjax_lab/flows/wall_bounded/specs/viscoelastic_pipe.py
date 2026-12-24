r"""Parameter spec for viscoelastic (sPTT) pipe flow.

Lengths are in pipe radii (`$r \in (0, 1]$`) and the velocity unit is
the `$\epsilon = 0$` laminar centreline velocity, so the Newtonian and
Oldroyd-B limits both reduce to `$W = 1 - r^2$` -- the same convention
as :mod:`~dnsjax.flows.wall_bounded.pipe`.

The Reynolds number is **derived**, ``Re := Wi/El``: the elasticity
number `$\mathrm{El} = \mathrm{Wi}/\mathrm{Re}$` is a property of the
fluid and the geometry rather than of the flow rate, so it is the
control parameter, and `$\mathrm{Re}$` follows.  The defaults below put
that at `$\mathrm{Wi} = 20$`, `$\mathrm{El} = 0.02$`, hence
`$\mathrm{Re} = 1000$` -- the Newtonian pipe's own default Reynolds
number, in the elasto-inertial range.  (The annular sPTT flow defaults
to `$\mathrm{El} = 80$`, `$\mathrm{Re} \approx 1.3$` instead, for the
low-inertia, strongly elastic regime.)  To sweep `$\mathrm{Re}$` at
fixed `$\mathrm{Wi}$`, vary ``el``.

The rheology defaults ``beta = 0.8``, ``epsilon = 1e-3`` and
``kappa = 5e-5`` are those of Lellep, Linkmann & Morozov, *Proc. Natl.
Acad. Sci. USA* **121**, e2318851121 (2024), shared with
``viscoelastic-dean``.

The random start's velocity amplitude is 0.01, a tenth of the other
flows': at this Reynolds number and ``kappa`` a start of 0.03 or 0.1
loses the conformation's positive definiteness on the coarse grids
measured (``lab/docs/design/viscoelastic.md``, "The random start").
"""

from math import pi

from dnsjax.flow_spec import FieldSpec, FlowSpec
from dnsjax.flows.wall_bounded.specs._family import (
    CYLINDRICAL_GRIDS,
    DEFERRED_LOWRES_PRESSURE,
    DEFERRED_MEAN_FLOW,
    DEFERRED_TILT,
    cyl_annular_fields,
    wall_fields,
    wedge_rehydrate,
)
from dnsjax.flows.wall_bounded.specs.pipe import _grid_default, _validate


def _derive(params, derived, user_set) -> None:
    # The el/wi/beta/epsilon/kappa defaults are materialized generically
    # from the FieldSpec overrides before this hook runs.
    #
    # Azimuthal wedge extent (m0 = 1 is the full circle); the tensor
    # spin components ride the same physical wavenumbers
    # m = m0 * harmonic as the velocity u_pm (their spin shifts
    # m_eff = m + s are intrinsic, not harmonics), so the wedge -- and
    # the axis parity it sets -- works exactly as in the Newtonian pipe.
    params.geo.lz = 2 * pi / params.geo.m0
    derived.volume_fac = 0.5  # int_0^1 r dr
    # Re := Wi/El -- derived, not a user parameter here: any directly
    # assigned value is overwritten (resumed snapshots replay a
    # consistent value).
    params.phys.re = params.phys.wi / params.phys.el


#: The stored components: the velocity and the physical
#: conformation-tensor components (``FlowSpec.components``).  Shared by
#: both sPTT flows.
COMPONENTS: tuple[str, ...] = (
    "u_z",
    "u_r",
    "u_theta",
    "c_zz",
    "c_rz",
    "c_theta_z",
    "c_rr",
    "c_theta_theta",
    "c_r_theta",
)

#: Axis-parity class of each of :data:`COMPONENTS`: a component's class
#: is `$(-1)^{m+s}$`, `$s$` the number of its radial/azimuthal indices
#: (``FlowSpec.component_parity``).  Shared by both sPTT flows.
COMPONENT_PARITY: tuple[bool, ...] = (
    True,  # u_z
    False,  # u_r
    False,  # u_theta
    True,  # c_zz
    False,  # c_rz
    False,  # c_theta_z
    True,  # c_rr
    True,  # c_theta_theta
    True,  # c_r_theta
)


#: ``FlowSpec.positive_stats`` of both sPTT flows.
POSITIVE_STATS: dict[str, str] = {
    "c_eig_min": (
        "the conformation tensor is no longer positive definite.  The "
        "equations keep it so, so the run is under-resolved: refine the "
        "grid, raise phys.kappa or start from less noise "
        "(outs.conformation_eig_min = false drops this check)."
    ),
}


def solvent_viscosity(params) -> float:
    """The solvent's share ``beta/re`` of the viscosity.

    The spec's ``viscosity`` hook, shared by both sPTT flows: the
    velocity Laplacian carries the solvent alone, and the polymer
    stress the remaining ``(1-beta)/(re wi)``.
    """
    return params.phys.beta / params.phys.re


def rehydrate(sections: dict) -> None:
    """``FlowSpec.rehydrate`` of both sPTT flows: the wedge and ``re``."""
    wedge_rehydrate(sections)
    phys = sections.setdefault("phys", {})
    wi, el = phys.get("wi"), phys.get("el")
    if wi is not None and el is not None:
        phys["re"] = wi / el


SPEC = FlowSpec(
    system="viscoelastic-pipe",
    geometry="cylindrical",
    summary="viscoelastic (sPTT) pressure-driven circular pipe",
    flow_module="dnsjax_lab.flows.wall_bounded.viscoelastic_pipe",
    total_field=True,
    # 3 velocity + 6 symmetric conformation-tensor components.
    n_components=9,
    components=COMPONENTS,
    fields=(
        *wall_fields(0.5, CYLINDRICAL_GRIDS),
        *cyl_annular_fields(),
        # The module docstring's defaults (beta, epsilon, kappa: solvent
        # ratio 0.8, weak extensibility, a trace of artificial
        # conformation diffusion).
        FieldSpec("phys", "el", default=0.02),
        FieldSpec("phys", "wi", default=20.0),
        FieldSpec("phys", "beta", default=0.8),
        FieldSpec("phys", "epsilon", default=0.001),
        FieldSpec("phys", "kappa", default=5.0e-5),
        FieldSpec("init", "random_amplitude", default=0.01),
        FieldSpec("init", "random_conformation_amplitude"),
        FieldSpec("outs", "conformation_eig_min"),
    ),
    deferred=(DEFERRED_TILT, DEFERRED_MEAN_FLOW, DEFERRED_LOWRES_PRESSURE),
    grid_type_default=_grid_default,
    derive=_derive,
    validate=_validate,
    rehydrate=rehydrate,
    viscosity=solvent_viscosity,
    component_parity=COMPONENT_PARITY,
    positive_stats=POSITIVE_STATS,
)
