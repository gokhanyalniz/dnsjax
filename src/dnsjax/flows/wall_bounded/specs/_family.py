r"""Shared spec fragments and derive math for the wall-bounded flows.

Field fragments (tuples of :class:`~dnsjax.flow_spec.FieldSpec`) are
composed by the per-flow spec modules in this package; the derive
helpers hold the parameter math the family shares.  Everything here is
JAX-free and never imports :mod:`dnsjax.parameters` (hooks receive the
live ``params`` / ``derived_params`` objects as arguments).
"""

from math import pi
from typing import Any

from ....flow_spec import UNSET, DeferredSpec, FieldSpec

# ── Field fragments ──────────────────────────────────────────────

#: Grid choices per family (the cylindrical names make the rigged /
#: half character explicit; see the ``Geometry`` docstring).
CARTESIAN_ANNULAR_GRIDS: tuple[str, ...] = ("cgl", "tanh")
CYLINDRICAL_GRIDS: tuple[str, ...] = ("half-cgl", "rigged-cgl", "half-tanh")


def wall_fields(
    u_grid_default: float, grid_choices: tuple[str, ...]
) -> tuple[FieldSpec, ...]:
    """Fields shared by every wall-bounded flow.

    ``u_grid_default`` is the flow's laminar bulk velocity in the grid
    direction (materialized when no layer sets ``phys.u_grid``);
    ``grid_choices`` the family's valid ``geo.grid_type`` values (the
    first entry is only the *scheme-independent* default -- the
    resolved default comes from ``FlowSpec.grid_type_default``).

    ``res.consistent_imm`` is offered by every wall-bounded flow (and
    defaults on for all of them): it reformulates the implicit step
    rather than swapping an operator, so it needs nothing
    family-specific.

    The two wall-normal random-IC knobs
    (``init.random_wall_smoothness`` / ``random_wall_confinement``) are
    here rather than in ``GLOBAL_FIELDS`` because they name a *wall*:
    the triply-periodic family has neither a wall-normal filter nor a
    wall window, and carries its third direction on the shared
    ``init.random_smoothness`` instead
    (:mod:`dnsjax.ic.random_field`).
    """
    cylindrical = grid_choices == CYLINDRICAL_GRIDS
    if cylindrical:
        grid_desc = (
            "Radial grid: 'half-cgl' (iterative-cn default), "
            "'rigged-cgl' (cnab2 default; twice the innermost radius), "
            "or 'half-tanh' (outer-wall clustered)."
        )
    else:
        grid_desc = (
            "Wall-normal grid: 'cgl' (Chebyshev-Gauss-Lobatto, the "
            "default) or 'tanh' (grid_stretch-controlled wall "
            "clustering; take res.fd_order 6 above about 160 points, "
            "docs/numerics.md)."
        )
    return (
        FieldSpec("phys", "u_grid", default=u_grid_default),
        FieldSpec("res", "fd_order"),
        FieldSpec("res", "consistent_imm"),
        FieldSpec("geo", "wall_grid"),
        FieldSpec(
            "geo",
            "grid_type",
            description=grid_desc,
            choices=grid_choices,
        ),
        FieldSpec("geo", "grid_stretch"),
        FieldSpec("init", "random_wall_smoothness"),
        FieldSpec("init", "random_wall_confinement"),
        FieldSpec("step", "implicit_mean_coupling"),
        FieldSpec("step", "split_corrector"),
        FieldSpec("solver", "backend"),
        FieldSpec("solver", "wall_normal_matvec"),
        FieldSpec("solver", "gpu_kernel"),
        FieldSpec("solver", "stability_tol"),
    )


def cartesian_fields() -> tuple[FieldSpec, ...]:
    """Cartesian (plane-channel) domain and physics fields."""
    return (
        FieldSpec("geo", "lx"),
        FieldSpec("geo", "lz"),
        FieldSpec("geo", "tilt_degree"),
        FieldSpec("solver", "tile_kz"),
        FieldSpec("solver", "tile_kx"),
        FieldSpec("res", "nx"),
        FieldSpec("res", "ny"),
        FieldSpec("res", "nz"),
        FieldSpec("phys", "re"),
        FieldSpec("phys", "block_mean_spanwise_velocity"),
        # Offered here and deferred everywhere else: only the Cartesian
        # flows have their (0, 0) conservation laws established
        # (:mod:`dnsjax.ic.mean_mode`).  Opt-in at the model default
        # (off), so every wall-bounded flow behaves the same out of the
        # box.
        FieldSpec("init", "random_mean_flow"),
        FieldSpec("lowres", "nx"),
        FieldSpec("lowres", "ny"),
        FieldSpec("lowres", "nz"),
        # The static pressure exists for these two flows only
        # (``geometries/wall_bounded/_cartesian_pressure.py``), so it
        # is offered here, opt-in at the model default (off), and
        # deferred everywhere else.
        FieldSpec("lowres", "pressure"),
    )


def cyl_annular_fields(axial_default: Any = UNSET) -> tuple[FieldSpec, ...]:
    """Cylindrical/annular coordinate aliases + the azimuthal wedge.

    The user-facing names follow the geometry -- ``lz`` (axial length,
    internally ``geo.lx``), ``nz`` (axial modes, internally
    ``res.nx``), ``nr`` (radial points, internally ``res.ny``),
    ``ntheta`` (azimuthal modes, internally ``res.nz``), and the GPU
    kernel's tile of modes likewise -- while the code keeps its internal
    layout.  The azimuthal *extent* is not a
    free length: it is the wedge ``2*pi/m0`` (internal ``geo.lz``,
    derived).  ``axial_default`` overrides the axial-period default,
    for a flow whose natural period differs.
    """
    return (
        FieldSpec(
            "geo",
            "lx",
            public="lz",
            description="Axial period of the domain.",
            default=axial_default,
        ),
        FieldSpec(
            "res",
            "nx",
            public="nz",
            description=(
                "Axial Fourier modes (= physical grid points before "
                "dealiasing)."
            ),
        ),
        FieldSpec(
            "res",
            "ny",
            public="nr",
            description="Radial finite-difference grid points.",
        ),
        FieldSpec(
            "res",
            "nz",
            public="ntheta",
            description=(
                "Azimuthal Fourier modes over the wedge (= physical "
                "grid points before dealiasing)."
            ),
        ),
        FieldSpec("geo", "m0"),
        FieldSpec(
            "solver",
            "tile_kz",
            public="tile_ktheta",
            description=(
                "Azimuthal modes per program of the GPU kernel (a power "
                "of two; the default is tuned on an H100)."
            ),
        ),
        FieldSpec(
            "solver",
            "tile_kx",
            public="tile_kz",
            description=(
                "Axial modes per program of the GPU kernel, contiguous "
                "in memory (a power of two; the default is tuned on an "
                "H100)."
            ),
        ),
        # ``[lowres]`` names its counts like ``res`` does.
        FieldSpec(
            "lowres",
            "nx",
            public="nz",
            description=(
                "Axial Fourier modes the reduced snapshots keep (the "
                "highest dropped); unset = res.nz."
            ),
        ),
        FieldSpec(
            "lowres",
            "ny",
            public="nr",
            description=(
                "Radial points of the reduced snapshots' grid (same "
                "grid type, interpolated); unset = res.nr."
            ),
        ),
        FieldSpec(
            "lowres",
            "nz",
            public="ntheta",
            description=(
                "Azimuthal Fourier modes the reduced snapshots keep "
                "(the highest dropped); unset = res.ntheta."
            ),
        ),
    )


#: Deferred: only the Cartesian and triply-periodic geometries read
#: the tilt.
DEFERRED_TILT = DeferredSpec(
    "geo",
    "tilt_degree",
    "geo.tilt_degree (tilted driving) is not implemented yet for the "
    "cylindrical/annular geometries.",
)

#: Deferred: a (kx, kz) = (0, 0) perturbation has to respect the mean
#: mode's conservation laws, and those are only established for the
#: Cartesian flows (:mod:`dnsjax.ic.mean_mode`).
DEFERRED_MEAN_FLOW = DeferredSpec(
    "init",
    "random_mean_flow",
    "init.random_mean_flow (perturbing the kx = kz = 0 mean profile) "
    "is not implemented yet for this flow: only the Cartesian flows "
    "have their mean-mode conservation laws established, and the "
    "perturbation is conditioned on them (dnsjax.ic.mean_mode).",
)

#: Deferred: the reduced snapshots' static pressure needs a pressure
#: Poisson solve with the solver's own wall closure, which exists for
#: the Cartesian flows only (``_cartesian_pressure.py``).
DEFERRED_LOWRES_PRESSURE = DeferredSpec(
    "lowres",
    "pressure",
    "lowres.pressure (the static pressure in reduced-resolution "
    "snapshots) is not implemented yet for this flow: plane Couette and "
    "plane Poiseuille have it, and this flow writes the velocity alone.",
)

# ── Shared derive math ───────────────────────────────────────────


def cartesian_derive(params, derived, user_set) -> None:
    r"""Set the channel's volume factor, `$\int_{-1}^{1} dy = 2$`."""
    derived.volume_fac = 2


def annular_base_derive(params, derived) -> float:
    """Derive the annular geometry of every annular flow.

    Validates the radius ratio ``eta``, derives the dimensionless radii
    on the unit gap, forces the azimuthal wedge extent ``lz = 2*pi/m0``,
    and sets the area normalization.  Returns ``eta``.
    """
    eta = params.geo.eta
    if eta is None:
        raise ValueError(
            f"{params.phys.system} requires geo.eta (radius ratio r1/r2)"
        )
    r1 = eta / (1 - eta)
    r2 = 1 / (1 - eta)
    derived.r_inner = r1
    derived.r_outer = r2
    # The azimuthal modes are the integer multiples m = m0 * harmonic
    # over the wedge (m0 = 1 is the full circle); see ``geo.m0``.
    params.geo.lz = 2 * pi / params.geo.m0
    derived.volume_fac = (r2**2 - r1**2) / 2  # int_{r1}^{r2} r dr
    return eta


def circular_couette_derive(params, derived, eta: float) -> None:
    r"""Circular-Couette base flow `$U_\theta = A_0 r + B_0/r$`.

    Validates the ``(re1, re2)`` control parameters, sets the
    reference Reynolds number ``params.phys.re = Re_ref`` (so every
    downstream ``1/re`` viscous/IMM/stats path is reused unchanged),
    and derives the gap-scaled coefficients ``ccf_A``/``ccf_B``.
    """
    system = params.phys.system
    re1, re2 = params.phys.re1, params.phys.re2
    if re1 is None or re2 is None:
        raise ValueError(f"{system} requires phys.re1 and phys.re2")
    if re1 < 0:
        raise ValueError(f"{system}: re1 must be >= 0 (sign convention)")
    if re1 > 0:
        re_ref = re1  # Case 1: inner-driven
    elif re2 > 0:
        re_ref = re2  # Case 2: outer-driven (re1 == 0)
    else:
        raise ValueError(
            f"{system} needs re1 > 0, or re1 == 0 and re2 > 0 "
            f"(got re1={re1}, re2={re2})"
        )
    params.phys.re = re_ref
    #   A0 = (re2 - eta re1) / [(1+eta) Re_ref]
    #   B0 = eta (re1 - eta re2) / [(1+eta)(1-eta)^2 Re_ref]
    derived.ccf_A = (re2 - eta * re1) / ((1 + eta) * re_ref)
    derived.ccf_B = (
        eta * (re1 - eta * re2) / ((1 + eta) * (1 - eta) ** 2 * re_ref)
    )


def wedge_rehydrate(sections: dict) -> None:
    """Fill the internal azimuthal extent ``geo.lz = 2*pi/m0``."""
    geo = sections.setdefault("geo", {})
    geo["lz"] = 2 * pi / geo.get("m0", 1)


def circular_couette_rehydrate(sections: dict) -> None:
    """Fill the derived reference ``phys.re`` from ``(re1, re2)``."""
    phys = sections.setdefault("phys", {})
    re1, re2 = phys.get("re1"), phys.get("re2")
    if re1 is not None and re1 > 0:
        phys["re"] = re1
    elif re2 is not None:
        phys["re"] = re2
