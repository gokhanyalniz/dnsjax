r"""Parameter spec for the curved (toroidal) pipe.

Lengths are in pipe radii and the velocity unit is the straight pipe's
laminar centreline velocity, so ``phys.re`` is the same number
``pipe`` carries and `$\kappa \to 0$` reproduces it exactly.  The
default ``phys.driving = "constant_bulk_velocity"`` holds the mass flux
at that laminar value, which makes ``phys.re`` the literature Reynolds
number `$\mathrm{Re} = U_b d/\nu$` of the toroidal-pipe work, with
Dean number `$\mathrm{De} = \mathrm{Re}\sqrt{\kappa}$`.  Under a
constant pressure gradient it is instead the *nominal* Reynolds number
of the same driving, and the realized bulk is lower by the Dean friction
increase: less than half at the defaults (Design notes: "The default
driving").

Defaults: the curvature `$\kappa = 0.055$` (`$R_c/a = 18.2$`) of
Webster & Humphrey's coil, a Reynolds number of 5480 at which they
report travelling waves (`$\mathrm{De} = 1285$`), and a streamwise box
of one measured wavelength.  Their computation fixes the pressure
gradient instead of the flux, and reflects half of the cross-section at
the midplane, about which their runs of the whole section were
symmetric; this solver imposes no such symmetry.  The complete torus is
`$L_s = 2\pi/\kappa \approx 114.2$`.
"""

from math import pi

from dnsjax.flow_spec import DeferredSpec, FieldSpec, FlowSpec
from dnsjax.flows.wall_bounded.specs._family import (
    CYLINDRICAL_GRIDS,
    DEFERRED_LOWRES_PRESSURE,
    DEFERRED_MEAN_FLOW,
    DEFERRED_TILT,
    cyl_annular_fields,
    wall_fields,
)

#: One measured travelling-wave wavelength in pipe radii: 19 degrees
#: of toroidal angle at `$R_c/a = 18.2$` (Webster & Humphrey, *Phys.
#: Fluids* **9**, 407 (1997), Table I, Re = 5480).
WH_BOX: float = 6.04

#: The azimuthal wedge is unavailable: `$h = 1 + \kappa r\cos\theta$`
#: breaks the discrete `$\theta \to \theta + 2\pi/m_0$` symmetry the
#: wedge assumes, and the metric couples `$m \to m \pm 1$`, which is
#: not a sublattice of `$m_0\mathbb{Z}$` for `$m_0 > 1$`.
_ALIAS_FIELDS = tuple(
    f
    for f in cyl_annular_fields(axial_default=WH_BOX)
    if f.key != ("geo", "m0")
)

#: The split corrector and the implicit mean coupling are both read
#: through ``_l_bf``, which the curved pipe cannot form without an
#: FFT-free `$1/h$` (``DEFERRED_SPLIT``), so neither is offered and
#: ``_l_bf`` is never called.
_DEFERRED_STEP = {
    ("step", "split_corrector"),
    ("step", "implicit_mean_coupling"),
}
_WALL_FIELDS = tuple(
    f
    for f in wall_fields(0.5, CYLINDRICAL_GRIDS)
    if f.key not in _DEFERRED_STEP
)

DEFERRED_SPLIT = DeferredSpec(
    "step",
    "split_corrector",
    "step.split_corrector is not implemented yet for curved-pipe: it "
    "iterates the FFT-free linear coupling _l_bf, which this flow "
    "cannot form without dividing by the metric in spectral space.",
)
DEFERRED_MEAN_COUPLING = DeferredSpec(
    "step",
    "implicit_mean_coupling",
    "step.implicit_mean_coupling is not implemented yet for "
    "curved-pipe: it is read only through _l_bf, which this flow does "
    "not form (see step.split_corrector).",
)


def _derive(params, derived, user_set) -> None:
    # Full circle: the wedge is unavailable (``_ALIAS_FIELDS``).
    params.geo.lz = 2 * pi
    derived.volume_fac = 0.5  # int_0^1 r dr


#: From this curvature on the corrector is too slow for the default
#: ``step.max_corrector_iterations``, and from 0.4 on it diverges (the
#: ``cylindrical_curved`` Design notes, "The corrector's contraction").
SLOW_CURVATURE: float = 0.36


def _validate(params, derived) -> None:
    kappa = params.geo.curvature
    if not kappa < 1.0:
        raise ValueError(
            f"geo.curvature = {kappa} must be below 1 "
            "(R_c > a): the metric h = 1 + kappa r cos(theta) vanishes "
            "on the inner wall at kappa = 1."
        )
    if kappa >= SLOW_CURVATURE:
        print(
            f"[curved-pipe] geo.curvature = {kappa:g}: the corrector "
            "reads the curvature terms on its iterate, which converges "
            f"slowly from about kappa = {SLOW_CURVATURE:g} and not at all "
            "from about 0.4.  Expect steps that miss "
            "step.corrector_tolerance at the default "
            "step.max_corrector_iterations, which stops the run."
        )
    if params.phys.curvature_padding and params.phys.oversampling_factor < 3:
        raise ValueError(
            "phys.curvature_padding extends the 3/2 rule to the 1/h^2 "
            "of the nonlinear term and needs phys.oversampling_factor "
            f">= 3 (got {params.phys.oversampling_factor}); set "
            "phys.curvature_padding = false to run below the 3/2 rule."
        )
    if params.step.scheme != "iterative-cn":
        raise ValueError(
            "curved-pipe requires step.scheme='iterative-cn' (got "
            f"{params.step.scheme!r}): the curvature terms in the "
            "continuity rows, like the pipe's two free wall values, "
            "must be read on the corrector iterate, and cnab2's "
            "FFT-free corrector would iterate the linear coupling "
            "_l_bf, which this flow cannot form without dividing by "
            "the metric in spectral space -- so both would be lagged "
            "across the time step (the instability in the "
            "_cylindrical_stepping Design notes, 'Wall differences on "
            "the iterate')."
        )
    if not params.res.consistent_imm:
        raise ValueError(
            "curved-pipe requires res.consistent_imm=True: the legacy "
            "primitive (v, p) influence-matrix path carries no "
            "curvature terms, and would step the straight-pipe "
            "equations without saying so."
        )


def _pad(padded, parameters) -> None:
    r"""Raise the curved pipe's ``nz_padded`` to `$3M + J(\kappa)$`.

    `$M$` is the largest stored azimuthal wavenumber and `$J$` the
    pad :func:`dnsjax_lab.harmonics.curvature_dealiasing_pad` returns
    for ``geo.curvature`` at the working precision's unit roundoff,
    so the `$1/h^2$` in the nonlinear term aliases below roundoff
    at any resolution.  A larger natural size (a higher
    ``oversampling_factor``) is kept.  Appends the startup note
    either way, so an active pad is always reported.  The spec's
    ``pad`` hook: a no-op unless ``phys.curvature_padding``.
    """
    if not parameters.phys.curvature_padding:
        return
    from dnsjax_lab.harmonics import curvature_dealiasing_pad

    kappa = parameters.geo.curvature
    double = parameters.res.double_precision
    j_pad = curvature_dealiasing_pad(kappa, 2.0**-53 if double else 2.0**-24)
    m_top = parameters.res.nz // 2 - 1
    target = 3 * m_top + j_pad
    natural = padded.nz_padded
    if target > natural:
        change = f"raised from {natural} to {target} = 3M + J"
        padded.nz_padded = target
    else:
        change = f"kept at {natural} (at least 3M + J = {target})"
    padded.notes.append(
        f"Curvature padding: the azimuthal dealiasing grid "
        f"(nz_padded) is {change}, with M = {m_top} the largest "
        f"stored azimuthal wavenumber and J = {j_pad} at kappa = "
        f"{kappa:g}.  The curved pipe's nonlinear term carries 1/h^2, "
        f"h = 1 + kappa r cos(theta), whose harmonics never end, so "
        f"the 3/2 rule alone leaves them aliased; the J points put "
        f"that aliasing below "
        f"{'double' if double else 'single'}-precision roundoff at "
        f"any resolution.  Turn off with phys.curvature_padding = "
        f"false (CLI: --phys.curvature_padding False)."
    )


def _rehydrate(sections: dict) -> None:
    sections.setdefault("geo", {})["lz"] = 2 * pi


SPEC = FlowSpec(
    system="curved-pipe",
    geometry="cylindrical",
    summary="pressure/bulk-driven toroidal (curved) pipe",
    flow_module="dnsjax_lab.flows.wall_bounded.curved_pipe",
    # The streamwise direction is the centreline arclength s of a bent
    # pipe, not a straight axis, with the toroidal metric as its scale
    # factor.  The stored components are the physical ones, as
    # everywhere else: the solver's carried h u_s is undone at the basis
    # boundary.
    components=("u_s", "u_r", "u_theta"),
    axis_names=("r", "theta", "s"),
    analysis_metric="dnsjax_lab.analysis.toroidal:metric",
    total_field=True,
    fields=(
        *_WALL_FIELDS,
        *_ALIAS_FIELDS,
        FieldSpec(
            "geo",
            "curvature",
            description=(
                "Dimensionless centreline curvature kappa = a/R_c "
                "(0 is the straight pipe)."
            ),
            default=0.055,
        ),
        FieldSpec("phys", "re", default=5480.0),
        FieldSpec("phys", "driving", default="constant_bulk_velocity"),
        FieldSpec("phys", "curvature_padding", default=True),
    ),
    deferred=(
        DEFERRED_TILT,
        DEFERRED_MEAN_FLOW,
        DEFERRED_LOWRES_PRESSURE,
        DEFERRED_SPLIT,
        DEFERRED_MEAN_COUPLING,
    ),
    grid_type_default="half-cgl",
    derive=_derive,
    validate=_validate,
    rehydrate=_rehydrate,
    pad=_pad,
)
