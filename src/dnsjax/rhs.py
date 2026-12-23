r"""Perturbation nonlinear term (rotational form).

:func:`get_nonlin` forms the self-advection of the perturbation
`$\mathbf{u}'$` in the *rotational form*,
`$\mathbf{u}' \times \boldsymbol{\omega}'$` with
`$\boldsymbol{\omega}' = \nabla \times \mathbf{u}'$`, and, given a base
flow `$\mathbf{U}$`, its two linear coupling terms in the same form:

.. math::

    \mathrm{NL} = \mathbf{u}' \times \boldsymbol{\omega}' +
    \mathbf{u}' \times \nabla \times \mathbf{U} +
    \mathbf{U} \times \boldsymbol{\omega}'

The three terms arise from expanding
`$(\mathbf{u}' + \mathbf{U}) \times \nabla \times
(\mathbf{u}' + \mathbf{U})$` and subtracting the base-flow
self-interaction `$\mathbf{U} \times \nabla \times \mathbf{U}
= \nabla(|\mathbf{U}|^2/2) - (\mathbf{U}\cdot\nabla)\mathbf{U}$`, which
for a parallel profile is a pure gradient absorbed by the pressure: its
self-advection `$(\mathbf{U}\cdot\nabla)\mathbf{U}$` is zero for a
straight profile and the centripetal
`$-(U_\theta^2/r)\,\hat{\mathbf{e}}_r$` for an azimuthal one.  The
base-flow terms differ from the
convective coupling `$-(\mathbf{U}\cdot\nabla)\mathbf{u}' -
(\mathbf{u}'\cdot\nabla)\mathbf{U}$` by the gradient
`$\nabla(\mathbf{U}\cdot\mathbf{u}')$`, which the triply-periodic
family's Fourier `$y$` forms exactly, so its projection removes it.
That family passes its base flow.  A wall-bounded geometry passes
``None`` and adds the coupling itself, convectively: there the
wall-normal derivative is a finite difference, whose product rule
leaves a defect the pressure elimination does not remove (the
:mod:`dnsjax.geometries.wall_bounded._base` Design notes, "The
base-flow coupling's form").  The part of that coupling which
differentiates nothing, `$-(\mathbf{u}'\cdot\nabla)\mathbf{U}$` with a
curved geometry's metric term, is a wall-normal profile times a
component of `$\mathbf{u}'$`: it rides the physical product here
(*base_shear*), and the geometry adds the advection by the profile
spectrally.

The transforms (``spec_to_phys``, ``phys_to_spec``) and the
``curl`` operator are provided as callables so that this module
works with both 3D FFTs (triply-periodic flows) and 2D FFTs
(wall-bounded flows).

Incompressibility is *not* enforced here: the triply-periodic
geometry projects algebraically (:mod:`dnsjax.geometries.triply_periodic`),
and each wall-bounded geometry enforces it in its influence-matrix
pass (``_imm_iteration``), which by default carries no pressure at all.

Design notes
------------
Measurements and rejected alternatives: ``docs/design/time-stepping.md``.
"""

from collections.abc import Callable

from jax import Array
from jax import numpy as jnp

from .fft import chunked_transform


def _fused_nonlinear(
    u: Array,
    omega: Array,
    U: Array | None,
    curl_U: Array | None,
    base_shear: tuple[Array | None, Array | None, Array | None] | None = None,
) -> Array:
    r"""Compute the perturbation cross-product terms.

    Fuses the three terms of `$\mathrm{NL}$` (module docstring) into a
    single ``jnp.array`` expression per output component, eliminating
    intermediate concatenation and scatter kernels; without a base
    flow, the self-advection `$\mathbf{u}' \times \boldsymbol{\omega}'$`
    alone, plus `$(u_1 g_0,\ u_2 g_1,\ u_1 g_2)$` for the profiles
    `$g$` of *base_shear*.

    Parameters
    ----------
    u:
        Perturbation velocity in physical space, ``(3, ...)``.
    omega:
        Perturbation vorticity in physical space, ``(3, ...)``.
    U:
        Base-flow velocity in physical space, ``(3, ny, 1, 1)``, or
        ``None`` (no base-flow terms).
    curl_U:
        `$\nabla \times \mathbf{U}$`, ``(3, ny, 1, 1)``, or ``None``
        with *U*.
    base_shear:
        Three wall-normal profiles ``(ny, 1, 1)``, each or all ``None``
        (:func:`get_nonlin`); only without *U*.

    Returns
    -------
    :
        Nonlinear term in physical space, ``(3, ...)``.
    """
    u0, u1, u2 = u[0], u[1], u[2]
    w0, w1, w2 = omega[0], omega[1], omega[2]
    if (U is None) != (curl_U is None):
        raise ValueError("base_flow and curl_base_flow: both or neither")
    if U is not None and base_shear is not None:
        raise ValueError("base_shear: only without base_flow")
    if U is None:
        terms = [u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0]
        if base_shear is not None:
            terms = [
                term if g is None else term + v * g
                for term, g, v in zip(
                    terms, base_shear, (u1, u2, u1), strict=True
                )
            ]
        return jnp.array(terms)
    U0, U1, U2 = U[0], U[1], U[2]
    cU0, cU1, cU2 = curl_U[0], curl_U[1], curl_U[2]

    return jnp.array(
        [
            (u1 * w2 - u2 * w1) + (u1 * cU2 - u2 * cU1) + (U1 * w2 - U2 * w1),
            (u2 * w0 - u0 * w2) + (u2 * cU0 - u0 * cU2) + (U2 * w0 - U0 * w2),
            (u0 * w1 - u1 * w0) + (u0 * cU1 - u1 * cU0) + (U0 * w1 - U1 * w0),
        ]
    )


def get_nonlin(
    velocity_spec: Array,
    base_flow: Array | None,
    curl_base_flow: Array | None,
    spec_to_phys_fn: Callable[[Array], Array],
    phys_to_spec_fn: Callable[[Array], Array],
    curl_fn: Callable[[Array], Array],
    measure_fn: Callable[[Array, Array], dict[str, Array]] | None = None,
    extra_spec_fn: Callable[[Array], Array] | None = None,
    to_physical_fn: Callable[[Array, Array], tuple[Array, Array]]
    | None = None,
    metric_rhs_fn: Callable[[Array, Array, Array], Array] | None = None,
    base_shear: tuple[Array | None, Array | None, Array | None] | None = None,
) -> Array | tuple[Array, dict[str, Array]]:
    r"""Compute the perturbation nonlinear term in spectral space.

    Evaluates the cross-product contributions in physical space on the
    dealiased (3/2-oversampled) grid and transforms the result back to
    spectral space: all three with a base flow, the self-advection alone
    with ``None`` for both profiles (a wall-bounded geometry, which adds
    its base-flow coupling itself, the pointwise part through
    *base_shear*; module docstring).

    Cost: 6 inverse FFTs (3 velocity + 3 vorticity components, plus
    any *extra_spec_fn* fields) + 3 forward FFTs (nonlinear term
    components).

    As the single site where the physical-space fields exist, it also
    hosts the *measure_fn* hook for physical-space measurements
    (:mod:`dnsjax.measurements`): diagnostics computed here reuse the
    inverse FFTs already paid for by the nonlinear term.

    The 6-field batched inverse transform (plus its padded
    intermediate stage buffers) sets the transient memory peak of a
    Newtonian RHS evaluation; ``solver.rhs_transform_chunks`` caps it
    by splitting the batch (:func:`dnsjax.fft.chunked_transform`, the
    trade-off in the :mod:`dnsjax.fft` memory note; the default 1 keeps
    the single fused batch), while the forward transform of the 3
    outputs stays fused.  The knob matters most for a flow whose batch
    carries several times the velocity's fields (a carried tensor),
    where the batch dominates the step's peak.

    Parameters
    ----------
    velocity_spec:
        Perturbation velocity in spectral space,
        shape ``(3, *spec_shape)``.
    base_flow:
        Base-flow velocity `$\mathbf{U}$` in physical space, shape
        ``(3, ny_padded, 1, 1)``, or ``None`` for no base-flow terms.
    curl_base_flow:
        `$\nabla \times \mathbf{U}$` in physical space, the same
        shape, or ``None`` with *base_flow*.
    spec_to_phys_fn:
        Inverse FFT (spectral -> physical), vmapped over
        components.
    phys_to_spec_fn:
        Forward FFT (physical -> spectral), vmapped over
        components.
    curl_fn:
        Spectral curl operator
        ``velocity_spec -> curl_spec``, with wavenumbers
        already bound.
    measure_fn:
        Optional physical-space measurement callback
        ``(velocity_phys, vorticity_phys) -> dict`` of
        replicated scalars (static structure; see
        :mod:`dnsjax.measurements`).  The branch is resolved
        at trace time, so the unmeasured path is unchanged.
    extra_spec_fn:
        Optional ``vorticity_spec -> extra_spec``: further spectral
        fields to ride the same batched inverse transform, handed to
        *metric_rhs_fn* in physical space.  A metric geometry sends
        what its metric terms need this way, so they cost no transform
        of their own.
    to_physical_fn:
        Optional ``(velocity_phys, vorticity_phys) -> (velocity_phys,
        vorticity_phys)`` converting the *carried* components into the
        **physical** ones, applied before both the cross product and
        *measure_fn*.  A geometry whose state is metric-weighted
        (carrying `$h\,u_s$`, say) divides here, where the pointwise
        metric factor is free.
    metric_rhs_fn:
        Optional ``(nonlin_phys, vorticity_phys, extra_phys) ->
        nonlin_phys`` applied after the cross product, receiving the
        vorticity as it came out of the transform (**before**
        *to_physical_fn*).  It carries the weighting the geometry's own
        momentum equation puts on the RHS and any pointwise curvature
        remainder.
    base_shear:
        Optional profiles `$(g_0, g_1, g_2)$` on the padded wall-normal
        grid, shape ``(ny_padded, 1, 1)`` or ``None`` each: the cross
        product gains `$(u_1 g_0,\ u_2 g_1,\ u_1 g_2)$`, the part of a
        wall-bounded base-flow coupling that is pointwise in every
        direction (:func:`dnsjax.geometries.wall_bounded._base.base_shear`).
        A profile commutes with the wall-parallel transforms and their
        truncation, so the term is the spectral product to rounding and
        costs no pass over a field.  Only with ``None`` for *base_flow*.

    Returns
    -------
    :
        Nonlinear term in spectral space, shape
        ``(3, *spec_shape)``; with *measure_fn* set, the tuple
        ``(nonlinear term, measurements dict)``.
    """

    # Batch velocity (3) + vorticity (3) into one transform call
    # so that the FFT reshard happens once for all 6 fields
    # (``solver.rhs_transform_chunks > 1`` splits it to cap the
    # transform-stage transient).
    vorticity_spec = curl_fn(velocity_spec)
    batch = [velocity_spec, vorticity_spec]
    if extra_spec_fn is not None:
        batch.append(extra_spec_fn(vorticity_spec))
    combined_phys = chunked_transform(spec_to_phys_fn, jnp.concatenate(batch))
    velocity_phys = combined_phys[:3]
    vorticity_phys = combined_phys[3:6]
    extra_phys = combined_phys[6:] if extra_spec_fn is not None else None

    # The carried components may be metric-weighted; everything from
    # here to ``metric_rhs_fn`` -- the cross product, the CFL -- is on
    # the physical triad.  Both branches resolve at trace time.
    raw_vorticity_phys = vorticity_phys
    if to_physical_fn is not None:
        velocity_phys, vorticity_phys = to_physical_fn(
            velocity_phys, vorticity_phys
        )

    nonlin_phys = _fused_nonlinear(
        velocity_phys,
        vorticity_phys,
        base_flow,
        curl_base_flow,
        base_shear,
    )
    if metric_rhs_fn is not None:
        nonlin_phys = metric_rhs_fn(
            nonlin_phys, raw_vorticity_phys, extra_phys
        )

    if measure_fn is None:
        return phys_to_spec_fn(nonlin_phys)
    measurements = measure_fn(velocity_phys, vorticity_phys)
    return phys_to_spec_fn(nonlin_phys), measurements
