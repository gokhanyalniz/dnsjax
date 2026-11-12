r"""Perturbation nonlinear term (rotational form).

The nonlinear term uses the *rotational form* of the
perturbation Navier--Stokes equation around a base flow
`$\mathbf{U}$`:

.. math::

    \mathrm{NL} = \mathbf{u}' \times \boldsymbol{\omega}' +
    \mathbf{u}' \times \nabla \times \mathbf{U} +
    \mathbf{U} \times \boldsymbol{\omega}'

where `$\mathbf{u}'$` is the perturbation velocity and
`$\boldsymbol{\omega}' = \nabla \times \mathbf{u}'$`.
The three terms arise from expanding
`$(\mathbf{u}' + \mathbf{U}) \times \nabla \times
(\mathbf{u}' + \mathbf{U})$` and subtracting the base-flow
self-interaction `$\mathbf{U} \times \nabla \times \mathbf{U}
= \nabla(|\mathbf{U}|^2/2)$`, which is a pure gradient
absorbed by the pressure.  The two base-flow terms carry a gradient
too, `$\nabla(\mathbf{U}\cdot\mathbf{u}')$`; on a wall-bounded grid its
wall-normal part is formed by the finite-difference product rule, so
it is a discrete gradient only to that rule's truncation error (the
:mod:`dnsjax.geometries.wall_bounded._base` Design notes, "The
base-flow coupling's gradient part").

The transforms (``spec_to_phys``, ``phys_to_spec``) and the
``curl`` operator are provided as callables so that this module
works with both 3D FFTs (triply-periodic flows) and 2D FFTs
(wall-bounded flows).

Incompressibility is *not* enforced here: the triply-periodic
geometry projects algebraically (:mod:`dnsjax.geometries.triply_periodic`),
and each wall-bounded geometry enforces it in its influence-matrix
pass (``_imm_iteration``), which by default carries no pressure at all.
"""

from collections.abc import Callable

from jax import Array
from jax import numpy as jnp

from .fft import chunked_transform


def _fused_nonlinear(
    u: Array,
    omega: Array,
    U: Array,
    curl_U: Array,
) -> Array:
    r"""Compute the three perturbation cross-product terms.

    Fuses the three terms of `$\mathrm{NL}$` (module docstring) into a
    single ``jnp.array`` expression per output component, eliminating
    intermediate concatenation and scatter kernels.

    Parameters
    ----------
    u:
        Perturbation velocity in physical space, ``(3, ...)``.
    omega:
        Perturbation vorticity in physical space, ``(3, ...)``.
    U:
        Base-flow velocity in physical space, ``(3, ny, 1, 1)``.
    curl_U:
        `$\nabla \times \mathbf{U}$`, ``(3, ny, 1, 1)``.

    Returns
    -------
    :
        Nonlinear term in physical space, ``(3, ...)``.
    """
    u0, u1, u2 = u[0], u[1], u[2]
    w0, w1, w2 = omega[0], omega[1], omega[2]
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
    base_flow: Array,
    curl_base_flow: Array,
    spec_to_phys_fn: Callable[[Array], Array],
    phys_to_spec_fn: Callable[[Array], Array],
    curl_fn: Callable[[Array], Array],
    measure_fn: Callable[[Array, Array], dict[str, Array]] | None = None,
    extra_spec_fn: Callable[[Array], Array] | None = None,
    to_physical_fn: Callable[[Array, Array], tuple[Array, Array]]
    | None = None,
    metric_rhs_fn: Callable[[Array, Array, Array], Array] | None = None,
) -> Array | tuple[Array, dict[str, Array]]:
    r"""Compute the perturbation nonlinear term in spectral space.

    Evaluates the three cross-product contributions in physical
    space on the dealiased (3/2-oversampled) grid and transforms
    the result back to spectral space.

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
        Base-flow velocity `$\mathbf{U}$` in physical space,
        shape ``(3, ny_phys, 1, 1)`` where ``ny_phys`` is
        ``ny_padded`` (periodic) or ``ny + ny_y_pad``
        (wall-bounded).
    curl_base_flow:
        `$\nabla \times \mathbf{U}$` in physical space,
        same shape.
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
    )
    if metric_rhs_fn is not None:
        nonlin_phys = metric_rhs_fn(
            nonlin_phys, raw_vorticity_phys, extra_phys
        )

    if measure_fn is None:
        return phys_to_spec_fn(nonlin_phys)
    measurements = measure_fn(velocity_phys, vorticity_phys)
    return phys_to_spec_fn(nonlin_phys), measurements
