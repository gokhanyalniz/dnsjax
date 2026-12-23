r"""The legacy primitive pass's part common to the pipe and the annulus.

Both geometries solve `$(u_z, u_+, u_-)$` against a pressure Poisson
problem when ``res.consistent_imm`` is off (:mod:`._cylindrical_primitive_imm`,
:mod:`._annular_primitive_imm`).  In the spin components
`$u_\pm = u_r \pm i u_\theta$` their equations have the same terms, so
this module holds what follows from those alone: the effective azimuthal
numbers (:func:`spin_meff2`), the divergence (:func:`spin_divergence`),
the Helmholtz stage under a given pressure (:func:`helmholtz_stage`), the
response to a wall pressure (:func:`wall_pressure_response`) and the
mean mode's vanishing `$u_r$` (:func:`remove_mean_radial`).

What differs stays in the two modules and reaches these functions as
arguments: the walls (one or two rows) and the radial derivatives, which
the pipe takes with its parity at the axis.  Like them, this module is
imported only when the flag is off.
"""

from jax import Array
from jax import numpy as jnp

from ...parameters import derived_params, params


def spin_meff2(m: Array) -> tuple[Array, Array, Array]:
    r"""`$m_{\mathrm{eff}}^2$` of `$(u_+, u_-, u_z)$`.

    The Laplacian of each is `$D_2 + (1/r) D_1 -
    m_{\mathrm{eff}}^2/r^2 - k_z^2$`, with `$(m + 1)^2$`,
    `$(m - 1)^2$` and `$m^2$`.
    """
    return (m + 1) ** 2, (m - 1) ** 2, m**2


def zero_walls(field: Array, walls: tuple[int, ...], axis: int = 0) -> Array:
    """*field* with the rows *walls* of its radial *axis* set to zero."""
    for row in walls:
        index = [slice(None)] * field.ndim
        index[axis] = row
        field = field.at[tuple(index)].set(0.0)
    return field


def remove_mean_radial(
    plus: Array, minus: Array, is_mean: Array
) -> tuple[Array, Array]:
    r"""`$(u_+, u_-)$` with `$u_r = 0$` at the mean mode.

    Continuity, `$(1/r)\,\partial_r (r u_r) = 0$`, and no-slip leave no
    mean radial velocity; the `$u_\theta$` part, half the difference, is
    kept.
    """
    radial = jnp.where(is_mean, (plus + minus) / 2, 0.0)
    return plus - radial, minus - radial


def spin_divergence(
    d1_plus: Array,
    d1_minus: Array,
    vector: Array,
    fourier_: object,
    inv_r: Array,
) -> Array:
    r"""Divergence of *vector* `$= (a_z, a_+, a_-)$`.

    .. math::
        \nabla\!\cdot\!\mathbf{a}
        = \frac{D_1 a_+ + (m+1)/r\;a_+}{2}
        + \frac{D_1 a_- + (1-m)/r\;a_-}{2}
        + ik_z\,a_z

    from the radial derivatives *d1_plus*, *d1_minus* of the two spin
    components; *inv_r* has the shape ``(Nr, 1, 1)``.

    ``dnsjax.analysis`` mirrors this operator in physical components;
    changing it here means changing ``snapshot_ops.divergence`` and the
    transcription in ``tests/_snapshot_export.py``
    (``solver_divergence``), which pins the two together.
    """
    a_z, a_plus, a_minus = vector
    m = fourier_.m
    return (
        (d1_plus + (m + 1) * inv_r * a_plus) / 2
        + (d1_minus + (1 - m) * inv_r * a_minus) / 2
        + 1j * fourier_.kz * a_z
    )


def wall_pressure_response(
    p: Array,
    D1_p: Array,
    flow_: object,
    fourier_: object,
    walls: tuple[int, ...],
) -> tuple[Array, Array, Array]:
    r"""The velocity one implicit step makes of a pressure *p*.

    `$H_{k,\pm} v_\pm = -(D_1 p \mp (m/r)\,p)$` and
    `$H_{k,z}\,q_z = p$`, zero at the *walls*, with `$v_r = 0$` at the
    mean mode: the pressure's axial velocity is `$-ik_z q_z$`.  *p*, its
    radial derivative *D1_p* and the three results are in the mode-outer
    set-up layout ``(Nm, Nkz, Nr)``.
    """
    m_over_r = fourier_.m[0, ..., None] * flow_.inv_r  # (Nm, 1, Nr)
    rhs = jnp.stack([-(D1_p - m_over_r * p), -(D1_p + m_over_r * p), p])
    rhs = zero_walls(rhs, walls, axis=-1)
    v_plus, v_minus, q_z = flow_.Hk_op.solve(
        rhs.transpose(0, 3, 1, 2)
    ).transpose(0, 2, 3, 1)
    is_mean = fourier_.mean_mask[0, ..., None]  # (Nm, Nkz, 1)
    return *remove_mean_radial(v_plus, v_minus, is_mean), q_z


def helmholtz_stage(
    velocity_n: Array,
    Abase_velocity_n: Array,
    pressure: Array,
    D1_pressure: Array,
    nonlin_n: Array,
    nonlin_j: Array,
    flow_: object,
    fourier_: object,
    walls: tuple[int, ...],
) -> tuple[Array, Array, Array]:
    r"""`$(u_+, u_-, u_z)$` of the implicit step under *pressure*.

    Per component, with `$L$` its Laplacian (:func:`spin_meff2`) and
    `$c$` the implicitness,

    .. math::
        H_k\,u = \Bigl[\tfrac{1}{\Delta t} + (1-c)\,\nu L\Bigr] u^n
        - \nabla p + c\,N^j + (1-c)\,N^n ,

    where `$(\nabla p)_\pm = D_1 p \mp (m/r)\,p$` and
    `$(\nabla p)_z = ik_z\,p$`.  The *walls* rows are zero (no-slip),
    and so is `$u_r$` at the mean mode: there `$H_{k,+} = H_{k,-}$`, so
    a right-hand side without a radial part gives none.

    *velocity_n* and *Abase_velocity_n*
    (`$= (D_2 + (1/r) D_1)\,u^n$`) are ``(Nr, 3, Nm, Nkz)`` stacks in
    the order `$(+, -, z)$`: y-leading, so that the caller's matvec and
    the solve here (``component_axis=1``) need no transpose.  The
    nonlinear terms keep the state's order `$(z, +, -)$`.
    """
    c = params.step.implicitness
    dt = flow_.dt
    nu = derived_params.nu  # solvent viscosity (update_parameters)

    # inv_r2 gets a trailing axis to broadcast over the component one;
    # kz2 / mean_mask are trailing-mode broadcasts (layout-invariant).
    inv_r2 = flow_.inv_r2[:, None, None, None]
    meff2 = jnp.stack(spin_meff2(fourier_.m), axis=1)
    laplacian = Abase_velocity_n - (meff2 * inv_r2 + fourier_.kz2) * velocity_n

    m_over_r = fourier_.m * flow_.inv_r[:, None, None]
    grad_p = jnp.stack(
        [
            D1_pressure - m_over_r * pressure,
            D1_pressure + m_over_r * pressure,
            1j * fourier_.kz * pressure,
        ],
        axis=1,
    )

    def spin_first(vector: Array) -> Array:
        return jnp.stack([vector[1], vector[2], vector[0]], axis=1)

    rhs = (
        (1.0 / dt) * velocity_n
        + (1.0 - c) * nu * laplacian
        - grad_p
        + c * spin_first(nonlin_j)
        + (1 - c) * spin_first(nonlin_n)
    )
    rhs = zero_walls(rhs, walls)
    plus, minus = remove_mean_radial(rhs[:, 0], rhs[:, 1], fourier_.mean_mask)
    rhs = rhs.at[:, 0].set(plus).at[:, 1].set(minus)

    solution = flow_.Hk_op.solve(rhs, component_axis=1)
    return solution[:, 0], solution[:, 1], solution[:, 2]
