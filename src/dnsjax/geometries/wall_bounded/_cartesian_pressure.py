r"""Static pressure of a Cartesian wall-bounded field.

The default `$v$`-`$\omega_y$` step (``res.consistent_imm``) never forms
a pressure, and the legacy primitive step works with the
Crank-Nicolson-weighted head of its rotational self-advection,
`$p' + |\mathbf{u}'|^2/2$`.  This module is a diagnostic beside the
step: it recovers the instantaneous **static** pressure of a stored
field from the field alone, the one Navier-Stokes gives it: the
perturbation pressure `$p'$` of one state, which the reduced-resolution
snapshots of :mod:`dnsjax.lowres` store, or the difference pressure
`$\Delta p$` of two states (:func:`convective_nonlinear` with a
reference), which a lockstep two-state run takes.  Both solve the same
problem with a different source, which nothing below reads except as
a source.

Interior equation
-----------------
Take the divergence of the momentum equation; the field is solenoidal,
so per wall-parallel mode

.. math::
    (D_2 - k^2)\,\hat{p} = \widehat{\nabla\cdot\mathcal{N}}

on the **interior** rows, `$\mathcal{N}$` the nonlinear term as it
enters `$\partial_t\hat{\mathbf{u}}$` (the moving-frame term included).
The operator is
:func:`~dnsjax.geometries.wall_bounded.cartesian.build_poisson_operator`.
For a perturbation `$\mathbf{u}'$` about the laminar
`$\mathbf{U}_b(y)$`, :func:`convective_nonlinear` builds the
**convective** form

.. math::
    \mathcal{N} = -(\mathbf{u}\cdot\nabla)\mathbf{u}
    + (\mathbf{U}_b\cdot\nabla)\mathbf{U}_b ,

whose pressure is the static one directly.  The term the solver
integrates, its rotational self-advection `$\mathbf{u}'\times
\boldsymbol{\omega}'$` (:mod:`dnsjax.rhs`) beside the convective
base-flow coupling, would instead return the head
`$p' + |\mathbf{u}'|^2/2$`; the two differ by a gradient continuously
and by the FD product-rule error discretely.  The convective form is
the one used because its wall value is exact: every term of it carries
a velocity factor that no-slip kills, so `$\hat{\mathcal{N}}_y|_w =
0$` -- which is what the mean mode's zero Neumann row below assumes.
The solver's own term vanishes there for the same reason.

Wall condition: wall-normal momentum
------------------------------------
The two wall rows take the `$y$`-momentum equation at the wall, where
no-slip leaves `$\hat v = \partial_t\hat v = 0$`:

.. math::
    (D_1\hat{p})|_w = \hat{\mathcal{N}}_y|_w
    + Re^{-1}(D_2\hat{v})|_w .

It is the pressure's condition for **any** solenoidal no-slip field,
one that was only just set (a random start, a state to which a
perturbation was added) included.

The time step has another condition at the wall, and this one does not
replace it.  Its influence matrix imposes `$(D_1\hat v)|_w = 0$` on the
**new velocity**, adjusting velocity and pressure together
(:func:`~dnsjax.geometries.wall_bounded.cartesian._imm_iteration_vw`).
Here the velocity is given and only `$\hat p$` is free.  Continuity
could then be asked of the acceleration alone,
`$(D_1\,\partial_t\hat v)|_w = 0$`, which holds where the
wall-parallel acceleration `$\mathcal{N} - \nabla p +
Re^{-1}\nabla^2\mathbf{u}$` vanishes at the wall.  In a field the
dynamics produced it does, and the two conditions agree up to
truncation; a set field does not balance it, and its flow meets no-slip
through a wall layer of thickness `$\sqrt{t/Re}$`.  A wall-parallel
acceleration `$a$` left at the wall changes `$Re^{-1}D_2\hat v$` by
`$O(k a\sqrt{t/Re})$` across that layer, which vanishes as `$t \to
0^+$`, but the condition on the acceleration by `$O(k a)$` at once: its
pressure is off by `$O(1)$` until the layer has spread and the grid
resolves it (measured: Design notes, "The two wall conditions").  The
residual of the unused condition is a truncation diagnostic on a
developed field, which a consumer may report.

The mean mode
-------------
`$\hat v \equiv 0$` at `$(k_z, k_x) = (0,0)$` (continuity plus no-slip)
and `$k^2 = 0$` is the one singular system, so ``build_poisson_operator``
swaps that mode's upper Neumann row for a Dirichlet pin.  Its wall data
are zero in both rows: the lower one is the condition above, whose
right-hand side vanishes there, and the upper one the gauge
`$\hat p_{00} = 0$`.  Continuously the mean pressure is
`$\bar p'(y) = -\langle v'^2\rangle_{xz}(y)$` for a perturbation (the
mean `$y$`-momentum balance, and `$\langle v'^2\rangle = 0$` at both
walls).  The mean pressure *gradient* is not here: it is the driving,
a uniform body force, which ``stats.dat`` records.

Design notes
------------
**Cost.**  Resident for the run: one more factored operator, the size of
``flow.Lk_op``, so it is built only when something uses it.  Per sample,
:func:`static_pressure` takes 15 single-field transforms
(:func:`convective_nonlinear`) and one banded solve, a difference
pressure 30 transforms.  Their peak temporaries (``memory_analysis()`` of
the compiled program) are 13 and 16 padded physical components (11 and
17 at ``solver.rhs_transform_chunks = 3``), below the CPU time step's own
(22, or 20), so a ``[lowres]`` pressure sample does not set a CPU run's
peak.  A GPU schedules its own.

**The two wall conditions.**  The primitive influence-matrix step
(``res.consistent_imm = false``) forms a pressure, its head less
`$|\mathbf{u}'|^2/2$` being the static one of the step.  The largest
relative distance of the diagnostic from it, with each wall condition,
for plane Poiseuille flow at Re 1000 from a random start (12 x 12 modes, a
4 x 2 box, Crank-Nicolson at 1/2, the mean mode excluded):

=======  ============  =======  =============  ===========
`$N_y$`  `$\Delta t$`  t        continuity     momentum
=======  ============  =======  =============  ===========
49       0.002         0.002    0.89           2.1e-3
49       0.002         0.02     1.1            1.1e-2
49       0.002         0.4      3.5e-2         3.2e-3
49       0.05          0.05     1.2            2.5e-3
49       0.05          3        2.2e-2         1.8e-3
97       1e-5          1e-5     0.78           4.1e-4
97       0.002         0.002    0.31           1.7e-4
97       0.002         0.02     1.5e-2         2.7e-5
97       0.002         0.4      1.7e-5         1.6e-5
=======  ============  =======  =============  ===========

Momentum meets the step's pressure from the first step on, and is the
closer of the two at every time; the other condition (rejected) also
needs a second derivative of the pressure at the wall and two more
resident fields.  The default step forms no pressure to compare with.
"""

from __future__ import annotations

from dataclasses import dataclass

from jax import Array, jit, lax
from jax import numpy as jnp

from ...fft import chunked_transform
from ...parameters import params
from ...sharding import register_dataclass_pytree
from ...solvers import DenseJAXSolver, PerModeBandedPallasOperator
from ._base import (
    apply_y_matrix,
    extract_mean_mode,
    extract_mean_modes,
    frame_term,
    phys_to_spec,
    spec_to_phys,
)
from .cartesian import CartesianFlow, Fourier, build_poisson_operator

#: The wall condition of every pressure solved here, as the files that
#: hold one (or its work) record it.
WALL_CONDITION: str = "wall-normal momentum"


@register_dataclass_pytree
@dataclass(init=False)
class PoissonPressure:
    r"""The factored Poisson problem of the pressure.

    Construction factors the Neumann Poisson operator, which is
    field-independent.  Hold one instance for the run (its cost: the
    module's Design notes).

    A **pytree**, like the flow and solver dataclasses it is built
    from: its factors are global multi-device arrays, so the jitted
    callers take it as an *argument*, never as a ``static_argnames``
    entry (why: ``sharding.register_dataclass_pytree``).
    """

    op: DenseJAXSolver | PerModeBandedPallasOperator

    def __init__(self, flow_: CartesianFlow, fourier_: Fourier) -> None:
        self.op = build_poisson_operator(flow_, fourier_)

    def solve(
        self,
        field: Array,
        div_n: Array,
        n_y: Array,
        flow_: CartesianFlow,
        fourier_: Fourier,
    ) -> Array:
        r"""`$\hat{p}$` from a field's own sources.

        Parameters
        ----------
        field:
            The spectral velocity field, ``(3, Ny, Nkz, Nkx)``: a
            perturbation, or a difference of two states.  Only its
            wall-normal component is read.
        div_n:
            `$\widehat{\nabla\cdot\mathcal{N}}$`, ``(Ny, Nkz, Nkx)``.
        n_y:
            `$\hat{\mathcal{N}}_y$`, the wall-normal component of the
            nonlinear term, same shape.  Only its wall rows are read.
        flow_, fourier_:
            The geometry singletons.

        Returns
        -------
        :
            `$\hat{p}$`, ``(Ny, Nkz, Nkx)`` complex, gauge-pinned at
            the mean mode (module docstring).
        """
        # The wall rows of `$D_2\hat v$`; `$k^2\hat v$` is zero there.
        ends = jnp.array([0, -1])
        wall = (
            n_y[ends]
            + jnp.einsum("ij,jzx->izx", flow_.D2.dense[ends], field[1])
            / params.phys.re
        )
        wall = jnp.where(fourier_.mean_mask, 0.0, wall)
        return self.op.solve(div_n.at[ends].set(wall))


def mean_advect(prof: Array, field: Array, kx: Array, kz: Array) -> Array:
    r"""`$(\mathbf{P}\cdot\nabla)\mathbf{f}$`, `$\mathbf{P}$` a mean profile.

    Diagonal in `$k$`, so FFT-free.  The wall-normal row of any mean
    profile vanishes (continuity plus no-slip at `$k = 0$`), so only
    the two wall-parallel rows of *prof* (``(3, Ny)``) enter.
    """
    return (
        1j
        * (kx * prof[0][:, None, None] + kz * prof[2][:, None, None])
        * field
    )


def convective_nonlinear(
    state: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
    reference: Array | None = None,
) -> tuple[Array, Array]:
    r"""A perturbation's convective nonlinear term, or a difference's.

    With `$\mathbf{u}' = \bar{\mathbf{u}}'(y) + \mathbf{u}'_f$` split
    into its `$(0, 0)$` mode and fluctuation, and
    `$\mathbf{P} = \mathbf{U}_b + \bar{\mathbf{u}}'$` the whole mean
    profile,

    .. math::
        -\mathcal{N} = (\mathbf{u}'_f\cdot\nabla)\mathbf{u}'
        + \mathrm{i}(k_xP_x + k_zP_z)\,\hat{\mathbf{u}}'
        + \hat v'\,\partial_y\mathbf{U}_b ,

    with `$(\mathbf{P}\cdot\nabla)\mathbf{P} = 0$` for a parallel
    profile.  Only the first term is a product of fluctuations: its
    advector is transformed once (3 transforms), and the gradient of
    each component in turn (3 each) meets it on the padded grid and
    goes back (1 each) -- 15 transforms, with one component's
    gradient live at a time (an optimization barrier per component;
    statement order alone does not hold XLA to it).  The other two
    terms are mode-diagonal.  In a moving frame (``phys.u_grid``) the
    solver's `$+\mathrm{i}k_xU_{grid}\mathbf{u}'$` is added, so
    ``div_n`` and ``n_hat[1]`` match the solver term for term.

    With a *reference* `$\mathbf{u}'^{(1)}$` the result is the source
    of the difference `$\Delta\mathbf{u} = $` *state* `$-$`
    *reference*, `$\mathcal{N}(\mathbf{u}^{(2)}) -
    \mathcal{N}(\mathbf{u}^{(1)})$` formed **directly** in
    `$\Delta\mathbf{u}$`, so a small difference is not the cancellation
    of two `$O(1)$` terms:

    .. math::
        -\mathcal{N}_\Delta = (\mathbf{u}^{(2)}\cdot\nabla)\Delta\mathbf{u}
        + (\Delta\mathbf{u}\cdot\nabla)\mathbf{u}^{(1)} .

    Split as above, the two products are the mean-free *state*
    advecting `$\Delta\mathbf{u}$` and the mean-free
    `$\Delta\mathbf{u}$` advecting the *reference*; the mean-mode parts
    are `$\mathrm{i}(k_xP_x + k_zP_z)\Delta\hat{\mathbf{u}}$` with
    *state*'s profile, `$\mathrm{i}(k_x\Delta P_x + k_z\Delta P_z)
    \hat{\mathbf{u}}'^{(1)}$` and `$\Delta\hat v\,\partial_y
    \mathbf{U}_b$`.  That is, to round-off, the sum of the six
    convective pieces a difference-energy budget splits it into,
    without the split: 30 transforms, and each half of a component's
    pair goes back on its own, behind its own barrier, so one gradient
    set is live at a time -- the peak the pressure of a reduced
    difference snapshot sets (Design notes: "Cost").  Without a
    reference the program is the single-state one above, unchanged.

    Returns ``(n_hat, div_n)``: `$\hat{\mathcal{N}}$`
    ``(3, Ny, Nkz, Nkx)`` and the solver's own discrete divergence of
    it (``_cartesian_primitive_imm._imm_iteration_vp`` stage 1).
    """
    kx, kz = fourier_.kx, fourier_.kz
    d1 = flow_.D1
    base = flow_.base_flow[:, :, 0, 0]
    if reference is None:
        delta = state
        prof = extract_mean_mode(state).real + base
    else:
        delta = state - reference
        mean_state, mean_delta = extract_mean_modes(state, delta)
        prof = mean_state.real + base
        prof_delta = mean_delta.real
    dy_base = jnp.einsum("ij,cj->ci", d1.dense, base)

    def advect(adv: Array, c: Array) -> Array:
        r"""`$(\mathbf{a}\cdot\nabla)c$` for one component *c*, in spectral.

        *adv* is the advector in physical space.
        """
        grad = chunked_transform(
            spec_to_phys,
            jnp.stack([1j * kx * c, apply_y_matrix(d1, c), 1j * kz * c]),
        )
        product = adv[0] * grad[0] + adv[1] * grad[1] + adv[2] * grad[2]
        return chunked_transform(phys_to_spec, product[None])[0]

    adv = chunked_transform(spec_to_phys, state * ~fourier_.mean_mask)
    rows: list[Array] = []
    if reference is None:
        for i in range(3):
            rows.append(advect(adv, delta[i]))
            # One component's gradient live at a time: the three are
            # independent, so without this XLA forms them together.
            rows, adv, delta = lax.optimization_barrier((rows, adv, delta))
    else:
        adv_d = chunked_transform(spec_to_phys, delta * ~fourier_.mean_mask)
        live = (adv, adv_d, delta, reference)
        for i in range(3):
            row = advect(live[0], live[2][i])
            # Each half's gradient set on its own: the second does not
            # depend on the first, so without the barrier XLA forms
            # both at once.
            row, live = lax.optimization_barrier((row, live))
            rows.append(row + advect(live[1], live[3][i]))
            rows, live = lax.optimization_barrier((rows, live))
        adv, adv_d, delta, reference = live

    n_hat = -(
        jnp.stack(rows)
        + mean_advect(prof, delta, kx, kz)
        + delta[1] * dy_base[:, :, None, None]
    )
    if reference is not None:
        n_hat = n_hat - mean_advect(prof_delta, reference, kx, kz)
    frame = frame_term(delta, kx)
    if frame is not None:
        n_hat = n_hat + frame
    div_n = (
        1j * kx * n_hat[0] + apply_y_matrix(d1, n_hat[1]) + 1j * kz * n_hat[2]
    )
    return n_hat, div_n


@jit
def static_pressure(
    state: Array,
    pressure: PoissonPressure,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> Array:
    r"""The static pressure perturbation `$\hat{p}'$` of a state.

    *state* is the physical spectral perturbation the solver stores
    (``(3, Ny, Nkz, Nkx)``); returns ``(Ny, Nkz, Nkx)`` in the same
    layout.  Every array argument is a global array and reaches the
    program as an argument
    (:func:`dnsjax.sharding.register_dataclass_pytree` says why).
    """
    n_hat, div_n = convective_nonlinear(state, fourier_, flow_)
    return pressure.solve(state, div_n, n_hat[1], flow_, fourier_)
