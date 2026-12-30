r"""Curved pipe: pressure- or flux-driven flow through a toroidal pipe.

A circular pipe of radius `$a$` bent onto a circle of radius `$R_c$`:
constant curvature `$\kappa = a/R_c$` (``geo.curvature``), zero torsion.
The geometry -- coordinates, the carried variable `$w = (h u_s, u_r,
u_\theta)$`, the four identities that keep the influence-matrix pass
the straight pipe's, and the driving -- is derived once in
:mod:`~dnsjax_lab.geometries.wall_bounded.cylindrical_curved`; this module
adds only the flow-level surface.

Total-field formulation
-----------------------
Like ``dean`` and the two viscoelastic flows, and unlike the straight
pipe, this flow time-integrates the **total** velocity: it sets
``base_flow = curl_base_flow = 0`` (in
:class:`~dnsjax_lab.geometries.wall_bounded.cylindrical_curved.CurvedCylindricalFlow`)
so the rotational term evaluates the full `$\mathbf{u} \times
\boldsymbol{\omega}$`, and the mean pressure gradient enters as a
uniform body force.  There is no base flow to expand around because
there is no closed-form one: the curved pipe's laminar state is the
**two-dimensional** Dean-vortex solution, which is numerical.

Consequences for the diagnostics:

- ``init.start_from_laminar`` gives the *straight* pipe's
  `$u_s = 1 - r^2$`, which at `$\kappa > 0$` is **not** a steady state.
  It is a starting point; the 2D Dean state is what the flow relaxes to
  on a viscous timescale, and is reached by running the code.
- `$E'$` is therefore **not** a deviation from a laminar profile but the
  kinetic energy of the `$k_s \neq 0$` (streamwise-varying) modes.  It
  vanishes identically on every `$k_s = 0$` state (the 2D Dean state
  among them), needs no reference profile, and is exactly the
  transition indicator here, so
  ``stop.check_laminarization`` reads "relaminarized to 2D".
- `$E'$` is already the energy of the fluctuations about the mean flow,
  which here is the average over `$s$` alone: `$\theta$` is not a
  homogeneous direction.  The other wall-bounded flows get theirs by
  subtracting the energies of the `$(0, 0)$` mode
  (:func:`~dnsjax.geometries.wall_bounded._base.mean_mode_energy`), of
  which this flow has no columns: the `$h$` of the volume element
  couples `$m$` with `$m \pm 1$`, so that mode holds no separate part of
  the energy.  The mean flow's energy does split by component:
  ``E_s,0`` is the streamwise part, `$E - E' - E_{s,0}$` that of the
  mean secondary flow, and `$E - E_{s,0}$` the energy of all but the
  mean streamwise flow.

The module exports the flow-module surface of
:class:`~dnsjax.flow_spec.FlowSpec`, with the optional ``get_driving``,
``CARRIED_FIELDS`` (the snapshot ``carry/`` member) and the basis pair
``to_solver_basis`` / ``from_solver_basis``, which here carry the
metric weight `$h$` as well as the `$u_\pm$` rotation.
``toroidal_map`` serves both initial conditions, the random field
through ``toroidal_perturbation`` (:mod:`dnsjax.ic.random_field`) and
the localized rolls (:mod:`dnsjax.ic.localized_rolls`).

Design notes
------------
Measurements and rejected alternatives: ``lab/docs/design/curved-pipe.md``.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from jax import Array, jit, lax, shard_map
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from dnsjax.geometries.wall_bounded._base import (
    extract_mean_mode,
    from_pm_basis,
    get_inprod,
    to_pm_basis,
)
from dnsjax.geometries.wall_bounded._cylindrical_stepping import (
    CARRIED_FIELDS,  # noqa: F401 — re-exported (snapshot carry/ member)
    _curl_fn,
    _get_rhs,
    with_carried,
)
from dnsjax.geometries.wall_bounded.cylindrical import (
    Fourier,
    fourier,
)
from dnsjax.harmonics import complex_harmonics
from dnsjax.ic.localized_rolls import peak_velocity, pipe_rolls
from dnsjax.ic.random_field import generate_cylindrical
from dnsjax.operators import phys_to_spec_2d, spec_to_phys_2d
from dnsjax.parameters import derived_params, params
from dnsjax.sharding import register_dataclass_pytree, sharding
from dnsjax_lab.geometries.wall_bounded.cylindrical_curved import (
    BULK_TARGET,
    FORCE_S,
    KAPPA,
    CurvedCylindricalFlow,
    build_curved_cylindrical_stepper,
)
from dnsjax_lab.harmonics import inverse_metric_harmonics


@register_dataclass_pytree
@dataclass
class CurvedPipeFlow(CurvedCylindricalFlow):
    r"""Precomputed data for the curved pipe.

    Everything is inherited: the straight pipe's grid, FD matrices and
    per-mode operators from ``CylindricalFlow``, the metric and the
    adapter members from ``CurvedCylindricalFlow``.
    """


flow: CurvedPipeFlow = CurvedPipeFlow()

(
    _init_state_zero,  # overridden below (the laminar start is not 0)
    predict_and_fully_correct,
    predict_and_fully_correct_measured,
    step_cnab2,
    step_cnab2_measured,
    set_dt,
    reset_ab2_kappa,
) = build_curved_cylindrical_stepper(flow)


# ── Basis boundary (u_pm rotation **and** the metric weight) ──────


def _carried_velocity(state: Array, flow_: CurvedPipeFlow) -> Array:
    r"""Physical `$(u_s, u_r, u_\theta)$` -> the carried state.

    Applies the metric weight `$w_s = h\,u_s$` before the `$u_\pm$`
    rotation, as the `$m \pm 1$` shift :func:`_metric_weight`:
    `$h$` has three azimuthal harmonics, so the product is exact on the
    stored modes and needs no transform.
    :func:`_physical_velocity` is its inverse.
    """
    weighted = _metric_weight(state[:1], flow_)
    return to_pm_basis(jnp.concatenate([weighted, state[1:]]))


def _physical_velocity(state: Array, flow_: CurvedPipeFlow) -> Array:
    r"""Carried state -> physical `$(u_s, u_r, u_\theta)$`.

    Undoes the metric weight, `$u_s = w_s/h$`, on the stored modes
    (:meth:`~dnsjax_lab.geometries.wall_bounded.cylindrical_curved.CurvedCylindricalFlow.metric_solve`),
    so that :func:`_carried_velocity` returns the state to roundoff: a
    resumed run continues the interrupted one, and the statistics see
    the mass flux the stepper holds.  Reads the three velocity slots
    only, so a solver state's carried slots are dropped.
    """
    physical = from_pm_basis(state)
    return physical.at[:1].set(flow_.metric_solve(physical[:1]))


@jit
def _to_solver_basis_jit(
    state: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> Array:
    return with_carried(_carried_velocity(state, flow_), fourier_, flow_)


@jit
def _from_solver_basis_jit(state: Array, flow_: CurvedPipeFlow) -> Array:
    return _physical_velocity(state, flow_)


def to_solver_basis(state: Array) -> Array:
    r"""Physical `$(u_s, u_r, u_\theta)$` -> the solver state.

    The carried velocity `$(w_s, w_+, w_-)$` (:func:`_carried_velocity`)
    followed, under the default ``res.consistent_imm``, by the two
    spin-quad differences the pass carries, derived from it
    (:func:`~dnsjax.geometries.wall_bounded._cylindrical_stepping.with_carried`).
    Jitted with the flow as an **argument**: the metric is a global
    array, which a jit closing over it would bake into the program as
    a constant -- accepted on one process, refused at trace time by a
    multi-process run.
    """
    return _to_solver_basis_jit(state, fourier, flow)


def from_solver_basis(state: Array) -> Array:
    r"""Carried state -> physical `$(u_s, u_r, u_\theta)$`.

    :func:`_physical_velocity`, jitted with the flow as an argument
    (see :func:`to_solver_basis`).  Everything downstream (snapshots,
    ``analysis``, the diagnostics below) therefore sees the
    **physical** components, as every other geometry's consumers do.
    """
    return _from_solver_basis_jit(state, flow)


def init_state() -> Array:
    r"""The ``start_from_laminar`` state: `$u_s = 1 - r^2$`.

    The straight pipe's Hagen-Poiseuille profile, in **physical**
    components at the `$(0,0)$` mode (``__main__`` crosses it into the
    carried basis, where it becomes `$w_s = h(1-r^2)$`).  It is the
    `$\kappa = 0$` steady state, not this flow's -- see the module
    docstring.
    """
    profile = 1.0 - flow.rs**2
    u_s = jnp.where(fourier.mean_mask, profile[:, None, None], 0.0)
    zero = jnp.zeros_like(u_s)
    return jnp.stack([u_s, zero, zero]).astype(sharding.complex_type)


def toroidal_map(straight: Array) -> Array:
    r"""Map a straight-solenoidal velocity onto toroidal continuity.

    *straight* is a physical `$(v_s, v_r, v_\theta)$` field whose
    **straight** discrete divergence vanishes, as the pipe's random draw
    does (the pipe's localized rolls: to truncation).  Toroidal
    continuity reads
    `$\nabla_0\cdot(u_s,\, h u_r,\, h u_\theta) = 0$`, so

    .. math::
        \mathbf{u} = (v_s,\; h^{-1} v_r,\; h^{-1} v_\theta) ,

    with the inverse taken exactly on the stored modes
    (:meth:`~dnsjax_lab.geometries.wall_bounded.cylindrical_curved.CurvedCylindricalFlow.metric_solve`),
    misses the solver's own continuity row by what *straight* missed
    the straight one, plus roundoff: that row applies the straight
    divergence to `$(u_s, h u_r, h u_\theta)$`, which is `$v$` again.
    The map acts radius by radius, so the wall values and the
    axis-regularity envelope survive it.  It leaves `$u_s$`, and with it
    the mass flux, untouched; the `$(0, 0)$` means of `$h u_r$` and
    `$h u_\theta$` stay those of `$v_r$` and `$v_\theta$`, so mean-free
    ones give `$u_r$` and `$u_\theta$` the `$O(\kappa)$` means the
    metric then implies (the radial one is what
    ``CurvedCylindricalFlow.mean_radial`` would supply).  Linear, and
    the identity at `$\kappa = 0$`.
    """
    return straight.at[1:3].set(flow.metric_solve(straight[1:3]))


def toroidal_perturbation(straight: Array, amplitude: float) -> Array:
    r"""The random initial condition's map onto toroidal continuity.

    :func:`toroidal_map` of *straight*, rescaled to *amplitude* in the
    flow's own norm, the `$r h$`-weighted one of ``E``.
    """
    u = toroidal_map(straight)
    return u * (amplitude / _metric_norm2(u, fourier, flow) ** 0.5)


# ── Diagnostic statistics ────────────────────────────────────────


def _metric_weight(field_: Array, flow_: CurvedPipeFlow) -> Array:
    r"""`$h\,f$` on a spectral field, exactly.

    `$h = 1 + \kappa\chi$` has three azimuthal harmonics, so this is
    one `$m\pm1$` shift -- which is why every `$rh$`-weighted integral
    below costs no transform: `$\int f\,\bar g\,r h\,dr\,d\theta =
    \langle h f, g\rangle$`.
    """
    return field_ + KAPPA * flow_.chi_mul(field_)


def _metric_norm2(
    field_: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> Array:
    r"""Volume-averaged `$\int |f|^2\,r h\,dr\,d\theta\,ds$`.

    The toroidal volume element is `$r h$`, not `$r$`, so every energy
    and dissipation integral picks up the weight -- and since `$h$` is
    real, `$\int|f|^2 h = \langle f, h f\rangle$` is the ordinary
    inner product against the weighted field.  (The torus's *total*
    volume is still `$\pi L_s$`: the `$\kappa$` term integrates out.)
    """
    return get_inprod(
        field_,
        _metric_weight(field_, flow_),
        fourier_.k_metric,
        flow_.y_weights,
    )


def _energy_3d(
    state: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> Array:
    r"""Kinetic energy of the streamwise-varying modes.

    `$E' = \tfrac12\langle u, h u\rangle$` restricted to `$k_s \neq 0$`
    -- identically zero on every two-dimensional (`$k_s = 0$`) state of
    this flow, the Dean state included, and nonzero exactly when the
    flow has developed streamwise structure.  The single definition
    shared by :func:`get_stats` and the laminarization read
    :func:`get_perturbation_energy`.
    """
    varying = state * (1.0 - flow_.kz0_mask)
    return _metric_norm2(varying, fourier_, flow_) / 2


def _applied_driving(
    carried: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> Array:
    r"""The mean-mode forcing `$-\Pi$` a state is driven with.

    *carried* is the state in the **carried** basis
    (:func:`_carried_velocity`), because both terms below are balances
    of the carried variable `$w_s = h\,u_s$`.

    Under a constant pressure gradient the answer is the constant
    `$4/\mathrm{Re}$` the RHS adds, and costs nothing.  Under
    ``constant_bulk_velocity`` the corrector chooses it each step, and
    it cannot be read back from the accepted state -- the correction
    has already removed the deficit it was computed from -- so it is
    **inferred** from the `$(0,0)$` streamwise momentum balance
    instead:

    .. math::
        \partial_t \langle w_s\rangle = \langle N_s\rangle
        + 2\nu\,\partial_r w_s\big|_{r=1} ,

    with `$\langle\cdot\rangle$` the area average over `$r\,dr\,
    d\theta$` (the `$(0,0)$` mode of the viscous term integrates to
    the wall shear exactly, the `$m^2$` and `$k^2$` pieces vanishing
    there).  Holding the flux steady therefore applies

    .. math::
        -\Pi = -\langle N_s\rangle - 2\nu\,\partial_r w_s|_{r=1} ,

    exact when the mean flow is steady and differing by
    `$\partial_t\langle w_s\rangle$` when it is not -- the same
    caveat the straight pipe's wall-shear inference carries.  It is
    **not** that inference: the toroidal mean balance keeps
    `$O(\kappa)$` volume terms that no wall integral captures, which
    is what `$\langle N_s\rangle$` is here for, and why this costs one
    right-hand-side evaluation.

    The wall term is the carried variable's, not the physical shear:
    `$\partial_r w_s = h\,\partial_r u_s + \kappa\cos\theta\,u_s$`
    at the wall is `$h\,\partial_r u_s$`, whose poloidal mean keeps
    the `$(\kappa/2)\,\partial_r(u_{s,1} + u_{s,-1})$` of the
    `$\cos\theta$` harmonic -- the inner/outer shear asymmetry that
    Dean flow makes `$O(1)$` (Design notes: "The driving inference's
    wall term").
    """
    if FORCE_S != 0.0:
        # A constant pressure gradient applies exactly what the RHS
        # adds; nothing to infer, and no transform to pay for.
        return jnp.asarray(FORCE_S, dtype=sharding.float_type)
    tau = jnp.einsum("j, jmz -> mz", flow_.D1_wall.ravel(), carried[0])
    wall = jnp.sum(jnp.where(fourier_.mean_mask[0], tau, 0.0)).real
    viscous = 2.0 * derived_params.nu * wall
    rhs = _get_rhs(carried, fourier_, flow_)
    mean_rhs = extract_mean_mode(rhs[:1])[0].real
    return -2.0 * jnp.dot(flow_.y_weights, mean_rhs) - viscous


@jit
def _get_stats_jit(
    state: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> dict[str, Array]:
    r"""Compute diagnostic statistics.

    *state* is the **physical** `$(u_s, u_r, u_\theta)$` view.  Every
    integral carries the toroidal volume element `$r h$`
    (:func:`_metric_norm2`).

    - `$E'$`: kinetic energy of the `$k_s \neq 0$` modes -- the
      transition indicator (:func:`_energy_3d`), and the energy of the
      fluctuations about the streamwise mean.
    - `$E$`: total kinetic energy.
    - `$E_{s,0}$`: the part of `$E$` in the streamwise mean of `$u_s$`,
      its `$k_s = 0$` modes at every `$m$`.
    - `$D$`: dissipation in the **enstrophy** form
      `$\nu\langle|\boldsymbol{\omega}|^2\rangle$`, which the no-slip
      wall and streamwise periodicity make equal to
      `$\nu\langle|\nabla\mathbf{u}|^2\rangle$` in the continuum.
      The physical vorticity comes from the carried state's *straight*
      curl divided by `$h$` (identity 1 of the geometry docstring), so
      it costs one transform round trip and no toroidal gradient
      operator -- which is why this form and not the other.
      Discretely the two differ by the finite-difference
      integration-by-parts residual, a usable under-resolution
      diagnostic (Design notes: "The dissipation's two forms").
    - `$I$`: energy input `$-\Pi\,U_b$` -- the driving does work only
      against the mass flux, because its `$1/h$` profile and the `$h$`
      of the volume element cancel exactly.
    - `$U_{b,s}$`: bulk streamwise velocity, i.e. the mass flux over the
      cross-section area.
    - `$\tau_s$`: poloidal-mean wall shear `$\nu\,\partial_r u_s$` at
      `$r = 1$`.

    `$I = D$` is the steady-state balance these two are for.
    """
    nu = derived_params.nu
    carried = _carried_velocity(state, flow_)

    # Physical vorticity: Omega = curl_0(w) is (h w_r, h w_th, w_s)'s
    # own curl and equals (h om_r, h om_th, om_s), so one collocation
    # division recovers omega itself.
    omega_h = _curl_fn(from_pm_basis(carried), fourier_, flow_)
    omega = jnp.concatenate(
        [
            omega_h[:1],
            phys_to_spec_2d(spec_to_phys_2d(omega_h[1:]) * flow_.inv_h_phys),
        ]
    )

    # The carried variable is h u_s, so this product is the weighted one.
    mean_energy_s = (
        get_inprod(
            state[:1],
            carried[:1],
            fourier_.k_metric * flow_.kz0_mask,
            flow_.y_weights,
        )
        / 2
    )

    bulk_s = flow_.bulk_deficit(carried[0]) + BULK_TARGET
    force = _applied_driving(carried, fourier_, flow_)
    wall_shear = jnp.einsum("j, jmz -> mz", flow_.D1_wall.ravel(), state[0])
    tau_s = (
        nu * jnp.sum(jnp.where(fourier_.mean_mask[0], wall_shear, 0.0)).real
    )

    return {
        "E'": _energy_3d(state, fourier_, flow_),
        "E": _metric_norm2(state, fourier_, flow_) / 2,
        "E_s,0": mean_energy_s,
        "D": nu * _metric_norm2(omega, fourier_, flow_),
        "I": force * bulk_s,
        "Ub_s": bulk_s,
        "tau_s": tau_s,
    }


def get_stats(state: Array) -> dict[str, Array]:
    """The ``stats.dat`` columns of the physical-basis *state*."""
    return _get_stats_jit(state, fourier, flow)


@cache
def _mean_mode_weights() -> Array:
    r"""What the `$m = 0$` mode of `$u_s$` takes of each mode of `$h u_s$`.

    ``(N_r, N_m)``, sharded like the modes.  On the stored modes
    `$|m| \le M$`, `$w = h u$` is the tridiagonal system `$w_m = u_m +
    \tfrac{\kappa r}{2}(u_{m-1} + u_{m+1})$`
    (:meth:`~dnsjax_lab.geometries.wall_bounded.cylindrical_curved.CurvedCylindricalFlow.metric_solve`
    solves all of it), of which one row of the inverse is

    .. math::
        u_0 = \sum_{|m| \le M} \frac{(-q)^{|m|}}{\sqrt{1 - \kappa^2 r^2}}
        \, \frac{1 - q^{2(M + 1 - |m|)}}{1 + q^{2(M + 1)}} \, w_m ,
        \qquad q = \frac{\kappa r}{1 + \sqrt{1 - \kappa^2 r^2}} .

    The first factor is the harmonic of `$1/h$`
    (:func:`.inverse_metric_harmonics`), the second the truncation's.
    """
    rs, top = np.asarray(flow.rs), params.res.nz // 2 - 1
    m = np.abs(complex_harmonics(params.res.nz))
    root = np.sqrt(1.0 - (KAPPA * rs) ** 2)
    q = (KAPPA * rs / (1.0 + root))[:, None]
    row = inverse_metric_harmonics(KAPPA, rs, m)
    row *= (1.0 - q ** (2 * (top + 1 - m))) / (1.0 + q ** (2 * (top + 1)))
    row = np.pad(row, ((0, 0), (0, sharding.nz_spec_pad)))
    return sharding.distribute(row.astype(sharding.float_type), P(None, "np0"))


@jit
def _streamwise_profile_jit(state: Array, weights: Array) -> Array:
    """Slot 0's `$k_s = 0$` plane, summed over `$m$` with *weights*.

    Sliced on each device: a masked sum of the field would allocate one.
    """

    def _local(shard: Array, row: Array) -> Array:
        mean = jnp.sum(row * shard[0, :, :, 0].real, axis=1)
        holds_plane = lax.axis_index("np1") == 0
        return lax.psum(jnp.where(holds_plane, mean, 0.0), ("np0", "np1"))

    return shard_map(
        _local,
        mesh=sharding.mesh,
        in_specs=(sharding.spec_vector_shard, P(None, "np0")),
        out_specs=P(None),
    )(state, weights)


def get_streamwise_profile(state: Array) -> Array:
    r"""The mean `$u_s(r)$` over `$\theta$` and `$s$`, for ``profile.dat``.

    Of the velocity, not of the `$h\,u_s$` that the solver-basis *state*
    carries, and with no metric weight in the mean over `$\theta$`.
    """
    return _streamwise_profile_jit(state, _mean_mode_weights())


@jit
def _get_perturbation_energy_jit(
    state: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> Array:
    return _energy_3d(state, fourier_, flow_)


def get_perturbation_energy(state: Array) -> Array:
    r"""The `$k_s \neq 0$` energy (for the laminarization check).

    Takes the **physical** view, like :func:`get_stats`, and reports
    the same number as its ``E'`` column.
    """
    return _get_perturbation_energy_jit(state, fourier, flow)


@jit
def _get_driving_jit(
    state: Array, fourier_: Fourier, flow_: CurvedPipeFlow
) -> dict[str, Array]:
    if params.phys.driving != "constant_bulk_velocity":
        return {}
    return {
        flow_.driving_key: _applied_driving(
            _carried_velocity(state, flow_), fourier_, flow_
        )
    }


def get_driving(state: Array) -> dict[str, Array]:
    r"""Applied mean-mode driving (:class:`~dnsjax.flow_spec.FlowSpec`).

    Inferred by :func:`_applied_driving`, not from the wall shear alone;
    ``{}`` under a constant pressure gradient, where the applied force
    is the known constant `$4/\mathrm{Re}$` and no column is written.
    """
    return _get_driving_jit(state, fourier, flow)


# ── Initial conditions ───────────────────────────────────────────


def add_curved_pipe_laminar(state: Array) -> Array:
    r"""Add the straight-pipe profile to a curved-pipe perturbation.

    The `$\kappa = 0$` profile `$u_s = 1 - r^2$` at the mean mode: the
    flow has no closed-form laminar state to start from (the module
    docstring).  The profile is axisymmetric, streamwise-invariant and
    vanishes at the wall, so it is solenoidal in the toroidal metric
    too and keeps no-slip; the perturbation it is added to, the random
    draw or the localized rolls, has already been mapped onto toroidal
    continuity
    (:func:`~dnsjax_lab.flows.wall_bounded.curved_pipe.toroidal_map`).
    The profile is :func:`init_state`'s.
    """
    return state + init_state()


def generate_curved_pipe_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    r"""The pipe's puff in the toroidal metric (`$\lambda$` unused).

    Components `$(u_s, u_r, u_\theta)$`, axes `$[r, \theta, k_s]$`.
    With `$u_s = 0$`, toroidal continuity
    `$\partial_r(r h u_r) + \partial_\theta(h u_\theta) = 0$` makes
    `$(r h u_r,\, h u_\theta) = (\partial_\theta\psi,\,
    -\partial_r\psi)$`, so :func:`generate_cylindrical_rolls`'s
    streamfunction gives that generator's pair divided by
    `$h = 1 + \kappa r\cos\theta$`, taken exactly on the stored modes
    (:func:`~dnsjax_lab.flows.wall_bounded.curved_pipe.toroidal_map`).  Its
    residual on the solver's continuity row is the pipe pair's on the
    straight one, plus roundoff; the no-slip wall and `$u_s = 0$`
    survive the map.  Peak-normalized like every spot, on
    `$1/h$` sampled at the points the factors are.

    The one spot with mean content: `$u_s$`, which carries the mass
    flux and the wall shear, keeps an identically zero `$(0, 0)$`
    mode, and so do `$h u_r$` and `$h u_\theta$` (to roundoff), but
    the metric gives `$u_\theta$` an `$O(\kappa)$` mean
    (`$u_r$`'s vanishes with the `$\theta \to -\theta$` oddness of
    its pre-image) -- the means the random field keeps too.  Zeroing
    it would break continuity on the `$m = \pm 1$` modes.
    """
    state, components, rs = pipe_rolls(width)
    nz = params.res.nz
    theta = (params.geo.lz / nz) * np.arange(nz)
    inv_h = 1.0 / (1.0 + params.geo.curvature * np.outer(rs, np.cos(theta)))
    peak = peak_velocity(components, inv_h)
    return toroidal_map(state) * (amplitude / peak)


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: the pipe's draw on toroidal continuity, plus laminar.

    :func:`dnsjax.ic.random_field.generate_cylindrical`, mapped by
    :func:`toroidal_perturbation`, plus :func:`add_curved_pipe_laminar`
    (the flow integrates the total field).  *mean_flow* is deferred
    for this flow, so always false.
    """
    straight = generate_cylindrical(
        amplitude, smoothness, wall_smoothness, wall_confinement, seed
    )
    return add_curved_pipe_laminar(toroidal_perturbation(straight, amplitude))


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The toroidal localized rolls plus the straight-pipe profile.

    :func:`generate_curved_pipe_rolls` and
    :func:`add_curved_pipe_laminar`.
    """
    return add_curved_pipe_laminar(
        generate_curved_pipe_rolls(amplitude, width, wavelength)
    )
