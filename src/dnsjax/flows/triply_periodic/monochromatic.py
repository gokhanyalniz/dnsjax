r"""Triply-periodic Kolmogorov flow (monochromatic sine forcing).

``MonochromaticFlow`` holds the flow-specific data (base flow, forcing,
laminar-state diagnostics) on top of
``geometries.triply_periodic.triply_periodic.TriplyPeriodicFlow``, which
holds the time-stepping coefficients, solvers and divergence correction.
The module exports the flow-module surface of
:class:`~dnsjax.flow_spec.FlowSpec`; its ``set_dt`` / ``reset_ab2_kappa``
recompute ``ldt_1`` / ``ildt_2`` without a recompile.

The post-step divergence correction and mean-mode zeroing are fused
into every stepper (``_finalize_state``, ``make_stepper``'s
*finalize_fn*), so the returned state is already projected and no
``correct_velocity`` export exists.

Base flow construction
----------------------
The monochromatic base flow `$U(y)$` is a single Fourier harmonic
(`$q_f = 1$`): the Kolmogorov profile `$U = \sin(2\pi y/L_y)$`,
coefficient `-0.5j` at mode `$q_f$`.

The base flow and its curl (`$-\partial U_x/\partial y$` in the
z-component) are precomputed once, on the 3/2-oversampled grid of the
nonlinear term.  The base flow's self-interaction
`$\mathbf{U} \times (\nabla \times \mathbf{U}) = \nabla(U^2/2)$` is a
gradient, which the pressure absorbs, so the nonlinear term never
forms it.

Tilt
----
When the forcing direction is tilted by an angle `$\theta$` away from
the x-axis in the (x, z) plane, the base flow and its derivatives are
rotated, `$U_x \to U_x \cos\theta$` and `$U_z \to U_x \sin\theta$`.
"""

from dataclasses import dataclass, field

from jax import Array, jit
from jax import numpy as jnp

from ...geometries.triply_periodic.triply_periodic import (
    Fourier,
    TriplyPeriodicFlow,
    build_triply_periodic_stepper,
    fourier,
    get_norm2,
    ly,
)
from ...ic.localized_rolls import generate_periodic_rolls
from ...ic.random_field import generate_triply_periodic
from ...operators import phys_to_spec  # noqa: F401 – public re-export
from ...parameters import derived_params, padded_res, params
from ...sharding import register_dataclass_pytree, sharding


@register_dataclass_pytree
@dataclass
class MonochromaticFlow(TriplyPeriodicFlow):
    """Precomputed data for the monochromatic (Kolmogorov) flow.

    All attributes are built by ``__post_init__``, so the module-level
    singleton ``flow = MonochromaticFlow()`` is fully initialized at
    import.
    """

    qf: int = field(init=False)
    force_amplitude: Array = field(init=False)
    ekin_lam: float = field(init=False)
    input_lam: Array = field(init=False)
    dissip_lam: Array = field(init=False)

    forced_modes: tuple[tuple[int, ...], ...] = field(init=False)
    unit_force: Array = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()

        self.qf = 1  # Forcing harmonic

        # Fourier coefficients of the streamwise base flow U_x(y):
        # sin(qf * 2pi y / Ly) -> -0.5j at +qf.
        base_flow_complex = (
            jnp.zeros(
                padded_res.ny_padded // 2 + 1, dtype=sharding.complex_type
            )
            .at[self.qf]
            .add(-0.5j)
        )

        # Forcing amplitude that sustains the laminar state:
        # `$F = \nu k^2 U$` with `$k = 2\pi/L_y = \pi/2$`.
        self.force_amplitude = jnp.pi**2 / (4 * params.phys.re)
        self.ekin_lam = 1.0 / 4.0
        self.input_lam = jnp.pi**2 / (8 * params.phys.re)
        self.dissip_lam = self.input_lam

        # dU/dy in Fourier space: spectral derivative = i * ky * U_hat
        dy_base_flow_complex = 1j * (2 * jnp.pi / ly) * base_flow_complex

        Us = jnp.fft.irfft(
            base_flow_complex,
            n=padded_res.ny_padded,
            norm="forward",
        )
        dy_Us = jnp.fft.irfft(
            dy_base_flow_complex,
            n=padded_res.ny_padded,
            norm="forward",
        )

        self.base_flow = (
            jnp.zeros(
                (3, padded_res.ny_padded),
                dtype=sharding.float_type,
                out_sharding=sharding.no_shard,
            )
            .at[0]
            .set(Us * derived_params.cos_tilt)
            .at[2]
            .set(Us * derived_params.sin_tilt)[:, :, None, None]
        )
        # `$\nabla \times \mathbf{U}
        #     = (\partial_y U_s \sin\theta,\;0,
        #        \;-\partial_y U_s \cos\theta)$`
        self.curl_base_flow = (
            jnp.zeros(
                (3, padded_res.ny_padded),
                dtype=sharding.float_type,
                out_sharding=sharding.no_shard,
            )
            .at[0]
            .set(dy_Us * derived_params.sin_tilt)
            .at[2]
            .set(-dy_Us * derived_params.cos_tilt)[:, :, None, None]
        )

        # Forced modes and unit forcing Fourier coefficients: the
        # (+-qf, 0, 0) pair on the x and z components (tilt split).
        self.forced_modes = (
            (0, 0, 2, 2),
            (self.qf, -self.qf, self.qf, -self.qf),
            (0, 0, 0, 0),
            (0, 0, 0, 0),
        )
        self.unit_force = jnp.array(
            [
                -0.5j * derived_params.cos_tilt,
                0.5j * derived_params.cos_tilt,
                -0.5j * derived_params.sin_tilt,
                0.5j * derived_params.sin_tilt,
            ],
            dtype=sharding.complex_type,
        )


flow: MonochromaticFlow = MonochromaticFlow()

(
    init_state,
    predict_and_fully_correct,
    predict_and_fully_correct_measured,
    step_cnab2,
    step_cnab2_measured,
    set_dt,
    reset_ab2_kappa,
) = build_triply_periodic_stepper(flow)


# ── Diagnostic statistics ────────────────────────────────────────────────


def get_energy(
    perturbation_energy: Array,
    input: Array,
    fourier_: Fourier,
    flow_: MonochromaticFlow,
) -> Array:
    r"""Total kinetic energy `$E = E' - E_\mathrm{lam} + I/F$`.

    The cross term `$\langle \mathbf{U} \cdot \mathbf{u}' \rangle
    = (I - I_\mathrm{lam})/F$` is read off the power input, and
    `$I_\mathrm{lam}/F = 2E_\mathrm{lam}$`.
    """
    return perturbation_energy - flow_.ekin_lam + input / flow_.force_amplitude


def get_enstrophy(
    state: Array,
    input: Array,
    fourier_: Fourier,
    flow_: MonochromaticFlow,
) -> Array:
    r"""Total enstrophy `$\langle |\boldsymbol{\omega}|^2 \rangle$`.

    The base and cross terms come from the power input:
    `$\langle |\boldsymbol{\omega}_U|^2 \rangle = \mathrm{Re}\,
    I_\mathrm{lam}$` and `$2\langle \boldsymbol{\omega}_U \cdot
    \boldsymbol{\omega}' \rangle = 2\mathrm{Re}\,(I - I_\mathrm{lam})$`,
    since `$-\nabla^2 \mathbf{U} = k^2 \mathbf{U}$`.  The perturbation
    part is the Parseval sum
    `$\sum_k k^2 |\hat{u}'_k|^2$` over the full mode set --
    ``get_norm2`` with the `$k^2$`-weighted metric carries the
    Hermitian real-FFT weight (2 for `$k_x > 0$`), matching the other
    energy diagnostics.
    """
    return (
        get_norm2(state, -fourier_.lapl * fourier_.k_metric)
        + 2 * input * params.phys.re
        - flow_.input_lam * params.phys.re
    )


def get_dissipation(
    state: Array,
    input: Array,
    fourier_: Fourier,
    flow_: MonochromaticFlow,
) -> Array:
    r"""Total dissipation rate `$D = \text{enstrophy} / \mathrm{Re}$`."""
    return get_enstrophy(state, input, fourier_, flow_) / params.phys.re


def get_input(
    state: Array, fourier_: Fourier, flow_: MonochromaticFlow
) -> Array:
    r"""Power input `$I$` of the forcing, the laminar part included.

    The sum runs over the forced modes `$k_y = \pm q_f$` on the
    `$k_x = 0$` plane, a conjugate pair with conjugate coefficients, so
    it is real up to roundoff: the real part is taken explicitly rather
    than by a cast (which JAX warns about).
    """
    return (
        jnp.sum(
            jnp.conj(flow_.unit_force * flow_.force_amplitude)
            * state.at[flow_.forced_modes].get(out_sharding=sharding.no_shard)
        ).real
        + flow_.input_lam
    )


def _perturbation_energy(state: Array, fourier_: Fourier) -> Array:
    r"""Perturbation kinetic energy `$E' = \|\mathbf{u}'\|^2 / 2$`.

    The single definition, shared by :func:`get_stats` (which reports
    it as ``E'``) and the laminarization read
    :func:`get_perturbation_energy`.
    """
    return get_norm2(state, fourier_.k_metric) / 2


def _mean_modes(state: Array) -> tuple[Array, Array]:
    r"""The `$k_x = k_z = 0$` modes, any `$k_y$`: ``(N_{k_y},)`` each.

    The streamwise and the spanwise component of the mean of
    `$\mathbf{u}'$` over `$x$` and `$z$`, a function of `$y$`.
    """
    cos, sin = derived_params.cos_tilt, derived_params.sin_tilt
    # Index arrays, as in ``get_input``: a sharded axis refuses a slice
    # of length one, and XLA merges the two gathers' collectives.
    components, ky = jnp.array([[0], [2]]), jnp.arange(state.shape[1])[None]
    mean = state.at[components, ky, 0, 0].get(out_sharding=sharding.no_shard)
    return cos * mean[0] + sin * mean[1], cos * mean[1] - sin * mean[0]


def _mean_mode_energies(state: Array) -> tuple[Array, Array]:
    r"""The parts of `$E'$` in the `$k_x = k_z = 0$` modes, any `$k_y$`.

    The energies of :func:`_mean_modes`.  The mean's `$y$` component
    vanishes by continuity, so `$E'$` less both is the energy of the
    fluctuations about it.
    """
    streamwise, spanwise = _mean_modes(state)
    return (
        jnp.vdot(streamwise, streamwise).real / 2,
        jnp.vdot(spanwise, spanwise).real / 2,
    )


@jit
def _get_stats_jit(
    state: Array, fourier_: Fourier, flow_: MonochromaticFlow
) -> dict[str, Array]:
    """Compute diagnostic statistics: E, I, D, E', E'_s,00, E'_n,00."""
    perturbation_energy = _perturbation_energy(state, fourier_)
    input = get_input(state, fourier_, flow_)
    dissipation = get_dissipation(state, input, fourier_, flow_)
    energy = get_energy(perturbation_energy, input, fourier_, flow_)
    mean_energy_s, mean_energy_n = _mean_mode_energies(state)

    stats = {
        "E": energy,
        "I": input,
        "D": dissipation,
        "E'": perturbation_energy,
        "E'_s,00": mean_energy_s,
        "E'_n,00": mean_energy_n,
    }

    return stats


def get_stats(state: Array) -> dict[str, Array]:
    """The ``stats.dat`` columns of *state* (:func:`_get_stats_jit`)."""
    return _get_stats_jit(state, fourier, flow)


@jit
def get_streamwise_profile(state: Array) -> Array:
    r"""The total mean streamwise velocity, for ``profile.dat``.

    At the ``res.ny`` points `$y_j = j L_y / N_y$`, the first of which
    is `$y = 0$`: the modes of :func:`_mean_modes`, summed, on
    `$U = \sin(2\pi y/L_y)$`.
    """
    ny = params.res.ny
    modes = jnp.insert(_mean_modes(state)[0], ny // 2, 0.0)  # Nyquist
    perturbation = jnp.fft.ifft(modes, norm="forward").real
    phase = 2 * jnp.pi * jnp.arange(ny, dtype=perturbation.dtype) / ny
    return perturbation + jnp.sin(flow.qf * phase)


@jit
def _get_perturbation_energy_jit(
    state: Array, fourier_: Fourier, flow_: MonochromaticFlow
) -> Array:
    r"""Perturbation kinetic energy `$E' = \|\mathbf{u}'\|^2 / 2$`."""
    return _perturbation_energy(state, fourier_)


def get_perturbation_energy(state: Array) -> Array:
    """Perturbation kinetic energy E' (for the laminarization check)."""
    return _get_perturbation_energy_jit(state, fourier, flow)


# ── Initial conditions ───────────────────────────────────────────


def init_random_state(
    amplitude: float,
    smoothness: float,
    wall_smoothness: float,
    wall_confinement: float,
    seed: int,
    mean_flow: bool = False,
) -> Array:
    """The random IC: :func:`dnsjax.ic.random_field.generate_triply_periodic`.

    The ``init_random_state`` hook of the flow-module surface
    (:class:`~dnsjax.flow_spec.FlowSpec`): the triply-periodic draw.
    The flow has no walls, so *wall_smoothness* and *wall_confinement*
    do not apply; *mean_flow* is deferred for this flow, so always false.
    """
    return generate_triply_periodic(amplitude, smoothness, seed)


def init_localized_rolls(
    amplitude: float, width: float, wavelength: float
) -> Array:
    """The localized rolls of the flow-module surface's IC hooks.

    :func:`dnsjax.ic.localized_rolls.generate_periodic_rolls`, the
    ``init_localized_rolls`` hook.
    """
    return generate_periodic_rolls(amplitude, width, wavelength)
