r"""Cartesian geometry: Fourier class, norms, integration, IMM, and solvers.

The geometry-general infrastructure of wall-bounded Cartesian flows:
the ``Fourier`` wavenumber class, the ``CartesianFlow`` base dataclass
(wall-normal grid, FD matrices, IMM operators), the spectral solvers
(influence-matrix method, predictor-corrector time stepping) and the
diagnostic helpers (norms, perturbation energy).  A flow module (e.g.
``flows.wall_bounded.plane_couette``) subclasses ``CartesianFlow`` with
its base flow and calls ``build_cartesian_stepper`` for its
time-stepping functions.

Design notes
------------
**Routes tried and retired.**  Each is a plausible-looking repair of the
primitive scheme's discrete continuity (:func:`_imm_iteration`) that measurably
fails:

1. **Operator-side identities**: `$D_2 := D_1 D_1$` -- the
   **unique** second derivative that commutes with `$D_1$` --
   kills the commutator and the pressure
   mismatch, and a Kleiser-Schumann boundary closure
   (Canuto, Hussaini, Quarteroni & Zang 1988, sec. 7.3,
   eqs. (7.3.51)-(7.3.58)), realized as two extra homogeneous
   columns and a `$4 \times 4$` influence matrix, kills the
   boundary term.  It works (`$d \sim 10^{-14}$`) but widens every
   banded operator (half-width 8 to 11 at ``fd_order = 8``) and
   costs an order in the `$D_2$` truncation constant.  Neither
   half works alone: the closure on the direct-fit `$D_2$`
   measures *worse* than doing nothing, and the *split* (closure
   plus a `$D_1^2$` Poisson, accurate `$D_2$` only in `$H_k$`)
   leaves a pure-commutator `$d \sim 10^{-4}$` floor that does not
   refine.  In a *cylindrical* geometry it cannot reach round-off
   at all -- the metric commutator `$[D_1, 1/r] \ne -1/r^2$`
   survives any single `$D_1$`, and on the pipe a parity invariant
   forbids both parities' vanishing at once -- and its composed
   `$D_2$`, not being grid-scale-dissipative, made the pipe
   unstable from a grid-white random IC.
2. **Commutator cancellation**: feeding
   `$c\nu[D_1,D_2]v + (1-c)\nu[D_1,D_2]v_n$` back into the Poisson
   RHS *does* reach machine-zero, but the fixed point contracts
   like `$N_y^{-2}$` (the source is volumetric, not a two-per-wall
   boundary term), so it is impractical at production resolution.
3. **State-side tangential projection** (measured and rejected):
   overwriting the tangential pair from continuity at
   the solved `$v$` -- setting `$\chi \equiv i k_x u + i k_z w$`
   to `$-D_1 v$` by the minimal-norm `$(u, w)$` update -- zeroes
   the interior divergence identically on the direct-fit
   operators, and every *linear* gate passes (laminar exact no-op;
   one-step continuity `$\sim 10^{-16}$`).  Nonlinear integration
   is unstable: per-step gain `$\sim 5$`-`$10$` at the
   gravest horizontal modes (`$1/k^2$`-weighted), *worse per unit
   time* at smaller `$\Delta t$`, insensitive to near-wall masking
   of the relocation, linear in its amplitude, and **not** cured
   by the boundary closure.  The un-projected scheme holds the
   same residual in the divergence, where the `$d^n/\Delta t$`
   Poisson feedback *damps* it.  This is Kleiser's instability
   (CHQZ p. 219, "catastrophic") transferring from tau to FD
   collocation: continuity-determined tangential velocities
   discard a momentum combination the kept `$v$`/pressure
   remember.
4. **Reconstruction on the primitive `$v$`** -- solving an
   `$\omega_y$` Helmholtz alongside the existing `$(v, p)$` IMM
   and rebuilding `$(u, w)$` from `$(D_1 v, \omega_y)$` -- looks
   like a much smaller diff than (5), and is *the same state map
   as* (3) in exact arithmetic, so it inherits its instability.
   Proof: all three components share one `$H_k$`, and the pressure
   enters `$u, w$` only as the per-mode scalars `$-i k_x$`,
   `$-i k_z$` times shared solves, so those scalars commute
   through and the curl `$i k_z u - i k_x w$` of the primitive
   update is already pressure-free and equal to what the
   `$\omega_y$` solve returns; `$v$` is untouched; and
   `$(u, w) \leftrightarrow (\chi, \omega_y)$` is a bijection
   (determinant `$k^2$`), so fixing `$(v, \omega_y)$` and setting
   `$\chi = -D_1 v$` **is** the projection.  The load-bearing
   link is also *measured*: on a stepped plane-Couette state the
   primitive scheme's own `$i k_z u - i k_x w$` matches
   `$H_k^{-1}[i k_z r_u - i k_x r_w]$` to `$2\times10^{-16}$`
   relative.  Placement (per corrector pass vs per accepted step)
   differs by `$O(\Delta t^2)$` and cannot rescue a per-step gain
   of 5-10.
5. **`$v$`-`$\omega_y$`** (:func:`_imm_iteration_vw`): the route
   that works, because `$v$` itself is advanced by the
   pressure-eliminated fourth-order dynamics, so the
   `$\chi$`-momentum is never solved and nothing is discarded.

**The wall approximation, measured.**  The one approximation of
:func:`_imm_iteration_vw` -- re-deriving `$\varphi^n = L v^n$` each
pass, so its wall rows hold `$(D_2 v^n)|_\text{wall}$` instead of the
influence values -- leaves the one-step map at spectral radius
`$\le 1$`, matching the primitive scheme's to ~7 digits over
`$N_y \in [25, 97]$`, `$k^2 \in [0.04, 4\times10^3]$`,
`$\Delta t \in [10^{-4}, 10^{-1}]$`.

**A second solver basis (rejected).**  Carrying
`$(\varphi, v, \omega_y)$` as a second solver basis to keep the wall
values exactly costs a third representation of the state, field-wide
basis conversions in every extension that reads or injects mode
columns and in ``__main__``, an extra pair of `$\varphi$` influence
columns as `$\Delta t$` leaves, a state/RHS basis mismatch the stepper
has to be careful around, and an entry projection that would silently
drop the non-solenoidal part of injected mode columns -- for two wall
rows the resume path discards anyway, since snapshots store physical
components.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from ...fd import (
    build_diff_matrices,
    build_integration_weights,
    clenshaw_curtis_weights,
    local_grid_spacing,
    matrix_half_bandwidth,
    tanh_two_sided_grid,
)
from ...measurements import get_cfl
from ...operators import (
    complex_harmonics,
    pad_harmonics,
    phys_to_spec_2d,
    real_harmonics,
    spec_to_phys_2d,
)
from ...parameters import derived_params, params
from ...rhs import get_nonlin
from ...sharding import register_dataclass_pytree, sharding
from ...solvers import (
    DenseJAXSolver,
    PerModeBandedPallasOperator,
    _assemble_banded_operator,
    _banded_diag_column,
    _banded_from_dense,
    _build_pallas_operator,
    _factor_pallas_operator,
)
from ._base import (
    YMatrix,
    add_base_advection,
    apply_y_matrix,
    base_flow_coupling,
    base_shear,
    build_wall_bounded_stepper,
    convective_base_coupling,
    extract_mean_mode,
    extract_mean_modes,
    frozen_profile_flow,  # noqa: F401 — re-exported
    get_inprod,  # noqa: F401 — re-exported
    get_norm,  # noqa: F401 — re-exported
    get_norm2,
    get_pert_enstrophy,  # noqa: F401 — re-exported
    has_base_profile,
    integrate_scalar,  # noqa: F401 — re-exported
    l_bf_operands,
    l_bf_output,
    pad_base_flow,  # noqa: F401 — re-exported
    phys_to_spec,  # noqa: F401 — re-exported
    quadrature_weights,
    spec_to_phys,  # noqa: F401 — re-exported
    zero_coupling,
)


@register_dataclass_pytree
@dataclass
class Fourier:
    r"""Wavenumber grids for the Cartesian wall-bounded geometry.

    Broadcasting shapes match the spectral layout
    ``(ny, nz_spec, nx_spec)``.  The trailing padding slots
    (``nz_spec > nz - 1`` or ``nx_spec > nx // 2``) carry the
    placeholder wavenumbers of :func:`dnsjax.operators.pad_harmonics`:
    every per-mode operator there is regular and every field there zero,
    so zero RHS gives zero solution and the padding modes need no
    special-casing.

    Attributes
    ----------
    kx:
        Streamwise wavenumber, shape ``(1, 1, nx_spec)``, sharded on
        `$k_x$` (``np1``).
    kz:
        Spanwise wavenumber, shape ``(1, nz_spec, 1)``, sharded on
        `$k_z$` (``np0``).
    k_metric:
        Hermitian-symmetry weight: 2 for `$k_x > 0$`, 1 for `$k_x = 0$`
        (padding columns get 2 — inert, they only ever weight zero
        fields).
    k2:
        Squared horizontal wavenumber `$k_x^2 + k_z^2$`.
    mean_mask:
        Boolean mask that is ``True`` only at the mean mode
        `$(k_z, k_x) = (0, 0)$` (global index ``(0, 0)``; padding modes
        are appended at the end).  The mean mode is the only `$k^2 = 0$`
        mode, so this single mask serves the operator pin row, the
        influence-matrix mean branch, and all mean-mode physics
        (projections and bulk-velocity writes).

    The wavenumber arrays are global multi-device arrays: host-side
    consumers recompute them from the JAX-free
    :mod:`dnsjax.harmonics` sequences (`$\times\,2\pi/L$`), never
    ``np.asarray`` on these fields.
    """

    kx: Array = field(init=False)
    kz: Array = field(init=False)
    k_metric: Array = field(init=False)
    k2: Array = field(init=False)
    mean_mask: Array = field(init=False)

    def __post_init__(self) -> None:
        # The wavenumber vectors start as the ``operators`` wrappers'
        # arrays, replicated on the mesh, so ``device_put`` reshards
        # them on the devices; the arrays built in NumPy (the metric
        # and the mean mask) are placed by ``sharding.distribute``.
        a0, a1 = sharding.a0, sharding.a1
        kx = (
            (
                pad_harmonics(
                    real_harmonics(params.res.nx),
                    params.res.nx,
                    sharding.nx_spec_pad,
                )
                * 2
                * np.pi
                / params.geo.lx
            )
            .reshape(1, 1, -1)
            .astype(sharding.float_type)
        )
        kz = (
            (
                pad_harmonics(
                    complex_harmonics(params.res.nz),
                    params.res.nz,
                    sharding.nz_spec_pad,
                )
                * 2
                * np.pi
                / params.geo.lz
            )
            .reshape(1, -1, 1)
            .astype(sharding.float_type)
        )
        # One-hot at the mean mode (kz, kx) = (0, 0): the true
        # modes precede the padding, so it is global index (0, 0).
        mean = np.zeros((1, kz.shape[1], kx.shape[2]), dtype=bool)
        mean[0, 0, 0] = True

        self.kx = jax.device_put(kx, P(None, None, a1))
        self.kz = jax.device_put(kz, P(None, a0, None))
        self.k_metric = sharding.distribute(
            np.where(kx == 0, 1, 2).astype(sharding.float_type),
            P(None, None, a1),
        )
        self.k2 = jax.device_put(kx**2 + kz**2, P(None, a0, a1))
        self.mean_mask = sharding.distribute(mean, P(None, a0, a1))


fourier: Fourier = Fourier()


def build_cartesian_grid(
    ny: int,
    fd_order: int,
    wall_grid: str | None = None,
    grid_type: str | None = None,
    grid_stretch: float = 1.5,
) -> tuple[Array, Array, Array, Array]:
    r"""Build the Cartesian wall-normal grid, FD matrices and weights.

    Grid selection (precedence):

    1. *wall_grid*: load from file.
    2. *grid_type*: ``"tanh"`` for symmetric tanh stretching,
       ``"cgl"`` for default CGL.
    3. Default: CGL grid.

    Parameters
    ----------
    ny:
        Number of wall-normal grid points.
    fd_order:
        Finite-difference accuracy order (``res.fd_order``).
    wall_grid:
        Optional path to a custom wall-normal grid file.
        File format: one coordinate per line in
        wall-to-interior order (first line = top wall
        `$y = 1$`, last line = bottom wall `$y = -1$`).
        The code reverses to ascending order internally.
        Custom and tanh grids use composite polynomial
        integration weights instead of Clenshaw-Curtis, at the
        highest order up to *fd_order* whose weights are all
        positive (:func:`._base.quadrature_weights`).
    grid_type:
        Named grid type (``"cgl"`` or ``"tanh"``).
    grid_stretch:
        Stretching parameter for ``grid_type="tanh"``.

    Returns
    -------
    ys:
        Wall-normal grid on `$[-1, 1]$`, shape ``(ny,)``.
    D1:
        First-derivative FD matrix, shape ``(ny, ny)``.
    D2:
        Second-derivative FD matrix, shape ``(ny, ny)``.
    y_weights:
        Quadrature weights, shape ``(ny,)``.
    """
    if wall_grid is not None:
        grid_raw = np.loadtxt(wall_grid, dtype=np.float64)
        if len(grid_raw) != ny:
            raise ValueError(
                f"Wall grid file has {len(grid_raw)} points, expected ny={ny}"
            )
        grid = grid_raw[::-1].copy()
        if not np.isclose(grid[0], -1.0) or not np.isclose(grid[-1], 1.0):
            raise ValueError(
                "Cartesian wall grid must span [-1, 1]"
                f" (got [{grid[0]}, {grid[-1]}])"
            )
        ys = jnp.asarray(grid, dtype=sharding.float_type)
        w = quadrature_weights(
            lambda q: build_integration_weights(grid, q),
            fd_order,
            "Wall-normal",
            ny,
        )
        y_weights = jnp.asarray(w, dtype=sharding.float_type)
    elif grid_type == "tanh":
        grid = tanh_two_sided_grid(ny, grid_stretch)
        ys = jnp.asarray(grid, dtype=sharding.float_type)
        w = quadrature_weights(
            lambda q: build_integration_weights(grid, q),
            fd_order,
            "Wall-normal",
            ny,
        )
        y_weights = jnp.asarray(w, dtype=sharding.float_type)
    else:
        ys = -jnp.cos(
            jnp.arange(ny, dtype=sharding.float_type) * jnp.pi / (ny - 1)
        )
        y_weights = jnp.asarray(
            clenshaw_curtis_weights(ny), dtype=sharding.float_type
        )

    D1, D2 = build_diff_matrices(ys, fd_order)
    return ys, D1, D2, y_weights


# ── Pallas-backend banded operator builders ───────────────────────


def _build_Hk_band_gpu(
    D2: Array,
    k2: Array,
    dt: float,
    c: float,
    nu: float,
    p: int,
) -> Array:
    r"""Build `$H_k$` in banded storage for the Pallas backend.

    Banded analogue of :func:`_build_Hk_dense_gpu`, laid out as
    ``(Nkz, Nkx, Ny, 2p+1)``:
    `$H_k = (1/\Delta t) I - c \nu (D_2 - k^2 I)$` with Dirichlet
    no-slip identity rows at **both** walls.  The single `$H_k$` is
    shared by all three velocity components.
    """
    Ny = D2.shape[-1]
    band_D2 = _banded_from_dense(D2, p)
    diag = 1.0 / dt + c * nu * k2  # (Nkz, Nkx, 1)
    eN = _banded_diag_column(p, band_D2.dtype)  # identity wall row
    return _assemble_banded_operator(
        band_D2, -c * nu, diag, [(0, eN), (Ny - 1, eN)]
    )


def _build_Lk_dir_band_gpu(D2: Array, k2: Array, p: int) -> Array:
    r"""Build the **Dirichlet** `$L_k$` in banded storage.

    The `$\varphi \to v$` operator of the `$v$`-`$\omega_y$` scheme
    (``res.consistent_imm``; see :func:`_imm_iteration_vw`): the same
    `$L_k = D_2 - k^2 I$` as
    :func:`._cartesian_primitive_imm._build_Lk_band_gpu`, but with
    no-slip **identity** rows at both walls instead of Neumann `$D_1$`
    rows -- so a solve returns the `$v$` with `$v|_\text{wall} = 0$`
    whose interior Laplacian is the given `$\varphi$`.

    Unlike the Neumann build it needs **no mean-mode pin**: with
    Dirichlet walls the `$k^2 = 0$` system is the plain `$D_2$`
    two-point boundary-value problem, which is regular.  It is
    ``dt``-independent, like the Neumann build.
    """
    Ny = D2.shape[-1]
    band_D2 = _banded_from_dense(D2, p)  # (Ny, 2p+1)
    eN = _banded_diag_column(p, band_D2.dtype)  # identity wall row
    return _assemble_banded_operator(
        band_D2, 1.0, -k2, [(0, eN), (Ny - 1, eN)]
    )


def _build_Lk_dir_dense_gpu(D2: Array, k2: Array) -> Array:
    r"""Dense twin of :func:`_build_Lk_dir_band_gpu` (dense backend)."""
    Ny = D2.shape[-1]
    eye = jnp.eye(Ny, dtype=D2.dtype)
    Lk = D2[None, None, :, :] - k2[..., None] * eye
    zero_row = jnp.zeros(Ny, dtype=D2.dtype)
    e_0 = zero_row.at[0].set(1.0)
    e_Nm1 = zero_row.at[-1].set(1.0)
    return Lk.at[..., 0, :].set(e_0).at[..., -1, :].set(e_Nm1)


def _build_Hk_dense_gpu(
    D2: Array, k2: Array, dt: float, c: float, nu: float
) -> Array:
    r"""Build dense `$H_k$` on the device (dense backend only).

    Returns the implicit operator
    `$H_k = (1/\Delta t) I - c \nu (D_2 - k^2 I)$`
    with identity wall rows for no-slip Dirichlet BCs.
    The explicit counterpart `$H_k^-$` is applied matrix-free
    by :func:`_hk_minus_matvec`.
    """
    Ny = D2.shape[-1]
    eye = jnp.eye(Ny, dtype=D2.dtype)
    Lk_raw = D2[None, None, :, :] - k2[..., None] * eye

    Hk = (1.0 / dt) * eye - c * nu * Lk_raw

    # Dirichlet identity rows.
    zero_row = jnp.zeros(Ny, dtype=D2.dtype)
    e_0 = zero_row.at[0].set(1.0)
    e_Nm1 = zero_row.at[-1].set(1.0)
    Hk = Hk.at[..., 0, :].set(e_0).at[..., -1, :].set(e_Nm1)

    return Hk


def tilted_profile_arrays(us: Array, dy_us: Array) -> tuple[Array, Array]:
    r"""Base-flow / curl pair for a streamwise Cartesian profile.

    Given a streamwise profile `$U_s(y)$` and its wall-normal
    derivative `$U_s'(y)$` (both shape ``(Ny,)``), build the
    ``(3, Ny, 1, 1)`` base flow `$\mathbf{U} = U_s\,(\cos\theta, 0,
    \sin\theta)$` and its curl `$\nabla\times\mathbf{U} =
    (U_s'\sin\theta,\, 0,\, -U_s'\cos\theta)$`, split into the
    streamwise `$x$` and spanwise `$z$` components by the tilt angle
    `$\theta$` (``derived_params.cos_tilt`` / ``sin_tilt``).  Shared by
    the plane-Couette / plane-Poiseuille laminar constructors and their
    :mod:`dnsjax.analysis.transient_growth` ``frozen_profile_flow``
    hooks (an arbitrary total profile reuses the identical tilt split).
    """
    base = (
        jnp.zeros(
            (3, params.res.ny),
            dtype=sharding.float_type,
            out_sharding=sharding.no_shard,
        )
        .at[0]
        .set(us * derived_params.cos_tilt)
        .at[2]
        .set(us * derived_params.sin_tilt)[:, :, None, None]
    )
    curl = (
        jnp.zeros(
            (3, params.res.ny),
            dtype=sharding.float_type,
            out_sharding=sharding.no_shard,
        )
        .at[0]
        .set(dy_us * derived_params.sin_tilt)
        .at[2]
        .set(-dy_us * derived_params.cos_tilt)[:, :, None, None]
    )
    return base, curl


# ── CartesianFlow base dataclass ─────────────────────────────────────────

_WallBoundedOp = DenseJAXSolver | PerModeBandedPallasOperator


@register_dataclass_pytree
@dataclass
class CartesianFlow:
    r"""Precomputed data for wall-bounded Cartesian flows.

    Subclasses must set ``base_flow`` and ``curl_base_flow`` *after*
    calling ``super().__post_init__()``, which builds the wall-normal
    grid (``ys``; CGL by default), its quadrature weights
    (``y_weights``), the finite-difference matrices, and all per-mode
    IMM operators.  The pair is a parallel profile, ``(3, N, 1, 1)``
    with component 1 zero in both, which the convective base-flow
    coupling assumes (:func:`._base.convective_base_coupling`); a
    total-field flow sets both to zero.

    Attributes
    ----------
    D1:
        First-derivative FD matrix, a :class:`~._base.YMatrix`
        (``.dense`` is ``(Ny, Ny)``).
    D2:
        Second-derivative FD matrix, a :class:`~._base.YMatrix`.
    D1_bnd:
        Boundary rows `$D_1[0,:],\; D_1[-1,:]$`,
        shape ``(2, Ny)``.
    Lk_op:
        The `$dt$`-independent second-derivative solve, **per flag**:
        the Neumann-BC pressure Poisson operator with the primitive
        `$(v, p)$` IMM (:func:`._cartesian_primitive_imm._build_Lk_band_gpu`),
        or the Dirichlet `$\varphi \to v$` operator with
        ``res.consistent_imm`` (:func:`_build_Lk_dir_band_gpu`; the
        `$v$`-`$\omega_y$` scheme has no pressure).
    q1, q2:
        The horizontal potentials `$H_k^{-1} p_b$` of the primitive
        IMM's homogeneous columns; ``None`` -- and therefore static
        pytree aux-data, not traced leaves -- under
        ``res.consistent_imm``, whose influence columns carry no
        pressure (see :meth:`_derive_imm_homogeneous_data`).
    dt:
        Current time step, a 0-d array leaf: the steppers read it
        (instead of ``params.step.dt``) so the builder's ``set_dt``
        can change the step without retracing.  ``ab2_kappa`` is
        the companion AB2 step ratio
        `$\kappa = \Delta t_n/\Delta t_{n-1}$` (1 at fixed
        step).
    """

    dt: Array = field(init=False)
    ab2_kappa: Array = field(init=False)
    ys: Array = field(init=False)
    y_weights: Array = field(init=False)
    cfl_inv_spacing: Array = field(init=False)
    base_flow: Array = field(init=False)
    curl_base_flow: Array = field(init=False)
    base_flow_adv_padded: Array = field(init=False)
    D1: YMatrix = field(init=False)
    D2: YMatrix = field(init=False)
    D1_bnd: Array = field(init=False)
    Lk_op: _WallBoundedOp = field(init=False)
    Hk_op: _WallBoundedOp = field(init=False)
    v1: Array = field(init=False)
    v2: Array = field(init=False)
    q1: Array | None = field(init=False)
    q2: Array | None = field(init=False)
    M_inv: Array = field(init=False)
    h_bulk_response: Array = field(init=False)
    H_bulk_inv: Array = field(init=False)

    def __post_init__(self) -> None:
        r"""Build the grid, quadrature weights, FD matrices and operators.

        Builds the wall-normal grid on `$[-1, 1]$` (CGL by default,
        with Clenshaw-Curtis weights; a tanh or custom grid with
        composite polynomial weights; :func:`build_cartesian_grid`),
        the FD matrices `$D_1$` and `$D_2$`, and all per-mode IMM
        operators directly on the device.  Under the default pallas
        backend, `$L_k$` and `$H_k$` are assembled directly in banded
        storage (:func:`_build_Lk_dir_band_gpu` /
        :func:`_build_Hk_band_gpu`) and factored by the setup-checked
        no-pivot banded LU (:func:`solvers._build_pallas_operator`),
        with no `$(N_y, N_y)$` array materialized.  Under the dense
        backend they are built as full `$(N_y, N_y)$` blocks via
        :func:`_build_Lk_dir_dense_gpu` / :func:`_build_Hk_dense_gpu`
        and factorized by :class:`DenseJAXSolver`.  Homogeneous IMM data
        (``v1``, ``v2``, ``M_inv``, and the potentials ``q1``,
        ``q2`` of the primitive scheme) is derived from the GPU
        operator by :meth:`_derive_imm_homogeneous_data`, and the
        bulk response by :meth:`_precompute_bulk_response`, both
        under one ``jit`` (:func:`_imm_leaves`).

        ``res.consistent_imm`` selects the `$v$`-`$\omega_y$`
        formulation (:func:`_imm_iteration_vw`), whose `$L_k$` is the
        Dirichlet build; with the flag off, the legacy module's Neumann
        builds take its place, and everything else here is
        flag-independent.
        """
        self.ys, D1, D2, self.y_weights = build_cartesian_grid(
            params.res.ny,
            params.res.fd_order,
            params.geo.wall_grid,
            params.geo.grid_type,
            params.geo.grid_stretch,
        )

        derived_params.wall_normal_grid = [
            float(v) for v in np.asarray(self.ys)
        ]

        # Inverse local advection length scales for the CFL
        # diagnostic (:func:`dnsjax.measurements.get_cfl`),
        # per component (u, v, w), zero in the ny_y_pad rows.
        # Uniform directions use the spectral-resolution
        # spacing `$\Delta = L/n$`; switch to
        # ``padded_res.nx_padded`` / ``nz_padded`` for the
        # dealiased-grid convention.
        inv_sp = np.zeros(
            (3, params.res.ny + sharding.ny_y_pad),
            dtype=sharding.float_type,
        )
        inv_sp[0, : params.res.ny] = params.res.nx / params.geo.lx
        inv_sp[1, : params.res.ny] = 1.0 / local_grid_spacing(
            np.asarray(self.ys)
        )
        inv_sp[2, : params.res.ny] = params.res.nz / params.geo.lz
        self.cfl_inv_spacing = sharding.distribute(
            inv_sp[:, :, None, None], sharding.no_shard
        )

        self.D1 = YMatrix.from_dense(D1)
        self.D2 = YMatrix.from_dense(D2)
        self.D1_bnd = sharding.distribute(D1[[0, -1], :], sharding.no_shard)

        # Banded half-width: measured, not assumed.  Rows 0 and Ny-1
        # are overwritten with BC rows in every operator, so their own
        # stencil width need not fit.  Equals ``fd_order`` for the
        # direct-fit D2 of both flags.
        p = matrix_half_bandwidth(np.asarray(D2), (0, -1))
        dt = params.step.dt

        # Live-dt pytree leaves (class docstring; rebuilt by the
        # builder's ``set_dt`` with identical dtype/shape).
        self.dt = jnp.asarray(dt, dtype=sharding.float_type)
        self.ab2_kappa = jnp.ones((), dtype=sharding.float_type)

        # Solver-internal wavenumber arrays: (Nkz, Nkx, 1).  The mean
        # mask is a legacy-only operand (the pressure Poisson pins its
        # `$k^2 = 0$` plane), so it is built inside the branches that
        # need it.
        k2_s = fourier.k2[0, ..., None]

        if params.solver.backend == "pallas":
            # Pallas backend, the one-program-per-mode banded sweep
            # (docstring).  Lk and the single shared Hk are each one
            # operator group; build one at a time so the setup peak
            # never holds two unfactored operators at once.
            if params.res.consistent_imm:
                Lk_band = _build_Lk_dir_band_gpu(self.D2.dense, k2_s, p)
            else:
                from . import _cartesian_primitive_imm as prim

                mean_s = fourier.mean_mask[0, ..., None]
                Lk_band = prim._build_Lk_band_gpu(
                    self.D1.dense, self.D2.dense, k2_s, mean_s, p
                )
            self.Lk_op = _build_pallas_operator([Lk_band], "Lk")
            del Lk_band

            if params.step.adaptive:
                # Verify the no-pivot LU where the Helmholtz
                # diagonal is least dominant; adaptive rebuilds at
                # dt <= dt_max then skip the check
                # (solvers._factor_pallas_operator).
                _build_pallas_operator(
                    _hk_bands(params.step.dt_max, fourier, self),
                    "Hk(dt_max)",
                )
            self.Hk_op = _build_pallas_operator(
                _hk_bands(dt, fourier, self), "Hk"
            )
        else:
            # Dense backend, the parity/reference path: the full
            # `(Nkz, Nkx, Ny, Ny)` matrices are LU-factored donated (the
            # factors reuse their buffers); only the factors are kept.
            if params.res.consistent_imm:
                Lk_dense = _build_Lk_dir_dense_gpu(self.D2.dense, k2_s)
            else:
                from . import _cartesian_primitive_imm as prim

                mean_s = fourier.mean_mask[0, ..., None]
                Lk_dense = prim._build_Lk_dense_gpu(
                    self.D1.dense, self.D2.dense, k2_s, mean_s
                )
            self.Lk_op = DenseJAXSolver(Lk_dense)
            del Lk_dense
            self.Hk_op = _hk_dense_op(dt, fourier, self)

        # The influence-matrix columns and the bulk response, as one
        # compiled program taking this flow -- still under construction
        # -- as its argument; run eagerly, every operation and every
        # ``.solve``'s ``shard_map`` body compiles on its own.  A fresh
        # ``jit`` per build, since the traced body reads ``params``.
        leaves = jax.jit(lambda f, fl: _imm_leaves(f, fl))(fourier, self)
        for name, leaf in leaves.items():
            setattr(self, name, leaf)

    def _derive_imm_homogeneous_data(
        self, fourier_: Fourier, Nkz: int, Nkx: int, Ny: int
    ) -> None:
        r"""Fill the homogeneous IMM columns and ``M_inv``.

        A dispatcher on ``res.consistent_imm``, like
        :func:`_imm_iteration`: it builds the two unit wall vectors
        both schemes need, then hands them to the derivation that
        matches the operators :meth:`__post_init__` built.

        - **default** -- :meth:`_derive_vw_homogeneous_data`: the
          `$v$`-`$\omega_y$` scheme's columns are responses to a unit
          `$\varphi$` at a wall row, and carry no pressure (``q1``,
          ``q2`` stay ``None``).
        - **legacy** (flag off) --
          :func:`._cartesian_primitive_imm.derive_homogeneous_data`:
          the primitive scheme's columns solve a different chain, one
          solve shallower, and carry the horizontal potentials
          `$q_i = H_k^{-1} p_i$`.

        Both fill ``v1``, ``v2`` and ``M_inv``, and are re-run at a
        changed ``dt`` by :func:`_build_dt_leaves`.
        """
        # This run-once setup stays in the mode-outer (Nkz, Nkx, Ny)
        # layout: the influence-matrix einsums operate on it and the
        # results are transposed to field layout (Ny, Nkz, Nkx) at the
        # end.  ``.solve`` takes a mode-inner field, so each setup solve
        # is wrapped (transpose in, transpose out) to keep this layout.
        # A natively mode-inner setup would drop the wrappers, but it
        # would only relocate a one-time transpose (the hot path is
        # mode-inner already).
        e1_b = (
            jnp.zeros(
                (Nkz, Nkx, Ny),
                dtype=sharding.float_type,
                out_sharding=sharding.spec_imm_corr_shard,
            )
            .at[..., 0]
            .set(1.0)
        )
        e2_b = (
            jnp.zeros(
                (Nkz, Nkx, Ny),
                dtype=sharding.float_type,
                out_sharding=sharding.spec_imm_corr_shard,
            )
            .at[..., -1]
            .set(1.0)
        )

        if params.res.consistent_imm:
            self._derive_vw_homogeneous_data(fourier_, [e1_b, e2_b])
            return

        from . import _cartesian_primitive_imm as prim

        prim.derive_homogeneous_data(self, fourier_, [e1_b, e2_b])

    def _derive_vw_homogeneous_data(
        self,
        fourier_: Fourier,
        e_cols: list[Array],
    ) -> None:
        r"""Influence columns and matrix of the `$v$`-`$\omega_y$` scheme.

        The scheme (:func:`_imm_iteration_vw`) splits the
        wall-normal-velocity update into two second-order solves,
        `$H_k \varphi = \ldots$` then `$L_k v = \varphi$` with
        `$v|_\text{wall} = 0$`.  That leaves the two wall values of
        `$\varphi$` free, and they are exactly the two degrees of
        freedom the second boundary condition `$(D_1 v)|_\text{wall}
        = 0$` must fix -- the same capacitance-matrix structure as the
        primitive IMM, one solve chain deeper.

        Column `$b$` is therefore the response to a unit `$\varphi$` at
        wall row `$b$`:

        .. math::
            \varphi_b = H_k^{-1} e_b, \qquad
            v_b = L_k^{-1} (\varphi_b)_P , \qquad
            M_{jb} = (D_1 v_b)\big|_{\text{wall}_j}

        (`$(\cdot)_P$` = wall rows zeroed, since `$v$` itself vanishes
        there).  Both operators carry identity wall rows, so
        `$\varphi_b|_{\text{wall}_b} = 1$` exactly and the runtime
        superposition needs no further solve.

        `$M$` is inverted in closed form.  It is well conditioned --
        `$\mathrm{cond}(M) \in [1.00, 1.01]$` measured over
        `$N_y \in [25, 97]$`, `$k^2 \in [0.04, 4\times10^3]$`,
        `$\Delta t \in [10^{-4}, 10^{-1}]$` -- so it needs no
        rescaling; ``det`` is merely *small* at
        small `$\Delta t$` (`$\sim 10^{-9}$`), which is scale, not
        degeneracy.  At the mean mode `$v \equiv 0$` by continuity, so
        ``M_inv`` and the columns are zeroed outright and the runtime
        correction vanishes there (the mean plane of the `$\varphi$`
        solve carries the packed `$u_{00}$` momentum instead -- see
        :func:`_imm_iteration_vw`).

        Parameters
        ----------
        fourier_:
            Wavenumber grids (uses ``mean_mask``).
        e_cols:
            The two unit wall vectors, mode-outer ``(Nkz, Nkx, Ny)``.
        """
        v_cols = []
        for e_b in e_cols:
            phi_b = self.Hk_op.solve(e_b.transpose(2, 0, 1)).transpose(1, 2, 0)
            rhs_v = phi_b.at[..., 0].set(0.0).at[..., -1].set(0.0)
            v_cols.append(
                self.Lk_op.solve(rhs_v.transpose(2, 0, 1)).transpose(1, 2, 0)
            )

        M00 = jnp.einsum("j, zxj -> zx", self.D1_bnd[0], v_cols[0])
        M01 = jnp.einsum("j, zxj -> zx", self.D1_bnd[0], v_cols[1])
        M10 = jnp.einsum("j, zxj -> zx", self.D1_bnd[-1], v_cols[0])
        M11 = jnp.einsum("j, zxj -> zx", self.D1_bnd[-1], v_cols[1])

        is_mean = fourier_.mean_mask[0]
        det = M00 * M11 - M01 * M10
        safe_det = jnp.where(is_mean, 1.0, det)
        self.M_inv = jnp.stack(
            [
                jnp.stack(
                    [
                        jnp.where(is_mean, 0.0, M11 / safe_det),
                        jnp.where(is_mean, 0.0, -M01 / safe_det),
                    ],
                    axis=-1,
                ),
                jnp.stack(
                    [
                        jnp.where(is_mean, 0.0, -M10 / safe_det),
                        jnp.where(is_mean, 0.0, M00 / safe_det),
                    ],
                    axis=-1,
                ),
            ],
            axis=-2,
        )

        self.v1, self.v2 = (
            jnp.where(fourier_.mean_mask, 0.0, v.transpose(2, 0, 1))
            for v in v_cols
        )

        # No pressure in this scheme, and the matching `$\varphi$`
        # columns would be dead (:func:`_imm_iteration_vw` stage 5), so
        # neither is stored.  Static aux-data, not leaves.
        self.q1 = self.q2 = None

    def _precompute_bulk_response(
        self, fourier_: Fourier, Nkz: int, Nkx: int, Ny: int
    ) -> None:
        r"""Precompute the mean-mode Helmholtz response to a body force.

        Solves `$H_k\,h = \mathbf{1}$` (unit uniform RHS, zero Dirichlet
        wall BCs) at the mean mode `$(k_x, k_z) = (0, 0)$`.  The response
        `$h(y)$` is the velocity profile produced by a unit uniform
        **body force** over one implicit time step -- `$H_k$` is
        `$I/\Delta t - c\nu L$`, so its RHS carries accelerations, and
        the scaling `$G$` below is therefore
        `$-\partial p'/\partial s = -\Pi$`, not `$+\Pi$` (the sign the
        ``-dPds'`` diagnostic reports).  Its bulk
        `$H = \int_{-1}^{1} h\,dy / 2$` gives the scaling needed to zero
        a perturbation bulk velocity component:

        .. math::
            G = -\frac{U_{b,\mathrm{pert}}}{H}, \qquad
            \bar{u}' \;\leftarrow\; \bar{u}' + G\,h

        which is equivalent to adding a uniform body force `$G$` to the
        mean-mode Helmholtz RHS before solving.

        Used by both ``constant_bulk_velocity`` (streamwise) and
        ``block_mean_spanwise_velocity`` (spanwise); the `$H_k$` operator
        at the mean mode is the same for all horizontal velocity
        components, so a single response `$h$` serves both directions.
        """
        if (
            params.phys.driving != "constant_bulk_velocity"
            and not params.phys.block_mean_spanwise_velocity
        ):
            self.h_bulk_response = jnp.zeros(
                Ny,
                dtype=sharding.float_type,
                out_sharding=sharding.no_shard,
            )
            self.H_bulk_inv = jnp.zeros((), dtype=sharding.float_type)
            return

        # Unit uniform RHS at the mean mode only (``mean_mask``;
        # all other modes, padding included, get zero RHS), zero
        # wall BCs.  Solver-internal layout (Nkz, Nkx, Ny).
        ones_vec = (
            jnp.ones(Ny, dtype=sharding.float_type)
            .at[0]
            .set(0.0)
            .at[-1]
            .set(0.0)
        )
        rhs = jnp.where(fourier_.mean_mask[0, ..., None], ones_vec, 0.0)

        # Mode-outer setup RHS; wrap the mode-inner ``.solve`` (run once;
        # see ``_derive_imm_homogeneous_data``).
        h_full = self.Hk_op.solve(rhs.transpose(2, 0, 1)).transpose(1, 2, 0)

        # ``reshard`` (not ``device_put``): this method also runs
        # inside the jitted ``set_dt`` rebuild, where placing a
        # traced value is expressed as a resharding.
        self.h_bulk_response = jax.sharding.reshard(
            extract_mean_mode(h_full.transpose(2, 0, 1)[None])[0],
            sharding.no_shard,
        )
        H_bulk = jnp.dot(self.y_weights, self.h_bulk_response) / 2
        self.H_bulk_inv = 1.0 / H_bulk


def build_poisson_operator(
    flow_: CartesianFlow, fourier_: Fourier
) -> _WallBoundedOp:
    r"""Factor the Neumann-BC pressure Poisson operator on demand.

    `$L_k = D_2 - k^2 I$` with `$D_1$` Neumann rows at both walls and
    an identity pin on the `$k^2 = 0$` (mean) mode -- the operator
    :func:`._cartesian_primitive_imm._build_Lk_band_gpu` /
    ``_build_Lk_dense_gpu`` assemble, factored through the same
    backend dispatch ``CartesianFlow.__post_init__`` uses for its own
    operators.

    ``__post_init__`` builds this operator into ``flow.Lk_op`` only under
    ``res.consistent_imm = False``; the default `$v$`-`$\omega_y$` scheme
    puts a **Dirichlet** Laplacian there instead and never forms a
    pressure.  This entry point serves the consumers that want the
    pressure under either flag, such as the difference-field pressure of
    two lockstep states for their wall-normal-resolved budget.  The two
    Neumann builders stay in the legacy module, where all three
    geometries name theirs identically (splitting one of the three would
    cost that symmetry for nothing); the import is the deferred one of
    the flag-off branches.

    The operator is `$\Delta t$`-independent, so nothing rebuilds it
    when an adaptive step changes ``dt`` -- but it is **not free**:
    the factors are a second `$(N_{k_z}, N_{k_x}, N_y, 2p+1)$` banded
    set, the size of ``Lk_op``.  Build it once and hold it, and only
    when the consumer is enabled.
    """
    from . import _cartesian_primitive_imm as prim

    k2_s = fourier_.k2[0, ..., None]
    mean_s = fourier_.mean_mask[0, ..., None]
    if params.solver.backend == "pallas":
        p_band = matrix_half_bandwidth(np.asarray(flow_.D2.dense), (0, -1))
        band = prim._build_Lk_band_gpu(
            flow_.D1.dense, flow_.D2.dense, k2_s, mean_s, p_band
        )
        return _build_pallas_operator([band], "Lp")
    return DenseJAXSolver(
        prim._build_Lk_dense_gpu(flow_.D1.dense, flow_.D2.dense, k2_s, mean_s)
    )


def _hk_bands(
    dt: float | Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> list[Array]:
    r"""Assemble the banded `$H_k$` group at *dt* (pallas backend).

    Single-sources the band assembly for the setup-checked build, the
    adaptive ``dt_max`` stability pre-check, and the jitted ``set_dt``
    rebuild (:func:`_build_dt_leaves`).

    The half-width is read back from the already-factored (and
    ``dt``-independent) `$L_k$`, whose ``L`` factor is
    ``(Ny, p, Nkz, Nkx)`` -- a static shape, so this works inside
    ``jit`` where a host-side ``matrix_half_bandwidth`` on the traced
    ``D2`` could not.
    """
    k2_s = fourier_.k2[0, ..., None]
    return [
        _build_Hk_band_gpu(
            flow_.D2.dense,
            k2_s,
            dt,
            params.step.implicitness,
            1.0 / params.phys.re,
            flow_.Lk_op.L.shape[1],
        )
    ]


def _hk_dense_op(
    dt: float | Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> DenseJAXSolver:
    r"""Factored dense `$H_k$` at *dt* (dense backend)."""
    k2_s = fourier_.k2[0, ..., None]
    return DenseJAXSolver(
        _build_Hk_dense_gpu(
            flow_.D2.dense,
            k2_s,
            dt,
            params.step.implicitness,
            1.0 / params.phys.re,
        )
    )


def _build_dt_leaves(
    dt: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> dict[str, object]:
    r"""Rebuild every ``dt``-dependent flow leaf at the traced *dt*.

    The pure counterpart of the ``__post_init__`` operator/IMM setup,
    jitted by the builder's ``set_dt``: assemble the `$H_k$` band(s)
    at *dt*, factor them **unchecked**
    (:func:`solvers._factor_pallas_operator` -- the checked build ran
    at setup, and under ``step.adaptive`` additionally at ``dt_max``,
    the dominance-weakest point), then re-run the unmodified IMM
    derivation on a trace-local shallow copy of *flow_* and collect
    the refreshed leaves (:func:`_imm_leaves`, which the setup runs
    too).  `$L_k$` is ``dt``-independent and shared.
    The returned leaves match the stored ones in
    shape/dtype/sharding, so swapping them onto the flow singleton
    retraces nothing.
    """
    new = copy.copy(flow_)
    new.dt = dt
    if params.solver.backend == "pallas":
        new.Hk_op = _factor_pallas_operator(_hk_bands(dt, fourier_, new))
    else:
        new.Hk_op = _hk_dense_op(dt, fourier_, new)
    return {"dt": new.dt, "Hk_op": new.Hk_op, **_imm_leaves(fourier_, new)}


# The leaves the influence-matrix setup assigns; ``q1``/``q2`` are
# ``None`` under the default scheme (:class:`CartesianFlow`).
_IMM_LEAVES = (
    "v1",
    "v2",
    "q1",
    "q2",
    "M_inv",
    "h_bulk_response",
    "H_bulk_inv",
)


def _imm_leaves(fourier_: Fourier, flow_: CartesianFlow) -> dict[str, object]:
    r"""The influence-matrix leaves of *flow_*'s current ``Hk_op``.

    :meth:`CartesianFlow._derive_imm_homogeneous_data` and
    :meth:`CartesianFlow._precompute_bulk_response` on a trace-local
    shallow copy, returned by name (``None``-valued ones included).
    Shared by the setup, which jits it with the flow under
    construction as the argument (:meth:`CartesianFlow.__post_init__`),
    and the ``set_dt`` rebuild (:func:`_build_dt_leaves`), so the two
    cannot drift apart.
    """
    new = copy.copy(flow_)
    dims = (sharding.nz_spec, sharding.nx_spec, params.res.ny)
    new._derive_imm_homogeneous_data(fourier_, *dims)
    new._precompute_bulk_response(fourier_, *dims)
    return {name: getattr(new, name) for name in _IMM_LEAVES}


# ── Solver functions ─────────────────────────────────────────────────────


def _curl_fn(
    state: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> Array:
    """Spectral curl with 1D FD in y and spectral derivatives in x and z."""
    u, v, w = state[0], state[1], state[2]

    # Stack (u, w) y-leading (N_y, 2, ...) so the two D1 y-derivatives
    # for the curl are one batched GEMM that contracts the leading
    # wall-normal axis transpose-free; unstack back to 3-d.
    dy_uw = apply_y_matrix(
        flow_.D1, jnp.stack([u, w], axis=1), component_axis=1
    )
    dy_u, dy_w = dy_uw[:, 0], dy_uw[:, 1]

    dx_v = 1j * fourier_.kx * v
    dz_v = 1j * fourier_.kz * v
    dx_w = 1j * fourier_.kx * w
    dz_u = 1j * fourier_.kz * u

    omega_x = dy_w - dz_v
    omega_y = dz_u - dx_w
    omega_z = dx_v - dy_u

    return jnp.array([omega_x, omega_y, omega_z])


def _linear_coupling(
    state: Array,
    fourier_: Fourier,
    base_flow: Array | None = None,
    curl_base_flow: Array | None = None,
) -> Array | None:
    r"""The base-flow coupling and the moving-frame term, spectral.

    `$L(\mathbf{U}; \mathbf{u}') = -\mathrm{i}(k_x U_x + k_z U_z)
    \mathbf{u}' + v'\,(c_z, 0, -c_x)$`
    (:func:`._base.convective_base_coupling`) about the profile pair
    *base_flow*, *curl_base_flow*, plus the frame term
    `$+ i k_x U_{grid} \mathbf{u}'$` in a moving frame
    (``derived_params.u_grid``): mode-diagonal, FFT-free and free of
    wall-normal derivatives.  The two terms :func:`_get_rhs_core` and
    :func:`_l_bf` share (the former takes the frame term alone, and
    forms the coupling through :func:`._base.base_shear` and
    :func:`._base.add_base_advection`), the frame term on a line of its
    own so that it survives for a flow without a profile, which passes
    no pair.  ``None`` when neither applies.  :func:`_l_bf` passes the
    pair an optimization barrier returned
    (:func:`._base.l_bf_operands`).
    """
    out = None
    if base_flow is not None:
        out = convective_base_coupling(
            state, base_flow, curl_base_flow, fourier_.kx, fourier_.kz
        )
    u_grid = derived_params.u_grid
    if u_grid != 0:
        frame = (1j * u_grid) * fourier_.kx * state
        out = frame if out is None else out + frame
    return out


def _l_bf(
    state: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> Array:
    r"""The linear coupling, FFT-free.

    The base-flow coupling and the moving-frame term
    (:func:`_linear_coupling`), the same expressions :func:`_get_rhs_core`
    adds, and with ``params.step.implicit_mean_coupling`` (default on) the
    *instantaneous mean-flow* coupling `$L_{mf} = \mathbf{u}' \times
    \nabla\times\bar{\mathbf{u}}' + \bar{\mathbf{u}}' \times
    \boldsymbol{\omega}'$` (:func:`._base.base_flow_coupling`), the mean
    part of the rotational self-advection that
    :func:`~dnsjax.rhs.get_nonlin` forms in physical space.
    `$\bar{\mathbf{u}}' =$` ``extract_mean_mode(u')`` is a ``psum``
    (FFT-free), and `$\nabla\times\bar{\mathbf{u}}' =
    \overline{\boldsymbol{\omega}}'$` because the curl is linear and
    mode-diagonal, so the mean coupling costs one :func:`_curl_fn` and one
    collective; with it off, ``_l_bf`` forms neither.

    The CN/AB2 scheme (``step.scheme == "cnab2"``) and the split
    corrector advance this *linear* term implicitly (Crank-Nicolson)
    while the explicit remainder `$\text{get\_rhs} - L_{bf}$` is the
    self-advection less its mean part (``step_cnab2`` in
    :mod:`dnsjax.timestep`): implicit, neither the base flow's advective
    CFL `$|k_x U_x + k_z U_z|\,\Delta t$` nor the mean flow's bounds the
    step.  See the ``TimeStepping`` docstring in :mod:`dnsjax.parameters`
    for the split-consistency argument.  A flow with nothing to form
    (no profile, mean coupling off, laboratory frame) gets zeros.
    """
    if has_base_profile():
        operand, base_flow, curl_base_flow = l_bf_operands(state, flow_)
        out = _linear_coupling(operand, fourier_, base_flow, curl_base_flow)
    else:
        out = _linear_coupling(state, fourier_)
    if params.step.implicit_mean_coupling:
        # One collective for the pair: this runs once per corrector
        # iteration under cnab2 / the split corrector, and the psum is
        # latency-bound (:func:`extract_mean_modes`).
        omega = _curl_fn(state, fourier_, flow_)
        mean_u, mean_om = extract_mean_modes(state, omega)
        l_mf = base_flow_coupling(
            state, omega, mean_u[:, :, None, None], mean_om[:, :, None, None]
        )
        out = l_mf if out is None else out + l_mf
    out = l_bf_output(out)
    return zero_coupling() if out is None else out


# Per-direction CFL column names, matching the physical-space
# component order (u, v, w) = (x, y, z).
CFL_NAMES: tuple[str, str, str] = ("CFL_x", "CFL_y", "CFL_z")


def _get_rhs_core(
    state: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
    measure_fn: Callable[[Array, Array], dict[str, Array]] | None,
) -> Array | tuple[Array, dict[str, Array]]:
    r"""Evaluate non-linear RHS terms (optionally measured).

    The rotational self-advection `$\mathbf{u}' \times
    \boldsymbol{\omega}'$` (:func:`~dnsjax.rhs.get_nonlin`, on the padded
    physical grid) plus the convective base-flow coupling and the
    moving-frame term `$+ i k_x U_{grid} \mathbf{u}'$`.  The coupling's
    pointwise part, `$v'\,(c_z, 0, -c_x)$`, rides the physical product
    (:func:`._base.base_shear`); its advection by the profile and the
    frame term are added spectrally, in the pass that follows the
    transforms (:func:`._base.add_base_advection`): mode-diagonal, and
    the frame term divergence-free, so the pressure projection is
    untouched (see
    :func:`~dnsjax.geometries.wall_bounded._base.pad_base_flow`).
    :func:`_l_bf` forms the same coupling whole, spectrally
    (:func:`_linear_coupling`).
    """
    profile = has_base_profile()
    rhs = get_nonlin(
        state,
        None,
        None,
        spec_to_phys_2d,
        phys_to_spec_2d,
        lambda s: _curl_fn(s, fourier_, flow_),
        measure_fn,
        base_shear=(
            base_shear(flow_.base_flow, flow_.curl_base_flow)
            if profile
            else None
        ),
    )
    nonlin, measurements = (rhs, None) if measure_fn is None else rhs
    # The frame term alone: ``None`` in the laboratory frame.
    frame = _linear_coupling(state, fourier_)
    if profile:
        nonlin = add_base_advection(
            nonlin, state, flow_.base_flow, fourier_.kx, fourier_.kz, frame
        )
    elif frame is not None:
        nonlin = nonlin + frame
    return nonlin if measure_fn is None else (nonlin, measurements)


def _get_rhs(
    state: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> Array:
    """Evaluate non-linear RHS terms."""
    return _get_rhs_core(state, fourier_, flow_, None)


def _get_rhs_measured(
    state: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> tuple[Array, dict[str, Array]]:
    """Evaluate non-linear RHS terms + CFL measurements."""

    def _measure(u_phys: Array, omega_phys: Array) -> dict[str, Array]:
        return get_cfl(
            u_phys,
            flow_.base_flow_adv_padded,
            flow_.cfl_inv_spacing,
            CFL_NAMES,
            flow_.dt,
        )

    return _get_rhs_core(state, fourier_, flow_, _measure)


def _hk_minus_matvec(
    u: Array,
    flow_: CartesianFlow,
    fourier_: Fourier,
) -> Array:
    r"""Apply the explicit-side Helmholtz operator `$H_k^- u$`.

    Matrix-free evaluation of `$H_k^- u$`:
    `$\tfrac{1}{\Delta t} u + (1 - c) \nu (D_2 u - k^2 u)$`
    in the interior, with identity wall rows
    (`$u|_\text{wall}$` unchanged).

    Parameters
    ----------
    u:
        Field, shape ``(Ny, Nkz, Nkx)``.
    flow_:
        Cartesian flow data (uses ``D2``).
    fourier_:
        Wavenumber grids (uses ``k2``).
    """
    dt = flow_.dt
    c = params.step.implicitness
    nu = 1.0 / params.phys.re
    D2u = apply_y_matrix(flow_.D2, u)
    out = (1.0 / dt) * u + (1.0 - c) * nu * (D2u - fourier_.k2 * u)
    return out.at[0].set(u[0]).at[-1].set(u[-1])


def _from_solver(
    state: Array, fourier_: Fourier, flow_: CartesianFlow
) -> Array:
    r"""Evolved scalars `$(\varphi, v, \omega_y)$` to physical `$(u, v, w)$`.

    Stage 7 of :func:`_imm_iteration_vw`, as a state map:

    .. math::
        u = \frac{i}{k^2}(k_x D_1 v - k_z \omega_y), \qquad
        w = \frac{i}{k^2}(k_z D_1 v + k_x \omega_y)

    with `$v$` carried through untouched (slot 1 is the same component
    either way) and the `$k^2 = 0$` plane an identity: there
    `$\varphi$` and `$\omega_y$` are structurally zero, so those two
    slots carry `$u_{00}$` and `$w_{00}$` themselves -- which makes
    the mean-plane unpacking part of this map rather than a separate
    stage.  Private to the pass: the carried state is physical, so
    nothing outside :func:`_imm_iteration_vw` needs either direction.
    """
    v = state[1]
    dy_v = apply_y_matrix(flow_.D1, v)
    mean_mask = fourier_.mean_mask
    k2_safe = jnp.where(mean_mask, 1.0, fourier_.k2)
    u = 1j * (fourier_.kx * dy_v - fourier_.kz * state[2]) / k2_safe
    w = 1j * (fourier_.kz * dy_v + fourier_.kx * state[2]) / k2_safe
    return jnp.array(
        [
            jnp.where(mean_mask, state[0], u),
            v,
            jnp.where(mean_mask, state[2], w),
        ]
    )


def _to_solver(state: Array, fourier_: Fourier, flow_: CartesianFlow) -> Array:
    r"""Physical `$(u, v, w)$` to evolved scalars `$(\varphi, v, \omega_y)$`.

    Stage 1 of :func:`_imm_iteration_vw`, the inverse of
    :func:`_from_solver` on discretely solenoidal fields:
    `$\varphi = L v$` (`$L = D_2 - k^2$`) and
    `$\omega_y = i k_z u - i k_x w$`, identity on `$v$` and on the
    `$k^2 = 0$` plane.

    Not a bijection in the other direction: the pair
    `$(\varphi, \omega_y)$` has no room for the horizontal divergence
    `$\chi = i k_x u + i k_z w$`, which continuity *defines* as
    `$-D_1 v$`.  A non-solenoidal input therefore keeps its `$\chi$`
    only in the *physical* state the pass was handed -- where the
    nonlinear term sees it for one step, exactly as in the primitive
    scheme -- and loses it at stage 7's reconstruction.  `$\varphi$`'s
    wall rows come out as `$(D_2 v)|_\text{wall}$` here, which is the
    scheme's one approximation; the bound is in
    :func:`_imm_iteration_vw`.
    """
    v = state[1]
    phi = apply_y_matrix(flow_.D2, v) - fourier_.k2 * v
    omega = 1j * fourier_.kz * state[0] - 1j * fourier_.kx * state[2]
    mean_mask = fourier_.mean_mask
    return jnp.array(
        [
            jnp.where(mean_mask, state[0], phi),
            v,
            jnp.where(mean_mask, state[2], omega),
        ]
    )


#: ``stats.dat`` column names for the mean-mode driving this geometry
#: applies (:func:`_apply_bulk_corrections`).  The sign is the applied
#: **forcing** `$-\partial p'/\partial s$`, positive when it accelerates
#: the flow -- carried in the name so a reader cannot mistake it for the
#: pressure gradient.  ``s`` is the tilted streamwise direction, ``n``
#: the spanwise one.
DRIVING_KEY_S = "-dPds'"
DRIVING_KEY_N = "-dPdn'"


def mean_driving_from_profile(
    mean_u: Array, flow_: CartesianFlow
) -> dict[str, Array]:
    r"""Wall-shear **inference** of the driving, from a `$(0,0)$` profile.

    The mean-mode momentum balance, integrated across the channel with
    `$\bar{u}|_\text{wall} = 0$` and the mean-mode nonlinear term
    contributing nothing (its bulk is a wall flux of `$\overline{uv}$`):

    .. math::
        \frac{d U_b'}{dt} = -\Pi + \nu\,\frac{\partial_y \bar{u}|_{+1}
        - \partial_y \bar{u}|_{-1}}{2},

    with `$\Pi$` the `$(0,0)$` mode of `$\partial p/\partial s$` and
    the applied force therefore `$-\Pi$` (the codebase convention;
    :mod:`dnsjax.ic.mean_mode` derives it).  So a constraint holding
    `$U_b'$` fixed applies exactly the force
    `$-\Pi = -\nu\,(\tau_t - \tau_b)/2$`, i.e. infers a gradient
    `$\Pi = \nu\,(\tau_t - \tau_b)/2$` -- the same number
    :func:`_apply_bulk_corrections` applies, up to the time
    discretization.  What the returned dict holds is the **force**
    `$-\Pi$`, which is what its ``-dPds'`` / ``-dPdn'`` keys say;
    keys and sign match ``_apply_bulk_corrections`` exactly.

    The body of :func:`mean_driving` on the `$(3, N_y)$` mean profile,
    for callers that already hold one, sparing them a second
    latency-bound collective
    (:func:`~dnsjax.geometries.wall_bounded._base.extract_mean_mode`).
    The map is also **linear** in *mean_u*, so the driving *difference*
    between two states is this map of their profile difference, with no
    collective of its own (a difference diagnostic of two states takes
    it so).
    """
    cbv = params.phys.driving == "constant_bulk_velocity"
    if not (cbv or params.phys.block_mean_spanwise_velocity):
        return {}
    nu = 1.0 / params.phys.re
    out: dict[str, Array] = {}
    if cbv:
        mean_us = (
            mean_u[0] * derived_params.cos_tilt
            + mean_u[2] * derived_params.sin_tilt
        )
        sh = flow_.D1_bnd @ mean_us  # (2,) = [bottom, top]
        out[DRIVING_KEY_S] = -nu * (sh[1] - sh[0]) / 2
    if params.phys.block_mean_spanwise_velocity:
        mean_un = (
            -mean_u[0] * derived_params.sin_tilt
            + mean_u[2] * derived_params.cos_tilt
        )
        sh = flow_.D1_bnd @ mean_un
        out[DRIVING_KEY_N] = -nu * (sh[1] - sh[0]) / 2
    return out


def mean_driving(state: Array, flow_: CartesianFlow) -> dict[str, Array]:
    r"""Wall-shear **inference** of the driving, from a state alone.

    :func:`mean_driving_from_profile` on the state's `$(0,0)$` mode;
    that function carries the derivation, the keys and the sign.  The
    ``extract_mean_mode`` collective is skipped outright when no
    driving constraint is active.

    ``stats.dat`` reports the applied value; this inference serves the
    flows' ``get_driving`` (:class:`~dnsjax.flow_spec.FlowSpec`: the
    ``t = t0`` row) and is the independent check the driving test pins
    the applied value against.
    """
    if not (
        params.phys.driving == "constant_bulk_velocity"
        or params.phys.block_mean_spanwise_velocity
    ):
        return {}
    return mean_driving_from_profile(extract_mean_mode(state).real, flow_)


def _apply_bulk_corrections(
    u_new: Array,
    w_new: Array,
    mean_mask: Array,
    flow_: CartesianFlow,
) -> tuple[Array, Array, dict[str, Array]]:
    r"""Mean-mode bulk-velocity projections (both schemes).

    Stages 8-9 of :func:`._cartesian_primitive_imm._imm_iteration_vp`,
    shared verbatim with :func:`_imm_iteration_vw`: rank-1
    Sherman-Morrison updates that zero the perturbation bulk velocity
    along the streamwise `$(\cos\theta, 0, \sin\theta)$` direction
    (``constant_bulk_velocity``) and/or the spanwise
    `$(-\sin\theta, 0, \cos\theta)$` one
    (``block_mean_spanwise_velocity``).  They are orthogonal projections
    and do not interfere.

    Both share one response profile, ``h_bulk_response``, from the
    mean-mode `$H_k$` alone
    (:meth:`CartesianFlow._precompute_bulk_response`), so it is
    independent of how the mean plane was solved -- which lets the
    `$v$`-`$\omega_y$` scheme reuse this unchanged even though its mean
    plane rides the packed `$\varphi$`/`$\omega$` slots.

    Also returns the applied driving as a dict of 0-d diagnostics
    (:data:`DRIVING_KEY_S` / :data:`DRIVING_KEY_N`), which the stepper
    threads out as the corrector's *aux*
    (:func:`dnsjax.timestep.make_stepper`).  The value is the rank-1
    correction's own scalar prefactor -- the uniform body force added to
    the mean-mode Helmholtz RHS, i.e. `$-\partial p'/\partial s = -\Pi$`
    in the convention of :mod:`dnsjax.ic.mean_mode` -- so nothing is
    recomputed and no sign can drift between what is applied and what is
    reported.  Empty when neither knob is on, and only the **converged**
    corrector iterate's dict survives the step.
    """
    if not (
        params.phys.driving == "constant_bulk_velocity"
        or params.phys.block_mean_spanwise_velocity
    ):
        return u_new, w_new, {}

    # The mean-mode profiles, extracted once for both corrections, as
    # two operands rather than one ``jnp.stack`` (a field-sized copy:
    # :func:`extract_mean_modes`).
    mean_u_c, mean_w_c = extract_mean_modes(u_new[None], w_new[None])
    mean_u, mean_w = mean_u_c[0].real, mean_w_c[0].real

    u_corr = 0.0
    w_corr = 0.0
    aux: dict[str, Array] = {}

    if params.phys.driving == "constant_bulk_velocity":
        mean_us = (
            mean_u * derived_params.cos_tilt + mean_w * derived_params.sin_tilt
        )
        bulk_us = jnp.dot(flow_.y_weights, mean_us) / 2
        # The applied body force, i.e. ``-Pi_s`` -- not ``Pi_s``,
        # which is the pressure gradient (``ic.mean_mode``).
        force_s = -bulk_us * flow_.H_bulk_inv
        aux[DRIVING_KEY_S] = force_s
        G_s = force_s * flow_.h_bulk_response
        u_corr = u_corr + G_s * derived_params.cos_tilt
        w_corr = w_corr + G_s * derived_params.sin_tilt

    if params.phys.block_mean_spanwise_velocity:
        # The streamwise correction (cos θ, sin θ) is orthogonal to the
        # spanwise direction (-sin θ, cos θ), so mean_u / mean_w from
        # before the correction give the correct spanwise projection.
        mean_un = (
            -mean_u * derived_params.sin_tilt
            + mean_w * derived_params.cos_tilt
        )
        bulk_un = jnp.dot(flow_.y_weights, mean_un) / 2
        force_n = -bulk_un * flow_.H_bulk_inv  # the applied ``-Pi_n``
        aux[DRIVING_KEY_N] = force_n
        G_n = force_n * flow_.h_bulk_response
        u_corr = u_corr - G_n * derived_params.sin_tilt
        w_corr = w_corr + G_n * derived_params.cos_tilt

    return (
        u_new + jnp.where(mean_mask, u_corr[:, None, None], 0.0),
        w_new + jnp.where(mean_mask, w_corr[:, None, None], 0.0),
        aux,
    )


def _imm_iteration_vw(
    velocity_n: Array,
    velocity_j: Array,
    nonlin_n: Array,
    nonlin_j: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> tuple[Array, Array, dict[str, Array]]:
    r"""`$v$`-`$\omega_y$` step (``res.consistent_imm``).

    The wall-normal velocity and the wall-normal vorticity
    `$\omega_y = i k_z u - i k_x w$` are advanced instead of the three
    velocity components, and `$(u, w)$` are *reconstructed* from them.
    Pressure is eliminated exactly (discretely, not only formally) and
    never appears.

    The state stays **physical** `$(u, v, w)$` in both flag states:
    stage 1 re-derives `$(\varphi^n, \omega_y^n)$` from it
    (:func:`_to_solver`) and the exit reconstructs `$(u, w)$` back
    (:func:`_from_solver`), so the evolved scalars live inside this
    function and nothing outside it -- ``__main__``, snapshots,
    diagnostics, extension streams, the analysis package -- needs to
    know they exist.  The two cylindrical geometries do the same
    (they carry `$u_\pm$` because the *implicit operators* need it,
    not this scheme).  What that costs is two wall rows per mode; see
    the boundary-condition note below.

    Why this makes the discrete divergence vanish
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Per mode the pair `$(u, w)$` and the pair
    `$(\chi, \omega_y)$` with `$\chi = i k_x u + i k_z w$` are related
    by a `$2 \times 2$` matrix of determinant `$k^2$` satisfying
    `$M^H M = k^2 I$` -- a bijection with condition number exactly 1
    and uniform amplification `$1/\sqrt{k^2}$`.  Solving for
    `$\omega_y$` and *defining* `$\chi \equiv -D_1 v$` therefore makes

    .. math::
        i k_x u + D_1 v + i k_z w = 0

    hold **identically as algebra**, at every row including the walls,
    for any `$D_1$`, any `$D_2$`, any grid -- so the divergence is a
    few ulps and *flat* under refinement, rather than an
    `$O(h^p)$` truncation residual.  Nothing in the state is
    filtered, projected or written after the reconstruction; anything
    that were would destroy the identity (the one hazard --
    it is why the mean-mode bulk corrections, which *do* write
    `$u$` and `$w$`, are confined to the `$k^2 = 0$` plane the
    reconstruction never touches).

    Why `$v$` must carry the fourth-order dynamics
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Reconstruction alone is *not* enough.  Substituting the
    reconstruction into a `$v$` produced by the primitive `$(v, p)$`
    solve (:func:`._cartesian_primitive_imm._imm_iteration_vp`)
    reproduces, state for state, the tangential projection that measured
    unstable (Design notes: "Routes tried and retired", route 3): there
    the solve determines `$\chi$` from the `$\chi$`-momentum equation and
    the reconstruction then overwrites it, so the discarded combination
    re-excites the solve every step through an undamped channel.  Here
    the `$\chi$`-momentum is **never solved**, so there is nothing to
    contradict: eliminating the pressure between the `$v$`-momentum and
    the divergence equation gives the classical Kim-Moin-Moser
    `$v$`-`$\eta$` system, whose `$v$` equation is fourth order in `$y$`
    (the pressure is removed at the cost of an inverse Laplacian).

    That fourth order is realized **without any fourth-order
    operator**.  With `$L = D_2 - k^2$`, `$\varphi \equiv L v$` and
    `$\tilde H = I/\Delta t - c\nu L$`, the split is

    .. math::
        \tilde H \varphi^{n+1} = \tilde H^- \varphi^n + S_\varphi ,
        \qquad L\,v^{n+1} = \varphi^{n+1} ,

    two second-order banded solves of the *same* half-width as the
    primitive scheme's.  `$\tilde H$` and `$L$` are both polynomials
    in `$L$`, so they commute **exactly** whatever `$D_2$` is -- the
    structural property the primitive `$(v, p)$` elimination cannot
    have, since its factors mix `$D_1$` and `$D_2$` and leave the
    `$(D_2 - D_1^2)$` / `$[D_1, D_2]$` obstruction -- what the
    rejected composed-`$D_2$` ``consistent_imm`` route bought off by
    setting `$D_2 := D_1 D_1$`.  The split, with one particular and
    two homogeneous solutions fixing `$D_1 v$` at the walls, is that
    of Kim, Moin & Moser (*J. Fluid Mech.* **177**, 133, 1987,
    sec. 3).  The only place fourth-order *content* appears is the
    explicit half `$\tilde H^-\varphi^n = \varphi^n/\Delta t +
    (1 - c)\nu L(L v^n)$`, applied as two sequential narrow matvecs to
    **data** -- never assembled, never factorized.

    The price, and where it is paid
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    The `$\chi$`-momentum equation is not imposed, so the reconstructed
    `$(u, w)$` do not satisfy it to round-off for any discrete
    pressure.  That residual is exactly the commutator / operator
    mismatch relocated out of the constraint, it is truncation-level
    and refines with the grid, and -- unlike the projection's -- it is
    a *static* model error: no solve re-reads it.  The
    :mod:`dnsjax.parameters` Design notes ("Consistent influence
    matrix") carry the measured ledger.

    Boundary conditions
    ~~~~~~~~~~~~~~~~~~~
    `$\omega_y|_\text{wall} = 0$` and `$v|_\text{wall} = 0$` are
    imposed by the identity wall rows of `$H_k$` and `$L_k$`
    respectively; `$(D_1 v)|_\text{wall} = 0$` is imposed by the
    `$2 \times 2$` influence matrix over the two free wall values of
    `$\varphi$` (:meth:`CartesianFlow._derive_vw_homogeneous_data`).
    Those three are the Kim-Moin-Moser set, and they deliver
    tangential no-slip *for free*: at a wall
    `$u = (i k_x/k^2)(D_1 v)|_\text{wall} = 0$` and likewise for
    `$w$`, so `$u$`, `$w$` are never written there -- their wall
    values are a live diagnostic of influence-matrix health rather
    than something imposed.

    `$\varphi$`'s two wall values are the influence-matrix unknowns,
    and stage 5 chooses them -- but the physical state has no room for
    them, so the next pass re-derives `$\varphi^n = L v^n$` and gets
    `$(D_2 v^n)|_\text{wall}$` there instead of that `$\alpha$`.
    **This is the scheme's one approximation, and it is bounded.**  It
    perturbs a single term -- the explicit half's near-wall `$D_2$`
    rows, `$(1-c)\nu L\varphi^n$` -- and the solve those rows feed
    carries `$1/\Delta t + c\nu(|D_2|_{jj} + k^2)$` on the same rows,
    at the same `$1/h_\text{wall}^2$` scale, so the amplification is
    bounded by `$\sim (1-c)/c$` in the stiff limit and by
    `$\Delta t\,(1-c)\nu\|D_2\|$` otherwise.  Every excursion towards
    production -- larger `$N_y$` or `$k^2$`, smaller `$\Delta t$` --
    moves deeper into the implicit-dominated regime where that bound
    tightens (measured: Design notes, "The wall approximation,
    measured").  Both cylindrical geometries make the same trade --
    they re-derive `$\Phi^n$` per pass (``annular._imm_iteration_vw``;
    the pipe's carried difference halves take their wall data from the
    accepted state too) -- and a snapshot resume has no other option
    anyway, since snapshots store physical components.  In all three it
    is also the *only* wall quantity taken from `$t^n$`: the annulus's
    lagged spin partners and the pipe's surplus wall differences both
    ride the running corrector iterate, so they converge with it rather
    than persisting across steps.

    Carrying `$(\varphi, v, \omega_y)$` as a second solver basis to
    keep `$\alpha$` exactly costs far more than the two wall rows are
    worth (Design notes: "A second solver basis (rejected)").
    *Zeroing* those rows, by contrast, would be a **broken** scheme
    rather than a fallback: it deletes `$O(1)$` near-wall data from
    the explicit bilaplacian.

    Mean mode and padding
    ~~~~~~~~~~~~~~~~~~~~~
    At `$k^2 = 0$` the reconstruction is singular and both evolved
    scalars are structurally zero (`$\varphi$`, `$\omega_y$` and both
    sources carry an explicit `$k^2$`, `$i k_x$` or `$i k_z$`), so
    those two slots carry the mean streamwise and spanwise momentum
    instead -- which is why :func:`_to_solver` and
    :func:`_from_solver` are the *identity* on the `$k^2 = 0$` plane
    and slot 0 / slot 2 pair naturally with `$u$` / `$w$`, and why
    stage 5 can drop the `$\varphi$` superposition without touching
    that plane.  The `$H_k$` operator there *is* the mean-mode
    Helmholtz those components need and their pressure gradient
    vanishes, so the packed solves are the primitive scheme's
    mean-mode update term for term, at zero extra cost.  What keeps
    that plane clean: the zeroing of `$v$` (which also discards the meaningless
    `$L_k$` solve of the packed plane) and the zeroed
    ``M_inv``/columns of the influence data, so no correction ever
    reaches that plane.  Padding modes need no special-casing
    (:class:`Fourier`): zero fields in, zero out through every stage.
    """
    c = params.step.implicitness

    mean_mask = fourier_.mean_mask
    ikx = 1j * fourier_.kx
    ikz = 1j * fourier_.kz

    # Stage 1, exactly `_to_solver` (mean-plane packing included):
    # re-derive the evolved scalars from the carried physical state, on
    # full rows, so `$\varphi$`'s wall rows are the discrete
    # `$(D_2 v^n)$`, not last step's influence `$\alpha$` (docstring).
    # Slot 1 is dead here and XLA drops it.
    sol_n = _to_solver(velocity_n, fourier_, flow_)
    phi_n, omega_n = sol_n[0], sol_n[2]

    # Stage 2: the pressure-free sources.  Both projections are linear,
    # so the CN combination is formed first and projected once.
    #
    #   S_phi   = -k^2 N_v - D1 (i kx N_u + i kz N_w)
    #   S_omega =  i kz N_u - i kx N_w
    #
    # Each annihilates a discrete gradient (i kx q, D1 q, i kz q)
    # *exactly*, because the scalar k^2 commutes with D1 -- this is the
    # discrete pressure elimination, and the reason no operator
    # identity has to be bought.  The RHS is in physical components,
    # like the state.
    nonlin = c * nonlin_j + (1 - c) * nonlin_n
    div_h = ikx * nonlin[0] + ikz * nonlin[2]
    S_phi = -fourier_.k2 * nonlin[1] - apply_y_matrix(flow_.D1, div_h)
    S_omega = ikz * nonlin[0] - ikx * nonlin[2]

    # The k^2 = 0 planes of both slots carry the mean streamwise /
    # spanwise momentum instead (docstring); the sources follow.
    S_phi = jnp.where(mean_mask, nonlin[0], S_phi)
    S_omega = jnp.where(mean_mask, nonlin[2], S_omega)

    # Stage 3: one batched Helmholtz solve for both scalars, with zero
    # wall data -- omega's physical BC, and phi's arbitrary particular
    # choice (the influence matrix supplies the rest in stage 5).
    R_stack = jax.vmap(
        _hk_minus_matvec,
        in_axes=(0, None, None),
    )(jnp.stack([phi_n, omega_n]), flow_, fourier_) + jnp.stack(
        [S_phi, S_omega]
    )
    R_stack = R_stack.at[:, 0].set(0.0).at[:, -1].set(0.0)
    arb_stack = flow_.Hk_op.solve(R_stack)
    phi_arb, omega_new = arb_stack[0], arb_stack[1]

    # Stage 4: recover v from its Laplacian.  Lk_op carries no-slip
    # identity wall rows here, and phi_arb's wall rows are already
    # exactly zero, so v_arb satisfies v|wall = 0 exactly.
    v_arb = flow_.Lk_op.solve(phi_arb)

    # Stage 5: influence matrix -- choose the two free wall values of
    # phi that make (D1 v)|wall = 0, i.e. tangential no-slip of the
    # reconstruction.  Only the `$v$` columns are superposed: the
    # matching `$\varphi$` correction would be discarded by stage 7's
    # reconstruction, which reads `$v$` and `$\omega_y$` alone (and
    # `$\varphi_{arb}$` only on the mean plane, where `$\alpha \equiv
    # 0$` by construction).
    d_wall = jnp.einsum("bj, jzx -> zxb", flow_.D1_bnd, v_arb)
    alpha = -jnp.einsum("zxab, zxb -> zxa", flow_.M_inv, d_wall)
    v_new = (
        v_arb + alpha[..., 0][None] * flow_.v1 + alpha[..., 1][None] * flow_.v2
    )

    # Stage 6: zero mean-mode v (continuity forces it; this also
    # discards the meaningless Lk solve of the packed mean plane).
    v_new = jnp.where(mean_mask, 0.0, v_new)

    # Stage 7: reconstruct the tangential pair -- the stage that makes
    # the discrete divergence vanish at every row -- and unpack the
    # mean plane.  Together those two *are* `_from_solver`.
    u_new, v_new, w_new = _from_solver(
        jnp.array([phi_arb, v_new, omega_new]), fourier_, flow_
    )

    # Stages 8-9: the mean-mode bulk projections, shared verbatim --
    # they write only the k^2 = 0 plane, the one plane the
    # reconstruction never touches.
    u_new, w_new, aux = _apply_bulk_corrections(u_new, w_new, mean_mask, flow_)

    velocity_new = jnp.array([u_new, v_new, w_new])
    correction = velocity_new - velocity_j

    return velocity_new, correction, aux


def _imm_iteration(
    velocity_n: Array,
    velocity_j: Array,
    nonlin_n: Array,
    nonlin_j: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> tuple[Array, Array, dict[str, Array]]:
    r"""One implicit Cartesian step: dispatch on ``res.consistent_imm``.

    Two formulations of the same second-order-in-time scheme, sharing
    the state, the signature, the `$H_k$` operator and the
    capacitance-matrix structure:

    - **on, the default** -- :func:`_imm_iteration_vw`, the
      `$v$`-`$\omega_y$` formulation: advance the wall-normal velocity
      and vorticity, reconstruct `$(u, w)$`, and never form a pressure.
    - **off, the legacy path** --
      :func:`._cartesian_primitive_imm._imm_iteration_vp`, the
      primitive Kleiser-Schumann influence-matrix method: solve for
      `$(u, v, w)$` against a pressure Poisson solve, enforcing
      continuity at the walls.  Kept for reference and for reproducing
      older trajectories; not recommended.

    The branch is a Python ``if`` on a parameter fixed before this
    module is imported, so it costs nothing at trace time and the two
    bodies never mix.  The legacy body lives in a sibling module
    imported lazily (its module docstring), so the default step never
    loads it.

    Discrete continuity: why there are two
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    The classical IMM continuity argument assumes *continuous*
    differentiation operators.  Writing `$\tilde H$` for the
    interior-form Helmholtz operator on **all** rows, the Dirichlet
    wall rows of the primitive scheme's velocity solve mean
    `$\tilde H v_{arb} = \tilde R_v + s$` with `$s$` supported only on
    the two wall rows.  Taking the discrete divergence of the momentum
    solve, everything cancels against the Poisson equation except

    .. math::
        \tilde H\,d\big|_{\text{interior}} =
        \underbrace{(D_2 - D_1^2)\,p_P}_{\nabla\cdot\nabla \ne L_k}
        + \underbrace{\nu\,[D_1, D_2]\,v}_{\text{commutator}}
        + \underbrace{D_1 s}_{\text{boundary}} ,

    so a stepped state carries `$d \approx \Delta t\,(\ldots)$` --
    **boundary-amplified**, because `$D_1[1, 0] \sim N_y^2$` on a CGL
    grid magnifies the wall-row term `$D_1 s$`: a truncation-level
    divergence that converges under refinement, but is concentrated
    at the walls.  Measured, the pressure mismatch `$(D_2 - D_1^2)p_P$`
    is five to ten orders smaller and inert -- but the commutator is
    **not**: `$[D_1, D_2]$` inherits the direct-fit `$D_2$`'s
    `$O(N_y^2)$` near-wall entries, so it is boundary-amplified like
    `$D_1 s$`.

    The `$v$`-`$\omega_y$` route removes all three terms *by
    construction* rather than by making the operators satisfy
    identities: continuity is imposed algebraically on the state pair
    it determines, and the momentum combination that would contradict
    it is never solved.  `$D_1$` and `$D_2$` stay individually
    Fornberg-fit, the band stays at ``fd_order``, and the per-mode
    banded solve count drops from four to three.  See
    :func:`_imm_iteration_vw` for the construction and the
    :mod:`dnsjax.parameters` Design notes ("Consistent influence
    matrix") for the measured trade.

    Routes tried and retired
    ~~~~~~~~~~~~~~~~~~~~~~~~
    Four plausible-looking repairs other than the `$v$`-`$\omega_y$`
    route measurably fail: the module's Design notes
    ("Routes tried and retired") keep them, with the proof that
    reconstructing on the primitive `$v$` is the unstable projection in
    disguise.

    The `$v$`-`$\omega_y$` route is the only mechanism behind the flag,
    in all three geometries.  Its cylindrical form adds two facts this
    geometry never needs, both in
    ``annular._imm_iteration_vw``: the sources' axial curl must be the
    **conservative** `$\frac1r[D_1(r N_\theta) - i m N_r]$` (the
    metric's counterpart of `$k^2$` commuting with `$D_1$`; the direct
    form fails at `$O(10)$`), and the wall-normal pair carries a spin
    coupling to its `$\theta$` partner -- lagged on the annulus,
    diagonalized through the existing `$H_{k,\pm}$` families on the
    pipe, where lagging it diverges near the axis.
    """
    if params.res.consistent_imm:
        return _imm_iteration_vw(
            velocity_n, velocity_j, nonlin_n, nonlin_j, fourier_, flow_
        )

    from . import _cartesian_primitive_imm as prim

    return prim._imm_iteration_vp(
        velocity_n, velocity_j, nonlin_n, nonlin_j, fourier_, flow_
    )


def _predict(
    velocity_n: Array,
    rhs_no_lapl: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> Array:
    """Euler predictor (Willis 2017, ``j = 0``): one :func:`_imm_iteration`."""
    nonlin_n = rhs_no_lapl

    prediction_state, _, _ = _imm_iteration(
        velocity_n, velocity_n, nonlin_n, nonlin_n, fourier_, flow_
    )
    return prediction_state


def _correct(
    state_prev: Array,
    prediction_state: Array,
    rhs_prev: Array,
    rhs_next: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> tuple[Array, Array, dict[str, Array]]:
    """Crank-Nicolson corrector (Willis 2017, ``j > 0``): one IMM pass.

    Third return: the corrector-side *aux* diagnostics, here the applied
    mean-mode driving (:func:`_apply_bulk_corrections`).
    """
    velocity_n = state_prev
    velocity_j = prediction_state

    nonlin_n = rhs_prev
    nonlin_j = rhs_next

    prediction_state_new, correction, aux = _imm_iteration(
        velocity_n, velocity_j, nonlin_n, nonlin_j, fourier_, flow_
    )
    return prediction_state_new, correction, aux


def _norm(
    correction: Array,
    fourier_: Fourier,
    flow_: CartesianFlow,
) -> Array:
    """L2 convergence norm."""
    return jnp.sqrt(get_norm2(correction, fourier_.k_metric, flow_.y_weights))


# ── Stepper factory ─────────────────────────────────────────────────────


def build_cartesian_stepper(
    flow: CartesianFlow,
) -> tuple[
    Callable[[], Array],
    Callable[[Array], tuple[Array, Array, Array, dict[str, Array]]],
    Callable[
        [Array], tuple[Array, Array, Array, dict[str, Array], dict[str, Array]]
    ],
    Callable[
        [Array, Array], tuple[Array, Array, Array, Array, dict[str, Array]]
    ],
    Callable[
        [Array, Array],
        tuple[Array, Array, Array, Array, dict[str, Array], dict[str, Array]],
    ],
    Callable[[float], None],
    Callable[[], None],
]:
    """Build the time-stepping functions of a Cartesian wall-bounded flow.

    The tuple of :func:`._base.build_wall_bounded_stepper`, with this
    module's ``fourier`` and *flow* bound: ``_l_bf`` (the FFT-free
    base-flow coupling) is passed so the CN/AB2 scheme treats it
    implicitly, and ``_build_dt_leaves`` backs the adaptive-dt
    ``set_dt`` rebuild.
    """
    return build_wall_bounded_stepper(
        _get_rhs,
        _predict,
        _correct,
        _norm,
        fourier,
        flow,
        _get_rhs_measured,
        _l_bf,
        dt_leaves_fn=_build_dt_leaves,
    )
