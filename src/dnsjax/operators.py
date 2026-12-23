"""Shared spectral utilities: FFT wrappers and wavenumber helpers.

Provides the device-array wavenumber generators (``real_harmonics``,
``complex_harmonics``, ``pad_harmonics``) and the FFT wrappers over
the velocity components for 3D (triply-periodic) and 2D (wall-bounded)
transforms.

Geometry-specific ``Fourier`` dataclasses live in the
corresponding geometry modules
(``geometries.triply_periodic.triply_periodic``,
``geometries.wall_bounded.cartesian``,
``geometries.wall_bounded.cylindrical``,
``geometries.wall_bounded.annular``).

Design notes
------------
**Folding the components into y at ``np0 = 1``.**  With ``y``
replicated, the 2D wrappers fold the component axis into it and run
the transform pipeline once on the flattened batch instead of once per
component.  This is *not* fewer collectives: ``vmap`` over the
``shard_map`` pipeline already batches the reshard, and both forms
compile to the same op counts at the same mesh (on a 1x4 CPU mesh, 6
all-to-all, 6 transpose and 2 FFT either way).  What the fold saves is
the per-component ``vmap`` dispatch: on CPU, 12.3 against 14.1 ms on
one device (x1.15) and 8.03 against 8.32 ms on a 1x4 mesh (x1.04); the
grid of that measurement was not recorded.  At ``np0 > 1``, where ``y``
is sharded, the merged reshape would be ambiguous, so the wrappers
``vmap`` there.
"""

from collections.abc import Callable

from jax import Array, jit, vmap
from jax import numpy as jnp

from .fft import _irfft2d, _irfft3d, _rfft2d, _rfft3d
from .harmonics import complex_harmonics as _complex_harmonics_np
from .harmonics import real_harmonics as _real_harmonics_np
from .sharding import sharding


def real_harmonics(n: int) -> Array:
    r"""Non-negative integer wavenumbers for a real-FFT axis.

    Thin device-array wrapper over
    :func:`dnsjax.harmonics.real_harmonics` (the JAX-free source of
    truth, shared with :mod:`dnsjax.analysis`).
    """
    return jnp.asarray(_real_harmonics_np(n))


def complex_harmonics(n: int) -> Array:
    r"""Full-complex integer wavenumbers with the Nyquist mode omitted.

    Thin device-array wrapper over
    :func:`dnsjax.harmonics.complex_harmonics` (the JAX-free source of
    truth, shared with :mod:`dnsjax.analysis`).
    """
    return jnp.asarray(_complex_harmonics_np(n))


def pad_harmonics(harmonics: Array, n: int, pad: int) -> Array:
    r"""Append placeholder wavenumbers for divisibility-padding slots.

    Spectral axes are padded so the mode count divides the device
    mesh (see :mod:`dnsjax.sharding`).  The padding slots receive
    the beyond-resolution wavenumbers
    `$[n/2, n/2 + 1, \dots, n/2 + \text{pad} - 1]$` (the omitted
    Nyquist magnitude and up; both generators above have maximum
    magnitude `$n/2 - 1$`).  They must be nonzero integers so the
    per-mode operators assembled at padding slots stay regular
    (only `$k^2 = 0$` systems are singular); the values are
    otherwise arbitrary because padded fields are identically zero
    (the forward FFT re-zeroes the padding slots on every
    evaluation; see :mod:`dnsjax.fft`).  Being nonzero also keeps
    `$k^2 = 0$` unique, so each geometry's ``Fourier.mean_mask`` is
    one-hot -- the invariant every mean-mode and pin-row consumer
    relies on (``tests/test_mean_mask.py``).

    Parameters
    ----------
    harmonics:
        True wavenumbers from ``real_harmonics`` or
        ``complex_harmonics``.
    n:
        Full mode count along the axis.
    pad:
        Number of padding slots to append.

    Returns
    -------
    :
        ``harmonics`` with ``pad`` placeholder wavenumbers appended.
    """
    if not pad:
        return harmonics
    placeholder = jnp.arange(n // 2, n // 2 + pad, dtype=int)
    return jnp.concatenate([harmonics, placeholder])


@jit
@vmap
def phys_to_spec(velocity_phys: Array) -> Array:
    """Forward FFT in all three directions, over the components.

    ``(C, ny_padded, nz_padded, nx_padded)`` to
    ``(C, ny - 1, nz_spec, nx_spec)`` in ``[ky, kz, kx]`` layout, for the
    triply-periodic flows (the stages: :mod:`dnsjax.fft`).
    """
    return _rfft3d(velocity_phys)


@jit
@vmap
def spec_to_phys(velocity_spec: Array) -> Array:
    """The inverse of :func:`phys_to_spec`."""
    return _irfft3d(velocity_spec)


def _over_components(transform: Callable, fields: Array) -> Array:
    """Apply a 2D transform to every component of *fields* (axis 0).

    By ``vmap`` where y is sharded; otherwise once, with the components
    folded into y (Design notes, "Folding the components into y").
    """
    if sharding.np0 > 1:
        return vmap(transform)(fields)
    n_comp, ny = fields.shape[:2]
    out = transform(fields.reshape(n_comp * ny, *fields.shape[2:]))
    return out.reshape(n_comp, ny, *out.shape[1:])


@jit
def phys_to_spec_2d(velocity_phys: Array) -> Array:
    """Forward FFT in x and z, over the components.

    ``(C, ny + ny_y_pad, nz_padded, nx_padded)`` in ``[y, z, x]`` layout
    to ``(C, ny, nz_spec, nx_spec)`` in ``[y, kz, kx]``, for the
    wall-bounded flows (the stages: :mod:`dnsjax.fft`).
    """
    return _over_components(_rfft2d, velocity_phys)


@jit
def spec_to_phys_2d(velocity_spec: Array) -> Array:
    """The inverse of :func:`phys_to_spec_2d`."""
    return _over_components(_irfft2d, velocity_spec)
