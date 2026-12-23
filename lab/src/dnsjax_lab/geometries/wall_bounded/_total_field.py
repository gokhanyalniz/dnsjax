r"""What the total-field flows share outside the time step.

The force-driven flows evolve the total velocity: their base flow is zero,
and their laminar state, where it has a closed form, is kept as its
mean-mode column.  Nothing here depends on the geometry.
"""

from jax import Array
from jax import numpy as jnp

from dnsjax.geometries.wall_bounded._base import get_norm2, pad_base_flow
from dnsjax.parameters import params
from dnsjax.sharding import sharding


def zero_base_flow(flow: object) -> None:
    """Set *flow*'s base profiles to zero, the padded one included.

    Called at the end of a total-field flow's ``__post_init__``.
    """
    flow.base_flow = jnp.zeros(
        (3, params.res.ny),
        dtype=sharding.float_type,
        out_sharding=sharding.no_shard,
    )[:, :, None, None]
    flow.curl_base_flow = jnp.zeros_like(flow.base_flow)
    pad_base_flow(flow)


def laminar_field(profile: Array, mean_mask: Array) -> Array:
    """*profile* ``(C, N_r)`` on the mean mode; zero elsewhere, padding too."""
    return jnp.where(mean_mask[None], profile[:, :, None, None], 0.0)


def deviation_energy(
    velocity: Array,
    profile: Array,
    mean_mask: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""`$E' = \|\mathbf{u} - \mathbf{U}_{\mathrm{lam}}\|^2 / 2$`.

    *velocity* and the laminar column *profile* are physical, three
    components each.  Both the ``E'`` of ``stats.dat`` and the
    laminarization check read it.
    """
    return (
        get_norm2(
            velocity - laminar_field(profile, mean_mask), k_metric, y_weights
        )
        / 2
    )
