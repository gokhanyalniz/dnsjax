r"""The mean streamwise velocity profile (``outs.it_profile``).

``profile.dat`` takes one row every ``it_profile`` steps: the streamwise
velocity averaged over the two periodic directions, the
`$k_x = k_z = 0$` mode, as a function of the wall-normal coordinate.
The file is a diagnostic stream like ``stats.dat``
(:mod:`dnsjax.dat_stream`), with a first row at the start, a last one on
the final state, and one column per wall-normal point, whose name is
the coordinate.  :func:`dnsjax.analysis.read_profile` returns the three
arrays.

What a row holds
----------------
The **total** velocity, the laminar flow included, whether the flow
evolves the total field or the perturbation about its laminar state: it
means the same in a flow without a closed-form steady state.  Each flow
module says which component is streamwise (its
``get_streamwise_profile``): along the base flow in the channels and in
Kolmogorov flow, tilted or not, axial in a pipe, azimuthal in an
annulus.

The points are the run's wall-normal grid, in Kolmogorov flow the
``res.ny`` points of its periodic `$y$`.  The mid-plane `$y = 0$` or the
axis `$r = 0$` is added where the grid lacks it (an even count in a
channel; every pipe grid), interpolated from the profile alone, at the
order of the run's finite differences (:func:`dnsjax.fd.centre_weights`).
An annulus has no such point.
"""

import numpy as np
from jax import Array, jit
from jax import numpy as jnp

from .fd import centre_weights
from .flows.registry import flow_hook, periodic_systems
from .parameters import params
from .sharding import sharding
from .snapshot import run_wall_grid, wall_regrid_geometry


class MeanProfile:
    """One ``profile.dat`` row per state, and the names of its columns.

    Built once the flow module can be imported; :meth:`row` is a
    collective, so every process calls it at the same points.
    """

    def __init__(self) -> None:
        self._profile = flow_hook(params.phys.system, "get_streamwise_profile")
        self._add_centre = None
        if params.phys.system in periodic_systems:
            from .geometries.triply_periodic.triply_periodic import ly

            y = np.arange(params.res.ny) * (ly / params.res.ny)
        else:
            y = run_wall_grid()
            weights = centre_weights(
                y, wall_regrid_geometry(), params.res.fd_order
            )
            if weights is not None:
                at = int(np.searchsorted(y, 0.0))
                y = np.insert(y, at, 0.0)
                weights = weights.astype(sharding.float_type)
                self._add_centre = jit(
                    lambda profile: jnp.insert(profile, at, weights @ profile)
                )
        #: The coordinates to 12 digits, a centre node at round-off as 0.
        self.names = [f"{v:.12g}" if abs(v) > 1e-12 else "0" for v in y]

    def row(self, state: Array) -> Array:
        """The row of the solver-basis *state*, ``(len(names),)``."""
        profile = self._profile(state)
        if self._add_centre is None:
            return profile
        return self._add_centre(profile)
