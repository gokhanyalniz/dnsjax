r"""JAX-free analysis API for dnsjax snapshots.

For post-processing snapshots without the solver runtime.  Depends only on
NumPy, the standard library and dnsjax's JAX-free modules (listed in
:mod:`dnsjax.analysis._core`): importing ``dnsjax.analysis`` never imports
JAX.

Read a snapshot::

    from dnsjax.analysis import read_state
    st = read_state("state00000.tar")
    (ux, uy, uz) = st.physical          # physical-space components
    (y, z, x) = st.physical_coords      # matching coordinate arrays
    re = st.params.phys.re

Operate on fields::

    from dnsjax.analysis import read_state, divergence, integrate
    st = read_state("state00000.tar", return_spectral=True)
    div = divergence(st.spectral, st.params, st.spectral_coords)

A reduced-resolution snapshot (``lowres/``, :mod:`dnsjax.lowres`) reads
the same way, and its static pressure with :func:`read_pressure`.  A
``.dat`` diagnostic stream reads by column name::

    from dnsjax.analysis import read_dat
    stats = read_dat("stats.dat")       # {"t": ..., "E'": ..., ...}

and the mean profiles of ``outs.it_profile`` as arrays with
:func:`read_profile`.

See :func:`read_state` and :mod:`dnsjax.analysis.snapshot_ops`.
"""

# Object-like view over embedded params/stats (re-exported for typing).
from ._core import (
    AxialMetric,
    GeometryInfo,
    Namespace,
    geometry_info,
    read_dat,
    read_meta,
    read_profile,
    read_stats,
)
from .snapshot_export import StateData, read_pressure, read_state
from .snapshot_ops import (
    curl,
    derivative,
    divergence,
    gradient,
    integrate,
    to_physical,
    to_spectral,
)

__all__ = [
    "read_state",
    "read_pressure",
    "StateData",
    "derivative",
    "gradient",
    "divergence",
    "curl",
    "integrate",
    "to_physical",
    "to_spectral",
    "read_meta",
    "read_stats",
    "read_dat",
    "read_profile",
    "geometry_info",
    "GeometryInfo",
    "AxialMetric",
    "Namespace",
]
