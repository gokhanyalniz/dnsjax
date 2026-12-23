r"""The set-up of a worker process that steps a flow on one CPU device.

The parameter, sharding and geometry singletons and the jitted steppers
capture their configuration at import and trace time, so a test that
needs several configurations runs one process per configuration, and each
calls :func:`configure` before it imports ``sharding`` or a geometry
module.
"""

from __future__ import annotations

import os


def configure(**sections: dict) -> None:
    """Finalize the parameters and JAX for one device, in double precision.

    *sections* are those of ``dnsjax.parameters.Parameters``, under the
    internal field names.  The platform is ``--dist.platform``'s, on the
    command line (default cpu).
    """
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"

    from dnsjax.bootstrap import configure_jax_platform, platform_from_argv
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    res = {"double_precision": True, **sections.pop("res", {})}
    update_parameters(
        Parameters(dist={"np0": 1, "np1": 1}, res=res, **sections)
    )
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(platform_from_argv())
