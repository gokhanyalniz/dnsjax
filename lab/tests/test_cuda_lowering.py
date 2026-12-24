r"""The lab flows' time step lowers for ``cuda``, without a GPU.

The lab's cases of ``tests/test_cuda_lowering.py`` (the runner and what
it checks: ``tests/_cuda_lowering.py``), the flows whose step differs
from a core flow's: Dean (a total field on the annulus), the curved pipe
(the toroidal metric's iterative constraint; iterative-cn alone, the one
scheme it takes) and the two viscoelastic flows (the conformation
tensor's solves beside the velocity's).
Quasi-Keplerian flow steps through Taylor-Couette's program.

Run as a script::

    uv run python lab/tests/test_cuda_lowering.py
"""

from __future__ import annotations

import _repo  # noqa: F401 -- the core suite's helpers
from _cuda_lowering import cli

CASES: dict[str, dict] = {
    "dean": {"kernels": 6, "phys": {"re": 100.0}, "geo": {"eta": 0.5}},
    "curved-pipe": {
        "kernels": 9,
        "phys": {"re": 1800.0},
        "geo": {"lx": 5.0, "curvature": 0.3},
        "schemes": ("iterative-cn",),
    },
    "viscoelastic-dean": {
        "kernels": 9,
        "phys": {"wi": 20.0, "el": 20.0},
        "geo": {"lx": 5.0},
    },
    "viscoelastic-pipe": {
        "kernels": 12,
        "phys": {"wi": 20.0, "el": 0.02},
        "geo": {"lx": 5.0},
    },
}


if __name__ == "__main__":
    cli(CASES, __file__)
