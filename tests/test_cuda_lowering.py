r"""The core flows' time step lowers for ``cuda``, without a GPU.

One flow per core wall-bounded geometry: plane Couette (Cartesian), the
pipe and Taylor-Couette (annular), each under both schemes on a (1, 1)
and a (2, 2) mesh, the plain and the measured step (the runner and what
it checks: ``tests/_cuda_lowering.py``).  The triply-periodic flow holds
no banded solve, hence no kernel, and is left out.

Run as a script::

    uv run python tests/test_cuda_lowering.py
"""

from __future__ import annotations

from _cuda_lowering import cli

CASES: dict[str, dict] = {
    "plane-couette": {
        "kernels": 6,
        "phys": {"re": 400.0},
        "geo": {"lx": 6.0, "lz": 3.0},
    },
    "pipe": {"kernels": 9, "phys": {"re": 1800.0}, "geo": {"lx": 5.0}},
    "taylor-couette": {
        "kernels": 6,
        "phys": {"re1": 100.0, "re2": 0.0},
        "geo": {"eta": 0.5},
    },
}


if __name__ == "__main__":
    cli(CASES, __file__)
