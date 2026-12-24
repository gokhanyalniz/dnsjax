"""The GPU path of the banded solve on a machine without a GPU.

Shared by the scripts that execute that path on the CPU, or lower it for
``cuda``.  Both contexts put :mod:`dnsjax.solvers` on the kernel path, so an
operator built inside them has the kernel's storage
(``solvers._kernel``).  They act while a function is traced: jit it
inside.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import _triton_on_numpy
import jax

#: The kernels, and the custom call each is in the lowered text.
KERNELS = {"triton": _triton_on_numpy.TARGET}


@contextlib.contextmanager
def _forced(kernel: str) -> Iterator[None]:
    import dnsjax.solvers as solvers

    assert kernel in KERNELS
    held, solvers._force_kernel = solvers._force_kernel, kernel
    try:
        yield
    finally:
        solvers._force_kernel = held


@contextlib.contextmanager
def executing(kernel: str) -> Iterator[None]:
    """Run *kernel*: on the GPU of a GPU run, else its source on the CPU."""
    if jax.default_backend() == "gpu":
        with _forced(kernel):
            yield
        return
    with _forced(kernel), _triton_on_numpy.stand_in("run"):
        yield


@contextlib.contextmanager
def lowering(kernel: str, capability: int = 90) -> Iterator[None]:
    """Lower *kernel* for ``cuda``, on :func:`abstract_gpu_mesh`.

    Compiled for a card of that CUDA compute capability where Triton is
    installed, and marked by its custom call only where it is not.
    """
    with _forced(kernel), _triton_on_numpy.lowering(capability):
        yield


def abstract_gpu_mesh(shape: tuple[int, ...], names: tuple[str, ...]):
    """An Explicit mesh of abstract H100s, which needs no GPU."""
    return jax.sharding.AbstractMesh(
        shape,
        names,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(shape),
        abstract_device=jax.sharding.AbstractDevice(
            device_kind="NVIDIA H100", num_cores=None, platform="cuda"
        ),
    )
