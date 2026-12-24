"""The GPU path of the banded solve on a machine without a GPU.

Shared by the scripts that execute that path on the CPU, or lower it for
``cuda``.  Both contexts put :mod:`dnsjax.solvers` on the kernel path, so an
operator built inside them has the kernel's storage
(``solvers._kernel``).  They act while a function is traced: jit it
inside.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator

import _triton_on_numpy
import jax

#: The kernels, and the custom call each is in the lowered text.
KERNELS = {"triton": _triton_on_numpy.TARGET, "mosaic": "mosaic_gpu_v2"}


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
def _interpreted() -> Iterator[None]:
    """Run Mosaic kernels in Pallas' interpret mode, on the CPU."""
    from jax.pallas import mosaic_gpu as pg

    held = pg.kernel
    pg.kernel = functools.partial(held, interpret=pg.InterpretGPUParams())
    try:
        yield
    finally:
        pg.kernel = held


@contextlib.contextmanager
def portable() -> Iterator[None]:
    """The pure-JAX sweep, also in a GPU run."""
    from dnsjax.parameters import params

    held, params.solver.gpu_kernel = params.solver.gpu_kernel, "none"
    try:
        yield
    finally:
        params.solver.gpu_kernel = held


@contextlib.contextmanager
def executing(kernel: str) -> Iterator[None]:
    """Run *kernel*: on the GPU of a GPU run, else its source on the CPU."""
    if jax.default_backend() == "gpu":
        with _forced(kernel):
            yield
        return
    triton = kernel == "triton"
    run = _triton_on_numpy.stand_in("run") if triton else _interpreted()
    with _forced(kernel), run:
        yield


@contextlib.contextmanager
def lowering(kernel: str, capability: int = 90) -> Iterator[None]:
    """Lower *kernel* for ``cuda``, on :func:`abstract_gpu_mesh`.

    Triton compiles for a card of that CUDA compute capability where it is
    installed, and is marked by its custom call only where it is not.
    Mosaic lowers anywhere, for the card of the mesh.
    """
    triton = kernel == "triton"
    lower = _triton_on_numpy.lowering(capability) if triton else None
    with _forced(kernel), lower or contextlib.nullcontext():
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
