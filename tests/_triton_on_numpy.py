r"""The Triton kernels without a GPU: their source on NumPy, or lowered.

Triton has no macOS build and executes nothing without a GPU, so the
tests load :mod:`dnsjax.banded_triton` against a stand-in for ``triton``
and ``jax_triton`` that holds the few names the module uses.  What runs
is the module's own source.

:func:`stand_in` puts that copy in the module's place while it is
active.  ``jax_triton.triton_call`` then either

- **executes** the kernel (``"run"``): a :func:`jax.pure_callback` that
  runs its programs one after the other on NumPy arrays, inside any jit,
  ``shard_map`` or derivative.  What a GPU would not report is an error:
  a load or store out of bounds; an element that two programs write, or
  two lanes of one program, whose warps keep no common pace, so that one
  could overwrite what the other has yet to read back; and an offset
  computed in 32 bits, which overflows in a large array (integers have the
  widths Triton gives them).  An output element read before it is written
  is a NaN; or
- **marks** it (``"mark"``): a foreign call to :data:`TARGET`, which JAX
  lowers for any platform, so that a machine without Triton can lower the
  whole step for ``cuda`` and count its kernels.

What this leaves out is Triton's compiler.  Where Triton is installed,
:func:`real_lowering` compiles the kernels for a CUDA card on the way
through JAX's lowering, still without a GPU.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import itertools
import sys
import threading
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import jax
import numpy as np

import dnsjax

#: The custom-call target of a Triton kernel in the lowered text.
TARGET = "triton_kernel_call_ffi"

_NAME = "dnsjax.banded_triton"
_PROGRAM = threading.local()


class Pointer:
    """An array's address plus offsets, counted in elements."""

    def __init__(self, array: np.ndarray, offset=None, owner=None):
        assert array.flags.c_contiguous, "a GPU buffer has no strides"
        self.array = array
        self.offset = np.int32(0) if offset is None else offset
        self.owner = {} if owner is None else owner
        self.dtype = types.SimpleNamespace(element_ty=array.dtype)

    def __add__(self, offset) -> Pointer:
        return Pointer(self.array, self.offset + offset, self.owner)

    def at(self) -> np.ndarray:
        """The offsets, 64 bits wide and inside the array."""
        size = self.array.size
        assert self.offset.dtype == np.int64, "an offset in 32 bits"
        inside = np.all((self.offset >= 0) & (self.offset < size))
        assert inside, (
            f"offsets {np.min(self.offset)} to {np.max(self.offset)} "
            f"leave an array of {size} elements"
        )
        return self.offset


def _load(pointer: Pointer) -> np.ndarray:
    return pointer.array.reshape(-1)[pointer.at()]


def _store(pointer: Pointer, value: np.ndarray) -> None:
    at = pointer.at()
    assert np.shape(value) == np.shape(at), "store of another shape"
    assert value.dtype == pointer.array.dtype, (
        f"a {value.dtype} value stored in a {pointer.array.dtype} array"
    )
    assert np.unique(at).size == at.size, "two lanes write one element"
    writer = pointer.owner.setdefault(
        "writer", np.full(pointer.array.size, -1, np.int64)
    )
    me = _PROGRAM.number
    assert np.all((writer[at] == -1) | (writer[at] == me)), (
        "two programs write one element"
    )
    writer[at] = me
    pointer.array.reshape(-1)[at] = value


def _language() -> types.ModuleType:
    """The names of ``triton.language`` the kernels use."""
    tl = types.ModuleType("triton.language")
    tl.constexpr = int
    tl.int64 = np.int64
    tl.cast = lambda value, dtype: dtype(value)
    tl.program_id = lambda axis: np.int32(_PROGRAM.index[axis])
    tl.arange = lambda first, last: np.arange(first, last, dtype=np.int32)
    tl.zeros = lambda shape, dtype: np.zeros(shape, dtype)
    tl.static_range = range
    tl.load, tl.store = _load, _store
    tl.debug_barrier = lambda: None
    return tl


def run_programs(kernel: Callable, grid: tuple, arrays: list, **kw) -> None:
    """Run *kernel* on NumPy *arrays*, one program of *grid* at a time."""
    scalars = {"N", "plane", "stored", "nkz", "nkx"}
    for name in scalars:  # as ``jax-triton`` types a Python integer
        fits = kw[name] < 2**31
        kw[name] = (np.int32 if fits else np.int64)(kw[name])
    pointers = [Pointer(a) for a in arrays]
    with np.errstate(over="raise"):
        for number, index in enumerate(itertools.product(*map(range, grid))):
            _PROGRAM.number, _PROGRAM.index = number, index
            kernel(*pointers, **kw)


def _call(mode: str) -> Callable:
    """The stand-in for ``jax_triton.triton_call``."""

    def triton_call(
        *arrays,
        kernel,
        out_type,
        grid,
        name,
        num_warps,
        num_stages,
        compute_capability,
        backend_options,
        **kw,
    ):
        if mode == "mark":
            return jax.ffi.ffi_call(TARGET, out_type)(*arrays)

        def host(*arrays):
            # What a kernel reads before writing it is undefined on a GPU.
            out = np.full(out_type.shape, np.nan, out_type.dtype)
            run_programs(
                kernel,
                grid,
                [*map(np.ascontiguousarray, arrays), out],
                **kw,
            )
            return out

        return jax.pure_callback(host, out_type, *arrays)

    return triton_call


def load(mode: str = "run") -> types.ModuleType:
    """A fresh copy of the kernel module, over the stand-in."""
    triton = types.ModuleType("triton")
    triton.jit, triton.language = (lambda kernel: kernel), _language()
    jax_triton = types.ModuleType("jax_triton")
    jax_triton.triton_call = _call(mode)
    names = {
        "triton": triton,
        "triton.language": triton.language,
        "jax_triton": jax_triton,
    }
    held = {name: sys.modules.get(name) for name in names}
    sys.modules.update(names)
    try:
        path = Path(dnsjax.__file__).with_name("banded_triton.py")
        spec = importlib.util.spec_from_file_location(_NAME, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, module_held in held.items():
            if module_held is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module_held
    return module


@contextlib.contextmanager
def stand_in(mode: str = "run") -> Iterator[types.ModuleType]:
    """The stand-in's copy as ``dnsjax.banded_triton``, while active."""
    held = sys.modules.get(_NAME)
    sys.modules[_NAME] = module = load(mode)
    try:
        yield module
    finally:
        if held is None:
            del sys.modules[_NAME]
        else:
            sys.modules[_NAME] = held


def real_lowering() -> bool:
    """Whether Triton and ``jax-triton`` are installed here."""
    return all(
        importlib.util.find_spec(name) for name in ("triton", "jax_triton")
    )


@contextlib.contextmanager
def lowering(capability: int = 90) -> Iterator[None]:
    """Lower the kernels for ``cuda``: compiled if Triton is here.

    *capability* is the CUDA compute capability to compile for (90, an
    H100).  Without Triton the kernels are only marked.
    """
    if not real_lowering():
        with stand_in("mark"):
            yield
        return
    module = importlib.import_module(_NAME)
    held, module.COMPUTE_CAPABILITY = module.COMPUTE_CAPABILITY, capability
    try:
        yield
    finally:
        module.COMPUTE_CAPABILITY = held
