r"""Each rank's kernel-level SIGTERM disposition once the runtime is up.

A launch helper of ``tests/test_run_status.py`` ("mpi-early-sigterm"),
run under ``mpirun`` with the solver's arguments.  It resolves the
parameters and configures the JAX runtime through
:mod:`dnsjax.bootstrap`, as every entry point does, then prints one
``rank <i>: sigterm caught: yes|no`` line, read from the kernel
(:func:`caught`: a native handler counts, which ``signal.getsignal``
cannot see), and exits.  Nothing may catch SIGTERM before
:class:`~dnsjax.run_status.RunStatus` takes it, so ``no`` is the
contract: a handler there would hold back a SIGTERM sent between the
runtime's start and ``RUNNING``, and the run would go on.
"""

import ctypes
import os
import signal
import sys
from pathlib import Path

from dnsjax.bootstrap import configure_jax_runtime, resolve_parameters

#: The line each rank prints: ``f"{PREFIX}yes"`` or ``f"{PREFIX}no"``.
PREFIX = "sigterm caught: "


def caught(signum: int) -> bool:
    """Whether a handler catches *signum* in this process.

    Python's or a native one.  Read from ``SigCgt`` in
    ``/proc/self/status``, the signals some handler catches, or, where
    there is no ``/proc`` (macOS), asked of ``sigaction``.
    """
    status = Path("/proc/self/status")
    if not status.exists():
        return _handler(signum) not in (signal.SIG_DFL, signal.SIG_IGN)
    for line in status.read_text().splitlines():
        if line.startswith("SigCgt:"):
            return bool(int(line.split()[1], 16) >> (signum - 1) & 1)
    raise RuntimeError("/proc/self/status has no SigCgt line")


def _handler(signum: int) -> int:
    """The address ``sigaction`` reports for *signum*'s handler.

    0 is ``SIG_DFL`` and 1 ``SIG_IGN``.  ``struct sigaction`` opens with
    the handler's pointer on macOS; the buffer is larger than the
    structure, of which nothing else is read.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    old = ctypes.create_string_buffer(256)
    if libc.sigaction(signum, None, old) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"sigaction: {os.strerror(err)}")
    return ctypes.c_void_p.from_buffer(old).value or 0


if __name__ == "__main__":
    resolve_parameters()
    configure_jax_runtime()
    import jax

    verdict = "yes" if caught(signal.SIGTERM) else "no"
    print(f"rank {jax.process_index()}: {PREFIX}{verdict}", flush=True)
    sys.exit(0)
