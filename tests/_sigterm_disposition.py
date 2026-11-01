r"""Each rank's kernel-level SIGTERM disposition once the runtime is up.

A launch helper of ``tests/test_run_status.py`` ("mpi-early-sigterm"),
run under ``mpirun`` with the solver's arguments.  It resolves the
parameters and configures the JAX runtime through
:mod:`dnsjax.bootstrap`, as every entry point does, then prints one
``rank <i>: sigterm caught: yes|no`` line, read from
``/proc/self/status`` (``SigCgt``, the signals some handler catches,
native ones included, which ``signal.getsignal`` cannot see), and
exits.  Nothing may catch SIGTERM before
:class:`~dnsjax.run_status.RunStatus` takes it, so ``no`` is the
contract: a handler there would hold back a SIGTERM sent between the
runtime's start and ``RUNNING``, and the run would go on.
"""

import signal
import sys

from dnsjax.bootstrap import configure_jax_runtime, resolve_parameters

#: The line each rank prints: ``f"{PREFIX}yes"`` or ``f"{PREFIX}no"``.
PREFIX = "sigterm caught: "


def caught(signum: int) -> bool:
    """Whether a handler catches *signum* in this process (``SigCgt``)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("SigCgt:"):
                return bool(int(line.split()[1], 16) >> (signum - 1) & 1)
    raise RuntimeError("/proc/self/status has no SigCgt line")


if __name__ == "__main__":
    resolve_parameters()
    configure_jax_runtime()
    import jax

    verdict = "yes" if caught(signal.SIGTERM) else "no"
    print(f"rank {jax.process_index()}: {PREFIX}{verdict}", flush=True)
    sys.exit(0)
