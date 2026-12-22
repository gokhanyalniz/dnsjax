r"""The ``dnsjax`` solver with one rank stalled for good.

A launch helper of ``tests/test_run_status.py`` ("stall",
"mpi-stall-rank0", "mpi-stall-rank1"), run in place of the ``dnsjax``
console script, with the solver's own arguments.  :func:`apply`
installs the stall in the calling process, which is how the lab's
twin-driver helper reuses it; importing the module alone changes
nothing, so the test scripts read its constants.

The rank ``DNSJAX_TEST_STALL_RANK`` names (default 0; the rank is
``OMPI_COMM_WORLD_RANK``, 0 on one process) stops in its first
``os.fsync`` of the first snapshot the stepping loop writes,
``state00001*`` (a rank's slab write, or process 0's layout, fsyncs
it), while its peers wait for it in the snapshot's collectives.  It
masks the termination signals on its main thread first and sleeps for
good: the interpreter lock is free and no Python handler runs, as in a
process stuck in a native wait, or in an ``fsync`` that never
returns.
:data:`STALL_LAG` and :data:`GRACE` shorten the module constants the
watch reads (:mod:`dnsjax.run_status`, "A stalled run"), keeping the
cases short.
"""

import os
import signal
import sys
import time
from pathlib import Path

from _fd_path import fd_path

from dnsjax import run_status

#: The lag of the other processes behind process 0, in seconds.
STALL_LAG: int = 2
#: The native bound's margin past each process's own action, in seconds.
GRACE: int = 5

_fsync = os.fsync
_stalls = os.environ.get("OMPI_COMM_WORLD_RANK", "0") == os.environ.get(
    "DNSJAX_TEST_STALL_RANK", "0"
)


def fsync_name(fd) -> str:
    """The file name behind *fd*, an ``os.fsync`` argument.

    Raises where it cannot be named (:func:`_fd_path.fd_path`): an
    unnamed file would leave the stall, or the error, unapplied, and
    the case would report a hang that nothing caused.
    """
    return Path(fd_path(fd)).name


def _stalling(fd) -> None:
    if _stalls and fsync_name(fd).startswith("state00001"):
        signal.pthread_sigmask(
            signal.SIG_BLOCK,
            {signal.SIGTERM, signal.SIGINT, signal.SIGUSR1},
        )
        while True:
            time.sleep(3600)
    _fsync(fd)


def apply() -> None:
    """Install the stall and the shortened constants in this process."""
    os.fsync = _stalling
    run_status.STALL_LAG = STALL_LAG
    run_status.TEARDOWN_GRACE = GRACE


if __name__ == "__main__":
    apply()
    from dnsjax.__main__ import main

    sys.exit(main())
