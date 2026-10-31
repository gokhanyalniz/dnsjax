r"""The ``dnsjax`` solver with an I/O error on one rank.

A launch helper of ``tests/test_run_status.py`` ("mpi-peer-error"),
run under ``mpirun`` in place of the ``dnsjax`` console script, with
the solver's own arguments.  The rank ``OMPI_COMM_WORLD_RANK`` names
as ``1`` raises ``OSError`` (``ENOSPC``) in the ``fsync`` of its own
slab of the initial snapshot, ``state00000*``, so it leaves the run
alone while its peer waits for it in the snapshot barrier.  The errno
is one the snapshot write does not retry
(``dnsjax.snapshot._TRANSIENT_ERRNOS``), so the error propagates at
once.  The teardown bound is shortened to :data:`GRACE` seconds,
keeping the case short; the mechanism is the one
:data:`dnsjax.run_status.TEARDOWN_GRACE` bounds.
"""

import errno
import os
import sys

from _stall import fsync_name

from dnsjax import run_status

#: The teardown bound under test, in seconds.
GRACE: int = 5

_fsync = os.fsync


def _failing(fd) -> None:
    if os.environ.get("OMPI_COMM_WORLD_RANK") == "1" and fsync_name(
        fd
    ).startswith("state00000"):
        raise OSError(errno.ENOSPC, "No space left on device (simulated)")
    _fsync(fd)


os.fsync = _failing
run_status.TEARDOWN_GRACE = GRACE

from dnsjax.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
