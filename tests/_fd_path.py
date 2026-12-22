"""The path of an open file descriptor, on Linux and on macOS.

Shared by the tests that watch or intercept ``os.fsync``, whose
argument is a descriptor.  Importing this module changes nothing.
"""

import os
from pathlib import Path

#: Linux's directory of this process's open descriptors, one link each.
_PROC_FD = Path("/proc/self/fd")


def fd_path(fd) -> str:
    """The path of the file open on *fd*, an ``os.fsync`` argument.

    *fd* is a descriptor or an object with a ``fileno`` method.  Read
    from ``/proc/self/fd`` where there is one, else asked of the kernel
    (macOS's ``F_GETPATH``).  Raises ``OSError`` where the file cannot
    be named, so that a case built on the name cannot run without it.
    """
    n = fd if isinstance(fd, int) else fd.fileno()
    if _PROC_FD.is_dir():
        return os.readlink(_PROC_FD / str(n))
    import fcntl

    if not hasattr(fcntl, "F_GETPATH"):
        raise OSError(f"no /proc/self/fd and no F_GETPATH to name fd {n}")
    # The kernel fills a buffer of MAXPATHLEN (1024) bytes.
    path = fcntl.fcntl(n, fcntl.F_GETPATH, bytes(1024))
    return os.fsdecode(path.partition(b"\0")[0])
