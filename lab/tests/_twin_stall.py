r"""The ``dnsjax-twin`` driver with one rank stalled for good.

A launch helper of ``lab/tests/test_run_status.py`` ("twin-stall"), run
in place of the ``dnsjax-twin`` console script, with the driver's own
arguments.  The stall is the core's (``tests/_stall.py``, which this
imports): the named rank stops for good in the stepping loop's first
snapshot write, of the pair's reference ``state00001.tar``.
"""

import sys

import _repo  # noqa: F401 -- the core suite's helpers
import _stall

if __name__ == "__main__":
    _stall.apply()
    from dnsjax_lab.twin.driver import main

    sys.exit(main())
