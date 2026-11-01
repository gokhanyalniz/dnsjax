r"""The ``dnsjax-twin`` driver sending itself SIGTERM at a chosen point.

A launch helper of ``lab/tests/test_run_status.py`` ("twin-sigterm-gc"),
run in place of the ``dnsjax-twin`` console script, with the driver's
own arguments.  The signal is the core's (``tests/_self_signal.py``,
which this imports), named by ``DNSJAX_TEST_SIGNAL``; its ``loop`` phase
sends it at the twin loop's second host sync.
"""

import sys

import _repo  # noqa: F401 -- the core suite's helpers
import _self_signal

if __name__ == "__main__":
    _self_signal.apply()
    from dnsjax_lab.twin.driver import main

    sys.exit(main())
