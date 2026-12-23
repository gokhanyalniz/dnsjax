r"""The ``dnsjax-twin`` driver killed inside a snapshot pair.

A launch helper of ``lab/tests/test_twin_driver.py`` (the guards), run
in place of ``python -m dnsjax_lab.twin``, with the driver's own
arguments: the process ends, with exit code 9 and no clean-up, once the
reference ``state00001.tar`` is committed and before its partner is.
"""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    from dnsjax_lab.twin import driver

    run = driver.run

    def run_killed(*args):
        # Imported here: the parameters are set by now.
        from dnsjax import snapshot

        save = snapshot.save_snapshot

        def save_then_die(state, t, it, path, **kwargs):
            save(state, t, it, path, **kwargs)
            if Path(path).name == "state00001.tar":
                os._exit(9)

        snapshot.save_snapshot = save_then_die
        return run(*args)

    driver.run = run_killed
    sys.exit(driver.main())
