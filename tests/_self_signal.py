r"""The ``dnsjax`` solver sending itself SIGTERM at a chosen point.

A launch helper of ``tests/test_run_status.py`` ("sigterm-setup",
"sigterm-gc-setup", "sigterm-gc-loop"), run in place of the ``dnsjax``
console script, with the solver's own arguments.  :func:`apply`
installs it in the calling process, which is how the lab's
twin-driver helper reuses it; importing the module alone changes
nothing, so the test scripts read its constants.

``DNSJAX_TEST_SIGNAL`` is ``<phase>:<where>``.  The phase places the
signal by construction, never by timing:

``setup``
    in the solver's setup: the first call of its ``with RunStatus``
    body, ``dnsjax.__main__.resolve_run_seeds``, sends it first;
``loop``
    in the stepping loop: at the first host sync
    (``run_status.StallWatch.synced``) whose ``it`` exceeds the first
    sync's, which is past "First iteration over" whatever
    ``outs.it_error_check``.

*where* says how: ``plain`` sends it there with ``os.kill``, whose
check for signals runs the handler before the call returns; ``gc``
sends it the same way from inside a garbage-collector callback of a
``gc.collect()`` forced there, so the handler runs inside the
callback, where CPython reports an exception leaving it as
unraisable and drops it (:mod:`dnsjax.run_status`, Design notes, "Why
a termination signal is delivered again").  Either way one
:data:`MARKER` line naming the phase is printed first, and whatever
``os.kill`` raises propagates.
"""

import gc
import os
import signal
import sys
import threading

from dnsjax import run_status

#: Printed, with the phase in brackets, just before the signal is sent.
MARKER = "dnsjax-test: SIGTERM sent"

_SPEC = os.environ.get("DNSJAX_TEST_SIGNAL", "")


def _send(phase: str) -> None:
    print(f"{MARKER} ({phase})", flush=True)
    os.kill(os.getpid(), signal.SIGTERM)


def _signal_here(phase: str, where: str) -> None:
    """Send SIGTERM now (``plain``) or from inside a collection (``gc``)."""
    if where == "plain":
        _send(phase)
        return
    main = threading.main_thread().ident
    sent: list[str] = []

    def callback(stage: str, info: dict) -> None:
        if not sent and threading.get_ident() == main:
            sent.append(stage)
            _send(phase)

    gc.callbacks.append(callback)
    try:
        gc.collect()
    finally:
        gc.callbacks.remove(callback)
    if not sent:
        raise AssertionError("the forced collection ran no callback")


def apply() -> None:
    """Install the signal named by ``DNSJAX_TEST_SIGNAL`` in this process."""
    phase, _, where = _SPEC.partition(":")
    if where not in ("plain", "gc"):
        raise SystemExit(f"DNSJAX_TEST_SIGNAL={_SPEC!r}: want phase:plain|gc")
    if phase == "setup":
        import dnsjax.__main__ as entry

        seeds = entry.resolve_run_seeds

        def resolve_run_seeds(*args, **kwargs):
            _signal_here("setup", where)
            return seeds(*args, **kwargs)

        entry.resolve_run_seeds = resolve_run_seeds
    elif phase == "loop":
        synced = run_status.StallWatch.synced
        seen: list[int] = []

        def _synced(self, t: float, it: int) -> None:
            synced(self, t, it)
            if not seen:
                seen.append(it)
            elif len(seen) == 1 and it > seen[0]:
                seen.append(it)
                _signal_here("loop", where)

        run_status.StallWatch.synced = _synced
    else:
        raise SystemExit(f"DNSJAX_TEST_SIGNAL={_SPEC!r}: want setup|loop")


if __name__ == "__main__":
    apply()
    from dnsjax.__main__ import main

    sys.exit(main())
