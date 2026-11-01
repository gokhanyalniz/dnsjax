r"""The run status files and the graceful stop request.

A run keeps ``RUNNING`` in its directory while it lives and leaves
``FINISHED``, ``STOPPED`` or ``TERMINATED`` behind; deleting
``RUNNING``, or a ``SIGUSR1`` to any of its processes, asks it to stop
gracefully (:mod:`dnsjax.run_status`).  This script pins that contract
in three tiers (the live-run machinery: ``tests/_run_status.py``):

1. **Units** (no solver launch, no JAX): every transition of
   :class:`~dnsjax.run_status.RunStatus` -- the end file and exit code
   of each way out, the note and snapshot lines, a stale ``RUNNING``
   replaced (dead pid, another host), a live one refused with nothing
   touched, a peer process recording only its own exception, the
   teardown bound armed on exactly the multi-process ``TERMINATED``
   ends, and, in a child process blocked at exit in native code, that
   bound exiting with status 1 and writing nothing -- plus the stop
   poll and :func:`~dnsjax.run_status.loop_outcome`.  The stall watch
   (:class:`~dnsjax.run_status.StallWatch`), each firing in a child
   process: off, only the closing line's bookkeeping; a lone stalled
   process recording its stall and exiting 5; process 0 of two
   recording it and leaving last, through its native bound; another
   process exiting 5 one lag later, writing nothing; a native call
   holding the interpreter lock ended silently by the native bound;
   syncs in time and a closed watch never firing; no second end file
   after a fired watch; and the teardown bound taking the timer over.
   The termination signals, each in a child process: an exit raised in
   a garbage-collector callback dropped by CPython (the premise); the
   same through a status, sent again through the wrapped hook, with
   nothing reported; one a bare ``except:`` drops, sent again at a
   tick; a repeat during the action ignored and ``SIGINT`` ending by
   ``SIGINT``; a signal while the end is recorded held, then delivered;
   no re-send or repeat cutting a cleanup short, however long it takes;
   and, in process, the first status entered taking the signals and
   giving them back.
2. **One process** (``dnsjax``, no launcher): a natural finish;
   ``rm RUNNING`` and ``SIGUSR1`` mid-run, each ending ``STOPPED`` with
   exit 0 and a final snapshot whose time the last ``stats.dat`` row
   carries; ``SIGTERM`` mid-run and, sent by the run itself from inside
   its setup (``tests/_self_signal.py``), during setup (exit 143); the
   same from inside a garbage-collector callback, in setup and in the
   stepping loop, where CPython discards the handler's exit, which must
   be delivered again (exit 143, the loop's streams flushed); a resume
   at the other precision (one ``dnsjax: error:`` line, exit 1) and a
   corrector that cannot converge (exit 4) and a run stalled for good
   in a snapshot write (``tests/_stall.py``; exit 5), each ending
   ``TERMINATED``; a second launch into a live run's directory
   refused, the live run untouched.  The natural finish runs watched,
   and every graceful end prints the closing interval line.
3. **Two processes** (``mpirun -np 2``): ``rm RUNNING``; ``SIGUSR1`` to
   rank 1 alone, which only an agreed stop survives (a rank leaving
   the loop alone hangs both); ``SIGUSR1`` to ``mpirun``, which must
   forward it.  Each must end with both ranks shut down.  And an
   ``OSError`` on rank 1 alone mid-write (``tests/_peer_error.py``),
   which must end the launch within the teardown bound rather than
   leave rank 0 waiting in the snapshot barrier; rank 0, then
   rank 1, stalled for good in a snapshot write, which the stall watch
   must end with exit 5, one ``TERMINATED`` block and no stack dump;
   and no rank catching SIGTERM once the distributed runtime is up and
   before its status takes the signal (``tests/_sigterm_disposition.py``).

Run as a script::

    uv run python tests/test_run_status.py              # all three
    uv run python tests/test_run_status.py --unit-only  # tier 1
    uv run python tests/test_run_status.py --no-mpi     # tiers 1 and 2
    uv run python tests/test_run_status.py --mpi-only   # tier 3
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _sigterm_disposition as _disposition  # noqa: E402
from _run_status import (  # noqa: E402
    HANG,
    LONG,
    SOLVER,
    Run,
    end_files,
    fields,
    live_natural,
    live_self_signal,
    live_stall,
    live_stop,
    run_cases,
    solver,
)

from dnsjax import run_status as rs  # noqa: E402

# --- Tier 1: units ----------------------------------------------------------


def _expect_exit(d: Path, exc: BaseException) -> None:
    """Enter a status in *d*, raise *exc* inside, check it re-raises."""
    try:
        with rs.RunStatus(directory=d):
            raise exc
    except type(exc):
        return
    raise AssertionError(f"{type(exc).__name__} was swallowed")


def unit_outcomes(d: Path) -> None:
    """Each driver outcome writes its file; RUNNING goes; lines hold."""
    for outcome in (
        rs.Outcome(rs.FINISHED, "stop.max_sim_time reached"),
        rs.Outcome(rs.STOPPED, "stop requested (RUNNING removed)"),
        rs.Outcome(rs.TERMINATED, "corrector failed", rs.EXIT_CORRECTOR),
    ):
        with rs.RunStatus(directory=d) as status:
            running = fields(d / rs.RUNNING)
            assert running["pid"] == str(os.getpid()), running
            assert running["host"] == socket.gethostname(), running
            status.snapshot_written("state00003.tar", 1.5, 150)
            status.outcome = outcome
        assert end_files(d) == [outcome.status], end_files(d)
        got = fields(d / outcome.status)
        assert got["reason"] == outcome.reason, got
        assert got["exit"] == str(outcome.exit_code), got
        assert got["started"] == running["started"], got
        assert got["snapshot"].startswith("state00003.tar (t = 1.5"), got
        assert outcome.status.lower() in got, got


def unit_exceptions(d: Path) -> None:
    """Every exception leaving the run is TERMINATED, and re-raised."""
    cases: list[tuple[BaseException, str | None, str, str]] = [
        (SystemExit(3), "non-finite E' at t = 1", "non-finite E'", "3"),
        (SystemExit(143), None, "signal 15 (SIGTERM)", "143"),
        (SystemExit(1), None, "exit code 1", "1"),
        (
            SystemExit("dnsjax: error: bad\nmore"),
            None,
            "dnsjax: error: bad",
            "1",
        ),
        (RuntimeError("boom\ntrace"), None, "RuntimeError: boom", "1"),
        (KeyboardInterrupt(), None, "signal 2 (SIGINT)", "130"),
    ]
    for exc, note, reason, code in cases:

        def body(exc=exc, note=note):
            with rs.RunStatus(directory=d) as status:
                if note is not None:
                    status.note(note)
                raise exc

        try:
            body()
        except BaseException as caught:
            assert caught is exc, caught
        else:
            raise AssertionError(f"{exc!r} was swallowed")
        assert end_files(d) == [rs.TERMINATED], (exc, end_files(d))
        got = fields(d / rs.TERMINATED)
        assert got["reason"].startswith(reason), (exc, got)
        assert got["exit"] == code, (exc, got)
        assert "process" not in got, got  # one process: no process line
    # SystemExit(0) is a clean end.
    with rs.RunStatus(directory=d):
        pass
    assert end_files(d) == [rs.FINISHED], end_files(d)


def unit_stale(d: Path) -> None:
    """A dead or foreign RUNNING is replaced, old end files cleared."""
    dead = subprocess.Popen(["true"])
    dead.wait()
    for host, pid in (
        (socket.gethostname(), dead.pid),
        ("another-host.invalid", os.getpid() + 0),
    ):
        (d / rs.RUNNING).write_text(
            f"started: then\nhost: {host}\npid: {pid}\n"
        )
        (d / rs.FINISHED).write_text("finished: earlier\n")
        (d / rs.TERMINATED).write_text("terminated: earlier\n")
        with rs.RunStatus(directory=d) as status:
            assert end_files(d) == [rs.RUNNING], end_files(d)
            assert fields(d / rs.RUNNING)["pid"] == str(os.getpid())
            status.outcome = rs.Outcome(rs.FINISHED, "ok")
        assert end_files(d) == [rs.FINISHED], end_files(d)


def unit_live_refusal(d: Path) -> None:
    """A RUNNING naming a live local process refuses, touching nothing."""
    with subprocess.Popen(["sleep", "60"]) as live:
        try:
            boot = rs._boot_id()
            text = (
                f"started: now\nhost: {socket.gethostname()}\n"
                f"pid: {live.pid}\n" + (f"boot: {boot}\n" if boot else "")
            )
            (d / rs.RUNNING).write_text(text)
            (d / rs.FINISHED).write_text("finished: earlier\n")
            try:
                with rs.RunStatus(directory=d):
                    raise AssertionError("entered beside a live run")
            except SystemExit as exc:
                assert "names a live process" in str(exc.code), exc.code
            assert (d / rs.RUNNING).read_text() == text, "RUNNING touched"
            assert end_files(d) == [rs.FINISHED, rs.RUNNING], end_files(d)
            # Another boot of this host: the pid is someone else's.
            if boot:
                (d / rs.RUNNING).write_text(
                    text.replace(f"boot: {boot}", "boot: another-boot")
                )
                with rs.RunStatus(directory=d) as status:
                    status.outcome = rs.Outcome(rs.FINISHED, "ok")
        finally:
            live.kill()
    for name in (rs.RUNNING, *rs.END_FILES):
        (d / name).unlink(missing_ok=True)


def unit_peer(d: Path) -> None:
    """A peer appends its own exception only; process 0 owns RUNNING."""
    agree, bound = rs._agree, rs._bound_teardown
    rs._agree = lambda flag: flag  # two processes, without JAX
    # A real bound would end this script (unit_teardown_bound tests it).
    rs._bound_teardown = lambda: None
    try:
        main = rs.RunStatus(0, 2, directory=d).__enter__()
        peer = rs.RunStatus(1, 2, directory=d).__enter__()
        # A peer's SystemExit (a shared refusal, a signal) records nothing.
        assert peer.__exit__(SystemExit, SystemExit(143), None) is False
        assert end_files(d) == [rs.RUNNING], end_files(d)
        peer = rs.RunStatus(1, 2, directory=d).__enter__()
        err = RuntimeError("RESOURCE_EXHAUSTED on rank 1")
        peer.__exit__(RuntimeError, err, None)
        assert end_files(d) == [rs.RUNNING, rs.TERMINATED], end_files(d)
        main.__exit__(SystemExit, SystemExit(143), None)
        assert end_files(d) == [rs.TERMINATED], end_files(d)
        blocks = (d / rs.TERMINATED).read_text().split("\n\n")
        assert len(blocks) == 2, blocks
        first = fields(d / rs.TERMINATED)
        assert first["reason"].startswith("RuntimeError: RESOURCE"), first
        assert first["process"].startswith("1 of 2 on "), first
        assert "process: 0 of 2 on " in blocks[1], blocks[1]
        assert "signal 15 (SIGTERM)" in blocks[1], blocks[1]
    finally:
        rs._agree, rs._bound_teardown = agree, bound


def unit_teardown_bound(d: Path) -> None:
    """A TERMINATED end bounds the teardown on several processes only."""
    agree, bound = rs._agree, rs._bound_teardown
    armed: list[int] = []
    rs._agree = lambda flag: flag  # two processes, without JAX
    rs._bound_teardown = lambda: armed.append(1)
    try:
        cases = [
            # (process index, count, exception, outcome, armed)
            (0, 1, RuntimeError("one process"), None, False),
            (1, 2, OSError(5, "Input/output error"), None, True),
            (1, 2, SystemExit(143), None, True),
            (0, 2, SystemExit(3), None, True),
            (0, 2, None, rs.Outcome(rs.TERMINATED, "corrector", 4), True),
            (0, 2, None, rs.Outcome(rs.STOPPED, "requested"), False),
            (0, 2, None, None, False),
        ]
        for index, count, exc, outcome, want in cases:
            armed.clear()
            status = rs.RunStatus(index, count, directory=d).__enter__()
            status.outcome = outcome
            status.__exit__(type(exc) if exc else None, exc, None)
            assert bool(armed) == want, (index, count, exc, outcome)
            for name in (rs.RUNNING, *rs.END_FILES):
                (d / name).unlink(missing_ok=True)
    finally:
        rs._agree, rs._bound_teardown = agree, bound


# A child that arms the bound, then blocks at exit in native code
# holding the GIL (``ctypes.PyDLL`` keeps it), as a teardown may.
_BLOCKED_EXIT = """
import atexit, ctypes
from dnsjax import run_status as rs
rs.TEARDOWN_GRACE = 1
rs._bound_teardown()
atexit.register(ctypes.PyDLL(None).sleep, 60)
"""


def unit_teardown_exit(d: Path) -> None:
    """The armed bound exits a blocked teardown, status 1, writing nothing."""
    start = time.monotonic()
    child = subprocess.run(
        [sys.executable, "-c", _BLOCKED_EXIT],
        capture_output=True,
        text=True,
        timeout=60,
    )
    took = time.monotonic() - start
    assert child.returncode == 1, f"exit {child.returncode}"
    assert child.stdout == child.stderr == "", (child.stdout, child.stderr)
    assert took < 30, f"exited after {took:.1f} s"


# A child running one stall watch, timed out at TIMEOUT, under the
# shortened LAG and GRACE: {body} runs inside the status, one sync
# marked, and {after} once it is left.
_STALL_CHILD = """
import atexit, ctypes, time
from pathlib import Path
from dnsjax import run_status as rs
rs.STALL_LAG = {lag}
rs.TEARDOWN_GRACE = {grace}
rs._agree = lambda flag: flag
with rs.RunStatus({index}, {count}, directory=Path({d!r})) as status:
    status.snapshot_written("state00003.tar", 1.5, 150)
    watch = status.watch_stalls({timeout})
    watch.synced(1.5, 150)
{body}
{after}
"""


def _stall_child(
    d: Path,
    body: str,
    *,
    index: int = 0,
    count: int = 1,
    timeout: float = 1.0,
    lag: int = 1,
    grace: int = 2,
    after: str = "",
) -> tuple[subprocess.CompletedProcess, float]:
    """Run :data:`_STALL_CHILD`; ``(the finished child, its seconds)``."""
    src = _STALL_CHILD.format(
        lag=lag,
        grace=grace,
        index=index,
        count=count,
        d=str(d),
        timeout=timeout,
        body="\n".join("    " + ln for ln in body.splitlines()),
        after=after,
    )
    start = time.monotonic()
    child = subprocess.run(
        [sys.executable, "-c", src],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return child, time.monotonic() - start


def _stall_record(d: Path, process: str | None) -> None:
    """The one TERMINATED block a stall at it = 150 leaves."""
    assert end_files(d) == [rs.TERMINATED], end_files(d)
    blocks = (d / rs.TERMINATED).read_text().strip().split("\n\n")
    assert len(blocks) == 1, blocks
    got = fields(d / rs.TERMINATED)
    assert got["reason"].startswith(
        "dist.max_stall_time exceeded: no host sync for "
    ), got
    assert got["reason"].endswith("since t = 1.500000e+00, it = 150"), got
    assert got["exit"] == str(rs.EXIT_STALL), got
    if process is None:
        assert "process" not in got, got
    else:
        assert got.get("process", "").startswith(process), got
    assert got["snapshot"].startswith("state00003.tar"), got


def unit_stall_off(d: Path) -> None:
    """Off: the closing line's bookkeeping alone, no thread, no timer."""
    before = threading.active_count()
    watch = rs.RunStatus(directory=d).watch_stalls(None)
    assert watch.summary() is None
    watch.synced(0.0, 1)
    assert watch.summary() is None
    time.sleep(0.05)
    watch.synced(0.1, 11)
    watch.synced(0.2, 21)
    line = watch.summary()
    assert line is not None, "no closing line after three syncs"
    assert line.startswith("Longest interval between host syncs: "), line
    assert line.endswith("from it = 1 to 11 (dist.max_stall_time: off)."), line
    assert threading.active_count() == before, "a thread started while off"
    assert watch.close() is False


def unit_stall_lone(d: Path) -> None:
    """A lone stalled process records, prints one line and exits 5."""
    child, took = _stall_child(d, "time.sleep(60)")
    assert child.returncode == rs.EXIT_STALL, (child.returncode, child.stderr)
    assert 0.9 < took < 15, f"exited after {took:.1f} s"
    _stall_record(d, None)
    assert child.stdout.count("FATAL: dist.max_stall_time exceeded") == 1, (
        child.stdout
    )
    assert child.stderr == "", child.stderr


def unit_stall_main(d: Path) -> None:
    """Process 0 of two records, then waits; its native bound ends it."""
    child, took = _stall_child(d, "time.sleep(60)", count=2)
    assert child.returncode == 1, (child.returncode, child.stderr)
    # T + 2 L + G = 1 + 2 + 2 s: after the other processes' 1 + 1 + 2.
    assert 4.5 < took < 20, f"exited after {took:.1f} s"
    _stall_record(d, "0 of 2 on ")
    assert child.stdout.count("FATAL: ") == 1, child.stdout
    assert child.stderr == "", child.stderr


def unit_stall_peer(d: Path) -> None:
    """Another process exits 5 one lag after its deadline, writing nothing."""
    child, took = _stall_child(d, "time.sleep(60)", index=1, count=2)
    assert child.returncode == rs.EXIT_STALL, (child.returncode, child.stderr)
    assert 1.9 < took < 15, f"exited after {took:.1f} s"  # T + L = 2 s
    assert end_files(d) == [], end_files(d)
    assert child.stdout == child.stderr == "", (child.stdout, child.stderr)


def unit_stall_gil(d: Path) -> None:
    """A native call keeping the lock: the native bound exits 1, silent."""
    child, took = _stall_child(d, "ctypes.PyDLL(None).sleep(60)")
    assert child.returncode == 1, (child.returncode, child.stderr)
    assert 2.5 < took < 20, f"exited after {took:.1f} s"  # T + G = 3 s
    assert end_files(d) == [rs.RUNNING], end_files(d)
    assert child.stdout == child.stderr == "", (child.stdout, child.stderr)


def unit_stall_rearm(d: Path) -> None:
    """Syncs in time never fire, and closing frees the timer for good."""
    body = (
        "for k in range(15):\n    time.sleep(0.2)\n    watch.synced(2.0, 151)"
    )
    # Past T + G of the last sync, with the watch closed.
    child, _ = _stall_child(d, body, after="time.sleep(4)")
    assert child.returncode == 0, (child.returncode, child.stderr)
    assert end_files(d) == [rs.FINISHED], end_files(d)
    assert child.stdout == child.stderr == "", (child.stdout, child.stderr)


def unit_stall_fired_exit(d: Path) -> None:
    """Leaving the status after the watch fired writes no second end."""
    child, took = _stall_child(d, "time.sleep(1.5)", count=2)
    assert child.returncode == 1, (child.returncode, child.stderr)
    assert 4.5 < took < 20, f"exited after {took:.1f} s"
    _stall_record(d, "0 of 2 on ")
    assert child.stdout.count("FATAL: ") == 1, child.stdout
    assert child.stderr == "", child.stderr


def unit_stall_teardown(d: Path) -> None:
    """An exception under a long watch: the teardown bound takes the timer.

    Its exit then blocks in native code holding the lock; only the
    teardown bound's 1 s, not the watch's 600 s, can end it in time.
    """
    body = (
        "atexit.register(ctypes.PyDLL(None).sleep, 60)\n"
        "raise RuntimeError('boom')"
    )
    child, took = _stall_child(d, body, count=2, timeout=600, grace=1)
    assert child.returncode == 1, (child.returncode, child.stderr)
    assert took < 30, f"exited after {took:.1f} s"
    assert end_files(d) == [rs.TERMINATED], end_files(d)
    got = fields(d / rs.TERMINATED)
    assert got["reason"] == "RuntimeError: boom", got


def unit_poll(d: Path) -> None:
    """The poll: RUNNING removed, SIGUSR1, the clock; a peer never stats."""

    def each(flags):
        return tuple(bool(f) for f in flags)

    rs.install_stop_signal()
    with rs.RunStatus(directory=d) as status:
        assert status.stop_flags(False, each) == (False, None)
        assert status.stop_flags(True, each) == (True, None)
        os.kill(os.getpid(), signal.SIGUSR1)
        try:
            assert status.stop_flags(False, each) == (False, "SIGUSR1")
        finally:
            rs._stop_signalled = False
        (d / rs.RUNNING).unlink()
        assert status.stop_flags(False, each) == (False, "RUNNING removed")
        status.outcome = rs.Outcome(rs.STOPPED, "requested")
    assert end_files(d) == [rs.STOPPED], end_files(d)
    # A peer reports only what the gather brings back.
    peer = rs.RunStatus(1, 2, directory=d)
    seen: list[tuple] = []
    assert peer.stop_flags(False, lambda f: seen.append(f) or each(f)) == (
        False,
        None,
    )
    assert seen == [(False, False, False)], seen
    signal.signal(signal.SIGUSR1, signal.SIG_DFL)


def unit_loop_outcome(d: Path) -> None:
    """Precedence: corrector failure, then a request, then the criteria."""
    lo = rs.loop_outcome
    kw = dict(request=None, out_of_time=False, laminarized=False)
    got = lo(1.0, 10, corrector_error=None, **kw)
    assert got.status == rs.FINISHED and "max_sim_time" in got.reason, got
    got = lo(1.0, 10, corrector_error=None, **{**kw, "out_of_time": True})
    assert "max_wall_time" in got.reason, got
    got = lo(1.0, 10, corrector_error=None, **{**kw, "laminarized": True})
    assert got.reason.startswith("laminarized"), got
    got = lo(
        1.0,
        10,
        corrector_error=None,
        request="SIGUSR1",
        out_of_time=True,
        laminarized=False,
    )
    assert got == rs.Outcome(
        rs.STOPPED, "stop requested (SIGUSR1) at t = 1.000000e+00, it = 10"
    ), got
    got = lo(1.0, 10, corrector_error=0.5, **{**kw, "request": "SIGUSR1"})
    assert (got.status, got.exit_code) == (rs.TERMINATED, 4), got


# A child that sends itself a termination signal from inside a
# garbage-collector callback, where CPython drops an exception leaving
# the callback, with a plain handler and no status: the premise of the
# termination cases.
_DROPPED_EXIT = """
import gc, os, signal, sys
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
sent = []
def callback(stage, info):
    if not sent:
        sent.append(stage)
        os.kill(os.getpid(), signal.SIGTERM)
gc.callbacks.append(callback)
gc.collect()
gc.callbacks.remove(callback)
print("survived", flush=True)
"""

# A child that enters one status, registers an action printing
# "action <signum>" ({action} adds to it) and runs {body} inside the
# status.  Leaving by an exception, it prints whether the signals' state
# was cleared ("clean True") and the re-send counts ("counts <hook>
# <tick> <skipped>") before re-raising.  {prelude} runs first.
_TERMINATION_CHILD = """
import gc, os, signal, sys, threading, time
from pathlib import Path
from dnsjax import run_status as rs
{prelude}
def action(signum):
    print("action", signum, flush=True)
{action}
def collect_with_signal(signum):
    sent = []
    def callback(stage, info):
        if not sent:
            sent.append(stage)
            os.kill(os.getpid(), signum)
    gc.callbacks.append(callback)
    try:
        gc.collect()
    finally:
        gc.callbacks.remove(callback)
try:
    with rs.RunStatus(directory=Path({d!r})) as status:
        status.on_termination_signal(action)
{body}
except BaseException:
    t = rs._termination
    clean = t.owner is None and t.signum is None and t.deferred is None
    print("clean", clean, flush=True)
    print("counts", t.counts["hook"], t.counts["tick"], t.counts["skipped"],
          flush=True)
    raise
"""


def _termination_child(
    d: Path, body: str, *, prelude: str = "", action: str = ""
) -> tuple[subprocess.CompletedProcess, tuple[int, int, int]]:
    """Run :data:`_TERMINATION_CHILD`; ``(the child, its counts)``.

    The counts are ``(hook, tick, skipped)``, ``(-1, -1, -1)`` when the
    child printed none.
    """
    src = _TERMINATION_CHILD.format(
        prelude=prelude,
        action="\n".join("    " + ln for ln in action.splitlines()),
        d=str(d),
        body="\n".join("        " + ln for ln in body.splitlines()),
    )
    child = subprocess.run(
        [sys.executable, "-c", src],
        capture_output=True,
        text=True,
        timeout=HANG,
    )
    counts = (-1, -1, -1)
    for line in child.stdout.splitlines():
        if line.startswith("counts "):
            hook, tick, skipped = (int(w) for w in line.split()[1:])
            counts = (hook, tick, skipped)
    return child, counts


def _terminated(d: Path, signum: int) -> None:
    """The one TERMINATED block a termination signal *signum* leaves."""
    assert end_files(d) == [rs.TERMINATED], end_files(d)
    blocks = (d / rs.TERMINATED).read_text().strip().split("\n\n")
    assert len(blocks) == 1, blocks
    got = fields(d / rs.TERMINATED)
    name = signal.Signals(signum).name
    assert got["reason"] == f"signal {signum} ({name})", got
    assert got["exit"] == str(128 + signum), got


def unit_termination_control(d: Path) -> None:
    """The premise: an exit raised in a gc callback is dropped."""
    child = subprocess.run(
        [sys.executable, "-c", _DROPPED_EXIT],
        capture_output=True,
        text=True,
        timeout=HANG,
    )
    assert child.returncode == 0, (child.returncode, child.stderr)
    assert "survived" in child.stdout, child.stdout
    assert "SystemExit: 143" in child.stderr, child.stderr


def unit_termination_discarded(d: Path) -> None:
    """A dropped exit is sent again through the hook; nothing is reported."""
    prelude = (
        "class Noisy:\n"
        "    def __del__(self):\n"
        "        raise ValueError('unrelated, still reported')\n"
    )
    body = (
        "Noisy()\n"
        "collect_with_signal(signal.SIGTERM)\n"
        "threading.Event().wait()"
    )
    child, (hook, _, _) = _termination_child(d, body, prelude=prelude)
    assert child.returncode == 128 + signal.SIGTERM, (
        child.returncode,
        child.stderr,
    )
    _terminated(d, signal.SIGTERM)
    assert child.stdout.count("action 15") == 1, child.stdout
    assert "clean True" in child.stdout, child.stdout
    # At least one: a re-send handled inside the same collection's
    # closing callback is dropped too, and the hook asks again.
    assert hook >= 1, child.stdout
    assert "SystemExit" not in child.stderr, child.stderr
    assert "ValueError: unrelated, still reported" in child.stderr, (
        child.stderr
    )


def unit_termination_swallowed(d: Path) -> None:
    """An exit a bare ``except:`` drops is sent again at a tick."""
    body = (
        "try:\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "except:\n"
        "    pass\n"
        "threading.Event().wait()"
    )
    child, (hook, tick, _) = _termination_child(d, body)
    assert child.returncode == 128 + signal.SIGTERM, (
        child.returncode,
        child.stderr,
    )
    _terminated(d, signal.SIGTERM)
    assert child.stdout.count("action 15") == 1, child.stdout
    assert (hook, tick >= 1) == (0, True), child.stdout


def unit_termination_repeat(d: Path) -> None:
    """A repeat during the action is ignored; SIGINT ends by SIGINT."""
    body = "os.kill(os.getpid(), signal.SIGINT)\nthreading.Event().wait()"
    action = "os.kill(os.getpid(), signal.SIGTERM)"
    child, _ = _termination_child(d, body, action=action)
    assert child.returncode == -signal.SIGINT, (
        child.returncode,
        child.stderr,
    )
    _terminated(d, signal.SIGINT)
    assert child.stdout.count("action ") == 1, child.stdout
    assert "action 2" in child.stdout, child.stdout
    assert "KeyboardInterrupt" in child.stderr, child.stderr


def unit_termination_ending(d: Path) -> None:
    """A signal while the end is recorded is held, then delivered."""
    prelude = (
        "record = rs.RunStatus._record\n"
        "def _record(self, outcome, peer=False):\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    record(self, outcome, peer)\n"
        "    print('recorded', flush=True)\n"
        "rs.RunStatus._record = _record\n"
    )
    child, _ = _termination_child(d, "pass", prelude=prelude)
    assert child.returncode == -signal.SIGTERM, (
        child.returncode,
        child.stderr,
    )
    assert "recorded" in child.stdout, child.stdout
    assert end_files(d) == [rs.FINISHED], end_files(d)
    got = fields(d / rs.FINISHED)
    assert (got["reason"], got["exit"]) == ("completed", "0"), got


def unit_termination_slow_cleanup(d: Path) -> None:
    """No re-send or repeat cuts a cleanup short, however long it takes.

    The exit unwinds through a ``finally`` that sends another SIGTERM
    and then blocks until a tick has passed and sent nothing (the
    ``skipped`` count), a state the parent waits for rather than a time.
    """
    body = (
        "released = threading.Event()\n"
        "def release():\n"
        "    while rs._termination.counts['skipped'] < 1:\n"
        "        time.sleep(0.05)\n"
        "    print('a tick passed', flush=True)\n"
        "    released.set()\n"
        "try:\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "finally:\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    print('cleanup waiting', flush=True)\n"
        "    threading.Thread(target=release, daemon=True).start()\n"
        "    released.wait()\n"
        "    print('cleanup done', flush=True)"
    )
    child, (hook, tick, skipped) = _termination_child(d, body)
    assert child.returncode == 128 + signal.SIGTERM, (
        child.returncode,
        child.stderr,
    )
    _terminated(d, signal.SIGTERM)
    out = child.stdout
    assert "a tick passed" in out and "cleanup done" in out, out
    assert out.index("a tick passed") < out.index("cleanup done"), out
    assert (hook, tick, skipped >= 1) == (0, 0, True), out
    assert out.count("action 15") == 1, out


def unit_termination_restore(d: Path) -> None:
    """The first status entered takes the signals and gives them back."""
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    hook = sys.unraisablehook
    t = rs._termination
    with rs.RunStatus(directory=d) as outer:
        assert t.owner is outer
        assert all(signal.getsignal(s) == t._handler for s in before)
        assert sys.unraisablehook == t._unraisable
        (d / "inner").mkdir()
        inner = rs.RunStatus(directory=d / "inner").__enter__()
        assert t.owner is outer, "a second status took the signals"
        inner.on_termination_signal(lambda signum: None)
        assert t.action is None, "a second status set the action"
        inner.__exit__(None, None, None)
        assert signal.getsignal(signal.SIGTERM) == t._handler
        outer.outcome = rs.Outcome(rs.FINISHED, "ok")
    assert {s: signal.getsignal(s) for s in before} == before
    assert sys.unraisablehook is hook
    assert t.owner is None


UNITS: list[Callable[[Path], None]] = [
    unit_outcomes,
    unit_exceptions,
    unit_stale,
    unit_live_refusal,
    unit_peer,
    unit_teardown_bound,
    unit_teardown_exit,
    unit_stall_off,
    unit_stall_lone,
    unit_stall_main,
    unit_stall_peer,
    unit_stall_gil,
    unit_stall_rearm,
    unit_stall_fired_exit,
    unit_stall_teardown,
    unit_poll,
    unit_loop_outcome,
    unit_termination_control,
    unit_termination_discarded,
    unit_termination_swallowed,
    unit_termination_repeat,
    unit_termination_ending,
    unit_termination_slow_cleanup,
    unit_termination_restore,
]


# --- Tiers 2 and 3: live runs -----------------------------------------------


def live_sigterm(d: Path, ctx: dict) -> None:
    """SIGTERM stays immediate: exit 143, TERMINATED, no RUNNING."""
    run = Run(solver(1, [*SOLVER, *LONG]), d)
    run.wait_for("First iteration over")
    run.proc.send_signal(signal.SIGTERM)
    rc = run.finish()
    assert rc == 128 + signal.SIGTERM, f"exit {rc}"
    assert end_files(d) == [rs.TERMINATED], end_files(d)
    got = fields(d / rs.TERMINATED)
    assert got["reason"] == "signal 15 (SIGTERM)", got
    assert got["exit"] == "143", got


def live_early_sigterm(d: Path, ctx: dict) -> None:
    """No rank catches SIGTERM between the runtime's start and RunStatus.

    On several processes ``jax.distributed.initialize`` would start
    JAX's preemption service, whose native handler takes SIGTERM and
    only sets a flag (``bootstrap._bootstrap_distributed`` turns it
    off); each rank reports its kernel-level disposition
    (``tests/_sigterm_disposition.py``).
    """
    shutil.copy(ctx["pids"], d / "pids.sh")
    cmd = ["mpirun", "-np", "2", "./pids.sh", sys.executable]
    cmd.append(str(_DISPOSITION))
    run = Run([*cmd, "--dist.np1", "2", *SOLVER], d)
    rc = run.finish(timeout=HANG)
    assert rc == 0, f"exit {rc}"
    lines = [ln for ln in run.stdout.splitlines() if _disposition.PREFIX in ln]
    assert len(lines) == 2, lines
    assert all(ln.endswith(f"{_disposition.PREFIX}no") for ln in lines), lines


def live_mismatch(d: Path, ctx: dict) -> None:
    """A precision mismatch on resume: one refusal line, exit 1, TERMINATED.

    ``res.double_precision`` is never compared by the parameter layers
    (a resume may run at either precision), so the snapshot's own
    check is the first to refuse; it must do so the way every other
    resume refusal does, not with a traceback.
    """
    args = [
        *SOLVER,
        "--init.snapshot",
        str(ctx["parent"]),
        "--res.double_precision",
        "False",
        "--stop.max_sim_time",
        "0.05",
    ]
    run = Run(solver(1, args), d)
    rc = run.finish()
    assert rc == 1, f"exit {rc}"
    assert "Traceback" not in run.stderr, "a traceback, not a refusal"
    assert "dnsjax: error:" in run.stderr and "precision" in run.stderr, (
        run.stderr[-300:]
    )
    assert end_files(d) == [rs.TERMINATED], end_files(d)
    got = fields(d / rs.TERMINATED)
    assert got["reason"].startswith("dnsjax: error:"), got
    assert got["exit"] == "1", got


def live_corrector(d: Path, ctx: dict) -> None:
    """A corrector that cannot converge: final snapshot, exit 4."""
    args = [*SOLVER, *LONG, "--step.corrector_tolerance", "1e-300"]
    run = Run(solver(1, args), d)
    rc = run.finish()
    assert rc == rs.EXIT_CORRECTOR, f"exit {rc}"
    assert end_files(d) == [rs.TERMINATED], end_files(d)
    got = fields(d / rs.TERMINATED)
    assert got["reason"].startswith("corrector failed to converge"), got
    assert got["exit"] == "4", got
    name = got["snapshot"].split(" ")[0]
    assert name != "state00000.tar" and (d / name).is_file(), got


def live_refusal(d: Path, ctx: dict) -> None:
    """A second launch into a live run's directory is refused."""
    first = Run(solver(1, [*SOLVER, *LONG]), d)
    first.wait_for("First iteration over")
    before = (d / rs.RUNNING).read_text()
    second = Run(solver(1, [*SOLVER, *LONG]), d)
    rc = second.finish()
    try:
        assert rc == 1, f"second launch exited {rc}"
        assert "names a live process" in second.stderr, "no refusal"
        assert (d / rs.RUNNING).read_text() == before, "RUNNING touched"
        assert end_files(d) == [rs.RUNNING], end_files(d)
    finally:
        (d / rs.RUNNING).unlink(missing_ok=True)
        rc = first.finish()
    assert rc == 0, f"the live run exited {rc}"
    assert end_files(d) == [rs.STOPPED], end_files(d)


def live_peer_error(d: Path, ctx: dict) -> None:
    """An I/O error on rank 1 alone ends both ranks, not a hang.

    Rank 1 raises in its slab of the initial snapshot while rank 0
    waits in the snapshot barrier (``tests/_peer_error.py``): rank 1
    records its error, then exits within the shortened teardown bound,
    writing nothing, and ``mpirun`` ends rank 0.
    """
    shutil.copy(ctx["pids"], d / "pids.sh")
    helper = Path(__file__).resolve().parent / "_peer_error.py"
    cmd = ["mpirun", "-np", "2", "./pids.sh", sys.executable, str(helper)]
    run = Run([*cmd, "--dist.np1", "2", *SOLVER, *LONG], d)
    rc = run.finish(timeout=120)
    assert rc is not None, "hung after rank 1's error"
    assert rc != 0, f"exit {rc}"
    got = fields(d / rs.TERMINATED)
    assert got["reason"].startswith("OSError: [Errno 28]"), got
    assert got["process"].startswith("1 of 2 on "), got
    assert "Timeout (" not in run.stderr, "the watchdog wrote to stderr"


#: The solver with one rank stalled for good (the stall cases).
_STALL_HELPER = Path(__file__).resolve().parent / "_stall.py"
#: The solver sending itself SIGTERM (the self-signal cases).
_SIGNAL_HELPER = Path(__file__).resolve().parent / "_self_signal.py"
#: Each rank's SIGTERM disposition after bootstrap (mpi-early-sigterm).
_DISPOSITION = Path(__file__).resolve().parent / "_sigterm_disposition.py"

ONE_PROCESS = [
    ("natural", live_natural),
    ("remove", live_stop(1, "remove")),
    ("usr1", live_stop(1, "launched")),
    ("sigterm", live_sigterm),
    ("sigterm-setup", live_self_signal("setup:plain", _SIGNAL_HELPER)),
    ("sigterm-gc-setup", live_self_signal("setup:gc", _SIGNAL_HELPER)),
    ("sigterm-gc-loop", live_self_signal("loop:gc", _SIGNAL_HELPER)),
    ("mismatch", live_mismatch),
    ("corrector", live_corrector),
    ("refusal", live_refusal),
    ("stall", live_stall(1, 0, _STALL_HELPER)),
]
TWO_PROCESSES = [
    ("mpi-remove", live_stop(2, "remove")),
    ("mpi-usr1-rank1", live_stop(2, "rank1")),
    ("mpi-usr1-mpirun", live_stop(2, "launched")),
    ("mpi-peer-error", live_peer_error),
    ("mpi-stall-rank0", live_stall(2, 0, _STALL_HELPER)),
    ("mpi-stall-rank1", live_stall(2, 1, _STALL_HELPER)),
    ("mpi-early-sigterm", live_early_sigterm),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    tier = ap.add_mutually_exclusive_group()
    tier.add_argument("--unit-only", action="store_true")
    tier.add_argument("--no-mpi", action="store_true")
    tier.add_argument("--mpi-only", action="store_true")
    cli = ap.parse_args()

    cases: list[tuple[str, Callable]] = []
    if not cli.mpi_only:
        cases += [(f.__name__, f) for f in UNITS]
    if not cli.unit_only:
        if not cli.mpi_only:
            cases += ONE_PROCESS
        if not cli.no_mpi:
            if shutil.which("mpirun") is None:
                print("mpirun is needed for the two-process tier")
                return 1
            cases += TWO_PROCESSES
    return run_cases(cases)


if __name__ == "__main__":
    sys.exit(main())
