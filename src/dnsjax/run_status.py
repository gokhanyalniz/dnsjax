r"""Run status files and the graceful stop request.

A solver run (``dnsjax``, or an entry point built on its run loop)
keeps one status file in its run directory (the working directory)
while it is live, and leaves one behind when it ends:

``RUNNING``
    Written by process 0 as soon as the JAX runtime is configured
    (``--help``, ``--sample-toml`` and a parameter error exit earlier
    and write nothing).  **Deleting it asks the run to stop
    gracefully**, as does a ``SIGUSR1`` sent to any of its processes
    (or to ``mpirun``, which forwards it to every rank).
``FINISHED``
    The run ended on one of its own criteria: ``stop.max_sim_time``,
    ``stop.max_wall_time`` or relaminarization.  Exit code 0.
``STOPPED``
    The run stopped on request (``RUNNING`` deleted, or ``SIGUSR1``).
    Exit code 0.
``TERMINATED``
    Anything else the process lived to record.  The exit code says
    which: :data:`EXIT_CORRECTOR` (4) for a corrector that failed to
    converge, :data:`EXIT_NON_FINITE` (3) for the non-finite guard,
    :data:`EXIT_STALL` (5) for a run whose processes stopped reaching
    their host syncs ("A stalled run" below), ``128 + n`` for signal
    ``n`` (SIGTERM, SIGINT), and 1 for a setup refusal or an uncaught
    exception.

A ``RUNNING`` with no live process behind it belongs to a run that was
given no chance to record its end: ``SIGKILL`` (the scheduler's last
resort, the out-of-memory killer), a lost node, or a native abort
inside XLA or MPI.  No Python code runs on any of those.

The stop request
----------------
A request is one more exit criterion of the stepping loop beside the
wall-clock budget, judged with it at the ``outs.it_error_check`` host
sync (:meth:`RunStatus.stop_flags`), so it takes the closing path that
budget already takes: the final stats row and extension records, the
final snapshot under ``outs.snapshot_save_final`` (default on), the
final reduced snapshot when due, and every stream flushed.  A request made
during setup or compilation is honoured before the first step, with
no step taken.  The decision is collective: process 0 alone looks for
``RUNNING`` and every process reports its own ``SIGUSR1``, and one
``any_process_each`` makes the answer the same on every process, so
all of them leave the loop on the same step.  A process that left
alone would wait forever in the next collective, and so would the
others.

``SIGTERM`` and ``SIGINT`` keep their immediate meaning.  From the
moment ``RUNNING`` is written until the end is recorded, either ends
the run at once, setup included, from wherever the main thread is: the
driver's flush of its streams runs first once they exist
(:meth:`RunStatus.on_termination_signal`), then ``SIGTERM`` exits
``128 + n`` and ``SIGINT`` raises ``KeyboardInterrupt``, so that the
process ends by ``SIGINT`` and a shell running it in a loop stops
(``TERMINATED`` records ``128 + n`` for both).  An exit that the code
running at that moment drops -- CPython drops one that leaves a
garbage-collector callback, a finalizer or a weakref callback, and a
bare ``except:`` drops any -- is raised again (Design notes, "Why a
termination signal is delivered again").  A repeat is ignored while the
flush runs and while the exit unwinds through a cleanup, however long
either takes; one that comes while the end is being recorded is held,
and delivered again as soon as the record is written, to the
dispositions the two signals had before ``RUNNING``, which the status
then gives back.  A flush or a cleanup that never returns is the stall
watch's to end ("A stalled run"), or ``SIGKILL``'s.  Before ``RUNNING``
is written, ``SIGTERM`` keeps its default action (on several
processes, :mod:`dnsjax.bootstrap` keeps off JAX's preemption service,
whose handler would catch it).  All of this is for a signal that
reaches a rank: ``mpirun`` sent either one can kill its ranks instead
of forwarding it (observed with Open MPI 5.0.11 on macOS), and then no
Python code runs.
A scheduler sends ``SIGKILL`` soon after ``SIGTERM`` (SLURM's
``KillWait``, often 30 s), which may not leave time for a final snapshot.
For a job time limit, set ``stop.max_wall_time`` below it, or ask the
scheduler for an early ``SIGUSR1`` (SLURM: ``--signal=USR1@<seconds>``).

The files
---------
Each file is ``key: value`` lines, its own event's timestamp first
(ISO 8601, local time with its offset).  The keys that follow are
``started``, ``reason``, ``exit`` and ``snapshot``, the newest
snapshot this run wrote (the point a resume continues from).
``RUNNING`` instead carries what identifies the live run: ``host``,
``pid``, ``boot`` (the kernel boot id, where there is one),
``processes`` and ``job`` (``SLURM_JOB_ID``, when set).

Process 0 writes ``RUNNING``, ``FINISHED`` and ``STOPPED``, and records
every abnormal end in ``TERMINATED``.  Another process appends a block
of its own (with a ``process`` line) only for an uncaught exception,
the one end it may live to record while process 0 sits in a collective
until it is killed.  Every write is complete or absent: a whole file
goes through a ``.partial`` rename, and ``TERMINATED`` blocks are
appended and ``fsync``-ed.  An end file is written before ``RUNNING``
is removed, so the directory always holds one status file.

An abnormal end of a multi-process run
--------------------------------------
On a multi-process run, a process whose run ends in ``TERMINATED``
exits at most :data:`TEARDOWN_GRACE` seconds later, even where it
ended alone and its peers wait for it in a collective (an I/O error
on some ranks): past that, the process exits with status 1, writing
nothing (``TERMINATED`` keeps the cause's own code).  Its launcher
then ends the others (``srun
--kill-on-bad-exit=1``, as the example job script sets; ``mpirun`` by
default), and without one the distributed runtime does, once its
heartbeat misses the exited process for ``dist.heartbeat_timeout``
seconds.  An end every process reaches together tears down in a few
seconds, well within the bound (Design notes, "Why an abnormal end
bounds its teardown").  ``FINISHED`` and ``STOPPED`` are left
unbounded.

A stalled run
-------------
A hang in which every process waits for another -- in a collective,
or on a filesystem that stopped answering -- raises nothing and never
returns to the stepping loop, so neither the stop poll nor
``stop.max_wall_time`` can end it, and the job would hold its nodes
until its time limit.  ``dist.max_stall_time`` (an ISO 8601 duration;
unset by default, which is off) ends such a run as ``TERMINATED`` with
:data:`EXIT_STALL` once its processes have gone that long without
reaching a host sync of the stepping loop (:class:`StallWatch`): the
stop poll every ``outs.it_error_check`` steps, watched from the end of
the first step, which compiles the stepping program, to the end of the
run, the final snapshot and the closing lines included.

When the watch fires, process 0 appends its ``TERMINATED`` block (the
reason names the last synced step and the time since it) and prints
one ``FATAL`` line; :data:`STALL_LAG` seconds later every other process
exits with :data:`EXIT_STALL`, writing nothing, and the launcher ends
process 0 (``srun --kill-on-bad-exit=1``, ``mpirun``), so the launch
returns :data:`EXIT_STALL` too.  A run of one process records, prints
and exits at once.  Nothing prints a stack dump.  The rows the streams
still buffered are lost, as on ``SIGKILL``; the ``snapshot`` line names
the point a resume continues from.

Behind each process's watch is a native bound, which exits the process
with status 1, writing nothing, :data:`TEARDOWN_GRACE` seconds after the
process's own action, and on process 0 of several :data:`STALL_LAG`
seconds later still, so that process 0 leaves last.  It ends a process
whose watch cannot act: a native call that keeps the interpreter lock,
or a record that never returns.  Such an end leaves ``RUNNING`` behind,
as ``SIGKILL`` does, and a process in uninterruptible I/O cannot be
ended by anything.

Set the value well above the longest interval a healthy run of the
same size takes between two host syncs, which every run reports in its
closing lines (``Longest interval between host syncs``), the watch on
or off: snapshot writes and filesystem pauses lengthen some intervals
to minutes, on a busy parallel filesystem to tens of minutes.  The value
belongs to the launch, so a resume never inherits it from its snapshot.
While on, the watch owns ``faulthandler``'s one timer (Design notes,
"Why a thread and a native timer").

A start removes the ``FINISHED``, ``STOPPED`` or ``TERMINATED`` of an
earlier segment.  It refuses, on every process and touching no file,
when ``RUNNING`` names a live process on this machine (same host,
same boot), since two runs would then append to one set of streams.
Any other ``RUNNING`` it reports and replaces: either the run that
wrote it was killed (above), or that run is live on another host,
which nothing here can see.

This module is stdlib-only and imports JAX lazily (for the start-up
agreement alone), so the entry points import it before JAX is
configured.

Design notes
------------
**Why SIGTERM stays immediate.**  A graceful ``SIGTERM`` would finish
the ``it_error_check`` interval and write the final snapshot before
exiting.  Under a scheduler's ``SIGKILL`` deadline that can lose the
race, and a run killed before its closing flush loses every row still
buffered, which the immediate handler writes out first.  ``SIGUSR1``
is the graceful signal, because a scheduler can send it minutes
ahead.

**Why a stale RUNNING is replaced, not refused.**  A chained cluster
job that resumes after a time-limit kill always finds its
predecessor's ``RUNNING`` (``SIGKILL`` leaves it), and almost always
on another node.  Refusing there would break every chain.  The refusal
is kept for the case it can prove: a live process with that pid on
this machine since this boot.

**What the poll costs.**  One process pays a ``stat`` of ``RUNNING``
per ``outs.it_error_check`` steps and no collective.  Several pay one
gather of three ``int32`` there; without the request, only a
``stop.max_wall_time`` run would gather, one ``int32``.  It sits at the
host sync the corrector-error check already makes, so asynchronous
dispatch loses nothing more.  Measured on CPU, two processes on one AMD
Ryzen 7 PRO 7840U over the MPI collectives, as the mean of 500 calls
after 20 warm-up ones: 0.30 ms for the three-flag gather, against
0.21 ms for the one-flag gather.  At the default cadence that is
0.03 ms per step: under 1 % of a step even for a `$16 \times 33 \times 16$`
plane Couette box (a few ms per step there), and a smaller share
wherever a step takes longer.

**Why SIGUSR1 restarts system calls.**  A process-directed signal can
be delivered to any thread that does not block it, an XLA or MPI
thread included.  Python installs its handlers without ``SA_RESTART``,
so a blocking call in such a thread would return ``EINTR``.
``signal.siginterrupt(SIGUSR1, False)`` asks for the restart (the
calls the kernel never restarts still return ``EINTR``, as for any
signal).  The two immediate signals need nothing of the kind: the run
ends either way, and the ones sent again reach the main thread alone
("Why a termination signal is delivered again").

**Why a termination signal is delivered again.**  A handler ends the run
by raising, which ends it only if the exception reaches
:meth:`RunStatus.__exit__`.  CPython runs a handler in the main thread
at its next check for pending signals, and an exception that leaves a
garbage-collector callback, a finalizer (``__del__``) or a weakref
callback is handed to ``sys.unraisablehook`` and dropped; a bare
``except:`` drops one silently (JAX 0.11.2 has 39 of them, some on its
compile path).  JAX registers a collector callback, run at the start and
end of every collection, and a C function's check for signals -- every
system call retried on ``EINTR`` makes one, as do ``os.kill`` and long
loops in C -- runs a collection that is due before the handlers, so a
signal that comes while one is due runs its handler inside that
callback.  With Python 3.12.14 and 3.14.4, an ``os.kill`` made from C
code that had allocated 5000 lists since the last bytecode boundary ran
its handler in the callback; at a bytecode boundary the order is the
reverse.  The exit would be lost, and the run would step on until
``SIGKILL``.

So the handler keeps the exit it raised and raises it again on any later
call that finds it gone, and a thread (``dnsjax-termination``) sends the
signal again: at once when the hook (wrapped while a status lives) is
handed the exit the handler raised, which it then reports nowhere, and
at a tick otherwise, every :data:`_RESEND_PERIOD` seconds.  Whether an
exit is gone or still unwinding is read from state, never from time:
while a ``finally``, an ``except`` or a ``with`` exit runs for it, even
one blocked in a system call, the main thread is handling the exit
(``sys.exception()`` in the handler, ``sys._current_exceptions()`` in
the thread, both checked with Python 3.12.14 and 3.14.4), and only once
nothing handles it is it gone.  The period paces the re-sends, and
nothing depends on what happens within it; a second is short against
SLURM's ``KillWait`` (30 s by default).  The signal goes to the main
thread alone (``signal.pthread_kill``), so that a blocking call there
returns ``EINTR`` as for the first one, and no XLA or MPI thread sees
it.  One that comes while the status is entered or left, or inside the
hook's own first instruction, is deferred to a tick: a raise there would
be dropped again, or skip ``__exit__``.  The thread waits in
``select.poll`` on a pipe, whose timeout the kernel keeps on the
monotonic clock: a timed lock wait follows the wall clock wherever
CPython was built without ``sem_clockwait`` (uv's builds of 3.12.14 and
3.14.4 among them), and with ``queue.SimpleQueue.get(timeout=1)`` 3 of
80 ticks came 184-659 ms after their start under WSL2, whose wall clock
stepped forward by 1.45-1.6 s about every 32 s against the monotonic
one; a step back would stretch a wait as much.  Measured on one AMD
Ryzen 7 PRO 7840U with Python 3.14.4, from the drop to the exit raised
again, over 20 interleaved pairs: 0.99-2.08 ms through the hook (median
1.37 ms), 1.001-1.006 s at a tick.

A flag acted on at safe points (rejected) would leave setup, which has
no loop, unserved, and hold the exit to the next stop poll in the loop;
a timed re-send without the state check (rejected) would cut a slow
cleanup short, a ``finally`` that removes a temporary directory on a
filesystem that stopped answering among them; the hook alone (rejected)
misses a bare ``except:``, and checks of the handler's frame alone
(rejected) miss finalizers and weakref callbacks; a ``threading.Timer``
started in the handler (rejected) could deadlock on ``threading``'s own
lock if the signal found the main thread holding it.

**Why an abnormal end bounds its teardown.**  A process leaving the
run alone goes through the interpreter's exit, whose ``atexit``
handlers tear down JAX's runtime; on the MPI collectives the first of
them (registered last) is their finalize, which waits for every
process, while the peers wait in their next collective for this one.
Neither side can move.  The process's distributed-runtime client
keeps sending its heartbeat meanwhile, so the runtime never declares
it lost, and the launcher, seeing no exit, ends nothing: the job
would hold its nodes until its time limit.  Reproduced with JAX
0.11.2 and Open MPI 4.1.6, two processes on one machine, an
``OSError`` raised on rank 1 alone in a new snapshot's write: rank 1's
main thread sat in the finalize (no Python frame left) and rank 0 in
the snapshot barrier, both still there when the launch was killed at
240 s, past the 100 s heartbeat timeout.  Under the bound, shortened
there to 5 s, the same launch ended 11 s after it began, ``mpirun``
ending rank 0; with ``mpirun``'s abort on a failed process turned off,
rank 0 aborted on the runtime's error 15 s after rank 1 exited, at a
``dist.heartbeat_timeout`` of 15 s.  ``tests/test_run_status.py``
("mpi-peer-error") runs that failure, the error raised in the
``fsync`` of rank 1's own slab.

``faulthandler.dump_traceback_later(..., exit=True)`` is the bound: a
native watchdog thread that needs no GIL (a teardown blocked in
native code may hold it) and stays armed through the ``atexit``
handlers.  It is armed before ``TERMINATED`` is written, since that
write can block too on a failing filesystem.  :data:`TEARDOWN_GRACE`
is about six times a healthy teardown at production size: on
ARCHER2, at 4096 processes on 32 nodes, an end file to ``srun``'s
return took about 10 s.  A teardown it cuts short loses nothing,
since the end is already recorded.  ``os._exit`` straight after the
record (rejected) would also skip the orderly shutdown of an end
every process shares, and a coordination service that vanishes under
its clients aborts them (``PollForError: UNAVAILABLE``, observed with
JAX 0.11.2).

The watchdog writes a dump of every thread's Python stack before it
calls ``_exit``, so the dump goes to ``/dev/null``.  Written to the
job's stderr, it would leave the exit waiting on that write, and a
stalled filesystem under the job log is the case the bound exists
for; nor would it say where the process sat, the stuck finalize
having no Python frame (above).

**Why the other processes leave first.**  Process 0 hosts the
distributed runtime's coordination service.  When it exits first, each
process still waiting loses the service, and its runtime client aborts
it with a native stack trace ("Check failure stack trace", then the MPI
library's own backtrace of the abort): one dump per process, thousands
in one job log.  When another process exits first, the launcher ends
process 0, which prints one warning line.  Both observed with JAX
0.11.2 and Open MPI 4.1.6, two processes on one machine, ``mpirun``
returning the exit code of the first process to exit.  Hence the order
of "A stalled run": process 0 records, the others exit
:data:`STALL_LAG` seconds later, and process 0's native bound fires
:data:`STALL_LAG` seconds after theirs.  At the defaults it comes 70 s
after their exit, before the 100 s ``dist.heartbeat_timeout`` at which
process 0's own runtime would abort it.  ``tests/test_run_status.py``
("mpi-stall-rank0", "mpi-stall-rank1") runs both shapes of the stall,
one rank blocked in a snapshot write while the other waits for it.

**Why a thread and a native timer.**  JAX releases the interpreter lock
while the main thread waits on a device result: with JAX 0.11.2 on
CPU, a Python thread ticking every 20 ms ran 238 of the ~244 ticks
that a 4.9 s wait for a device scalar allowed (and as many in a
``jax.block_until_ready``), and the waits of the collectives and of
file I/O release it too.  So a Python thread can record a
stall, which a native timer cannot; only a native call that keeps the
lock stops it, and the native bound covers that case.  The bound is
``faulthandler.dump_traceback_later(..., exit=True)``, its dump sent to
``/dev/null`` for the reasons above.  A process has one such timer: the
watch owns it while on, a caller's own is replaced, and
:meth:`RunStatus.__exit__` closes the watch, cancelling its timer,
before it arms the teardown bound, so nothing re-arms the stall timer
once the bound is armed.  The ``FATAL`` line goes out through
``os.write``, which no lock held by the stuck main thread can delay.
The native timer alone (rejected) records nothing and always exits 1;
the thread alone (rejected) leaves a process holding the lock to the
job's time limit; ``SIGALRM`` at its default action (rejected) is a
signal another library in the process may use.

**Why the watch starts after the first step.**  The first step
compiles the stepping program: seconds in a test, minutes at
production size, and nothing to do with the run's health.  Watching it
would put every timeout above the compile time, and a test's timeout
at the mercy of the machine's load; it is left unwatched, like the
setup before it.

**What the watch costs.**  A host sync moves the deadline under a lock:
0.3-0.5 µs per :meth:`StallWatch.synced` with the watch on and 0.2-0.3
µs off, the means of 500 calls after 20 warm-up ones, over six
interleaved on/off pairs on one AMD Ryzen 7 PRO 7840U.  Re-arming the
native timer joins its thread and starts another, 69-95 µs there, a
quarter to a third of the stop poll's gather ("What the poll costs"),
so it is re-armed only once ``STALL_LAG / 2`` seconds have passed since
its last arm: the bound then fires at most that much early, which
keeps every order above.  Re-armed at every sync (rejected), it would
cost 7-10 µs per step at the default ``outs.it_error_check``.
"""

import contextlib
import math
import os
import select
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import FrameType

RUNNING = "RUNNING"
FINISHED = "FINISHED"
STOPPED = "STOPPED"
TERMINATED = "TERMINATED"
#: The files a run leaves behind; a start removes an earlier segment's.
END_FILES: tuple[str, ...] = (FINISHED, STOPPED, TERMINATED)

#: Exit code of the non-finite guard (``FATAL: non-finite ...``).
EXIT_NON_FINITE: int = 3
#: Exit code of a run whose corrector failed to converge.
EXIT_CORRECTOR: int = 4
#: Exit code of a run whose processes stopped reaching their host syncs
#: (``dist.max_stall_time``; module docstring, "A stalled run").
EXIT_STALL: int = 5
#: Seconds a process of a multi-process run ending in ``TERMINATED``
#: may spend recording it and tearing down before it exits regardless
#: (module docstring, "An abnormal end of a multi-process run"); also
#: how long after its own action a stalled process's native bound
#: fires ("A stalled run").
TEARDOWN_GRACE: int = 60
#: Seconds a stalled multi-process run's process 0 has to record the
#: stall before the other processes exit (module docstring, "A stalled
#: run").
STALL_LAG: int = 10

# Set by the SIGUSR1 handler, read at each stop poll.  A flag only:
# the handler runs between two bytecodes of the main thread, wherever
# the loop happens to be.
_stop_signalled: bool = False


def _on_stop_signal(signum: int, frame: object) -> None:
    global _stop_signalled
    _stop_signalled = True


def install_stop_signal() -> None:
    """Make ``SIGUSR1`` request a graceful stop (:class:`RunStatus`).

    Call first thing in an entry point, before JAX starts: until a
    handler is installed, the signal's default action kills the
    process.  System calls it interrupts are restarted (Design notes,
    "Why SIGUSR1 restarts system calls").
    """
    signal.signal(signal.SIGUSR1, _on_stop_signal)
    signal.siginterrupt(signal.SIGUSR1, False)


#: The signals that end a run at once (module docstring, "The stop
#: request"); ``SIGUSR1`` asks for a graceful stop instead.
_TERMINATION_SIGNALS: tuple[int, ...] = (signal.SIGTERM, signal.SIGINT)
#: Seconds between two re-sends of a termination signal whose exit was
#: swallowed.  It paces the re-sends and nothing more: each one waits
#: for state that allows it (Design notes, "Why a termination signal is
#: delivered again").
_RESEND_PERIOD: float = 1.0
# The resender's requests besides a tick, a byte each down its pipe: an
# exit raised or a signal deferred (start the ticks), and an exit the
# hook saw dropped (send now).
_WAKE = b"W"
_NOW = b"N"


def _chained(exc: BaseException | None, target: BaseException | None) -> bool:
    """Whether *target* is *exc* or in its ``__context__`` chain."""
    seen: set[int] = set()
    while target is not None and exc is not None and id(exc) not in seen:
        if exc is target:
            return True
        seen.add(id(exc))
        exc = exc.__context__
    return False


class _Termination:
    """SIGTERM and SIGINT for the lifetime of a :class:`RunStatus`.

    One per process, :data:`_termination`; the module docstring is the
    contract and the Design notes ("Why a termination signal is
    delivered again") give the reasoning.  The first status entered in
    a process owns it: entering takes the signals and wraps
    ``sys.unraisablehook`` (:meth:`install`), leaving gives both back
    (:meth:`end`, :meth:`restore`).  :attr:`counts` counts, for the
    tests, the re-sends by path (``"hook"``: an exit the hook saw
    dropped; ``"tick"``: one found swallowed at a tick, or a deferred
    signal) and the ticks that found the state forbidding one
    (``"skipped"``).
    """

    def __init__(self) -> None:
        self.owner: RunStatus | None = None
        self.lock = threading.Lock()
        #: The resender's wake-up pipe, ``(read, write)``, both ends
        #: non-blocking, and its poller.
        self.pipe: tuple[int, int] | None = None
        self.poller = None  # a select.poll() on pipe[0]
        self.thread: threading.Thread | None = None
        self.main: int | None = None
        self.saved: dict[int, object] = {}
        self.previous_hook: Callable | None = None
        self.action: Callable[[int], None] | None = None
        #: The exit the handler raised, raised again while swallowed.
        self.exit: BaseException | None = None
        self.signum: int | None = None
        self.deferred: int | None = None
        self.held: int | None = None
        self.installing = False
        self.in_action = False
        self.ending = False
        self.exiting = False
        self.counts = {"hook": 0, "tick": 0, "skipped": 0}

    def start(self) -> None:
        """Start the resender thread, once per process.

        The first step of :meth:`RunStatus.__enter__`: starting a thread
        can fail, and nothing is written yet.
        """
        if self.pipe is None:
            read, write = os.pipe()
            os.set_blocking(read, False)
            os.set_blocking(write, False)
            self.poller = select.poll()
            self.poller.register(read, select.POLLIN)
            self.pipe = (read, write)
        if self.thread is None:
            self.main = threading.main_thread().ident
            thread = threading.Thread(
                target=self._resend, name="dnsjax-termination", daemon=True
            )
            thread.start()
            self.thread = thread

    def install(self, owner: "RunStatus") -> None:
        """Take SIGTERM and SIGINT for *owner*, unless a status owns them.

        The last step of :meth:`RunStatus.__enter__`, on the main thread
        (``signal.signal`` requires it): the hook first and the handler
        last, so that a signal finds everything in place.
        """
        if self.owner is not None:
            return
        self.installing = True
        try:
            with self.lock:
                self.owner = owner
                self.action = self.exit = self.signum = None
                self.deferred = self.held = None
                self.in_action = self.ending = self.exiting = False
                self.counts = dict.fromkeys(self.counts, 0)
                self._drain()
            self.previous_hook = sys.unraisablehook
            sys.unraisablehook = self._unraisable
            for signum in _TERMINATION_SIGNALS:
                self.saved[signum] = signal.signal(signum, self._handler)
        finally:
            self.installing = False

    def end(self, exc: BaseException | None) -> None:
        """Mark the end as being recorded: the first step of ``__exit__``.

        From here the handler holds a signal rather than raising, a
        deferred one becomes held, and the resender sends nothing.  *exc*
        is the exception leaving the status: when it is the tracked exit,
        the run already ends by its signal and a held one is dropped.
        """
        with self.lock:
            self.ending = True
            self.exiting = _chained(exc, self.exit)
            if self.deferred is not None:
                if self.held is None:
                    self.held = self.deferred
                self.deferred = None

    def restore(self) -> int | None:
        """Give the signals and the hook back: the last step of ``__exit__``.

        The dispositions are those the signals had when the status was
        entered (``SIG_DFL`` for one Python did not install).  Returns
        the signal held while the end was recorded, for the caller to
        deliver again, or ``None``.
        """
        try:
            for signum, saved in self.saved.items():
                signal.signal(
                    signum, signal.SIG_DFL if saved is None else saved
                )
            if sys.unraisablehook == self._unraisable:
                sys.unraisablehook = self.previous_hook
        finally:
            with self.lock:
                held = None if self.exiting else self.held
                self.owner = None
                self.action = self.exit = self.signum = None
                self.deferred = self.held = None
                self.saved = {}
                self._drain()
        return held

    def _request(self, code: bytes) -> None:
        """Wake the resender with *code*, never blocking.

        A full pipe drops the byte: requests are already waiting, and
        the state the resender acts on lives in the attributes.
        """
        with contextlib.suppress(BlockingIOError):
            os.write(self.pipe[1], code)

    def _drain(self) -> bytes:
        """Read and return every pending request."""
        got = b""
        while True:
            try:
                chunk = os.read(self.pipe[0], 4096)
            except BlockingIOError:
                return got
            if not chunk:
                return got
            got += chunk

    def _handler(self, signum: int, frame: FrameType | None) -> None:
        """The handler of both signals (the module docstring's rules)."""
        if self.ending:
            # The end is being recorded: hold the signal, cut nothing.
            if self.held is None:
                self.held = signum
            return
        if frame is not None and frame.f_code in _DEFERRING:
            # In the hook, or entering or leaving the status: a raise
            # would be dropped again or skip __exit__.  A tick sends it.
            self.deferred = signum
            self._request(_WAKE)
            return
        if self.in_action or _chained(sys.exception(), self.exit):
            # The action runs, or the exit unwinds through a cleanup: a
            # raise would cut either short, however long it takes.
            return
        if self.exit is None:
            # Marked first, so that a signal before the action ends is
            # ignored, here and in the resender alike.
            self.in_action = True
            try:
                self.signum = signum
                self.exit = (
                    KeyboardInterrupt()
                    if signum == signal.SIGINT
                    else SystemExit(128 + signum)
                )
                self._act(signum)
            finally:
                self.in_action = False
            self._request(_WAKE)
        raise self.exit

    def _act(self, signum: int) -> None:
        """Run the owner's action, once; its failure is recorded only.

        The signal's exit, not the action's error, ends the run: the
        error goes into the end's ``reason`` line.
        """
        action, owner = self.action, self.owner
        if action is None:
            return
        try:
            action(signum)
        except BaseException as exc:  # noqa: BLE001
            text = str(exc).strip().splitlines()
            name = type(exc).__name__
            what = f"{name}: {text[0]}" if text else name
            if owner is not None:
                owner.note(
                    f"signal {signum} ({_signal_name(signum)}), whose "
                    f"action failed: {what}"
                )

    def _unraisable(self, unraisable: object) -> None:
        """``sys.unraisablehook`` while a status lives.

        The exit handed in is the tracked one: it was dropped, so the
        resender sends the signal again at once, and nothing is printed.
        Anything else goes to the hook this one replaced; a signal
        handled in there raises, and is dropped like any other.
        """
        try:
            exit_ = self.exit
            if exit_ is not None and unraisable.exc_value is exit_:
                self._request(_NOW)
                return
            self.previous_hook(unraisable)
        except BaseException as exc:
            if self.exit is None or exc is not self.exit:
                raise
            self._request(_NOW)

    def _resend(self) -> None:
        """The resender thread: send the signal again when state allows.

        A request or a tick is acted on under :attr:`lock`, which
        :meth:`end` takes, so nothing is sent once the end has begun.
        Nothing is sent while the status is being entered, while the
        action runs, or while the main thread handles the exit (it is
        unwinding through a cleanup, however long that takes); the
        signal goes to the main thread alone.  It waits in
        ``select.poll``, whose timeout the kernel keeps on the monotonic
        clock: a timed lock wait here (a ``queue.SimpleQueue.get`` or a
        ``threading.Condition.wait`` with a timeout) follows the wall
        clock wherever CPython was built without ``sem_clockwait``, as
        uv's builds are, and a step of that clock shortens or stretches
        it.
        """
        due: float | None = None  # monotonic time of the next tick
        while True:
            wait = None
            if due is not None:
                wait = max(0, math.ceil((due - time.monotonic()) * 1e3))
            self.poller.poll(wait)
            got = self._drain()
            with self.lock:
                signum = self.deferred or self.signum
                if self.owner is None or self.ending or signum is None:
                    due = None
                    continue
                now = time.monotonic()
                tick = due is not None and now >= due
                if due is None or tick:
                    due = now + _RESEND_PERIOD
                if _NOW not in got and not tick:
                    continue  # a wake alone: the ticks start
                handled = sys._current_exceptions().get(self.main)
                if (
                    self.installing
                    or self.in_action
                    or _chained(handled, self.exit)
                ):
                    self.counts["skipped"] += 1
                    continue
                self.deferred = None
                self.counts["hook" if _NOW in got else "tick"] += 1
                with contextlib.suppress(OSError):  # main thread gone
                    signal.pthread_kill(self.main, signum)


_termination = _Termination()


@dataclass(frozen=True)
class Outcome:
    """How a run ended: its status file, the reason, the exit code."""

    status: str
    reason: str
    exit_code: int = 0


def loop_outcome(
    t: float,
    it: int,
    *,
    corrector_error: float | None,
    request: str | None,
    out_of_time: bool,
    laminarized: bool,
) -> Outcome:
    """The :class:`Outcome` of a stepping loop that ended on a criterion.

    *corrector_error* is the largest corrector error when the corrector
    failed to converge, ``None`` when it did (or ran a fixed count);
    *request* is the stop request (:meth:`RunStatus.stop_flags`).  A
    failed corrector wins over a request, and a request over the
    run's own criteria; a loop with none of these flags set reached
    its horizon.
    """
    at = f"at t = {t:.6e}, it = {it}"
    if corrector_error is not None:
        return Outcome(
            TERMINATED,
            "corrector failed to converge in the steps up to "
            f"t = {t:.6e}, it = {it} (max error {corrector_error:.3e})",
            EXIT_CORRECTOR,
        )
    if request is not None:
        return Outcome(STOPPED, f"stop requested ({request}) {at}")
    if laminarized:
        return Outcome(FINISHED, f"laminarized {at}")
    if out_of_time:
        return Outcome(FINISHED, f"stop.max_wall_time reached {at}")
    return Outcome(FINISHED, f"stop.max_sim_time reached {at}")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _boot_id() -> str | None:
    """The kernel's boot id, or ``None`` where there is none (non-Linux)."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def read_fields(path: Path) -> dict[str, str]:
    """The ``key: value`` fields of a status file's first block.

    A ``TERMINATED`` written by several processes holds one block
    each; this reads the first.  Raises ``OSError`` when *path* cannot
    be read.
    """
    fields: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            break
        key, sep, value = line.partition(":")
        if sep:
            fields.setdefault(key.strip(), value.strip())
    return fields


def _format(fields: dict[str, object]) -> str:
    return "".join(
        f"{key}: {value}\n"
        for key, value in fields.items()
        if value is not None
    )


def _write(path: Path, text: str) -> None:
    """Write *path* whole: a ``.partial`` sibling, ``fsync``, rename."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, path)


def _append(path: Path, text: str) -> None:
    """Append one block to *path*, blank-line separated, ``fsync``-ed."""
    with open(path, "a") as f:
        if f.tell() > 0:
            f.write("\n")
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists, under another user
    return True


def _live_owner(path: Path) -> str | None:
    """Why *path* belongs to a live run on this machine, or ``None``.

    Live means the ``host`` and ``boot`` it records are this machine's
    and the ``pid`` it records is running.  Where either side has no
    boot id, the host and pid decide alone; a refusal there can be
    lifted by deleting the file.
    """
    try:
        fields = read_fields(path)
        pid = int(fields["pid"])
    except (OSError, KeyError, ValueError):
        return None
    if fields.get("host") != socket.gethostname() or pid == os.getpid():
        return None
    boot, recorded = _boot_id(), fields.get("boot")
    if boot is not None and recorded is not None and boot != recorded:
        return None
    if not _alive(pid):
        return None
    return (
        f"{path} names a live process (pid {pid} on "
        f"{fields['host']}, started {fields.get('started', '?')}): "
        "another run is using this directory.  Wait for it to end "
        "(deleting RUNNING asks it to stop); if that process is not "
        "a dnsjax run, delete RUNNING and launch again."
    )


def _agree(flag: bool) -> bool:
    """Process 0's *flag* on every process (a collective)."""
    import numpy as np
    from jax.experimental.multihost_utils import broadcast_one_to_all

    return bool(broadcast_one_to_all(np.array([int(flag)], np.int32))[0])


def _bound_teardown() -> None:
    """Exit this process if it lives :data:`TEARDOWN_GRACE` s more.

    Arms ``faulthandler``'s watchdog: past the grace it calls
    ``_exit(1)``, its stack dump sent to ``/dev/null`` (Design notes,
    "Why an abnormal end bounds its teardown").
    """
    import faulthandler

    # Left open: the watchdog writes to it at the end of the process.
    devnull = os.open(os.devnull, os.O_WRONLY)
    faulthandler.dump_traceback_later(TEARDOWN_GRACE, exit=True, file=devnull)


def _signal_name(n: int) -> str:
    try:
        return signal.Signals(n).name
    except ValueError:
        return "?"


def _ended_by(exc: BaseException) -> tuple[str, int]:
    """``(reason, exit code)`` for an exception that ends the process."""
    if isinstance(exc, SystemExit):
        code = exc.code
        if isinstance(code, int):
            if 128 < code < 128 + 65:
                n = code - 128
                return f"signal {n} ({_signal_name(n)})", code
            return f"exit code {code}", code
        # SystemExit("message"): Python prints it and exits 1.
        text = str(code).strip().splitlines()
        return (text[0] if text else "exit code 1"), 1
    if isinstance(exc, KeyboardInterrupt):
        # Python ends an uncaught interrupt by re-raising SIGINT.
        return f"signal 2 ({_signal_name(2)})", 128 + 2
    text = str(exc).strip().splitlines()
    name = type(exc).__name__
    return (f"{name}: {text[0]}" if text else name), 1


def _block_for_good() -> None:
    """Hold the calling (main) thread until the process is ended.

    For an end already decided (:class:`StallWatch`): the termination
    signals are masked first, so a launcher's ``SIGTERM`` runs no Python
    handler past it, and the launcher's ``SIGKILL`` or the native bound
    ends the process.
    """
    signal.pthread_sigmask(
        signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGUSR1}
    )
    threading.Event().wait()


class StallWatch:
    """One process's watch over the host syncs of its stepping loop.

    The module docstring's "A stalled run" is the contract.  Made by
    :meth:`RunStatus.watch_stalls`.  *timeout* is
    ``dist.max_stall_time`` in seconds; ``None`` (off) keeps only the
    bookkeeping behind :meth:`summary`.  The driver calls :meth:`synced`
    at each host sync, the first of which starts the watch, and prints
    :meth:`summary` in its closing lines; :meth:`RunStatus.__exit__`
    calls :meth:`close`.
    """

    def __init__(self, status: "RunStatus", timeout: float | None) -> None:
        self.status = status
        self.timeout = timeout
        self._cond = threading.Condition()
        self._last: int | None = None  # monotonic ns of the last sync
        self._t = 0.0
        self._it = 0
        self._longest: tuple[int, int, int] | None = None  # ns, it, it
        self._armed: int | None = None  # monotonic ns of the last arm
        self._devnull: int | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._fired = False

    def _action_delay(self) -> float:
        """Seconds from a sync to this process's own action."""
        lagged = self.status.count > 1 and not self.status.main
        return self.timeout + (STALL_LAG if lagged else 0)

    def _bound_delay(self) -> float:
        """Seconds from a sync to this process's native bound."""
        last = self.status.count > 1 and self.status.main
        return (
            self._action_delay()
            + TEARDOWN_GRACE
            + (2 * STALL_LAG if last else 0)
        )

    def synced(self, t: float, it: int) -> None:
        """Mark a host sync at *t*, *it*: the stall deadline moves on.

        After the watch has fired (the stall cleared too late), this
        blocks for good instead, its native bound re-armed from now, so
        process 0 never steps on behind its ``TERMINATED`` record.
        """
        now = time.monotonic_ns()
        start = False
        with self._cond:
            fired = self._fired
            if not fired:
                if self._last is not None:
                    gap = now - self._last
                    if self._longest is None or gap > self._longest[0]:
                        self._longest = (gap, self._it, it)
                self._last, self._t, self._it = now, t, it
                start = (
                    self.timeout is not None
                    and self._thread is None
                    and not self._closed
                )
        if fired:
            self._arm(now)
            _block_for_good()
        if self.timeout is None or self._closed:
            return
        if start:
            self._thread = threading.Thread(
                target=self._watch, name="dnsjax-stall-watch", daemon=True
            )
            self._thread.start()
        if self._armed is None or now - self._armed >= STALL_LAG * 5e8:
            self._arm(now)

    def _arm(self, now: int) -> None:
        """(Re-)arm the native bound from *now* (main thread only)."""
        import faulthandler

        if self._devnull is None:
            # Left open: the bound writes its dump to it at the end.
            self._devnull = os.open(os.devnull, os.O_WRONLY)
        faulthandler.dump_traceback_later(
            self._bound_delay(), exit=True, file=self._devnull
        )
        self._armed = now

    def _watch(self) -> None:
        """The watch thread: wait for the deadline, then act once."""
        try:
            with self._cond:
                while True:
                    if self._closed:
                        return
                    due = self._last + int(self._action_delay() * 1e9)
                    left = (due - time.monotonic_ns()) / 1e9
                    if left <= 0:
                        break
                    self._cond.wait(left)
                self._fired = True
                t, it, last = self._t, self._it, self._last
            self._act(t, it, last)
        except BaseException:  # noqa: BLE001
            # A watch thread prints nothing, not even its own failure:
            # the native bound ends the process instead.
            pass

    def _act(self, t: float, it: int, last: int) -> None:
        """Record the stall (process 0), then exit or wait.

        Process 0 of several waits for the launcher; every other
        process, and a lone one, exits with :data:`EXIT_STALL`.
        """
        status = self.status
        try:
            if status.main:
                idle = (time.monotonic_ns() - last) / 1e9
                reason = (
                    "dist.max_stall_time exceeded: no host sync for "
                    f"{idle:.0f} s since t = {t:.6e}, it = {it}"
                )
                try:
                    status._record(Outcome(TERMINATED, reason, EXIT_STALL))
                finally:
                    os.write(1, f"FATAL: {reason}; aborting.\n".encode())
        finally:
            if not (status.main and status.count > 1):
                os._exit(EXIT_STALL)

    def summary(self) -> str | None:
        """The closing line: the longest interval between two syncs.

        ``None`` before two syncs have been marked.
        """
        if self._longest is None:
            return None
        gap, first, last = self._longest
        setting = "off" if self.timeout is None else f"{self.timeout:g} s"
        return (
            f"Longest interval between host syncs: {gap / 1e9:.2f} s, "
            f"from it = {first} to {last} "
            f"(dist.max_stall_time: {setting})."
        )

    def close(self) -> bool:
        """End the watch; ``True`` when it has fired (the end decided).

        Cancels the native bound of a watch that has not fired, which
        frees ``faulthandler``'s timer for the teardown bound.
        """
        with self._cond:
            self._closed = True
            fired = self._fired
            self._cond.notify_all()
        if not fired and self._armed is not None:
            import faulthandler

            faulthandler.cancel_dump_traceback_later()
            self._armed = None
        return fired


class RunStatus:
    """The run directory's status file, as a context manager.

    *process_index* and *process_count* are this process's place in
    the run (``jax.process_index()`` / ``jax.process_count()``, so
    construct it after the JAX runtime is configured).  Entering checks
    and replaces an earlier ``RUNNING`` (a collective on a
    multi-process run, so every process enters at the same point),
    writes the new one and, last, takes ``SIGTERM`` and ``SIGINT``,
    which from then on end the run (:meth:`on_termination_signal`);
    leaving writes the end file from :attr:`outcome`, or
    ``TERMINATED`` when an exception (a ``SystemExit`` included, unless
    its code is 0 or ``None``) is leaving, which it re-raises, and then
    gives both signals back.  A ``TERMINATED`` end with
    *process_count* above 1 first bounds the process's remaining life
    (:func:`_bound_teardown`).  Leaving closes the stall watch first
    (:meth:`watch_stalls`); one that has fired has decided the end
    itself, and leaving then blocks until the process is ended.  Enter
    it on the main thread; only the first status entered in a process
    takes the signals.  The module docstring is the contract.
    """

    def __init__(
        self,
        process_index: int = 0,
        process_count: int = 1,
        directory: str | os.PathLike = ".",
    ) -> None:
        self.index = process_index
        self.count = process_count
        self.main = process_index == 0
        self.dir = Path(directory).resolve()
        #: Set by the entry point from its driver's return; ``None``
        #: (no driver return) records a plain ``FINISHED``.
        self.outcome: Outcome | None = None
        self._started: str | None = None
        self._note: str | None = None
        self._snapshot: str | None = None
        self._owns_running = False
        self._watch: StallWatch | None = None

    @property
    def running(self) -> Path:
        return self.dir / RUNNING

    def __enter__(self) -> "RunStatus":
        # First: starting the resender thread can fail, and nothing is
        # written yet.
        _termination.start()
        refusal = _live_owner(self.running) if self.main else None
        refused = refusal is not None
        if self.count > 1:
            refused = _agree(refused)
        if refused:
            # Raised before anything is written, so no file of the
            # live run is touched (``__exit__`` does not run either).
            raise SystemExit(
                f"dnsjax: error: {refusal}"
                if refusal is not None
                else "dnsjax: error: process 0 found another run live "
                "in this directory"
            )
        if self.main:
            if self.running.exists():
                try:
                    old = self.running.read_text().rstrip()
                except OSError:
                    old = "(unreadable)"
                print(
                    "Replacing the RUNNING of an earlier run, which "
                    "either ended without recording it (SIGKILL, a "
                    "lost node) or is live on another host:\n  "
                    + old.replace("\n", "\n  "),
                    flush=True,
                )
            for name in END_FILES:
                (self.dir / name).unlink(missing_ok=True)
            self._started = _now()
            _write(
                self.running,
                _format(
                    {
                        "started": self._started,
                        "host": socket.gethostname(),
                        "pid": os.getpid(),
                        "boot": _boot_id(),
                        "processes": self.count,
                        "job": os.environ.get("SLURM_JOB_ID"),
                    }
                ),
            )
            self._owns_running = True
        # Last: from here SIGTERM and SIGINT end the run.
        _termination.install(self)
        return self

    def on_termination_signal(self, action: Callable[[int], None]) -> None:
        """Run *action(signum)* once, on the first SIGTERM or SIGINT.

        For a driver's flush of its streams, registered once they exist.
        It runs in the signal handler before the run's exit is raised,
        wherever the signal finds the main thread (in a JAX trace, a
        garbage collection or a print, among others), so it must not
        depend on where that is.  A repeat while it runs is ignored, and
        an exception it raises goes into the end's ``reason`` line
        without replacing the signal's exit.  A status that does not own
        the signals (one entered after another in the same process)
        ignores it.
        """
        if _termination.owner is self:
            _termination.action = action

    def stop_flags(
        self,
        late: bool,
        any_process_each: Callable[[Sequence[bool]], tuple[bool, ...]],
    ) -> tuple[bool, str | None]:
        """Poll the stop criteria: ``(out_of_time, request)``.

        *late* is this process's own wall-clock verdict; *request* is
        ``"RUNNING removed"`` (process 0 found it gone), ``"SIGUSR1"``
        (some process received one) or ``None``.  Both are OR-ed over
        the processes by *any_process_each*
        (:meth:`dnsjax.sharding.Sharding.any_process_each`), so every
        process must poll at the same point of the loop.
        """
        removed = self._owns_running and not self.running.exists()
        late, removed, signalled = any_process_each(
            (late, removed, _stop_signalled)
        )
        if removed:
            return late, "RUNNING removed"
        return late, "SIGUSR1" if signalled else None

    def watch_stalls(self, timeout: float | None) -> StallWatch:
        """This process's :class:`StallWatch`, closed on leaving.

        *timeout* is ``dist.max_stall_time`` in seconds, ``None`` for
        off (the closing line's bookkeeping alone).  Call it once, on
        every process, before the stepping loop.
        """
        self._watch = StallWatch(self, timeout)
        return self._watch

    def note(self, reason: str) -> None:
        """Record why the run is about to exit (the ``reason`` line)."""
        self._note = reason

    def snapshot_written(self, name: str, t: float, it: int) -> None:
        """Record the newest snapshot (the ``snapshot`` line)."""
        self._snapshot = f"{name} (t = {t:.6e}, it = {it})"

    def __exit__(self, exc_type, exc, tb) -> bool:
        owns = _termination.owner is self
        if owns:
            # First: from here a termination signal is held, not raised.
            _termination.end(exc)
        held = None
        try:
            if self._watch is not None and self._watch.close():
                # The stall watch has fired: it records the end itself,
                # and the launcher or its native bound ends this process.
                _block_for_good()
            if exc is None or (
                isinstance(exc, SystemExit) and exc.code in (0, None)
            ):
                outcome = self.outcome or Outcome(FINISHED, "completed")
            else:
                reason, code = _ended_by(exc)
                outcome = Outcome(TERMINATED, self._note or reason, code)
            if outcome.status == TERMINATED and self.count > 1:
                # Before the record, which can block on a failing
                # filesystem.
                _bound_teardown()
            if self.main:
                self._record(outcome)
            elif isinstance(exc, Exception):
                # A peer records only its own exception (the module
                # docstring says why), with the process it happened on.
                self._record(outcome, peer=True)
        finally:
            if owns:
                held = _termination.restore()
        if held is not None:
            # A signal that came while the end was recorded, delivered
            # again to the dispositions given back above.
            signal.raise_signal(held)
        return False

    def _record(self, outcome: Outcome, peer: bool = False) -> None:
        fields: dict[str, object] = {
            outcome.status.lower(): _now(),
            "started": self._started,
            "reason": outcome.reason,
            "exit": outcome.exit_code,
        }
        if outcome.status == TERMINATED and self.count > 1:
            fields["process"] = (
                f"{self.index} of {self.count} on {socket.gethostname()}"
            )
        fields["snapshot"] = self._snapshot
        path = self.dir / outcome.status
        if outcome.status == TERMINATED:
            _append(path, _format(fields))
        else:
            _write(path, _format(fields))
        if self._owns_running and not peer:
            self.running.unlink(missing_ok=True)
            self._owns_running = False


#: The code in whose frames :meth:`_Termination._handler` defers a
#: signal rather than raise: the hook, and the steps entering and
#: leaving a status.
_DEFERRING: frozenset = frozenset(
    f.__code__
    for f in (
        _Termination.install,
        _Termination.end,
        _Termination.restore,
        _Termination._unraisable,
        RunStatus.__enter__,
        RunStatus.__exit__,
    )
)
