"""The control of a stepping run: when it ends, and how it closes.

:class:`RunControl` holds what every stepping loop needs and none
should write twice: the stop criteria, the flush of the diagnostic
streams, the abort on a non-finite value, the clocks and the closing
lines.  The loop itself -- which state is stepped, sampled and saved,
and at which cadences -- stays with its driver, the solver's
(:mod:`dnsjax.__main__`) or a plugin's, which calls the control at the
points its methods name, in the order they are listed.

Import it once JAX is configured, as :mod:`dnsjax.sharding`
(:mod:`dnsjax.bootstrap`).

When a run ends
---------------
The loop goes on while :meth:`RunControl.running` holds, which ends when

- the elapsed simulation time, counted from ``init.t0``, reaches
  ``stop.max_sim_time``;
- the process has run for ``stop.max_wall_time``;
- the corrector error exceeds ``step.corrector_tolerance``, but not
  under a fixed ``step.corrector_iterations``, which makes that error a
  diagnostic rather than a verdict (the
  :class:`~dnsjax.parameters.TimeStepping` docstring);
- ``E'`` falls below ``stop.laminarization_threshold``, under
  ``stop.check_laminarization``;
- a stop is requested: ``RUNNING`` deleted, or ``SIGUSR1``
  (:mod:`dnsjax.run_status`).

All but the simulation time are judged every ``outs.it_error_check``
steps (:meth:`RunControl.check`).  In between the corrector errors and
iteration counts stay on the device, so that JAX's async dispatch can
pipeline the steps.  What is synced is the running **maximum** of the
error since the previous sync, so a step that failed to converge
between two syncs is still seen: at most ``it_error_check`` steps late,
never missed.  :meth:`RunControl.stop` folds in the unsynced tail the
same way.

The wall-clock budget and the stop request are judged by all processes
together (:meth:`~dnsjax.run_status.RunStatus.stop_flags`, one
:meth:`~dnsjax.sharding.Sharding.any_process_each`): each process reads
its own clock from its own start, and a budget running out between two
processes' readings would otherwise send one into another step's
collectives while the other leaves the loop, hanging both.  Each such
poll is a host sync of every process, which ``dist.max_stall_time``
watches from the end of the first step on: a run whose processes stop
reaching them ends as stalled (:class:`~dnsjax.run_status.StallWatch`),
and every run reports the longest interval between two in its closing
lines.

Non-finite values
-----------------
Every diagnostic is guarded against non-finite floats: the streams scan
each flushed row on the host, and the synced scalars -- the corrector
error, ``E'``, and the initial and final statistics -- are checked
directly, as is any the loop reads itself (:meth:`RunControl.abort`).
A NaN or inf prints one ``FATAL: non-finite ...`` line naming the
quantity, flushes all streams unchecked (the offending rows are kept
for post-mortem), skips the final snapshot (the state is non-finite;
the last snapshot on disk is the post-mortem artefact) and exits with
code **3**.  Detection lags the device by at most the flush or
``it_error_check`` cadence, preserving async dispatch.

Flush points
------------
The streams are flushed after the first step, which compiles; by the
loop *before* every snapshot, so that a buffered non-finite row aborts
before a snapshot of the same broken state is written, and the streams
on disk are consistent with each snapshot; at the end; and on a
termination signal.  A stream whose buffer fills flushes itself.

Design notes
------------
Measurements and rejected alternatives: ``docs/design/runs-and-snapshots.md``.
"""

import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from functools import reduce
from time import perf_counter_ns
from typing import NoReturn

import jax
from jax import Array
from jax import numpy as jnp

from .parameters import ns_to_s, params
from .run_status import (
    EXIT_NON_FINITE,
    Outcome,
    RunStatus,
    StallWatch,
    loop_outcome,
)
from .sharding import sharding


class RunControl:
    """Decides when a stepping loop ends, and closes its run.

    Made once ``init.t0`` and ``init.it0`` are final (a resume sets
    them), of the parameters as they are then.  It keeps device scalars
    -- error maxima and iteration counts -- and the streams it flushes,
    never a field.  Every method is called by all processes, in the
    same order.

    *wall_time_start* is the ``perf_counter_ns`` reading at the process
    start, which the wall-clock budget counts from; *status* the
    entered status file.  *energy* gives the perturbation energy ``E'``
    of the state that :meth:`check` is handed; it is called under
    ``stop.check_laminarization`` alone, and a driver compiles it
    beforehand to keep that out of the timed steps.  *states* names the
    states the loop steps in lockstep, for the message on a non-finite
    corrector error (a single state needs no name), and *loop* what the
    ``Started`` and ``Stopped`` lines call it.

    After :meth:`stop`: ``n_steps``, the steps taken; ``last_error``,
    the largest corrector error over the last checked interval and the
    steps after it; ``corrections`` and ``first_corrections``, the
    corrector iterations of all states, over the run and in its first
    step.
    """

    _watch: StallWatch
    _bench_start: int

    def __init__(
        self,
        wall_time_start: int,
        status: RunStatus,
        energy: Callable[[Array], Array],
        *,
        states: Sequence[str] = ("",),
        loop: str = "timestepping",
    ) -> None:
        self._wall_time_start = wall_time_start
        self._status = status
        self._energy = energy
        self._states = tuple(states)
        self._loop = loop
        self._streams: tuple = ()

        budget = params.stop.max_wall_time
        self._wall_time_budget = (
            None if budget is None else int(budget.total_seconds() / ns_to_s)
        )
        horizon = params.stop.max_sim_time
        self._t_stop = (
            math.inf if horizon is None else params.init.t0 + horizon
        )
        if horizon is not None and params.init.t0 != 0.0:
            # Only when the two readings differ: on a t0 = 0 start the
            # horizon *is* the stop time and the line would be noise.
            sharding.print(
                f"Stopping at t = {self._t_stop:.6e} "
                "(init.t0 + stop.max_sim_time)."
            )

        self._out_of_time = False
        self._request: str | None = None
        self._laminarized = False
        self._e_prime = math.inf

        self.last_error = 0.0
        self.n_steps = self.corrections = self.first_corrections = 0
        self._counts: Sequence[Array] = ()
        self._c_sum = jnp.zeros((), dtype=jnp.int32)
        self._c_first: Array | None = None
        self._err_max = [
            jnp.zeros((), dtype=sharding.float_type) for _ in self._states
        ]

    # ── Ending on a non-finite value ─────────────────────────────────

    def abort(self, reason: str) -> NoReturn:
        """End the run on a non-finite value, *reason* naming it.

        Prints the ``FATAL`` line, flushes every stream unchecked and
        exits with code 3, writing no final snapshot (the module
        docstring, "Non-finite values").  An abort on a flushed row
        fires on the main process alone, since only it writes and
        scans, and relies on the launcher to tear down the peers, like
        ``sharding.exit``; one on a synced scalar fires on every
        process.
        """
        self._status.note(reason)
        sharding.print(f"FATAL: {reason}; aborting.")
        self.flush(check=False)
        sys.exit(EXIT_NON_FINITE)

    def abort_on(self, verdict: str | None) -> None:
        """Abort if *verdict*, what a stream returned, is a message."""
        if verdict is not None:
            self.abort(verdict)

    def require_finite(
        self,
        when: str,
        values: Mapping[str, Array],
        t: float,
        it: int | None = None,
    ) -> None:
        """Abort if a statistic in *values* is not finite, naming each.

        *when* is ``"initial"`` or ``"final"``, for the message.
        """
        bad = [k for k, v in values.items() if not math.isfinite(float(v))]
        if bad:
            self.abort(
                f"non-finite {when} statistic(s) {', '.join(bad)} "
                f"at t = {t:.6e}" + ("" if it is None else f", it = {it}")
            )

    # ── The streams ──────────────────────────────────────────────────

    def flush(self, check: bool = True) -> None:
        """Write out every stream's buffer and reset it.

        Each stream gates its disk write on the main process and resets
        on every process.  With *check* the flushed rows are scanned,
        and the run aborts on a non-finite one; the abort flushes the
        remaining streams with ``check=False``, and since a stream is
        reset before it reports, none is written twice.
        """
        for stream in self._streams:
            self.abort_on(stream.flush(check))

    def start(self, streams: Iterable, verdicts: Iterable[str | None]) -> None:
        """Open the run, right before the loop.

        *streams* are flushed in the order given, which decides the
        value an abort names when several hold a non-finite one: each
        has a ``flush(check)`` returning a message or ``None``, and an
        absent one is passed as ``None``.  *verdicts* are what their
        records of the initial state returned.  The first poll runs
        here, so a run without time or with a request takes no step.
        """
        self._streams = tuple(s for s in streams if s is not None)
        # A scheduler's SIGTERM or a Ctrl-C ends the run at once
        # (:mod:`dnsjax.run_status`); the flush runs first, so that no
        # buffered row is lost.  SIGKILL cannot be caught.
        self._status.on_termination_signal(self._flush_on_signal)
        for verdict in verdicts:
            self.abort_on(verdict)
        self._poll()
        stall_time = params.dist.max_stall_time
        self._watch = self._status.watch_stalls(
            None if stall_time is None else stall_time.total_seconds()
        )
        sharding.print(f"Started {self._loop} at", datetime.now())

    def _flush_on_signal(self, signum: int) -> None:
        # Unchecked: a non-finite abort here would only obscure the
        # (user- or scheduler-initiated) termination.  Eager: the signal
        # may find the main thread tracing a program, where the buffer
        # reads would otherwise join the trace.
        with jax.ensure_compile_time_eval():
            self.flush(check=False)
        sharding.print(f"Received signal {signum}; buffers flushed, exiting.")

    # ── The loop ─────────────────────────────────────────────────────

    def running(self, t: float) -> bool:
        """Whether to take another step from time *t*."""
        return (
            t < self._t_stop
            and not self._out_of_time
            and not self._corrector_failed
            and not self._laminarized
            and self._request is None
        )

    @property
    def _corrector_failed(self) -> bool:
        # A NaN, which only :meth:`stop` can meet here, is no verdict of
        # the corrector's: the final statistics name what it reached.
        return (
            params.step.corrector_iterations == 0
            and self.last_error > params.step.corrector_tolerance
        )

    def first_step_done(self, t: float, it: int, *states: Array) -> None:
        """Start the clock, at the top of the second iteration.

        The first step compiles, so it stays out of the timing: with
        async dispatch it may still be executing, hence the wait for
        *states*.  The flush of the rows it buffered comes before the
        clock for the same reason, and the stall watch starts here.
        """
        for state in states:
            jax.block_until_ready(state)
        self._watch.synced(t, it)
        self.flush()
        self._bench_start = perf_counter_ns()
        sharding.print("First iteration over at", datetime.now())

    def book(self, errors: Sequence[Array], counts: Sequence[Array]) -> None:
        """Book a step's final corrector error and iteration count.

        One of each per state, in the order of *states*, still on the
        device: nothing is synced here.  ``jnp.maximum`` carries a NaN
        through.
        """
        self._counts = counts
        for count in counts:
            self._c_sum = self._c_sum + count
        if self._c_first is None:
            self._c_first = self._c_sum
        self._err_max = [
            jnp.maximum(largest, error)
            for largest, error in zip(self._err_max, errors, strict=True)
        ]

    def check(self, t: float, it: int, state: Array) -> None:
        """Sync and judge the run, every ``outs.it_error_check`` steps.

        For the end of an iteration: *t* and *it* are the completed
        step's, and *state*, the state it produced, is read for ``E'``
        alone.  Does nothing between two checks.
        """
        if (it - params.init.it0) % params.outs.it_error_check != 0:
            return
        errors = [float(largest) for largest in self._err_max]
        self._err_max = [jnp.zeros_like(e) for e in self._err_max]
        for name, error in zip(self._states, errors, strict=True):
            if not math.isfinite(error):
                self.abort(
                    f"non-finite corrector error ({error}) in the "
                    + (f"{name} state in the " if name else "")
                    + f"steps up to t = {t:.6e}, it = {it}"
                )
        self.last_error = max(errors)

        if params.stop.check_laminarization:
            self._e_prime = float(self._energy(state))
            if not math.isfinite(self._e_prime):
                # A NaN would otherwise compare False against the
                # threshold and the run would keep going.
                self.abort(
                    f"non-finite perturbation energy E' ({self._e_prime}) "
                    f"at t = {t:.6e}, it = {it}"
                )
            self._laminarized = (
                self._e_prime < params.stop.laminarization_threshold
            )

        self._poll()
        self._watch.synced(t, it)

    def _poll(self) -> None:
        """Ask all processes for the time budget and a stop request."""
        budget = self._wall_time_budget
        late = (
            budget is not None
            and perf_counter_ns() - self._wall_time_start >= budget
        )
        self._out_of_time, self._request = self._status.stop_flags(
            late, sharding.any_process_each
        )

    # ── After the loop ───────────────────────────────────────────────

    def stop(self, t: float, it: int) -> None:
        """Sync the counters one last time and say why the loop ended.

        For right after the loop, before the final rows and snapshot.
        The sync also waits for every step in flight.
        """
        self.n_steps = it - params.init.it0
        if self.n_steps > 0:
            self.last_error = float(
                reduce(jnp.maximum, [*self._err_max, self.last_error])
            )
            self.corrections = int(self._c_sum)
            self.first_corrections = int(self._c_first)

        tolerance = params.step.corrector_tolerance
        if self._corrector_failed:
            sharding.print(
                f"Corrector failed to converge in the steps up to "
                f"t={t}, it={it}: max error {self.last_error:.3e}"
                + (
                    f" (c={int(self._counts[0])} on the last step)."
                    if len(self._states) == 1
                    else "."
                )
            )
        elif self.last_error > tolerance:
            sharding.print(
                f"Corrector ran its fixed "
                f"{params.step.corrector_iterations} iterations; the "
                f"largest final correction norm in the steps up to "
                f"t={t}, it={it} is {self.last_error:.3e}, above "
                f"step.corrector_tolerance ({tolerance:.3e})."
            )
        if self._laminarized:
            sharding.print(
                f"Laminarized: E' = {self._e_prime:.3e} < "
                f"{params.stop.laminarization_threshold:.3e} "
                f"at t={t}, it={it}."
            )
        if self._request is not None:
            sharding.print(
                f"Stop requested ({self._request}) at t={t}, it={it}."
            )
        sharding.print(f"Stopped {self._loop} at", datetime.now())

    def close(self, t: float, it: int) -> float | None:
        """Stop the clock, once the final snapshot is written.

        Prints how long the process has run, and returns the seconds
        since :meth:`first_step_done`, over ``n_steps - 1`` steps and
        the final writes, or ``None`` when no step was timed.  The
        stall watch runs on through the closing lines.
        """
        self._watch.synced(t, it)
        now = perf_counter_ns()
        alive = ns_to_s * (now - self._wall_time_start)
        sharding.print(f"Job has been alive for {alive:.2f}s.")
        if self.n_steps < 2:
            return None
        return ns_to_s * (now - self._bench_start)

    def finish(self, t: float, it: int) -> Outcome:
        """The last lines and the last flush; returns how the run ended.

        For the end of the run, after the loop's own summary.  A run
        with timed steps reports its longest interval between two host
        syncs, what ``dist.max_stall_time`` has to exceed, and its peak
        memory.
        """
        if self.n_steps > 1:
            longest = self._watch.summary()
            if longest is not None:
                sharding.print(longest)
            peak = _peak_device_bytes()
            if peak is not None:
                sharding.print(
                    f"Peak device memory: {peak / 2**30:.2f} GiB "
                    "(largest over this process's devices)."
                )
            # Every process: the CPU line gathers across them.
            host = _peak_host_memory_line()
            if host is not None:
                sharding.print(host)
        self.flush()
        return loop_outcome(
            t,
            it,
            corrector_error=(
                self.last_error if self._corrector_failed else None
            ),
            request=self._request,
            out_of_time=self._out_of_time,
            laminarized=self._laminarized,
        )


def _peak_device_bytes() -> int | None:
    """Largest ``peak_bytes_in_use`` over this process's devices.

    ``None`` where the backend keeps no allocator statistics (CPU), so
    the closing summary prints the line only where it means something
    (a GPU's allocator peak includes XLA's temporaries, which is the
    number to size a run against).  Per process: a multi-process run
    reports the main process's devices.  A CPU run reports host memory
    instead (:func:`_peak_host_memory_line`).
    """
    peaks = []
    for device in jax.local_devices():
        stats = device.memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            peaks.append(int(stats["peak_bytes_in_use"]))
    return max(peaks) if peaks else None


def _peak_host_kib() -> tuple[int, int, int] | None:
    """This process's ``(peak, shared, resident)`` memory, KiB.

    The peak is the kernel's high-water mark (``VmHWM``), the resident
    figure what the process holds now (``VmRSS``); the shared part is
    the file-backed and shared-memory pages resident now
    (``RssFile + RssShmem``: library text such as jaxlib's, and MPI's
    on-node segments), which every process on a node maps but the node
    holds once.  Falls back to ``getrusage`` (the peak alone, and ``-1``
    for the two figures it does not give) where ``/proc`` is absent, and
    to ``None`` where neither exists.
    """
    try:
        with open("/proc/self/status") as fh:
            status = dict(ln.split(":", 1) for ln in fh if ":" in ln)

        def kib(key: str) -> int:
            return int(status.get(key, "0 kB").split()[0])

        shared = kib("RssFile") + kib("RssShmem")
        return kib("VmHWM"), shared, kib("VmRSS")
    except (OSError, ValueError):
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, OSError):
        return None
    # Linux reports KiB, macOS bytes.
    return (peak // 1024 if sys.platform == "darwin" else peak), -1, -1


def _peak_host_memory_line() -> str | None:
    r"""The closing ``Peak host memory`` lines of a CPU run.

    A CPU run has no allocator statistics (:func:`_peak_device_bytes`),
    so it reports what the operating system saw: the largest per-rank
    high-water mark, and the fullest node's total -- each rank's peak
    minus its shared pages, plus one copy of the largest shared part on
    that node (an estimate: ranks peak at different moments, so it errs
    high).  A node's total is what an out-of-memory kill is decided on;
    a per-node sampler run beside the job records it over time
    (``examples/slurm/cpu.slurm``, ``MEMWATCH``).

    A second line, ``Resident host memory at the end``, sums what each
    rank still holds (``VmRSS``) the same way, at one moment: what the
    run settles at, where a high-water mark keeps any start-up
    transient (Design notes: "Peak versus resident host memory").

    Where the platform has no ``/proc`` the shared part is unknown: the
    first line then leaves it out, its node total counts every page a
    rank maps, and the second line is absent.

    Collective on a multi-process run (an all-gather of four ``int32``
    per rank -- three KiB figures and a node key -- so the payload is
    exact whether or not ``jax_enable_x64`` is on), so **every** rank
    must call it; the main process prints the result.  ``None`` off
    CPU, and where the platform reports no memory figure at all.
    """
    if params.dist.platform != "cpu":
        return None
    mem = _peak_host_kib()
    if mem is None:
        return None
    import socket
    import zlib

    import numpy as np

    node = zlib.crc32(socket.gethostname().encode()) % 2**31
    row = np.array([*mem, node], dtype=np.int32)
    if jax.process_count() > 1:
        from jax.experimental.multihost_utils import process_allgather

        rows = np.asarray(process_allgather(row)).reshape(-1, 4)
    else:
        rows = row[None]
    peak, shared, resident, node = (
        rows[:, i].astype(np.int64) for i in range(4)
    )

    measured = bool(np.all(shared >= 0))
    if not measured:
        shared = np.zeros_like(shared)
    of_it = (
        f", {np.max(shared) / 2**20:.2f} GiB of it shared pages"
        if measured
        else ""
    )
    counted = (
        "shared pages counted once"
        if measured
        else "shared pages counted in every rank"
    )

    def per_node(held: np.ndarray) -> list[int]:
        """Each node's *held* minus shared pages, plus its largest share."""
        return [
            int(np.sum(held[node == n] - shared[node == n]))
            + int(np.max(shared[node == n]))
            for n in np.unique(node)
        ]

    gib = 2**20  # KiB per GiB
    peaks = per_node(peak)
    lines = [
        f"Peak host memory: {np.max(peak) / gib:.2f} GiB per rank (max of "
        f"{len(peak)}{of_it}), {max(peaks) / gib:.2f} GiB per node "
        f"(fullest of {len(peaks)}, {counted})."
    ]
    if np.all(resident >= 0):
        held = per_node(resident)
        lines.append(
            "Resident host memory at the end: "
            f"{np.max(resident) / gib:.2f} GiB per rank (max of "
            f"{len(resident)}), {max(held) / gib:.2f} GiB per node "
            f"(fullest of {len(held)}, shared pages counted once)."
        )
    return "\n".join(lines)
