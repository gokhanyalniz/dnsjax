# Runs and snapshots

## `__main__`

### Crossing the basis boundary in the loop

Both crossings out of the component basis run in the hot loop (the physical
view on every stats, snapshot or reduced-snapshot step, the `E'` read every
`outs.it_error_check`), so the geometry exports the map already jitted: run
eagerly it costs ~5-6 times as much and holds as many field-sized temporaries
beside `state`. Nothing a flow module exports is jitted *again* in `run`: an
outer `jit` would trace the flow's functions with its global arrays as
constants, which one process accepts and a multi-process run refuses. So the
`E'` read is two dispatches, whose physical intermediate lives only between
them, outside the step program's peak. The identity map stays bare: the loop
relies on `state_phys is state` there for its release to free anything.

## `run_control`

### Why the streams are handed over in one call

`RunControl.start` takes every stream at once, in flush order. A method that
registers each stream where it is made would be shorter to call, but the order
would then follow the code that builds them (rejected): a flush aborts at the
first stream with a non-finite row, so the order decides which quantity the
`FATAL` line and the status file name, and a driver may have to build a binary
stream before a text one that should be named first.

### Peak versus resident host memory

A high-water mark keeps any start-up transient: on ARCHER2 (hardware:
`docs/scaling.md`) one at 1.46 GiB a rank stood over 0.95-1.3 GiB of stepping
on every 4-node layout (`sharding.Sharding.distribute`). Hence the second
closing line, the resident memory at the end, which is what the run settles at.

## `run_status`

### Why SIGTERM stays immediate

A graceful `SIGTERM` would finish the `it_error_check` interval and write the
final snapshot before exiting. Under a scheduler's `SIGKILL` deadline that can
lose the race, and a run killed before its closing flush loses every row still
buffered, which the immediate handler writes out first. `SIGUSR1` is the
graceful signal, because a scheduler can send it minutes ahead.

### Why a stale RUNNING is replaced, not refused

A chained cluster job that resumes after a time-limit kill always finds its
predecessor's `RUNNING` (`SIGKILL` leaves it), and almost always on another
node. Refusing there would break every chain. The refusal is kept for the case
it can prove: a live process with that pid on this machine since this boot.

### What the poll costs

One process pays a `stat` of `RUNNING` per `outs.it_error_check` steps and no
collective. Several pay one gather of three `int32` there; without the request,
only a `stop.max_wall_time` run would gather, one `int32`. It sits at the host
sync the corrector-error check already makes, so asynchronous dispatch loses
nothing more. Measured on CPU, two processes on one AMD Ryzen 7 PRO 7840U over
the MPI collectives, as the mean of 500 calls after 20 warm-up ones: 0.30 ms
for the three-flag gather, against 0.21 ms for the one-flag gather. At the
default cadence that is 0.03 ms per step: under 1 % of a step even for a
$16 \times 33 \times 16$ plane Couette box (a few ms per step there), and a
smaller share wherever a step takes longer.

### Why SIGUSR1 restarts system calls

A process-directed signal can be delivered to any thread that does not block
it, an XLA or MPI thread included. Python installs its handlers without
`SA_RESTART`, so a blocking call in such a thread would return `EINTR`.
`signal.siginterrupt(SIGUSR1, False)` asks for the restart (the calls the
kernel never restarts still return `EINTR`, as for any signal). The two
immediate signals need nothing of the kind: the run ends either way, and the
ones sent again reach the main thread alone ("Why a termination signal is
delivered again").

### Why a termination signal is delivered again

A handler ends the run by raising, which works only if the exception reaches
`RunStatus.__exit__`. CPython runs a handler in the main thread at its next
check for pending signals, and an exception that leaves a garbage-collector
callback, a finalizer (`__del__`) or a weakref callback is handed to
`sys.unraisablehook` and dropped; a bare `except:` drops one silently (JAX
0.11.2 has 39 of them). JAX registers a collector callback, and a C function's
check for signals (every system call retried on `EINTR` makes one) runs a
collection that is due before the handlers, so a signal can run its handler
inside that callback: reproduced with Python 3.12.14 and 3.14.4, by an
`os.kill` from C code that had allocated 5000 lists since the last bytecode
boundary. The exit would be lost, and the run would step on until `SIGKILL`.

So the handler keeps the exit it raised and raises it again on any later call
that finds it gone, and a thread (`dnsjax-termination`) sends the signal again:
at once when the hook (wrapped while a status lives) is handed that exit, and
otherwise at a tick, every `_RESEND_PERIOD` seconds. Whether an exit is gone or
still unwinding is read from state, never from time: while a `finally`, an
`except` or a `with` exit runs for it, the main thread is handling the exit
(`sys.exception()` in the handler, `sys._current_exceptions()` in the thread).
The period only paces the re-sends; a second is short against SLURM's
`KillWait` (30 s by default). The signal goes to the main thread alone
(`signal.pthread_kill`), so that a blocking call there returns `EINTR` and no
XLA or MPI thread sees it. One that comes while the status is entered or left,
or inside the hook's own first instruction, is deferred to a tick: a raise
there would be dropped again, or skip `__exit__`.

The thread waits in `select.poll` on a pipe, whose timeout the kernel keeps on
the monotonic clock. A timed lock wait follows the wall clock wherever CPython
was built without `sem_clockwait` (uv's builds of 3.12.14 and 3.14.4 among
them): where the wall clock was stepped forward by 1.45-1.6 s about every 32 s,
3 of 80 one-second ticks came after 184-659 ms, and a step back would stretch
one as much. Measured on one AMD Ryzen 7 PRO 7840U with Python 3.14.4, from the
drop to the exit raised again, over 20 interleaved pairs: 0.99-2.08 ms through
the hook, 1.001-1.006 s at a tick.

Rejected:

- a flag acted on at safe points: it leaves setup, which has no loop, unserved,
  and holds the exit to the next stop poll in the loop;
- a timed re-send without the state check: it cuts a slow cleanup short, such
  as a `finally` that removes a directory on a filesystem that stopped
  answering;
- the hook alone, which misses a bare `except:`, or checks of the handler's
  frame alone, which miss finalizers and weakref callbacks;
- a `threading.Timer` started in the handler: it can deadlock on `threading`'s
  own lock if the signal finds the main thread holding it.

### Why an abnormal end bounds its teardown

A process leaving the run alone goes through the interpreter's exit, whose
`atexit` handlers tear down JAX's runtime. On the MPI collectives the first of
them is their finalize, which waits for every process, while the peers wait in
their next collective for this one. Neither side can move; the process keeps
sending its heartbeat, so the runtime never declares it lost, and the launcher
sees no exit: the job would hold its nodes until its time limit. Reproduced
with JAX 0.11.2 and Open MPI 4.1.6, two processes, an `OSError` on rank 1 alone
in a snapshot's write: both were still there at 240 s, past the 100 s heartbeat
timeout. With the bound (shortened to 5 s there) the launch ended after 11 s,
`mpirun` ending rank 0; with `mpirun`'s abort on a failed process turned off,
rank 0 aborted on the runtime's error 15 s after rank 1 exited, at a
`dist.heartbeat_timeout` of 15 s. `tests/test_run_status.py`
("mpi-peer-error") runs that failure.

`faulthandler.dump_traceback_later(..., exit=True)` is the bound: a native
watchdog thread that needs no interpreter lock (a teardown blocked in native
code may hold it) and stays armed through the `atexit` handlers. It is armed
before `TERMINATED` is written, since that write can block too on a failing
filesystem. `TEARDOWN_GRACE` is about six times a healthy teardown at
production size (some 10 s from an end file to `srun`'s return, at 4096
processes on 32 ARCHER2 nodes). A teardown it cuts short loses nothing: the end
is already recorded. `os._exit` straight after the record (rejected) would skip
the orderly shutdown of an end that every process shares, and a coordination
service that vanishes under its clients aborts them (`PollForError:
UNAVAILABLE`, observed with JAX 0.11.2).

The watchdog dumps every thread's Python stack before it calls `_exit`; the
dump goes to `/dev/null`. On the job's stderr the exit would wait for that
write, and a stalled filesystem under the job log is the case the bound exists
for. Nor would it say where the process sat: the stuck finalize has no Python
frame.

### Why the other processes leave first

Process 0 hosts the distributed runtime's coordination service. When it exits
first, each process still waiting loses the service, and its runtime client
aborts it with a native stack trace ("Check failure stack trace", then the MPI
library's own backtrace of the abort): one dump per process, thousands in one
job log. When another process exits first, the launcher ends process 0, which
prints one warning line. Both observed with JAX 0.11.2 and Open MPI 4.1.6, two
processes on one machine, `mpirun` returning the exit code of the first process
to exit. Hence the order of "A stalled run": process 0 records, the others exit
`STALL_LAG` seconds later, and process 0's native bound fires `STALL_LAG`
seconds after theirs. At the defaults it comes 70 s after their exit, before
the 100 s `dist.heartbeat_timeout` at which process 0's own runtime would abort
it. `tests/test_run_status.py` ("mpi-stall-rank0", "mpi-stall-rank1") runs both
shapes of the stall, one rank blocked in a snapshot write while the other waits
for it.

### Why a thread and a native timer

JAX releases the interpreter lock while the main thread waits on a device
result (JAX 0.11.2 on CPU: a thread ticking every 20 ms ran 238 of the ~244
ticks of a 4.9 s wait), and so do the waits of the collectives and of file I/O.
So a Python thread can record a stall, which a native timer cannot, and only a
native call that keeps the lock stops it: the native bound covers that case.
The bound is `faulthandler.dump_traceback_later(..., exit=True)`, its dump sent
to `/dev/null` for the reasons above. A process has one such timer: the watch
owns it while on, and `RunStatus.__exit__` closes the watch, cancelling its
timer, before it arms the teardown bound. The `FATAL` line goes out through
`os.write`, which no lock held by the stuck main thread can delay. Rejected:
the native timer alone, which records nothing and always exits 1; the thread
alone, which leaves a process holding the lock to the job's time limit; and
`SIGALRM` at its default action, a signal that another library in the process
may use.

### Why the watch starts after the first step

The first step compiles the stepping program: seconds in a test, minutes at
production size, and nothing to do with the run's health. Watching it would put
every timeout above the compile time, and a test's timeout at the mercy of the
machine's load; it is left unwatched, like the setup before it.

### What the watch costs

A host sync moves the deadline under a lock: 0.3-0.5 µs per `StallWatch.synced`
with the watch on and 0.2-0.3 µs off, the means of 500 calls after 20 warm-up
ones, over six interleaved on/off pairs on one AMD Ryzen 7 PRO 7840U. Re-arming
the native timer joins its thread and starts another, 69-95 µs there, a quarter
to a third of the stop poll's gather ("What the poll costs"), so it is re-armed
only once `STALL_LAG / 2` seconds have passed since its last arm: the bound
then fires at most that much early, which keeps every order above. Re-armed at
every sync (rejected), it would cost 7-10 µs per step at the default
`outs.it_error_check`.

## `snapshot`

### Why an I/O layout

The solver layout is the worst possible cut for this file: with `np1 > 1` every
`kx_true`-element row is divided between the `np1` devices, so a device's
pieces are its own `local_kx` block — 512 B at `256 x 193 x 256, np1 = 4`, and
`3 x 193 x 255` of them per device. Measured on BeeGFS, that saved a 288 MiB
state in 90 s (151.7 µs per transfer), against 1.7 s for the same state at
`np1 = 1`; the I/O layout replaces those ~1e5 writes of 512 B with
`n_components * ndev` of tens of MiB.

### Trimming the padding in the reshard

Without the trim, one padded mode in a *middle* axis breaks the contiguity of
the whole component, and $n_z - 1$ being odd forces that on any even `np0`: one
transfer per `A` row, 49 of 0.5 MiB rather than one of 25 MiB at
`256 x 193 x 256` on four devices. A padded $k_x$ falls further, to one
transfer per `(a, k_z)` row: 2205 writes of 48 B against 12 of 8.8 kiB at
`ny = 49, nz = 16, nx = 6` on four devices. The usual power-of-two `nx` avoids
the second case only because `np1` then divides `nx // 2`.

### Not the pre-v5 layout

The store is one fixed np-independent global array in the native order (what
makes resume np-agnostic), and the I/O layout leaves its bytes unchanged,
moving only *which device writes which byte range*. The pre-v5 layouts stored a
sharded axis outermost instead, which cost a transpose of every slab on every
save and load.

### One jitted reshard

Expressed eagerly, a `jax.device_put` per leg, the reshard is redistributed
piece by piece instead of as a collective: 216 MiB took 230 ms on an H100 node
whose fabric moves a 72 MiB shard between devices in 0.32 ms. Inside `jit` the
same two moves take 0.68 ms, 338 times less, which is what leaves a
multi-device snapshot bound by the write.

### Detecting GDS

Most of `_gds_available`'s conditions guard against a failure seen in practice.
`import kvikio` alone left `kvikio.defaults` unresolved on some versions, so
the check raised `AttributeError` and took the "unusable" branch on a cluster
that had kvikIO installed. Without the nvidia-fs driver, kvikIO's compat shim
(POSIX I/O on a thread pool) measured 1.5-6x *slower* than this module's own
host path below 1 MiB spans.

### cuFile alignment

cuFile's direct path prefers 4096-aligned file offsets; the tar's 512-aligned
ones cost a bounce buffer for the head and tail of each transfer: a real
penalty on a 512 B transfer, a rounding error on the I/O layout's tens of MiB.

### Retrying an archive write

Measured on 4096-process CPU runs writing to Lustre, each ended by a
reduced-resolution write that raised `EIO` or `ESHUTDOWN` on some processes,
the errors a client returns once a server has evicted it. In most of the cases
the ~1600 failing processes were reading the `.partial`'s tar index for the
offsets (every process reading it: rejected), and nearly all of them held no
slab: the file's 191 wall-normal planes go to the first 191 of 4096 devices. A
concurrent run on the same filesystem saw one write block for 10 min and
complete. In another case one node's writers failed in `open`, and a line that
the node had appended to a file 24 s earlier read back as zero bytes, a write
that had returned and was dropped without an error; its next append, 36 s after
the failure, landed. Hence the `fsync` before the commit (an `EIO` the retry
can act on, not zeros in a committed archive) and `_IO_RETRY_WAITS`, 15.5 min
in all, past both outages. A retried step rewrites its whole byte range, so it
is idempotent, and the other processes wait in the next collective; a process
that spends every wait raises, and the run ends on that error.

## `snapshot_meta`

### Truncated archives

A short archive is the likely damage in practice: an interrupted copy, a full
disk, a job killed while writing. It is refused when the archive is opened,
before a byte of state is read, since `tarfile` finds the next header by
seeking past each member's data. Only a cut exactly at the end of the last
chunk, which removes nothing but the end-of-archive marker, still parses, and
that file's data is complete. Untranslated, the caller would see
`ReadError: unexpected end of data`, naming neither the file nor the reason;
hence `_snapshot_tar`. The short-transfer guards of `dnsjax.snapshot` are for a
short read or write of an intact file, which POSIX permits on a network
filesystem.

### Spawning git without `vfork`

CPython spawns through `posix_spawn` only for an executable named with its
directory and — in a build without `os.POSIX_SPAWN_CLOSEFROM`, uv's
interpreters among them — with no descriptors to close (git inherits the
caller's inheritable ones for its few milliseconds), hence `shutil.which` and
`close_fds=False` in `git_hash`. CPython's other path is `vfork`, whose child
runs in the caller's memory until it execs: on a solver rank that child runs
any exec wrapper the launcher interposed, and such a wrapper can corrupt the
parent (observed with Spindle 0.13: rank 0 died between the
`Distribution initialized` and `Code version` lines, on ARCHER2 and on one
local process). `posix_spawn` runs no interposed code in the child and, unlike
`fork`, neither copies a large multithreaded process's page tables nor runs the
fork handlers of the MPI and RPC libraries it has loaded.

### Atomic sidecars

A `.bin` stream writer (an extension section's, say) creates its JSON sidecar
on the **main** process while **every** rank tests the same path's existence to
choose between "create" and "validate and append". A plain `open(path, "w")`
makes the path exist before its content does, so a rank whose test lands in
that window reads zero bytes and dies in `json.load`: 138 of 300 attempts with
a concurrent reader. Committing by rename (`write_sidecar_json`) makes the path
appear only once complete, so the other rank sees either no file (and, not
being the main process, does nothing) or the whole of it; the rename is atomic
on any POSIX filesystem because the `.partial` sibling shares the directory. A
run record that a later resume reads back is written the same way.

## `seeding`

### Why an unset seed is drawn, not defaulted

With a hard-coded default, an ensemble of "independent" runs launched without
an explicit seed is not an ensemble: every member draws the same initial
condition and the same sequence of every other random draw. Recording the drawn
seed buys the reproducibility a fixed default would, without pinning every user
to one realization.

### Why the sentinel is `None`, not a pydantic `default_factory`

Several sites compare a live value against a freshly constructed model default
— an extension section's "stray knob" check, and the absent-key fallback of
`parameters.trajectory_defining_changes` — and
`param_surface.render_sample_toml` reads `field_info.default` directly. A
factory would draw a *new* seed at each of those, producing spurious "set
without the enabling ..." errors, spurious trajectory changes on resume, and a
`PydanticUndefined` in `--sample-toml`. A plain `None` default compares equal
to itself everywhere.
