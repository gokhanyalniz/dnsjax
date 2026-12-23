# Transforms, mesh and launch

## `fft`

### Fusing the zero-pad into the FFT

Transforming over the padded length while reading only the unpadded input does
not help. XLA's FFT is an opaque custom call (cuFFT, ducc) whose operands must
be materialized: `jnp.fft.irfft(a, n=)` performs the identical pad inside its
wrapper (byte-identical compiled HLO), and `jnp.fft.ifft(a, n=)` pads at the
end, the wrong place for a full-complex axis. Nor is a custom pruned-input FFT
kernel worth it: the 3/2 zero pattern survives decimation (each radix-r input
subsequence is again 3/2-padded), so pruning only a first stage saves nothing,
and a full kernel would have to beat cuFFT to reclaim at most about 17 % of the
transform stage's live memory, which chunking already caps.

### Two real fields in one complex transform

Rejected: packing the six inverse fields in pairs, $\hat a + \mathrm{i} \hat b$
over the full $k_x$ range, turns six complex-to-real transforms in x into three
complex ones, exact to round-off. On one thread of an Apple M5 the transforms
themselves take 2.4 ms instead of 4.3 at `64 x 65 x 64`, where XLA's real
transform costs nearly as much per line as a complex one, but forming the
negative half gives most of it back: the step is x0.96-1.00 there, x0.99-1.00
at `128 x 65 x 128` and x0.98-0.99 on the pipe (three alternating pairs each).
Only lines far shorter than a run's gain more (x0.91-0.92 at 10 modes in x).

### Chunking and round-off

Fields are transformed independently, yet the last bits of one may depend on
the batch it is transformed in. XLA's CPU FFT (ducc) takes the lines of a batch
in groups as wide as a vector register, and a line left over goes through
another code path, which rounds differently. Observed with JAX 0.11.2 on an ARM
CPU, where the lines go in pairs: chunked and whole batches agree exactly
wherever every chunk holds an even number of lines, and otherwise differ by at
most 1.4 eps of the largest sum of spectral magnitudes over a wall-parallel
plane (five grids up to $64 \times 65 \times 62$, one on a (2, 2) mesh, 2 to 7
chunks). `tests/test_padding.py` holds the two to 16 eps of that sum.

## `operators`

### Folding the components into y at `np0 = 1`

With `y` replicated, the 2D wrappers fold the component axis into it and run
the transform pipeline once on the flattened batch. This is *not* fewer
collectives: both forms compile to the same operation counts at the same mesh.
What it saves is the per-component `vmap` dispatch: on CPU 12.3 against 14.1 ms
on one device and 8.03 against 8.32 ms on a 1x4 mesh. At `np0 > 1`, where `y`
is sharded, the merged reshape would be ambiguous, so the wrappers `vmap`
there.

## `sharding`

### Warming the MPI communicators

XLA's MPI collectives open one communicator per device group, the first time a
program runs a collective over that group, and refuse unless they are on the
thread that initialized MPI:
`MPI: Communicator requested from a thread that is not the one MPI was initialized from`.
The error is fatal: the failed ranks leave the run while the others wait in the
collective, until the teardown bound of an abnormal end (`dnsjax.run_status`)
lets the launcher end them. The inline dispatch that
`dnsjax.bootstrap._select_cpu_collectives` turns on keeps a program's launch on
the calling thread, not every collective in it: a program whose input is still
being written when it is dispatched runs on the runtime's own thread pool, and
a program's collectives can run off the launching thread anyway. A
factorization with its cross-device maxima inside the same program
(`solvers._factor_checked`) failed on every rank of every launch on a `(2, 2)`
mesh; on ARCHER2 the setup program of the influence matrix failed on 81 of 128
ranks, once in about 30 launches.

A communicator, once open, serves any thread and any kind of collective over
its group, so `_warm_communicators` opens each one first, from this thread. The
group of `jax.experimental.multihost_utils` (`Sharding.any_process`, the
snapshot barrier, the closing memory line) gathers over every device in id
order, and XLA keys a communicator by the group's devices *in order*: where
`device_grid` keeps the ids' order that is the whole mesh's group; where it
reorders them (ranks interleaved across nodes) it is another communicator,
opened too. `tests/test_mpi_communicators.py` runs both failing patterns, on
one host and on an interleaved two-host layout. Its controls ask for one
refusal, not one per rank: over a group nothing opened, a rank may still open
its communicator on the launching thread and then wait there for a peer that
was refused (5 of 8 four-rank launches, JAX 0.11.2 and Open MPI 5.0.11 on
macOS).

### Keeping the communicators alive at exit

The mesh is held in JAX's global state (`jax.set_mesh`) for the life of the
process, which keeps XLA's MPI communicators alive past interpreter teardown.
Without that, a multi-process run on the MPI collectives aborts at exit (exit
1, though the run completed): JAX finalizes MPI from an `atexit` handler, and
each communicator released afterwards calls `MPI_Comm_free`. The launch's exit
code in `tests/test_mpi_communicators.py` guards it.

### The device banner

The startup banner reports the platform and kind of the live devices, not the
requested `params.dist.platform`, so it cannot contradict the hardware; the
requested platform stands beside it, so a mismatch stays visible. It is gated
by rank because `jax.devices()` is the global list.

### Why not `jax.device_put`

Onto a sharding that spans several processes, `jax.device_put` checks a host
value first by gathering every process's copy onto each
(`jax.experimental.multihost_utils.assert_equal`, unconditional in JAX 0.12.1),
then concatenating the local copy as often to compare. Measured on two and four
processes, each one's peak rises by $2.125\ W$ times the array (float64), $W$
being the process count, and each call compiles and runs that gather. On
ARCHER2, at 128 processes a node, the two dense wall-normal derivative matrices
at `ny = 383` (1.12 MiB each) took every rank to 1.46 GiB in setup on 4 nodes,
the peak of every layout there; the same law gives about 340 GiB a node on 8,
over the 222 GiB a job step gets. `Sharding.distribute` cuts each device's
shard from the process's own copy instead.

## `bootstrap`

### No distributed runtime for one process

A lone process has nothing to coordinate. Without the runtime it needs no
coordinator address, so it runs on a laptop or a login node with no MPI and no
launcher; it binds no port, so concurrent single-process ensemble members
cannot collide on one; and it cannot sit out JAX's 300 s initialization timeout
on an address that was never reachable. Nothing needs the runtime: the only
call that would is `snapshot._barrier`, gated on `process_count() > 1`, and a
one-process run with `jax.distributed.initialize` made fatal reproduces the
normal run's `stats.dat` and snapshot byte for byte. `_apply_local_device_ids`
does by hand the one other thing `initialize` would: a launch under
`mpirun -np 1` keeps its devices, and a bare one takes every visible device.

### The coordinator port

The order of `_PORT_VARS` matters. A *scheduler job id* is shared by every
`mpirun` in the job, so seeding on it hands two concurrent launches, such as
the ensemble members of one allocation, the same port, and the second run is
killed by the first one's coordination service (`INTERNAL: wrong service
incarnation`; measured). `PMIX_NAMESPACE` identifies the *launch* and is the
same on every rank by the PMIx contract (measured across four nodes of an Open
MPI 5.0.10 PBS job), so it comes first, and the job ids are the fallback for
launchers that publish none.

The seed is *checksummed* rather than reduced modulo the range, because these
identifiers are not uniformly distributed: an Open MPI 4 namespace is the job
id plus one, and job ids are multiples of $2^{12}$, so `namespace % 2**12` is 1
for every launch (measured across four). JAX's own Open MPI plugin divides by
$2^{12}$ first, which works only because it knows what its seed is; a checksum
works for any format, and `zlib.crc32` is stable across processes where `hash`
(`PYTHONHASHSEED`) is not.

### The coordinator host

The scheduler node lists name the job's first node, where `mpirun` runs and
rank 0 lands under the default by-slot mapping. Confirmed where it could have
failed, on a scattered four-node PBS job: the first entry is rank 0's node even
under `--map-by node`, spelled as the fully qualified name where `hostname`
gives the short one. JAX's own plugin keys on the daemon URI, which PRRTE does
not export under any name (measured on Open MPI 5.0.10): the sources around
`_hnp_host` carry Open MPI 5.

### MPI collectives on CPU

Routing the cross-process collectives through MPI rather than gloo is the
faster choice on a cluster (the `Distribution` docstring): 0.80 s/t against
gloo's 1.14 (4 ranks on a 16-core machine, plane Couette $32^3$, interleaved).
Two conditions come with it. Nothing may touch `MPI_Init` before XLA, which
calls it unconditionally: a process that had already initialized MPI aborts
(Open MPI 4.1.6: `mpi_init: invoked multiple times`). And CPU async dispatch
has to go: XLA's MPI backend requires every communicator request to come from
the thread that called `MPI_Init`, while PjRt's CPU client hands an executable
to its own thread pool as soon as the inputs are not already available. That
starts only once a run has real work in flight, so the failure looks like a
fault of the mesh or the machine rather than a race, and it is fatal
(reproduced at `np0=4 x np1=4` on 16 ranks and removed there by the inline
dispatch, whose cost the figure above includes). Inline dispatch alone does not
keep every collective on that thread, so the mesh also opens its communicators
as it is built (the `dnsjax.sharding` Design notes, "Warming the MPI
communicators"). The choice is made per rank and reported by rank 0 only, so a
node that cannot see the wrapper library picks gloo while its peers pick MPI,
and the run hangs with nothing said (the remedy: the `Distribution` docstring).

### A distribution's Python

Some interpreter builds abort a multi-process run inside `MPI_Init` with
`free(): invalid pointer` from Open MPI's `opal_setenv` (Ubuntu 24.04's
`python3.12` with its Open MPI 4.1.6 does). Such a binary holds its own copy of
the C library's `environ` (a copy relocation: `R_X86_64_COPY` in `readelf -r`
of the interpreter), and MPItrampoline opens the MPI wrapper deep-bound
(`RTLD_DEEPBIND`), so Open MPI reads two environment arrays and frees a string
it does not own. The interpreters uv manages read `environ` through the global
offset table and are unaffected, as is every gloo run. The user-facing check
and the ways round it: `docs/cpu-collectives.md`.
