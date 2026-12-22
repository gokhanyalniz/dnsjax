# Faster CPU collectives

Across processes on CPU, JAX exchanges data over TCP (`gloo`) unless it
can route the collectives through MPI instead — which is faster, and
which costs a multi-process run nothing to arrange, being under `mpirun`
by definition. This page is only about that choice. GPU runs are
unaffected: their collectives go through NCCL.

Start at the [README](../README.md) for the solver itself, and at
[`scaling.md`](scaling.md) for how the work is split across devices in
the first place.

## Building the wrapper

JAX embeds [MPItrampoline](https://github.com/eschnett/MPItrampoline) for
this but ships no MPI of its own, so it needs a thin wrapper built
against the machine's MPI:

```bash
git clone https://github.com/eschnett/MPIwrapper.git
cd MPIwrapper
cmake -S . -B build -DMPIEXEC_EXECUTABLE=mpiexec \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX=$HOME/mpiwrapper
cmake --build build
cmake --install build
export MPITRAMPOLINE_LIB=$HOME/mpiwrapper/lib/libmpiwrapper.so
```

A multi-device CPU run picks MPI up by itself once `MPITRAMPOLINE_LIB` is
set, or once `libmpiwrapper.so` sits on `LD_LIBRARY_PATH`, and prints
which backend it ended up with. Without the wrapper it stays on `gloo`
and says so; `JAX_CPU_COLLECTIVES_IMPLEMENTATION` overrides the choice
either way.

## On macOS

Homebrew's Open MPI needs one more option at the first `cmake` call:

```bash
cmake -S . -B build -DMPIEXEC_EXECUTABLE=mpiexec \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX=$HOME/mpiwrapper \
  -DMPI_Fortran_LINK_FLAGS=-Wl,-twolevel_namespace
```

Its `mpifort` links with `-flat_namespace`, under which the wrapper's MPI
calls would resolve to MPItrampoline's own, and MPIwrapper's build
refuses such a library ("does not use a two-level namespace"). The result
is called `libmpiwrapper.so` there too, and both ways of naming it work;
`DYLD_LIBRARY_PATH` is not searched. Observed with JAX 0.11.2, MPIwrapper
2.11.1 and Open MPI 5.0.11 on Apple silicon: runs of two and four
processes work, start-up to shutdown, and so do the tests of the
communicators and of stopping a run.

## On a cluster

Every rank looks for the wrapper on its own filesystem, so export the
variable in the job script rather than relying on a path some nodes may
not mount: a node that cannot see the library falls back to `gloo` while
its peers take MPI, and the run then hangs.

A launch of many thousands of processes may outgrow the distributed
runtime's default timeouts: `--dist.initialization_timeout` (300 s for
every process to connect) and `--dist.heartbeat_timeout` (100 s of
silence before a process counts as failed and the run stops) raise
them, and a longer heartbeat timeout also delays the stop after a
process has failed (the `Distribution` docstring of
[`src/dnsjax/parameters.py`](../src/dnsjax/parameters.py)). Neither
ends a run whose processes are all alive but wait for one another;
`--dist.max_stall_time` does ([Stopping a run](running.md#stopping-a-run)).

## A distribution's Python

Some interpreter builds abort a multi-process run inside `MPI_Init`,
with `free(): invalid pointer` from Open MPI's `opal_setenv`: Ubuntu
24.04's own `python3.12` with its Open MPI 4.1.6 does (the mechanism:
the "A distribution's Python" Design note of
[`src/dnsjax/bootstrap.py`](../src/dnsjax/bootstrap.py)). This shows
which kind an interpreter is:

```bash
readelf -r "$(command -v python3)" | grep environ
```

`R_X86_64_COPY` is the affected kind; the interpreters uv manages read
`environ` through the global offset table instead and are unaffected,
as is every `gloo` run. Three ways round it:

- an interpreter uv manages: `uv python install 3.12`, which uv then
  prefers to the system's;
- `JAX_CPU_COLLECTIVES_IMPLEMENTATION=gloo`;
- Open MPI loaded before the interpreter starts, which leaves one
  environment: `LD_PRELOAD=<path to>/libmpi.so.40`, exported to every
  rank (`mpirun -x LD_PRELOAD ...`).

## Why the ordering matters

All of this works because nothing in a `dnsjax` run touches MPI before
XLA does — XLA calls `MPI_Init` itself, so an earlier initialization
aborts the run. Worth knowing only if you add something that might. The
rank bootstrap, the single-process skip and the collectives
auto-selection live in `configure_jax_runtime`
(`src/dnsjax/bootstrap.py`); the four environment variables that steer
it (`JAX_COORDINATOR_ADDRESS`, `JAX_COORDINATOR_PORT`,
`MPITRAMPOLINE_LIB`, `JAX_CPU_COLLECTIVES_IMPLEMENTATION`) are none of
them dnsjax parameters.
