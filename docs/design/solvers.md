# Banded and dense solves

## Why a custom kernel

The implicit step is one independent banded system per Fourier mode (size
$N_y$, half-bandwidth $p$), so the parallelism is across modes: each program
walks the sequential sweep along $N_y$ for a tile of modes. JAX cannot express
a per-lane sequential loop (`vmap(scan)` collapses to a single $N_y$-deep
batched scan), so on a GPU the sweep is a kernel of its own
(`dnsjax.banded_triton`). Its two loops read the band one entry at a time (one
value per mode of the tile) and carry the sliding window in registers, so that
a program holds $p$ rows of the solution at a time and never a whole band. The
same arithmetic runs in pure JAX as the CPU path, on the stored layout
(`_banded_solve_mode_inner`), and as the mode-outer reference
(`_banded_solve_batched`).

## The kernel's compiler

The kernel is written in Triton and called through `jax-triton`, which compiles
for NVIDIA and AMD GPUs. Pallas, the kernel language that JAX ships, compiles
for NVIDIA GPUs alone since JAX 0.12.2 removed its Triton backend. Both build
on interfaces that may change with any JAX release, hence the cap on JAX's
version in `pyproject.toml`. Triton has no macOS build, so the tests run the
kernel's source on NumPy (`tests/_triton_on_numpy.py`) and mark the call in a
lowered program; on Linux they compile it too, which needs no GPU.

## Mosaic beside Triton

`solver.gpu_kernel = "mosaic"` runs the same sweep written in Pallas and
compiled by Mosaic, both part of JAX (`dnsjax.banded_mosaic`), on NVIDIA GPUs
from Ampere on. Mosaic distributes a tile over warpgroups of 128 lanes, which
the kernel gives one mode each, so a tile holds a multiple of 128 modes,
`(4, 32)` by default. A lane then carries the real and the imaginary column of
its mode and loads each factor entry once for both, as Triton's kernel does at
that tile. Every row is loaded and stored under one layout, so a lane reads
back only what it wrote, and the four barriers per row that Mosaic inserts by
itself order nothing; they are switched off.

## The kernel's mode tile

Each program covers a tile of $m_z \times m_x$ Fourier modes along
$(k_z, k_x)$ (`solver.tile_kz`, `solver.tile_kx`, powers of two), for the real
and the imaginary column at once. Triton's default, `(2, 32)`, is the H100
tuning. $m_x = 32$ is one warp along the contiguous innermost mode axis, so a
warp's band load coalesces (256 B); a smaller one splits the warp across the
strided $k_z$ axis. $m_z = 2$ gives four warps per program, a lane for each
mode and column, to hide the latency of the dependent sweep.

No tile is best for every case: a typical DNS (~1e3-1e4 modes) does not fill an
H100 whatever the tile. The tuning rule: keep $m_x \ge 32$ and the number of
programs, the tiles of the mode plane, at least a few times the number of the
GPU's streaming multiprocessors; a smaller tile for few modes, a larger one for
a large DNS, each change measured
(`lab/scripts/performance/kernel_ab.py`).

## The partial-tile miscompile

Where the tile does not divide the mode plane, the common case since
`Nkz = nz - 1` is odd, the boundary tile is partial and a kernel has to mask
its loads. With Triton as Pallas called it (up to JAX 0.12.1) that masked path
was observed to miscompile on an H100: results were corrupted across the grid,
full-tile programs included, and differently from run to run, for every kernel
but trivial copies, while the same source was right in Pallas' interpret mode
and compiled without a complaint. Full tiles were always correct, hence the
whole-tile padding (`_tiled_solve`), which leaves the kernels no mask to hold.
The read-back of the first pass through the output array was coherent without
the `debug_barrier` between the passes, which stays as a cheap guard.

## No pipelined loads

Triton can prefetch the loads of a loop over several iterations
(`num_stages`), but only where they feed a matrix product: with Triton 3.9.0
both sweeps compile to the same program for an H100 under one stage and under
three. A loop can ask for the stages itself
(`tl.range(..., num_stages=3)`). That leaves the forward sweep's program as it
is too, the only one that a time step runs, and sends the transposed sweep's
loads through shared memory. Prefetching hides the latency of a program's
loads, which counts only while a card runs too few programs at once to fill
its memory bandwidth.

## No input-output aliasing in the kernel

Writing the solution over the right-hand side would be correct, since the first
pass writes a row only after reading it and reads no other. It is left out: it
saves one allocation and no time (the kernel is bound by memory bandwidth), it
would add a donation constraint across the `.solve` paths and the multi-device
sharding, and XLA probably reuses the dead right-hand side already. Worth
trying if a GPU profile shows a gain in peak memory.

## Differentiating the kernel

JAX sees the kernel as opaque. `lax.custom_linear_solve` is told the operator
as a product with the stored factors, $A x = L(Ux)$, the solve and the solve
with $A^T$; forward mode, reverse mode, their compositions and the derivatives
with respect to the factors all follow from differentiating the product. The
reverse rule alone, written out as a `jax.custom_vjp` (rejected), would refuse
forward mode and second derivatives, and would need the chain rule of the
stored reciprocal by hand. A solve that is not differentiated runs one kernel
call either way.

## Element growth of the no-pivot factors

Up to a factor, every Cartesian operator with Dirichlet walls is
$\alpha I - D_2$ with identity wall rows, $\alpha = k^2 + 1/(c \nu \Delta t)$
for $H_k$ and $\alpha = k^2$ for the wall-normal velocity's $L_k$, so a scan of
$\alpha \ge 0$ covers every mode, step and Reynolds number at once. Scanned
over 33 to 769 points, $\max|U| / \max|A|$ is

- 1 on the CGL grid at `fd_order` 4 to 10, and at most 3 on tanh grids (stretch
  1 to 3) at `fd_order` 4 and 6;
- unbounded on tanh grids at `fd_order` 8 and 10, near one to three values of
  $\alpha$ where a pivot vanishes. The highest is $\alpha = (D_2)_{11}$, the
  diagonal weight of the first interior row's one-sided stencil: negative on a
  CGL grid, positive once the stretched spacing varies slowly over the
  stencil's points.

At the default stretch 1.5 and `fd_order` 8 it is negative up to 129 points,
then $\alpha = 5643$ at 193, 25 431 at 257, 93 965 at 385 and 531 607 at 769.
Growth falls as the inverse distance from that value and exceeds the setup
check's bound (`_NO_PIVOT_GROWTH_TOL`) within 0.3 to 1.6 % of it, so the check
refuses a run whose $k^2$ range covers it: plane Poiseuille at 193 tanh points
does not start for a `6.28 x 3.14` box at `nx = nz = 128`, and does at 129 or
257 points, or at `fd_order` 6. The solve loses as many digits as the growth
has: a backward error of 1e-12 at growth 1e5, 1e-8 at 1e9. The annulus behaves
the same, its curvature terms being small at the wall. The pipe has no such
value on any grid (24 to 256 points): its elimination starts at the axis, where
the parity-folded stencil is centred.

A pressure operator has $D_1$ rows at the walls in place of the identity
(`lowres.pressure`, and $L_k$ under `res.consistent_imm = false`), and its
elimination meets such values at lower orders too: on tanh grids at the default
stretch from 49 points on for `fd_order` 4, from 33 for 6 and from 17 for 8 (17
to 129 points scanned), and on no CGL grid. At 65 points they lie at
$k^2 = 864$, `7300` and `12 500`, so plane Poiseuille in a $4\pi \times 2\pi$
box at `nx = nz = 128` runs at `fd_order` 6 and is refused once
`lowres.pressure` is on.

## Factorizing in the stored layout

`_banded_factor_mode_inner` reads the band's rows in place, so that it needs no
transpose and 5 MB of temporaries at the per-rank block of a `1280 x 383 x 384`
run on `(np0, np1) = (64, 1)` (`7 x 640` modes, `N = 383`, `p = 8`). Rejected,
with the same factors bit for bit: a `vmap` of a one-mode `fori_loop`, whose
result has to be transposed into the stored layout, and a `scan` over a
transposed band, which holds two band-sized temporaries.

## The setup check's programs

The cross-device maxima of the stability check run as separate small programs,
the host reducing the planes. Taken inside `_factor_checked` they are the first
collectives over their device groups and run off the launching thread, where
MPI refuses to open a communicator, and a `(2, 2)` mesh fails at once. The mesh
opens those communicators as it is built (`sharding._warm_communicators`), and
`tests/test_mpi_communicators.py` runs that version. Run eagerly, the check
would be a few hundred separately compiled operations; jitted, it reads the
band in place in both loops, with 45 MB of temporaries at the per-rank block
above against 0.9 GB for a version that transposes the band first.

A group's bands come from a generator, each freed once it is factored, and the
whole factors are freed as the stored ones are made. With every band of the
group in one list and every factor held to the end, the setup of the pipe would
hold 77 arrays of the size of one complex scalar field on the kernel path, as
many as a step; it holds 36 (whole factors at `fd_order` 8;
`memory_budget.py`, the `setup` column).

## The structural zeros of the factors

A finite-difference row reaches the full half-bandwidth $p$ only next to a
wall, where its stencil is one-sided, and elimination without pivoting keeps a
row within the columns that it spans or that an earlier row reached. The last
column of such a band never moves back from one row to the next, so only the
rows right after the one-sided ones gain entries, and the rest keep their own
reach. An interior row of the factors reaches
$\lfloor p/2 \rfloor + 1$ entries below the diagonal and $\lceil p/2 \rceil$
above it: 5 and 4 of 8 at `fd_order` 8, 4 and 4 at order 7, 4 and 3 at order 6,
3 and 2 at order 4. Hence 37 to 43 % of the whole factors are zeros, on CGL and
tanh grids, under both influence-matrix schemes. The wide rows, 3 of `L` and 4
of `U` at order 8 beside the wall rows, are the last that each sweep reaches,
so cutting the band to the interior's reach needs only a second loop over a few
rows (the pipe's `U` has none, its stencils being centred at the axis). The cut
is measured from the factors at setup (`_least_trim`), not derived from
`fd_order`, so that no operator can lose an entry, and the adaptive rebuild
copies it.

With the in-place sweep below, the trimmed factors take the estimate of
`memory_budget.py` for one node of 128 ranks from 107.7 to 80.7 GiB for plane
Poiseuille flow at `1280 x 385 x 384`, and from 68.3 to 51.2 GiB for the pipe
at 1280 axial, 192 radial and 384 azimuthal points.

The kernel path stores the factors whole. Both kernels read trimmed ones too
(`solvers._TRIM_KERNEL_FACTORS`), at the price of four loops for two, and
`lab/scripts/performance/kernel_ab.py` measures both. Compiled for an NVIDIA
H100, trimmed factors take 30 to 37 % off the step's arguments and leave its
temporaries as they are, which says nothing about its speed.

## One set of factors for both spanwise signs

An operator depends on the spanwise wavenumber `k` through $k^2$, so its
factors at `-k` repeat those at `+k`. In the pipe's spin pair the dependence is
$(m \pm 1)^2$, and the factors of one spin at `-m` are those of the other at
`+m`, except at $m = 0$, where one slot of the pair holds the operator of the
mean axial velocity; every family keeps that row for itself. Computed from the
same numbers in the same order, the factors are equal bit for bit, which the
build checks before it shares them (`_find_mirror`).

With the rows `k >= 0` alone stored (`solvers._SHARE_KERNEL_FACTORS`), a kernel
program takes the rows `+k` and `-k` and loads each entry once for both. At
`k = 0`, which has no second sign, its other row is one of padding. Taking row
0 twice instead (rejected) would give two warps the same elements: the second
sweep overwrites what it reads, so one warp could read what the other has
already replaced.

A solve then moves 16.5 numbers per mode and row at `fd_order` 8 where whole
factors for every mode take 25 (17 of the factors, and the complex value read
and written in each of the two sweeps), and 13 with trimmed factors, which
alone take 18. Compiled for an NVIDIA H100 (`384 x 129 x 384`, `iterative-cn`),
shared factors take 40 to 43 % off the step's arguments, with trimming 56 to
60 %, and leave its temporaries as they are. The step's memory falls by 13 to
17 %, with trimming by 18 to 24 %. As with trimming, that says nothing about
the speed, which `lab/scripts/performance/kernel_ab.py` measures.

A program needs both signs on its device. With `np0 > 1` a device holds one
contiguous block of spanwise modes, so it keeps the factors of every mode, as a
CPU run does.

## The CPU sweep works in place

The sweep overwrites the right-hand side row by row and reads the solved rows
where they lie. Rejected:

- a `lax.scan` that carries the last $p$ rows as a window: it copies each of
  them twice per row to shift the window. Unrolling that scan makes the step's
  temporaries a third larger;
- real columns: they need the split and the recombination of the complex field,
  two passes over it per solve.

A stored reciprocal of the diagonal and folding the mode plane into one axis
bring no gain here.

## One stored layout for both backends

The factors are arguments of the jitted step, so their stored layout constrains
layout assignment across all of it. A layout that suits the CPU sweep better,
mode-outer `(Nkz, Nkx, N, p)` or `(N, Nkz, Nkx, p)`, therefore wins in the
isolated solve and loses in the whole step (rejected). Only a measurement of
the whole step can decide a layout.

## The CPU sweep reads the stored layout

Permuting the stored factors to another layout on every solve costs two
factor-sized transposes, which the as-run step holds as temporaries: 7 fields
more on plane Poiseuille flow. (With the singletons baked in as constants XLA
folds the transposes, so such a step does not show them.) The families of a
stacked operator sit after the wall-normal axis for the same reason
(`_family_axis`; the guard: `test_stacked_cpu_solve_copies_no_factor`): with
the families leading, a sweep mapped over them transposes both factor arrays in
full, 17 fields more of temporaries on Taylor-Couette and the pipe at
`64 x 65 x 64` and 68 on the sPTT flows at `48 x 49 x 48`.

## No split-real hoist

Around each solve of the kernel the split into real and imaginary parts and the
recombination are needed: JAX has no zero-copy complex-to-real bitcast, and the
kernel takes no `c128`. Some look redundant *between* two solves
(`Hk_op.solve` recombines, the caller combines linearly, `Lk_op.solve` splits
again), and XLA does not remove them. Carrying the field split-real across that
chain (rejected) saves two passes over one field and brings no gain in the CPU
step, presumably because the representation again constrains the layouts around
it; it has not been measured on a GPU. The states agree to ~1e-15.

## Per-backend storage

A CPU run never reaches the kernel, so the reciprocated diagonal and the tile
pad would only be undone on every solve, and the pad would move larger factor
arrays around a step that takes them as arguments. The two storages agree to
`4e-17`-`2e-15` per step, not exactly, since the reciprocal round-trips the
diagonal through `1/(1/d)`: no test may assert equality between them.

## The compilation barrier

On the kernel path the `shard_map` of `_kernel_storage` separates the no-pivot
factorization from the reciprocal and the pad. Without it the two fuse into one
graph, and XLA's CPU algebraic simplifier reports a circular simplification
loop while building `H_k`, which turns a setup of seconds into one of minutes.
The CPU branch stores neither and does not need the barrier, also in the jitted
`set_dt` rebuild, the one place where the factorization and the storage compile
together.

## The families in the kernel's grid

The components of a stacked solve are the first axis of the kernel's grid, a
program each, and the kernel strides over them wherever the component axis
sits. Mapping a one-component kernel over them with `jax.vmap` (rejected) needs
the result in the caller's layout, and for the y-leading one
(`component_axis=1`) XLA then transposes it after every solve: 31 transposes in
the pipe's optimized H100 step at `128 x 64 x 128` instead of 15, moving 940
MiB instead of 686.
