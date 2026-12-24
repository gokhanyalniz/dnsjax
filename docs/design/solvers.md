# Banded and dense solves

## Why a Pallas kernel

The implicit step is one independent banded system per Fourier mode (size
$N_y$, half-bandwidth $p$), so the parallelism is across modes: each Pallas
program walks the sequential sweep along $N_y$ for a tile of modes. JAX cannot
express a per-lane sequential loop (`vmap(scan)` collapses to a single
$N_y$-deep batched scan), so the sweep is a Pallas (Triton) kernel. Its two
`fori_loop` passes read the band one entry at a time by index (`l_ref[i, d]`,
one value per mode of the tile) and carry the sliding window in registers, so
no whole-band block is loaded: Triton supports neither a block load of another
size than a power of two nor value slicing, reversal or a scan over `xs`. The
same arithmetic runs in pure JAX as the CPU path, on the stored layout
(`_banded_solve_mode_inner`), and as the mode-outer reference
(`_banded_solve_batched`).

## The Pallas mode tile

Each program covers `(bm0, bm1)` Fourier modes along `(k_z, k_x)`
(`solver.pallas_block_m0` / `pallas_block_m1`, powers of two for Triton's block
loads), filling `bm0 * bm1 * k` SIMD lanes. The default `(2, 32)` is the H100
tuning. `bm1 = 32` is one warp along the contiguous innermost mode axis
($k_x$), so a warp's band load coalesces (256 B); a smaller one splits the warp
across the strided $k_z$ axis. `bm0 = 2` gives four warps per program (`k = 2`)
to hide the latency of the dependent sweep.

No tile is best for every case: a typical DNS (~1e3-1e4 modes) does not fill an
H100 whatever the tile. The tuning rule: keep `bm1 >= 32` and the program count
`cdiv(Nkz, bm0) * cdiv(Nkx, bm1)` at least a few times the number of SMs; a
smaller tile for few modes, a larger one for a large DNS, each change profiled.

## The partial-tile miscompile

Where the tile does not divide the mode plane, the common case since
`Nkz = nz - 1` is odd, the boundary tile is partial and Triton masks its loads.
On a real GPU that masked path miscompiles: results are corrupted across the
grid, full-tile programs included, and differently from run to run, for every
kernel but trivial copies, while interpret mode and the CUDA lowering both
accept it. Full tiles are always correct at `(2, 32)`, hence the whole-tile
padding (`_pallas_banded_solve`). The same diagnostic, which bisected kernels
over tile shapes, found the forward sweep's `y` read back coherently through
the output ref without the `debug_barrier`, which stays as a cheap guard.

## No input-output aliasing in the kernel

`input_output_aliases={2: 0}` (aliasing `b` to the output) would be correct,
since the forward pass writes `y[i]` only after reading `b[i]` and re-reads no
`b[j]`, and it lowers. It is left out: it saves one allocation and no time (the
kernel is bound by memory bandwidth), it would add a donation constraint across
the vmapped `.solve` paths and the multi-device sharding, and XLA probably
reuses the dead `b` already. Worth trying if a GPU profile shows a gain in peak
memory.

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

## The structural zeros of the factors

Elimination without pivoting fills nothing outside a row's own reach, and a
finite-difference row reaches the full half-bandwidth $p$ only next to a wall,
where its stencil is one-sided. An interior row of the factors reaches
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

The kernel path stores the factors whole: its loop has not been measured on a
trimmed band. `lab/scripts/performance/trimmed_kernel_ab.py` holds a kernel
that reads one, and measures it. Compiled for an NVIDIA H100, that kernel takes
30 to 37 % off the step's arguments and leaves its temporaries as they are,
which says nothing about its speed.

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
f64 Triton kernel takes no `c128`. Some look redundant *between* two solves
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

## The one remaining IMM transpose

For the stacked `Hk` solve (`L.ndim == 5`, `component_axis=1`), `out_axes=1`
makes XLA emit one transpose $(C, N, \ldots) \to (N, C, \ldots)$ of the
recombined result (seen in the optimized H100 program). It is the only one that
the y-leading layout leaves: it replaces the three larger transposes of the
`D1`/`D2` products (a corrector step's optimized program holds 177 transposes
instead of 252), and `component_axis=0` would bring those back. Removing it
means folding the three components into the kernel's $(k_z, k_x)$ batch:
deferred.
