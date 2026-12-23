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
to hide the latency of the dependent sweep. No tile is best for every case: the
total is `Nkz * Nkx * k` threads, so a typical DNS (~1e3-1e4 modes) does not
fill an H100 whatever the tile. The tuning rule: keep `bm1 >= 32` and the
program count `cdiv(Nkz, bm0) * cdiv(Nkx, bm1)` at least a few times the number
of SMs; a smaller tile for few modes, a larger one for a large DNS, each change
profiled.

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
check's bound (`_NO_PIVOT_GROWTH_TOL`) within 1.6 %, 0.7 %, 0.4 % and 0.3 % of
it. A resolved run has many modes in such a band whenever its $k^2$ range
covers it, and the check then refuses it: plane Poiseuille at 193 tanh points
does not start for a `6.28 x 3.14` box at `nx = nz = 128` (growth 5.6e4), and
does at 129 or 257 points, or at `fd_order` 6. The solve loses as many digits
as the growth has: a backward error of 1e-12 at growth 1e5, 1e-8 at 1e9. The
annulus behaves the same (radius ratios 0.5 and 0.9), its curvature terms being
small at the wall. The pipe has no such value on any grid (24 to 256 points):
its elimination starts at the axis, where the parity-folded stencil is centred.

A pressure operator has $D_1$ rows at the walls in place of the identity
(`lowres.pressure`, and $L_k$ under `res.consistent_imm = false`), and its
elimination meets such values at lower orders too. On tanh grids at the default
stretch the first to appear, in a scan of $k^2$ up to $10^6$ over 17, 33, 49,
65, 97 and 129 points, is at 49 points for `fd_order` 4, at 33 for 6 and at 17
for 8; at 65 points they lie at $k^2 = 864$, `7300` and `12 500`. The CGL grid
has none at any of these sizes. So plane Poiseuille at 65 tanh points in a
$4\pi \times 2\pi$ box at `nx = nz = 128` runs at `fd_order` 6 and is refused
once `lowres.pressure` is on (growth 1.2e3).

## Factorizing in the stored layout

At the per-rank block of a `1280 x 383 x 384` run on `(np0, np1) = (64, 1)`
(`7 x 640` modes, `N = 383`, `p = 8`; one core, jitted, warm):

| factorization | time | extra |
|---|---|---|
| `vmap` of a one-mode `fori_loop` | 0.62 s | 0.42 s of transposes into the stored layout |
| `scan` over a transposed band | 0.20 s | 0.23 s for that transpose; two band-sized temporaries |
| rows read in place (`_banded_factor_mode_inner`) | 0.40 s | 5 MB of temporaries |

The factors agree bit for bit.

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

## No unrolling of the CPU sweep

The sweep's body is small at a CPU rank's mode block, so `unroll` might be
expected to amortize the loop. It loses on both counts (the as-run step at
`10 x 385 x 320`, plane Poiseuille, one pinned core, 10 alternating rounds in
one process): the step's temporaries grow from 23.5 to 31.0 padded fields at
any `unroll` of 2, 4 or 8, and it runs x0.87, x0.83 and x0.75 as fast.

## One stored layout for both backends

Two stored layouts suited to the CPU sweep, tried end to end against the
mode-inner one (plane Couette `64 x 96 x 64`, 29 steady steps, one device,
bit-identical states), while the CPU branch permuted the stored factors to
mode-outer on every solve:

| stored layout | isolated solve | full step |
|---|---|---|
| mode-inner (the shipped one) | 1.00x | 0.44 s |
| mode-outer `(Nkz,Nkx,N,p)` | 0.73x | 0.70 s |
| N-first `(N,Nkz,Nkx,p)` | 0.52x | ~0.9-1.3 s |

The ranking inverts: the better a layout suits the isolated sweep, the slower
the step. The factors are arguments of the jitted step, so their stored layout
constrains layout assignment across all of it, and what the solve wins is lost
elsewhere (compile time grows too, 27 s to 53 s for mode-outer). Only a
measurement of the whole step can decide a layout.

## The CPU sweep reads the stored layout

Scanning the mode-inner factors directly, as the kernel does, removes two
factor-sized transposes per solve, which the as-run step held as temporaries
(with the singletons baked in as constants XLA folds them, so such a step does
not show them). The as-run step compiled both ways in one process, executions
alternating, plane Poiseuille, one device pinned to one core:

| grid | step temporaries | step time, old / new |
|---|---|---|
| `64 x 96 x 64` | 29.7 -> 22.2 fields | 0.325 -> 0.263 s, x1.24 |
| `10 x 385 x 320` | 29.1 -> 22.0 fields | 1.175 -> 0.884 s, x1.33 |

(Medians of 10 pairs; per-pair ratios 1.07-1.32 and 1.19-1.56. Fields are
oversampled physical components; the second grid is one rank's share of a
`1280 x 385 x 320` run on 128 ranks.) The states agree to `2e-15` and `1e-14`:
the two sweeps sum the same terms in another order.

## No split-real hoist

The split into real and imaginary parts and the recombination around each solve
are needed: JAX has no zero-copy complex-to-real bitcast, the f64 Triton kernel
takes no `c128`, and the CPU sweep runs on real columns too. Some look
redundant *between* two solves (`Hk_op.solve` recombines, the caller combines
linearly, `Lk_op.solve` splits again), and XLA does not remove them. Carrying
the field split-real across that chain does not pay: the split is 4.6 % of one
`Lk` solve, and the step with the hoisted chain is 0.25 % *slower* (plane
Couette `64 x 96 x 64`, one core), presumably because the representation again
constrains the layouts around it. The states agree to ~1e-15.

## Per-backend storage

A CPU run never reaches the kernel, so the reciprocated diagonal and the tile
pad would only be undone on every solve. Leaving both out on the CPU is worth
+2.3 % of the step at plane Couette `64 x 96 x 64`, +4.0 % at $128^3$ (an
interleaved A/B in one process, repeated, and an alternation of the two source
trees, 6 pairs, 3.6-4.7 %) and +1.5 % on the pipe at $128^3$, and it saves the
pad's memory. The gain is in the step, not in the solve (-0.3 % for
`Hk_op.solve` alone at $128^3$): what costs is moving larger factor arrays
around a step that takes them as arguments. The two storages agree to
`4e-17`-`2e-15` per step, not exactly, since the reciprocal round-trips the
diagonal through `1/(1/d)`: no test may assert equality between them.

## The compilation barrier

On the kernel path the `shard_map` of `_kernel_storage` separates the no-pivot
factorization from the reciprocal and the pad. Without it the two fuse into one
graph, and XLA's CPU algebraic simplifier reports a circular simplification
loop while building `H_k`, which turns a setup of seconds into one of minutes.
The CPU branch stores neither and does not need the barrier, also in the jitted
`set_dt` rebuild, the one place where the factorization and the storage compile
together: its first call takes 0.95-1.5 s at plane Couette `64 x 96 x 64` and
1.9-2.6 s on the pipe at $128^3$, with or without a barrier (three interleaved
repeats each).

## The one remaining IMM transpose

For the stacked `Hk` solve (`L.ndim == 5`, `component_axis=1`), `out_axes=1`
makes XLA emit one transpose $(C, N, \ldots) \to (N, C, \ldots)$ of the
recombined result (seen in the optimized H100 program). It is the only one that
the y-leading layout leaves: it replaces the three larger transposes of the
`D1`/`D2` products (a corrector step's optimized program holds 177 transposes
instead of 252), and `component_axis=0` would bring those back. Removing it
means folding the three components into the kernel's $(k_z, k_x)$ batch, for
about 2 % of the step: deferred.

## Stacked factors on CPU

The CPU sweep is a `lax.scan` down the wall-normal axis, and mapping a scan
over a batch axis moves that axis of every scanned operand to directly after
the scanned one. Factors stored with their families leading, as the kernel
takes them, are therefore transposed in full by every CPU solve of a stacked
operator. Stored after the wall-normal axis (`_family_axis`), the families sit
where the mapped scan wants them (the guard:
`test_stacked_cpu_solve_copies_no_factor`). The as-run step's temporaries in
spectral fields, families leading against after `N` (CPU buffer assignment, one
device, dense wall-normal products):

| flow, grid | stacked families | step temporaries |
|---|---|---|
| Taylor-Couette `64 x 65 x 64` | `H_k` 2 | 76.9 -> 59.9 |
| pipe `64 x 65 x 64` | `H_k` 2 | 84.9 -> 67.9 |
| sPTT Dean `48 x 49 x 48` | `H_k` 2, `H_c` 6 | 330.6 -> 262.6 |
| sPTT pipe `48 x 49 x 48` | `H_k` 2, `H_c` 6 | 343.8 -> 275.8 |

The pipe's cnab2 step loses the same 17 fields, Taylor-Couette's 20 and the
legacy primitive pass 25.5; plane Couette has no stacked operator and compiles
to the same program. The arithmetic and its order are unchanged, so the states
are bit-identical. Step time, one device on one core, the two layouts' trees
run alternately: x0.86 on Taylor-Couette `64 x 65 x 64` (six pairs, 0.80-0.91),
x0.90 on the pipe at the same grid (eight pairs, 0.87-0.93) and x0.89 on the
sPTT Dean `48 x 49 x 48` (six pairs, 0.81-0.96).
