# Time stepping and discretization

## `timestep`

### Re-deriving the curl in `l_bf_fn`

Under `step.implicit_mean_coupling` (the default), `l_bf_fn(state)` re-derives
the spectral curl (and, in the cylindrical and annular geometries, the $u_\pm$
conversion) that `get_rhs_fn(state)` built for the same state, for its
mean-flow part. This costs nothing: both live in one jit scope on the same
input, and XLA's common-subexpression elimination merges the identical
subgraphs — verified on the optimized HLO under either
`solver.wall_normal_matvec` (Cartesian, pipe and annular: the pair compiles to
one curl $D_1$ GEMM, or one stencil, not two) — so no fused `get_rhs` + `l_bf`
contract is needed. With the mean coupling off, `l_bf_fn` forms no curl at all:
its base-flow coupling is pointwise in $y$.

### The cnab2 fallback

The FFT-free base-flow-coupling corrector of `cnab2` is a Picard iteration
whose contraction rate reaches 1 once `c dt |k . (U - U_grid)|`, the base
flow's advection at the resolved wavenumbers, approaches 1; it then fails to
reach `corrector_tolerance` within `max_corrector_iterations`. Measured on
plane Couette (`Re = 330`, a `5 x 2 x 5` box at `32 x 48 x 32`, a random IC of
amplitude `1e-3`, the corrector to `1e-12` within 60 iterations): 5, 9, 14, 23
and 45 iterations per step at `dt` 0.02, 0.04, 0.06, 0.08 and 0.1 (a base-flow
CFL of 0.64 at 0.1), and no convergence from `dt = 0.12`, where `c dt k_x U`
reaches 1.13 at the highest resolved $k_x$. The step is then redone with the
full iterative-CN corrector (`_step_core`, reusing the RHS already evaluated at
$u^n$), deliberately the *unsplit* one: the split corrector's coupling tail is
the same Picard iteration that failed. `lax.cond` runs that branch, and its
extra FFTs, only on the hard steps, so the one-FFT path is unchanged elsewhere.
It does not lift the coupling corrector's own limit: the iterative-CN corrector
iterates the same advection, and in the runs above it fails from the same `dt`
with the same error. Nor does it cover the explicit-`N_nl` advective stability
limit that every explicit-nonlinear scheme shares, which is what bounds `dt`
for a strongly non-normal base flow such as counter-rotating Taylor-Couette:
there the corrector converges cleanly and the remedy is a smaller `dt` or
`iterative-cn` (the `TimeStepping` docstring in `dnsjax.parameters`).

## `rhs`

### Eight transforms per evaluation (rejected)

The rotational form transforms nine real fields per evaluation: three
velocities and three vorticities to the grid, three products back. The
reduction of Basdevant (1983) needs eight. It writes the self-advection as the
divergence of $u_i' u_j'$, takes $v'^2 \delta_{ij}$ off that tensor (its
divergence is a gradient, which the pressure absorbs), and so transforms three
velocities to the grid and five products back.

It is faster on the CPU. On one thread at `64 x 65 x 64` (padded by 3/2), in
eight interleaved pairs, the step takes the following fraction of the
rotational form's time (median and range):

| case | step | temporaries, in fields |
|---|---|---|
| plane Couette, `iterative-cn` | 0.883 (0.865 to 0.889) | 35.8 to 39.1 |
| plane Couette, `cnab2` | 0.926 (0.907 to 0.938) | 41.8 to 45.1 |
| Kolmogorov, `cnab2` | 0.847 (0.833 to 0.856) | 45.2 to 48.6 |

The five products are what raises the memory; transformed as three and then
two, they leave plane Couette's `iterative-cn` step at 36.7 fields and 0.843
(0.83 to 0.859) of the time. Compilation takes a fifth longer.

It is not the same discretization where the wall-normal derivative is a finite
difference. $\mathbf{u}' \times \boldsymbol{\omega}'$ does no work at any grid
point, whatever the derivative; the divergence form conserves energy only
through the product rule, which holds to truncation there. In plane Couette
one step differs by about 1e-5, against 1.5e-17 in the triply periodic flow,
whose derivatives are exact. The work the nonlinear term does over a run to
$t = 9$, relative to the dissipation, averages -3.6e-4 with the rotational form
and +5.4e-3 with the divergence form at `ny = 33`, a spurious source (the
energy ends 5 % higher); at `ny = 49` (-7.0e-4 and -6.5e-4) and `ny = 65`
(-1.5e-4 and -1.9e-4) the two agree. A form that is exact on every grid is
worth more here than the tenth of a step, and one form for both families keeps
them comparable.

## `fd`

### No global fit in $r$

A global barycentric Lagrange fit in $r$ is spectrally optimal only on a
true CGL grid and blows up on the lopsided half-CGL point set (Lebesgue
constant $10^9$ to $10^{15}$), so it is not used. The safe global formulation
on these grids is the parity-constrained fit in $u = 2 r^2 - 1$ (where the
radial CGL points are Chebyshev-distributed), solved in the Chebyshev basis:
`_spectral_even_axis_weights`, which is also the *interpolation* completion's
axis-node reconstruction. The *quadrature* completion keeps the local rule,
because the fully exact one gives the wall node weight zero at an even $N_r$
(`_cgl_completion_matrices`).
