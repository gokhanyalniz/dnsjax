# Time stepping and discretization

## `timestep`

### Re-deriving the curl in `l_bf_fn`

Under `step.implicit_mean_coupling` (the default), `l_bf_fn(state)` re-derives
the spectral curl (and, in the cylindrical and annular geometries, the $u_\pm$
conversion) that `get_rhs_fn(state)` built for the same state, for its
mean-flow part. This costs nothing: both live in one jit scope on the same
input, and XLA's common-subexpression elimination merges the identical
subgraphs (one curl $D_1$ product in the optimized program of every
wall-bounded geometry, under either `solver.wall_normal_matvec`), so no fused
`get_rhs` + `l_bf` contract is needed. With the mean coupling off, `l_bf_fn`
forms no curl at all: its base-flow coupling is pointwise in $y$.

### The cnab2 fallback

The FFT-free base-flow-coupling corrector of `cnab2` is a Picard iteration
whose contraction rate reaches 1 once `c dt |k . (U - U_grid)|`, the base
flow's advection at the resolved wavenumbers, approaches 1; it then fails to
reach `corrector_tolerance` within `max_corrector_iterations`. In plane Couette
flow (`Re = 330`, a `5 x 2 x 5` box at `32 x 48 x 32`, the corrector to `1e-12`
within 60 iterations) it takes 5 iterations per step at `dt = 0.02` and 45 at
0.1, a base-flow CFL of 0.64, and does not converge from `dt = 0.12`, where
`c dt k_x U` reaches 1.13 at the highest resolved $k_x$.

The step is then redone with the full iterative-CN corrector (`_step_core`,
reusing the RHS already evaluated at $u^n$), deliberately the *unsplit* one:
the split corrector's coupling tail is the same Picard iteration that failed.
`lax.cond` runs that branch, and its extra FFTs, only on the hard steps, so the
one-FFT path is unchanged elsewhere.

The fallback does not lift the coupling corrector's own limit: the iterative-CN
corrector iterates the same advection, and in the runs above it fails from the
same `dt`. Nor does it cover the explicit-`N_nl` advective stability limit that
every explicit-nonlinear scheme shares, which is what bounds `dt` for a
strongly non-normal base flow such as counter-rotating Taylor-Couette: there
the corrector converges cleanly and the remedy is a smaller `dt` or
`iterative-cn` (the `TimeStepping` docstring in `dnsjax.parameters`).

## `rhs`

### Eight transforms per evaluation (rejected)

The rotational form transforms nine real fields per evaluation: three
velocities and three vorticities to the grid, three products back. The
reduction of Basdevant (1983) needs eight. It writes the self-advection as the
divergence of $u_i' u_j'$, takes $v'^2 \delta_{ij}$ off that tensor (its
divergence is a gradient, which the pressure absorbs), and so transforms three
velocities to the grid and five products back.

It is not the same discretization where the wall-normal derivative is a finite
difference. $\mathbf{u}' \times \boldsymbol{\omega}'$ does no work at any grid
point, whatever the derivative; the divergence form conserves energy only
through the product rule, which holds to truncation there. In plane Couette
flow at `ny = 33` the work that the nonlinear term does over a run to $t = 9$
averages +5.4e-3 of the dissipation with the divergence form, a spurious
source, against -3.6e-4 with the rotational one; from `ny = 49` on the two
agree.

A form that is exact on every grid is worth more here than the ninth transform,
and one form for both families keeps them comparable. The five products also
raise the step's temporaries by about 3.3 fields.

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

### Local stencils for a profile's centre

`centre_weights` evaluates a mean velocity profile at the mid-plane of a
channel or on the axis of the pipe from the nearest nodes, on a Chebyshev grid
too, where a spectral rule exists (the interpolant through every node; on the
pipe `_spectral_even_axis_weights`). On exact values of a smooth function the
spectral rule is the more accurate one, but on a computed profile this does not
show: either rule passes on the error that the wall-normal differences leave at
the nodes beside the centre, which is larger than what the interpolation adds
wherever the grid resolves the flow, and there the two agree. The stencil is
preferred for where the grid does not. It reads the nodes around the centre
alone, with weights whose 1-norm is at most about 6 at `fd_order` 8 on every
named grid, whereas on the pipe's rigged grid the spectral weights have the
1-norm $2 N_r - 1$ and are as large next to the wall as next to the axis. A
resume onto another grid interpolates the state spectrally, so the value at the
centre can step there, within the same error.
