# The viscoelastic (sPTT) flows

## `geometries.wall_bounded._viscoelastic_stepping`

### The duplicated $s = 0$ slot

The stacked $H_c$ storage duplicates the shared $s = 0$ operator's factors
(slots 0 and 3 hold the same data), because the uniform stacked `.solve`
contract pairs component `i` of the right-hand side with operator `i`.
Deduplicating would need a nonuniform component-to-operator solve mapping (5
operators against 6 components) in **every** backend, which is why it is
deferred, not for want of a gain: `Hc_op` is the largest array the flow holds,
three times the default velocity `Hk_op` (6 stacked slots against the spin
pair's 2), and 65 % of the flow's persistent bytes, so the duplicate slot is a
sixth of it and 11 % of those bytes (both flows, `64 x 48 x 64`,
`fd_order` 8).

### No interleaved transform and accumulate

Chunking (`solver.rhs_transform_chunks`) caps only the transform transient of
`_get_rhs_core`: all 36 physical fields must still coexist as inputs of the
single pointwise stage, so they plus the 9 outputs (~45 oversampled fields) are
the floor the knob cannot cut. That floor could be cut, because the pointwise
stage has sparse field incidence: the 18 advection derivatives are strictly per
component (only $\mathrm{adv}(c_i)$ reads the three derivatives of $c_i$),
while the velocities, $L_{ij}$ and the tensor
components are shared. Interleaving would hold the shared fields, then per
component transform its derivative triple, accumulate its advection into the
output, and let the triple die before the next component's transform: a held
floor of ~30 fields, less if the $L_{ij}$ contributions are accumulated and
freed first.

It is deferred because it hard-codes chunking's throughput cost even when
memory is not tight: the fused one-pass pointwise stage falls apart into
per-group kernels, the outputs are read and written again once per group, the
transform batches become permanently small, the schedule is specific to this
right-hand side's terms (unlike the flow-agnostic `chunked_transform`), and the
freeing relies on XLA's liveness analysis rather than on construction. The
9-output forward transform stays fused for the related reason that all outputs
exist before it starts, so chunking it could cut only its own minor transient.

### One array out of the linear coupling

`_l_bf` passes its nine components through one optimization barrier. Without
it each consumer in the cnab2 coupling loop fuses the terms of the sum anew.
Step times over the step without it, on one thread of an Arm laptop CPU at 40
points per axis, medians of 40 interleaved pairs: 0.98 on viscoelastic Dean
flow (quartiles 0.97 to 0.99) and 1.00 on the viscoelastic pipe (0.99 to 1.01),
against 1.00 (0.99 to 1.02) for a rebuilt copy of the same step. The
temporaries do not move (243.9 and 254.3 fields), and the states agree to
$10^{-22}$. The barrier that `linear_coupling` puts on the velocity's coupling
of every flow is not enough here: alone it gives 1.01 on viscoelastic Dean
flow.

## `geometries.wall_bounded.cylindrical_viscoelastic`

### Fusing $A_{\mathrm{base}}$ on the tensor slots

`tensor_abase_matvec` applies $\partial_r^2 + (1/r)\partial_r$ as one stored
matrix instead of two, in both sPTT geometries. It buys no measurable wall time
on a CPU: interleaved A/B at $64^3$, both orderings, warm-up discarded, gave
the pipe -1.8 % without corrections and the annulus -0.7 % both without and
with 3-4 corrections per step (chained steps, so that the field develops).
Every one of those sits inside a 5-25 % scatter within each arm (11-25 % on the
annulus); that the annulus's two operating points agree is what makes "no
measurable effect" the right reading rather than "unresolved". An sPTT step is
dominated by its ~36-field transform batch, not by wall-normal products.
Chaining the pipe at $64^3$ gives no usable measurement: its corrector falls
from 10 corrections to none during the run and the step time drops 3.7 times,
so the arms sample different points of a relaxing transient (260 % scatter).

It is kept on grounds that need no stopwatch: 6 full-width field products
instead of 12, one fewer field-sized transient, which is the cost that
dominates at production sizes, and consistency with the velocity's own fused
matrix. Whether it pays on a GPU, where transforms take a smaller share of the
step, is untested and does not follow from the above.

## `flows.wall_bounded.viscoelastic_dean` and `viscoelastic_pipe`

### The laminar defect

At $\epsilon \gt 0$ the closed-form laminar pair neglects the polymer's shear
thinning and is not a steady state. One step from it (`nr = 65`,
`dt = 1e-3`, the other parameters at each flow's defaults), the drift
$\max\lvert\Delta u\rvert / \Delta t$ and the share by which
$I = D_s - W_p$ fails to close on the pair itself:

| flow | $\epsilon$ | drift | ledger |
|---|---|---|---|
| `viscoelastic-dean` | $10^{-3}$ (default) | 0.31 | 15 % |
| `viscoelastic-dean` | 0 | 5e-10 | 3e-13 |
| `viscoelastic-pipe` | $10^{-3}$ (default) | 5e-4 | 8 % |
| `viscoelastic-pipe` | 0 | 3e-13 | 5e-15 |

The annulus's profile is not a polynomial, so its drift at $\epsilon = 0$ is
the grid's truncation error. The drift at $\epsilon = 10^{-3}$ does not depend
on $\kappa$, which moves the conformation alone in the first step. Run to its
steady state at the defaults, the flow keeps a deviation energy $E'$ of 2.3 %
of $E$ (Dean) and 0.7 % (pipe), the floor below which the laminarization check
cannot see.

### The random start

A random start is the laminar velocity plus noise and, by default, the
laminar conformation. Two measurements set the defaults, both on the default
rheology of each flow with `dt = 0.02` unless given.

**The stretch of the conformation** (`init.random_conformation_amplitude`,
default 0) is
$[\mathbf{c} + (I + \mathbf{n})\ \mathbf{c}\ (I + \mathbf{n})]/2$
for a random symmetric $\mathbf{n}$ on the lower half of the stored modes,
which therefore hold the product without truncation. No eigenvalue falls below
half of the laminar tensor's smallest at that radius. In `viscoelastic-dean`
at amplitudes 0.1, 1 and 700 the tensor changes by 3 %, 33 % and a factor of
$7 \cdot 10^4$, and its smallest eigenvalue is 0.46, 0.26 and 0.26. The
congruence alone (rejected) is singular where $I + \mathbf{n}$ is, which
happens somewhere from an amplitude of 0.23 to 0.54 on (six seeds, two grids,
both flows).

At 0.1 both flows stay positive definite to the end of the run ($t = 20$ and
12). On 32 x 16 x 16, `viscoelastic-dean` loses it by $t = 10$ from 0.3 and by
$t = 2.5$ from 1, and is still finite at 20.

Adding the noise instead, $\mathbf{c} + \mathbf{n}$ (rejected), leaves a
negative eigenvalue wherever the noise exceeds the laminar tensor's smallest
eigenvalue, which is below 1. Clipping the negative eigenvalues repairs that
on the grid points alone, and makes the tensor singular wherever it acts (grid
32 x 24 x 24, between the points: a 72 x 72 sampling in $\theta$ and $z$):

| flow | amplitude | points clipped | smallest eigenvalue, added | clipped, between the points |
|---|---|---|---|---|
| `viscoelastic-dean` | 700 | 77 % | -1.5e3 | -48 |
| `viscoelastic-dean` | 10 | 51 % | -21 | -0.67 |
| `viscoelastic-dean` | 1 | 10 % | -1.4 | -0.07 |
| `viscoelastic-pipe` | 100 | 73 % | -4.1e2 | -5.0 |
| `viscoelastic-pipe` | 1 | 18 % | -2.9 | -0.05 |

Unclipped, a run from the added noise at 700 is not finite by $t = 2$ in
`viscoelastic-dean`, at `dt` 0.02 and 0.01 and on 32 x 16 x 16 and 64 x 32 x
32; at 100 it is not finite by $t = 10$. A positive semi-definite start with
the same size of fluctuation stays finite to $t = 20$.

**Noise in the velocity** (`init.random_amplitude`, default 0.01 for
`viscoelastic-pipe`, 0.1 elsewhere). At the pipe's $Re = 1000$ the velocity
noise alone takes the tensor out of positive definiteness, where the Dean flow
at $Re = 1.3$ keeps it to $t = 20$. In the pipe, from the laminar
conformation (`c_eig_min` every 5 steps):

| noise | $\kappa$ | grid | `c_eig_min` |
|---|---|---|---|
| 0.1 | 5e-5 (default) | 40 x 24 x 16 | negative at $t = 0.4$, where the corrector stops the run |
| 0.1 | 5e-5 | 64 x 32 x 32, `dt = 0.01` | negative at 1.05, -2e3 at 4 |
| 0.1 | 5e-4 | 40 x 24 x 16 | negative at 0.4, down to -3e3 by 10 |
| 0.1 | 1e-3 | 40 x 24 x 16 | negative at 0.4, down to -1e3 by 10 |
| 0.03 | 5e-5 | 40 x 24 x 16 | negative at 1.7, not finite by 22.4 |
| 0.01 | 5e-5 | 32 x 16 x 16 | negative at 16.4, down to -0.27 by 30 |
| 0.01 | 5e-5 | 40 x 24 x 16 | at least 0.25 to $t = 40$, the end of the run |
| 0.01 | 5e-5 | 64 x 32 x 32 | at least 0.24 to $t = 10$, the end of the run |

The loss is truncation error. The equations preserve positive definiteness:
where an eigenvalue reaches zero, stretching leaves it there, diffusion does
not lower it, and the relaxation raises it at the rate $f/Wi \gt 0$. From one
smooth start (`init.localized_rolls` of amplitude 0.3 and width 0.8, `dt =
0.006`), the smallest eigenvalue over the pipe:

| grid | $t = 1.2$ | $t = 1.92$ | $t = 2.4$ | first negative (every 0.24) |
|---|---|---|---|---|
| 24 x 16 x 16 | 0.090 | -2.6 | -15 | 1.44 |
| 40 x 24 x 24 | 0.163 | -0.014 | -2.1 | 1.92 |
| 64 x 40 x 32 | 0.163 | 0.101 | -0.056 | 2.4 |

$\mathrm{tr}\ \mathbf{c}$ has the same maximum on the three to 1 %. The
gradients sharpen until the diffusion balances the strain $\gamma$, at a length
of about $\sqrt{\kappa/\gamma}$: 0.007 for the default $\kappa$ and
$\gamma = 1$, an estimate well below the default grid's axial spacing of 0.03.

What delays it, by the first time `c_eig_min` is negative in the pipe (40 x 24
x 16 and `dt = 0.02` unless given, every step recorded,
`step.corrector_tolerance` 1e-4 so that the runs go on):

| noise | as given | $\kappa$ = 1e-3 | smaller `dt` | 48 x 32 x 24 |
|---|---|---|---|---|
| 0.03 | 1.62 | 2.34 | 1.61 (0.01) | 3.42 |
| 0.1 | 0.38 | 0.40 | 0.38 (0.005) | |

The larger $\kappa$ also weakens the loss (at 0.1, -2.1 instead of -16 at
$t = 1$); the time step does not change when it comes. At 0.1 neither a larger
$\kappa$ nor the finer of the two grids prevents the loss; whether a grid as
fine as the default does is not measured. Neither the mean trace `TrC` nor the
largest, `TrC_max` in `steps.dat`, shows the loss: both stay positive.

### The smallest eigenvalue

`c_eig_min` (`outs.conformation_eig_min`, on by default) is the smallest
eigenvalue over the grid on which the nonlinear term is formed. The equations
keep it positive, so a value of zero or below marks an under-resolved run, and
the first one is warned of. A row costs 18 ms against 220 ms for a step (one
core, 48 x 64 x 64, one correction), under 1 % at `outs.it_stats = 10`, and
raises the statistics' temporaries from 16 to 36 fields of the stored grid,
against 235 in the step.

Setting the negative eigenvalues to zero after each step (rejected) makes the
tensor positive semi-definite, not definite, and on the grid points alone. On
24 x 16 x 16, from the smooth start above, the smallest eigenvalue between the
points is -5.3 at $t = 2.4$ instead of -15, and the error against the finest
grid is unchanged (0.404 % for 0.407 %). A run of the pipe from a velocity
noise of 0.1 on 40 x 24 x 16 stays finite to $t = 12$, 11 % of its mean trace
supplied by the clipping. No linear projection exists: one that keeps
$\mathbf{c}$ keeps $-\mathbf{c}$.
