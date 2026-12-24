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
the floor the knob cannot cut. Interleaving could cut it to ~30, because the 18
advection derivatives are strictly per component, only $\mathrm{adv}(c_i)$
reading the three derivatives of $c_i$. It would transform one component's
triple, accumulate its advection and let the triple die before the next.

It is deferred because it costs throughput even when memory is not tight: the
fused one-pass pointwise stage falls apart into per-group kernels, the outputs
are read and written again once per group, and the transform batches become
permanently small. The schedule is also specific to this right-hand side's
terms, and the freeing relies on XLA's liveness analysis rather than on
construction. The 9-output forward transform stays fused because all outputs
exist before it starts, so chunking it could cut only its own transient.

### One array out of the linear coupling

`_l_bf` passes its nine components through one optimization barrier. Without it
each consumer in the cnab2 coupling loop fuses the terms of the sum anew. The
barrier moves no temporary memory, and the one that `linear_coupling` puts on
the velocity's coupling of every flow covers three of the nine components only.

## `geometries.wall_bounded.cylindrical_viscoelastic`

### Fusing $A_{\mathrm{base}}$ on the tensor slots

`tensor_abase_matvec` applies $\partial_r^2 + (1/r)\partial_r$ as one stored
matrix instead of two, in both sPTT geometries: 6 full-width field products
instead of 12, and one field-sized transient fewer. An sPTT step is dominated
by its ~36-field transform batch, not by wall-normal products, so the gain is
in memory traffic rather than in the step time.

## `flows.wall_bounded.viscoelastic_dean` and `viscoelastic_pipe`

### The laminar defect

At $\epsilon \gt 0$ the closed-form laminar pair neglects the polymer's shear
thinning and is not a steady state. At the default $\epsilon = 10^{-3}$, one
step from it (`nr = 65`, `dt = 1e-3`) drifts by
$\max\lvert\Delta u\rvert / \Delta t = 0.31$ in `viscoelastic-dean` and 5e-4 in
`viscoelastic-pipe`, and $I = D_s - W_p$ fails to close on the pair itself by
15 % and 8 %. At $\epsilon = 0$ the drift is at most 5e-10, the annular grid's
truncation error, and the ledger closes to 3e-13.

Run to its steady state at the defaults, the flow keeps a deviation energy $E'$
of 2.3 % of $E$ (Dean) and 0.7 % (pipe), the floor below which the
laminarization check cannot see.

### The random start

A random start is the laminar velocity plus noise and the laminar conformation.
The defaults keep the conformation positive definite on a coarse grid: no
stretch of the conformation (`init.random_conformation_amplitude`), and in
`viscoelastic-pipe` a velocity noise of 0.01 (`init.random_amplitude`), a tenth
of the other flows'.

**The stretch of the conformation** is
$[\mathbf{c} + (I + \mathbf{n})\ \mathbf{c}\ (I + \mathbf{n})]/2$ for a random
symmetric $\mathbf{n}$ on the lower half of the stored modes, which therefore
hold the product without truncation. No eigenvalue falls below half of the
laminar tensor's smallest at that radius. From an amplitude of 0.1 both flows
stay positive definite to the end of the run ($t = 20$ and 12);
`viscoelastic-dean` loses it by $t = 10$ from 0.3 and by $t = 2.5$ from 1 (32 x
16 x 16, `dt = 0.02`). Rejected:

- the congruence $(I + \mathbf{n})\ \mathbf{c}\ (I + \mathbf{n})$ alone, which
  is singular where $I + \mathbf{n}$ is, somewhere from an amplitude of 0.23 to
  0.54 on;
- $\mathbf{c} + \mathbf{n}$, which leaves a negative eigenvalue wherever the
  noise exceeds the laminar tensor's smallest eigenvalue, itself below 1: at
  amplitude 1 on 10 % of the points of `viscoelastic-dean`;
- clipping those eigenvalues, which repairs the grid points alone: between them
  the tensor stays indefinite.

**Noise in the velocity** alone takes the tensor out of positive definiteness
at the pipe's $Re = 1000$, where the Dean flow at $Re = 1.3$ keeps it to
$t = 20$. In the pipe at the default $\kappa = 5\times10^{-5}$ on 40 x 24 x 16,
the smallest eigenvalue is negative at $t = 0.4$ from a noise of 0.1 and at 1.7
from 0.03, and at least 0.25 from 0.01 to $t = 40$, the end of the run. On 32 x
16 x 16 the start from 0.01 loses it too, at $t = 16.4$.

The loss is truncation error. The equations preserve positive definiteness:
where an eigenvalue reaches zero, stretching leaves it there, diffusion does
not lower it, and the relaxation raises it at the rate $f/Wi \gt 0$. The
gradients sharpen until the diffusion balances the strain $\gamma$, at a length
of about $\sqrt{\kappa/\gamma}$: 0.007 for the default $\kappa$ and
$\gamma = 1$, an estimate well below the default grid's axial spacing of 0.03.
Refinement therefore delays the loss (from one smooth start to $t = 1.44$, 1.92
and 2.4 on 24 x 16 x 16, 40 x 24 x 24 and 64 x 40 x 32), and so does a larger
$\kappa$ (from 1.62 to 2.34 at $10^{-3}$, noise 0.03); a smaller `dt` does not.
At a noise of 0.1 neither prevents it on the grids tried, up to 64 x 32 x 32.
Neither the mean trace `TrC` nor the largest, `TrC_max` in `steps.dat`, shows
the loss: both stay positive.

### The smallest eigenvalue

`c_eig_min` (`outs.conformation_eig_min`, on by default) is the smallest
eigenvalue over the grid on which the nonlinear term is formed. The equations
keep it positive, so a value of zero or below marks an under-resolved run, and
the first one is warned of. It raises the statistics' temporaries from 16 to 36
fields of the stored grid, against 235 in the step.

Setting the negative eigenvalues to zero after each step (rejected) makes the
tensor positive semi-definite, not definite, and on the grid points alone, and
leaves the error against a finer grid unchanged: it hides the under-resolution
that the column is there to show. No linear projection exists: one that keeps
$\mathbf{c}$ keeps $-\mathbf{c}$.
