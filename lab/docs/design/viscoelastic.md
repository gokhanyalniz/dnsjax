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

At $\epsilon > 0$ the closed-form laminar pair neglects the polymer's shear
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
