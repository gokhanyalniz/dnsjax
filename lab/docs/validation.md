# The lab's validation

What the lab's flows and tools are checked against, and which test in
`lab/tests/` pins each claim — the lab's counterpart of the solver's
[`docs/validation.md`](../../docs/validation.md), whose checks of the
shared stepping core cover the lab's flows too. The lab itself:
[`lab/README.md`](../README.md).

## Non-modal optimal growth against a published value

The solver's optimal-growth module runs on the quasi-Keplerian flow as
on Taylor–Couette, and matches its published value to about **2 %** or
better on the solver's own discretization:

| Flow | Control parameters | Mode | Published $G_{\max}$ | at $t$ | Source |
|---|---|---|---|---|---|
| Quasi-Keplerian | $\eta = 0.71$, $R_\Omega = -1.2$, $Re_1 = 10^4$ | $m = 4$, $k_z = 0$ | $13.04$ | $27 \tau_d$ | Shi et al. 2017, table III case I |

The same run's leading three eigenvalues match the independent
circular-Couette eigenvalue solve of the solver's own Taylor–Couette
checks to $5 \times 10^{-7}$.

```bash
uv run python lab/tests/test_transient_growth.py
```

- L. Shi, B. Hof, M. Rampp and M. Avila, *Hydrodynamic turbulence in
  quasi-Keplerian rotating flows*, Phys. Fluids **29**, 044107 (2017).

## What else the lab's suite pins

| Claim | Pinned by |
|---|---|
| The time step under every scheme a flow takes, its right-hand side, every `stats.dat` column and the CFL numbers solve the stated discrete equations to round-off, in every lab flow; the curved pipe's metric terms agree with the same flow written in Cartesian components | `lab/tests/test_dense_step.py` |
| On the toroidal pipe, where the metric makes the constraint iterative, the discrete divergence tracks the corrector tolerance | `lab/tests/test_curved_pipe.py` |
| The azimuthal grid of `phys.curvature_padding` leaves no aliasing of the curved pipe's metric terms, and its random initial condition meets the toroidal continuity, both to round-off | `lab/tests/test_curved_pipe.py` |
| Curvature produces Dean vortices: the streamwise maximum moves to the outer wall and the flux drops under a fixed pressure gradient | `lab/tests/test_curved_pipe.py` |
| On the annulus, the base-flow coupling adds at most one field to an iterative-CN step's temporaries over those of a total-field flow on the same steppers, and leaves a cnab2 step's at least two and a half fields below them | `lab/tests/test_base_coupling_memory.py` |
| Laminar states step at machine precision, every lab flow with a closed-form laminar state (all but the curved pipe; the sPTT rows at $\epsilon = \kappa = 0$, where that state is exact) | `lab/tests/test_laminar_smoke.py` |
| The whole time step of Dean flow, the curved pipe and the two viscoelastic flows lowers for CUDA with its Triton kernels, under every scheme the flow takes, on one device and on a `(2, 2)` mesh | `lab/tests/test_cuda_lowering.py` |
| The laminar conformation is in equilibrium with the laminar shear at $\epsilon > 0$, and the conformation's norm is the tensor's Frobenius norm | `lab/tests/test_viscoelastic.py` |
| Host-built arrays reach the devices without JAX's cross-process gather, at every forcing kick and in the twin driver | `lab/tests/test_host_placement.py` |
| A zero-energy twin perturbation reproduces the reference bit-for-bit, every stream included | `lab/tests/test_twin_driver.py` |
| Each member of a twin pair is the solver's own run from its first snapshot, bit for bit | `lab/tests/test_twin_driver.py` |
| Every energy, budget term, spectrum and cube of a twin pair, and the difference pressure, equal sums written out from their definitions, to round-off, in both plane flows, tilted and with held bulk velocities | `lab/tests/test_twin_dense.py` |
