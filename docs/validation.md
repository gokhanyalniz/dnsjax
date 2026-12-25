# Validation

What `dnsjax` is checked against, and which test pins each claim: the suite
checks every number on this page. Start at the [README](../README.md) for the
solver itself and at [`numerics.md`](numerics.md) for the formulation being
checked.

## Non-modal optimal growth against published values

`dnsjax.analysis.transient_growth` computes the 3D linear optimal energy
growth $G(t)$ about a wall-normal total profile by reusing the solver's
own linear step, one Fourier mode at a time — so every check here tests the
production stepper, not a separate linear code. Each case below is a
single mode, matched on the solver's discretization (finite differences
in $y$): $G_{\max}$ to about **2 %** or better, the time of the optimum to
4 %:

| Flow | Control parameters | Mode | Published $G_{\max}$ | at $t$ | Source |
|---|---|---|---|---|---|
| Plane-Poiseuille | $Re = 1000$ | $(\alpha, \beta) = (0,\ 2.05)$ | $\approx 196$ | $\approx 76$ | Reddy & Henningson 1993, p. 231 |
| Plane-Couette | $Re = 1000$ | $(\alpha, \beta) = (0.035,\ 1.60)$ | $\approx 1185$ | $\approx 117$ | Butler & Farrell 1992 |
| Pipe | $Re = 3000$ | $m = 1$, $\alpha = 0$ | $649$ | $147$ | Schmid & Henningson 1994, p. 217 |
| Taylor–Couette | $\eta = 0.881$, $Re_1 = 591$, $Re_2 = -2588$ | $n = 10$, $k = 1.997$ | $71.58$ | — | Maretzke, Hof & Avila 2014, table 3 |

Two further checks ride along: the centrifugally unstable
Taylor–Couette case ($Re_1 = 100$, $Re_2 = 0$, $\eta = 1/2$) must come
out linearly **unstable** — a positive spectral abscissa, the
Taylor-vortex onset — and, under `--slow`, the extracted generator's
leading eigenvalue for plane-Poiseuille at $Re = 10^4$, $\alpha = 1$ is
matched against the Orszag (1971) value.

Taylor–Couette is also checked against an eigenvalue solve that shares
nothing with the solver: a Chebyshev collocation of the
primitive-variable linearization about circular Couette flow
(`tests/_transient_growth.py`). The leading three eigenvalues of the
unstable case match it to $2 \times 10^{-6}$ and those of Maretzke's
mode to $3 \times 10^{-5}$. With the outer cylinder at rest and
$\eta = 1/2$, the critical Reynolds number of the axisymmetric mode at
$k = 3.163$ matches the independent one to $10^{-7}$, and both round to
the $R_c = 68.19$ of DiPrima, Eagles & Ng (1984), table I.

The plane-Poiseuille mode's spectrum is also checked against closed
forms. At $\alpha = 0$ a parallel profile enters the linear operator
only through lift-up, so its eigenvalues are those of the Squire modes
and the Stokes rolls, whatever the profile. The leading six at the
laminar profile are matched to $2 \times 10^{-6}$: the solver's
convective base-flow coupling keeps that structure on the discrete
operator
([The base-flow coupling's form](design/wall-bounded.md#the-base-flow-couplings-form)).
Under `--slow` the pipe's mode
$\alpha = 0$, $m = 1$ is held to the same profile independence, its
leading six at the laminar profile within $5 \times 10^{-8}$ of those
without a profile.

Reynolds-number and length-scale conventions are chosen so the numbers
are directly comparable without rescaling; where they are not obvious
the reasoning is recorded next to the check. Run them with

```bash
uv run python tests/test_transient_growth.py                 # every case
uv run python tests/test_transient_growth.py --system pipe   # one flow
```

`tests/test_transient_growth.py` is the authoritative record: it carries
the exact tolerances, the full conventions argument for each case, and
the `--legacy-imm` variant that repeats every case on the legacy
primitive formulation.

The published values come from:

- K. M. Butler and B. F. Farrell, *Three-dimensional optimal
  perturbations in viscous shear flow*, Phys. Fluids A **4**, 1637–1650
  (1992).
- S. C. Reddy and D. S. Henningson, *Energy growth in viscous channel
  flows*, J. Fluid Mech. **252**, 209–238 (1993).
- P. J. Schmid and D. S. Henningson, *Optimal energy density growth in
  Hagen–Poiseuille flow*, J. Fluid Mech. **277**, 197–225 (1994).
- S. Maretzke, B. Hof and M. Avila, *Transient growth in linearly stable
  Taylor–Couette flows*, J. Fluid Mech. **742**, 254–290 (2014).
- S. A. Orszag, *Accurate solution of the Orr–Sommerfeld stability
  equation*, J. Fluid Mech. **50**, 689–703 (1971).
- R. C. DiPrima, P. M. Eagles and B. S. Ng, *The effect of radius
  ratio on the stability of Couette flow and Taylor vortex flow*, Phys.
  Fluids **27**, 2403–2411 (1984).

## What else the suite pins

The full list of test scripts and what each covers is in
[`../tests/README.md`](../tests/README.md). The claims made in the README
map to them as follows.

| Claim | Pinned by |
|---|---|
| The time step under both influence-matrix and both time schemes, its right-hand side, every `stats.dat` column, the mean velocity profile, the CFL numbers and the static pressure solve the stated discrete equations to round-off, in every wall-bounded core flow | `tests/test_dense_step.py` |
| A stepped state's discrete divergence is round-off at any resolution | `tests/test_imm_continuity.py` |
| The default formulation is second order in time under both schemes in all three wall-bounded geometries, and beats the primitive one in absolute error *and* decay rate | `tests/test_temporal_order.py` |
| Both schemes stay second order over a sequence of changing time steps (plane Couette; Kolmogorov under `cnab2`) | `tests/test_temporal_order.py` |
| The default off-centred Crank–Nicolson weight stays second order, as accurate as the trapezoidal rule to within 25 % | `tests/test_temporal_order.py` |
| $dE/dt = I - D$ closes to truncation order, pressure-gradient work included | `tests/test_energy_budget.py` |
| `profile.dat` holds the snapshots' mean streamwise velocity to the digits written, with the centre added where the grid lacks it, and is read back across a change of grid | `tests/test_profile.py` |
| Taylor–Couette's wall-torque columns satisfy the steady angular-momentum balance between the two cylinders, in Taylor vortices | `tests/test_torque_balance.py` |
| Laminar states step at machine precision, every wall-bounded flow | `tests/test_laminar_smoke.py` |
| Random initial conditions integrate through the full nonlinear path, every distinct stepping machinery | `tests/test_random_smoke.py` |
| Each GPU kernel of the banded solve, its own source executed on the CPU, agrees with dense solves, per mode and stacked over components, on one device and on `(1, 2)` and `(2, 2)` meshes | `tests/test_banded_kernels.py` |
| Factors shared between `+k` and `-k` solve both as dense solves do, and one entry that differs by a rounding stops the sharing | `tests/test_banded_kernels.py` (`images`) |
| The pure-JAX banded sweep agrees with the dense reference solver, on one device and sharded across a `(2, 2)` mesh | `tests/test_banded_solver.py`, `tests/test_banded_solver_sharded.py` |
| Reverse-mode gradients of a step match a central difference, and the default corrector still refuses | `tests/test_autodiff.py` |
| The banded kernel's forward, reverse and second derivatives match dense ones, for the right-hand side and the factors, and a batch matches its members | `tests/test_banded_kernels.py` |
| Every derivative of whole steps solved by the kernel matches the portable sweep's | `tests/test_autodiff.py` |
| The Triton kernel compiles for the A100, the H100 and AMD's MI200 and MI300 series on a machine without a GPU, spilling nothing | `tests/test_banded_kernels.py` (lowering rows), `lab/scripts/diagnostics/triton_targets.py` |
| The whole time step lowers for CUDA with its Triton or its Mosaic kernels, every core wall-bounded geometry and both schemes, on one device and on a `(2, 2)` mesh | `tests/test_cuda_lowering.py` |
| Banded storage, stencils and parity-reduced matrices match their dense or full-grid forms, per geometry | `tests/test_cartesian.py`, `tests/test_cylindrical.py`, `tests/test_annular.py` |
| Snapshots round-trip, resume across any device count, and carry lineage; a resume continues the uninterrupted run to round-off, under `cnab2` and on the pipe too, where the snapshot holds what the solver carries beside the velocity | `tests/test_snapshot.py`, `tests/test_resume.py` |
| `dnsjax-info` extracts a snapshot's two JSON members alone, and its raw view is the stored metadata byte for byte | `tests/test_snapshot_info.py`, `tests/test_snapshot.py` |
| Host-built arrays reach the devices without JAX's cross-process gather, at setup, in every flow family | `tests/test_host_placement.py` |
| A run spans nodes: each `np1` group stays on one node whatever order the launcher numbers the ranks in, and a two-host run reproduces the one-host statistics and snapshot | `tests/test_device_grid.py` |
| Under the MPI collectives every device group a run uses has its communicator open before a collective can run off the MPI thread, on one host and across two | `tests/test_mpi_communicators.py` |
| The JAX-free analysis API reproduces the solver's own discrete operators | `tests/test_snapshot_export.py` |
| The $(k_x, k_z) = (0, 0)$ perturbation respects its conservation laws | `tests/test_mean_mode.py` |
| The applied mean-mode driving column agrees with the wall-shear inference at converged resolution | `tests/test_driving.py` |
| Quadrature weights and interpolation matrices | `tests/test_integration.py` |
