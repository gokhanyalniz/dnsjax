# dnsjax-lab

The second package in this repository: flows and features in
development alongside the [`dnsjax`](../README.md) solver.

The lab plugs into the solver through the same entry points any
package would use ([`docs/extending.md`](../docs/extending.md)): its
flows through `dnsjax.flows`, their parameter fields through
`dnsjax.parameters`, and its `[probes]` and `[force]` sections through
`dnsjax.extensions`. The solver never imports the lab, and
`tests/test_layering.py` fails on any solver file that names it.

## Install and run

`uv sync` at the repository root installs the lab with the solver, in
one environment (`uv sync --no-group lab` leaves it out). Its flows then
appear in `dnsjax --help` beside the solver's own, and run the same way:

```bash
mkdir -p /tmp/run && cd /tmp/run
/path/to/dnsjax/.venv/bin/dnsjax --phys.system dean --phys.re 1000 \
  --geo.eta 0.5 --stop.max_sim_time 10
```

## Flows

| Flow | Geometry | Laminar base / driving | Defining controls |
|---|---|---|---|
| **Curved pipe** | cylindrical (toroidal) | uniform body force on a pipe bent onto a circle, total field; no closed-form laminar state | `re`, `curvature`, `lz` |
| **Viscoelastic pipe** | cylindrical (sPTT) | pressure-driven, 9-component total field | `el`, `wi`, `beta`, `epsilon`, `kappa`, `lz` |
| **Quasi-Keplerian** | annular | $U_\theta = A_0 r + B_0/r$, Rayleigh-stable co-rotation | `re1`, `r_omega`, `eta`, `lz` |
| **Dean** | annular | azimuthal body force (a pressure-driven *curved* channel), total field | `re`, `eta`, `lz` |
| **Viscoelastic Dean** | annular (sPTT) | azimuthal body force (a pressure-driven *curved* channel), 9-component total field | `el`, `wi`, `beta`, `epsilon`, `kappa`, `delta`, `lz` |

Their equations and conventions:
[`docs/numerics.md`](docs/numerics.md). What they are checked against:
[`docs/validation.md`](docs/validation.md).

## Scripts

Each script's module docstring is its manual. `solver_benchmark.py`,
`node_benchmark.py`, `banded_solve_profile.py` and `gds_probe.py` take
`--cpu-smoke`, which checks the script itself at a tiny size on a CPU.

Performance, in [`scripts/performance/`](scripts/performance/); none
of them changes how a simulation runs:

| Script | What it does |
|---|---|
| `solver_benchmark.py` | the banded backend against the dense reference solver on the flows its `SIZES` and `EXTRA_ENTRIES` tables list: validation and timing |
| `node_benchmark.py` | a layout and strong-scaling sweep of one production problem — CPU ranks under `mpirun` or `srun`, or one process over a node's GPUs — each row's `stats.dat`, when recorded, checked against a reference; JAX-free driver |
| `banded_solve_profile.py` | GPU profile of the banded solve and its share of a step |
| `kernel_ab.py` | the GPU kernels of the banded solve, and variants of one (tile, warps, trimmed or shared factors, barriers, stencil derivatives), against each other on one GPU: solutions, solve and step time, memory; picks the fastest of a sweep; `--on-cpu` checks the solutions on a CPU |
| `gpu_run.py` | the solver with a variant of the GPU kernel, for a set time of stepping, its device memory sampled; `node_benchmark.py` launches it as an arm |
| `gpu_tables.py` | the docs' tables of GPU runs (time, memory, scaling over GPUs) from a CSV with a row per run |
| `memory_budget.py` | per-rank memory of the step as run, or of its measured variant, on any layout, from XLA's buffer assignment, offline; `--gpu` compiles it for an NVIDIA GPU, without one, and reads the device memory; keeps the XLA dump on request |
| `memory_peak.py` | what a compiled program holds at its memory peak, from an XLA dump: the buffers live there, the live memory at each transform batch, and the difference of two dumps, JAX-free |
| `memory_watch.py` | per-node memory sampler for multi-process runs, with a summary of each node's peak and typical use, JAX-free |
| `step_sharing_census.py` | which step-invariant wall-normal GEMMs one iterative-CN step shares between its predictor and correction passes, from the compiled program |
| `scaling_figure.py` | the strong-scaling figure and tables of [`docs/scaling.md`](../docs/scaling.md), from the committed CSV of measured runs (needs the `plots` group) |

Functionality checks, in [`scripts/diagnostics/`](scripts/diagnostics/):

| Script | What it does |
|---|---|
| `grad_probe.py` | which stepping configurations differentiate, in forward and reverse mode, in a batch and twice, each derivative checked against a finite difference; `--cost` measures their time and memory ([`docs/differentiability.md`](../docs/differentiability.md)) |
| `triton_targets.py` | compiles the Triton banded kernel for NVIDIA and AMD cards that are not at hand, on Linux: what each loads, stores and spills |
| `gds_probe.py` | cluster diagnostic for the snapshot's GPUDirect Storage path: whether it engages, and what limits its transfer rate |
| `base_coupling_spectrum.py` | how far a streamwise-independent mode's spectrum moves with the base profile under the solver's convective base-flow coupling and under the rotational and exact-gradient forms built beside it; on Taylor–Couette the eigenvalues whole, for comparison with an independent solve |
| `base_coupling_energy.py` | the energy bookkeeping and the operator norms of the convective and rotational base-flow coupling forms on the solver's wall-normal grid, JAX-free |
| `mean_mode_residual.py` | the bulk residual of the self-advection's mean streamwise term on a plane channel's snapshots, beside the gap between the applied and the wall-shear driving force it accounts for, JAX-free |
| `mean_stress_forms.py` | on wall-normal grids of any size, coarse ones included, runs of plane Poiseuille and Taylor–Couette flow with the mean mode's force formed in the solver's way and in five others, and the accuracy of that force from the direct and from the adjoint wall-normal derivative |
| `snapshot_holes.py` | whether every byte of an archive written while the filesystem was failing reached it: the holes left in the archive's sparse layout, each placed by member, component, rows and writing devices, from metadata alone, with a sparse probe file as the control |

Run `snapshot_holes.py` on the filesystem the run wrote to: a copy made
without preserving holes stores them as zeros and always passes.

## Tests

Standalone scripts in [`tests/`](tests/), laid out like the
solver's, one `uv run pytest` at the repository root running both
suites. The conventions, and the split of a script covering both the
solver's flows and the lab's: [`tests/README.md`](../tests/README.md).

## Limitations

- **The curved pipe's corrector limits the curvature to about 0.36.** It
  reads the curvature terms on its iterate, so each correction multiplies
  the error by 2.2 to 2.5 times the curvature. From `geo.curvature` 0.36 on, a
  run starts with a warning and is likely to stop on
  `step.corrector_tolerance`; from about 0.4 on, more corrections do not
  help
  ([The corrector's contraction](docs/design/curved-pipe.md#the-correctors-contraction)).
- **The viscoelastic laminar states are exact only at
  `phys.epsilon = phys.kappa = 0`.** At the defaults the sPTT
  `start_from_laminar` pair is not a steady state (its velocity neglects
  the shear-thinning of `epsilon`, its conformation the stress diffusion
  of `kappa`), so `E'` keeps a floor and the
  laminarization check cannot fire. Fixing it needs a nonlinear solve for
  the velocity profile; the defect, not small at the defaults, is
  measured in
  [The laminar defect](docs/design/viscoelastic.md#the-laminar-defect).
- **An under-resolved sPTT run loses the conformation's positive
  definiteness.** The equations preserve it; the scheme, which steps the
  tensor's components, preserves it to truncation error only, and a run
  that loses it can stop on the corrector's or the non-finite check.
  `stats.dat` records the smallest eigenvalue (`c_eig_min`) and the run
  warns the first time it is not positive; a finer grid, a larger
  `phys.kappa` or a weaker start delays the loss
  ([The random start](docs/design/viscoelastic.md#the-random-start)).

## References

- N. Phan-Thien and R. I. Tanner, *A new constitutive equation derived from
  network theory*, J. Non-Newtonian Fluid Mech. **2**(4), 353–365 (1977). The
  (simplified) Phan-Thien–Tanner viscoelastic model.

The papers the lab's code reproduces are cited at the implementing
code.
