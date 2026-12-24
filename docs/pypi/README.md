# dnsjax

**A GPU-accelerated pseudo-spectral solver for direct numerical simulation
of the 3D incompressible Navier–Stokes equations, written in
[JAX](https://github.com/jax-ml/jax).**

[![CI](https://github.com/gokhanyalniz/dnsjax/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gokhanyalniz/dnsjax/actions/workflows/ci.yml?query=branch%3Amain)
[![PyPI](https://img.shields.io/pypi/v/dnsjax)](https://pypi.org/project/dnsjax/)
![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue)
![JAX](https://img.shields.io/badge/backend-JAX-orange)
![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23453019.svg)](https://doi.org/10.5281/zenodo.23453019)

Periodic directions are **pseudo-spectral** (Fourier); up to one
wall-bounded direction uses **banded finite differences**, where an
**influence-matrix method** reconciles incompressibility with the wall
boundary conditions. Five flow systems across four geometries share one
stepping core, and further flows plug in without editing it. The same
code works on **CPUs and GPUs**, and distributes across many.

**The released package is the solver core along with the core geometries
and flows.** The [GitHub repository](https://github.com/gokhanyalniz/dnsjax) holds far more,
developed alongside the core: [The lab](https://github.com/gokhanyalniz/dnsjax/blob/main/README.md#the-lab).

<a id="fig-planes"></a>
<p align="center">
  <img src="https://raw.githubusercontent.com/gokhanyalniz/dnsjax/main/docs/figures/channel-planes.webp" width="900"
       alt="Animation of the streamwise velocity fluctuations on three
            wall-parallel planes through turbulent channel flow,
            stacked in a 3D view.">
</p>

<p align="center"><em>
Turbulent channel flow at Re<sub>&tau;</sub> &asymp; 180: streamwise
velocity fluctuations on three wall-parallel planes (near each
wall, and at the centreline), over 10 advective time units.<br>
<a href="https://github.com/gokhanyalniz/dnsjax/blob/main/docs/snapshots.md#fig-streaks">&#128279;&nbsp;See one near-wall
plane by itself.</a>
</em></p>

## Highlights

- **Runs where JAX runs, tested on CPUs and NVIDIA GPUs** — on one or
  many, double or single precision, all from the same code path: a run
  moves to a GPU with one install extra and one flag,
  `--dist.platform cuda` ([On a GPU](https://github.com/gokhanyalniz/dnsjax/blob/main/README.md#on-a-gpu)). Wall-normal solves go
  through a custom Triton banded-LU kernel on NVIDIA and AMD GPUs.
- **Measured from 1 to 64 CPU nodes** — on ARCHER2 (two 64-core AMD
  EPYC 7742 and 256 GB of DDR4-3200 per node), a turbulent channel at
  `1280 × 383 × 384` runs 60 times faster on 64 nodes (8192
  MPI ranks) than on one, at a parallel efficiency of 0.75 to 0.94 on
  every node count from 2 to 64 ([figure](https://github.com/gokhanyalniz/dnsjax/blob/main/README.md#fig-scaling)).
- **Machine-precision discrete incompressibility, by default** — a
  stepped state's divergence sits at round-off *at any resolution*,
  with less operator storage than in the primitive-variable scheme it
  replaces.
- **Five flow systems across four geometries**, all on one stepping
  core; a package of your own adds flows, parameter fields and run-loop
  sections through entry points, without editing the solver
  ([Extending](https://github.com/gokhanyalniz/dnsjax/blob/main/README.md#extending)).
- **Differentiable time steps** — forward mode through any step, and
  `jax.grad`, opt-in: a fixed-count corrector replaces the one construct
  that reverse mode cannot traverse. The banded GPU kernel has
  derivatives of its own, in both modes and twice
  ([`docs/differentiability.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/differentiability.md)).
- **Non-modal optimal growth built on the solver itself** — linear
  transient growth about an arbitrary wall-normal profile, reusing the
  solver's own linear step mode by mode.
- **Post-processing that needs no solver** — snapshots are ordinary tar
  archives wrapping a zarr3 store, the reading API imports nothing
  but NumPy, and `dnsjax-info` prints a snapshot's clock, parameters
  and stats from the shell without reading its state.

## Quick start

```bash
git clone https://github.com/gokhanyalniz/dnsjax.git
cd dnsjax
uv sync
```

The only prerequisite is [`uv`](https://docs.astral.sh/uv/): `uv sync`
fetches the pinned Python (3.14; the floor is 3.12) and every
dependency by itself, JAX in its CPU build; a GPU needs one extra more
([On a GPU](https://github.com/gokhanyalniz/dnsjax/blob/main/README.md#on-a-gpu)). An MPI runtime is needed only to launch
several processes, which every multi-CPU run does — not for a single
process that drives all of one node's GPUs, and not for the
post-processing API. Multi-CPU runs should also let MPI carry their
collectives: [`docs/cpu-collectives.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/cpu-collectives.md).

Output goes to the working directory, so launch from a scratch dir:

```bash
mkdir -p /tmp/run && cd /tmp/run
/path/to/dnsjax/.venv/bin/dnsjax \
  --phys.system pipe --phys.re 2500 --geo.lz 8 \
  --phys.driving constant_bulk_velocity \
  --res.nz 24 --res.nr 32 --res.ntheta 32 \
  --init.localized_rolls True \
  --init.localized_rolls_amplitude 0.3 --init.localized_rolls_width 1.5 \
  --step.dt 0.01 --stop.max_sim_time 200 \
  --outs.it_stats 50
```

Four diameters of pipe at Re = 2500, seeded with a localized roll that
breaks down into turbulence, which in a cell this short is transient
and decays again — a few minutes on one core of a modern CPU. The first
step takes noticeably longer than the rest (JIT compilation);
statistics then stream to `stats.dat`. The same run as a configuration
file is
[`examples/pipe-re2500/parameters.toml`](https://github.com/gokhanyalniz/dnsjax/blob/main/examples/pipe-re2500/parameters.toml).
[`examples/`](https://github.com/gokhanyalniz/dnsjax/tree/main/examples/) has three more — plane-Poiseuille,
plane-Couette and Kolmogorov flow (sinusoidally driven flow in a
triply-periodic box) — each small enough to run easily on one core of a
modern laptop.

`dnsjax --help` lists the global parameters and the flows, `--help pipe`
one flow's full surface (replace `pipe` for other flows), and
`--sample-toml pipe` prints an annotated template. For a walkthrough of
more flags, the four start modes (from a snapshot file, a random
perturbation of the laminar flow, localized rolls, and the laminar flow
itself), and the output streams, see
[`docs/running.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/running.md).

### On a GPU

**One install extra and one flag.** Sync JAX's CUDA build in place of
its CPU one, then add `--dist.platform cuda` to any run; nothing else
changes. The pipe above, from its configuration file:

```bash
cd /path/to/dnsjax && uv sync --extra cuda13
mkdir -p /tmp/run-gpu && cd /tmp/run-gpu
cp /path/to/dnsjax/examples/pipe-re2500/parameters.toml .
/path/to/dnsjax/.venv/bin/dnsjax --dist.platform cuda
```

From PyPI the install is `pip install "dnsjax[cuda13]"` or
`uv add "dnsjax[cuda13]"`. The extras are JAX's own, one per environment, as
[its installation guide](https://docs.jax.dev/en/latest/installation.html)
defines them: `cuda12`, `cuda13`, `cuda12-local`, `cuda13-local` (the `-local`
pair uses the CUDA already installed), `rocm7-local`, `oneapi`, `tpu` and
`cpu`. `--dist.platform` then names the backend: `cuda` for an NVIDIA GPU,
`rocm` for an AMD GPU, `oneapi` for an Intel GPU and `tpu` for a Google Cloud
TPU, with `cpu` the default.

On an NVIDIA GPU take `cuda13`. The kernel of the wall-bounded solves
needs CUDA 13.4 or newer on an H100 or H200, which that extra brings and
`cuda13-local` leaves to the machine; and JAX's changelog announces that
its CUDA 12 build will support only cards older than the A100.

## Flows and geometries

| Flow | Geometry | Laminar base / driving | Defining controls |
|---|---|---|---|
| **Pipe** | cylindrical | `U_z = 1 - r²`, pressure-driven | `re`, axial length `lz` |
| **Taylor–Couette** | annular | `U_θ = A_0 r + B_0/r`, wall rotation | `re1`, `re2`, `eta`, `lz` |
| **Plane-Poiseuille** | Cartesian | `U = 1 - y²`, pressure-driven | `re`, `lx`, `lz`, `tilt_degree` |
| **Plane-Couette** | Cartesian | `U = y`, wall-driven | `re`, `lx`, `lz`, `tilt_degree` |
| **Kolmogorov** | triply-periodic | `U = sin(2π y / L_y)`, sine body force | `re`, `lx`, `lz`, `tilt_degree` |

Each flow exposes only the parameters that apply to it, under the names
natural to its geometry: a pipe takes
`--geo.lz`/`--res.nz`/`--res.nr`/`--res.ntheta` where a plane channel
takes `--geo.lx`/`--res.nx`/`--res.ny`/`--res.nz` (the pipe's `nz` is
axial, the channel's spanwise). The conventions of each flow:
[Conventions](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/numerics.md#conventions).

The repository's lab adds five flows on the same geometries, installed
by the same `uv sync` and run the same way ([The lab](https://github.com/gokhanyalniz/dnsjax/blob/main/README.md#the-lab)).

## Design decisions

- **Influence matrix, not a projection.** One wall condition can only be
  fixed indirectly: the wall pressure in primitive variables,
  `(D_1 v)|_wall = 0` in velocity–vorticity form. Precomputed
  homogeneous responses turn it into a `1×1` or `2×2` solve per
  mode. A fractional-step projection avoids this, at the cost of a
  splitting error in time that no spatial resolution removes.
- **Velocity–vorticity by default, primitive variables as the legacy
  scheme.** The legacy scheme steps velocity and pressure. Its continuity
  argument needs `D_1 D_1 = D_2`, which finite differences do not satisfy,
  so a truncation-level divergence remains, largest at the walls. The
  default advances the wall-normal velocity and vorticity and reconstructs
  the tangential pair: the divergence is at round-off at any resolution,
  and the step is second order in time, which the legacy one does not
  reach. The price is a truncation-level residual in the tangential
  momentum and, in the pipe, one more solve per mode. User-facing arrays
  are velocity components under both.
- **Banded finite differences in the wall-normal direction, not
  Chebyshev.** A Chebyshev basis fixes a Chebyshev–Gauss–Lobatto (CGL)
  grid, whereas finite differences leave the grid free, which helps most
  at large Re. CGL is still the default; stretched tanh grids are built
  in, and any other grid can be read from a file.
- **Wall-normal solves stay on one device.** Every device holds the full
  wall-normal extent in spectral space, so the solves need no
  communication. The price is one data exchange per transform for each
  split axis. Splitting `y` in spectral space as well would remove one of
  them, but put communication into every banded solve, and is practical
  only while each slab is thicker than the stencil's reach.
- **Banded LU without pivoting.** The factors keep the operator's band,
  `O(N_y p)` numbers per mode instead of a dense `O(N_y²)`, and every
  Fourier mode runs the same sweep, which suits a GPU kernel. In place of
  pivoting, setup measures the residual and element growth of every mode
  and refuses an unstable operator.
- **JAX rather than CUDA or Fortran kernels.** One source targets CPU, GPU
  and Google Cloud TPU, and shards across devices without a second
  implementation. Where standard JAX is not enough, as for the banded
  sweep on GPUs, a Triton kernel is called under the same API.
- **Tests as standalone scripts.** Configuration lives in module-level
  singletons captured at import, and JAX's platform and precision are
  process-wide, so each test owns its process and `pytest` collects them
  through a subprocess bridge.

## Parallelization

One time step: the spectral state is inverse-transformed onto the
`3/2`-oversampled grid (which dealiases the quadratic nonlinearity),
the rotational nonlinear term is formed pointwise, and the result is
transformed back and truncated. Two reshards carry the data across the device
grid each way. By default, a semi-implicit predictor is then corrected toward
the Crank–Nicolson fixed point, each iteration solving a few small banded
systems per Fourier mode, each on one device.

<img src="https://raw.githubusercontent.com/gokhanyalniz/dnsjax/main/docs/figures/step-pipeline-light.svg" width="820"
       alt="One time step: the sharded spectral state, the 3/2-dealiased pseudo-spectral nonlinear term, a per-mode banded influence-matrix solve, and the corrector loop back to the state.">

The two sharded axes are **not** equivalent: the `np1` exchange moves `3/2` as
many bytes as the `np0` one, and a second grid axis adds an exchange rather
than subdividing the first. [`docs/scaling.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/scaling.md) has the array
layout per geometry, a symbolic memory model linear in `n_x n_y n_z` that sizes
a configuration before it is launched, and how to pick the device grid
`(n_p0, n_p1)` on one node and across many.

<a id="fig-scaling"></a>
<img src="https://raw.githubusercontent.com/gokhanyalniz/dnsjax/main/docs/figures/archer2-scaling-light.svg" width="820"
       alt="Strong scaling on ARCHER2 from 1 to 64 nodes for the device grids (128, n) and (64, 2n): the speed-up over one node follows the ideal line closely, and the parallel efficiency falls from 1.00 on one node to 0.75 on 16, then rises to 0.92 on 32 and stands at 0.94 on 64.">

<p align="center"><em>
Strong scaling of a turbulent channel at 1280 &times; 383 &times; 384 on
ARCHER2, from 1 to 64 nodes (128 to 8192 MPI ranks, one per core),
against the fastest one-node run; each point is the mean of all its
runs, two to four, its bar their range. A node: two 64-core AMD
EPYC 7742 (Zen&nbsp;2, 2.25&nbsp;GHz nominal, run at 2.0) with 256 GB of
DDR4-3200 over eight channels per socket, Infinity Fabric within a
socket and three xGMI links between the two, and HPE Slingshot between
nodes, as the site documented them on 7 October 2026.
</em></p>

Every run reproduces the same trajectory to round-off. The efficiency's
rise after 16 nodes is a per-rank speed-up, not the network's: one node
shows it too when each of its ranks holds the same share of the problem.
[`docs/scaling.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/scaling.md#strong-scaling-on-archer2) has the
machine, the method, the tables and that breakdown.

## Validation and testing

The optimal-growth module reproduces published values for all four of its
flows to about 2 % or better. The rest of the suite pins the discrete
divergence, the energy budget, second-order temporal convergence, the laminar
fixed points at machine precision, the banded kernel against the pure-JAX
sweep and a dense reference, snapshot round-trips and resume across device
counts, and the analysis API against the solver's own operators.
[`docs/validation.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/validation.md) maps every claim to the test that
backs it.

Each test runs on its own (`uv run python tests/test_cartesian.py`) or under
`uv run pytest`. Several launch real multi-device runs under `mpirun`; none
needs a GPU: the GPU kernel's own source is executed on the CPU, and compiled
for cards that are not at hand. The suite's layout: [`tests/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/tests/README.md).

## What's in the box

| | |
|---|---|
| **A memory–throughput dial** | `solver.rhs_transform_chunks` splits the batched inverse transform `k` ways, cutting its working set `k`-fold and changing results only at round-off |
| **Snapshots and resume** | tar + zarr3, written by every device in parallel; resume across any device count, re-gridding every changed axis — [docs/snapshots.md](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/snapshots.md) |
| **Reduced-resolution snapshots** | on a cadence of their own: Fourier axes truncated, the wall-normal axis interpolated, every field computed at full resolution first, optionally with the static pressure on the plane channels — [docs/running.md](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/running.md#reduced-resolution-snapshots) |
| **Mean velocity profiles** | on a cadence of their own: the mean streamwise velocity at every wall-normal point, and interpolated at the centre of the channel or the pipe — [docs/running.md](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/running.md#the-diagnostic-streams) |
| **External-data import** | pack a field produced elsewhere into a valid snapshot — [docs/snapshots.md](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/snapshots.md#importing-a-field-from-elsewhere) |
| **Initial conditions** | divergence-free random fields and deterministic localized spots, reproducible independent of device count |
| **Adaptive CFL stepping** | re-selects `Δ t` and rebuilds the implicit operators on device with no recompilation |
| **Moving frame** | integrate in a translating frame, implicitly in both time schemes |
| **Crash-consistent diagnostics** | buffered streams flushed before snapshots and on termination; a NaN or inf aborts naming the quantity and writes no snapshot of the broken state |
| **Graceful shutdown** | an ISO 8601 wall-time budget ends the run cleanly, final snapshot included, before a queue kills it |
| **Laminarization auto-stop** | a run ends once the perturbation energy falls below a threshold |

## Documentation

| file | what it covers |
|---|---|
| [`docs/numerics.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/numerics.md) | equations, discretization, wall-normal grids, the influence-matrix method, per-flow conventions |
| [`docs/scaling.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/scaling.md) | array layout, the memory model, choosing the device grid, measured strong scaling |
| [`docs/running.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/running.md) | a worked run, start modes, seeds, the moving frame, every output stream |
| [`docs/configuration.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/configuration.md) | how the parameter layers combine; extension sections; where each field is documented |
| [`docs/snapshots.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/snapshots.md) | the snapshot format, resume and re-gridding, `dnsjax-info`, the JAX-free API, the importer |
| [`docs/validation.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/validation.md) | what is checked against what, and which test pins each claim |
| [`docs/differentiability.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/differentiability.md) | what differentiates through a step, the two opt-in knobs, the banded solve's adjoint |
| [`docs/design/`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/design/README.md) | the measurements and rejected alternatives behind the code's choices |
| [`docs/extending.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/extending.md) | adding a flow system, in this package or from your own |
| [`docs/cpu-collectives.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/cpu-collectives.md) | routing multi-process CPU collectives through MPI |
| [`tests/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/tests/README.md) | how the suite is laid out and how to run it |
| [`scripts/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/scripts/README.md) | the offline tools: figures, a snapshot perturbation, wall-normal resolution |
| [`CONTRIBUTING.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/CONTRIBUTING.md) | setup, lint, tests, adding a flow, commit style |
| [`lab/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/README.md) | the lab: its flows, scripts and tests |
| [`lab/docs/numerics.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/docs/numerics.md) | the lab flows' equations and conventions |
| [`lab/docs/validation.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/docs/validation.md) | what the lab's flows and tools are checked against |

## Extending

A flow system on an existing geometry takes two files, a **`FlowSpec`** and the
flow module it names, in this package or in one of your own that registers its
specs through the `dnsjax.flows` entry point. Nothing else is edited: the
command line, the dispatch and the analysis derive from the registry. A metric
of its own, new parameter fields and new run-loop sections plug in the same
way: [`docs/extending.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/docs/extending.md).

## Limitations

- **Tested on CPUs and NVIDIA GPUs.** The code paths are
  backend-agnostic and the solver accepts `cuda`, `rocm`, `oneapi` and
  `tpu` alike, but only CPU and CUDA are exercised regularly; AMD (ROCm)
  has had minimal testing, and Intel GPUs (oneAPI) and Google Cloud
  TPUs none at all. The banded kernel's own source is executed on the
  CPU, derivatives included, and compiled for the A100, the H100 and
  AMD's MI200 and MI300 series, but **it has not yet been run on a
  GPU**.
- **No banded-LU kernel on Intel GPUs or Google Cloud TPUs.** Triton
  compiles for NVIDIA and AMD cards only. A wall-bounded run on
  `oneapi` or `tpu` therefore takes the portable pure-JAX sweep, which
  `solver.gpu_kernel = "none"` selects anywhere.
- **JAX 0.12 only, from 0.12.2 on.** `jax-triton`, which compiles the
  kernel, builds on private parts of JAX, so that a new minor release of
  JAX may need a new one of it.
- **One wall-bounded direction.** The discretization admits at most one
  non-periodic direction.

## References

The numerics follow these references:

- A. P. Willis, *The Openpipeflow Navier–Stokes solver*, SoftwareX **6**,
  124–127 (2017). Predictor–corrector time stepping and the decoupled
  `u_±` pipe/annular formulation.
- S. A. Orszag, *On the elimination of aliasing in finite-difference
  schemes by filtering high-wavenumber components*, J. Atmos. Sci.
  **28**(6), 1074 (1971). The 3/2 dealiasing rule.
- C. Canuto, M. Y. Hussaini, A. Quarteroni and T. A. Zang, *Spectral
  Methods in Fluid Dynamics*, Springer (1988). Pseudo-spectral methods,
  and the continuity argument behind the influence-matrix method.
- L. Kleiser and U. Schumann, *Treatment of incompressibility and boundary
  conditions in 3-D numerical spectral simulations of plane channel flows*,
  in *Proc. 3rd GAMM Conference on Numerical Methods in Fluid Mechanics*,
  165–173, Vieweg (1980). The influence-matrix method.
- J. Kim, P. Moin and R. Moser, *Turbulence statistics in fully developed
  channel flow at low Reynolds number*, J. Fluid Mech. **177**, 133–166
  (1987). The wall-normal velocity–vorticity formulation, and the split
  of its fourth-order equation into two second-order solves.
- B. Fornberg, *Calculation of weights in finite difference formulas*, SIAM
  Review **40**(3), 685–691 (1998). Finite-difference weights on non-uniform
  grids.
- L. N. Trefethen, *Spectral Methods in MATLAB*, SIAM (2000). Clenshaw–Curtis
  quadrature and spectral differentiation.

## The lab

This repository also holds [`lab/`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/README.md), a second package
of flows and features in development alongside the solver, not shipped
with its release archives outside GitHub. It plugs into the solver
through the same entry points a package of your own would use, and
`uv sync` installs both into one environment. What it adds:

- **Five flows** on the solver's geometries — the curved pipe,
  quasi-Keplerian Taylor–Couette, Dean, and the viscoelastic pipe and
  Dean — [`lab/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/README.md#flows), their equations in
  [`lab/docs/numerics.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/docs/numerics.md) and their checks in
  [`lab/docs/validation.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/docs/validation.md).
- **Scripts**: the performance tools (benchmarks, profiles, memory
  sizing, the scaling figure) and functionality checks
  (differentiability, GPU kernel and storage diagnostics) —
  [`lab/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/README.md#scripts).
- **Tests** of its own, collected by the same `pytest` —
  [`lab/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/README.md#tests).

Its own limitations: [`lab/README.md`](https://github.com/gokhanyalniz/dnsjax/blob/main/lab/README.md#limitations).

## License and citation

Released under the [Apache License 2.0](https://github.com/gokhanyalniz/dnsjax/blob/main/LICENSE), © 2025–2026 Gökhan Yalnız.
If `dnsjax` supports your work, a citation of this repository
(<https://github.com/gokhanyalniz/dnsjax>) is appreciated.

## Use of AI

The first version of this solver — the triply-periodic geometry, the
predictor–corrector stepper, and the Kolmogorov flow — was designed and
written by hand. The extension to the wall-bounded geometries grew out of
that core with extensive use of LLM coding assistants.

None of the mathematics here is new: the predictor–corrector stepping,
the influence-matrix treatment of the wall conditions, the Fornberg
finite-difference weights, the 3/2 dealiasing rule and the rest are long
established. What is mine is the selection and the assembly — which
formulation to use where, and how the pieces have to fit together to
make one solver rather than a collection of methods — together with the
strategy for deciding whether the result is right: a dense reference
solver to check the fast path against, per-geometry operators checked
against independent constructions, and published values to land on.
Every assisted change was planned, reviewed and iterated on against
that.
