# Response analysis: from a turbulent run to a linear operator

Given a turbulent dnsjax run, what linear operator best describes how a
chosen Fourier mode responds to being pushed?

This package answers that end to end: record a mode's wall-normal
profile as the flow evolves, build the linear operator about the
measured turbulent mean, find the directions that operator is most
excitable in, excite them, and fit a generator to what comes back. It
also offers **three interchangeable ways** to identify that generator,
which trade experimental cost against how much you have to assume about
the turbulent background — and which share one basis, one fit and one
output convention, so their answers are directly comparable.

## Requirements

SciPy, which `uv sync` installs (a dependency of the lab, and of JAX),
so nothing extra is needed here. These modules **may** use JAX, and
they do where it pays: the dense time sweeps (growth curves,
input-response curves) run on the JAX default device, are GPU-capable,
and need float64. `probes` and the `operator_tools` controllability
export are NumPy and SciPy only: no JAX, no device. SciPy is imported
**lazily**, inside the functions that use it (where the line falls, and
why: the `__init__.py` and `operator_tools.py` docstrings). The three
identification CLIs take `--dist.platform` and select the backend
before any JAX import, exactly as the solver does.

## The pipeline

Steps 1–3 stand alone — turbulent statistics, and optimal growth about
a measured mean. Steps 4–6 build on their outputs (the pipeline in
brief: the `analysis/response/__init__.py` docstring).

### 1. Probe the run

Add a probe stream to an ordinary DNS run: the mean mode, to get the
turbulent mean profile, and whichever mode you intend to study.

```bash
.venv/bin/dnsjax \
  --phys.system plane-couette --phys.re 500 \
  --probes.modes "0,0;3,0" --probes.it_probes 10
```

Stream format, cadence guidance and resume rules:
[`extensions/README.md`](../../extensions/README.md).

### 2. The turbulent mean

`read_probes` loads the stream; `iter_probes` reads it in blocks of
records in time order, for a single pass over a stream too large to
hold, and both take `read_cap` (MB/s) to read at a capped rate
(`dnsjax_lab.analysis.streamio`). `mean_profile` turns the `(0,0)` record
into a total mean profile (the closed-form laminar profile is added
back; plane Couette and plane Poiseuille, as `re_tau`), and
`write_profile_file` writes it in the two-column, top-wall-first form
the transient-growth CLI reads. Cut the initial transient with `t_min`,
and check `re_tau` before going further.

```python
from dnsjax_lab.analysis.response.probes import (
    read_probes,
    mean_profile,
    re_tau,
    write_profile_file,
)

data = read_probes("run/")
print(re_tau(data, t_min=200.0))
y, u_mean = mean_profile(data, t_min=200.0)
write_profile_file("U_mean.txt", y, u_mean)
```

### 3. The linear operator about that mean

The transient-growth CLI linearizes about an arbitrary wall-normal
**total** profile — including one that is not a solution of the
equations, such as this measured mean — and reuses the solver's own
linear step per Fourier mode.

```bash
uv run python -m dnsjax.analysis.transient_growth \
  --phys.system plane-couette --phys.re 500 \
  --tg.profile U_mean.txt --tg.modes "3,0" \
  --tg.save_operator True
```

Beside the usual `U_mean_tg_summary.txt` and `U_mean_tg.npz`,
`--tg.save_operator` writes `U_mean_tg_op.npz`: each mode's reduced
generator $\mathcal{A}$, restricted to the resolved eigenspace in an
orthonormal energy-coordinate basis, together with the bases and the
coordinate contract. That bundle is the input for everything below.

**$G_{\max}$ needs a converged wall-normal resolution** — at an
unconverged `ny`/`nr` the reported optimum is an artefact. The recipe
is in the transient-growth module docstring.

### 4. The injection basis

The leading **controllability modes** of a generator — the leading
eigenvectors of its controllability Gramian under white-in-time forcing
(Farrell & Ioannou 1993, 1996) — are the directions it is most
excitable in: the natural basis for a response experiment, and far
smaller than the full state.

```bash
uv run python -m dnsjax_lab.analysis.response.operator_tools \
  --operator U_mean_tg_op.npz --n-modes 30 --out U_mean_cont.npz
```

This writes `profiles_{i2}_{i3}` — `(m, C, Ny)` full-state profiles at
unit energy norm — and `gram_eigvals_{i2}_{i3}` per mode. Pick
`--n-modes` from the eigenvalue decay. The bundle is consumed directly
by `scripts/snapshot_perturb.py --perturb.modes_npz` and by
`--force.profiles`.

### 5. Ensemble impulse responses

One perturbed run measures a perturbation *plus* the turbulence it
rides on. Averaging over statistically independent parents cancels the
incoherent part and leaves the coherent response; the residual decays
as $1/\sqrt{N}$ in the member count.

```bash
uv run python lab/scripts/ensemble_setup.py harvest \
  --run-dir prod/ --t-min 200 --spacing 5 --n 300 --out manifest.json

uv run python lab/scripts/ensemble_setup.py build \
  --manifest manifest.json --tree members/ --mode 3,0 \
  --tg-npz U_mean_tg.npz --which input --amplitude-energy 1e-6 \
  --horizon 30 --probe-modes "3,0" --it-probes 10
```

`harvest` thins the snapshots past `--t-min` to a minimum `--spacing`
in simulation time (several eddy-turnover times), so the members are
statistically independent. `build` materializes one directory per
member — a perturbed seed snapshot from `scripts/snapshot_perturb.py`,
plus a generated `parameters.toml` — and emits `run_commands.txt` and
`members.json`, and never runs the solver itself (`--dry-run` prints
the tree; every flag and output: the script's docstring).

One constraint on the harvest: members are aggregated on relative time
— each member's stream less its own first sample — while `dnsjax`
gates the probe stream on the **absolute** step counter
(`it % it_probes`). A parent whose `it` is not a multiple of
`--it-probes` therefore records on a grid displaced by
`(-it0 mod it_probes) · dt`, and `aggregate` refuses a set whose
members disagree. Harvest parents at `it` multiples of the probe
cadence — with a fixed `dt` and a snapshot cadence that is itself a
multiple of it, they are. (`dnsjax-twin` has no such constraint: it
counts every cadence from the member's own perturbation step.)

Default `--pairing antithetic` seeds each parent twice, at $+\epsilon$
and $-\epsilon$. Because dnsjax runs are deterministic for a fixed
configuration and device layout, $(u_+ - u_-)/2$ cancels the shared
background **and** every even-order nonlinear contribution, at the same
cost as an unpaired pair; `baseline` and `none` are in the script's
docstring.

Run the members, then aggregate:

```bash
uv run python -m dnsjax_lab.analysis.response.ensemble aggregate \
  --tree members/ --out response_0.npz --operator U_mean_tg_op.npz
```

With `--operator` the aggregate also carries the linear prediction and
the $G(t)$ envelope beside the measured response energy.

### 6. Identification

Repeat step 5 once per basis index, then fit the generator from the
propagator samples $M(\tau) \approx e^{\tau L}$:

```bash
uv run python -m dnsjax_lab.analysis.response.ensemble identify \
  --responses response_0.npz response_1.npz response_2.npz \
  --operator U_mean_tg_op.npz --modes-npz U_mean_cont.npz \
  --horizons "1,2,4" --out identified.npz
```

The output holds the identified `L`, its spectrum and stability, the
per-lag residuals, and the growth curves `G_id` (of `L`) against
`G_ref` (of the reference operator restricted to the same basis).

## Three routes to the same operator

Steps 5–6 are the direct route. Two alternatives replace them on the
same basis, coordinates and output convention.

| Route | What it needs | What it assumes |
|---|---|---|
| `ensemble` | An ensemble per basis index — the most compute | Nothing about the background; the response is measured directly |
| `lim` | Only the step-1 probe stream of the plain, **unforced** run — no extra runs at all | That the turbulent forcing is white in time |
| `ssi` | One run re-run with `[force]` stochastic kicks — one experiment, not an ensemble | Nothing about the background: the kicks are known exactly |

`lim` is linear inverse modelling (Penland 1989; Penland & Sardeshmukh
1995) applied to one Fourier mode's probe stream.

```bash
# Linear inverse modelling: lagged covariances of an unforced stream.
uv run python -m dnsjax_lab.analysis.response.lim \
  --probes run1/ run2/ --mode 3,0 --operator U_mean_tg_op.npz \
  --modes-npz U_mean_cont.npz --n-modes 10 \
  --lags "0.5,1,2" --t-min 200 --out lim.npz

# Stochastic-forcing identification: kick/response cross-covariance.
uv run python -m dnsjax_lab.analysis.response.ssi \
  --runs run1/ run2/ --mode 3,0 --operator U_mean_tg_op.npz \
  --lags "0.5,1,2" --t-min 200 --out ssi.npz
```

`ssi` defaults its channel basis to the profile bundle recorded in each
run's `forcing.json`, so the run carries its own provenance;
`--modes-npz` overrides it. Beyond the common outputs it reports the
causality level and the measured against predicted variance. Setting
up the forced run — the kick timing, the amplitude window, why kicks
rather than a body-force term: the
[`[force]` section](../../extensions/README.md).

## Why the three are comparable

Every operator here lives in the export's **energy-orthonormal**
coordinates, in which the plain matrix 2-norm *is* the energy norm (the
coordinates and their consequences — the optimal growth a plain matrix
norm, norm-preserving Galerkin restriction, the Gramian a Lyapunov
solution: the `operator_tools.py` docstring, "Coordinates"). Because
all three routes fit in those coordinates, on the same basis, and
report the same quantities, their operators can be compared directly —
against each other and against the reference operator restricted to
the same subspace (`G_ref`, from $P^H A P$). On a truncated basis that
restriction is not what a perfect fit returns: unless the basis spans a
subspace invariant under $A$ or its adjoint, the noise-free linear data
are in general no semigroup, and the fitted generator drifts with the
horizon even then.
`G_proj`, the growth of $P^H e^{t A} P$, is the curve a perfect fit
tracks at each horizon in the `ensemble` and `ssi` routes. `lim`
regresses on the coordinates kept, and so tracks it if the basis is
also invariant under the covariance of the unforced run, and in general
not otherwise (the `lim.py` docstring).

One difference remains when the run moves with the flow. The operator
is exported in the laboratory frame (unless the export sets
`phys.u_grid`), while the probes record the frame of the run,
`phys.u_grid`, by default the laminar bulk velocity in plane Poiseuille
flow and in the pipe. A generator identified from such a run is
$A + \mathrm{i} k_0 U_\mathrm{grid} I$, with $k_0$ the mode's wavenumber
along the direction the grid moves in (the bundle's `mode_wn3`): every
frequency is shifted by $k_0 U_\mathrm{grid}$, while growth rates, growth
curves and variances are the same in both frames. Each route saves both,
`eigvals` in the frame of the run and `eigvals_lab` in the laboratory's,
with `u_grid`, and refuses to pool runs of different frames.

The fit needs $|\mathrm{Im}\ \lambda|\ \tau \lt \pi$ at every lag $\tau$,
with $\lambda$ in the frame of the run. Past that it returns a wrong
frequency, and the residuals need not show it: lags that are multiples
of the shortest one can all fit the same wrong frequency. The exported
spectrum, shifted as above, says which lags are short enough.

## Module map

| Module | Role |
|---|---|
| `probes.py` | JAX-free reader for `probes.bin`/`probes.json`, plus `mean_profile`, `re_tau`, `write_profile_file` |
| `operator_tools.py` | Controllability Gramians and modes, growth curves of arbitrary operator matrices, Galerkin restriction, the full-state lift used for injection |
| `ensemble.py` | Member-tree aggregation (`aggregate`) and direct operator identification (`identify`) |
| `lim.py` | Linear inverse modelling from lagged covariances of an unforced probe stream |
| `ssi.py` | Reader for `forcing.bin` and the kick/response cross-covariance fit |

Orchestration lives in `lab/scripts/ensemble_setup.py`; per-function
behaviour, storage layouts and knob guidance live in the module
docstrings. Guards: `lab/tests/response/`.

## References

- B. F. Farrell and P. J. Ioannou, *Stochastic forcing of the linearized
  Navier–Stokes equations*, Phys. Fluids A **5**(11), 2600–2609 (1993).
- B. F. Farrell and P. J. Ioannou, *Generalized stability theory. Part I:
  Autonomous operators*, J. Atmos. Sci. **53**(14), 2025–2040 (1996).
- C. Penland, *Random forcing and forecasting using principal oscillation
  pattern analysis*, Mon. Weather Rev. **117**(10), 2165–2185 (1989).
- C. Penland and P. D. Sardeshmukh, *The optimal growth of tropical sea
  surface temperature anomalies*, J. Climate **8**(8), 1999–2024 (1995).
