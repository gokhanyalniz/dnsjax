# The twin runs

The figures are from CPU runs of plane Couette and plane Poiseuille flow in
double precision, on one device unless an entry says otherwise.

## `dnsjax_lab.twin.driver`

### What the [twin] cadences cost

`it_energy` is the one cost of every step at its default of 1. A sample forms
the difference field and reduces it and the reference: 0.8 to 1.6 % of a twin
step (two solver steps), and 2.7 to 4.5 % under `bins`, where the difference
and its streak part are each read four times and so materialize, two full
complex states more. The redundancy of `E_d` against `E_dU + E_du1 + E_du2`
that this buys is a deliberate check. The default needs no tuning: it is the
sampling rate that a Lyapunov exponent wants.

The two budget streams set the peak memory of the run, not only the cost of
their samples, because the device allocator's pool grows to the largest of all
compiled programs:

- `it_budget`: the transient of the three-bin program, 44 padded physical
  components against the 16 of an iterative-CN step
  (`dnsjax_lab.twin.diagnostics`, "Memory"): 53 GB for plane Poiseuille flow at
  1024 x 257 x 256. Its "Footprint knobs" trade transforms for memory. At
  `it_budget = 1` the budget costs as much as the steps, or nearly twice as
  much under `cnab2` ("Cost of a budget sample"); at 10, a tenth or a sixth of
  the run (10 and 15 %).
- `it_ybudget`: a transient of 33 components, and beside it, for the whole run,
  a second factored banded operator of the size of `flow.Lk_op`
  (`dnsjax_lab.twin.pressure`, "Cost").

Two flags gate what a sample computes, not only what it writes: a half that is
off is never traced.

- `x0_planes`, the $k_x = 0$ plane of both $y$-resolved streams: a slice of a
  field pass that is made anyway, but, at equal numbers of modes in $z$ and
  $x$, 40 % of the sample's collective and a third of every record (25 and 17 %
  at 1024 x 256). Without it the $k_z$ resolution of $E_{\Delta u_1}$ and
  $E_{\Delta u_2}$ is lost.
- `spectra_ref`, the reference half of both spectra: a field pass and a
  collective of about 1 MB on the $(k_z, k_x)$ stream, and about half of the
  $y$-resolved sample. Without it there is no decorrelation ratio.

### The smoothness default

`twin.smoothness` is set for plane Poiseuille flow at $Re = 4200$ in the
$4\pi \times 2 \times 2\pi$ box ($Re_\tau = 178.6$). The criterion is to seed
the turbulent reference *below* the smallest perturbation of the laminar state
that triggers turbulence, the minimal flow unit ($\lambda_z^+ \sim 100$ and
$\lambda_x^+ \sim 250$ to $350$), so that the seed holds no self-sustaining
structure of its own and can grow only through the reference flow. (Chaos makes
every perturbation grow eventually, so "the scales that amplify" picks out no
scale.)

`dnsjax.ic.random_field` derives what $s$ sets: the premultiplied spectra peak
at $\lambda^{\ast} = 4\pi|\ln(1 - s)|h$. Placing that peak at
$\lambda^{\ast+} = 50$, half the minimal unit's span, inverts exactly to
$s = 1 - \exp(-\lambda^{\ast+}/(4\pi Re_\tau))$: 0.022 here, 0.0079 at
$Re_\tau = 500$ (plane Poiseuille). No $s$ can empty the large scales, the
energy per mode peaking at $k = 0$, so "below" means mostly: at
$Re_\tau = 178.6$, on 192 x 160 modes, 59 % of `e0` sits at
$\lambda_z^+ \lt 100$, 18 % above $\lambda^+ = 100$ in both directions, and 5 %
below $\lambda^+ = 20$, where viscosity removes it before the reference flow
can act on it. A minimal flow unit has no room below itself: the minimal box of
Hamilton, Kim & Waleffe (1995; $Re_\tau \approx 34$) keeps 0.4, where this
default would put the peak at $\lambda^+ \sim 10$. A member recorded with
$s = 0.4$ resumes only with `--twin.smoothness 0.4`.

Since the default holds at one $Re_\tau$ only, a fresh start reports the peak
it draws (`_seed_peak_record`): $\lambda^{\ast}$ in units of $h$, and
$\lambda^{\ast+}$ when `twin.re_tau` supplies the reference flow's $Re_\tau$,
both printed and recorded in `twin.json` (`seed_peak_lambda`,
`seed_peak_lambda_plus`). The driver takes that $Re_\tau$ as given rather than
measuring it: the parent snapshot's wall shear is one instant's, not the flow's
time-averaged value. At the default $s$, a $\lambda^{\ast+}$ more than 10 %
from 50 is noted together with the $s$ that places it there; the default's own
rounding moves it by under 1 %.

### No history in a pair's snapshots

A solver snapshot carries the previous step's nonlinear term under `cnab2`; the
pair's do not, and a resumed pair takes its first step with `iterative-cn`. In
plane Couette flow at Re 400 and plane Poiseuille flow at Re 3000 (16 x 16
modes, `dt` 0.01, 25 time units after a random start), throwing the history
away in mid-run changed $E_d$ by at most 1.0e-7 and 3.7e-7 of itself over the
following 7 time units, sampled at every step, at `e0` of 1e-6 and 1e-10 alike.
Halving `dt` changed it by up to 1.4e-5 and 5.0e-5. At `dt` 0.04 plane Couette
flow gives 7e-6 against 4e-4. Both states restart in the same way, so the
change is relative to the difference, not to the states.

## `dnsjax_lab.twin.diagnostics`

### Memory

Measured, not counted: each program's peak transient from XLA's own buffer
assignment (`temp_size_in_bytes` of the compiled program's
`memory_analysis()`), in padded physical components, one real field on the
3/2-rule grid or $18 n_x n_y n_z$ bytes. Plane Poiseuille flow at 64 x 65 x 64
and 96 x 97 x 96 (the two agree to 1 %), at `solver.rhs_transform_chunks` 1 and
3:

| program | 1 | 3 |
|---|---|---|
| `twin_budget` (three-bin) | 44 | 37 |
| `twin_ybudget` | 33 | 26 |
| `difference_pressure` (of `lowres_delta/`) | 18 | 16 |
| time step, `iterative-cn` | 16 | 14 |
| time step, `cnab2` | 18 | 17 |
| `twin_energies`, and under `twin.bins` | 2.6, 7.9 | 2.6, 7.9 |
| $(k_z, k_x)$ spectra, $(y, k)$ spectra, energy cubes | 1.5, 1.3, 1.3 | 1.5, 1.3, 1.3 |

Every program is lowered as the run calls it, with the singletons as arguments.

So either budget, when enabled, is the run's high-water mark. The difference
pressure's transient lies two components above an `iterative-cn` step's and
level with a `cnab2` one's; it also returns the difference field and its
pressure, 1.8 components that the donating steps do not allocate. A count of
live fields misses about half: every batched transform carries some two padded
fields of transient per field in flight on top of its output (a 3-field
`spec_to_phys` alone peaks at 6, a 9-field one at 18), plus the spectral
operands around it. The two optimization barriers (`_convective_sources`,
`_twin_budget_jit`) are worth 47 → 37 and 61 → 43 components, for the same
numbers to rounding and no measurable CPU time (measured with dense wall-normal
products and a banded solve that copied its factors, which held the y-budget
about four components above the table). A GPU schedule is its own, and may put
the other programs further above the step: size a job against the driver's
closing `Peak device memory` line (`Peak host memory` on CPU, which also counts
the process's own runtime), not this table.

### Cost of a budget sample

In units of a twin step (two solver steps, one correction each), one thread,
plane Couette flow at 48 x 49 x 48 and 64 x 65 x 64, interleaved with the
steps:

| sample | `iterative-cn` | `cnab2` |
|---|---|---|
| `twin_budget` | 1.10, 1.07 | 1.80, 1.83 |
| `twin_ybudget` | 0.52, 0.50 | 0.84, 0.85 |
| `difference_pressure` | 0.43, 0.42 | 0.71, 0.71 |
| the spectra, each | under 0.01 | under 0.01 |

### Why 69 transforms

69 is the fewest that the convective form takes, and the grouping is the right
way round. The nine rows use 3 distinct $\mathbf{b}$, 4 distinct $\mathbf{c}$
and **8** distinct $(\mathbf{b},\mathbf{c})$ pairs: 8, not 9, because
`(du2, ru2)` serves two production rows that differ only in $\mathbf{a}$, and
one $\mathbf{q}$ covers both. So $3\times3 = 9$ advector, $4\times9 = 36$
gradient and $8\times3 = 24$ back-transforms, each of which some row needs.
Caching the *advectors* and re-deriving the gradients is what makes it minimal:
there are fewer distinct $\mathbf{b}$ than $\mathbf{c}$, so the other grouping
would hold 36 gradient fields to save nothing.

The divergence form,
$(\mathbf{b}\cdot\nabla)\mathbf{c} = \nabla\cdot(\mathbf{b}\mathbf{c})$ (both
fields are solenoidal), takes 63: 12 for the four velocities and 51 for the
distinct components of the products, since $\mathbf{b}\mathbf{c}$ and
$\mathbf{c}\mathbf{b}$ share theirs and `(du2, du2)` is symmetric. It is not
used: the saving is 9 % of a cadenced sample, and its wall-normal derivative
acts on the products, so every term would move by the truncation error of $D_1$
(0.5 % of the largest at 33 points).

### Footprint knobs

The three-bin pass holds some 21 padded physical fields at once, the 9 cached
advectors, the 9 gradients of the current $\mathbf{c}$ and $\mathbf{q}$: one
gradient set at a time, which an optimization barrier per $\mathbf{c}$ enforces
(without it XLA formed the four sets together). That is a count of live fields;
the program's measured peak is about twice it ("Memory"). Two knobs trade
against footprint if it ever binds, and they act on **different** transients.
Neither is applied by default: both cost throughput, and the budget is a
cadenced diagnostic.

- `solver.rhs_transform_chunks` bounds the *transform-stage* transient inside
  one `chunked_transform` call (the padded intermediates of a 9-field batch),
  for the same 69 single-field transforms in more, smaller dispatches. It
  leaves the 21 live fields alone, and takes the peak from 44 to 37.
- Moving the advector transform *inside* the pair loop is what cuts those: the
  9 cached $\mathbf{b}$ fields become 3 live ones, 21 → 15 live fields, for 84
  transforms instead of 69 (+22 %), since each of the 8 pairs then transforms
  its own advector again. A count off the shapes; not measured.

### The y-budget's transient

Its transient, unlike its transform count, is not automatically the smaller of
the two. Held together, the three padded physical sets $\mathbf{b}$,
$\nabla\mathbf{c}^{(1)}$ and $\nabla\Delta\mathbf{c}$, with the product being
formed, are 6 + 9 + 9 + 3 = 27 live fields, *more* than the three-bin pass's 21
(counted the same way) despite half the transforms. So `_convective_sources`
forms the two gradient sets one at a time, the reference's consumer $q_p$
between them: 6 + 9 + 3. Statement order does not get that on its own, since
XLA formed both sets together, so an optimization barrier holds it there.

### The rotational budget form (rejected)

Formed rotationally, the difference field's nonlinear term is

```math
\mathbf{u}^{(1)}\times\Delta\boldsymbol{\omega}
+ \Delta\mathbf{u}\times\boldsymbol{\omega}^{(1)}
+ \Delta\mathbf{u}\times\Delta\boldsymbol{\omega} ,
```

which differs from the convective one by $\nabla\phi$,
$\phi = \mathbf{u}^{(1)}\cdot\Delta\mathbf{u} + |\Delta\mathbf{u}|^2/2$:
contracted with $\Delta\hat{\mathbf{u}}^{\ast}$ and reduced by continuity, a
wall-normal flux. The volume totals agree (discretely up to the
integration-by-parts residual of `T_tot`), while the densities move between
production, transfer and `Wp`, which becomes the work of the Bernoulli
pressure. Its transfer terms are
$\Delta\hat{\mathbf{u}}^{\ast}\cdot(\Delta\mathbf{u}\times\mathbf{b})$, so
$\sum_k T(y) = 0$ at every $y$ exactly, on any state and grid, and it costs 21
field transforms against 33, peaking at 29 and 24 padded physical components
against 33 and 26 (measured as in "Memory").

Against that:

- its `P_r` and transfer densities map onto none of the reference paper's
  terms;
- its mean-gradient production density,
  $U^{(1)}_i\partial_y\langle\Delta u_i\Delta v\rangle$, is not
  Galilean-invariant, so the classical
  $-\langle\Delta u_i\Delta v\rangle\partial_y U^{(1)}_i$ has to be stored
  beside it;
- its pressure-work flux residual (`pi_flux` in
  `lab/tests/test_twin_budget.py`) is a couple of decades larger, the Bernoulli
  pressure being the rougher field.

Its nonlinear term is the difference of the two members' solver right-hand
sides only while the solver forms its base-flow coupling in the same rotational
form.

### The dissipation defect, measured

At `fd_order = 8` (its size for a decaying wall-normal spectrum and for content
at half the grid scale: `_base.get_pert_enstrophy`) the operator-form defect of
a difference field stays flat at about 3 % from $N_y = 17$ to $257$, against
$6\times10^{-3}$ falling to $5\times10^{-10}$ for a fixed smooth field.

## `dnsjax_lab.analysis.twin.ensemble`

### Copies of one reference instant

`distinct_instants` takes a reference instant that several members hold from
the member whose parent is the latest. Two members' copies of one absolute
instant were compared across ten plane-Poiseuille members at $Re = 4200$
(`192x215x160`, `dt = 0.01`, 32 CPU devices) whose parents lay 50 time units
($h/U_\mathrm{cl}$) apart along one run. Their spectra differed, relative and
in the 2-norm, by $2\times10^{-12}$ 50 time units after the older copy's
parent, $10^{-8}$ after 100, $3\times10^{-5}$ after 150 and a few per cent from
200 on: growth at 0.16 per unit time (3.8 per $h/u_\tau$ at $Re_\tau = 178.6$),
the ensemble's leading Lyapunov exponent, from $10^{-15}$ extrapolated to that
parent. On a `16x33x16` plane-Poiseuille run (JAX 0.11.2, CPU), a resumed run
and a twin's reference half reproduce the uninterrupted run bit for bit, on one
process and on two. The bits change with the padded $k_z$ mode count, which
`np0` rounds up to a multiple of itself, and not with the process count or the
wall-normal padding. Copies therefore agree bit for bit only where the run and
the members share padded mode counts, hardware and software, and otherwise part
at round-off.

Taking the copy of the first member in the order given (rejected) made an
average over the instants depend on that order: two orders of the ensemble
above gave values of $E^{\mathrm{ref}}_u$ 0.16 % apart. The mean of every copy
of an instant (rejected) mixes in copies already independent of the run, at
four times the pass's cost; counting every sample (rejected) weights the
stretch where most windows overlap the most. The latest parent's copy is at
most one parent spacing old, which there kept it within $10^{-11}$ of the run.
