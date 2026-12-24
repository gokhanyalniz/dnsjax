# Wall-bounded geometries

## `geometries.wall_bounded._base`

### The wall-normal stencil

The dense product spends $2 N_y$ operations per point, almost all of them on
structural zeros; the stencil spends two per term of the row's own stencil, so
its gain grows with $N_y$. On one rank's share of a `1280 x 385 x 320` run of
plane Poiseuille flow on 128 ranks (`10 x 385 x 320`) XLA's count for the step
falls from 18.25 to 4.45 GFLOP. The step's temporaries are unchanged, and the
stored parts add about 30 KB per matrix.

The wall rows are split off (`dnsjax.fd.stencil_decomposition`), and one pass
over a complex field keeps each product's band real. Rejected:

- padding the field by the full half-bandwidth and summing $2p + 3$ shifted
  slices: half of those terms multiply the zeros outside an interior row's
  stencil, and the fused pad turns every read into a bounds-checked select;
- the real and the imaginary part apart, which copies each out first;
- a band promoted to complex, which doubles the multiplications.

### One collective for several mean modes

`extract_mean_modes` is bit-identical to extracting the profiles one by one,
with one stack and one collective less per use. Both savings grow with the
corrector count, and the second with the rank count on a slower network.

### The moving frame's convective form

The frame term (`frame_term`) is applied as $+ i k_0 U_{grid} \mathbf{u}'$,
mode-diagonal and divergence-free, hence projection-neutral and non-stiff. The
rotational split
$\boldsymbol{\omega}' \times \mathbf{c} + \nabla(\mathbf{c} \cdot \mathbf{u}')$
(rejected) makes an explicit $c\ \partial_y u'$ half of it, which is wall-stiff
and unstable.

### The base-flow coupling's form

The base flow is coupled convectively,
$-(\mathbf{U}\cdot\nabla)\mathbf{u}' - (\mathbf{u}'\cdot\nabla)\mathbf{U}$
(`base_shear`), beside the rotational self-advection
$\mathbf{u}'\times\boldsymbol{\omega}'$. In the continuum the rotational
coupling differs from this by a gradient, which the pressure absorbs. On a
finite-difference grid it also leaves a product-rule defect $\delta$, which the
pressure elimination does not remove and which moves the spectrum of the
streamwise-independent modes.

The mean-flow part of `_l_bf` (`step.implicit_mean_coupling`) stays rotational,
as the mean part of that self-advection. Releases up to 0.1.0.1 couple the base
flow rotationally: a trajectory stored by one, or a digit quoted from one,
differs at truncation level.

*The defect.* In the continuum

```math
\mathbf{u}' \times \nabla\times\mathbf{U} + \mathbf{U} \times
\boldsymbol{\omega}' = -(\mathbf{U}\cdot\nabla)\mathbf{u}'
- (\mathbf{u}'\cdot\nabla)\mathbf{U} + \nabla q ,
\qquad q = \mathbf{U}\cdot\mathbf{u}' .
```

The left-hand side forms $\partial_y q$ by the product rule. For the Cartesian
$\mathbf{U} = (U_x, 0, U_z)(y)$ it is then the convective coupling plus the
discrete gradient $(i k_x q, D_1 q, i k_z q)$, which the pressure elimination
removes for any $q$, plus $(0, \delta, 0)$, which it does not:

```math
\delta = U_x' u + U_x D_1 u + U_z' w + U_z D_1 w
- D_1 (U_x u + U_z w) .
```

$\delta$ is $O(h^p)$ on a smooth field, and enters the default step's $\varphi$
source as $-k^2 \delta$, a $u' \to v'$ coupling. The cylindrical $\delta_r$
takes $(U_z, U_\theta)$ and $(u_z, u_\theta)$ for the two pairs, with
$U_\theta' = \hat{z}\cdot(\nabla\times\mathbf{U}) - U_\theta/r$ (the identity
in all three geometries: `tests/_cnab2.py`).

*Spectrum.* At a streamwise-independent mode a straight profile (the plane
flows and the pipe) enters the continuum operator through lift-up alone,
$-v' U'$, so the spectrum does not depend on it. The convective coupling keeps
that structure. The rotational one's $\delta$ closes the loop from $u'$ back to
$v'$ and, with an $O(1)$ lift-up across an $O(1/Re)$ streak-roll eigenvalue
gap, moves the eigenvalues by about $Re$ times the defect: the leading six by
up to 2.0e-3 of themselves in plane Poiseuille flow at $Re = 1000$, 3.1e-4 in
plane Couette flow at $Re = 1000$ and 1.2e-4 in the pipe at $Re = 3000$
(`fd_order = 6`, 72 to 80 wall-normal points), against less than 1e-9 with the
convective coupling (`lab/scripts/diagnostics/base_coupling_spectrum.py`).

The annulus has no such criterion: at $m = 0$ the metric term
$2(U_\theta/r)\ u_\theta$ closes the same loop in the continuum, as the
centrifugal instability. Against an independent eigenvalue solve
(`tests/_transient_growth.ccf_spectrum`) the convective coupling's leading
eigenvalues are 5 to 8 times closer than the rotational one's (two
Taylor-Couette cases, two resolutions each).

*Energy.* The convective coupling's work on $\mathbf{u}'$ is the Reynolds-Orr
production exactly, its advective part being skew. The rotational form's
pointwise orthogonality to $\mathbf{U} + \mathbf{u}'$ is lost, at no cost in
order: once the pressure elimination has removed the gradient, the rotational
form too conserves the total energy to truncation only
(`lab/scripts/diagnostics/base_coupling_energy.py`).

*Stiffness.* The convective coupling takes no wall-normal derivative of
$\mathbf{u}'$, where the rotational one carries $U D_1\mathbf{u}'$. The step
limit is the same: the implicit coupling's corrector iterates the advection
that both share (the `dnsjax.timestep` Design notes, "The cnab2 fallback").

*Under-resolution.* On a wall-normal grid too coarse for the flow the
convective coupling blows up where the rotational one completes the run. In the
minimal channel of `tests/test_energy_budget.py` at $Re = 3000$ it does so in
all of six seeds at `ny = 33` and in none at 49, and in Taylor-Couette flow at
$Re_i = 3000$, $\eta = 0.714$ in all of four at `nr = 25` and in none at 33
(`fd_order = 8`). The cause is spatial: a smaller `dt` only delays it. Under
the default scheme the two couplings differ by $\delta$ alone, so the
rotational one survives on its defect, and completing a run is no measure of
accuracy: no form that completes the coarse channel reaches the dissipation of
the resolved one (`lab/scripts/diagnostics/mean_stress_forms.py`). The coarse
channel fails on the wall-normal shape of the mean mode's force, which the
solver takes from the self-advection's own mean, and not on that force's bulk
residual (`lab/scripts/diagnostics/mean_mode_residual.py`), without which it
fails as well.

Rejected:

- the rotational coupling with its wall-normal gradient formed as $D_1 q$: the
  convective coupling's propagator under the default scheme, at the cost of a
  $D_1$. The legacy scheme's Poisson operator, $D_2 - k^2$ and not
  $D_1 D_1 - k^2$, does not cancel it exactly;
- a convective mean part of `_l_bf`: it saves a curl, but puts the defect about
  the mean flow into the explicit AB2 term, which is expected to restrict `dt`
  (unmeasured);
- the convective coupling to the instantaneous mean,
  $\mathbf{U} + \bar{\mathbf{u}}'$, in `get_rhs`: it removes the defect about
  $\bar{\mathbf{u}}'$ that the self-advection keeps, but fails the coarse
  channel too, needs a collective per right-hand side, changes the triad that
  the rotational form conserves pointwise, and cannot be formed for the curved
  pipe;
- the mean force as the weighted adjoint of $D_1$, $W^{-1} D_1^T W \tau$ of the
  Reynolds stress $\tau$: it completes the coarse channel, but on resolved
  grids the mean profile that a smooth stress drives is 9 times further off
  than with $D_1$ on the Chebyshev grid, converges at about second order on the
  tanh grid, and the force does not converge near the pipe's axis
  (`mean_stress_forms.py accuracy`).

### The base-flow coupling's cost

The coupling adds no transform, wall-normal derivative or collective, because
each of its two parts joins a pass its caller makes anyway:

- `base_shear`, the part that differentiates nothing, is a wall-normal profile
  times a component of $\mathbf{u}'$. A profile commutes with the wall-parallel
  transforms and their truncation, so the physical product forms it.
- `add_base_advection` is elementwise in the right-hand side and in the state,
  and joins the pass that forms the right-hand side from the forward
  transforms' output.

`_l_bf` (`linear_coupling`) forms the first with the mean-flow coupling's
product and the second after the basis change. Either sum passes one
optimization barrier, so that its consumers read one array, except in the
right-hand side that also takes the measurements.

Memory decides the placement. In fields $F$ (one component of the state,
`8 nx ny (nz - 1)` bytes) of the step's temporaries, from XLA's CPU buffer
assignment at production size (`lab/scripts/performance/memory_budget.py`;
plane Poiseuille, plane Couette, Taylor-Couette and the pipe, both schemes, 1x1
and 2x2), the coupling costs at most 0.1 $F$ over the rotational one formed
inside the physical product. The guard:
`lab/tests/test_base_coupling_memory.py`.

Rejected, with what each adds to the temporaries:

- the coupling formed whole and spectrally after the transforms: XLA forms it
  as soon as its operands exist and holds it across the transforms' peak, 3 to
  8 $F$ under `iterative-cn`;
- no barrier on the sum: each consumer fuses its terms, which keeps the
  right-hand side and the state live together, up to 3 $F$. In `_l_bf` the
  barrier takes 2 $F$ off the `cnab2` step of Dean flow, which has the
  mean-flow coupling alone;
- the barrier in the measured right-hand side too: 1 $F$ on the pipe;
- the advection as an array of its own before the sum: 2.5 to 7 $F$;
- the coefficient $k_0 U_0 + k_2 U_2$ as one field: XLA keeps it for the whole
  step, 1 $F$ on plane Couette flow.

Rejected in `_l_bf`: the base-flow and mean-flow couplings as two arrays,
added, which writes 5 $F$ and reads 16 $F$ more per `cnab2` step on the pipe.

## `geometries.wall_bounded.cartesian`

### The wall approximation, measured

The one approximation of `_imm_iteration_vw` — re-deriving $\varphi^n = L v^n$
each pass, so its wall rows hold $(D_2 v^n)|_\text{wall}$ instead of the
influence values — leaves the one-step map at spectral radius $\le 1$, matching
the primitive scheme's to ~7 digits over $N_y \in [25, 97]$,
$k^2 \in [0.04, 4\times10^3]$, $\Delta t \in [10^{-4}, 10^{-1}]$.

### A second solver basis (rejected)

Carrying $(\varphi, v, \omega_y)$ as a second solver basis would keep the wall
values exactly. It costs a third representation of the state, basis
conversions in every extension that reads or injects mode columns, another
pair of influence columns that follow $\Delta t$, and an entry projection that
would silently drop the non-solenoidal part of an injected column: all for two
wall rows that a resume discards anyway, since snapshots store physical
components.

## `geometries.wall_bounded._cartesian_pressure`

### Cost

Resident for the run: one more factored operator, the size of `flow.Lk_op`, so
it is built only when something uses it. Per sample `static_pressure` takes 15
single-field transforms (`convective_nonlinear`) and one banded solve, a
difference pressure 30 transforms. Their peak temporaries (`memory_analysis()`
of the compiled program) are 12 and 18 padded physical components, against the
CPU time step's 16 under `iterative-cn` and 18 under `cnab2`: only the
difference pressure can set a run's peak, that of an `iterative-cn` run, by two
components. A GPU schedules its own.

### The two wall conditions

The primitive influence-matrix step (`res.consistent_imm = false`) forms a
pressure, its head less $|\mathbf{u}'|^2/2$ being the static one of the step.
Against it, in plane Poiseuille flow at $Re = 1000$ from a random start (49 and
97 wall-normal points, $\Delta t$ from $10^{-5}$ to 0.05, up to $t = 3$), the
wall-normal momentum condition is within 1.1 % at every time compared, the
first step included. The wall divergence of the acceleration (rejected) is
never closer, and off by 31 to 120 % after the first step; it also needs a
second derivative of the pressure at the wall and two more resident fields.

The default step forms no pressure to compare with. Against the acceleration it
takes, $(\mathbf{u}^{n+1} - \mathbf{u}^{n-1})/2\Delta t$, momentum leaves a
residual 8 to 19 times smaller in the first ten steps (plane Couette and plane
Poiseuille flow, 33 to 97 points) and an equal or smaller one at $t = 1.5$.

## `geometries.wall_bounded._cylindrical_stepping`

### The spin quad's throughput

Because of the quad's extra solve the pipe is the one geometry where
`res.consistent_imm` costs time: per step on an H100, -17 % on plane Couette
and -12 % on Taylor-Couette, which both go from four solves to three, against
+6 % on the pipe. Memory falls everywhere: the $u_r$ columns replace the
costlier pressure-response ones, and the pipe and the annulus keep three band
families instead of four.

### Where this pass spends its work

A banded solve is the same operation in every geometry. What the pipe's pass
adds, beside one more solve, is the volume of its wall-normal products: a quad
of fields where the annulus has a pair, each product doubled by parity. Fusing
$D_2 + (1/r) D_1$ into one operator therefore halves the products of the
Laplacians.

Rejected: splitting by hand the many products of a real coefficient ($1/r$,
$1/r^2$, $k_z^2$, $m_{\mathrm{eff}}^2$, the parity signs) with a complex field,
which JAX promotes to complex multiplications. The products are bound by
memory, moving about 24 bytes per element for 2 to 4 operations, so the extra
multiplications are free, and the results are bit-identical.

### Wall differences on the iterate

Lagged to $t^n$, the two differences can feed a growth loop across time steps
(the mechanism: `_imm_iteration_vw`, "Why the iterate and not $t^n$"). Two
properties of it decide what a guard has to look like:

- its growth rate is proportional to $\nu$ and independent of $\Delta t$;
- it appears under refinement at fixed $\mathrm{Re}$: from a random start at
  $\mathrm{Re} = 100$ the lagged pass follows the legacy scheme to six figures
  for 600 steps at $n_r = 64$ and then departs exponentially, and is non-finite
  at $t = 5.1$ at $n_r = 128$ ($32^2$ transverse modes, $l_z = 5$,
  $\Delta t = 0.01$).

A smoke test of one horizon and one resolution sees neither: compare the
default with the legacy scheme at the intended $(\mathrm{Re}, n_r)$, digit by
digit. On the iterate the two agree to about $10^{-5}$ or better in both runs.
Setting the differences to zero (rejected) fails sooner still.

### Carrying the difference halves

Derived again from the reconstructed velocity at each step, the halves make the
pass first order wherever the $O(\Delta t\ \varepsilon_h)$ error of
`_imm_iteration_vw` dominates, which it does at small $n_r$. Self-convergence
from a relaxed state (8x17x8, $\mathrm{Re} = 100$, corrector tolerance
$10^{-12}$ throughout) gives orders 0.96 to 1.08 with the halves derived again
or only one of them carried, and 2.00 to 2.02 with both carried. The plane and
annular passes discard nothing that feeds back and are second order.

The carried halves are reset from the accepted velocity's wall data. Without
that, a weakly damped mode of the pipe's step (low $\mathrm{Re}$, fine grids)
accumulates the last iterate's residual: at $\mathrm{Re} = 100$, $n_r = 128$
and the default tolerance it moves $E'$ by 1.7e-3 in 1000 steps, against 1.6e-5
with the reset.

## `geometries.wall_bounded.cylindrical`

### No axis-regular fit in $x = r^2$

An axis-regular field is analytic in $x = r^2$, and a fit there gives
$D_{1,\mathrm{even}} = 2\ \mathrm{diag}(r) D_x$,
$D_{1,\mathrm{odd}} = S + \mathrm{diag}(r) D_{1,\mathrm{even}} S$ and a
matching $D_2 = 2 D_x + 4x D_{xx}$. It is more accurate near the axis and worse
on every global measure, since it gives away accuracy at $r \approx 1$, where
the pipe's optimal growth and wall shear live: on the $G_{\max} = 649$ case of
Schmid & Henningson it errs by +37 % at $N_r = 28$, the mirrored fold
(`build_parity_reduced_matrices`) by -0.6 %. That it makes the near-axis $1/r$
commutator exact does not matter: the reconstruction
(`_cylindrical_stepping._imm_iteration_vw`) needs no operator identity.

## `geometries.wall_bounded.annular`

### Decoupling the pair

The $u_\pm$ basis diagonalizes the spin block *within* one vector field's
transverse pair. This pair mixes two fields, $u_r$ (whose pressure-eliminated
fourth-order dynamics is what makes the scheme stable:
`cartesian._imm_iteration_vw`) and $\omega_r$, whose diffusion couples to
$u_\theta$ and $\omega_\theta$, outside every linear combination of the pair.
Closing it through the solenoidal constraint brings back composed
$D_1 \mathrm{diag} D_1$ operators, the wider band and larger truncation error
that the reconstruction avoids. The exactly decoupled alternatives are all
worse:

- $(\omega_+, \omega_-)$ degenerates at $k_z = 0$ to functions of $u_z$ alone,
  leaving $u_r$ undetermined on the streak plane, and needs a wide composed
  $u_z$ problem and a $4 \times 4$ influence matrix;
- the spin components of $\Delta\mathbf{u}$ have eight boundary conditions
  along their chain against six physical ones;
- the mixed pairs $(\Phi_+, \omega_-)$ are chirality-asymmetric, so the two
  modes of a Hermitian pair would evolve under different schemes and a real
  field would stop being real.

### The lagged spin partners, measured

The corrector passes per step grow as $\eta$ falls: 5, 7 and 10 at
$\eta = 0.5$, 0.3 and 0.1, against 3 at each with the legacy primitive scheme
(`taylor-couette`, `re1 = 1`, `re2 = -0.5`, $n_r = n_\theta = 64$,
$\Delta t = 0.01$, corrector tolerance $10^{-12}$ so the count is not floored).
At the default tolerance $10^{-5}$ all of them converge in 0 or 1 passes.

### Step-invariant GEMMs

The predictor and the first correction pass of an iterative-CN step build the
same $t^n$ half of the right-hand side. XLA computes it once, by
common-subexpression elimination, only where no GEMM batches a $t^n$ column
with an iterate column; the same batching keeps loop-invariant code motion from
hoisting it out of the corrector loop. Stage 1 of `_imm_iteration_vw` therefore
gives $u_r^n$ and the iterate's $u_\theta$ an $A_{\mathrm{base}}$ GEMM each: a
step runs 5 field-GEMMs of $A_{\mathrm{base}}$, where one GEMM batching the two
(rejected) shares nothing and runs 8 (`dot` instructions of the optimized CPU
HLO on the dense path).

### Folding the $t^n$ terms (rejected)

Every pass adds to its explicit half two terms linear in the iterate and in
$t^n$, the pressure-free sources and the lagged spin partners. One array per
step, $E = \Phi^n/\Delta t + (1-c)\ \nu L \Phi^n + (1-c)\ G(u^n, N^n)$, with
every pass solving from $E + c\ G(u_j, N_j)$, is therefore the same scheme with
its sums reassociated. It changes no GEMM count, the sharing above already
computing the $t^n$ GEMMs once per step, and it moves memory only through what
the first correction keeps live across the nonlinear term's second transform
batch, where the step's peak sits: 7 spectral fields less on Taylor-Couette, 4
on the pipe, 10 and 11 on the sPTT flows and one more on plane Couette (CPU
buffer assignment, one device, dense wall-normal matvecs). A saving of that
size does not pay for the interface every geometry's pass would need: the
stepper hands a pass $u^n$ and $N^n$, never $E$.

