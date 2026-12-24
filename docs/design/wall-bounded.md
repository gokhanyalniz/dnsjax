# Wall-bounded geometries

## `geometries.wall_bounded._base`

### The wall-normal stencil

The as-run step (iterative CN, one correction; plane Poiseuille at constant
bulk velocity) on one pinned core of a Ryzen 7 PRO 7840U, both paths of
`apply_y_matrix` compiled in one process and executed alternately, 10-24
rounds:

| grid | GEMM | stencil | per-pair ratio, median (IQR) |
|---|---|---|---|
| `10x385x320` | 937 ms | 816 ms | x1.18 (1.04-1.23) |
| `64x96x64` | 288 ms | 277 ms | x1.04 (1.02-1.08) |
| `16x49x16` | 3.1 ms | 3.1 ms | x1.01 (1.00-1.02) |

The other geometries, at a moderate and the smallest grid: the pipe x1.04
(`32x97x64`) and x0.97 (`16x33x16`), Taylor-Couette x1.08 and x0.95, a
viscoelastic Dean and pipe x1.04 and x1.05 (`16x65x32`). The first grid is one
rank's share of a `1280 x 385 x 320` run on 128 ranks, where XLA's count for
the step falls from 18.25 to 4.45 GFLOP. The gain grows with $N_y$, as the
GEMM's work per point does; on the smallest grids the stencil's fixed cost can
leave it a few per cent behind. The step's temporaries are unchanged (+0.15 %
on the viscoelastic Dean flow), the stored parts add about 30 KB per matrix,
and the unrolled stencils about 2.5 s of compile per step program.

Rejected: a stencil that pads the field by the full half-bandwidth and sums
$2p + 3$ shifted slices, x1.03 at the first size and **x0.85** at the last,
because half of those terms multiply the zeros outside an interior row's
stencil and the fused pad turns every read into a bounds-checked select.
Splitting off the wall rows (`dnsjax.fd.stencil_decomposition`) removes both.
Promoting a real band to complex cost a further ~10 % of the step at the first
size.

The table's stencil ran on the real and the imaginary part of a complex field
apart, which copied each out first. One pass over the complex field, each
product keeping its band real, shortens the step (one thread of an Apple M5,
three alternating pairs each) to x0.96-0.97 on plane Poiseuille `10x385x320`
(x0.94-0.97 under `cnab2`), x0.92-0.93 on the pipe `10x192x320`, x0.92-0.96 on
the pipe and x0.93-0.96 on Taylor-Couette at `64x65x64`, and leaves plane
Couette there unchanged (x0.97-1.02), at the same memory.

### One collective for several mean modes

`extract_mean_modes` is bit-identical to extracting the profiles one by one and
does strictly less work: one stack and one collective less per use. On the CPU
its gain is below the timing noise (plane Poiseuille `128 x 129 x 128`,
`cnab2`, `constant_bulk_velocity`, alternating pairs: 354.3 against 356.8
s/t on 4 ranks, 1020 against 1017 on one process, within a 2-5 % spread): at
`c/it = 0` a step sheds two 34 MB stacks and two collectives out of 0.7-2.0 s.
Both halves grow with the corrector count, and the second with the rank count
on a slower network.

### The moving frame's convective form

The frame term (`frame_term`) is applied as $+ i k_0 U_{grid} \mathbf{u}'$,
mode-diagonal and divergence-free, hence projection-neutral and non-stiff. The
rotational split
$\boldsymbol{\omega}' \times \mathbf{c} + \nabla(\mathbf{c} \cdot \mathbf{u}')$
(rejected) makes an explicit $c\ \partial_y u'$ half of it, which is wall-stiff
and unstable.

### The base-flow coupling's form

Each geometry adds the linear coupling to the base profile in the convective
form that `base_shear` states, beside the rotational self-advection
$\mathbf{u}'\times\boldsymbol{\omega}'$ of `dnsjax.rhs.get_nonlin`. It is
formed in two parts: the part that differentiates nothing (`base_shear`) in a
product with $\mathbf{u}'$, physical in `_get_rhs_core` and spectral in `_l_bf`
(`linear_coupling`), the same to rounding; and the advection by the profile
(`add_base_advection`), spectral in both. "The base-flow coupling's cost" says
why. The mean-flow part of `_l_bf` (`step.implicit_mean_coupling`) stays
rotational (`base_flow_coupling`), the mean part of that self-advection.
Releases up to 0.1.0.1 form the coupling rotationally, inside the physical
product: a trajectory stored by one, or a digit quoted from one, differs from
the convective one's at truncation level.

In the continuum the rotational coupling is the convective one plus a gradient
the pressure absorbs,

```math
\mathbf{u}' \times \nabla\times\mathbf{U} + \mathbf{U} \times
\boldsymbol{\omega}' = -(\mathbf{U}\cdot\nabla)\mathbf{u}'
- (\mathbf{u}'\cdot\nabla)\mathbf{U} + \nabla q ,
\qquad q = \mathbf{U}\cdot\mathbf{u}' .
```

Its wall-normal component forms $\partial_y q$ by the product rule, from the
curl's $D_1\mathbf{u}'$ and the profile's $D_1\mathbf{U}$. For the Cartesian
$\mathbf{U} = (U_x, 0, U_z)(y)$ the rotational coupling is then the convective
one plus the discrete gradient $(i k_x q, D_1 q, i k_z q)$ plus
$(0, \delta, 0)$, with

```math
\delta = U_x' u + U_x D_1 u + U_z' w + U_z D_1 w
- D_1 (U_x u + U_z w) ,
```

the finite-difference product-rule defect, $O(h^p)$ on a smooth field; the
cylindrical $\delta_r$ takes $(U_z, U_\theta)$ and $(u_z, u_\theta)$ for the
two pairs, with $U_\theta' = \hat{z}\cdot(\nabla\times\mathbf{U}) - U_\theta/r$
(the identity in all three geometries: `tests/_cnab2.py`). The pressure
elimination removes the discrete gradient and nothing more (the sources of
$(v, \omega_y)$ annihilate $(i k_x q, D_1 q, i k_z q)$ for any $q$), so with
the rotational coupling $\delta$ would stay in the dynamics as a $u' \to v'$
coupling: the default step's $\varphi$ source would carry $-k^2 \delta$.

*Spectrum.* For a straight profile (the plane flows and the pipe), at a
streamwise-independent mode the continuum operator is block-triangular, the
profile entering only through lift-up, $-v' U'$, so its spectrum does not
depend on $\mathbf{U}$: in a plane channel, the Squire modes
$-(k^2 + (n\pi/2)^2)/Re$ and the Stokes rolls. The convective coupling keeps
that structure discretely. The rotational one's $\delta$ closes the loop from
$u'$ back to $v'$, and with an $O(1)$ lift-up across an $O(1/Re)$ streak-roll
eigenvalue gap, the eigenvalues move by about $Re$ times the defect. The
leading six eigenvalues' relative departure from the same linear step's at
$\mathbf{U} = 0$ (`lab/scripts/diagnostics/base_coupling_spectrum.py`, which
runs the transient-growth driver's pipeline on the solver's coupling and on the
rotational one built beside it; the default scheme, `tg.dt = 0.01`):

| flow, $Re$ | mode | ny / p | rotational | convective |
|---|---|---|---|---|
| Poiseuille, 1000 | (0, 2.05) | 80 / 6 | 7.7e-6 to 2.0e-3 | 7.4e-11 to 6.2e-10 |
| Poiseuille, 1000 | (0, 2.05) | 383 / 8 | 2.4e-11 to 6.6e-10 | 9.7e-11 to 7.5e-10 |
| Couette, 1000 | (0, 1.6) | 80 / 6 | 9.0e-6 to 3.1e-4 | 1.5e-11 to 3.1e-10 |
| pipe, 3000 | (0, 1) | 72 / 6 | 8.6e-7 to 1.2e-4 | 1.1e-10 to 4.8e-10 |

(`ny / p`: `res.ny` or `res.nr`, and `res.fd_order`; the mode is $(k_x, k_z)$,
or the pipe's $(\alpha, m)$.) The convective column is the eigensolver's floor,
which the rotational coupling reaches only at the second row's resolution.
Neither `tg.dt` (0.001 to 0.1 on the first row) nor the legacy
`res.consistent_imm = False` scheme (first, third and fourth rows) moves the
rotational maxima. Against the convective coupling the rotational one moves
$G_{\max}$ by $1.05\times10^{-4}$ on the first row and by $1.2\times10^{-4}$ at
the Butler-Farrell plane-Couette mode $(k_x, k_z) = (0.035, 1.6)$.

An azimuthal profile has no such mode: at $m = 0$ the metric term
$2(U_\theta/r)\ u_\theta$ feeds $u_r$ back from the $u_\theta$ that lift-up
forms, the loop of the centrifugal instability, so the annulus has no
profile-independence criterion. Its measure is an independent eigenvalue solve
instead (`tests/_transient_growth.ccf_spectrum`, converged): the leading three
eigenvalues' largest relative departure from it, through the same diagnostic
(Taylor-Couette with the outer cylinder at rest, and the counter-rotating case
of Maretzke et al. 2014, table 3, row 1):

| $Re_1, Re_2, \eta$ | $(m, k)$ | nr / p | rotational | convective |
|---|---|---|---|---|
| 100, 0, 0.5 | (0, 2) | 24 / 6 | 7.4e-5 | 8.9e-6 |
| 100, 0, 0.5 | (0, 2) | 48 / 6 | 1.1e-6 | 1.4e-7 |
| 591, -2588, 0.881 | (10, 1.997) | 32 / 8 | 4.2e-3 | 6.2e-4 |
| 591, -2588, 0.881 | (10, 1.997) | 64 / 8 | 1.6e-5 | 3.0e-6 |

*Energy.* Per mode, with
$\langle f, g\rangle = \sum_j W_j\  \mathrm{Re}(f_j^\ast g_j)$, the rotational
coupling's work on $\mathbf{u}'$ is $P_{RO} + D_q + D_\delta$: the Reynolds-Orr
production $P_{RO} = -\langle u', U' v'\rangle$, the work $D_q$ of the gradient
$G q$ the pressure elimination removes and the work $D_\delta$ of the defect.
With the self-advection's mean-mode work on the base flow it sums to zero, the
rotational form's pointwise $(\mathbf{U} + \mathbf{u}')\cdot\mathrm{NL} = 0$.
The convective coupling's advective part is exactly skew, so its work is
$P_{RO}$ exactly. With $G q$ removed, the advective terms' total-energy defect
is $-D_q$ rotationally and $-(D_q + D_\delta)$ convectively: the same order. On
random solenoidal fields at `ny = 65` (plane Poiseuille and plane Couette,
`fd_order` 6 and 8, Chebyshev degrees 9 and 13, medians over 12 seeds;
`lab/scripts/diagnostics/base_coupling_energy.py`) both defects lie between
$2.5\times10^{-8}$ and $1.1\times10^{-3}$ of $|P_{RO}|$, the rotational one
0.79 to 18.6 times the convective. So on resolved fields the convective
coupling conserves total energy to the order the rotational one does, and makes
the Reynolds-Orr balance exact.

*Stiffness.* The rotational coupling's $\mathbf{U}\times \boldsymbol{\omega}'$
carries $U D_1\mathbf{u}'$, whose $W$-weighted norm grows as $N^2$ where the
wall moves (plane Couette, `fd_order = 8`: 1187, 4847 and 19490 at `ny` 65, 129
and 257; the same script), while the defect operator is bounded, about
$16\max|U'|$ at `fd_order = 8`. The convective coupling takes no wall-normal
derivative of $\mathbf{u}'$ at all. Neither bounds the implicit coupling's
corrector, which iterates the advection both forms share once the pressure
elimination has removed the gradient: the two need the same iterations at every
`dt` of the `dnsjax.timestep` Design notes' measurement ("The cnab2 fallback"),
the limit included.

*Under-resolution.* On a wall-normal grid too coarse for the flow the
convective coupling fails where the rotational one survives. Plane Poiseuille
at $Re = 3000$ in the minimal channel of `tests/test_energy_budget.py`
(`nx = nz = 16`, `fd_order = 8`, constant bulk velocity, a random IC of
amplitude 0.2, `dt = 0.01`, to $t = 60$, six seeds): at `ny = 33` the
convective coupling blows up in every seed and the rotational one in none; at
`ny = 49` the convective one completes all six. Taylor-Couette at
$Re_i = 3000$, $\eta = 0.714$, the outer cylinder at rest (a wedge of
`geo.m0 = 10`, $L_z = 2.0944$, `nz = ntheta = 32`, `fd_order = 8`, amplitude
0.1, `dt = 0.005`, to $t = 100$, four seeds): at `nr = 25` the convective
coupling's corrector stops converging in every seed, where the rotational one
completes one and fails after $t = 88$ in three; at `nr = 33` both complete
every seed, their mean dissipations within 3 %; at `nr = 17` both fail. The
cause is spatial in both flows: halving `dt` delays the convective failures by
two to three time units, and in the channel `cnab2` fails as `iterative-cn`
does. Under the default scheme $\delta$ is the only dynamical difference
between the two forms, so the rotational coupling's survival on that grid rests
on its defect.

What the coarse channel fails on is the wall-normal shape of the mean mode's
force, which the solver takes from the rotational self-advection's own mean.
The bulk residual $b$ of that force
(`lab/scripts/diagnostics/mean_mode_residual.py` states and measures it) is
zero for a summation-by-parts pair, which $D_1$ and the Clenshaw-Curtis weights
are not: rotationally $b$ changes sign and stays within $1.5\times10^{-3}$,
convectively it keeps its sign and grows from $1.4\times10^{-3}$ at $t = 5$ to
$4.0\times10^{-2}$ at $t = 30$. That growth accompanies the failure without
causing it: with $b$ removed at every evaluation each seed still fails, within
3.5 time units of when it did. With the force formed instead as
$W^{-1} D_1^T W \tau_i$, where $\tau_i$ is the sum of
$\mathrm{Re}(v_{\mathbf{k}}^\ast u_{i,\mathbf{k}})$ over $\mathbf{k}\neq 0$,
whose bulk vanishes identically and whose work on the mean is minus the mean
shear's production, every seed completes. On the annulus that force alone is
not enough. Seeds completed (or the times of failure) and the mean dissipation
over the laminar one from $t = 20$, `iterative-cn`
(`lab/scripts/diagnostics/mean_stress_forms.py`, which defines the forms):

| form | completed | dissipation |
|---|---|---|
| **plane Poiseuille, `ny = 33`, to $t = 60$** | | |
| the solver's | 0 of 6 (14 to 32) |  |
| its bulk residual removed | 0 of 6 (15 to 29) |  |
| the mean split out (below) | 0 of 6 (13 to 25) |  |
| rotational coupling | 6 of 6 | 3.1 to 4.3 |
| adjoint mean force | 6 of 6 | 3.2 to 3.8 |
| the mean split out, adjoint | 6 of 6 | 2.3 to 2.6 |
| **plane Poiseuille, `ny = 65`, to $t = 60$** | | |
| the solver's | 4 of 4 | 4.5 to 5.0 |
| adjoint mean force | 4 of 4 | 4.0 to 4.2 |
| **Taylor-Couette, `nr = 25`, to $t = 40$** | | |
| the solver's | 0 of 4 (21 to 23) |  |
| rotational coupling | 4 of 4 | 19.6 to 23.1 |
| adjoint mean force | 2 of 4 (10, 12) | 12.0 to 13.2 |
| the mean split out, adjoint | 4 of 4 | 14.7 to 17.2 |

Under a constant pressure gradient the channel's verdicts are the same (four
seeds, the solver's and the adjoint force). No form that completes the coarse
channel reaches the dissipation of the resolved one: completing a run is no
measure of its accuracy.

Rejected:

- the rotational coupling (above);
- the exact-gradient rotational form, the rotational coupling with its
  wall-normal gradient part formed as $D_1 q$: under the default scheme it is
  the same propagator as the convective coupling (to $4.1\times10^{-18}$ on the
  first row above) at the cost of a $D_1$, and the legacy Poisson solve does
  not cancel its $\mathbf{U}\cdot\mathbf{u}'$ exactly ($(D_1 D_1 - k^2) q$
  against the operator $D_2 - k^2$), which leaves up to $2.4\times10^{-7}$ in
  the spectrum there;
- a convective mean part of `_l_bf`: it would free `_l_bf` of its curl but put
  $\delta(\bar{\mathbf{u}}'; \cdot)$, of norm about
  $16\max|\partial_y\bar{\mathbf{u}}'|$ at `fd_order = 8`, into the explicit
  AB2 term, which is expected to restrict `dt` (unmeasured);
- splitting the instantaneous mean out of the physical product, the convective
  coupling to $\mathbf{U} + \bar{\mathbf{u}}'$ in `get_rhs`: it would remove
  the same defect about a turbulent mean and for the total-field flows, but it
  fails the coarse channel as the solver's form does (above), needs a
  collective per RHS, changes the triad the rotational form conserves
  pointwise, and cannot be formed for the curved pipe. The self-advection
  $\mathbf{u}'\times\boldsymbol{\omega}'$ therefore keeps
  $\delta(\bar{\mathbf{u}}'; \cdot)$, the defect about the instantaneous mean
  profile;
- the adjoint mean force (above; the annulus's azimuthal one is
  $W^{-1}(D_1 - 1/r)^T W \tau_\theta$): it helps only on grids too coarse to
  resolve the flow, and every resolved run would pay for it in accuracy. At
  `fd_order = 8`, the mean profile that a smooth stress drives is 9 times
  further off than with the direct derivative on the channel's Chebyshev grid
  ($4.2\times10^{-5}$ against $4.7\times10^{-6}$ at `ny = 49`,
  $1.8\times10^{-7}$ against $2.0\times10^{-8}$ at 97), and converges at about
  second order on its tanh grid ($8.8\times10^{-6}$ against $5.1\times10^{-8}$
  at 97). On the pipe the force does not converge near the axis (relative error
  0.04 at every `nr` from 33 to 97, half-CGL). A 12th-order $D_1$ in the
  adjoint alone fails the coarse channel by $t = 3$.
  (`mean_stress_forms.py accuracy` prints these.)

### The base-flow coupling's cost

The coupling is formed in two parts, each inside a pass its caller makes
anyway. In the right-hand side (`_get_rhs_core`) the part that differentiates
nothing (`base_shear`) is a wall-normal profile times a component of
$\mathbf{u}'$; a profile commutes with the wall-parallel transforms and their
truncation, so the physical product forms it. The advection
(`add_base_advection`) is elementwise in the right-hand side and in the state,
and joins the pass that forms the right-hand side from the forward transforms'
output. In `_l_bf` (`linear_coupling`) the pointwise part joins the mean-flow
coupling's product, and the advection the pass that follows the basis change.
Either sum passes one optimization barrier, except in the right-hand side that
also takes the measurements. Twenty steps agree with those of the coupling
formed whole and spectrally to $10^{-11}$ of each statistic's maximum (every
core wall-bounded flow and quasi-Keplerian flow, both schemes, one device and a
2x2 mesh).

Allocated temporaries per device at production size
(`lab/scripts/performance/memory_budget.py --layouts 1x1 2x2`, with
`--measured` for the measured step), in fields $F$ (one component of the state,
`8 nx ny (nz - 1)` bytes), over the rotational coupling formed in the physical
product (rejected in "The base-flow coupling's form"), with the banded factors
stored whole on both sides; plain / measured step:

| flow | iterative-cn, 1x1 | iterative-cn, 2x2 | cnab2, 1x1 | cnab2, 2x2 |
|---|---|---|---|---|
| plane Poiseuille | -3.0 /  0.0 | -3.0 /  0.0 | 0.0 /  0.0 | 0.0 /  0.0 |
| plane Couette | 0.0 / +0.1 | -4.0 / -0.9 | -3.0 / -3.0 | -3.0 / -3.0 |
| Taylor-Couette | 0.0 /  0.0 | 0.0 /  0.0 | -3.0 / -3.5 | -3.0 / -3.0 |
| pipe | -1.8 /  0.0 | 0.0 /  0.0 | 0.0 /  0.0 | 0.0 /  0.0 |

The plane flows at `1280x385x320` ($F$ = 1.17 GiB on one device),
Taylor-Couette at `eta = 0.5`, `re1 = 400`, `re2 = -400` on the same grid, the
pipe at `Re = 2300` on `256x48x96` ($F$ = 8.9 MiB, so its 2x2 figures resolve
0.5 $F$). `lab/scripts/performance/memory_peak.py` names the buffers behind a
figure from a `--dump`. The guard:
`lab/tests/test_base_coupling_memory.py`, on the annulus, where a reduced size
reproduces these figures.

In passes over a field, against the same rotational coupling: an iteration of
the iterative-cn corrector writes no more on any flow and reads at most 3 $F$
more; the two right-hand sides outside that loop write 3 $F$ more on plane
Couette and Taylor-Couette and 3 and 5 $F$ less on plane Poiseuille and the
pipe. A cnab2 step writes and reads about as much, and its coupling loop reads
9 (plane Poiseuille) or 30 $F$ (the pipe) less per iteration. No transform,
wall-normal derivative or collective is added. (Counted on the optimized HLO at
1x1: the outputs and operands of the instructions that produce half a field or
more.)

Step times over the rotational coupling's, on one thread of an Arm laptop CPU,
programs interleaved (the plane flows at `128x97x128`, Taylor-Couette at
`96x65x96`, the pipe at `96x64x96`): under iterative-cn 1.02 to 1.04 on plane
Couette, 0.98 on plane Poiseuille, 0.97 to 0.99 on Taylor-Couette and 0.95 to
0.97 on the pipe; under cnab2 1.00 to 1.03 on all. Plane Couette's excess is
the advection's share of its pass: without that term the step is at 1.00.

Rejected for the right-hand side ($F$ over the placement above):

- The coupling whole and spectral, added after the transforms. XLA forms it as
  soon as its operands exist and holds it across the transforms' peak: 3.0 to
  8.0 $F$ over the rotational coupling on the iterative-cn rows. Ordered by
  three barriers it matches the table there but for the pipe, is 1.0 to 3.0 $F$
  above it on the plane flows' cnab2 steps at 2x2, and writes 6 $F$ (plane
  flows) or 9 $F$ (pipe) more per right-hand side.
- No barrier on the sum anywhere: its consumers each fuse its terms, which
  keeps the right-hand side and the state live together, 3.0 $F$ on the plane
  flows' plain iterative-cn step and 1.8 $F$ on the pipe's at 1x1.
- The barrier in the measured right-hand side too: 1.0 $F$ on the pipe's
  measured iterative-cn step at 1x1, for 0.1 $F$ saved on plane Couette's.
- The advection as an array of its own, behind a barrier, before the sum. It
  brings plane Couette's iterative-cn step to 0.99 to 1.01, takes the pipe's
  from 0.97 to 1.00 and allocates 2.5 to 7 $F$ more on every flow. Ordered
  after the transforms it saves no time and still allocates 2 to 5 $F$ more on
  the measured step of every flow but plane Couette.
- The advective coefficient $-\mathrm{i}(k_0 U_0 + k_2 U_2)$ as one field: XLA
  keeps it for the whole step, 1.0 $F$ on plane Couette's iterative-cn rows.

In `_l_bf` the barrier moves no row of the table; without it an iteration of
the cnab2 coupling loop reads 9 $F$ (the plane flows) or 30 $F$ (the pipe)
more. A total-field flow, which has the mean-flow coupling alone, passes the
same barrier: on Dean flow it takes 2.0 $F$ off the cnab2 step (`64x65x64`:
50.4 to 48.4 $F$), and the step takes 0.99 times as long (median of 40
interleaved pairs on one thread, quartiles 0.98 to 1.01, against 1.00 for a
rebuilt copy of the same step). Rejected there: the base-flow and mean-flow
couplings formed as two arrays and added, which writes 5 $F$ and reads 16 $F$
more per cnab2 step on the pipe and takes 1.02 to 1.03 times the rotational
coupling's time.

## `geometries.wall_bounded.cartesian`

### Routes tried and retired

Each is a plausible repair of the primitive scheme's discrete continuity
(`_imm_iteration`) that measurably fails, but for the last:

1. **Operator-side identities.** $D_2 := D_1 D_1$, the unique second derivative
   that commutes with $D_1$, removes the commutator and the pressure mismatch,
   and a Kleiser-Schumann boundary closure (Canuto, Hussaini, Quarteroni & Zang
   1988, sec. 7.3, eqs. (7.3.51)-(7.3.58)), realized as two more homogeneous
   columns and a $4 \times 4$ influence matrix, the boundary term. It works
   ($d \sim 10^{-14}$), but widens every banded operator (half-width 8 to 11 at
   `fd_order = 8`) and costs an order in the $D_2$ truncation constant. Neither
   half works alone: the closure on the direct-fit $D_2$ is *worse* than
   nothing, and the closure with a $D_1^2$ Poisson operator and the accurate
   $D_2$ in $H_k$ leaves a commutator floor $d \sim 10^{-4}$ that does not
   refine. In a cylindrical geometry it cannot reach round-off at all: the
   metric commutator $[D_1, 1/r] \ne -1/r^2$ survives any single $D_1$, on the
   pipe a parity invariant forbids both parities' vanishing at once, and the
   composed $D_2$, which does not dissipate at the grid scale, made the pipe
   unstable from a grid-white random IC.
2. **Commutator cancellation.** Feeding $c\nu[D_1,D_2]v + (1-c)\nu[D_1,D_2]v_n$
   back into the Poisson right-hand side does reach machine zero, but the fixed
   point contracts like $N_y^{-2}$ (the source is volumetric): impractical at
   production resolution.
3. **State-side tangential projection.** Setting
   $\chi \equiv i k_x u + i k_z w$ to $-D_1 v$ by the minimal-norm $(u, w)$
   update zeroes the interior divergence identically on the direct-fit
   operators and passes every *linear* gate. Nonlinear integration is unstable:
   a gain of 5-10 per step at the gravest horizontal modes, *worse per unit
   time* at smaller $\Delta t$, insensitive to masking the relocation near the
   wall, and not cured by the boundary closure. The scheme without the
   projection holds the same residual in the divergence, where the
   $d^n/\Delta t$ Poisson feedback damps it. This is Kleiser's instability
   (CHQZ p. 219, "catastrophic"), carried from tau methods to finite-difference
   collocation: tangential velocities determined by continuity discard a
   momentum combination that the kept $v$ and pressure remember.
4. **Reconstruction on the primitive $v$.** Solving an $\omega_y$ Helmholtz
   problem beside the $(v, p)$ influence matrix and rebuilding $(u, w)$ from
   $(D_1 v, \omega_y)$ looks like a much smaller change than (5), and is *the
   same state map as* (3) in exact arithmetic. Proof: all three components
   share one $H_k$, and the pressure enters $u, w$ only as the per-mode scalars
   $-i k_x$, $-i k_z$ times shared solves, so those scalars commute through and
   the curl $i k_z u - i k_x w$ of the primitive update is already free of
   pressure and equal to what the $\omega_y$ solve returns; $v$ is untouched;
   and $(u, w) \leftrightarrow (\chi, \omega_y)$ is a bijection (determinant
   $k^2$), so fixing $(v, \omega_y)$ and setting $\chi = -D_1 v$ **is** the
   projection. Measured on a stepped plane-Couette state, the primitive
   scheme's $i k_z u - i k_x w$ matches $H_k^{-1}[i k_z r_u - i k_x r_w]$ to
   $2\times10^{-16}$. Applying it per accepted step rather than per corrector
   pass differs by $O(\Delta t^2)$ and cannot rescue a gain of 5-10 per step.
5. **$(v, \omega_y)$** (`_imm_iteration_vw`) works, because $v$ itself is
   advanced by the pressure-eliminated fourth-order dynamics: the
   $\chi$-momentum is never solved, and nothing is discarded.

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
of the compiled program) are 12 and 18 padded physical components (10 and 16 at
`solver.rhs_transform_chunks = 3`), against the CPU time step's 16 (14) under
`iterative-cn` and 18 (17) under `cnab2`: a `[lowres]` pressure sample does not
set a CPU run's peak, and the difference pressure raises that of an
`iterative-cn` run by two components. A GPU schedules its own.

### The two wall conditions

The primitive influence-matrix step (`res.consistent_imm = false`) forms a
pressure, its head less $|\mathbf{u}'|^2/2$ being the static one of the step.
The table gives the largest relative distance of the diagnostic from it, with
each wall condition, for plane Poiseuille flow at Re 1000 from a random start
(12 x 12 modes, a 4 x 2 box, Crank-Nicolson at 1/2, the mean mode excluded):

| $N_y$ | $\Delta t$ | step ending at t = | wall divergence of the acceleration | wall-normal momentum (used) |
|---|---|---|---|---|
| 49 | 0.002 | 0.002 | 0.89 | 2.1e-3 |
| 49 | 0.002 | 0.02 | 1.1 | 1.1e-2 |
| 49 | 0.002 | 0.4 | 3.5e-2 | 3.2e-3 |
| 49 | 0.05 | 0.05 | 1.2 | 2.5e-3 |
| 49 | 0.05 | 3 | 2.2e-2 | 1.8e-3 |
| 97 | 1e-5 | 1e-5 | 0.78 | 4.1e-4 |
| 97 | 0.002 | 0.002 | 0.31 | 1.7e-4 |
| 97 | 0.002 | 0.02 | 1.5e-2 | 2.7e-5 |
| 97 | 0.002 | 0.4 | 1.7e-5 | 1.6e-5 |

Momentum meets the step's pressure from the first step on, and is the closer of
the two at every time; the other condition (rejected) also needs a second
derivative of the pressure at the wall and two more resident fields. The
default step forms no pressure to compare with. Against the acceleration it
takes, $(\mathbf{u}^{n+1} - \mathbf{u}^{n-1})/2\Delta t$, momentum leaves a
residual 8 to 19 times smaller in the first ten steps (plane Couette flow at
Re 400 and plane Poiseuille flow at Re 1000, 33 to 97 points) and an equal or
smaller one at t = 1.5.

## `geometries.wall_bounded._cylindrical_stepping`

### The spin quad's throughput

Because of the quad's extra solve the pipe is the one geometry where
`res.consistent_imm` costs time: per step on an H100, -17 % on plane Couette
and -12 % on Taylor-Couette, which both go from four solves to three, against
+6 % on the pipe. Memory falls everywhere: the $u_r$ columns replace the
costlier pressure-response ones, and the pipe and the annulus keep three band
families instead of four.

### Why this pass costs ~2x Cartesian

CPU, one device, $128^3$, `fd_order = 8`:

| geometry | `_imm_iteration` | isolated Lk+Hk solves |
|---|---|---|
| plane-couette | 350 ms | 278 ms |
| taylor-couette | 448 ms | 274 ms |
| pipe | 749 ms | 275 ms |

The solves cost the same in every geometry to 1.5 %, so the spread lies
elsewhere (the difference of the two columns is not that rest: an isolated
solve costs more than a fused one). The annulus separates its causes, sharing
every curvilinear cost with the pipe but neither the spin quad nor the parity
reduction: a factor $1.28$ is curvilinear, a further $1.67$ the quad's. Inside
the pipe's pass the two $A_{\mathrm{base}}$ stages, the explicit CN half of the
quad (18 %) and the pair assembly of stage 1 (17 %), together weigh as much as
the solves, while a parity-reduced product costs only $1.26$ times a plain
GEMM, the quad's assembly 0.9 %, the basis crossings 4.5 % and the metric
multiplies 0.2 %. The excess is therefore the volume of products (a quad, each
doubled by parity), and fusing $D_2 + (1/r) D_1$ into one operator was the
remedy: ~10 % of this pass and ~11 % of the annulus's.

Rejected: splitting by hand the many products of a real coefficient ($1/r$,
$1/r^2$, $k_z^2$, $m_{\mathrm{eff}}^2$, the parity signs) with a complex field,
which JAX promotes to complex multiplications. The products are bound by
memory, moving ~24 bytes per element for 2-4 operations, so the extra
multiplications are free (three interleaved repeats: +25 %, +4 %, -29 %), and
the results are bit-identical.

### Wall differences on the iterate

The two differences are taken on the iterate. Lagged to $t^n$ they can go
unstable: what the sums then fail to cancel feeds the next step's wall data, a
growth loop **across time steps** that nothing damps or observes (the
mechanism: `_imm_iteration_vw`, "Why the iterate and not $t^n$"). The pipe with
$32^2$ transverse modes, $l_z = 5$, $\Delta t = 0.01$ and a random IC of
amplitude 0.1; the legacy scheme is clean in every row:

| $\mathrm{Re}$, $n_r$ | lagged | iterated |
|---|---|---|
| 1, 32 | non-finite at $t = 0.37$ | decays to 1.7e-4 in 100 steps (legacy 1.6e-4) |
| 10, 32 | non-finite at $t = 2.06$ | 3.0e-4 at $t = 3$ |
| 100, 64 | follows the legacy path to six figures for 600 steps, then departs exponentially (0.65 against 1.5e-2 at $t = 9$) | 1.733550e-2 against 1.733529e-2 at step 800 |
| 100, 128 | non-finite at $t = 5.1$ | 9.351495e-3 against 9.351498e-3 at step 999 |
| 1800, 128 | equal to the iterated form to seven figures at step 1999 | 2.758548e-1 |

Where the lag is benign, iterating changes nothing and costs nothing
measurable.

A guard has to allow for two properties of this instability. Its growth rate is
proportional to $\nu$ and **independent of $\Delta t$** (a step ten times
smaller diverges at the same time), and it appears under **refinement** at
fixed $\mathrm{Re}$, so a smoke test of one horizon and one resolution sees
neither: compare the default with the legacy scheme at the intended
$(\mathrm{Re}, n_r)$, digit by digit. An added stress is not involved: a
viscoelastic pipe reproduces every row, also at $\beta = 1$. Setting the
differences to zero is worse still (non-finite at $t \approx 0.35$ in the first
row).

### Carrying the difference halves

The alternative, deriving the differences again from the reconstructed velocity
at each step, makes the pass first order wherever the
$O(\Delta t\ \varepsilon_h)$ error of `_imm_iteration_vw` dominates, which it
does at small $n_r$. Self-convergence from a relaxed state (8x17x8, Re 100,
corrector tolerance $10^{-12}$):

| halves | orders |
|---|---|
| derived again | 0.96, 1.01, 1.08 |
| one of the two carried | 0.98, 1.02, 1.09 and 0.95, 1.01, 1.08 |
| carried | 2.00, 2.00, 2.02 |

Derived again, the error is 175 times the annulus's at $\Delta t = 0.01$
(7.9e-4 against 4.5e-6), and still first order at $n_r = 33$ (second by 65);
carried, it is 8 times smaller at $\Delta t = 0.02$ and 64 times at $0.0025$.
The plane and annular passes discard nothing that feeds back and are second
order. The carried halves and those the velocity implies differ by 1.1e-1,
1.2e-2 and 1.1e-3 after 20 steps at $n_r$ = 17, 33 and 65.

The carried halves are reset from the accepted velocity's wall data. Without
that, a weakly damped mode of the pipe's step (low $\mathrm{Re}$, fine grids)
accumulates the last iterate's residual: at Re 100, $n_r = 128$ and the default
tolerance it moves $E'$ by 1.7e-3 in 1000 steps, against 1.6e-5 with the reset.
At that tolerance ($10^{-5}$) the order study reaches the corrector's own floor
at its smallest step (3.7e-6 against 2.9e-6), 8-50 times below the other form
at every step size.

## `geometries.wall_bounded.cylindrical`

### No axis-regular fit in $x = r^2$

An axis-regular field is analytic in $x = r^2$, and a fit there gives
$D_{1,\mathrm{even}} = 2\ \mathrm{diag}(r) D_x$,
$D_{1,\mathrm{odd}} = S + \mathrm{diag}(r) D_{1,\mathrm{even}} S$ and a
matching $D_2 = 2 D_x + 4x D_{xx}$. It is 5-1000 times more accurate pointwise
near the axis and worse on every global measure, since it gives away accuracy
at $r \approx 1$, where the pipe's optimal growth and wall shear live. On the
$G_{\max} = 649$ case of Schmid & Henningson the mirrored fold
(`build_parity_reduced_matrices`) errs by -4.1, -0.6, -0.06 and +0.01 % at
$N_r = 20, 28, 40, 72$ against +357, +37, +3.5 and +0.25 %, and on a random-IC
pipe run the fit took ~17 times the corrector iterations. That it makes the
near-axis $1/r$ commutator exact no longer matters: the reconstruction
(`_cylindrical_stepping._imm_iteration_vw`) needs no operator identity.

## `geometries.wall_bounded.annular`

### Decoupling the pair

The $u_\pm$ basis diagonalizes the spin block *within* one vector field's
transverse pair. This pair mixes two fields, $u_r$ (whose pressure-eliminated
fourth-order dynamics is what makes the scheme stable: the `cartesian` Design
notes, route 5) and $\omega_r$, whose diffusion couples to $u_\theta$ and
$\omega_\theta$, outside every linear combination of the pair. Closing it
through the solenoidal constraint brings back composed $D_1 \mathrm{diag} D_1$
operators, the wider band and larger truncation error that the reconstruction
avoids. The exactly decoupled alternatives are all worse:

- $(\omega_+, \omega_-)$ degenerates at $k_z = 0$ to functions of $u_z$ alone,
  leaving $u_r$ undetermined on the streak plane, and needs a wide composed
  $u_z$ problem and a $4 \times 4$ influence matrix;
- the spin components of $\Delta\mathbf{u}$ have eight boundary conditions
  along their chain against six physical ones;
- the mixed pairs $(\Phi_+, \omega_-)$ are chirality-asymmetric, so the two
  modes of a Hermitian pair would evolve under different schemes and a real
  field would stop being real.

### The lagged spin partners, measured

On `taylor-couette` (`re1 = 1`, `re2 = -0.5`, $n_r = n_\theta = 64$,
$\Delta t = 0.01$, corrector tolerance $10^{-12}$ so the count is not floored),
corrector passes per step against $\eta$:

| $\eta$ | default | legacy |
|---|---|---|
| 0.5 | 5 | 3 |
| 0.3 | 7 | 3 |
| 0.1 | 10 | 3 |

The legacy primitive scheme is thus $\eta$-independent while this one reaches
`max_corrector_iterations` by $\eta = 0.1$. At the default tolerance $10^{-5}$
every one of those converges in 0-1 passes, so no shipped configuration is
affected.

### Step-invariant GEMMs

The predictor and the first correction pass of an iterative-CN step build the
same $t^n$ half of the right-hand side. XLA computes it once, by
common-subexpression elimination, only where no GEMM batches a $t^n$ column
with an iterate column; the same batching keeps loop-invariant code motion from
hoisting it out of the corrector loop. Stage 1 of `_imm_iteration_vw` therefore
gives $u_r^n$ and the iterate's $u_\theta$ an $A_{\mathrm{base}}$ GEMM each: a
step shares 2 of the 7 GEMMs of a pass and runs 5 field-GEMMs of
$A_{\mathrm{base}}$, where one GEMM batching the two (rejected) shares none and
runs 8. Counted as `dot` instructions of the optimized CPU HLO on the dense
path at $16 \times 33 \times 16$; on CPU the steps agree bit for bit.

### Folding the $t^n$ terms (rejected)

Every pass adds to its explicit half two terms linear in the iterate and in
$t^n$, the pressure-free sources and the lagged spin partners. One array per
step, $E = \Phi^n/\Delta t + (1-c)\ \nu L \Phi^n + (1-c)\ G(u^n, N^n)$, with
every pass solving from $E + c\ G(u_j, N_j)$, is therefore the same scheme with
its sums reassociated (the steps agree to $8 \times 10^{-16}$ relative). It
changes no GEMM count, the sharing above already computing the $t^n$ GEMMs once
per step, and it moves memory only through what the first correction keeps live
across the nonlinear term's second transform batch, where the step's peak sits.
Change in the as-run step's temporaries, in spectral fields (CPU buffer
assignment, one device, dense wall-normal matvecs, $64 \times 65 \times 64$,
the sPTT flows $48 \times 49 \times 48$; the barriers are
`lax.optimization_barrier` keeping the precompute out of the first transform
batch):

| flow | plain fold | with barriers |
|---|---|---|
| Taylor-Couette | -7 | -9 |
| plane Couette | +1 | -2 |
| pipe | -3.7 | not measured |
| viscoelastic Dean | -11 | not measured |
| viscoelastic pipe | -10 | not measured |

A saving of that size, none on the Cartesian geometry without barriers, does
not pay for the interface every geometry's pass would need: the stepper hands a
pass $u^n$ and $N^n$, never $E$.
