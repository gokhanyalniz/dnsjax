# The curved pipe

## `geometries.wall_bounded.cylindrical_curved`

### The corrector's contraction

The curvature terms of the continuity rows are read on the corrector's iterate,
so each pass multiplies the error by a factor that $\kappa$ sets: about
$2.2\kappa$ at small $\kappa$, rising to $2.5\kappa$ at 0.4, where it reaches 1
(the growth per pass of a random state under the implicit pass alone,
`nr = 32`, `ntheta = 16`, `dt = 0.005`, $Re = 3000$). It hardly depends on the
rest: at $\kappa = 0.3$ it stays within 0.66 to 0.75 over `nr`, `ntheta`, `dt`,
$Re$ and the streamwise length.

The default `step.max_corrector_iterations` of 10 binds earlier. A random start
of 0.1 at $Re = 5480$ (32 x 16 x 16, `dt = 0.01`, 1000 steps) takes at most 6
corrections at $\kappa = 0.35$, but ends 41 % of its steps above
`step.corrector_tolerance` at 0.37, and the solver stops a run that does. From
0.4 on a correction enlarges the error in the long run, and runs at 0.5 and 0.7
end at the non-finite check. Where the explicit terms are small the tolerance
can be met before the growth shows: at $Re = 300$ and $\kappa = 0.41$ only 0.2
% of the steps miss it. The startup warning begins at the spec's
`SLOW_CURVATURE`.

### Continuity at the corrector's fixed point

Continuity holds where the corrector converges, so the toroidal divergence of a
stepped state follows `step.corrector_tolerance`. Relative to the largest
$\partial_r(r w_r)$, a random state's after four steps (`nr = 24`,
`ntheta = 12`, `dt = 0.004`, $Re = 200$, `fd_order` 6) is within a factor of 3
of the tolerance at $\kappa = 0.037$ and of 40 at 0.13, for tolerances from
$10^{-6}$ to $10^{-12}$. The last takes 12 corrections at $\kappa = 0.13$, more
than the default `step.max_corrector_iterations` of 10, at a tolerance seven
decades below the default.

### Dealiasing the metric

The error of a random band-limited quadratic product over $h^2$, collocated on
$N$ points against its exact projection, tracks $\lvert c^{(2)}_{N-3M}\rvert$
times the product of the top modes: at $\kappa = 0.1$ and $M = 31$ it falls
from 6.0e-4 at $N - 3M = 3$ to 4.2e-10 at 8. The pad that takes it to round-off
is $J = 10, 14, 22$ in double precision for $\kappa = 0.037, 0.1, 0.3$ (5, 7,
11 in single).

In the solver (`lab/tests/test_curved_pipe.py`, the dealiasing grids), one
random state's right-hand side at $\kappa = 0.055$ and `ntheta = 12` sits
7.5e-8 off a reference grid on the 3/2 rule's 18 azimuthal points and 2e-16 on
the padded 27. The cost is $J - 3$ azimuthal points before rounding, e.g.
192 to 201 (210 after rounding) at `ntheta = 128` and the default $\kappa$.

### The divergence defect's form

`divergence_defect` takes $r D_1 x + x$ for $\partial_r(r x)$ rather than
$D_1(r x)$: the two agree analytically and differ by the finite-difference
truncation error, and the reconstruction annihilates the *discrete*
$-(D_1 w_r + w_r/r)$. So $D_1(r x)$ leaves a continuity residual of $O(\kappa)$
times the truncation error, which more corrections do not remove, where the
scheme's form reaches machine epsilon.

## `flows.wall_bounded.curved_pipe`

### Dividing by the metric

$1/h$ couples every azimuthal mode, so $u_s = w_s/h$ cannot be exact and band
limited at once. `metric_solve` inverts the product $h u_s$ truncated to the
stored modes, which is what the way back applies: a state read back and carried
again is the same to round-off, a resumed run continues the interrupted one,
and the statistics see the mass flux the stepper holds.

Rejected: dividing on the collocation points and transforming back, which
returns the projection of the true quotient. That projection drops the first
mode past the truncation, which the product with $h$ would bring back into the
last stored one, so a round trip changes the state, by 2.7e-6 at
$\kappa = 0.037$ and 1.8e-4 at 0.3 after five steps from a random one
(`nr = 24`, `ntheta = 12`).

### The dissipation's two forms

`get_stats` reports $D$ in the enstrophy form, which equals the gradient form
in the continuum; discretely the two differ by the finite-difference
integration-by-parts residual. Against `pipe`'s own gradient-form $D$ at
$\kappa = 0$, after the same five steps from one random initial condition
($Re = 200$, `ntheta = 12`, `dt = 0.004`, `fd_order` 6), $D$ is off by 4.0e-4
at `nr = 24` and by 1.7e-6 at 64. The energies differ by 1.7e-7 and 4.3e-9
there, the two flows' own truncation-level difference (`pipe` forms its
base-flow coupling convectively, this flow inside the rotational product of its
total field). So the gap in $D$ is a usable sign of radial under-resolution.

### The driving inference's wall term

The constant-flux driving inference of `_applied_driving` reads the wall shear
of the carried $w_s$. Read off the physical $u_s$ instead, it would drop the
$(\kappa/2)\ \partial_r(u_{s,1} + u_{s,-1})$ that the $\cos\theta$ harmonic
contributes, and run low by a share that grows with $\kappa$ and with the
secondary flow: on steady Dean states (`nr = 24`, `ntheta = 16`), 0.04 % at
$\kappa = 0.037$ and $Re = 50$, and 1.5 % at $\kappa = 0.1$ and $Re = 200$. The
carried $w_s$ gives the force that the corrector applied to within the rate at
which those runs were still relaxing, at most $4 \cdot 10^{-7}$.

### The default driving

Under a constant pressure gradient the curved pipe's friction lowers the flux,
so that `phys.re` is no longer the Reynolds number of the flow. The
two-dimensional flow at the default $\kappa = 0.055$ and $Re = 5480$, from the
straight pipe's profile (`nr = ntheta = 48`, `dt = 0.05`), slows from a bulk
velocity of 0.5 to 0.24 at $t = 300$, still falling: a realized Reynolds number
below 2600. Held at 0.5 by `phys.driving = "constant_bulk_velocity"`, it needs
some four times the straight pipe's force, $4/Re$. The published thresholds and
waves are stated at the realized Reynolds number, also where the computation
fixes the pressure gradient (Webster & Humphrey 1997), so the flux is what the
default holds.
