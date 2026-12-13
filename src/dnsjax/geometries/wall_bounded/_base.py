r"""Shared infrastructure for wall-bounded geometries.

What the wall-bounded geometry modules (Cartesian, cylindrical,
annular, and any a plugin builds on them) share; geometry-specific
code (operator assembly, IMM iteration, curl, etc.) stays in each
geometry module.

Design notes
------------
**The wall-normal stencil.**  The as-run step (iterative CN, one
correction) on one pinned core of a Ryzen 7 PRO 7840U on mains power,
both paths of :func:`apply_y_matrix` compiled in one process and
executed alternately, first round discarded, 10-24 rounds; plane
Poiseuille at constant bulk velocity:

==============  ========  ========  ==============================
grid            GEMM      stencil   per-pair ratio, median (IQR)
==============  ========  ========  ==============================
``10x385x320``  937 ms    816 ms    x1.18 (1.04-1.23)
``64x96x64``    288 ms    277 ms    x1.04 (1.02-1.08)
``16x49x16``    3.1 ms    3.1 ms    x1.01 (1.00-1.02)
==============  ========  ========  ==============================

and the other geometries, at a moderate and the smallest grid: the
pipe x1.04 (``32x97x64``) and x0.97 (``16x33x16``), Taylor-Couette
x1.08 and x0.95, a viscoelastic Dean and pipe x1.04 and x1.05
(``16x65x32``).  ``10x385x320`` has the per-rank modes and points of a
``1280 x 385 x 320`` run on 128 ranks, where XLA's count for the step
falls from 18.25 to 4.45 GFLOP.  The gain grows with `$N_y$` (the
GEMM's FLOPs per point do); on the smallest test grids the stencil's
fixed cost can leave it a few per cent behind.  The step temporaries
are unchanged, except the viscoelastic Dean's (+0.15 %: its re/im
split on the 9-field tensor stacks); the stored parts add ``~30 KB``
per matrix, and the unrolled stencils about 2.5 s of compile per step
program.  A stencil padding the field by the full half-bandwidth and
summing `$2p + 3$` shifted slices (19 at ``fd_order = 8``; rejected)
measured x1.03 at the first size above and **x0.85** at the last,
because half those terms multiply the zeros outside an interior row's
stencil and the fused pad turns every read into a bounds-checked
select.  Splitting off the wall rows
(:func:`dnsjax.fd.stencil_decomposition`) removes both.  Promoting a
real band onto a complex field cost a further ~10 % of the step at the
first size against the part-by-part form.

**One collective for several mean modes.**  :func:`extract_mean_modes`
measured no difference on CPU: an interleaved tree-swap A/B against the
two-call / stacked form, plane Poiseuille `$128 \times 129 \times
128$`, ``cnab2``, ``constant_bulk_velocity``, 21 steps, three pairs
with the order alternated and the first discarded, gave 4 ranks 354.3
against 356.8 s/t and one process 1020 against 1017, both inside a
2-5 % within-arm spread.  That is what the arithmetic predicts at
``c/it = 0``, where a step sheds only two
`$(2, N_y, N_{k_z}, N_{k_x})$` stacks (34 MB each at that size,
written and read once) and two collectives, against a 0.7-2.0 s step:
a few tenths of a percent, under the timing noise floor.  It is kept
because it is bit-identical and strictly less work, and because both
halves grow where an 8-core machine cannot show them: with the
corrector count (every extra iteration is another stack *and* another
collective) and with the rank count on a slower fabric (the latency
argument of :func:`extract_mean_modes`).  It is not a measured win,
and a re-measurement on a small machine should not expect one.

**The moving frame's convective form.**  The frame term is applied as
`$+ i k_0 U_{grid} \mathbf{u}'$`, mode-diagonal and divergence-free,
hence projection-neutral and non-stiff.  The rotational split
`$\boldsymbol{\omega}' \times \mathbf{c} + \nabla(\mathbf{c} \cdot
\mathbf{u}')$` (rejected) makes an explicit `$c\,\partial_y u'$` half
of it, which is wall-stiff and unstable.

**The base-flow coupling's form.**  Each geometry adds the linear
coupling to the base profile spectrally, in the convective form of
:func:`convective_base_coupling` (the pipe's and the annulus's ``_l_bf``
on the solver basis, :func:`convective_base_coupling_pm`), beside the
rotational self-advection
`$\mathbf{u}'\times\boldsymbol{\omega}'$` of :func:`dnsjax.rhs.get_nonlin`;
the mean-flow part of ``_l_bf`` (``step.implicit_mean_coupling``) stays
rotational (:func:`base_flow_coupling`), the mean part of that
self-advection.  Releases up to 0.1.0.1 form the coupling rotationally,
inside the physical product: a trajectory stored by one, or a digit
quoted from one, differs from the convective one's at truncation level.

In the continuum the rotational coupling is the convective one plus a
gradient the pressure absorbs,

.. math::
    \mathbf{u}' \times \nabla\times\mathbf{U} + \mathbf{U} \times
    \boldsymbol{\omega}' = -(\mathbf{U}\cdot\nabla)\mathbf{u}'
    - (\mathbf{u}'\cdot\nabla)\mathbf{U} + \nabla q ,
    \qquad q = \mathbf{U}\cdot\mathbf{u}' .

Its wall-normal component forms `$\partial_y q$` by the product rule,
from the curl's `$D_1\mathbf{u}'$` and the profile's `$D_1\mathbf{U}$`.
For the Cartesian `$\mathbf{U} = (U_x, 0, U_z)(y)$` the rotational
coupling is then the convective one plus the discrete gradient
`$(i k_x q, D_1 q, i k_z q)$` plus `$(0, \delta, 0)$`, with

.. math::
    \delta = U_x' u + U_x D_1 u + U_z' w + U_z D_1 w
    - D_1 (U_x u + U_z w) ,

the finite-difference product-rule defect, `$O(h^p)$` on a smooth
field; the cylindrical `$\delta_r$` takes `$(U_z, U_\theta)$` and
`$(u_z, u_\theta)$` for the two pairs, with
`$U_\theta' = (\nabla\times\mathbf{U})_z - U_\theta/r$` (the identity in
all three geometries: ``tests/_cnab2.py``).  The pressure elimination
removes the discrete gradient and nothing more (the `$v$`-`$\omega_y$`
sources annihilate `$(i k_x q, D_1 q, i k_z q)$` for any `$q$`), so with
the rotational coupling `$\delta$` would stay in the dynamics as a
`$u' \to v'$` coupling: the default step's `$\varphi$` source would
carry `$-k^2 \delta$`.

*Spectrum.*  For a straight profile (the plane flows and the pipe), at a
streamwise-independent mode the continuum operator is block-triangular,
the profile entering only through lift-up, `$-v' U'$`, so its spectrum
does not depend on `$\mathbf{U}$`: in a plane channel, the Squire modes
`$-(k^2 + (n\pi/2)^2)/Re$` and the Stokes rolls.  The convective
coupling keeps that structure discretely.  The rotational one's
`$\delta$` closes the loop from `$u'$` back to `$v'$`, and with an
`$O(1)$` lift-up across an `$O(1/Re)$` streak-roll eigenvalue gap, the
eigenvalues move by about `$Re$` times the defect.  The leading six
eigenvalues' relative departure from the same linear step's at
`$\mathbf{U} = 0$`
(``lab/scripts/diagnostics/base_coupling_spectrum.py``, which runs the
transient-growth driver's pipeline on the solver's coupling and on the
rotational one built beside it; the default scheme, ``tg.dt = 0.01``):

================  =========  =======  ==================  ==================
flow, `$Re$`      mode       ny / p   rotational          convective
================  =========  =======  ==================  ==================
Poiseuille, 1000  (0, 2.05)  80 / 6   7.7e-6 to 2.0e-3    7.4e-11 to 6.2e-10
Poiseuille, 1000  (0, 2.05)  383 / 8  2.4e-11 to 6.6e-10  9.7e-11 to 7.5e-10
Couette, 1000     (0, 1.6)   80 / 6   9.0e-6 to 3.1e-4    1.5e-11 to 3.1e-10
pipe, 3000        (0, 1)     72 / 6   8.6e-7 to 1.2e-4    1.1e-10 to 4.8e-10
================  =========  =======  ==================  ==================

(``ny / p``: ``res.ny`` or ``res.nr``, and ``res.fd_order``; the mode
is `$(k_x, k_z)$`, or the pipe's `$(\alpha, m)$`.)  The convective
column is the eigensolver's floor, which the rotational coupling
reaches only at the second row's resolution.  Neither ``tg.dt`` (0.001
to 0.1 on the first row) nor the legacy ``res.consistent_imm = False``
scheme (first, third and fourth rows) moves the rotational maxima.
Against the convective coupling the rotational one moves `$G_{\max}$`
by `$1.05\times10^{-4}$` on the first row and by `$1.2\times10^{-4}$`
at the Butler-Farrell plane-Couette mode `$(k_x, k_z) = (0.035, 1.6)$`.

An azimuthal profile has no such mode: at `$m = 0$` the metric term
`$2(U_\theta/r)\,u_\theta$` feeds `$u_r$` back from the `$u_\theta$`
that lift-up forms, the loop of the centrifugal instability, so the
annulus has no profile-independence criterion.  Its measure is an
independent eigenvalue solve instead
(``tests/_transient_growth.ccf_spectrum``, converged): the leading three
eigenvalues' largest relative departure from it, through the same
diagnostic (Taylor-Couette with the outer cylinder at rest, and the
counter-rotating case of Maretzke et al. 2014, table 3, row 1):

=======================  ===========  ======  ==========  ==========
`$Re_1, Re_2, \eta$`     `$(m, k)$`   nr / p  rotational  convective
=======================  ===========  ======  ==========  ==========
100, 0, 0.5              (0, 2)       24 / 6  7.4e-5      8.9e-6
100, 0, 0.5              (0, 2)       48 / 6  1.1e-6      1.4e-7
591, -2588, 0.881        (10, 1.997)  32 / 8  4.2e-3      6.2e-4
591, -2588, 0.881        (10, 1.997)  64 / 8  1.6e-5      3.0e-6
=======================  ===========  ======  ==========  ==========

*Energy.*  Per mode, with `$\langle f, g\rangle = \sum_j W_j\,
\mathrm{Re}(f_j^* g_j)$`, the rotational coupling's work on
`$\mathbf{u}'$` is `$P_{RO} + D_q + D_\delta$`: the Reynolds-Orr
production `$P_{RO} = -\langle u', U' v'\rangle$`, the work `$D_q$` of the
gradient `$G q$` the pressure elimination removes and the work `$D_\delta$`
of the defect.  With the self-advection's mean-mode work on the base
flow it sums to zero, the rotational form's pointwise
`$(\mathbf{U} + \mathbf{u}')\cdot\mathrm{NL} = 0$`.  The convective
coupling's advective part is exactly skew, so its work is `$P_{RO}$`
exactly.  With `$G q$` removed, the advective terms' total-energy defect
is `$-D_q$` rotationally and `$-(D_q + D_\delta)$` convectively: the same
order.  On random solenoidal fields at ``ny = 65`` (plane Poiseuille
and plane Couette, ``fd_order`` 6 and 8, Chebyshev degrees 9 and 13,
medians over 12 seeds;
``lab/scripts/diagnostics/base_coupling_energy.py``) both defects lie
between `$2.5\times10^{-8}$` and `$1.1\times10^{-3}$` of `$|P_{RO}|$`,
the rotational one 0.79 to 18.6 times the convective.  So on resolved
fields the convective coupling conserves total energy to the order the
rotational one does, and makes the Reynolds-Orr balance exact.

*Stiffness.*  The rotational coupling's `$\mathbf{U}\times
\boldsymbol{\omega}'$` carries `$U D_1\mathbf{u}'$`, whose `$W$`-weighted
norm grows as `$N^2$` where the wall moves (plane Couette,
``fd_order = 8``: 1187, 4847 and 19490 at ``ny`` 65, 129 and 257; the
same script), while the defect operator is bounded, about
`$16\max|U'|$` at ``fd_order = 8``.  The convective coupling takes no
wall-normal derivative of `$\mathbf{u}'$` at all.  Neither bounds the
implicit coupling's corrector, which iterates the advection both forms
share once the pressure elimination has removed the gradient: the two
need the same iterations at every ``dt`` of the :mod:`dnsjax.timestep`
Design notes' measurement ("The cnab2 fallback"), the limit included.

*Under-resolution.*  On a wall-normal grid too coarse for the flow the
convective coupling fails where the rotational one survives.  Plane
Poiseuille at `$Re = 3000$` in the minimal channel of
``tests/test_energy_budget.py`` (``nx = nz = 16``, ``fd_order = 8``,
constant bulk velocity, a random IC of amplitude 0.2, ``dt = 0.01``, to
`$t = 60$`, six seeds): at ``ny = 33`` the convective coupling blows up
in every seed and the rotational one in none; at ``ny = 49`` the
convective one completes all six.  Taylor-Couette at `$Re_i = 3000$`,
`$\eta = 0.714$`, the outer cylinder at rest (a wedge of
``geo.m0 = 10``, `$L_z = 2.0944$`, ``nz = ntheta = 32``,
``fd_order = 8``, amplitude 0.1, ``dt = 0.005``, to `$t = 100$`, four
seeds): at ``nr = 25`` the convective coupling's corrector stops
converging in every seed, where the rotational one completes one and
fails after `$t = 88$` in three; at ``nr = 33`` both complete every
seed, their mean dissipations within 3 %; at ``nr = 17`` both fail.
The cause is spatial in both flows: halving ``dt`` delays the
convective failures by two to three time units, and in the channel
``cnab2`` fails as ``iterative-cn`` does.  There the force that holds
the bulk drifts to the wrong sign first, and its gap to the wall-shear
estimate of :mod:`dnsjax.flows.wall_bounded.plane_poiseuille` is the
bulk residual `$b$` of the self-advection's mean-mode streamwise term
(``lab/scripts/diagnostics/mean_mode_residual.py``, which states and
measures it), zero for a summation-by-parts pair, which `$D_1$` and the
Clenshaw-Curtis weights are not: rotationally `$b$` changes sign and
stays within `$1.5\times10^{-3}$`, convectively it keeps its sign and
grows from `$1.4\times10^{-3}$` at `$t = 5$` to `$4.0\times10^{-2}$` at
`$t = 30$`.  The residual is the self-advection's under either
coupling, and under the default scheme `$\delta$` is the only dynamical
difference between the two forms, so the rotational coupling's survival
on that grid rests on its defect.  Whether the same residual drives the
annular failure is not measured.

Rejected:

- the rotational coupling (above);
- the exact-gradient rotational form, the rotational coupling with its
  wall-normal gradient part formed as `$D_1 q$`: under the default
  scheme it is the same propagator as the convective coupling (to
  `$4.1\times10^{-18}$` on the first row above) at the cost of a
  `$D_1$`, and the legacy Poisson solve does not cancel its
  `$\mathbf{U}\cdot\mathbf{u}'$` exactly (`$(D_1 D_1 - k^2) q$` against
  the operator `$D_2 - k^2$`), which leaves up to `$2.4\times10^{-7}$`
  in the spectrum there;
- a convective mean part of ``_l_bf``: it would free ``_l_bf`` of its
  curl but put `$\delta(\bar{\mathbf{u}}'; \cdot)$`, of norm about
  `$16\max|\partial_y\bar{\mathbf{u}}'|$` at ``fd_order = 8``, into
  the explicit AB2 term, which is expected to restrict ``dt``
  (unmeasured);
- splitting the instantaneous mean out of the physical product, the
  convective coupling to `$\mathbf{U} + \bar{\mathbf{u}}'$` in
  ``get_rhs``: it would remove the same defect about a turbulent mean
  and for the total-field flows, but needs a collective per RHS, changes
  the triad the rotational form conserves pointwise, and cannot be
  formed for the curved pipe.  The self-advection
  `$\mathbf{u}'\times\boldsymbol{\omega}'$` therefore keeps
  `$\delta(\bar{\mathbf{u}}'; \cdot)$`, the defect about the
  instantaneous mean profile.

**The base-flow coupling's memory.**  The convective coupling is formed
spectrally from the state, so the state, or the coupling, outlives the
transforms of the self-advection.  Left to itself, XLA forms the
coupling as soon as its operands exist, before those transforms, and
holds it across their peak, and it computes the advective coefficient
`$-\mathrm{i}(k_0 U_0 + k_2 U_2)$` once and keeps it as a full field
for the whole step.  The optimization barriers of
:func:`add_base_coupling` (``_get_rhs_core``) and of
:func:`l_bf_operands` / :func:`l_bf_output` (``_l_bf``) order the
program instead; their docstrings say what each orders.  No value
changes: twenty steps from one random state are bit-identical with and
without them, under both schemes, for plane Couette, plane Poiseuille,
Taylor-Couette and the pipe at ``16x33x16``.

Allocated temporaries per device at production size
(``lab/scripts/performance/memory_budget.py --layouts 1x1 2x2``, with
``--measured`` for the measured step), in fields `$F$` (one component
of the state, ``8 nx ny (nz - 1)`` bytes), over the rotational coupling
formed in the physical product (rejected in "The base-flow coupling's
form"); plain / measured step:

================  ===========  ===========  ===========  ===========
scheme            iterative-cn              cnab2
----------------  ------------------------  ------------------------
layout            1x1          2x2          1x1          2x2
================  ===========  ===========  ===========  ===========
plane Poiseuille  -3.0 / -0.1  -3.0 / -0.1   0.0 /  0.0  +1.0 / +3.0
plane Couette      0.0 /  0.0  -4.0 / -1.0  -3.0 / -3.0  -2.0 /  0.0
Taylor-Couette     0.0 /  0.0   0.0 /  0.0  -3.0 / -3.5  -3.0 / -3.0
pipe              +0.3 / +1.0   0.0 / +2.3  +0.9 /  0.0   0.0 /  0.0
================  ===========  ===========  ===========  ===========

The plane flows at ``1280x385x320`` (`$F$` = 1.17 GiB on one device),
Taylor-Couette at ``eta = 0.5``, ``re1 = 400``, ``re2 = -400`` on the
same grid, the pipe at ``Re = 2300`` on ``256x48x96`` (`$F$` = 8.9 MiB,
so its 2x2 figures resolve 0.5 `$F$`).  Without the barriers the rows
are +3.0 to +8.0 `$F$` under iterative-cn and -2.0 to +4.1 `$F$` under
cnab2 (one is lower than with them, plane Couette's measured cnab2 step
at 2x2, by 0.9 `$F$`, while holding 5.9 `$F$` more live temporaries).
Where a row stays above zero with the barriers, its live temporaries
are within 0.3 `$F$` of the rotational coupling's (0.9 `$F$` for the
pipe's cnab2 step): the rest is how XLA packs the step's buffers into
one allocation, which moves by up to 4 `$F$` between the plain and the
measured variant of one program.
``lab/scripts/performance/memory_peak.py`` reads a ``--dump`` of either
for the buffers behind a figure, and its ``--diff`` compares a
placement with another.  The guard, on the annulus against a
total-field flow on the same steppers, where a reduced size reproduces
these figures: ``lab/tests/test_base_coupling_memory.py``.

In passes over a field, against the same rotational coupling (which the
physical product fused at no pass of its own): per right-hand side an
iterative-cn step writes 6 `$F$` more on the plane flows (the coupling
and the sum, each an array behind its barrier), 9 `$F$` more on the
pipe (those and the copy of its velocity slots) and no more on the
annulus, and reads up to 14 `$F$` more.  Outside its coupling loop a
cnab2 step writes 0 `$F$` (Taylor-Couette), 3 `$F$` (plane Couette),
6 `$F$` (plane Poiseuille) or 14 `$F$` (the pipe: its right-hand side's
9 `$F$`, and the predicted state and its coupling as arrays) more; an
iteration of that loop writes the same and reads up to 30 `$F$` less.
No transform, wall-normal derivative or collective is added.  (Counted
on the optimized HLO of a ``--dump`` at 1x1: the outputs and operands
of the instructions that produce half a field or more.)

Each barrier is kept for what a placement without it costs (all
rejected; `$F$` over the rotational coupling as in the table, the plain
iterative-cn step at 1x1 unless stated).  With any of
:func:`add_base_coupling`'s three missing, or with the profile pair
kept out of the first, a plane flow or Taylor-Couette is 0.9 to
6.0 `$F$` higher; the one placement lower on some row, without the
coupling's own barrier, is 1.0 to 3.0 `$F$` lower on the plane flows'
cnab2 steps at 2x2 and 2 to 4 `$F$` higher on all of their iterative-cn
rows.  Without :func:`l_bf_operands`'s, every cnab2 row is 1.0 `$F$`
higher (the pipe's measured step at 1x1 apart, 0.2 `$F$` lower).
:func:`l_bf_output`'s changes no row and saves a pass: without it each
coupling iteration of a cnab2 step writes 3 `$F$` more and reads
12 `$F$` more (plane Couette, Taylor-Couette), 21 (plane Poiseuille) or
53 (the pipe), every consumer of the coupling fusing its terms where it
would read one array.

What passes the barriers differs by geometry (the alternatives
rejected):

- The pipe passes its three velocity slots through the first, a copy
  of 3 `$F$`.  The whole state there (+4.1 / +6.0) makes the predicted
  state, its two carried slots included, one array live across the
  inverse transforms; the state kept out of it puts 3.0 `$F$` more
  live temporaries on every row.
- The annulus maps the sum to the solver basis before the third
  (*finish* of :func:`add_base_coupling`): one pass over the field
  where the conversion after the barrier makes two, at equal
  temporaries on every row.  The pipe's conversion stays a pass of its
  own: before the barrier it lowers the plain cnab2 rows by 2.0 `$F$`
  and raises the measured ones by 3.0 `$F$`.
- ``_l_bf`` of the pipe and the annulus forms the coupling on the
  solver basis (:func:`convective_base_coupling_pm`).  The triad form
  there writes 6 `$F$` more per evaluation, a conversion each way, and
  puts the pipe's measured cnab2 step 2.8 `$F$` higher (under
  ``solver.wall_normal_matvec = "dense"`` it puts Taylor-Couette's
  cnab2 step 1.0 `$F$` lower, at equal live temporaries).  In the
  right-hand side the solver-basis form puts the measured iterative-cn
  step of both 3.0 `$F$` higher.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass

import jax
import numpy as np
from jax import Array, lax, shard_map
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from ...fd import positive_quadrature, stencil_decomposition
from ...flows.registry import total_field_systems
from ...operators import phys_to_spec_2d, spec_to_phys_2d
from ...parameters import derived_params, params
from ...sharding import register_dataclass_pytree, sharding
from ...timestep import make_stepper

# ── Spectral transform aliases ──────────────────────────────────


phys_to_spec = phys_to_spec_2d
spec_to_phys = spec_to_phys_2d


# ── Wall-normal matrix application ──────────────────────────────


@register_dataclass_pytree
@dataclass
class YMatrix:
    r"""A square wall-normal FD operator, held for both ways of applying it.

    ``dense`` is the full `$(N, N)$` matrix: the GEMM path of
    :func:`apply_y_matrix`, and what every operator builder, profile
    derivative and host-side reader takes (``.dense``).  ``inner``,
    ``top`` and ``bottom`` are its stencil storage
    (:func:`dnsjax.fd.stencil_decomposition`): the interior band
    ``(N - q_lo - q_hi, q_lo + q_hi + 1)`` and the two near-wall
    corner blocks ``(q_lo, c_lo)`` / ``(q_hi, c_hi)``, all of whose
    sizes are read back from the shapes -- an ``int`` field would be a
    traced leaf (:func:`~dnsjax.sharding.register_dataclass_pytree`).
    Which path a call takes is ``solver.wall_normal_matvec``'s
    (:func:`apply_y_matrix`).

    The FD matrices of the three geometries are held this way (``D1``,
    ``D2``, the annulus's ``A_base``, the pipe's ``D1_pos`` /
    ``A_base_pos``); interpolation matrices, wall rows and the pipe's
    trimmed ghost corners stay plain arrays and always take the GEMM.
    It is not an array: ``np.asarray`` on one raises (a raw use left
    unconverted would otherwise become a silent 0-d object array).
    """

    dense: Array
    inner: Array
    top: Array
    bottom: Array

    @classmethod
    def from_dense(cls, mat: object) -> "YMatrix":
        """Build from a **process-local** square matrix.

        Each part is placed replicated (``sharding.no_shard``) by
        ``sharding.distribute``, and canonicalized to the run's
        precision alike.  The decomposition reads the host values, so
        pass the matrix before it is distributed (every process builds
        the same one).
        """
        mat_np = np.asarray(mat)
        inner, top, bottom = stencil_decomposition(mat_np)
        return cls(
            *(
                sharding.distribute(part, sharding.no_shard)
                for part in (mat_np, inner, top, bottom)
            )
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """The dense shape ``(N, N)``."""
        return self.dense.shape

    def __array__(self, *args: object, **kwargs: object) -> np.ndarray:
        raise TypeError(
            "YMatrix is not an array: take .dense for the (N, N) matrix, "
            "or apply it with apply_y_matrix"
        )


def _wall_normal_stencil() -> bool:
    """Whether a :class:`YMatrix` is applied as a stencil.

    ``solver.wall_normal_matvec``, read at trace time: ``"auto"`` is
    the stencil on CPU and the GEMM elsewhere (the GPU choice is
    unmeasured; :func:`apply_y_matrix`).
    """
    choice = params.solver.wall_normal_matvec
    if choice == "auto":
        return jax.default_backend() == "cpu"
    return choice == "banded"


def _stencil(mat: YMatrix, x: Array, ax: int) -> Array:
    """``mat @ x`` along axis *ax* of a real *x*, from the stencil storage.

    Shifted slices of *x* along *ax* times broadcast band columns: the
    interior band over the rows it covers, each edge block as a short
    sum over its own columns, concatenated.  No padding and no
    transpose -- the slices run along *ax* wherever it sits.
    """
    n = x.shape[ax]
    q_lo, c_lo = mat.top.shape
    q_hi, c_hi = mat.bottom.shape
    m, w = mat.inner.shape

    def col(v: Array) -> Array:
        shape = [1] * x.ndim
        shape[ax] = v.shape[0]
        return v.reshape(shape)

    def rows(start: int, size: int) -> Array:
        return lax.slice_in_dim(x, start, start + size, axis=ax)

    parts = []
    if q_lo:
        top = col(mat.top[:, 0]) * rows(0, 1)
        for j in range(1, c_lo):
            top = top + col(mat.top[:, j]) * rows(j, 1)
        parts.append(top)
    if m:
        mid = col(mat.inner[:, 0]) * rows(0, m)
        for d in range(1, w):
            mid = mid + col(mat.inner[:, d]) * rows(d, m)
        parts.append(mid)
    if q_hi:
        first = n - c_hi
        bottom = col(mat.bottom[:, 0]) * rows(first, 1)
        for j in range(1, c_hi):
            bottom = bottom + col(mat.bottom[:, j]) * rows(first + j, 1)
        parts.append(bottom)
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=ax)


def _stencil_apply(mat: YMatrix, field: Array, component_axis: int) -> Array:
    """The stencil path of :func:`apply_y_matrix` (same contract).

    A complex *field* is stencilled part by part and recombined with
    ``lax.complex``: a real band times a complex field would promote
    the band and run complex arithmetic (measured slower), and unlike
    the GEMM path no stacked re/im operand is needed.
    """
    ax = 0 if field.ndim == 3 or component_axis == 1 else 1
    if jnp.iscomplexobj(field):
        return lax.complex(
            _stencil(mat, field.real, ax), _stencil(mat, field.imag, ax)
        )
    return _stencil(mat, field, ax)


def apply_y_matrix(
    mat: Array | YMatrix, field: Array, component_axis: int = 0
) -> Array:
    r"""Left-multiply along the wall-normal axis with a real matrix.

    Computes ``einsum("ij, jzx -> izx", mat, field)`` for a 3-d
    *field*, or a component-batched contraction for a 4-d *field*.

    **Two paths for an FD matrix.**  A :class:`YMatrix` is applied
    either as the dense GEMM below or as a stencil (:func:`_stencil`),
    per ``solver.wall_normal_matvec`` (``"auto"``: the stencil on CPU,
    the GEMM elsewhere); a plain array always takes the GEMM.  The two
    agree to machine precision.  The GEMM costs `$2 N_y$` FLOPs per
    output point, almost all of them on structural zeros; the stencil
    costs two per term of the row's own stencil, about 10 terms at
    ``fd_order = 8``, which decides it on CPU, where the GEMM is
    compute-bound (Design notes: "The wall-normal stencil").

    **Layout / transposes (GEMM path).**  When the wall-normal axis is
    **leading** (the 3-d case, or 4-d with ``component_axis == 1`` so
    *field* is `$(N_y, C, N_1, N_2)$`) it is already in GEMM
    contraction position and **no transpose is emitted**.  With
    ``component_axis == 0`` (*field* `$(C, N_y, N_1, N_2)$`) the
    wall-normal axis is interior, so XLA moves it into contraction
    position: a field-sized transpose per call (one emitted for
    ``cuda``, below).  The batched
    IMM/RHS matvecs therefore stack their inputs **y-leading** and pass
    ``component_axis=1``; this keeps the single batched GEMM (one per
    ``D1``/``D2``) yet emits zero transposes (confirmed:
    ``ij, jczx -> iczx`` lowers transpose-free for ``cuda``, vs one
    transpose for ``ij, cjzx -> cizx``).

    A complex *field* is first split into a real trailing re/im axis so
    the contraction runs as a real GEMM: half the FLOPs of the complex
    GEMM that dtype promotion would otherwise produce (a real-by-complex
    ``einsum`` upcasts and runs 4-real-multiply complex arithmetic).
    The split and merge are field-sized elementwise passes that fuse
    with neighbouring ops; the win grows with `$N_y$` (GEMM FLOPs scale
    as `$N_y$` per element, the passes do not).

    Parameters
    ----------
    mat:
        A square FD operator (:class:`YMatrix`), or a plain real matrix
        ``(M, N_y)``, which always takes the GEMM: an interpolation
        matrix, or ``M < N_y`` for partial-row corrections.
    field:
        Real or complex field of shape ``(N_y, N_1, N_2)`` (3-d), or
        4-d with the wall-normal axis at position ``component_axis + 1``
        (so ``(C, N_y, N_1, N_2)`` for ``component_axis == 0``, the
        default, or the transpose-free ``(N_y, C, N_1, N_2)`` for
        ``component_axis == 1``).
    component_axis:
        Position of the leading batch (component) axis of a 4-d
        *field*: ``0`` (wall-normal interior) or ``1`` (wall-normal
        leading, transpose-free).  Ignored for a 3-d *field*.  The
        output preserves the input layout.
    """
    if isinstance(mat, YMatrix):
        if _wall_normal_stencil():
            return _stencil_apply(mat, field, component_axis)
        mat = mat.dense
    if jnp.iscomplexobj(field) and not jnp.iscomplexobj(mat):
        f = jnp.stack([field.real, field.imag], axis=-1)
        if field.ndim == 3:
            out = jnp.einsum("ij, jzxr -> izxr", mat, f)
        elif component_axis == 1:
            out = jnp.einsum("ij, jczxr -> iczxr", mat, f)
        else:
            out = jnp.einsum("ij, cjzxr -> cizxr", mat, f)
        return lax.complex(out[..., 0], out[..., 1])
    if field.ndim == 3:
        return jnp.einsum("ij, jzx -> izx", mat, field)
    if component_axis == 1:
        return jnp.einsum("ij, jczx -> iczx", mat, field)
    return jnp.einsum("ij, cjzx -> cizx", mat, field)


# ── Linear coupling to a profile (FFT-free) ─────────────────────


def has_base_profile() -> bool:
    r"""Whether the configured flow evolves a perturbation about a profile.

    ``False`` for a total-field flow (``FlowSpec.total_field``, collected
    in :data:`dnsjax.flows.registry.total_field_systems`), whose
    ``base_flow`` and ``curl_base_flow`` are zero, so that it forms no
    base-flow coupling at all.  A trace-time Python ``bool`` read off the
    configuration, never a flow field: a field would be a traced pytree
    leaf.
    """
    return params.phys.system not in total_field_systems


def convective_base_coupling(
    u: Array,
    base_flow: Array,
    curl_base_flow: Array,
    k0: Array,
    k2: Array,
    inv_r: Array | None = None,
) -> Array:
    r"""The linear base-flow coupling in the convective form.

    `$L(\mathbf{U}; \mathbf{u}') = -(\mathbf{U}\cdot\nabla)\mathbf{u}'
    - (\mathbf{u}'\cdot\nabla)\mathbf{U}$` for a parallel profile
    `$\mathbf{U} = (U_0, 0, U_2)$`, a function of the wall-normal (or
    radial) coordinate alone, in the geometry's triad with the
    wall-normal direction second -- Cartesian `$(x, y, z)$`, cylindrical
    `$(z, r, \theta)$`:

    .. math::
        L = -\mathrm{i}a\,\mathbf{u}' + u_1\,(c_2,\ 0,\ -c_0)
            \;\bigl[+\,2\,(U_2/r)\,u_2\,\hat{\mathbf{e}}_1\bigr],
        \qquad a = k_0 U_0 + k_2 U_2 ,

    `$\mathbf{c} = \nabla\times\mathbf{U}$` (*curl_base_flow*), the
    bracket the cylindrical metric term (with *inv_r*).  Per Fourier mode
    it is pointwise in `$y$`: no transform, no wall-normal derivative of
    `$\mathbf{u}'$`, and so no product-rule defect (module docstring,
    Design notes: "The base-flow coupling's form").  Its contract is the
    parallel profile: `$U_1 = c_1 = 0$`, which every base flow and every
    ``frozen_profile_flow`` builder delivers, and which this reads
    nowhere.

    Parameters
    ----------
    u:
        Spectral perturbation in the physical triad, ``(3, N, ...)``.
    base_flow, curl_base_flow:
        `$\mathbf{U}$` and `$\nabla\times\mathbf{U}$`, ``(3, N, 1, 1)``,
        on the spectral (unpadded) wall-normal grid.
    k0, k2:
        The wavenumbers along components 0 and 2, broadcastable against
        a component of *u*: Cartesian `$k_x$`, `$k_z$`; cylindrical the
        axial `$k_z$` and `$m/r$`.  Arguments, since ``fourier.kz``
        names a different axis in the two families.
    inv_r:
        `$1/r$`, ``(N, 1, 1)``, for the cylindrical metric term; ``None``
        in the Cartesian family.

    Returns
    -------
    :
        `$L$`, ``(3, N, ...)``, built as one ``jnp.array`` of three
        full-field expressions (its sharding is the field's).
    """
    U0, U2 = base_flow[0], base_flow[2]
    c0, c2 = curl_base_flow[0], curl_base_flow[2]
    adv = -1j * (k0 * U0 + k2 * U2)
    radial = adv * u[1]
    if inv_r is not None:
        radial = radial + (2.0 * U2 * inv_r) * u[2]
    return jnp.array([adv * u[0] + u[1] * c2, radial, adv * u[2] - u[1] * c0])


def convective_base_coupling_pm(
    state: Array,
    base_flow: Array,
    curl_base_flow: Array,
    k0: Array,
    k2: Array,
    inv_r: Array,
) -> Array:
    r"""The convective base-flow coupling on the solver basis.

    :func:`convective_base_coupling` of the cylindrical triad, carried
    to `$(u_z, u_+, u_-)$`, `$u_\pm = u_r \pm \mathrm{i}u_\theta$`
    (:func:`to_pm_basis`).  With `$u_r = (u_+ + u_-)/2$` and
    `$u_\theta = -\mathrm{i}(u_+ - u_-)/2$`,

    .. math::
        L_z = -\mathrm{i}a\,u_z + \tfrac{1}{2}c_2\,(u_+ + u_-), \qquad
        L_\pm = -\mathrm{i}a\,u_\pm - \mathrm{i}\,(U_2/r)\,(u_+ - u_-)
                 \mp \tfrac{\mathrm{i}}{2}c_0\,(u_+ + u_-),

    with the same `$a = k_0 U_0 + k_2 U_2$`.  The pipe's and the
    annulus's ``_l_bf`` form the coupling here, on the state they are
    handed: the triad form would cost them a basis conversion each way.
    Their ``_get_rhs_core`` adds the triad form, to a self-advection it
    holds in that triad.  The two agree to rounding (the split check of
    ``tests/_cnab2.py``).

    Arguments as :func:`convective_base_coupling`'s, *inv_r* required;
    *state* is read for its three velocity slots.  Returns
    `$(L_z, L_+, L_-)$`, ``(3, N, ...)``.
    """
    U0, U2 = base_flow[0], base_flow[2]
    c0, c2 = curl_base_flow[0], curl_base_flow[2]
    adv = -1j * (k0 * U0 + k2 * U2)
    u_plus, u_minus = state[1], state[2]
    both = u_plus + u_minus
    swirl = (-1j * U2 * inv_r) * (u_plus - u_minus)
    shear = (0.5j * c0) * both
    return jnp.array(
        [
            adv * state[0] + (0.5 * c2) * both,
            adv * u_plus + swirl - shear,
            adv * u_minus + swirl + shear,
        ]
    )


def add_base_coupling(
    nonlin: Array,
    state: Array,
    coupling: Callable[[Array, Array, Array], Array],
    flow_: object,
    finish: Callable[[Array], Array] | None = None,
) -> Array:
    r"""``nonlin + coupling(state, U, c)``, formed after the transforms.

    *nonlin* is the self-advection :func:`dnsjax.rhs.get_nonlin` returned
    for *state*; *coupling* forms the spectral coupling (and, where the
    geometry adds it there, the moving-frame term) from a state and the
    profile pair ``U = flow_.base_flow``, ``c = flow_.curl_base_flow``.
    Each geometry's ``_get_rhs_core`` calls it, only for a flow with a
    profile (:func:`has_base_profile`): a total-field flow's program
    holds no coupling and no barrier.  *finish*, when given, maps the
    sum before it is returned (the annulus's body force and basis
    conversion), so that the map is part of the sum's pass over the
    field rather than a pass of its own.

    Three :func:`jax.lax.optimization_barrier` calls order the step's
    program and change no value (a step is bit-identical without them):

    - *nonlin*, *state* and the profile pair pass the first together, so
      the coupling is formed after the transforms that produce *nonlin*
      rather than held across their peak, and the advective coefficient
      `$-\mathrm{i}(k_0 U_0 + k_2 U_2)$`, a function of the profile
      alone, is not computed once and kept as a full field for the
      whole step;
    - the coupling passes the second on its own, so the state's last
      read precedes the sum, which can then take the buffer of a
      donated state;
    - the sum (*finish* applied) passes the third, so its consumers
      read the one array; fused into each of them instead, the sum
      keeps both its operands live until the last.

    Measurements, and the placements rejected: the module docstring,
    Design notes, "The base-flow coupling's memory".
    """
    nonlin, state, base_flow, curl_base_flow = lax.optimization_barrier(
        (nonlin, state, flow_.base_flow, flow_.curl_base_flow)
    )
    linear = lax.optimization_barrier(
        coupling(state, base_flow, curl_base_flow)
    )
    total = nonlin + linear
    if finish is not None:
        total = finish(total)
    return lax.optimization_barrier(total)


def l_bf_operands(state: Array, flow_: object) -> tuple[Array, Array, Array]:
    r"""``_l_bf``'s coupling operands: *state* and the profile pair.

    They pass one :func:`jax.lax.optimization_barrier` together, so the
    advective coefficient, a function of the profile alone, is formed
    where the coupling is rather than once, as a full field kept across
    the step and every corrector iteration (the same ordering as
    :func:`add_base_coupling`'s first barrier).  Each geometry's
    ``_l_bf`` calls it only for a flow with a profile
    (:func:`has_base_profile`).  No value changes.
    """
    return lax.optimization_barrier(
        (state, flow_.base_flow, flow_.curl_base_flow)
    )


def l_bf_output(out: Array | None) -> Array | None:
    r"""``_l_bf``'s result behind an optimization barrier, if a profile.

    For a flow with a profile (:func:`has_base_profile`) the coupling is
    materialized once, so its consumers read one array rather than each
    fusing its terms; *out* passes unchanged for a total-field flow or
    when ``None``.  No value changes.  What this and
    :func:`l_bf_operands` each buy: the module docstring, Design notes,
    "The base-flow coupling's memory".
    """
    if out is None or not has_base_profile():
        return out
    return lax.optimization_barrier(out)


def zero_coupling() -> Array:
    """A zero three-component spectral field.

    What a geometry's ``_l_bf`` returns when it has no term to form (a
    total-field flow with the mean-flow coupling off, in the laboratory
    frame): allocated on the mesh, never broadcast from a host value.
    """
    return jnp.zeros(
        shape=(3, *sharding.spec_shape),
        dtype=sharding.complex_type,
        out_sharding=sharding.spec_vector_shard,
    )


def base_flow_coupling(
    u: Array, omega: Array, base_flow: Array, curl_base_flow: Array
) -> Array:
    r"""The linear coupling to a profile in the rotational form.

    `$\mathbf{u}' \times \nabla\times\mathbf{U} + \mathbf{U} \times
    \boldsymbol{\omega}'$`: the two linear cross-product terms of the
    rotational nonlinear form (:mod:`dnsjax.rhs`), as a component-wise
    expression in a local orthonormal basis -- Cartesian `$(x, y, z)$` or the
    cylindrical `$(z, r, \theta)$` triad (both right-handed, so the standard
    cross-product formula applies).  All inputs are in the **same**
    representation; *base_flow* / *curl_base_flow* are the wall-normal (or
    radial) profiles `$(3, N, 1, 1)$`, broadcast over the Fourier axes.
    Evaluated with `$\boldsymbol{\omega}'$` already in hand (spectral curl),
    this needs **no Fourier transform**.  Each geometry's ``_l_bf`` uses it
    for the instantaneous mean-flow coupling
    (``step.implicit_mean_coupling``), the mean profile in place of
    `$\mathbf{U}$`, the mean part of the solver's rotational
    self-advection.  The base-flow coupling is the convective one,
    :func:`convective_base_coupling`: this form's gradient part,
    `$\nabla(\mathbf{U}\cdot\mathbf{u}')$` in the continuum, is a discrete
    gradient only to the finite-difference product-rule error (module
    docstring, Design notes: "The base-flow coupling's form").
    """
    u0, u1, u2 = u[0], u[1], u[2]
    w0, w1, w2 = omega[0], omega[1], omega[2]
    U0, U1, U2 = base_flow[0], base_flow[1], base_flow[2]
    c0, c1, c2 = curl_base_flow[0], curl_base_flow[1], curl_base_flow[2]
    return jnp.array(
        [
            (u1 * c2 - u2 * c1) + (U1 * w2 - U2 * w1),
            (u2 * c0 - u0 * c2) + (U2 * w0 - U0 * w2),
            (u0 * c1 - u1 * c0) + (U0 * w1 - U1 * w0),
        ]
    )


# ── Decoupled u± solver basis (cylindrical / annular) ───────────


def to_pm_basis(state: Array) -> Array:
    r"""Physical components `$\to$` decoupled solver basis.

    Maps `$(u_z, u_r, u_\theta)$` to the solver's decoupled form
    `$(u_z, u_+, u_-)$` with `$u_\pm = u_r \pm i\,u_\theta$` -- the
    basis that diagonalizes the cylindrical/annular vector Laplacian
    per azimuthal mode (the geometry module docstrings), in which the
    whole time stepper works.

    This is the boundary between the two representations: physical
    outside the solver (snapshots, diagnostics, extension streams,
    initial conditions, analysis), decoupled inside it, crossed at most
    once per state (:mod:`dnsjax.__main__`).  Elementwise on the
    leading, unsharded component axis, so it needs no collective and
    applies unchanged to a single mode column ``(3, N_y)``.  A flow
    carrying more components supplies its own map covering them;
    inverse: :func:`from_pm_basis`.
    """
    u_r, u_theta = state[1], state[2]
    return jnp.stack([state[0], u_r + 1j * u_theta, u_r - 1j * u_theta])


def from_pm_basis(state: Array) -> Array:
    r"""Decoupled solver basis `$\to$` physical components.

    Inverse of :func:`to_pm_basis`: `$u_r = (u_+ + u_-)/2$`,
    `$u_\theta = (u_+ - u_-)/(2i)$`.
    """
    u_plus, u_minus = state[1], state[2]
    return jnp.stack(
        [
            state[0],
            (u_plus + u_minus) / 2,
            -1j * (u_plus - u_minus) / 2,
        ]
    )


# ── Base-flow padding ───────────────────────────────────────────


def pad_base_flow(flow: object) -> None:
    r"""Precompute the y-padded advecting profile of the CFL diagnostic.

    Sets ``flow.base_flow_adv_padded``, the base velocity *as seen in the
    moving frame of reference*, `$\mathbf{U} - U_{grid}\,
    \hat{\mathbf{e}}_0$` (``derived_params.u_grid``; component 0 is the
    grid-translation direction -- streamwise `$x$` for Cartesian, axial
    `$z$` for cylindrical / annular), zero-padded along the wall-normal
    axis by ``sharding.ny_y_pad`` rows to match the physical-space fields
    of :mod:`dnsjax.fft`, so the CFL needs no per-call ``jnp.pad``.  When
    no padding is needed and `$U_{grid} = 0$` it aliases ``base_flow``.
    It is read **only** by the CFL diagnostic
    (:func:`dnsjax.measurements.get_cfl` via each geometry's
    ``_get_rhs_measured``), so the reported CFL is the frame-relative
    advection.  The base-flow coupling reads the unpadded laboratory-frame
    ``base_flow`` / ``curl_base_flow`` spectrally, and the frame term is
    its own convective term, `$+ i k_0 U_{grid} \mathbf{u}'$`, added in
    each geometry's ``_get_rhs_core`` / ``_l_bf`` (Design notes: "The
    moving frame's convective form").

    Called by each flow subclass at the end of its
    ``__post_init__``, after ``base_flow`` is set.
    """
    # Shift component 0 (grid direction) on the unpadded profile so
    # the wall-normal padding rows stay zero.
    u_grid = derived_params.u_grid
    base_flow_adv = (
        flow.base_flow if u_grid == 0 else flow.base_flow.at[0].add(-u_grid)
    )
    if sharding.ny_y_pad:
        ypad = ((0, 0), (0, sharding.ny_y_pad), (0, 0), (0, 0))
        flow.base_flow_adv_padded = jnp.pad(base_flow_adv, ypad)
    else:
        flow.base_flow_adv_padded = base_flow_adv


def frozen_profile_flow(
    flow: object, base_flow: Array, curl_base_flow: Array
) -> object:
    r"""Return a flow copy with the base profile replaced (TG hook).

    Linearize the solver around an arbitrary wall-normal *total*
    profile `$\mathbf{U}(y)$` by swapping the base flow that the linear
    coupling `$L(\mathbf{U}; \mathbf{u}') =
    -(\mathbf{U}\cdot\nabla)\mathbf{u}' -
    (\mathbf{u}'\cdot\nabla)\mathbf{U}$` reads
    (:func:`convective_base_coupling`, each geometry's ``_get_rhs_core``
    and ``_l_bf``).  Only ``base_flow`` / ``curl_base_flow`` (and the
    CFL's padded profile, refreshed by :func:`pad_base_flow`) depend on
    the profile; the viscous `$H_k$`, pressure `$L_k$` and
    influence-matrix operators are profile-independent, so the returned
    shallow copy shares them.

    Used by :mod:`dnsjax.analysis.transient_growth`; each wall-bounded
    flow module wraps it in a ``frozen_profile_flow(profile)`` builder
    that constructs the geometry's ``(3, Ny, 1, 1)`` profile pair.  A
    flow is a registered pytree, so a stepper built once retraces on
    neither the copy nor a later profile swap.

    Parameters
    ----------
    flow:
        The module-level flow singleton to copy.
    base_flow, curl_base_flow:
        The replacement `$\mathbf{U}$` and `$\nabla\times\mathbf{U}$`,
        shape ``(3, Ny, 1, 1)`` in the geometry's local basis
        (Cartesian `$(x, y, z)$`, cylindrical / annular `$(z, r,
        \theta)$`) -- matching the layout the flow's own base-flow
        constructor produces.
    """
    new = copy.copy(flow)
    new.base_flow = base_flow
    new.curl_base_flow = curl_base_flow
    pad_base_flow(new)
    return new


# ── Mean-mode extraction ───────────────────────────────────────


def extract_mean_modes(*states: Array) -> tuple[Array, ...]:
    r"""Extract the mean Fourier mode of several states in one collective.

    The variadic form of :func:`extract_mean_mode`: each argument is
    sliced at `$k_z = k_x = 0$` **inside** one ``shard_map`` body, the
    resulting `$(C_i, N_y)$` columns are concatenated, and a single
    ``psum`` replicates the lot.  Returns one array per argument, in
    order, each shaped ``(C_i, N_y)``.

    Use it wherever two mean modes are wanted at the same point.  It
    saves collectives, not arithmetic (the slice is `$O(C N_y)$` either
    way), and collectives bound this function: the payload is a few kB,
    so an all-reduce of it is pure latency, per *call*, not per byte.
    Halving the call count halves the cost, the more so with more ranks
    and a slower interconnect (a gloo/TCP CPU run being the extreme).

    Nor need a caller **stack** two fields to make one call, which
    would materialize a field-sized copy, written, read once and
    discarded on every call: a ``shard_map`` operand crosses a
    manual-sharding boundary, so XLA cannot sink the interior
    ``[:, :, 0, 0]`` slice back out into the producer.  Separate fields
    cost nothing (each is an array the caller already holds; a bare
    ``x[None]`` on a `$(N_y, N_{k_z}, N_{k_x})$` field is a degenerate
    reshape, not a copy).

    **Bit-identical to the same number of separate calls**, and
    independent of the collective's reduction order: exactly one device
    contributes a non-zero column and every other contributes exact
    zeros, and adding zeros is exact.  On a small machine the saving is
    below the timing noise (Design notes: "One collective for several
    mean modes").

    Parameters
    ----------
    *states:
        Spectral states, each ``(C_i, N_y, N_{k_z}, N_{k_x})`` on
        ``sharding.spec_vector_shard``.  They must agree on `$N_y$` and
        on the two sharded extents; `$C_i$` may differ.

    Returns
    -------
    :
        One ``(C_i, N_y)`` array per argument, replicated across
        devices.
    """

    def _local(*shards: Array) -> Array:
        # A single-argument call must compile to the bare slice and
        # psum (``extract_mean_mode``), so no 1-element concatenate.
        firsts = (
            shards[0][:, :, 0, 0]
            if len(shards) == 1
            else jnp.concatenate([s[:, :, 0, 0] for s in shards], axis=0)
        )
        is_source = (lax.axis_index("np0") == 0) & (lax.axis_index("np1") == 0)
        return lax.psum(
            jnp.where(is_source, firsts, jnp.zeros_like(firsts)),
            ("np0", "np1"),
        )

    stacked = shard_map(
        _local,
        mesh=sharding.mesh,
        in_specs=(sharding.spec_vector_shard,) * len(states),
        out_specs=P(None, None),
    )(*states)

    out: list[Array] = []
    start = 0
    for state in states:
        n = state.shape[0]
        out.append(stacked[start : start + n])
        start += n
    return tuple(out)


def extract_mean_mode(state: Array) -> Array:
    r"""Extract the mean Fourier mode from a spectral state.

    Given a wall-bounded spectral state of shape
    ``(C, N_y, N_{k_z}, N_{k_x})`` where `$k_z$` is sharded
    by ``np0`` and `$k_x$` by ``np1``, returns the
    `$k_z = k_x = 0$` mode of shape ``(C, N_y)`` in
    `$O(N_y)$` work per device via ``shard_map`` + ``psum``.

    The one-argument case of :func:`extract_mean_modes`, which skips its
    concatenate at ``n = 1``.  Reach for the variadic form whenever two
    mean modes are wanted at once (:func:`extract_mean_modes` says
    why).

    For a quantity derived from the mean mode, extract first and
    operate on the ``(C, N_y)`` column whenever the two commute: the
    extraction is `$O(N_y)$` per device, the field-wide operation is
    not.

    Parameters
    ----------
    state:
        Shape ``(C, N_y, N_{k_z}, N_{k_x})``.

    Returns
    -------
    :
        Shape ``(C, N_y)``, replicated across devices.
    """
    return extract_mean_modes(state)[0]


# ── Norms and integration ───────────────────────────────────────


#: Non-CGL grids whose quadrature order was already reported, as
#: ``(label, n, order)``: the IC builders build the grid again, and one
#: startup line per grid is enough.
_quadrature_order_reported: set[tuple[str, int, int]] = set()


def quadrature_weights(
    build: Callable[[int], np.ndarray], fd_order: int, label: str, n: int
) -> np.ndarray:
    r"""A non-CGL grid's weights: the highest positive order up to *fd_order*.

    :func:`dnsjax.fd.positive_quadrature` of *build* (an order ->
    weights map: the composite rule on the grid, or the pipe's
    axis-augmented one), so every energy and corrector norm stays
    definite.  When the order falls below *fd_order*, one startup line
    names it (main process, once per *label* and *n*).
    """
    w, order = positive_quadrature(build, fd_order)
    key = (label, n, order)
    if order < fd_order and key not in _quadrature_order_reported:
        _quadrature_order_reported.add(key)
        sharding.print(
            f"{label} quadrature: order {order}, the highest up to "
            f"fd_order = {fd_order} whose weights are all positive."
        )
    return w


def integrate_scalar(scalar_data: Array, y_weights: Array) -> Array:
    r"""Quadrature integral using precomputed weights.

    Returns `$\sum_j w_j\,f(y_j)$` where `$w_j$` are the geometry's
    precomputed quadrature weights (its grid builder's ``y_weights``:
    spectral on the CGL grids, :func:`quadrature_weights` otherwise).

    Parameters
    ----------
    scalar_data:
        1-D array of function values at grid points,
        shape ``(N,)``.
    y_weights:
        Precomputed quadrature weights, shape ``(N,)``.
    """
    return jnp.dot(y_weights, scalar_data)


def get_inprod(
    vector_spec_1: Array,
    vector_spec_2: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""Volume-averaged L2 inner product in spectral space.

    Fourier modes on the two periodic axes are summed first,
    then the resulting wall-normal profile is integrated with
    precomputed quadrature weights.

    Parameters
    ----------
    vector_spec_1, vector_spec_2:
        Spectral velocity fields, shape
        ``(C, N_wall, N_mode1, N_mode2)``.
    k_metric:
        Hermitian-symmetry weight for the real FFT axis.
    y_weights:
        Quadrature weights for wall-normal integration.
    """
    return (
        integrate_scalar(
            jnp.sum(
                jnp.conj(vector_spec_1) * k_metric * vector_spec_2,
                axis=(0, 2, 3),
            ).real,
            y_weights,
        )
        / derived_params.volume_fac
    )


def get_norm2(
    vector_spec: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""Squared L2 norm `$\|u\|^2 = \langle u, u \rangle$`."""
    return get_inprod(vector_spec, vector_spec, k_metric, y_weights)


def get_norm(
    vector_spec: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""L2 norm `$\|u\| = \sqrt{\langle u, u \rangle}$`."""
    return jnp.sqrt(get_norm2(vector_spec, k_metric, y_weights))


def get_pert_enstrophy(
    state: Array,
    D1: YMatrix,
    k2: Array,
    k_metric: Array,
    y_weights: Array,
) -> Array:
    r"""Perturbation enstrophy for Cartesian wall-bounded flows.

    Uses the identity
    `$\Omega' = \langle |\nabla \mathbf{u}'|^2 \rangle$`,
    split into horizontal and wall-normal contributions:

    .. math::
        \Omega' = \langle (k_x^2 + k_z^2)\,|\mathbf{u}'|^2
        \rangle
        + \langle |\partial_y \mathbf{u}'|^2 \rangle

    Parameters
    ----------
    state:
        Spectral velocity, shape ``(3, Ny, Nkz, Nkx)``.
    D1:
        First-derivative FD matrix (:class:`YMatrix`, ``(Ny, Ny)``).
    k2:
        `$k_x^2 + k_z^2$`, shape ``(1, Nkz, Nkx)``.
    k_metric:
        Hermitian-symmetry weight for the real FFT axis.
    y_weights:
        Quadrature weights for wall-normal integration.

    Notes
    -----
    This is the *physical* definition, and it is positive-definite by
    construction (a Gram form in positive quadrature weights), so it
    can never report a negative dissipation -- the right property for
    a monitoring stream.  It is **not** the operator the implicit
    viscous update applies: the two differ by the wall-normal
    integration-by-parts defect
    `$\mathbf{u}'^{T}(D_1^{T} W D_1 + W D_2)\,\mathbf{u}'$`, a
    truncation error of the *resolved* field (measured at
    ``fd_order = 8``: `$<10^{-4}$` for a decaying wall-normal
    spectrum, but `$\sim 40\,\%$` for content at half the grid scale,
    and *not* convergent for a field that re-populates the grid scale
    under refinement).  ``tests/test_energy_budget.py`` pins it inert
    in `$dE/dt = I - D$` for resolved stepped states.  A **discrete**
    budget instead closes only against the operator form
    `$-\langle \mathbf{u}' \cdot (\nabla_h^2 + D_2)\,\mathbf{u}'
    \rangle$`, which gives up the positivity.  The same holds for the
    cylindrical and annular counterparts of this function.
    """
    horiz = get_norm2(state, k2 * k_metric, y_weights)
    dy_state = apply_y_matrix(D1, state)
    wall_normal = get_norm2(dy_state, k_metric, y_weights)
    return horiz + wall_normal


# ── Flow state initialization ───────────────────────────────────


def init_state() -> Array:
    """The ``start_from_laminar`` state: zero spectral perturbation.

    Snapshot resume and the in-process random / localized-rolls modes
    are dispatched in ``__main__``; this is called only for the
    laminar start (the perturbation about the base flow is zero).
    """
    return zero_coupling()


# ── Stepper factory ─────────────────────────────────────────────


def build_wall_bounded_stepper(
    get_rhs_fn: Callable,
    predict_fn: Callable,
    correct_fn: Callable,
    norm_fn: Callable,
    fourier: object,
    flow: object,
    get_rhs_measured_fn: Callable,
    l_bf_fn: Callable | None = None,
    *,
    dt_leaves_fn: Callable,
) -> tuple[
    Callable[[], Array],
    Callable[[Array], tuple[Array, Array, Array, dict[str, Array]]],
    Callable[
        [Array], tuple[Array, Array, Array, dict[str, Array], dict[str, Array]]
    ],
    Callable[
        [Array, Array], tuple[Array, Array, Array, Array, dict[str, Array]]
    ],
    Callable[
        [Array, Array],
        tuple[Array, Array, Array, Array, dict[str, Array], dict[str, Array]],
    ],
    Callable[[float], None],
    Callable[[], None],
]:
    r"""Build time-stepping functions for a wall-bounded flow.

    Returns ``(init_state_bound, predict_and_fully_correct,
    predict_and_fully_correct_measured, step_cnab2,
    step_cnab2_measured, set_dt, reset_ab2_kappa)`` with the
    *fourier* and *flow* singletons already bound.  ``step_cnab2``
    and ``step_cnab2_measured`` are the CN/AB2 scheme
    (``step.scheme == "cnab2"``); ``set_dt`` / ``reset_ab2_kappa``
    are the adaptive-dt hooks (``step.adaptive``).

    Parameters
    ----------
    get_rhs_fn, predict_fn, correct_fn, norm_fn:
        Geometry-specific callables passed to
        :func:`~dnsjax.timestep.make_stepper`.
    fourier:
        Geometry-specific ``Fourier`` singleton.
    flow:
        Geometry-specific flow dataclass instance.
    get_rhs_measured_fn:
        Measured RHS variant (returns the RHS plus a dict of
        physical-space measurements; see
        :mod:`dnsjax.measurements`).
    l_bf_fn:
        FFT-free linear coupling ``state -> L_bf`` (the geometry's
        ``_l_bf``: the base-flow coupling, the moving-frame term and,
        under ``step.implicit_mean_coupling``, the instantaneous
        mean-flow coupling), treated implicitly by the CN/AB2 scheme so
        that neither the base flow's nor the mean flow's advective CFL
        bounds the time step.  Passed through to
        :func:`~dnsjax.timestep.make_stepper`.
    dt_leaves_fn:
        The geometry's pure ``(dt, fourier, flow) -> {name: leaf}``
        rebuild of every ``dt``-dependent flow leaf (each geometry's
        ``_build_dt_leaves``); jitted here and driven by ``set_dt``.

    Notes
    -----
    ``set_dt(new_dt)`` runs the jitted leaf rebuild on device (a few
    implicit solves, no FFTs) and assigns the returned leaves onto
    the *flow* singleton in place -- the stepper closures bind the
    instance and pytree flattening reads the current attributes on
    every call, so the change is visible to the next step with **no**
    recompilation (identical shapes/dtypes/shardings).  It also sets
    ``flow.ab2_kappa`` to the step ratio
    `$\kappa = \Delta t_{new}/\Delta t_{old}$` for the *next* CN/AB2
    step; the caller resets it to 1 with ``reset_ab2_kappa()`` after
    exactly one step at the new ``dt``.  The rebuild donates nothing
    (rare path): old and new factors briefly coexist, the same
    transient class as the setup peak.
    """

    def _step_scales(fourier_: object, flow_: object) -> tuple:
        """Live ``(dt, kappa)`` from the flow leaves (adaptive dt)."""
        return flow_.dt, flow_.ab2_kappa

    (
        _predict_and_fully_correct_jit,
        _predict_and_fully_correct_measured_jit,
        _step_cnab2_jit,
        _step_cnab2_measured_jit,
    ) = make_stepper(
        get_rhs_fn,
        predict_fn,
        correct_fn,
        norm_fn,
        get_rhs_measured_fn,
        l_bf_fn,
        step_scales_fn=_step_scales,
    )

    def predict_and_fully_correct(
        state: Array,
    ) -> tuple[Array, Array, Array, dict[str, Array]]:
        """Fused predict + corrector loop with bound singletons.

        Returns ``(state, error, num_c, aux)``; *aux* carries the
        converged corrector's own diagnostics -- for a wall-bounded
        flow, the mean-mode driving it applied (see ``correct_fn`` in
        ``timestep.py``), empty when it applies none."""
        return _predict_and_fully_correct_jit(state, fourier, flow)

    def predict_and_fully_correct_measured(
        state: Array,
    ) -> tuple[Array, Array, Array, dict[str, Array], dict[str, Array]]:
        """Fused step + physical-space measurements (at `$u^n$`)."""
        return _predict_and_fully_correct_measured_jit(state, fourier, flow)

    def step_cnab2(
        state: Array, carry: Array
    ) -> tuple[Array, Array, Array, Array, dict[str, Array]]:
        """One CN/AB2 step with bound singletons.

        Returns ``(state_next, carry, error, num_c, aux)``; feed ``carry``
        back unchanged.  ``error``/``num_c`` are the FFT-free base-flow
        coupling corrector's, and ``aux`` its converged diagnostics
        (see ``step_cnab2`` in ``timestep.py``)."""
        return _step_cnab2_jit(state, carry, fourier, flow)

    def step_cnab2_measured(
        state: Array, carry: Array
    ) -> tuple[Array, Array, Array, Array, dict[str, Array], dict[str, Array]]:
        """CN/AB2 step + physical-space measurements (at `$u^n$`)."""
        return _step_cnab2_measured_jit(state, carry, fourier, flow)

    def init_state_bound() -> Array:
        """Initialize the flow state."""
        return init_state()

    _dt_leaves_jit = jax.jit(dt_leaves_fn)
    _dt_box = [float(params.step.dt)]

    def set_dt(new_dt: float) -> None:
        """Switch the live time step to *new_dt* (adaptive dt).

        The jitted on-device leaf rebuild, assigned in place, and
        ``ab2_kappa = new_dt / dt_prev`` of the builder's Notes; no
        stepper recompiles.
        """
        kappa = new_dt / _dt_box[0]
        leaves = _dt_leaves_jit(
            jnp.asarray(new_dt, dtype=sharding.float_type), fourier, flow
        )
        for name, val in leaves.items():
            setattr(flow, name, val)
        flow.ab2_kappa = jnp.asarray(kappa, dtype=sharding.float_type)
        _dt_box[0] = new_dt

    def reset_ab2_kappa() -> None:
        """Reset the AB2 step ratio to 1 (one step after ``set_dt``)."""
        flow.ab2_kappa = jnp.ones((), dtype=sharding.float_type)

    return (
        init_state_bound,
        predict_and_fully_correct,
        predict_and_fully_correct_measured,
        step_cnab2,
        step_cnab2_measured,
        set_dt,
        reset_ab2_kappa,
    )
