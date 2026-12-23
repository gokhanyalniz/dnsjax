r"""Simulation parameter management via Pydantic models and TOML files.

Configuration is layered, lowest priority first: hard-coded defaults ->
parameters embedded in a resumed snapshot (:func:`read_snapshot_params`)
-> ``parameters.toml`` (if present) -> command-line arguments.  The
snapshot layer is skipped for the ``[dist]`` fields, the launch's own
settings, and for ``res.double_precision`` (between them, what must be
known to configure JAX *before* the snapshot is read), for the
resume-decision fields ``init.snapshot`` / ``init.force_resume``
(recorded for lineage, never inherited) and for the execution-only
``[solver]`` section
(:func:`read_snapshot_params`); those come only from defaults / TOML /
CLI.  The global singletons ``params`` and ``derived_params`` are
mutated in place by :func:`update_parameters`, and ``padded_res`` by
:meth:`PaddedResolution.set_padded_resolution`, so that every module
sees the same state.

Design notes
------------
**Choosing the device grid.**  The ``np1`` exchange moves 2.654 MB per
device per forward+inverse pair at ``64 x 144 x 144`` on four devices,
against ``np0``'s 1.769 MB.  On CPU, measured at four and eight ranks,
the per-exchange cost dominates the volume: a 2D grid costs 9 to 19 %
against the best 1D one, while the `$3/2$` volume difference between
the two 1D grids is worth some 18 % of the transform pair itself but
only a few percent of the step around it (the transforms being roughly
half of it).  On ARCHER2 (node hardware: ``docs/scaling.md``, "Strong
scaling on ARCHER2"; 128 ranks per node, Cray MPICH) at
``1280 x 383 x 384`` the fastest grid on 1, 2 and 4 nodes was
``(128, n)`` -- the largest ``np0`` dividing the rank count that pads
the 383 wall-normal points by only the one point any split of them
needs, the rest on ``np1``, whose groups of ``n`` consecutive ranks
still fall inside a node -- and the node-aligned ``(n, 128)`` the
slowest that fit, 25 % behind on two nodes and 22 to 25 % on four (one
node: ``(2, 64)`` 30 % behind ``(128, 1)``).  ``(128, n)`` kept its
lead to 32 nodes, the runner-up ``(64, 2n)`` 2 to 8 % behind from 2
to 16 nodes and behind every 32-node ``(128, n)`` run but one outlier
(``docs/scaling.md``), and ``(1, 256)`` did not fit in two nodes'
memory.

**Memory per exchange partner.**  Besides its share of the problem's
arrays, a rank holds memory that grows with the number of ranks it
exchanges with, `$p = n_{p0} + n_{p1} - 2$` (the other members of its
``np0`` and ``np1`` groups).  On ARCHER2 (node hardware:
``docs/scaling.md``, "Strong scaling on ARCHER2"; 128 ranks per node,
Cray MPICH through MPItrampoline) the per-node peaks of the
``1280 x 383 x 384`` runs on 8 to 64 nodes -- 14 runs of ``(128, n)``
and ``(64, 2n)``, 78 to 190 partners, shared pages counted once --
fit `$0.47 + 3.42 \times 10^{-3}\,p$` GiB per rank plus the problem's
93.5 GiB spread over the ranks, to 0.01 GiB per rank: 3.4 MiB per
partner.  At equal node count, hence equal data per rank, the two
grids differ by 3.1 to 3.4 MiB per partner.  On one node, where every
partner is on the node, the factorizations of 128 ranks give 2.9 MiB
per partner over 22 to 127 partners, and a grid and its transpose agree
(``(8, 16)`` and ``(16, 8)`` to 0.1 GiB per node, ``(2, 64)`` and
``(64, 2)`` to 1.2), where a layout effect would not, ``np1`` carrying
the oversampled axis.  Cray MPICH's own allocations do not account for
it (at most 14 MB per process from 8 to 32 nodes); the cause is not
identified.  At a given device count `$P$` the partner count is least
on the square grid, `$n_{p0} = n_{p1} = \sqrt{P}$`, and at 128 ranks per
node it is at least `$2\sqrt{128 N} - 2$` on `$N$` nodes: if the growth
continued past the 190 partners measured, the footprint alone would
fill a 222 GiB node near 380 partners, as ``(128, 256)`` on 256 nodes
has (382).

**One thread per rank.**  The rule is a design decision, and
measurement only checks that nothing argues against it.  Plane Couette
``64 x 48 x 64``, 30 steps: 2 ranks take 5.2 s at 1 thread against
5.1 s at 8, and 4 ranks 3.2 s at 1 thread against 3.7 s at 4; the same
case at 1 rank runs 17.3 / 18.1 s/t at 1 thread against 17.6 / 18.0 at
16 (interleaved, on a 16-core machine).  Threads buy nothing at a
realistic per-rank block size and can cost, and a faster threaded arm
would not change the rule, so it is not re-measured.

**Consistent influence matrix (``res.consistent_imm``).**  The
primitive influence-matrix method's continuity argument
(Kleiser-Schumann; Canuto, Hussaini, Quarteroni & Zang 1988, sec. 7.3)
is derived for *continuous* differentiation operators.  Two discrete
identities have to hold for the stepped state's divergence to vanish,
`$\nabla\cdot\nabla = L_k$` (that is, `$D_1 D_1 = D_2$`) and
`$[D_1, D_2] = 0$`; independent Fornberg fits satisfy neither, and
replacing the momentum wall rows by Dirichlet rows leaves an
unaccounted residual that the divergence's own `$D_1$` spreads into
the interior.  So a state the legacy path steps carries a
truncation-level discrete divergence, amplified at the walls: it
converges under refinement (*Efficacy* below) and is physically inert
for resolved fields, but it is not zero.

The default -- one mechanism in all three geometries -- advances the
**wall-normal velocity and vorticity** instead of the three velocity
components and *reconstructs* the tangential pair from them.
Continuity is then an algebraic identity, exact at every row including
the walls, for any operator, grid or axis fit, and the pressure is
eliminated discretely, never formed.  `$D_1$` and `$D_2$`
stay individually Fornberg-fit and the band stays at ``fd_order``.
The wall-normal-velocity equation is the pressure-eliminated
fourth-order one, integrated as two second-order banded solves that
commute exactly (Kim, Moin & Moser 1987), so no fourth-order operator
is assembled anywhere.  Tangential no-slip is not imposed but
*emerges* from the reconstruction, so the tangential wall values
become a live diagnostic of influence-matrix health.

Per geometry: **Cartesian** advances `$(v, \omega_y)$`, four per-mode
banded solves down to three.  **Annular** advances the
`$(u_r, \omega_r)$` pair, whose two slots share one Helmholtz operator
(`$m_{\mathrm{eff}}^2 = m^2+1$`, the spin-block diagonal): four solves
down to three, four band families down to three, `$u_\pm$` unchanged.
**Pipe** the same, except that the pair's `$-2im/r^2$` spin coupling
cannot be lagged near the axis (it diverges: measured contraction 1.13
on the plain-`$r$` fit, 19.1 on the retired `$x = r^2$` axis fit), so
the **spin quad** `$(\Phi_\pm, \omega_\pm)$` is advanced through the
existing `$H_{k,\pm}$` families, which diagonalize that coupling
exactly: five solves over three band families, with only the quad's
two free wall differences taken from the corrector iterate (four wall
values against two conditions is what the exact diagonalization
costs).  No geometry changes what it observes: the evolved scalars are
re-derived from the carried velocity at the top of each corrector pass
and reconstructed away at its exit, so snapshots, extension streams,
diagnostics, the analysis package and resume see the same physical
state under both formulations.  The one internal exception is the
pipe family, which also carries the quad's two difference halves: the
velocity does not determine them, and re-deriving them made it first
order in time at coarse radial resolution (trailing solver-basis slots
plus an optional snapshot member, ``outs.snapshot_embed_carry``).  The
price is two wall rows per mode (the influence coefficients cannot be
carried), a bounded truncation-level substitute whose argument and
measurement ``cartesian._imm_iteration_vw`` carries.  Construction
and boundary conditions: the ``cartesian._imm_iteration`` (shared
record), ``annular._imm_iteration_vw`` (cylindrical algebra) and
``_cylindrical_stepping._imm_iteration_vw`` (the quad) docstrings; the
retired routes in full: the ``cartesian`` Design notes.

*Efficacy.*  Measured at ``fd_order = 8``, one step from a random IC,
seed 7 (ten steps from an axis-regular rolls IC on the pipe;
``tests/test_imm_continuity.py``), the stepped-state relative
divergence, legacy -> default:

==============  ===================  ===================
flow            ``ny = 25``          ``ny = 97``
==============  ===================  ===================
plane-couette   2.4e-2 -> 2.7e-16    3.3e-4 -> 1.8e-15
taylor-couette  6.8e-2 -> 5.0e-16    5.6e-4 -> 2.1e-15
pipe            1.3e-2 -> 1.2e-15    1.3e-5 -> 9.4e-15
==============  ===================  ===================

Round-off everywhere, following no `$h^p$` law at all (the mild growth
with `$N_y$` is the longer `$D_1$` dot product, not truncation),
because continuity here is an identity rather than something a solve
delivers -- which is why every default-formulation bound is asserted
at every ``--ny``.  These replace the operator-identity route's floors
(4.2e-14 Cartesian, 8.0e-6 annular, 5.6e-5 pipe), each set by a
commutator that route could not remove.  The wall-bounded *temporal*
order is restored too: from a relaxed state, plane-Couette
iterative-CN self-convergence goes from ``1.3e-2`` (``dt = 0.01``) at
order ~0.4-0.7 on the legacy path to ``6.3e-6`` at order 2 on the
default, and Taylor-Couette and the pipe likewise (the divergence
residual was the dominant projection-splitting error), pinned by
``tests/test_temporal_order.py``.

*Price.*  Exact continuity is bought by *not* imposing the tangential
momentum combination, so what continuity gains, that equation loses.
The two schemes' answers from one random IC differ at truncation
level and converge under refinement with **no plateau** (the signature
that would mean a formulation error rather than a truncation one).  The
``CHI-MOM`` figure ``tests/test_imm_continuity.py`` prints, an upper
bound on that difference in momentum units, is ``1.6e-2`` at
``ny = 25`` and ``3.3e-4`` at ``ny = 97``.  Nothing reads the residual
back -- the difference from the rejected projection below -- so it
neither accumulates nor re-excites.  The stepped energy budget closes
as tight or tighter on the default (``tests/test_energy_budget.py``:
plane Couette ``2.6e-3`` against the legacy path's ``4.1e-3``, plane
Poiseuille ``3.6e-4`` against ``6.2e-4``, Taylor-Couette and the pipe
within 4 %).  Per Cartesian mode the pressure's discrete work is

.. math::
    \langle \mathbf{u}, G_h p\rangle = -\langle \nabla_h\cdot
    \mathbf{u}, p\rangle + \mathrm{Re}\, v^H \left(W D_1 + D_1^T W
    \right) p ,

so on an exactly solenoidal field only the closure defect of `$D_1$`
against the quadrature weights `$W$` is left (the cylindrical forms
carry the radial weights).  There is no operator price (same `$D_1$`,
same direct-fit `$D_2$`, same band) and operator storage *drops*;
against that, `$L(Lv)$` is applied in the explicit half, and
the reconstruction's `$1/k^2$` (`$1/(k_z^2 + m^2/r^2)$` in the
cylindrical geometries) amplifies the gravest mode by `$1/k_{\min}$`
(`$O(1-10)$` for typical boxes).

*Rejected alternatives* -- operator-side identities
(`$D_2 := D_1 D_1$` with a boundary closure), commutator cancellation,
the state-side tangential projection, an `$\omega_y$` solve beside the
`$(v, p)$` influence matrix, and an exactly decoupled annular pair --
are recorded with their measurements in the ``cartesian`` Design notes
("Routes tried and retired") and the ``annular`` ones ("Decoupling the
pair").

*Step cost.*  The per-mode banded solve count goes 4 -> 3 on the
Cartesian and annular families and 4 -> **5** on the pipe, the one
place the default costs throughput (~+6 % per step: its axis forces
the exact spin-quad diagonalization, doubling the evolved scalars
against only two wall conditions --
``_cylindrical_stepping._imm_iteration_vw``).  Against that, the
corrector contracts in fewer iterations.  Measured as a *paired* run
(one configuration, one backend, the formulation the only difference),
the pipe's ``c/it`` drops ``1.00 -> 0.10`` and Taylor-Couette's
``0.09 -> 0.00``, because the reconstruction removes the projection
error the corrector was working against (consistent with Kleiser's
report, via CHQZ p. 220, of *lower* time-step stability limits when
the tau correction is omitted).  ``tests/test_random_smoke.py``
does not reprint those: its ``*-legacy-imm`` entries deliberately run
a different ``Re``, box and resolution from their default
counterparts, so the ``c/it`` values it prints side by side are not a
controlled pair.  One configuration on one backend either way: the net
speed-up is a bonus, not a guarantee.

**The split corrector stays opt-in.**  At realistic ``dt`` the
unsplit corrector converges in ~1-2 iterations for *every* flow
(measured, a total-field Dean flow and a high-Wi viscoelastic one
included: unsplit ``c`` stays 2-3, far from the cap, at
``dt = 0.01``), so it is both correct and faster -- the split measured
a few % slower at production sizes on GPU, up to tens of % on small
problems.  The split pays off only once ``dt`` is pushed far enough
that the unsplit corrector approaches ``max_corrector_iterations``:
Dean at ``dt = 0.15``, an unrealistically large step, where the
unsplit corrector hits the cap (``c = 10``) and fails while the split
converges it FFT-free.

**Where the cnab2 step bound binds.**  On the pipe, the rigged-CGL
radial grid raises the admissible cnab2 ``dt`` from ``dt* ~ 0.0125``
to ``0.0175`` at ``32^3``, ``Re = 1800``, while ``iterative-cn`` rides
``CFL_th ~ 1.5-2`` there at growing corrector cost.  Counter-rotating
Taylor-Couette needs a ``dt`` ~8x smaller; at coarser resolution the
induced corrector stress can trip the fallback into rescuing single
steps (``ny = 32`` completes via fallbacks, while ``ny = 48`` diverges
with the corrector still converged).

**Implicit mean-flow coupling.**  Decisive for a total-field Dean
flow: at ``nz = 64``, ``dt = 0.15`` (mean-flow ``CFL_th ~ 0.5``)
the coupling off NaNs by ``t ~ 4`` while the coupling on runs clean,
matching ``iterative-cn`` at ~4 FFT-free Picard iterations per step
against its ~4 FFT evaluations.  Neutral where the limit is
fluctuation-driven (the pipe near the axis), and only mildly slowing the
counter-rotating Taylor-Couette blow-up.

**The default implicitness.**  Measured on the solver's own one-step
propagator (pipe, ``Re = 1``, ``dt = 0.01``, ``fd_order = 4``), the
trapezoidal rule's ``1 - |mu|`` is ``6.3e-4`` at ``nr = 32``,
``3.8e-5`` at ``nr = 64`` and ``1.5e-5`` at ``Re = 100`` /
``nr = 256``, following the formula to four digits in ``dt`` and *c*;
the same mode appears in plane Couette and Taylor-Couette and on the
legacy ``res.consistent_imm = False`` path.  At the default
``c = 0.5001`` it is ``1.0e-3`` at ``nr = 32`` and ``4.4e-4`` at
``nr = 64``, 11x the trapezoidal value there, the gap widening with
every refinement.  In the ``tests/test_temporal_order.py``
configuration the first-order coefficient ``B`` is 1.3 (pipe) and 0.33
(plane Couette), so at the default it stays below the second-order
error for ``dt`` above ~5e-4: the measured errors are within 10 % of
the trapezoidal rule's (smaller, in fact) at ``dt = 0.01 ... 0.0025``,
orders 2.04-2.16, which that study guards.  ``c = 0.501`` buys a ten
times firmer floor for a ten times larger first-order term, which
overtakes the second-order error below ``dt`` ~ 3e-3 to 5e-3;
``c = 0.51`` is first order over the whole practical range (errors
2-20x the trapezoidal rule's).

**The azimuthal wedge is resolved, not decimated.**  The FFT is purely
index-based and never sees `$\theta$`, so it maps mode index `$j$` to
grid index `$p$` and returns one period of the field it was handed.
Every retained harmonic being a multiple of ``m0``, that period *is*
the wedge: the ``nz`` (dealiased ``nz_padded``) points span
`$[0, 2\pi/m_0)$` at spacing ``lz/nz``, ``m0`` times *finer* than the
full circle at the same ``nz``, exactly what resolving ``m0`` times
higher wavenumbers requires.  Equivalently the code solves in
`$\phi = m_0 \theta \in [0, 2\pi)$`, with ``m0`` entering only where a
physical wavenumber (``Fourier.m``) or length (``lz``) is needed, and
every ``geo.lz`` consumer follows automatically (the CFL azimuthal
spacing ``nz/lz``, the random-field and localized-rolls generators,
the ``analysis._core`` lengths).  Pinned end to end by the
``wedge_nonlinear`` case in ``tests/test_wedge.py``: a wedge
decimated over the full azimuth would evaluate the pseudo-spectral
product on an ``m0``-times too coarse grid and fail it outright.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from importlib.metadata import entry_points
from math import cos, pi, sin
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, create_model
from pydantic.fields import FieldInfo

from .flow_spec import UNSET

# The flow registry aggregates the per-flow parameter specs (the
# core's ``flows/*/specs/`` and the plugins') into the system list and
# geometry groupings (consumers import the groupings from
# ``flows.registry`` directly).  Import direction is strictly
# ``parameters -> flows.registry -> flows.*.specs -> flow_spec`` (the
# spec hooks receive ``params``/``derived_params`` as arguments), so
# no cycle exists.
from .flows.registry import (
    GLOBAL_FIELDS,
    SPECS,
    periodic_systems,
    spec_for,
    walled_systems,
)

ns_to_s: float = 10 ** (-9)  # nanoseconds to seconds


class Distribution(BaseModel):
    r"""Device distribution and backend platform.

    The total device count is ``np0 * np1``; both default to 1 (single
    device).

    Double parallelization
    ----------------------
    ``np0`` splits the wall-normal axis (`$y$` / `$r$`) in physical
    space and the spanwise-wavenumber axis (`$k_z$` / `$m$`) in
    spectral space, ``np1`` the spanwise axis (`$z$`) and the
    streamwise-wavenumber axis (`$k_x$`); at ``np0 == 1`` (default)
    only `$k_x$` / `$z$` are distributed.  The mesh and the layouts:
    :mod:`dnsjax.sharding` ("Two-axis decomposition").

    Divisibility
    ------------
    No divisibility requirements: every axis a mesh direction splits is
    auto-padded, and each adjustment is reported by a startup diagnostic
    (padding costs FFT and solve work, so it is never silent).  The
    spectral `$k_z$` / `$k_x$` axes are zero-padded to the next multiple
    of ``np0`` / ``np1``; for wall-bounded flows the physical `$y$` axis
    is likewise zero-padded (stripped after the `$y \leftrightarrow k_z$`
    reshard); the padded physical sizes -- ``nz_padded`` (split by
    ``np1``) and, for periodic flows, ``ny_padded`` (split by
    ``np0``) -- are rounded up to the next FFT-friendly (7-smooth)
    multiple (:func:`round_up_padded_smooth`; marginally more
    oversampling, physically neutral).  Divisible, smooth-padding sizes
    avoid the padding overhead entirely.  CGL grids traditionally use
    ``ny = 2^k + 1`` (``N + 1`` collocation points for ``N`` Chebyshev
    polynomials), but any ``ny >= 2`` is valid: the code uses finite
    differences, not spectral Chebyshev transforms, and the
    Clenshaw--Curtis quadrature handles both even and odd ``ny``.

    Choosing the grid
    -----------------
    The two exchanges are not equivalent.  The ``np1`` one
    (`$z \leftrightarrow k_x$`) runs while the array still carries the
    **oversampled** spanwise extent, the ``np0`` one
    (`$y \leftrightarrow k_z$`) after the truncation to stored modes,
    so at the default oversampling ``np1`` moves `$3/2$` as many bytes.
    And a second grid axis does not divide the first exchange more
    finely, it **adds** a second one: one all-to-all per transform on a
    1D grid, two on a 2D one, each a synchronization point.  Both the
    count and the volume are readable off the compiled program; the
    measurements behind the rules below are in the Design notes
    ("Choosing the device grid").

    Whatever the device type:

    1. **On one node, stay one-dimensional**, splitting on ``np0`` by
       default -- its exchange carries `$2/3$` of the bytes and its
       mode axis tiles far more coarsely on GPU.  Split on ``np1``
       instead when ``ny`` (``nr``) will not divide the device count
       or is too small for it.
    2. **Across nodes, keep ``np0`` large as well.**  The grid is laid
       out row-major over the devices ordered by node, then id
       (``sharding.device_grid``), so with ``np1`` dividing the devices
       per node the ``np1`` groups fall inside a node, whatever order
       the launcher numbers the ranks in; a multi-node run prints how
       many nodes each group spans.  Aligning the grid with the nodes
       (``np1`` = devices per node, ``np0`` = number of nodes) would
       confine the heavier exchange to the node and leave the network
       ``np0 - 1`` large messages per device in place of the many
       small ones a grid-wide exchange sends, at equal volume
       (`$(N-g)/N^2 = (n-1)/(nN)$` per device, for `$N$` devices in
       `$g$`-device groups on `$n$` nodes).  On CPU that argument
       loses to rule 1's: on ARCHER2 the largest ``np0`` that pads the
       wall-normal points least, the rest on ``np1``, was fastest from
       one node to 32, and the node-aligned grid the slowest that fit
       (the strong scaling to 64 nodes: ``docs/scaling.md``, "Strong
       scaling on ARCHER2").  Splitting on ``np1`` alone across nodes
       is the one arrangement to avoid: it puts the `$3/2$`-sized
       exchange on the network.  Untested across GPU nodes.
    3. **Snapshots** add only the same 1D preference -- a
       one-dimensional grid reshards once per save instead of twice.
       Write granularity does not enter the choice: the reshard trims
       the divisibility padding, so every grid writes one contiguous
       range per component per device (:mod:`dnsjax.snapshot`).

    **On CPU** the mode plane carries no tile round-up (the Pallas
    kernel never runs), so ``np1`` may be taken as far as the mode
    count allows, and one device per process makes ``np0 * np1`` the
    rank count.  There the per-exchange cost dominates its volume,
    which is why the 1D rule is the firm one and the axis a lesser
    trade.  Routing the collectives through MPI rather than
    gloo (below) speeds up every exchange, shifting weight from the
    per-exchange cost back toward volume.  Each rank's memory also
    grows with its exchange partners, ``np0 + np1 - 2``, least on the
    square grid at a given rank count, and on a node full of ranks that
    can decide which grids fit (Design notes: "Memory per exchange
    partner").

    **On GPU** the mode plane is tiled, which makes ``np1`` the
    granular axis: keep ``(nx // 2) / np1`` a multiple of
    ``solver.pallas_block_m1`` (32), where ``(nz - 1) / np0`` need
    only clear ``pallas_block_m0`` (2).  A minimal-box ``nx = 32``
    split four ways leaves four streamwise modes per device, padded to
    32 -- lower the block size, or move the split to ``np0``.  With a
    fast intra-node interconnect and production-sized arrays the
    exchange is likelier limited by volume than by its per-exchange
    cost, and that is the regime where ``np0`` moving `$2/3$` of the
    bytes should tell; comparing the two 1D grids on the target
    machine is then worth one pair of runs.

    What these rules leave open on a given node -- the rank count, the
    grid axis, the Pallas tile, the precision -- is measured there by a
    sweep of one fixed problem over every candidate layout;
    ``docs/scaling.md`` ("Target nodes") gives the starting
    configuration for a two-socket CPU node and a four-GPU one.

    Process topology
    ----------------
    Only a **multi-process** run needs a launcher.  One process starts
    no distributed runtime at all -- there is nothing to coordinate --
    so a run that fits in one is launched directly: no ``mpirun``, no
    coordinator, no site knowledge and no MPI on the machine,
    ``uv run dnsjax ...`` included (``bootstrap._bootstrap_distributed``).
    ``JAX_LOCAL_DEVICE_IDS`` is still honoured there:
    ``bootstrap._apply_local_device_ids`` narrows the devices as
    ``jax.distributed.initialize`` would have.  On CPU one process means
    exactly one device: several CPU devices in one process is
    oversubscription, and asking for it is refused with the
    ``mpirun -np N`` that works.

    ``np0 * np1`` counts *devices*, not processes: the mesh only
    requires ``jax.device_count() == np0 * np1``, so a multi-GPU run may
    be one process per device (the usual ``mpirun``/``srun -n N``
    launch) **or a single process addressing all devices** -- which
    needs no launcher either, since a lone process takes every visible
    GPU.  Under a launcher, that process is instead narrowed to its
    local rank's device unless ``JAX_LOCAL_DEVICE_IDS=0,1,...`` spans
    the GPUs (overrides the SLURM one-device-per-task heuristic), e.g.
    ``srun -n 1 --overlap`` inside a 4-GPU allocation with
    ``JAX_LOCAL_DEVICE_IDS=0,1,2,3 --dist.np0 2 --dist.np1 2``.  Both
    topologies produce identical global meshes, trajectories, and
    snapshots (resume is np-agnostic), and both are validated on real
    multi-GPU hardware (a benchmark of the solve on a multi-GPU node).
    The single-process form avoids cross-process NCCL entirely -- the
    reliable choice on single-node allocations where multi-process
    collectives hang (observed with JAX 0.10.2 and NCCL 2.30 on H100
    nodes: the first execution of a large multi-collective program
    hangs while every small-program collective works).  Multi-node runs
    necessarily remain multi-process; use one task per node spanning
    that node's GPUs.

    In multi-process launches, never narrow per-task GPU visibility
    (SLURM ``--gpus-per-task`` and the like): NCCL's cuMem cross-process
    P2P import requires the peer device to be visible to the importing
    process and fails hard otherwise (``ncclP2pImportShareableBuffer ...
    Cuda failure 101 'invalid device ordinal'``).  Leave every job GPU
    visible to every task and select the per-task device explicitly
    (``JAX_LOCAL_DEVICE_IDS``; JAX's SLURM detection uses
    ``[SLURM_LOCALID]`` by default, which is correct under full
    visibility).

    The ranks find each other from the launcher environment when it
    describes itself fully enough, and otherwise from JAX's own cluster
    detection (SLURM under ``srun``, the cloud environments,
    Open MPI 4).  The layout comes from the MPI implementation
    (``OMPI_COMM_WORLD_*``, or the MPICH/MVAPICH2 equivalents) and the
    coordinator from ``JAX_COORDINATOR_ADDRESS``, else -- in order --
    loopback when every rank is on this node, the launcher's own daemon
    URI, or the queueing system's node list (``PBS_NODEFILE``, the SLURM
    node list, ``LSB_DJOB_HOSTFILE`` / ``LSB_HOSTS``, ``PE_HOSTFILE``).
    That covers Open MPI 5, whose PRRTE launcher dropped the
    ``OMPI_MCA_orte_hnp_uri`` JAX's plugin keys on, and every scheduler
    JAX has no plugin for; a machine matching nothing is one
    ``JAX_COORDINATOR_ADDRESS`` export away, and says so.  The port is
    derived from a per-*launch* identifier so that concurrent runs
    inside one allocation cannot collide on it
    (``JAX_COORDINATOR_PORT`` overrides).  Rank *discovery* only: GPU
    collectives remain NCCL, and ``JAX_LOCAL_DEVICE_IDS`` is honoured
    either way, so the single-process launch above is unaffected.

    The distributed runtime's two timeouts are fields here, at JAX's
    defaults: ``initialization_timeout`` (300 s for every process to
    connect) and ``heartbeat_timeout`` (100 s of silence before a
    process counts as failed and the run stops).  A launch of many
    thousands of processes may need either raised; a longer heartbeat
    timeout also delays the stop after a process has failed.

    Neither ends a run whose processes are all alive but wait for each
    other -- in a collective, or on a filesystem that stopped answering
    -- which would hold its nodes until the job's time limit.
    ``max_stall_time`` does: off unless set, it aborts the run as
    ``TERMINATED`` with exit code 5 once its processes go that long
    without reaching a host sync of the stepping loop, one or many
    processes alike (:mod:`dnsjax.run_status`, "A stalled run").  Like
    every field here it belongs to the launch, and a resume never
    inherits it.

    CPU runs: threads per rank
    --------------------------
    **A CPU run takes one XLA thread per rank.**  Parallelism on CPU
    comes from MPI ranks and from nothing else; an intra-op thread pool
    is not a second axis to tune, and this holds however many devices
    the run has -- a lone process is pinned exactly like a rank of
    sixteen.  ``bootstrap.configure_jax_runtime`` applies it: ``NPROC``
    sizes the pool and is set there with ``setdefault``, so
    ``export NPROC=<n>`` before launching overrides the pin for a
    deliberate experiment; ``--xla_cpu_multi_thread_eigen=false`` rides
    along as a small extra serialization and is applied only while the
    pin is 1.  If a CPU run is device-starved, the answer is more ranks
    (Design notes: "One thread per rank").

    CPU runs under SLURM
    --------------------
    Under SLURM a CPU run is one ``srun`` task per core:
    ``--hint=nomultithread --distribution=block:block`` keeps
    consecutive ranks -- the ``np1`` groups -- on adjacent cores, and
    fewer ranks per node take more cores each (``--cpus-per-task``)
    rather than a cyclic distribution, which would scatter the groups
    (``docs/scaling.md``, "Target nodes").  Such a launch completes
    none of the rank layouts ``bootstrap._launcher_ranks`` reads (Cray
    MPICH's PMI, for one, sets no ``MPI_LOCALRANKID``), so the ranks
    find each other through JAX's own SLURM detection, whose
    coordinator port derives from the job id: concurrent ``srun`` steps
    that share their first node need a distinct
    ``JAX_COORDINATOR_PORT`` each.

    CPU runs: cross-process collectives
    -----------------------------------
    JAX's CPU backend defaults to **gloo** (TCP) for cross-process
    collectives; routing them through MPI instead is faster, and a
    multi-device CPU run is launched under ``mpirun`` by definition --
    it is one process per device.  Such a run therefore selects MPI by
    itself whenever it can (``bootstrap.configure_jax_runtime``), and
    prints which backend it got.  What it needs is the MPItrampoline
    path JAX's MPI collectives dlopen: ``MPITRAMPOLINE_LIB`` pointing at
    an MPIwrapper-built ``libmpiwrapper.so``, or that library on
    ``LD_LIBRARY_PATH``.  Without one the run stays on gloo and says so
    (building the wrapper: ``docs/cpu-collectives.md``); with
    ``JAX_CPU_COLLECTIVES_IMPLEMENTATION`` set, that choice wins
    outright.  By how much MPI wins is a property of the target
    machine's interconnect, so it is worth timing there (one
    measurement: the :mod:`dnsjax.bootstrap` Design notes, "MPI
    collectives on CPU").

    Selecting MPI also turns CPU async dispatch off, and the mesh opens
    its MPI communicators as it is built -- XLA's MPI backend cannot
    take a communicator request from a thread pool, and the failure is
    load-dependent rather than obvious
    (``bootstrap._select_cpu_collectives``,
    ``sharding._warm_communicators``).  The measured gain already
    includes the dispatch cost.  It applies to
    ``JAX_CPU_COLLECTIVES_IMPLEMENTATION=mpi`` as much as to the
    discovered choice: the two reach the same backend.

    The wrapper is looked for per rank, on that rank's own filesystem,
    so it has to be visible identically on every node -- export
    ``MPITRAMPOLINE_LIB`` in the job script rather than relying on a
    path that some nodes may not mount, or a node that cannot see it
    picks gloo while its peers pick MPI and the run hangs.  macOS works
    the same way, the library being a ``.so`` there too
    (``docs/cpu-collectives.md``, "On macOS": building it against
    Homebrew's Open MPI).

    This holds only while XLA is the first thing in the process to
    initialize MPI, which is why the rank bootstrap above reads the
    environment rather than asking an MPI library -- the failures are
    late and obscure, see ``bootstrap._select_cpu_collectives``.
    """

    np0: int = Field(
        ge=1,
        default=1,
        description=(
            "Devices splitting the wall-normal physical axis and the "
            "spanwise/azimuthal spectral axis (np0 * np1 devices total)."
        ),
    )
    np1: int = Field(
        ge=1,
        default=1,
        description=(
            "Devices splitting the spanwise/azimuthal physical axis and "
            "the streamwise/axial spectral axis (np0 * np1 devices "
            "total)."
        ),
    )
    platform: Literal["cpu", "cuda", "rocm", "oneapi", "tpu"] = Field(
        default="cpu", description="JAX backend platform to run on."
    )
    # Passed to ``jax.distributed.initialize`` on every multi-process
    # launch (``bootstrap._bootstrap_distributed``); the defaults are
    # JAX's own, so an unset field changes nothing.
    initialization_timeout: int = Field(
        ge=1,
        default=300,
        description=(
            "Seconds a multi-process run's processes keep trying to "
            "connect to the distributed runtime before giving up."
        ),
    )
    heartbeat_timeout: int = Field(
        ge=1,
        default=100,
        description=(
            "Seconds without a heartbeat after which the distributed "
            "runtime counts a process as failed and stops the run."
        ),
    )
    # Read by both drivers' stepping loops (``RunStatus.watch_stalls``);
    # never inherited from a snapshot (``_SNAPSHOT_SKIP_FIELDS``).
    max_stall_time: timedelta | None = Field(
        default=None,
        gt=timedelta(0),
        description=(
            "Abort the run (TERMINATED, exit code 5) once its processes "
            "go this long without reaching a host sync of the stepping "
            "loop (ISO 8601 duration, e.g. 'PT1H'; unset: off).  Set it "
            "well above the longest interval between host syncs that a "
            "healthy run reports in its closing lines."
        ),
    )


class Physics(BaseModel):
    """Physical parameters: Reynolds number, flow system, dealiasing."""

    re: float = Field(
        gt=0, default=1000, description="Reynolds number of the flow."
    )
    # Taylor-Couette control parameters (system == "taylor-couette").
    # Inner / outer cylinder Reynolds numbers, with gap d = r2 - r1:
    #   re1 = Omega1 * r1_dim * d / nu,  re2 = Omega2 * r2_dim * d / nu.
    # Sign convention: re1 >= 0; re2 may be negative (counter-rotation).
    # Case 1 (inner-driven): re1 > 0  -> Re_ref = re1.
    # Case 2 (outer-driven): re1 == 0, re2 > 0 -> Re_ref = re2.
    # The flow spec's derive hook validates these, sets ``re = Re_ref``
    # and derives the radii and circular-Couette coefficients onto
    # ``derived_params`` (``flows/wall_bounded/specs/_family.py``).
    re1: float | None = Field(
        default=None,
        description=(
            "Inner-cylinder Reynolds number Re_1 = Omega_1 r_1 d / nu "
            "(>= 0 by sign convention)."
        ),
    )
    re2: float | None = Field(
        default=None,
        description=(
            "Outer-cylinder Reynolds number Re_2 = Omega_2 r_2 d / nu "
            "(negative = counter-rotating)."
        ),
    )
    # Default "plane-couette": a wall-bounded flow that integrates
    # cleanly from the default random IC at the default dt.
    system: Literal[*periodic_systems, *walled_systems] = Field(
        default="plane-couette",
        description=(
            "Flow system to integrate; `dnsjax --help <system>` lists "
            "the parameters that apply to it."
        ),
    )
    oversampling_factor: int = Field(
        ge=2,
        default=3,
        description=(
            "Physical-space oversampling for dealiasing: (n+1)/2 grid "
            "points per mode dealias an n-th order nonlinearity "
            "(default 3 = the 3/2 rule)."
        ),
    )
    driving: Literal[
        "constant_pressure_gradient", "constant_bulk_velocity"
    ] = Field(
        default="constant_pressure_gradient",
        description=(
            "Hold either the mean streamwise/axial pressure gradient "
            "or the bulk velocity constant."
        ),
    )
    # Independent of ``driving``; on the annulus the azimuthal mean
    # evolves freely.
    block_mean_spanwise_velocity: bool = Field(
        default=False,
        description=(
            "Zero the mean velocity in the undriven homogeneous "
            "direction (Cartesian: spanwise z; annular: axial z)."
        ),
    )
    # Speed U_grid of the moving frame of reference, translating along
    # the homogeneous "grid" direction: streamwise x (Cartesian) or
    # axial z (cylindrical / annular).  The time derivative becomes
    # d/dt - U_grid d/dx_0, i.e. the *convective-form* frame term
    # +U_grid d/dx_0 u' = i k_0 U_grid u' is added to the RHS,
    # integrated implicitly (inside the iterative-CN corrector; via
    # ``_l_bf`` for CN/AB2); why that form: the ``_base`` Design notes,
    # "The moving frame's convective form".  It de-advects snapshots,
    # improves temporal accuracy, and relaxes the corrector-contraction
    # dt limit (the advecting velocity drops to ``U - U_grid``) --
    # though not cnab2's explicit self-advection CFL, which is set by
    # the frame-invariant ``u' x omega'``.  When ``None`` (default) it
    # resolves to the flow's laminar bulk velocity in the grid direction
    # (1/2 for the pipe, 2/3 for plane Poiseuille, 0 otherwise); see
    # ``update_parameters`` and ``derived_params.u_grid``.  Only
    # meaningful for wall-bounded systems (periodic flows reject it).  A
    # changed ``u_grid`` on resume is trajectory-defining (the stored
    # fields drift between frames).
    u_grid: float | None = Field(
        default=None,
        description=(
            "Speed of the moving frame of reference along the "
            "streamwise/axial grid direction; the default is the "
            "flow's laminar bulk velocity."
        ),
    )


class Geometry(BaseModel):
    r"""Domain size and optional tilt angle for the forcing direction.

    Wall-normal grid selection (precedence order):

    1. ``wall_grid`` (file path): load a custom grid from file.
       A custom grid always overrides dnsjax's grid generation.
    2. ``grid_type``: generate a named grid at startup.
    3. Default (``grid_type`` unset): ``update_parameters`` resolves
       it to a concrete value from the flow spec
       (``FlowSpec.grid_type_default``) -- full CGL (``"cgl"``) for
       the Cartesian / annular families, and for the cylindrical
       family ``"half-cgl"`` under the default ``iterative-cn``
       scheme or ``"rigged-cgl"`` under ``cnab2`` (see below).
       Because the resolved value is concrete, snapshots embed the
       grid they ran and a resume pins it -- the scheme-dependent
       default never silently re-grids an old trajectory.

    Setting both ``wall_grid`` and ``grid_type`` is an error, and each
    family accepts only its own grid names (the per-flow surface and
    ``validate_parameters`` enforce it):

    - Cartesian / annular: ``"cgl"`` (plain Chebyshev-Gauss-Lobatto)
      or ``"tanh"`` (two-sided tanh-stretched, both walls clustered,
      strength ``grid_stretch``).
    - Cylindrical: ``"half-cgl"``, ``"rigged-cgl"``, or
      ``"half-tanh"`` (a one-sided tanh over `$(0, 1]$` clustering
      only at the outer wall -- there is no inner wall, so the
      two-sided ``"tanh"`` name does not apply).

    **Cylindrical radial CGL grids.**  Both keep the ``ny`` outermost
    *positive* points of an auxiliary CGL grid on `$[-1, 1]$`, so the
    near-axis spacing is `$\Delta r \approx \pi/(2 n_y)$` and no
    degree of freedom lives in `$[0, r_0)$` (parity ghosts close the
    FD stencils across the axis; the quadrature covers the segment):

    - ``"rigged-cgl"`` (the ``cnab2`` default): the positive half of
      a `$(2 n_y + 1)$`-point grid.  The odd total's centre point
      falls exactly on the coordinate-singular axis and is dropped,
      so the innermost point sits at `$r_0 \approx \Delta r$`
      (`$= \sin(\pi/(2 n_y))$`).
    - ``"half-cgl"`` (the ``iterative-cn`` default): the positive
      half of a `$2 n_y$`-point grid, staggered so
      `$r_0 \approx \Delta r/2$`
      (`$= \sin(\pi/(2\,(2 n_y - 1)))$`) -- half the rigged value.

    Rationale: the near-axis *azimuthal* advection CFL
    `$\propto 1/r_0$` is a stability artefact of explicit stepping
    evaluated at grid points only, so it relaxes `$\propto r_0$` at a
    truncation-level accuracy cost.  The rigged grid's `$2\times$`
    larger `$r_0$` raises the admissible explicit-``cnab2`` ``dt``
    (by 1.4x, measured: Design notes, "Where the cnab2 step bound
    binds"), which is why it is the ``cnab2`` default; the tighter
    half-CGL axis makes ``cnab2`` blow up at low ``dt`` (near-axis
    explicit instability), so half-CGL is restricted to the
    implicitly-iterated ``iterative-cn`` scheme, which integrates it
    cleanly, gains its finer near-axis resolution, and defaults to
    it.  See ``build_radial_cgl_grid`` in ``cylindrical.py``.
    """

    lx: float = Field(
        gt=0,
        default=4.0,
        description="Streamwise period of the domain.",
    )
    lz: float = Field(
        gt=0,
        default=4.0,
        description="Spanwise period of the domain.",
    )
    tilt_degree: float = Field(
        gt=-180,
        le=180,
        default=0,
        description=(
            "Tilt angle (degrees) of the driving direction within the "
            "homogeneous plane."
        ),
    )
    # Required by the annular flows that read it in their ``derive``.
    eta: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description=(
            "Radius ratio eta = r1/r2 of the annulus (unit gap: "
            "r1 = eta/(1-eta), r2 = 1/(1-eta))."
        ),
    )
    # Azimuthal wedge fundamental wavenumber m0 (annular and cylindrical
    # families only; rejected elsewhere).  The azimuthal domain is the
    # reduced wedge theta in [0, 2*pi/m0), so ``update_parameters``
    # derives lz = 2*pi/m0 and the resolved azimuthal wavenumbers are the
    # multiples m = m0 * {0, 1, ..., nz/2-1, -(nz/2-1), ..., -1}.  m0 > 1
    # restricts the simulation to the m0-periodic subspace (invariant
    # under the dynamics), cutting azimuthal cost/memory by a factor m0
    # at fixed nz: the same physical azimuthal resolution as a full
    # circle with m0*nz modes.  Default 1 (full circle).  A changed m0 on
    # resume is trajectory-defining (geo section).  In physical space the
    # wedge is fully resolved, not decimated (Design notes: "The
    # azimuthal wedge is resolved, not decimated").
    m0: int = Field(
        ge=1,
        default=1,
        description=(
            "Azimuthal wedge fundamental wavenumber: simulate the "
            "m0-periodic wedge theta in [0, 2*pi/m0) (1 = full "
            "circle), cutting azimuthal cost/memory by m0 at fixed "
            "resolution."
        ),
    )
    wall_grid: Path | None = Field(
        default=None,
        description=(
            "File with a custom wall-normal grid (one point per "
            "line, wall first); overrides grid_type."
        ),
    )
    grid_type: (
        Literal["cgl", "tanh", "half-cgl", "rigged-cgl", "half-tanh"] | None
    ) = Field(
        default=None,
        description=(
            "Named wall-normal grid; unset resolves to the flow's "
            "default.  Cartesian/annular: 'cgl', 'tanh'; cylindrical: "
            "'half-cgl', 'rigged-cgl', 'half-tanh'."
        ),
    )
    grid_stretch: float = Field(
        gt=0,
        default=1.5,
        description=(
            "Stretching of the tanh grids (larger = stronger wall "
            "clustering); tanh grids only."
        ),
    )


class Resolution(BaseModel):
    """Grid resolution (number of Fourier modes before dealiasing)."""

    nx: int = Field(
        ge=1,
        default=128,
        description=(
            "Streamwise Fourier modes (= physical grid points before "
            "dealiasing)."
        ),
    )
    ny: int = Field(
        ge=1,
        default=128,
        description=(
            "Wall-normal grid points (wall-bounded) or shear-direction "
            "Fourier modes (periodic box)."
        ),
    )
    nz: int = Field(
        ge=1,
        default=128,
        description=(
            "Spanwise Fourier modes (= physical grid points before "
            "dealiasing)."
        ),
    )
    fd_order: int = Field(
        ge=2,
        default=8,
        description=(
            "Wall-normal finite-difference accuracy order p; "
            "stencils span p+1 points (D1) / p+2 points (D2), "
            "one-sided at the walls, so order p holds everywhere. "
            "openpipeflow's 9-point stencils correspond to "
            "fd_order = 2*i_KL = 8 (its i_KL = 4 is a stencil "
            "half-width, not an accuracy order).  On a tanh or custom "
            "grid of a channel or an annulus, 8 and more can meet a "
            "vanishing pivot, which the startup names; 6 does not, "
            "the pressure operator apart (docs/numerics.md)."
        ),
    )
    # Wall-bounded only (all three families); both formulations, the
    # legacy one's divergence and the measurements: Design notes,
    # "Consistent influence matrix".  ``False`` selects the legacy
    # primitive Kleiser-Schumann `$(v, p)$` scheme (each geometry's
    # ``_<geometry>_primitive_imm.py``): kept, tested and supported, but
    # not recommended.  Two reasons remain to select it: reproducing a
    # trajectory computed before the default moved, and a
    # **deep annulus** (small ``geo.eta``) at tight
    # ``step.corrector_tolerance``, where the `$(u_r, \omega_r)$` pair's
    # Picard-lagged spin partners contract slowly (why that degradation
    # is loud rather than silent: ``annular._imm_iteration_vw``; the
    # measured table: the ``annular`` Design notes).
    consistent_imm: bool = Field(
        default=True,
        description=(
            "Make the influence-matrix projection discretely "
            "consistent (**the default**) by advancing the "
            "wall-normal velocity and vorticity and reconstructing "
            "the tangential components: a stepped state's discrete "
            "divergence is then round-off at any resolution, on the "
            "same operators and with less operator storage -- a "
            "solve fewer in the plane and annular geometries, one "
            "more in the cylindrical -- at the cost of a "
            "truncation-level tangential-momentum residual no solve "
            "reads back.  False selects the legacy primitive (v, p) "
            "Kleiser-Schumann scheme instead, whose stepped state "
            "carries a truncation-level discrete divergence, "
            "amplified at the walls (converging under refinement); "
            "it is kept for reference and is not recommended.  "
            "Trajectory-defining, and inherited from a resumed "
            "snapshot like the resolution -- so a run "
            "continued from a snapshot written before this became "
            "the default stays on the legacy scheme (a clean "
            "continuation, reported in the startup printout) until "
            "the resuming run overrides it explicitly."
        ),
    )
    double_precision: bool = Field(
        default=True,
        description=(
            "Use double precision (float64/complex128); False runs "
            "single precision."
        ),
    )


class Initiation(BaseModel):
    """Initial condition: a snapshot, a random field (default), or laminar.

    Start-mode precedence (resolved in ``__main__.py``): a provided
    ``snapshot`` file (a single-file tar snapshot; see
    :mod:`dnsjax.snapshot`) wins over every in-process mode -- and
    *only* a real snapshot satisfies it: a ``snapshot`` path that is
    not one (a typo, an unrelated file) aborts the run rather than
    falling through to a mode the user did not ask for;
    otherwise ``start_from_laminar`` (the laminar / closed-form base
    state); otherwise ``localized_rolls`` (an in-process deterministic
    localized-spot perturbation, defined for every flow);
    otherwise ``random_field`` -- an in-process random divergence-free
    perturbation, which is **the default**: a run with no snapshot and
    no explicit mode selected starts from a random IC.  The ``random_*``
    knobs feed :func:`dnsjax.ic.random_field.generate_random_state`; the
    ``localized_rolls_*`` knobs feed
    :func:`dnsjax.ic.localized_rolls.generate_localized_rolls`.

    Resume policy: when ``snapshot`` is a dnsjax snapshot, ``it``/``t``/
    ``isnap`` are inherited only when none of the Physics/Geometry/
    Resolution parameters, nor a trajectory-defining extension section,
    was overridden to a value different from the snapshot's (a
    *continuation*, :func:`trajectory_defining_changes`).  Any such
    change starts a NEW trajectory by default (``it = t = isnap = 0``);
    ``force_resume`` keeps the run continuous instead.  A snapshot
    recording a parameter section this installation does not register
    (a plugin's that was in use when it was written) refuses to resume
    unless ``force_resume`` is set, since the section may define the
    trajectory (:func:`unregistered_sections`).

    Seeds (``random_seed`` here, and any an extension section declares)
    default to **unset**, meaning "draw one from the system entropy pool
    at startup"; the drawn value is printed and recorded, and a run that
    needs a seed it cannot draw refuses rather than falling back to a
    fixed one (the contract and its reasons: :mod:`dnsjax.seeding`).
    """

    start_from_laminar: bool = Field(
        default=False,
        description=(
            "Start from the laminar base state (zero perturbation; "
            "total-field flows start on the analytical laminar "
            "profile)."
        ),
    )
    snapshot: Path | None = Field(
        default=None,
        description=(
            "Snapshot file to start/resume from; takes precedence "
            "over every other start mode."
        ),
    )
    t0: float = Field(
        default=0,
        description="Initial simulation time of a fresh start.",
    )
    it0: int = Field(
        default=0,
        description="Initial time-step counter of a fresh start.",
    )
    # Mirrors ``it0``/``t0``: the fresh-start value; a *continuation*
    # resume inherits the resumed file's index + 1 instead.
    isnap0: int = Field(
        ge=0,
        default=0,
        description=(
            "Initial snapshot counter (snapshots are named state{isnap}.tar)."
        ),
    )
    force_resume: bool = Field(
        default=False,
        description=(
            "Continue the resumed trajectory (inherit t/it/isnap) even "
            "when trajectory-defining parameters changed, and resume "
            "without a recorded parameter section nothing installed "
            "here registers; hard resolution/system mismatches still "
            "reject."
        ),
    )
    random_field: bool = Field(
        default=True,
        description=(
            "Start from a random divergence-free perturbation -- the "
            "default start mode when no other mode is selected "
            "(total-field flows add the analytical laminar profile)."
        ),
    )
    random_amplitude: float = Field(
        default=0.1,
        description=("Target L2 norm of the random initial perturbation."),
    )
    # The *horizontal* law only: per-mode energy
    # ``(1 - s)^(2(|k_x| + |k_z|))`` in physical wavenumbers; the
    # wall-normal polynomial-degree law is ``random_wall_smoothness``.
    # The value here seeds a *laminar* state, where large scales trigger
    # transition; a perturbation of a turbulent state wants a much
    # smaller value, below the minimal flow unit, which an entry point
    # making one keeps as its own default.  What ``s`` sets and why the
    # two laws take separate knobs: ``ic/random_field.py``.
    random_smoothness: float = Field(
        gt=0,
        lt=1,
        default=0.4,
        description=(
            "Spectral decay rate of the random perturbation over the "
            "periodic directions (0 < s < 1; larger = smoother, i.e. "
            "a longer correlation length)."
        ),
    )
    # Wall-bounded only (the periodic family has no wall-normal
    # filter): the surface offers it through ``wall_fields()``.
    random_wall_smoothness: float = Field(
        gt=0,
        lt=1,
        default=0.4,
        description=(
            "Wall-normal decay rate of the random perturbation, "
            "weighting the energy of wall-normal polynomial degree j "
            "by (1 - s_wall)^j (0 < s_wall < 1)."
        ),
    )
    # Wall-bounded only, like ``random_wall_smoothness``.  Zero is the
    # single-window behaviour -- one wall window for every mode -- and
    # is the parameter's own limit rather than a sentinel, which is why
    # the knob is this reciprocal and not the wall-distance ratio
    # ``1 / a`` the maths is naturally written in: a layer that sets a
    # field to ``None`` is read as not having set it at all
    # (``update_parameters``), so an optional float could never be
    # switched back off.
    random_wall_confinement: float = Field(
        ge=0,
        default=0.14,
        description=(
            "Scale-dependent narrowing of the random perturbation's "
            "wall window: a mode of wavenumber |k| peaks where the "
            "window equals 1 / (a |k|), so large scales fill the gap "
            "and small ones sit near the wall. Zero gives every mode "
            "the same window."
        ),
    )
    # Unset means "draw one": ``bootstrap.resolve_run_seeds`` draws it
    # at startup, only when this run builds a random IC
    # (:func:`random_ic_selected`), prints it and leaves the concrete
    # value here, so the snapshot records the seed that ran (why not a
    # ``default_factory``: the :mod:`dnsjax.seeding` Design notes).
    random_seed: int | None = Field(
        default=None,
        description=(
            "Seed of the random-IC generator (device-count "
            "independent). Unset: drawn from the system entropy pool "
            "at startup, printed, and recorded in the snapshot."
        ),
    )
    # Cartesian-only, and **off** by default there too: only the
    # Cartesian flows have their (kx, kz) = (0, 0) conservation laws
    # established, so every other flow defers this field, and a default
    # that held for only two of the wall-bounded flows would make the
    # mean mode behave differently per geometry for no user-visible
    # reason.  Off is also the inert value the deferred check in
    # ``validate_parameters`` compares a direct assignment against.
    # The localized-rolls perturbation stays mean-free whatever this is
    # (its (0, 0) content is a cubic in y, which the compatibility
    # conditions annihilate: ``ic/localized_rolls.py``).
    random_mean_flow: bool = Field(
        default=False,
        description=(
            "Also perturb the mean (kx = kz = 0) streamwise/spanwise "
            "profile, conditioned on its conservation laws: an "
            "unchanged mean pressure gradient (= compatibility with "
            "no-slip at both walls), and an unchanged bulk velocity "
            "in each direction whose mean the driving holds."
        ),
    )
    # A compact fixed-physical structure localized in every homogeneous
    # direction (growing a box length adds laminar around the spot);
    # precedence between ``start_from_laminar`` and ``random_field``.
    localized_rolls: bool = Field(
        default=False,
        description=(
            "Start from a deterministic localized-rolls ('turbulent "
            "spot') perturbation."
        ),
    )
    localized_rolls_amplitude: float = Field(
        default=0.1,
        description="Peak |u'| of the localized-rolls perturbation.",
    )
    localized_rolls_width: float = Field(
        default=2.0,
        description=(
            "Physical localization half-width of the rolls (flow units)."
        ),
    )
    localized_rolls_wavelength: float = Field(
        default=4.0,
        description=(
            "Cross-roll spanwise wavelength (flow units; ignored by "
            "the pipe, whose cross-section is the fixed m = +-1 "
            "mode)."
        ),
    )


class Outputs(BaseModel):
    """Output frequency controls (in time-step counts).

    Each optional cadence is off when unset **or 0**, ``0`` being how a
    resume switches off an inherited one (:data:`OFF_CADENCES`).
    """

    # All cadences count time steps taken.
    it_stats: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Steps between stats.dat records; unset or 0 disables the stream."
        ),
    )
    # Measured from the current state at the step's first
    # nonlinear-term evaluation (no extra Fourier transforms).
    it_steps: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Steps between CFL time-step diagnostics in steps.dat; "
            "unset or 0 disables the stream."
        ),
    )
    it_snapshot: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Steps between periodic snapshots; unset or 0 disables them."
        ),
    )
    # Same on-device buffering and file format as ``stats.dat``.
    it_corrector: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Steps between corrector diagnostics (iteration count and "
            "error) in corrector.dat; unset or 0 disables the stream; "
            "requires it_error_check <= it_corrector.  All-zero rows "
            "under triply-periodic cnab2 (no corrector there)."
        ),
    )
    # Between checks the host enqueues steps ahead of the device (JAX
    # async dispatch); corrector divergence is therefore detected up
    # to ``it_error_check`` steps late, each late step bounded by
    # ``max_corrector_iterations`` -- late but never missed, since the
    # check reads the running maximum since the previous one.  1
    # restores a per-step check (and a per-step host-device sync).
    # Also the cadence of the non-finite (NaN/inf) guard on the synced
    # corrector error and perturbation energy (a hit aborts the run
    # with exit code 3; the ``__main__`` module docstring documents the
    # full guard).
    it_error_check: int = Field(
        ge=1,
        default=10,
        description=(
            "Steps between host syncs of the corrector error and "
            "perturbation energy (convergence, laminarization and "
            "non-finite guards); larger = deeper async dispatch but "
            "later detection."
        ),
    )
    nbuffer: int = Field(
        ge=1,
        default=100,
        description=(
            "Rows buffered on device before each diagnostics flush "
            "(stats/steps/corrector and extension streams) to disk."
        ),
    )
    stats_precision: int = Field(
        ge=1,
        le=17,
        default=9,
        description=("Significant digits of the .dat diagnostic streams."),
    )
    # A *minimum* width; a larger ``isnap`` is not truncated.
    snapshot_pad_width: int = Field(
        ge=1,
        default=5,
        description=(
            "Minimum zero-padded width of the snapshot counter in "
            "state{isnap}.tar filenames."
        ),
    )
    # The periodic-snapshot path reuses the ``it_stats`` computation
    # when the iterations coincide, else it computes the stats once.
    snapshot_embed_stats: bool = Field(
        default=True,
        description=(
            "Embed the state's stats into every snapshot "
            "(_dnsjax_stats.json member)."
        ),
    )
    # What the ``carry/`` member holds, what a resume without it does,
    # and its resume rules: :mod:`dnsjax.snapshot`.
    snapshot_embed_carry: bool = Field(
        default=True,
        description=(
            "Embed what the solver carries from step to step beside "
            "the velocity (carry/ member), so that a resume continues "
            "to round-off: under cnab2 the previous step's nonlinear "
            "term, as large as the state itself (a snapshot of twice "
            "the size), and on the pipe two fields more. False saves "
            "the space; a cnab2 resume then takes its first step with "
            "iterative-cn, and the pipe re-derives its two fields."
        ),
    )
    snapshot_save_initial: bool = Field(
        default=True,
        description=(
            "Save the initial condition as a snapshot on a fresh "
            "(non-continuation) start; independent of it_snapshot."
        ),
    )
    snapshot_save_final: bool = Field(
        default=True,
        description=(
            "Save the final state as a snapshot when the run "
            "terminates (skipped when it was already written)."
        ),
    )
    snapshot_write_mode: Literal["concurrent", "serial"] = Field(
        default="concurrent",
        description=(
            "How processes write the shared snapshot tar: "
            "'concurrent' disjoint-range writes (POSIX/parallel "
            "filesystems) or 'serial' rank-ordered writes (NFS-safe)."
        ),
    )


class Lowres(BaseModel):
    r"""Reduced-resolution snapshots, written on a cadence of their own.

    Every ``it_lowres`` steps the run writes
    ``lowres/lowres_{it:010d}.tar``, the stored state at the resolution
    below (and, under ``pressure``, the static pressure), as output, not
    as a checkpoint.  What a file holds and how each axis is reduced:
    :mod:`dnsjax.lowres`.

    Each target defaults to the run's own count, a set one may not
    exceed it, and a Fourier target must be even, like ``res``.  The
    names follow the flow's ``res`` names (``nz`` / ``nr`` /
    ``ntheta`` on the cylindrical and annular flows).  Inherited on
    resume like ``[outs]``, and switched off the same way:
    ``it_lowres = 0`` (a run of another entry point seeded from a
    ``[lowres]`` run's snapshot included).
    """

    it_lowres: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Steps between reduced-resolution snapshots in lowres/; "
            "unset or 0 disables them."
        ),
    )
    nx: int | None = Field(
        default=None,
        ge=2,
        description=(
            "Streamwise Fourier modes the reduced snapshots keep (the "
            "highest dropped); unset = res.nx."
        ),
    )
    ny: int | None = Field(
        default=None,
        ge=2,
        description=(
            "Wall-normal points of the reduced snapshots' grid (same "
            "grid type, interpolated); unset = res.ny."
        ),
    )
    nz: int | None = Field(
        default=None,
        ge=2,
        description=(
            "Spanwise Fourier modes the reduced snapshots keep (the "
            "highest dropped); unset = res.nz."
        ),
    )
    # Off by default everywhere: opt-in on the flows that have the
    # static pressure, and an inert value on those without it (their
    # ``DeferredSpec``).
    pressure: bool = Field(
        default=False,
        description=(
            "Also store the static pressure (not the dynamic one) in "
            "each reduced snapshot, computed at full resolution."
        ),
    )


class TimeStepping(BaseModel):
    r"""Time integration parameters.

    Two schemes (``scheme``), both semi-implicit (implicit viscous term,
    incompressibility by the influence-matrix method) and both
    second-order at ``implicitness = 0.5`` (the
    default 0.5001 adds a first-order term too small to measure at any
    practical ``dt``; see "Why the default implicitness is 0.5001"):

    - ``"iterative-cn"`` (default): Euler predictor + iterative
      Crank-Nicolson corrector (Willis 2017).  Implicitness *c* is
      applied to **both** the viscous *and* the nonlinear term; the
      nonlinear ``c N^{n+1}`` is resolved by the corrector fixed-point
      iteration (the RHS is re-evaluated until the correction converges).
      That iteration bounds ``dt``: it contracts only while
      ``c dt |k . u|`` stays below about 1, ``u`` the advecting velocity
      at the resolved wavenumbers, an advective CFL of order one.  A
      base flow's advection, ``U - U_grid``, sets it near a base-flow CFL
      of 0.7, the same bound as the ``cnab2`` coupling corrector's below
      (measured: the ``dnsjax.timestep`` Design notes, "The cnab2
      fallback"), and the fluctuations' shear can bound it at a lower
      CFL ("Corrector convergence is dt-limited, not CFL-limited").
      Costs ``2 + num_corrector`` RHS/FFT evaluations per step.

      Wall-bounded split corrector (``split_corrector``, opt-in).  The
      iterated RHS contains the *linear* coupling -- the base-flow
      coupling ``L_bf``, the frame term, and (per
      ``implicit_mean_coupling``) ``L_mf`` -- i.e. exactly the FFT-free
      ``_l_bf`` the CN/AB2 scheme makes implicit.  The split corrector
      iterates that part FFT-free: each outer (FFT) iteration freezes
      the pure self-advection ``N_nl = get_rhs - l_bf`` at the last full
      evaluation, converges the coupling by re-evaluating only ``l_bf``
      (matvecs / a mean-mode ``psum``, no transform), then refreshes the
      full RHS once and corrects.  The composite fixed point is the same
      CN equation and the loop always exits on a fresh-RHS correction,
      so trajectories agree within ``corrector_tolerance`` and the
      reported ``num_c`` / ``error`` keep their meaning (extra FFT
      evaluations / last fresh-RHS correction norm) -- ``corrector.dat``
      is comparable across the setting.  It pays off only once ``dt``
      pushes the unsplit corrector toward ``max_corrector_iterations``,
      and is slower otherwise (Design notes: "The split corrector stays
      opt-in").  When enabled: the tail launches an implicit solve only
      while the coupling estimate still moves the state
      (``c dt ||l_bf(u_j) - l_bf(u_{j-1})|| > tol``, a cheap test), so a
      fluctuation-driven iteration adds one ``l_bf`` evaluation and a
      norm, not a solve -- and a step whose first correction already
      meets tolerance costs 2 FFT evaluations either way.  A split
      corrector that fails to reach tolerance automatically redoes the
      step with the unsplit corrector (``lax.cond``, stdout diagnostic),
      pinning the worst case to the unsplit path.  Triply-periodic flows
      have no coupling (``l_bf_fn = None``) and always run unsplit.
    - ``"cnab2"``: Crank-Nicolson viscous (implicitness *c*) + 2nd-order
      Adams-Bashforth nonlinear (explicit
      ``(1 + kappa/2) N^n - (kappa/2) N^{n-1}``, ``kappa`` the step
      ratio ``dt_n / dt_{n-1}``: ``1.5 N^n - 0.5 N^{n-1}`` at constant
      ``dt``; ``make_stepper``'s *step_scales_fn* in ``timestep.py``).
      **One** expensive nonlinear/FFT evaluation per step; the previous
      nonlinear RHS is carried by the main loop, primed while
      ``iterative-cn`` takes the first integration step (``step_cnab2``
      in ``timestep.py``).  Snapshots store that RHS and its ``dt``
      (``outs.snapshot_embed_carry``), so a resume goes on with
      ``cnab2`` and continues the run to round-off.  A resume that
      finds none, or none it may use (:mod:`dnsjax.snapshot`,
      "Solver-carried fields"), starts like a new run: it departs from
      the uninterrupted one by the difference between the two schemes
      over one step.
      Explicit *self-advection*, so ``dt`` is advective-CFL-limited --
      a net win (~3x fewer FFTs) on CFL-limited (turbulent) runs.

      Wall-bounded caveat and coupling corrector.  The nonlinear term
      includes the *linear* base-flow coupling, formed convectively,
      ``L_bf = -(U . grad) u' - (u' . grad) U``: the base flow's
      advection ``-i (k . U) u'`` of every Fourier mode, plus lift-up.
      Explicit, its advective CFL would bound ``dt`` whatever the
      fluctuation amplitude, so wall-bounded cnab2 makes only the
      *self-advection* ``u' x omega'`` explicit (AB2) and treats
      ``L_bf`` implicitly (Crank-Nicolson) via an **FFT-free**
      fixed-point corrector (re-evaluating only the matrix-free
      ``L_bf``), so ``corrector_tolerance`` /
      ``max_corrector_iterations`` **do** apply here.  That corrector is
      a Picard iteration on the same advection, the moving-frame term
      included: it contracts while ``c dt |k . (U - U_grid)|`` stays
      below about 1 at the resolved wavenumbers, a base-flow CFL near
      0.7 (measured: the ``dnsjax.timestep`` Design notes, "The cnab2
      fallback").  A step whose coupling corrector fails to converge
      automatically falls back to a full ``iterative-cn`` step (a
      stdout diagnostic is printed).

      The residual ``dt`` bound is then the ordinary explicit
      self-advection CFL of the *fluctuations* on the clustered grid.
      Where it binds is geometry-specific.  For the **pipe** it
      is the *near-axis azimuthal* advection at the innermost radial
      node ``r_0 ~ pi/(2 ny)`` of the rigged-CGL grid,
      ``CFL_th = dt |u_th(r_0)| nz/(2 pi r_0)``: linear in ``nz`` and in
      the fluctuation amplitude, and a *weak* AB2 imaginary-axis
      instability that needs sustained ``CFL_th >~ 0.5``, so pass/fail
      is trajectory-marginal near the boundary.  The **rigged-CGL**
      grid's ``r_0 ~ Delta r``, twice the half-CGL ``Delta r/2``,
      raises the admissible cnab2 ``dt``; hence the rigged ``cnab2``
      default and half-CGL's restriction to ``iterative-cn`` (the
      ``Geometry`` docstring).  Cartesian flows feel the near-wall
      ``dy ~ 1/N^2`` spacing instead.  A strongly non-normal base flow
      (counter-rotating Taylor-Couette) amplifies the explicit
      self-advection error further into a delayed blow-up needing a
      much smaller ``dt``, while the coupling corrector converges
      throughout, so the fallback typically does not fire.  These are
      inherent explicit-nonlinear limits, not a coupling failure: such
      regimes want ``iterative-cn`` or a smaller ``dt`` (Design notes:
      "Where the cnab2 step bound binds").  Triply-periodic cnab2 has
      none of this (uniform Fourier grid, no implicit coupling): it is
      the plain one-FFT no-corrector explicit-AB2 step.

      ``implicit_mean_coupling`` (wall-bounded, default on; the cnab2
      corrector and the split iterative-cn one -- every FFT-free
      corrector reads ``_l_bf``) additionally folds the coupling with
      the *instantaneous mean flow* --
      ``L_mf = u' x curl(mean u') + (mean u') x omega'``, the coupling
      to the time-varying mean profile ``extract_mean_mode(u')`` in the
      rotational form of the self-advection it is part of -- into the
      implicit coupling term, still FFT-free (the mean mode is a
      ``psum``; each geometry's ``_l_bf`` adds it to the base-flow
      coupling).  The explicit AB2 remainder is then the pure
      fluctuation-fluctuation advection: the mean-flow *distortion*
      (streaks; for a total-field flow the entire evolving mean
      profile, whose ``L_bf`` is otherwise zero) no longer rides the
      explicit term, removing its advective-CFL contribution (decisive
      for a total-field flow at a large ``dt``; Design notes: "Implicit
      mean-flow coupling").  The double-counted mean-mean product is a
      purely wall-normal (radial) profile at the mean mode, absorbed by
      the mean pressure in the projection -- and the AB2/CN split is
      second-order consistent for *any* choice of the implicit
      functional, since the explicit part is always the exact remainder
      ``get_rhs - l_bf``.

    ``implicitness`` *c* is the Crank-Nicolson split weight
    (``c = 0.5`` = second-order trapezoidal): in ``"iterative-cn"`` it
    weights both the viscous *and* the nonlinear term (see the geometry
    ``_imm_iteration``); in ``"cnab2"`` it weights the viscous term (and,
    wall-bounded, the implicit base-flow coupling), while the explicit
    AB2 self-advection is independent of *c*.

    Why the default implicitness is 0.5001
    --------------------------------------
    The trapezoidal rule is A-stable but not L-stable.  A mode of
    viscous eigenvalue `$-\nu\Lambda$` is multiplied per step by
    `$\mu = (1 - (1-c)x)/(1 + cx)$` with `$x = \nu\,\Delta t\,\Lambda$`,
    which at ``c = 0.5`` tends to `$-1 + 4/x$` as the mode stiffens.
    The stiffest discrete viscous modes sit on the first grid points
    off each wall, where `$\Lambda_{\max}$` grows like the fourth
    power of the wall resolution; so at ``c = 0.5`` they flip sign every
    step and lose only `$4/x$` of their amplitude, less on every
    refinement, at lower ``Re`` and at larger ``dt``.  A smooth flow
    barely excites such a mode, but a grid-scale wall residual injected
    every step accumulates in it -- as an iterate residual carried
    across steps can (the ``_cylindrical_stepping`` Design notes).

    Off-centring bounds it: `$|\mu| \to (1-c)/c$` as `$x \to \infty$`,
    so ``1 - |mu|`` stays above about ``4 (c - 1/2)`` at any resolution,
    ``4e-4`` per step at the default.  The price is a first-order error
    ``B (c - 1/2) dt``, which at the default stays below the
    second-order error at any practical ``dt``; ``c = 0.5`` restores
    the exact trapezoidal rule, which the temporal-order studies pin
    (the measurements: Design notes, "The default implicitness").

    Corrector convergence is ``dt``-limited, not CFL-limited
    ------------------------------------------------------------
    The corrector is a fixed-point iteration whose contraction rate
    scales with ``dt``, so a ``corrector failed to converge`` at *low*
    CFL -- the final error barely above ``corrector_tolerance`` --
    means the step is too large to contract within
    ``max_corrector_iterations``, **not** a blow-up: reduce ``dt`` (or
    raise the cap).  The limit is per-flow: a base flow's advection
    sets one (``"iterative-cn"`` above), and the fluctuations' shear,
    which no CFL measures, can set a lower one.  It is not the explicit
    self-advection CFL bounding ``cnab2``; every shipped flow contracts
    at the default ``dt = 0.01`` from its default random IC
    (``tests/test_random_smoke.py``).  ``phys.u_grid`` relaxes it (the
    advecting velocity drops to ``U - U_grid``), but not ``cnab2``'s
    advective CFL (the ``u_grid`` field comment says why).

    Fixed corrector count (``corrector_iterations``)
    ------------------------------------------------
    ``corrector_iterations = 0`` (the default) runs the corrector to
    ``corrector_tolerance`` in a ``lax.while_loop``; ``n > 0`` runs
    **exactly** *n* corrections in a static-trip-count
    ``lax.fori_loop``, which lowers to a ``scan`` and therefore
    reverse-differentiates.  That is the whole reason the knob exists:
    the dynamic trip count is the one construct between a step and
    ``jax.grad`` (the dealiased nonlinear term, the influence-matrix
    pass and the banded LU sweep already differentiate).

    A fixed count is a **different integrator** unless *n* covers what
    the dynamic corrector used, and ``corrector.dat``
    (``outs.it_corrector``) is where that number comes from: its ``c``
    column is the count *beyond* the first correction, so *n* must be
    at least ``max(c) + 1`` over the window of interest.  Three
    consequences, all deliberate:

    - ``max_corrector_iterations`` is inert -- the count is fixed, not
      capped.
    - ``error`` becomes a **diagnostic rather than a verdict**.  The
      main loop no longer ends the run when it exceeds
      ``corrector_tolerance``; a run that finishes above tolerance says
      so in one closing line instead.
    - ``cnab2``'s automatic redo of a non-contracting step with
      ``iterative-cn`` is dropped, since its ``error > tol`` test no
      longer means what it means under the dynamic loop (and it would
      trace a second corrector into the differentiated graph).

    Refused together with ``split_corrector``, whose FFT-free coupling
    tail is a second dynamic loop.  ``adaptive`` is *not* refused --
    its operator rebuild is host-side, outside the differentiated step
    -- but a swept ``dt`` changes the step being differentiated, which
    is rarely what a gradient is wanted for.

    Adaptive CFL time stepping (``adaptive``)
    -----------------------------------------
    With ``adaptive = True`` the main loop re-selects ``dt`` from the
    measured total CFL every ``cfl_cadence`` steps (a one-scalar host
    sync, the same stall class as ``outs.it_error_check``).  The
    controller (:mod:`dnsjax.adaptive`) proposes
    `$\Delta t \, \mathrm{CFL}_{\mathrm{target}} / \mathrm{CFL}$`,
    caps it by ``dt_max`` and the per-evaluation growth ratio
    ``dt_max_change``, floors it by ``dt_min`` and the shrink ratio
    ``dt_min_change`` (``0`` = uncapped shrink, the safe default),
    and accepts only when the result moves ``dt`` by more than the
    relative deadband ``dt_threshold`` (suppressing rebuild churn
    from CFL noise).  An accepted change rebuilds the
    ``dt``-dependent implicit-operator / IMM pytree leaves on device
    (the flow module's ``set_dt``: a jitted rebuild costing a few
    implicit solves -- no FFTs, no stepper recompilation) and, under
    ``cnab2``, weights the next AB2 step with
    `$\kappa = \Delta t_n / \Delta t_{n-1}$` (variable-step AB2; see
    ``make_stepper`` in ``timestep.py``).  ``params.step.dt`` tracks
    the live value: every snapshot embeds it, so a resume continues
    at the adapted ``dt`` unless an explicit TOML/CLI ``step.dt``
    overrides it, and ``steps.dat`` always carries a ``dt`` column.

    ``dt_max`` is required when adaptive: besides bounding the step
    it sets the operator of the setup-time no-pivot stability check --
    the Helmholtz diagonal `$1/\Delta t + c\,\nu\,k^2$` is least
    dominant at ``dt_max`` -- and the runtime rebuilds skip that check
    (what this leaves open on a stretched grid:
    ``solvers._factor_pallas_operator``).  Pick ``cfl_target`` for the
    scheme: ``cnab2``'s explicit self-advection is CFL-limited (target
    well below 1), while ``iterative-cn`` tolerates CFL above 1 but
    stays bound by the corrector-contraction ``dt`` limit above --
    enforce that through ``dt_max``.  An extension whose stream assumes
    a uniform sample interval ``it_* x dt`` rejects adaptive runs in its
    validate hook.
    """

    scheme: Literal["iterative-cn", "cnab2"] = Field(
        default="iterative-cn",
        description=(
            "'iterative-cn': predictor + iterative CN corrector, "
            "dt bounded by the corrector's contraction (an advective "
            "CFL of order one, near 0.7 on a base flow).  'cnab2': "
            "explicit AB2 nonlinear term, one FFT evaluation per step, "
            "advective-CFL-limited."
        ),
    )
    dt: float = Field(gt=0, default=0.01, description="Time-step size.")
    implicitness: float = Field(
        ge=0,
        le=1,
        default=0.5001,
        description=(
            "Crank-Nicolson implicit weight c (0.5 = the trapezoidal "
            "rule; the default 0.5001 damps the stiffest wall modes at "
            "no measurable accuracy cost)."
        ),
    )
    corrector_tolerance: float = Field(
        gt=0,
        default=1e-5,
        description=(
            "Convergence tolerance of the corrector fixed point: the "
            "iterative-cn corrector everywhere, and the FFT-free "
            "wall-coupling corrector of wall-bounded cnab2."
        ),
    )
    max_corrector_iterations: int = Field(
        ge=1,
        default=10,
        description=(
            "Iteration cap of the same correctors; failure to "
            "converge at low CFL means dt is too large to contract "
            "-- reduce dt."
        ),
    )
    # ``L_mf`` and the correctors that read it: the class docstring.
    implicit_mean_coupling: bool = Field(
        default=True,
        description=(
            "Fold the instantaneous mean-flow coupling into the "
            "implicit FFT-free coupling term (wall-bounded cnab2 and "
            "the split iterative-cn corrector)."
        ),
    )
    # The class docstring; why opt-in: Design notes, "The split
    # corrector stays opt-in".
    split_corrector: bool = Field(
        default=False,
        description=(
            "Opt-in, wall-bounded iterative-cn only: iterate the "
            "linear coupling FFT-free between full-RHS corrector "
            "refreshes; no effect on cnab2."
        ),
    )
    # Why the knob exists: the class docstring.  Off by an in-range
    # value rather than ``None``: ``update_parameters`` drops ``None``,
    # so an optional field could never be switched off from a layer.
    corrector_iterations: int = Field(
        ge=0,
        default=0,
        description=(
            "Opt-in: run exactly this many corrections per step "
            "instead of iterating to corrector_tolerance, making the "
            "step reverse-differentiable.  0 = iterate (the default)."
        ),
    )
    # Adaptive CFL controller knobs; semantics in the class docstring
    # and :mod:`dnsjax.adaptive`.
    adaptive: bool = Field(
        default=False,
        description=(
            "Re-select dt at runtime from the measured total CFL "
            "(see the TimeStepping docstring); requires dt_max."
        ),
    )
    cfl_target: float = Field(
        gt=0,
        default=0.5,
        description=(
            "Total-CFL setpoint of the adaptive controller (safety "
            "folded in; cnab2 needs a target well below 1)."
        ),
    )
    dt_min: float = Field(
        gt=0,
        default=1e-6,
        description=(
            "Adaptive floor on dt; the run continues at the floor "
            "(the non-finite diagnostics still abort a blow-up)."
        ),
    )
    dt_max: float | None = Field(
        gt=0,
        default=None,
        description=(
            "Adaptive cap on dt; required when adaptive (also the dt "
            "of the setup-time no-pivot stability check)."
        ),
    )
    dt_min_change: float = Field(
        ge=0,
        le=1,
        default=0.0,
        description=(
            "Adaptive floor on the per-evaluation ratio "
            "dt_new/dt_old, at most 1 (0 = shrink uncapped, the safe "
            "default)."
        ),
    )
    dt_max_change: float = Field(
        ge=1,
        default=1.2,
        description=(
            "Adaptive cap on the per-evaluation ratio "
            "dt_new/dt_old, at least 1 (growth-rate limiter)."
        ),
    )
    dt_threshold: float = Field(
        ge=0,
        default=0.05,
        description=(
            "Relative deadband: keep dt unless the restricted "
            "proposal moves it by more than dt_threshold * dt."
        ),
    )
    cfl_cadence: int = Field(
        ge=1,
        default=10,
        description=(
            "Steps between CFL reads / adaptive-controller "
            "evaluations (each read is a host sync)."
        ),
    )


class Termination(BaseModel):
    """Stopping criteria for the simulation.

    A run also stops on request, with no parameter involved: deleting
    the ``RUNNING`` file in its directory, or a ``SIGUSR1``
    (:mod:`dnsjax.run_status`, which also names the file each way of
    ending leaves behind).
    """

    # *Relative* to the run's initial condition: the loop stops at
    # ``init.t0 + max_sim_time``, where ``init.t0`` is the resumed
    # snapshot's timestamp on a continuation, 0 on a resume that starts
    # a new trajectory, and the configured value on a fresh start.  A
    # snapshot at ``t = 100`` continued with ``max_sim_time = 300``
    # therefore stops at ``t = 400``: what a launch integrates does not
    # depend on where its trajectory started, so one horizon serves an
    # ensemble of members harvested at different times.  A run split
    # across several launches (a wall-clock budget, a resume) gets the
    # whole horizon again at each launch; a fixed *absolute* end time is
    # expressed by shortening ``max_sim_time`` on the resume.
    max_sim_time: float | None = Field(
        default=None,
        description=(
            "Stop once this much simulation time has elapsed since "
            "the initial condition (t - init.t0)."
        ),
    )
    max_wall_time: timedelta | None = Field(
        default=None,
        description=(
            "Stop after this much wall-clock time (ISO 8601 "
            "duration, e.g. 'PT11H30M'), checked every "
            "outs.it_error_check steps."
        ),
    )
    # ``E'`` is read on the host every ``outs.it_error_check`` steps
    # (the corrector-error sync point), so detection lags by up to
    # that many steps.  For the total-field flows ``E'`` is the
    # kinetic energy of the deviation from the analytical laminar
    # profile.  Disabled in the tests, except the multi-process smoke
    # entries (``tests/test_random_smoke.py``), where its read is a
    # program only two processes can refuse to trace.
    check_laminarization: bool = Field(
        default=True,
        description=(
            "Stop once the perturbation energy E' drops below "
            "laminarization_threshold (the flow relaminarized)."
        ),
    )
    laminarization_threshold: float = Field(
        gt=0,
        default=1e-9,
        description=(
            "Perturbation-energy threshold of the laminarization check."
        ),
    )


#: The ``dist.platform`` values the Triton banded kernel runs on: those
#: JAX's ``pallas_call`` lowers through its Triton backend.  JAX 0.12.1
#: has no ``pallas_call`` rule for ``oneapi``, and a TPU lowers Pallas
#: through Mosaic, which refuses the kernel's ``pltriton.CompilerParams``;
#: both take the portable sweep (``solvers._kernel_path``).
TRITON_PLATFORMS: tuple[str, ...] = ("cuda", "rocm")


class Solver(BaseModel):
    """Numerical-kernel execution configuration.

    Linear-solver backends (pallas / dense) and pseudo-spectral
    transform batching.  These knobs select *how* the numerics are
    executed (speed / memory trade-offs), never the results.

    ``backend`` picks the operator **storage**; ``pallas_kernel`` is a
    separate axis picking which **sweep** reads banded storage (the
    Triton kernel or the portable pure-JAX one), and so changes no
    memory figure.  ``wall_normal_matvec`` is a third, independent
    axis: how the wall-normal finite-difference *derivatives* (not the
    solves) are applied, a dense GEMM or a stencil, whose results agree
    to machine precision rather than bit for bit.
    """

    # ``"pallas"`` (the default for all wall-bounded systems): the
    # production banded backend -- the Pallas/Triton kernel on CUDA and
    # ROCm GPUs (validated on one GPU and on several), the same banded
    # math as a pure-JAX sweep on CPU -- with the smallest operator
    # storage (``O(N_y p)`` no-pivot banded factors per mode vs the
    # dense ``O(N_y^2)``).  ``"dense"``: full ``Ny x Ny`` pivoted LU
    # factors per Fourier mode, the *reference* backend the Pallas path
    # is tested against, not a production one (a wall-bounded run
    # selecting it prints a warning).  Both, the assembly and the
    # setup-time stability check: :mod:`dnsjax.solvers`.
    # Triply-periodic systems have no wall-normal matrix solves (the
    # implicit step is diagonal in spectral space), so the field is
    # absent from the periodic parameter surfaces and the periodic
    # geometry never reads it.
    backend: Literal["pallas", "dense"] = Field(
        default="pallas",
        description=(
            "'pallas': the production banded solver (smallest "
            "storage, fastest).  'dense': the reference Ny x Ny LU "
            "backend kept for readability and regression checks."
        ),
    )
    # A *modifier* on the pallas backend, not a third backend (the class
    # docstring): it pins the sweep the platform would otherwise choose
    # (``solvers._kernel_path``, which says what each pin buys).
    # ``False`` on a GPU costs the kernel's speed; ``True`` off
    # ``TRITON_PLATFORMS`` cannot execute a Triton kernel and is
    # refused.
    pallas_kernel: bool | None = Field(
        default=None,
        description=(
            "Pallas backend only: force (true) or forbid (false) the "
            "Triton banded kernel, overriding the automatic choice "
            "(kernel on CUDA and ROCm GPUs, portable pure-JAX sweep "
            "elsewhere)."
        ),
    )
    # How the wall-normal FD matrices (``D1``, ``D2``, the curvilinear
    # ``A_base`` and the pipe's parity-reduced ``D1_pos`` /
    # ``A_base_pos``) are *applied* -- the solves are ``backend``'s.
    # Each is a ``YMatrix`` (``geometries/wall_bounded/_base``):
    # ``"dense"`` contracts the full ``N_y x N_y`` matrix as a real
    # GEMM; ``"banded"`` sums the stencil's shifted wall-normal slices
    # and skips the structural zeros the GEMM multiplies (~95 % of its
    # FLOPs at ``N_y = 385``).  ``"auto"`` takes the stencil on CPU
    # (measured: the ``_base`` Design notes, "The wall-normal stencil")
    # and the GEMM elsewhere: on GPU the choice is unmeasured.  Read at
    # trace time, like ``rhs_transform_chunks``.  Wall-bounded systems
    # only.
    wall_normal_matvec: Literal["auto", "dense", "banded"] = Field(
        default="auto",
        description=(
            "How wall-normal finite-difference derivatives are applied: "
            "'dense' (an Ny x Ny GEMM), 'banded' (a stencil), or 'auto' "
            "(banded on CPU, dense elsewhere).  Results agree to "
            "machine precision."
        ),
    )
    # ``"pallas"`` backend only: one Pallas program sweeps a
    # ``bm0 x bm1`` tile of Fourier modes (default 2: the H100 tuning;
    # the ``solvers`` Design notes, "The Pallas mode tile").  The mode
    # plane is padded up to whole tiles (why: the
    # ``solvers._pallas_banded_solve`` docstring, "Why the plane is
    # padded"); the padded modes cost memory and solve work
    # proportional to the roundup fraction -- negligible at DNS mode
    # counts, but worth shrinking the tile for when the plane is small
    # relative to it (e.g. ``nx/2 < 32``).
    pallas_block_m0: int = Field(
        ge=1,
        default=2,
        description=(
            "Pallas mode-tile size along the spanwise/azimuthal mode "
            "axis (power of two; default tuned on H100)."
        ),
    )
    # ``"pallas"`` backend only: the tile's innermost, coalesced mode
    # axis (default 32: the H100 tuning, one warp wide; the same Design
    # notes entry), padded to whole tiles like ``pallas_block_m0``.
    pallas_block_m1: int = Field(
        ge=1,
        default=32,
        description=(
            "Pallas mode-tile size along the contiguous "
            "streamwise/axial mode axis (power of two; default tuned "
            "on H100)."
        ),
    )
    # ``"pallas"`` backend only: an operator group whose setup-time
    # relative solve residual exceeds it, with benign LU element
    # growth, gets an ill-conditioning notice; the check, and the
    # growth bound that raises instead: ``solvers._build_pallas_operator``.
    pallas_stability_tol: float = Field(
        gt=0,
        default=1e-6,
        description=(
            "Residual threshold of the setup-time no-pivot banded-LU "
            "stability check."
        ),
    )
    # Applies to the 6-field velocity+vorticity batch of
    # ``rhs.get_nonlin`` and to any larger batch a flow transforms
    # through ``fft.chunked_transform``, which says what ``k`` groups
    # trade (with the ``fft.py`` memory note).  Raise it only when the
    # transform-stage transient sets the device-memory peak: chiefly a
    # flow's larger batch, the velocity's 6-field transient being
    # several times smaller.  Forward transforms stay fused.
    rhs_transform_chunks: int = Field(
        ge=1,
        default=1,
        description=(
            "Split the batched inverse FFT of the nonlinear term "
            "into k chunks: ~k times smaller transform transient at "
            "k times the FFT dispatches; results agree to round-off."
        ),
    )


#: The entry-point group under which plugin packages add fields to the
#: core parameter sections.
PARAMETERS_ENTRY_POINT_GROUP = "dnsjax.parameters"


def _plugin_fields() -> dict[str, dict[str, tuple]]:
    """The fields plugins add to the core sections, by section.

    Each entry point under :data:`PARAMETERS_ENTRY_POINT_GROUP` names a
    mapping ``{section: {name: (annotation, FieldInfo)}}``, in a module
    that imports neither JAX nor this one.  Anything of another shape,
    and a field two plugins add, is refused naming the plugin.  A flow
    reaches such a field through its spec's ``FieldSpec``, exactly as a
    core field.  The owner of each field is kept in
    :data:`_PLUGIN_FIELD_OWNERS` for the refusals that follow.
    """
    out: dict[str, dict[str, tuple]] = {}
    found = entry_points(group=PARAMETERS_ENTRY_POINT_GROUP)
    for ep in sorted(found, key=lambda e: e.name):
        try:
            fields = ep.load()
        except Exception as exc:
            raise RuntimeError(
                f"parameter plugin {ep.name!r} ({ep.value}) failed to "
                f"load: {exc}"
            ) from exc
        if not isinstance(fields, Mapping) or not all(
            isinstance(defs, Mapping) for defs in fields.values()
        ):
            raise TypeError(
                f"parameter plugin {ep.name!r} ({ep.value}) names "
                f"{fields!r}, not a {{section: {{name: (annotation, "
                "FieldInfo)}} mapping"
            )
        for section, defs in fields.items():
            sec = out.setdefault(section, {})
            owners = _PLUGIN_FIELD_OWNERS.setdefault(section, {})
            for name, definition in defs.items():
                if not (
                    isinstance(definition, tuple)
                    and len(definition) == 2
                    and isinstance(definition[1], FieldInfo)
                ):
                    raise TypeError(
                        f"parameter plugin {ep.name!r} ({ep.value}) defines "
                        f"{section}.{name} as {definition!r}, not "
                        "(annotation, FieldInfo)"
                    )
                if name in sec:
                    raise ValueError(
                        f"{section}.{name} is added by two parameter "
                        f"plugins ({owners[name]!r} and {ep.name!r})"
                    )
                sec[name] = definition
                owners[name] = ep.name
    return out


#: ``section -> {name: entry-point name}`` of the plugin fields, for
#: the refusals that name the plugin.
_PLUGIN_FIELD_OWNERS: dict[str, dict[str, str]] = {}


def _with_plugin_fields(
    model: type[BaseModel], section: str, fields: dict[str, tuple]
) -> type[BaseModel]:
    """*model* extended by the plugin *fields* (after its own)."""
    clash = sorted(set(fields) & set(model.model_fields))
    if clash:
        owners = _PLUGIN_FIELD_OWNERS[section]
        who = sorted({owners[name] for name in clash})
        raise ValueError(
            f"parameter plugin{'s' if len(who) > 1 else ''} "
            f"{', '.join(repr(w) for w in who)} redefine"
            f"{'' if len(who) > 1 else 's'} core field(s) of [{section}]: "
            f"{', '.join(clash)}"
        )
    return create_model(
        model.__name__,
        __base__=model,
        __module__=__name__,
        __doc__=model.__doc__,
        **fields,
    )


_PLUGIN_FIELDS = _plugin_fields()
if "dist" in _PLUGIN_FIELDS:
    Distribution = _with_plugin_fields(
        Distribution, "dist", _PLUGIN_FIELDS["dist"]
    )
if "phys" in _PLUGIN_FIELDS:
    Physics = _with_plugin_fields(Physics, "phys", _PLUGIN_FIELDS["phys"])
if "geo" in _PLUGIN_FIELDS:
    Geometry = _with_plugin_fields(Geometry, "geo", _PLUGIN_FIELDS["geo"])
if "res" in _PLUGIN_FIELDS:
    Resolution = _with_plugin_fields(Resolution, "res", _PLUGIN_FIELDS["res"])
if "init" in _PLUGIN_FIELDS:
    Initiation = _with_plugin_fields(
        Initiation, "init", _PLUGIN_FIELDS["init"]
    )
if "outs" in _PLUGIN_FIELDS:
    Outputs = _with_plugin_fields(Outputs, "outs", _PLUGIN_FIELDS["outs"])
if "lowres" in _PLUGIN_FIELDS:
    Lowres = _with_plugin_fields(Lowres, "lowres", _PLUGIN_FIELDS["lowres"])
if "step" in _PLUGIN_FIELDS:
    TimeStepping = _with_plugin_fields(
        TimeStepping, "step", _PLUGIN_FIELDS["step"]
    )
if "stop" in _PLUGIN_FIELDS:
    Termination = _with_plugin_fields(
        Termination, "stop", _PLUGIN_FIELDS["stop"]
    )
if "solver" in _PLUGIN_FIELDS:
    Solver = _with_plugin_fields(Solver, "solver", _PLUGIN_FIELDS["solver"])


class Parameters(BaseModel):
    """Top-level parameter container aggregating all categories."""

    dist: Distribution = Distribution()
    phys: Physics = Physics()
    geo: Geometry = Geometry()
    res: Resolution = Resolution()
    init: Initiation = Initiation()
    outs: Outputs = Outputs()
    lowres: Lowres = Lowres()
    step: TimeStepping = TimeStepping()
    stop: Termination = Termination()
    solver: Solver = Solver()


def _check_surface_names() -> None:
    """Every surface entry names a field a section model defines.

    Checked once the models are composed (plugin fields included), over
    :data:`~dnsjax.flows.registry.GLOBAL_FIELDS` and every spec's
    ``fields`` and ``deferred``: a name no section defines would
    otherwise vanish from every surface (``--help``, the CLI, TOML,
    the metadata dump) without a word, or fail far from its cause when
    its default is materialized.  Plugin fields in a section the core
    does not have are refused the same way: a section of its own is an
    extension (:mod:`dnsjax.extensions`).
    """
    sections = {
        name: info.annotation.model_fields
        for name, info in Parameters.model_fields.items()
    }
    unknown = sorted(set(_PLUGIN_FIELDS) - set(sections))
    if unknown:
        raise ValueError(
            "parameter plugins add fields to unknown section(s) "
            f"{unknown}; a section of its own is an extension "
            "(dnsjax.extensions)"
        )
    for section, name in GLOBAL_FIELDS:
        if name not in sections.get(section, {}):
            raise ValueError(
                f"GLOBAL_FIELDS names {section}.{name}, which no parameter "
                "section defines"
            )
    for spec in SPECS.values():
        for section, name in (*spec.field_map, *spec.deferred_map):
            if name not in sections.get(section, {}):
                raise ValueError(
                    f"{spec.system!r} spec names {section}.{name}, which no "
                    "parameter section defines (a plugin adds a field "
                    "under the dnsjax.parameters entry point)"
                )


_check_surface_names()


@dataclass
class DerivedParameters:
    r"""Parameters derived from the user-facing configuration.

    Attributes
    ----------
    volume_fac
        The cross-section's measure in the wall-normal coordinate, which
        turns a wall-normal integral into an average: 1 (triply
        periodic), 2 (channel), `$\int_0^1 r\,dr = 1/2$` (pipe) or
        `$(r_2^2 - r_1^2)/2$` (annulus).
    cos_tilt, sin_tilt
        Cosine and sine of ``geo.tilt_degree``, exact at multiples of 90
        degrees.
    wall_normal_grid
        The wall-normal grid as built (``None`` for the triply-periodic
        flows); every snapshot records it, and a resume regrids when it
        differs.
    ccf_A, ccf_B
        The circular-Couette base-flow coefficients,
        ``U_theta = ccf_A * r + ccf_B / r`` (the circular-Couette
        flows).
    r_inner, r_outer
        The annulus's dimensionless radii (every annular flow).
    u_grid
        The resolved moving-frame speed, always a float (see
        ``phys.u_grid`` and ``update_parameters``).
    nu
        The kinematic viscosity multiplying the velocity Laplacian:
        ``1/re``, unless the flow's spec gives its own
        (``FlowSpec.viscosity``).
    """

    volume_fac: float = 1
    cos_tilt: float = 0
    sin_tilt: float = 0
    wall_normal_grid: list[float] | None = None
    ccf_A: float = 0
    ccf_B: float = 0
    r_inner: float = 0
    r_outer: float = 0
    u_grid: float = 0
    nu: float = 0


params: Parameters = Parameters()
derived_params: DerivedParameters = DerivedParameters()


# Parameters a snapshot's embedded parameters never pass on: every
# ``[dist]`` field, the launch's own settings (the device mesh and
# platform, which with the precision must be known to configure JAX
# *before* a snapshot is read, the runtime's timeouts and the stall
# watch's), and ``res.double_precision``.  Resume is device-agnostic;
# precision is chosen per run, and a mismatch with the snapshot is
# rejected by ``snapshot.validate_snapshot_params``.
_SNAPSHOT_SKIP_FIELDS: tuple[tuple[str, str], ...] = (
    ("dist", "np0"),
    ("dist", "np1"),
    ("dist", "platform"),
    ("dist", "initialization_timeout"),
    ("dist", "heartbeat_timeout"),
    ("dist", "max_stall_time"),
    ("res", "double_precision"),
)

# Recorded for lineage but never inherited as a layer: the resume
# *decision* fields.  A stored ``force_resume: true`` (the writing run
# was itself force-resumed) must not make a later resume silently
# continue across trajectory-defining changes, and the stored
# ``snapshot`` path (what the writing run started from) must not leak
# into the resuming run -- the resume source always comes from the
# TOML/CLI layers.
_SNAPSHOT_LINEAGE_FIELDS: tuple[tuple[str, str], ...] = (
    ("init", "snapshot"),
    ("init", "force_resume"),
)


def read_snapshot_params(
    snapshot_path: Path,
) -> tuple[Parameters, dict[str, dict]] | None:
    """Read a snapshot's embedded parameters (core + extensions).

    Reads the ``_dnsjax_meta.json`` member of the snapshot tar (via the
    standard-library :mod:`dnsjax.snapshot_meta`; no JAX import, so it is
    safe to call before the distributed backend is configured) and
    returns ``(core, extension_overlays)``: the embedded core sections
    as a :class:`Parameters` -- with the launch's own and JAX-setup
    fields in :data:`_SNAPSHOT_SKIP_FIELDS`, the resume-decision fields in
    :data:`_SNAPSHOT_LINEAGE_FIELDS`, and the whole ``solver`` section
    removed so they are not inherited -- plus the stored extension
    sections this installation registers, keyed by section name, for
    :func:`dnsjax.extensions.apply_extension_layer`.  A stored section
    nothing registers is not an overlay; the caller decides what it
    means (:func:`unregistered_sections`).

    Returns ``None`` when *snapshot_path* is not a dnsjax snapshot file
    (a laminar start, or a missing path), so the caller skips the
    snapshot layer.  Stored metadata records the flow-relevant
    **public** names; they are mapped back to internal names via
    :func:`dnsjax.flows.registry.internalize_stored`, which **raises**
    on a stored core-section key this version does not define
    (``solver`` excepted, see below).  Snapshots embed the *resolved*
    configuration (concrete ``geo.grid_type``, materialized per-flow
    defaults), so the snapshot layer pins the trajectory's actual setup
    on resume; the hidden-derived internal fields (e.g. the annular
    azimuthal ``geo.lz``) are *not* rehydrated here --
    ``update_parameters`` re-derives them from the stored public
    fields, and rehydrating would mark them explicitly set.
    """
    from .extensions import EXTENSIONS
    from .flows.registry import internalize_stored
    from .snapshot_meta import (
        checkpoint_refusal,
        is_snapshot_file,
        read_snapshot_meta,
    )

    if not is_snapshot_file(snapshot_path):
        return None
    meta = read_snapshot_meta(snapshot_path)
    refusal = checkpoint_refusal(meta, snapshot_path)
    if refusal is not None:
        raise ValueError(refusal)
    stored = meta.get("params")
    if not stored:
        return None
    system = meta.get("system") or stored.get("phys", {}).get("system")
    snap = internalize_stored(stored, system)
    for section, key in _SNAPSHOT_SKIP_FIELDS + _SNAPSHOT_LINEAGE_FIELDS:
        if section in snap and key in snap[section]:
            snap[section].pop(key)
    # Solver knobs are execution-only (they select *how* the numerics
    # run, never the results), so they are never inherited from a
    # snapshot.  That is also why ``internalize_stored`` exempts this
    # one section from its unknown-key error: the drop happens here,
    # *after* internalization, so a snapshot naming a solver knob this
    # version no longer defines must survive the pass above to reach it.
    snap.pop("solver", None)
    overlays: dict[str, dict] = {}
    for name in tuple(snap):
        if name in EXTENSIONS and isinstance(snap[name], dict):
            section = snap.pop(name)
            # A key the registered model lacks (written by a newer
            # version of the plugin) is refused like a core key is in
            # ``internalize_stored``: a layer cannot carry it, and a
            # bare pydantic error on the merge would name neither the
            # snapshot nor the section.
            unknown = sorted(
                set(section) - set(EXTENSIONS[name].model.model_fields)
            )
            if unknown:
                raise ValueError(
                    f"stored {name}.{unknown[0]} is not a field of the "
                    f"[{name}] section in this version"
                )
            overlays[name] = section
    return Parameters.model_validate(snap), overlays


def unregistered_sections(stored: dict) -> list[str]:
    """The sections of a stored params dump nothing here registers.

    *stored* is the ``params`` dump of snapshot metadata or a sidecar.
    A section neither of :class:`Parameters` nor a registered
    extension (:data:`dnsjax.extensions.EXTENSIONS`) is a plugin's this
    installation lacks.  A dump records an extension section only
    while it is configured, or always when it defines no ``configured``
    hook (:func:`dnsjax.extensions.extension_metadata`), so such a
    section was in use, or at least present, when the dump was
    written, possibly defining its trajectory: a resume without it is
    not a continuation it can vouch for, which is why
    :func:`dnsjax.bootstrap.resolve_parameters` refuses one unless
    ``init.force_resume`` is set.
    """
    from .extensions import EXTENSIONS

    return sorted(
        name
        for name, value in stored.items()
        if isinstance(value, dict)
        and name not in Parameters.model_fields
        and name not in EXTENSIONS
    )


# Core parameter sections that *define* the trajectory: on resume, a
# change to any of their fields (other than the JAX-setup skip fields)
# marks a new trajectory (reset ``it``/``t``/``isnap``) rather than a
# continuation.  Trajectory-defining *extensions* (a section altering
# the dynamics as a ``phys`` change would) are compared alongside in
# :func:`trajectory_defining_changes`.
_TRAJECTORY_SECTIONS: tuple[str, ...] = ("phys", "geo", "res")


def random_ic_selected() -> bool:
    """Whether this run's start mode is the random-field IC.

    Mirrors -- and is used by -- the start-mode precedence chain in
    ``dnsjax.__main__.run`` (the :class:`Initiation` docstring), so the
    one condition is written once.  ``bootstrap.resolve_run_seeds``
    reads it to decide whether the run needs ``init.random_seed``
    resolved at all: a laminar, rolls or resume start draws nothing and
    so needs no entropy source.
    """
    init = params.init
    return (
        init.snapshot is None
        and not init.start_from_laminar
        and not init.localized_rolls
        and init.random_field
    )


def trajectory_defining_changes(snapshot_params: dict) -> list[str]:
    """List the trajectory-defining params the run overrides on resume.

    Compares the snapshot's embedded ``phys``/``geo``/``res`` parameters
    (``snapshot_params`` is the ``params`` sub-dict of
    ``_dnsjax_meta.json``, in the stored **public**-named
    representation) against the live global :data:`params`, and the
    stored trajectory-defining extension sections
    (``ParamExtension.trajectory_defining``) against their live
    singletons, skipping the JAX-setup fields in
    :data:`_SNAPSHOT_SKIP_FIELDS` (of which only
    ``res.double_precision`` lies in these sections).  Returns a
    human-readable ``"section.key: old -> new"`` description per
    differing field (**internal** names -- the code-level identity of
    the field); an empty list means the resume is a pure
    *continuation* (inherit ``it``/``t``/``isnap``).

    The stored dump is internalized with ``rehydrate=True``
    (:func:`dnsjax.flows.registry.internalize_stored`): the
    hidden-derived internal fields (the annular azimuthal ``geo.lz``,
    the derived ``phys.re``/``re2``) are recomputed from the stored
    public fields with the same formulas ``update_parameters`` uses,
    so on a clean continuation they compare bit-equal instead of
    flagging spuriously.  Snapshots embed the resolved configuration
    (a concrete ``geo.grid_type``, materialized per-flow defaults), so
    values compare directly; a genuine grid switch (e.g. rigged-cgl
    <-> half-cgl) is flagged.  A stored core-section key the current
    surface no longer defines makes the internalization raise
    (``ValueError``) rather than resume against a setup nothing
    reports; fields *added* since the snapshot compare against the
    model default (the old run effectively ran it).
    """
    from .extensions import EXTENSIONS
    from .flows.registry import internalize_stored

    internal = internalize_stored(
        snapshot_params, params.phys.system, rehydrate=True
    )
    skip = set(_SNAPSHOT_SKIP_FIELDS)
    changes: list[str] = []
    for section in _TRAJECTORY_SECTIONS:
        snap = internal.get(section, {})
        model = getattr(params, section)
        cur = model.model_dump(mode="json")
        defaults = type(model)().model_dump(mode="json")
        for key in sorted(set(snap) | set(cur)):
            if (section, key) in skip:
                continue
            if key not in cur:
                continue
            old = snap[key] if key in snap else defaults.get(key)
            if old != cur.get(key):
                changes.append(f"{section}.{key}: {old!r} -> {cur.get(key)!r}")
    for name, ext in EXTENSIONS.items():
        if not (ext.trajectory_defining and ext.relevant(params.phys.system)):
            continue
        snap = internal.get(name) or {}
        cur = ext.values.model_dump(mode="json")
        defaults = ext.model().model_dump(mode="json")
        for key in sorted(set(snap) | set(cur)):
            if key not in cur:
                continue
            old = snap[key] if key in snap else defaults.get(key)
            if old != cur.get(key):
                changes.append(f"{name}.{key}: {old!r} -> {cur.get(key)!r}")
    return changes


# ``(section, key)`` of every field explicitly provided through any
# configuration layer (snapshot / TOML / CLI), accumulated across all
# :func:`update_parameters` calls.  Read wherever a per-flow default
# must distinguish "left at the class default" from "explicitly set to
# the class default" (the ``FieldSpec.default`` materialization, the
# ``grid_type`` resolution, and consumers such as the
# transient-growth CLI).
_user_set_fields: set[tuple[str, str]] = set()

# ``(section, key)`` of the per-flow default overrides
# (``FieldSpec.default``) the *previous* ``update_parameters`` pass
# materialized onto ``params``.  Restored to the model default before
# the next pass materializes the (possibly different) current flow's
# overrides, so a ``system`` switch across layers never leaks another
# flow's default -- and ``_user_set_fields`` stays clean (a
# materialized default is not a user choice).
_materialized_defaults: set[tuple[str, str]] = set()

# ``(section, key)`` of the fields the *previous* pass's derive hook
# wrote onto ``params`` (the hidden-derived values: the annular /
# cylindrical azimuthal ``geo.lz``, the circular-Couette ``phys.re``,
# and whatever a plugin flow's derive writes).  Restored alongside
# :data:`_materialized_defaults` for the same reason: a ``system``
# switch across layers must not leak one flow's derived value into
# another flow's derivation (e.g. a ``re2`` derived by another
# circular-Couette parameterization silently parameterizing
# Taylor-Couette).
_derive_written: set[tuple[str, str]] = set()

#: The optional output cadences: off when unset **or 0**.  A layer
#: cannot unset a field (the merge below skips ``None``), so a cadence
#: inherited from a snapshot or a lower layer could never be switched
#: off; ``0`` can, and :func:`update_parameters` turns it back into
#: unset, so every consumer and every recorded dump still sees
#: ``None`` for off.  An extension declares its own
#: (``ParamExtension.off_cadences``).  The always-on cadences
#: (``outs.it_error_check``, ``step.cfl_cadence``) have no off state.
OFF_CADENCES: tuple[tuple[str, str], ...] = (
    ("outs", "it_stats"),
    ("outs", "it_steps"),
    ("outs", "it_snapshot"),
    ("outs", "it_corrector"),
    ("lowres", "it_lowres"),
)


def update_parameters(*layers: Parameters) -> None:
    """Merge *layers* into the global ``params``; re-derive the rest.

    The layers apply in the order given, later over earlier, and the
    flow's derivation then runs once, on the merged result.  Layers that
    are complete only together (a Taylor-Couette ``re1`` in
    ``parameters.toml``, its ``re2`` on the command line) therefore
    belong in one call: a flow's derive hook refuses a missing
    parameter.

    Only fields that were explicitly set in a layer are applied, so
    unset fields retain their previous values -- a ``None`` is skipped,
    so no layer can unset a field, and an optional cadence is switched
    off with ``0`` instead, turned back into unset here
    (:data:`OFF_CADENCES`).  The ``(section, key)`` of every
    explicitly-set field is recorded (across all layers) in the
    module-level :data:`_user_set_fields`, so a per-flow default (a
    ``FieldSpec.default`` override, e.g. a flow's own axial period
    ``geo.lx``) is materialized only when the user / snapshot / TOML
    never set the field.  Corollary: a **direct** assignment
    (``params.geo.grid_type = ...``) never enters
    :data:`_user_set_fields` and is silently restored / re-materialized
    on the next call -- scripts and tests must set spec-defaulted fields
    through ``update_parameters(Parameters(...))``.  The flow-specific
    parameter math itself lives in the flow specs (``flows/*/specs/``,
    dispatched via :func:`dnsjax.flows.registry.spec_for`).
    """
    for layer in layers:
        for section, values in layer.model_dump(exclude_unset=True).items():
            for key, value in values.items():
                if value is not None:
                    _user_set_fields.add((section, key))
                    setattr(getattr(params, section), key, value)
    # An off cadence (``0``) is unset from here on (:data:`OFF_CADENCES`).
    for section, key in OFF_CADENCES:
        if getattr(getattr(params, section), key) == 0:
            setattr(getattr(params, section), key, None)

    # Per-flow parameter resolution.  Re-run on every call, so a
    # later ``system``/``scheme`` override can never inherit a stale
    # per-flow default.  First restore any field a previous call's
    # spec materialized or its derive hook wrote (unless some layer
    # has set the field since), then materialize the current spec's
    # default overrides and run its derive hook -- the flow-specific
    # parameter math (required-field checks, derived control
    # parameters, geometry-forced fields, ``derived_params`` entries)
    # declared in ``flows/*/specs/``.
    system = params.phys.system
    spec = spec_for(system)
    for section, key in tuple(_materialized_defaults | _derive_written):
        if (section, key) not in _user_set_fields:
            model = getattr(params, section)
            setattr(
                model,
                key,
                type(model)
                .model_fields[key]
                .get_default(call_default_factory=True),
            )
        _materialized_defaults.discard((section, key))
        _derive_written.discard((section, key))
    for fs in spec.fields:
        if fs.default is not UNSET and fs.key not in _user_set_fields:
            # Direct assignment (not the merge loop): a materialized
            # default never enters ``_user_set_fields``.
            setattr(getattr(params, fs.section), fs.name, fs.default)
            _materialized_defaults.add(fs.key)
    if spec.derive is not None:
        # Track what the hook writes onto ``params`` (dump diff) so
        # the next pass can restore it; like a materialized default,
        # a derive-written value is not a user choice.  The diff is
        # taken even when the hook raises (``finally``): a partial
        # write before a validation error (e.g. the annular ``lz``
        # ahead of a rejected ``re1``/``re2`` pair) must not escape
        # the tracking.
        before = params.model_dump()
        try:
            spec.derive(params, derived_params, _user_set_fields)
        finally:
            after = params.model_dump()
            for section, sec_after in after.items():
                sec_before = before[section]
                for key, value in sec_after.items():
                    if value != sec_before[key]:
                        _derive_written.add((section, key))

    # ``DerivedParameters.nu``: the cylindrical / annular operator
    # builders and IMM read it here rather than forming 1/re themselves.
    if spec.viscosity is not None:
        derived_params.nu = spec.viscosity(params)
    else:
        derived_params.nu = 1.0 / params.phys.re

    # Resolve the moving-frame speed U_grid.  The per-flow default (the
    # laminar bulk velocity in the grid direction) is a materialized
    # FieldSpec override; a value on a flow without the field is the
    # deferred moving-frame feature (the CLI/TOML surfaces reject it at
    # parse time -- this guards direct assignment and layered dicts).
    if (
        params.phys.u_grid is not None
        and ("phys", "u_grid") not in spec.field_map
    ):
        deferred = spec.deferred_map.get(("phys", "u_grid"))
        raise ValueError(
            deferred.message
            if deferred is not None
            else f"phys.u_grid is not supported for system {system!r}"
        )
    derived_params.u_grid = (
        params.phys.u_grid if params.phys.u_grid is not None else 0.0
    )

    # Resolve the wall-normal grid's per-flow default when the user /
    # snapshot / TOML never set ``geo.grid_type``, to a *concrete* value
    # (why: the ``Geometry`` docstring, item 3), on every call like the
    # spec defaults above; assigned directly, not via the merge loop, so
    # the field never enters ``_user_set_fields``.  A custom
    # ``geo.wall_grid`` file forces ``grid_type = None`` (setting both
    # is an error); flows without a wall-normal grid stay ``None``.
    if ("geo", "grid_type") not in _user_set_fields:
        default = spec.grid_type_default
        if params.geo.wall_grid is not None or default is None:
            params.geo.grid_type = None
        elif callable(default):
            params.geo.grid_type = default(params.step.scheme)
        else:
            params.geo.grid_type = default

    # Select tilting parameters to exact precision for special angles
    if abs(params.geo.tilt_degree) == 0:
        derived_params.cos_tilt = 1
        derived_params.sin_tilt = 0
    elif abs(params.geo.tilt_degree - 180) == 0:
        derived_params.cos_tilt = -1
        derived_params.sin_tilt = 0
    elif abs(params.geo.tilt_degree - 90) == 0:
        derived_params.cos_tilt = 0
        derived_params.sin_tilt = 1
    elif abs(params.geo.tilt_degree + 90) == 0:
        derived_params.cos_tilt = 0
        derived_params.sin_tilt = -1
    else:
        tilt_rad = pi * params.geo.tilt_degree / 180
        derived_params.cos_tilt = cos(tilt_rad)
        derived_params.sin_tilt = sin(tilt_rad)

    if (
        params.geo.wall_grid is not None
        and not Path(params.geo.wall_grid).is_file()
    ):
        raise FileNotFoundError(
            f"Wall grid file not found: {params.geo.wall_grid}"
        )

    if params.geo.wall_grid is not None and params.geo.grid_type is not None:
        raise ValueError(
            "Cannot set both wall_grid and grid_type"
            " (wall_grid takes precedence; remove one)"
        )


def validate_parameters() -> None:
    """Validate cross-field constraints on the merged global ``params``.

    Run once, after every configuration layer (snapshot, TOML, CLI) has
    been applied -- not as a Pydantic validator, which would fire on each
    partial layer and reject, e.g., a ``it_corrector`` set in TOML while
    ``it_error_check`` is still at its default.
    """
    o = params.outs
    if o.it_corrector is not None and o.it_error_check > o.it_corrector:
        raise ValueError(
            f"outs.it_error_check ({o.it_error_check}) must be <= "
            f"outs.it_corrector ({o.it_corrector}) so the corrector "
            "convergence is checked at least as often as it is logged."
        )

    s = params.step
    if s.adaptive:
        if s.dt_max is None:
            raise ValueError(
                "step.adaptive requires step.dt_max: it bounds the "
                "adapted dt and anchors the setup-time no-pivot "
                "stability check (see the TimeStepping docstring)."
            )
        if not s.dt_min < s.dt_max:
            raise ValueError(
                f"step.dt_min ({s.dt_min}) must be < step.dt_max ({s.dt_max})."
            )
        if not s.dt_min <= s.dt <= s.dt_max:
            raise ValueError(
                f"step.dt ({s.dt}) must lie in [step.dt_min, "
                f"step.dt_max] = [{s.dt_min}, {s.dt_max}] when "
                "step.adaptive is enabled."
            )

    if s.corrector_iterations > 0 and s.split_corrector:
        raise ValueError(
            f"step.corrector_iterations ({s.corrector_iterations}) "
            "cannot be combined with step.split_corrector: the split "
            "corrector's FFT-free coupling tail is a second dynamic "
            "loop, so the step would not be reverse-differentiable "
            "anyway.  Disable one."
        )

    spec = spec_for(params.phys.system)

    # Fourier axes must carry an **even** mode count (why: the error
    # below and :mod:`dnsjax.harmonics`).  ``res.nx`` (real FFT) and
    # ``res.nz`` (complex) are Fourier axes for every flow; ``res.ny``
    # is one only for the triply-periodic family, and is the
    # wall-normal grid size elsewhere.
    _fourier = ["nx", "nz"]
    if params.phys.system in periodic_systems:
        _fourier.append("ny")
    for _axis in _fourier:
        _n = getattr(params.res, _axis)
        if _n % 2:
            raise ValueError(
                f"res.{spec.alias('res', _axis)} = {_n} must be even: it "
                "is a Fourier axis, and the stored spectral layout omits "
                "the Nyquist mode, which exists only at an even mode "
                "count.  At an odd count the omitted mode is a genuine "
                "harmonic instead, so the highest wavenumber is either "
                "stranded without its conjugate partner (the complex "
                "axes) or simply lost (the real-FFT axis); see "
                f"dnsjax.harmonics.  Use {_n + 1}."
            )

    # Reduced-resolution snapshots ([lowres]): a set target is at most
    # the run's count and even on a Fourier axis, and a custom wall grid
    # allows no other wall-normal count (the errors say why).
    for _axis in ("nx", "ny", "nz"):
        _target = getattr(params.lowres, _axis)
        if _target is None:
            continue
        _name = f"lowres.{spec.alias('lowres', _axis)}"
        _run = getattr(params.res, _axis)
        if _target > _run:
            raise ValueError(
                f"{_name} = {_target} exceeds the run's "
                f"res.{spec.alias('res', _axis)} = {_run}: a reduced "
                "snapshot drops modes and points, it never adds them."
            )
        if _axis in _fourier and _target % 2:
            raise ValueError(
                f"{_name} = {_target} must be even: it is a Fourier "
                "axis, and the stored layout omits the Nyquist mode "
                f"(the res check above says why).  Use {_target - 1}."
            )
    if (
        params.lowres.ny is not None
        and params.lowres.ny != params.res.ny
        and params.geo.wall_grid is not None
    ):
        raise ValueError(
            f"lowres.{spec.alias('lowres', 'ny')} = {params.lowres.ny}: "
            "a custom geo.wall_grid has no counterpart at another "
            "wall-normal count; leave it unset."
        )

    # Azimuthal wedge (geo.m0): only flows whose surface carries the
    # field (the cylindrical/annular geometries, whose u_+/u_-
    # formulations are integer-harmonic; a flow whose metric couples
    # neighbouring azimuthal harmonics leaves it off); rejected
    # elsewhere.  Guards
    # direct assignment; the CLI/TOML surfaces reject it at parse.
    if params.geo.m0 != 1 and ("geo", "m0") not in spec.field_map:
        raise ValueError(
            f"geo.m0 = {params.geo.m0}: the azimuthal wedge is "
            "supported only for the annular and cylindrical geometries "
            f"(system {params.phys.system!r})."
        )

    # The wall-normal grid name must belong to this flow's family
    # (Cartesian/annular: cgl, tanh; cylindrical: half-cgl,
    # rigged-cgl, half-tanh).  Guards direct assignment.
    if params.geo.grid_type is not None:
        choices = spec.choices_for("geo", "grid_type") or ()
        if params.geo.grid_type not in choices:
            raise ValueError(
                f"geo.grid_type={params.geo.grid_type!r} is not valid "
                f"for system {params.phys.system!r}"
                + (
                    f"; choose one of: {', '.join(choices)}."
                    if choices
                    else " (no wall-normal grid there)."
                )
            )

    # Deferred fields must reject a *direct* assignment too.  The
    # CLI/TOML surfaces reject them at parse time
    # (``param_surface.internalize``), but scripts and tests set
    # ``params`` directly; a field left at its inert model default
    # passes, exactly as in the surface path.
    for (section, name), deferred in spec.deferred_map.items():
        model = getattr(params, section, None)
        if model is None or name not in type(model).model_fields:
            continue
        default = (
            type(model)
            .model_fields[name]
            .get_default(call_default_factory=True)
        )
        if getattr(model, name) != default:
            raise ValueError(deferred.message)

    # The moving frame is a deferred feature for flows without the
    # field (triply-periodic).  Guards direct assignment when the flow
    # declares no ``DeferredSpec`` for it either.
    if params.phys.u_grid is not None and (
        ("phys", "u_grid") not in spec.field_map
    ):
        deferred = spec.deferred_map.get(("phys", "u_grid"))
        raise ValueError(
            deferred.message
            if deferred is not None
            else "phys.u_grid is not supported for system "
            f"{params.phys.system!r}"
        )

    # Extension sections (the plugins' and any script-registered
    # one): every extension's validate hook runs here, relevant or not
    # (``validate_extensions``), with the merged global ``params``.
    from .extensions import validate_extensions

    validate_extensions(params)

    # Flow-specific cross-field checks and startup summaries (e.g.
    # the pipe's half-cgl/iterative-cn restriction, the plane-Couette
    # driving restriction) live in the flow specs.
    if spec.validate is not None:
        spec.validate(params, derived_params)

    # The two mean-mode driving knobs, same guard for the same reason:
    # a geometry reads them only when its flows offer them (Cartesian
    # and cylindrical read ``driving``, Cartesian and annular read
    # ``block_mean_spanwise_velocity``), so a direct assignment on a
    # flow whose surface omits one is either silently inert -- e.g.
    # ``block_mean_spanwise_velocity`` on the pipe, which nothing reads
    # -- or, worse, half-applied: ``phys.driving`` on a cylindrical
    # flow whose module exports no ``get_driving`` would make the
    # corrector emit a ``-dPdz'`` diagnostic for it, so ``__main__``
    # would size ``stats.dat`` one column short and fail mid-run on the
    # first stats row.  The CLI/TOML reject both at parse; this is the
    # scripts-and-tests path.  It runs after ``spec.validate`` so a flow
    # that refuses one of these itself (plane-couette's constant-bulk
    # refusal) keeps its own, more specific message.
    for _drive_field in ("driving", "block_mean_spanwise_velocity"):
        _default = Physics.model_fields[_drive_field].get_default(
            call_default_factory=True
        )
        if getattr(params.phys, _drive_field) != _default and (
            ("phys", _drive_field) not in spec.field_map
        ):
            raise ValueError(
                f"phys.{_drive_field}="
                f"{getattr(params.phys, _drive_field)!r} is not a "
                f"parameter of system {params.phys.system!r} "
                f"(see `dnsjax --help {params.phys.system}`); it would "
                "not be applied."
            )

    # The Pallas kernel tiles the mode plane in ``bm0 x bm1`` blocks;
    # Triton block loads require power-of-two tile dims.
    for name in ("pallas_block_m0", "pallas_block_m1"):
        v = getattr(params.solver, name)
        if v & (v - 1) != 0:
            raise ValueError(
                f"solver.{name} ({v}) must be a power of two "
                "(Triton block-load constraint)."
            )

    # Pinning the Triton kernel needs a platform it lowers for.
    if (
        params.solver.pallas_kernel
        and params.dist.platform not in TRITON_PLATFORMS
    ):
        raise ValueError(
            "solver.pallas_kernel=true needs a dist.platform the Triton "
            f"banded kernel lowers for ({', '.join(TRITON_PLATFORMS)}; "
            f"it is {params.dist.platform!r}).  Leave it unset for the "
            "automatic choice."
        )

    # The dense backend is a readability/regression reference, not a
    # production path; nudge wall-bounded production runs back to the
    # default.  Plain ``print``: this runs before JAX is configured.
    if (
        params.solver.backend == "dense"
        and params.phys.system in walled_systems
    ):
        print(
            "[solver] backend='dense' selected: full Ny x Ny per-mode "
            "LU factors -- a reference backend kept for readability "
            "and regression checks; prefer the default 'pallas' "
            "backend for production runs."
        )


def round_up_padded(n_padded: int, divisor: int) -> int:
    r"""Round a padded FFT size up to a multiple of *divisor*.

    Returns the smallest `$m \ge n_\mathrm{padded}$` with
    `$m \equiv 0 \pmod d$` (``d = max(divisor, 1)``), so the padded
    physical axis splits evenly across *divisor* devices.  The padded
    region carries only zero (dealiased) modes, so rounding up is
    physically neutral (it costs marginally more FFT work).  The pad
    parity is unconstrained: the :func:`dnsjax.fft.zeropad_fft` /
    ``truncate_fft`` wrap-order mode placement is exact for even and
    odd pads alike, so no combination of grid size and mesh axis is
    rejected.
    """
    d = max(divisor, 1)
    return -(-n_padded // d) * d


#: Primes with specialized FFT radix kernels (cuFFT, pocketfft/XLA).
#: A transform length with only these factors takes the fast kernels;
#: any larger prime factor falls back to a markedly slower generic
#: (Bluestein-type) algorithm.
_FFT_SMOOTH_PRIMES = (2, 3, 5, 7)


def is_fft_smooth(n: int) -> bool:
    r"""True when *n* has no prime factor beyond `$\{2, 3, 5, 7\}$`.

    Such 7-smooth transform lengths take the specialized FFT radix
    kernels; padded FFT sizes are therefore rounded up to them
    (:func:`round_up_padded_smooth`).
    """
    if n <= 0:
        return False
    for prime in _FFT_SMOOTH_PRIMES:
        while n % prime == 0:
            n //= prime
    return n == 1


def round_up_padded_smooth(n_padded: int, divisor: int) -> int:
    r"""Round a padded FFT size up to a 7-smooth multiple of *divisor*.

    The smallest `$m \ge n_\mathrm{padded}$` that is a multiple of
    ``max(divisor, 1)`` **and** 7-smooth (:func:`is_fft_smooth`), so
    the FFT at the padded size takes the fast radix-2/3/5/7 kernels
    while the axis still splits evenly across *divisor* devices.
    Physically neutral for the same reason as
    :func:`round_up_padded` -- the extra slots carry only zero
    (dealiased) modes -- and 7-smooth numbers are dense at practical
    sizes, so the bump beyond the divisibility rounding is a few
    percent at most.  When *divisor* itself has a prime factor beyond
    7 no multiple of it can be smooth; the plain divisibility rounding
    is returned instead.
    """
    d = max(divisor, 1)
    m = round_up_padded(n_padded, d)
    if not is_fft_smooth(d):
        return m
    while not is_fft_smooth(m):
        m += d
    return m


def _rounding_note(
    name: str, old: int, new: int, divisor: int, why: str
) -> str:
    """Compose the startup-diagnostic line for one padded-size bump.

    *why* names the divisibility requirement (``"np1 divisibility"``,
    ``"even real-FFT length"``), reported when *old* violated it.
    """
    reasons = []
    if old % max(divisor, 1) != 0:
        reasons.append(why)
    if not is_fft_smooth(old) and is_fft_smooth(new):
        reasons.append("FFT-friendly size")
    return f"{name} rounded from {old} to {new} ({', '.join(reasons)})."


@dataclass
class PaddedResolution:
    """Grid sizes after 3/2-rule oversampling for dealiasing.

    The oversampled (padded) grid is used when evaluating nonlinear terms
    in physical space.  Each direction is expanded by a factor of
    ``oversampling_factor / 2`` (typically 3/2); every FFT axis is
    then rounded up to a mesh-divisible, FFT-friendly 7-smooth length
    (:meth:`apply_rounding`), with every adjustment recorded in
    :attr:`notes` for the startup diagnostics printed by
    :mod:`dnsjax.sharding`.  A flow's spec may raise the natural sizes
    first (``FlowSpec.pad``).

    Only the triply-periodic flows pad ``y`` (``ny_padded`` stays
    ``None`` for a wall-normal grid), so at the default oversampling
    factor of 3 the physical-space point count is ~2.25x the spectral
    one for a wall-bounded flow and ~3.375x for a periodic one -- the
    dominant global memory multiplier, ahead of
    ``res.double_precision`` (2x).
    """

    nx_padded: int = params.phys.oversampling_factor * params.res.nx // 2
    ny_padded: int | None = None
    if params.phys.system in periodic_systems:
        ny_padded = params.phys.oversampling_factor * params.res.ny // 2
    nz_padded: int = params.phys.oversampling_factor * params.res.nz // 2
    notes: list[str] = field(default_factory=list)

    def apply_rounding(self, parameters: Parameters) -> None:
        r"""Round padded sizes for mesh divisibility and FFT speed.

        Rounds every FFT axis up with :func:`round_up_padded_smooth`:
        ``nz_padded`` and the periodic ``ny_padded`` to 7-smooth
        multiples of the mesh direction that shards them (``np1`` for
        `$z$`, ``np0`` for `$y$`), and ``nx_padded`` (the real-FFT
        axis, never sharded in physical space) to the next **even**
        7-smooth length.  Even because an inverse real FFT returns an
        even length unless told otherwise: the natural
        ``3 * nx // 2`` is odd whenever ``nx % 4 == 2``, and an odd
        ``nx_padded`` would leave a physical grid one point shorter
        than every consumer reads it as, and smooth-round the wrong
        length (``nx = 22`` would report 35 and transform 34 =
        2 * 17); :mod:`dnsjax.fft` passes the length explicitly as
        well.  Every rounding inserts only zero (dealiased) modes, so
        it is physically neutral; smoothness keeps every transform on
        the fast radix-2/3/5/7 kernels regardless of the base
        resolution.  Idempotent; re-applied at
        :mod:`dnsjax.sharding` import for entry points that set
        ``params.dist`` after (or without)
        :meth:`set_padded_resolution`.  Each adjustment appends a
        diagnostic line to :attr:`notes`, which
        :mod:`dnsjax.sharding` prints once on the main process.
        """
        np0 = parameters.dist.np0
        np1 = parameters.dist.np1

        nx_new = round_up_padded_smooth(self.nx_padded, 2)
        if nx_new != self.nx_padded:
            self.notes.append(
                _rounding_note(
                    "nx_padded",
                    self.nx_padded,
                    nx_new,
                    2,
                    "even real-FFT length",
                )
            )
            self.nx_padded = nx_new
        if self.ny_padded is not None:
            ny_new = round_up_padded_smooth(self.ny_padded, np0)
            if ny_new != self.ny_padded:
                self.notes.append(
                    _rounding_note(
                        "ny_padded",
                        self.ny_padded,
                        ny_new,
                        np0,
                        "np0 divisibility",
                    )
                )
                self.ny_padded = ny_new
        nz_new = round_up_padded_smooth(self.nz_padded, np1)
        if nz_new != self.nz_padded:
            self.notes.append(
                _rounding_note(
                    "nz_padded",
                    self.nz_padded,
                    nz_new,
                    np1,
                    "np1 divisibility",
                )
            )
            self.nz_padded = nz_new

    def set_padded_resolution(self, parameters: Parameters) -> None:
        r"""Recompute padded sizes from *parameters*.

        The natural sizes are ``oversampling_factor * n // 2`` (`$y$`
        oversampled for periodic flows, never for wall-bounded ones --
        their wall-normal direction is FD, not Fourier), raised by the
        flow spec's ``FlowSpec.pad`` hook if it has one, then rounded by
        :meth:`apply_rounding`.
        """
        self.notes = []

        self.nx_padded = (
            parameters.phys.oversampling_factor * parameters.res.nx // 2
        )
        if parameters.phys.system in periodic_systems:
            self.ny_padded = (
                parameters.phys.oversampling_factor * parameters.res.ny // 2
            )
        else:
            self.ny_padded = None
        self.nz_padded = (
            parameters.phys.oversampling_factor * parameters.res.nz // 2
        )
        pad = spec_for(parameters.phys.system).pad
        if pad is not None:
            pad(self, parameters)
        self.apply_rounding(parameters)


padded_res: PaddedResolution = PaddedResolution()
