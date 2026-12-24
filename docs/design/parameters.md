# Defaults and parameters

## Choosing the device grid

The volume of an exchange is counted from the compiled program: at
`64 x 144 x 144` on four devices the `np1` exchange moves 2.654 MB per device
per forward and inverse pair, the `np0` one 1.769 MB. The rest was measured on
ARCHER2 (hardware: `docs/scaling.md`, "Strong scaling on ARCHER2"; 128 ranks
per node, Cray MPICH) at `1280 x 383 x 384`.

- On one node a second exchange does not pay: `(2, 64)` is 30 % behind
  `(128, 1)`.
- Across nodes `(128, n)` had the fastest mean on 1 to 16 nodes, `(64, 2n)`
  being 2 to 8 % behind it from 2 to 16. Its `np0` is the largest that divides
  the rank count and pads the 383 wall-normal points by one point only, the
  least possible, and its `np1` groups of `n` consecutive ranks fall inside a
  node. On 32 nodes it led in three of its four runs (80.6 to 86.5 s per time
  unit against 86.9 and 87.1); the fourth, an outlier at 116.1, puts its mean
  at 92.0.
- The node-aligned `(n, 128)` was the slowest that fit, 22 to 25 % behind on
  two and four nodes, and `(1, 256)` did not fit in two nodes' memory.

## Memory per exchange partner

Besides its share of the problem's arrays, a rank holds memory that grows with
the number of ranks it exchanges with, $p = n_{p0} + n_{p1} - 2$. On ARCHER2
(128 ranks per node, Cray MPICH through MPItrampoline) the per-node peaks of 14
runs at `1280 x 383 x 384` on 8 to 64 nodes (78 to 190 partners, shared pages
counted once) fit $0.47 + 3.42 \times 10^{-3}\ p$ GiB per rank, plus the
problem's 93.5 GiB spread over the ranks, to 0.01 GiB per rank: 3.4 MiB per
partner.

It is the partners and not the layout or the data per rank: two grids at equal
node count differ by the same 3.1 to 3.4 MiB per partner, and on one node a
grid and its transpose agree. Cray MPICH's own allocations do not account for
it (at most 14 MB per process); the cause is not identified.

At a given device count $P$ the partner count is least on the square grid, and
at 128 ranks per node it is at least $2\sqrt{128 N} - 2$ on $N$ nodes. If the
growth continued past the 190 partners measured, this memory alone would fill a
222 GiB node near 380 partners, as many as `(128, 256)` on 256 nodes has.

## One thread per rank

A design decision, not a measured optimum. The ranks already divide the whole
step, transforms and banded solves alike, so a thread pool in each rank would
divide the same work a second time, on cores that other ranks hold on a full
node.

## Consistent influence matrix (`res.consistent_imm`)

The primitive influence-matrix method's continuity argument (Kleiser-Schumann;
Canuto, Hussaini, Quarteroni & Zang 1988, sec. 7.3) is derived for *continuous*
differentiation operators. Two discrete identities have to hold for the stepped
state's divergence to vanish, $\nabla\cdot\nabla = L_k$ (that is,
$D_1 D_1 = D_2$) and $[D_1, D_2] = 0$; independent Fornberg fits satisfy
neither, and replacing the momentum wall rows by Dirichlet rows leaves a
residual that the divergence's own $D_1$ spreads into the interior. So a state
the legacy path steps carries a truncation-level discrete divergence, largest
at the walls.

The default advances the wall-normal velocity and vorticity and reconstructs
the tangential pair from them, which makes continuity an algebraic identity
(`docs/numerics.md`, "The influence-matrix method"; construction and boundary
conditions: `cartesian._imm_iteration` and the three `_imm_iteration_vw`). The
wall-normal velocity's equation is the fourth-order one of Kim, Moin & Moser
(1987), integrated as two second-order banded solves that commute exactly.

Per geometry:

- **Cartesian**: $(v, \omega_y)$, three banded solves per mode instead of four.
- **Annular**: $(u_r, \omega_r)$, whose two slots share one Helmholtz operator
  ($m_{\mathrm{eff}}^2 = m^2+1$, the spin block's diagonal): three solves
  instead of four, and three band families instead of four.
- **Pipe**: the pair's $-2im/r^2$ spin coupling cannot be lagged near the axis
  (contraction 1.13), so the **spin quad** $(\Phi_\pm, \omega_\pm)$ is advanced
  through the $H_{k,\pm}$ families, which diagonalize that coupling exactly:
  five solves over three band families, with the quad's two free wall
  differences taken from the corrector iterate (four wall values against two
  conditions).

Both formulations observe the same physical state, since the evolved scalars
are derived from the carried velocity at the top of each corrector pass. The
one exception is internal: the pipe also carries the quad's two difference
halves, which the velocity does not determine (`outs.snapshot_embed_carry`).
The influence coefficients cannot be carried, which leaves a bounded
truncation-level approximation in two wall rows per mode
(`cartesian._imm_iteration_vw`).

*Efficacy.* The stepped state's relative divergence is 1.1e-2 to 2.9e-1 at
`ny = 25` and 1.1e-5 to 2.1e-3 at `ny = 97` on the legacy path, over plane
Couette, Taylor-Couette and pipe flow at `fd_order = 8`, and at most 1.3e-14
with the default, following no $h^p$ law (`tests/test_imm_continuity.py`). The
temporal order is restored too: from a relaxed state, plane Couette flow's
iterative-CN error at `dt = 0.01` falls from 1.3e-2, at an order of 0.4 to 0.7,
to 6.3e-6 at order 2, and Taylor-Couette and pipe flow likewise
(`tests/test_temporal_order.py`).

*Price.* What continuity gains, the tangential momentum combination that is not
imposed loses. An upper bound on that loss, the `CHI-MOM` figure of
`tests/test_imm_continuity.py`, falls from 1.4e-2 at `ny = 25` to 2.6e-4 at
`ny = 97`, with no plateau, which would mean an error of formulation. Nothing
reads the residual back, so it neither accumulates nor re-excites, and the
stepped energy budget closes to within 4 % of the legacy scheme's residual or
better (`tests/test_energy_budget.py`). Per Cartesian mode the pressure's
discrete work is

```math
\langle \mathbf{u}, G_h p\rangle = -\langle \nabla_h\cdot
\mathbf{u}, p\rangle + \mathrm{Re}\, v^H \left(W D_1 + D_1^T W
\right) p ,
```

so on an exactly solenoidal field only the closure defect of $D_1$ against the
quadrature weights $W$ is left (the cylindrical forms carry the radial
weights). The reconstruction's $1/k^2$ ($1/(k_z^2 + m^2/r^2)$ in the
cylindrical geometries) amplifies the gravest mode by $1/k_{\min}$, $O(1-10)$
for typical boxes.

*Cost.* The solve count falls on the Cartesian and annular geometries and rises
on the pipe, the one place where the default costs time (the
`_cylindrical_stepping` Design notes, "The spin quad's throughput"). Operator
storage falls everywhere; against that, $L(Lv)$ is applied in the explicit
half.

*Rejected alternatives*: `cartesian._imm_iteration` ("Why not repair the
primitive scheme") and the `annular` Design notes ("Decoupling the pair").

## The split corrector stays opt-in

At a practical `dt` the unsplit corrector converges in 1 to 2 iterations for
every flow, a total-field Dean flow and a high-Wi viscoelastic one included, so
the split has nothing to save: on a GPU it is a few % slower at production
sizes, more on small problems. It pays off only once `dt` pushes the unsplit
corrector to `max_corrector_iterations`: Dean flow at `dt = 0.15`, an
unrealistically large step, where the unsplit corrector fails at its cap and
the split one converges without a transform.

## Where the cnab2 step bound binds

On the pipe the rigged-CGL radial grid raises the largest stable cnab2 `dt`
from 0.0125 to 0.0175 (`32^3`, `Re = 1800`); `iterative-cn` runs there at an
azimuthal CFL of 1.5 to 2, at a growing corrector cost. Counter-rotating
Taylor-Couette flow needs a `dt` about 8 times smaller, and diverges above it
with the coupling corrector still converged, so the fallback typically does not
fire.

## Implicit mean-flow coupling

Decisive for a total-field flow: Dean flow at `nz = 64`, `dt = 0.15` (an
azimuthal CFL of the mean flow of about 0.5) is not finite by `t = 4` without
the coupling and matches `iterative-cn` with it, at about 4 FFT-free iterations
per step. It is neutral where the fluctuations set the limit (the pipe near the
axis), and only slows the blow-up of counter-rotating Taylor-Couette flow.

## The default implicitness

The solver's own one-step propagator follows the formula for `1 - |mu|` to four
digits in `dt` and *c*. On the pipe at `Re = 1`, `dt = 0.01`, `nr = 64`, the
stiffest mode loses 3.8e-5 of its amplitude per step at `c = 0.5` and 4.4e-4 at
the default 0.5001, and the gap widens with every refinement. The same mode
appears in plane Couette and Taylor-Couette flow, and under the legacy
`res.consistent_imm = False`.

The first-order coefficient `B` is 1.3 (pipe) and 0.33 (plane Couette) in the
configuration of `tests/test_temporal_order.py`, so the default's first-order
term stays below the second-order error for `dt` above about 5e-4, and the
errors measured at `dt` from 0.0025 to 0.01 are within 10 % of the trapezoidal
rule's. Rejected: `c = 0.501`, whose first-order term overtakes the
second-order error below a `dt` of 3e-3 to 5e-3, and `c = 0.51`, which is first
order over the whole practical range.

## The azimuthal wedge is resolved, not decimated

The FFT is index-based and never sees $\theta$: it returns one period of the
field it was handed. Every retained harmonic being a multiple of `m0`, that
period *is* the wedge, so the `nz` (dealiased `nz_padded`) points span
$[0, 2\pi/m_0)$ at spacing `lz/nz`, `m0` times finer than the full circle at
the same `nz`. Equivalently the code solves in
$\phi = m_0 \theta \in [0, 2\pi)$, with `m0` entering only where a physical
wavenumber (`Fourier.m`) or length (`lz`) is needed. The `wedge_nonlinear` case
of `tests/test_wedge.py` fails on a wedge decimated over the full azimuth,
whose pseudo-spectral product would use an `m0` times too coarse grid.
