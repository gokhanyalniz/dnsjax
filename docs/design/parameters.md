# Defaults and parameters

## Choosing the device grid

The `np1` exchange moves 2.654 MB per device per forward and inverse pair at
`64 x 144 x 144` on four devices, against `np0`'s 1.769 MB. On a CPU with four
or eight ranks the cost per exchange dominates the volume: a 2D grid costs 9 to
19 % against the best 1D one, while the $3/2$ in volume between the two 1D
grids is worth some 18 % of the transform pair and a few per cent of the step.
On ARCHER2 (hardware: `docs/scaling.md`, "Strong scaling on ARCHER2"; 128 ranks
per node, Cray MPICH) at `1280 x 383 x 384` the fastest grid on 1, 2 and 4
nodes was `(128, n)`: the largest `np0` dividing the rank count that pads the
383 wall-normal points by only the one point any split of them needs, with the
rest on `np1`, whose groups of `n` consecutive ranks still fall inside a node.
The node-aligned `(n, 128)` was the slowest that fit, 22 to 25 % behind on two
and four nodes (one node: `(2, 64)` 30 % behind `(128, 1)`), and `(1, 256)` did
not fit in two nodes' memory. `(128, n)` had the fastest mean on 1 to 16 nodes,
`(64, 2n)` 2 to 8 % behind it from 2 to 16. On 32 nodes `(128, 32)` led in
three of its four runs (80.6 to 86.5 s per time unit against 86.9 and 87.1);
the fourth, an outlier at 116.1, puts its mean at 92.0.

## Memory per exchange partner

Besides its share of the problem's arrays, a rank holds memory that grows with
the number of ranks it exchanges with, $p = n_{p0} + n_{p1} - 2$. On ARCHER2
(128 ranks per node, Cray MPICH through MPItrampoline) the per-node peaks of
the `1280 x 383 x 384` runs on 8 to 64 nodes (14 runs of `(128, n)` and
`(64, 2n)`, 78 to 190 partners, shared pages counted once) fit
$0.47 + 3.42 \times 10^{-3}\ p$ GiB per rank plus the problem's 93.5 GiB spread
over the ranks, to 0.01 GiB per rank: 3.4 MiB per partner. At equal node count,
hence equal data per rank, the two grids differ by 3.1 to 3.4 MiB per partner.
On one node the factorizations of 128 ranks give 2.9 MiB per partner over 22 to
127 partners, and a grid and its transpose agree, where an effect of the layout
would not. Cray MPICH's own allocations do not account for it (at most 14 MB
per process); the cause is not identified. At a given device count $P$ the
partner count is least on the square grid, and at 128 ranks per node it is at
least $2\sqrt{128 N} - 2$ on $N$ nodes: if the growth continued past the 190
partners measured, this memory alone would fill a 222 GiB node near 380
partners, as `(128, 256)` on 256 nodes has (382).

## One thread per rank

The rule is a design decision; measurement only checks that nothing argues
against it. Plane Couette `64 x 48 x 64`, 30 steps: 2 ranks take 5.2 s at 1
thread against 5.1 s at 8, and 4 ranks 3.2 s at 1 thread against 3.7 s at 4; 1
rank runs 17.3 to 18.1 s/t at 1 thread against 17.6 to 18.0 at 16 (interleaved,
on a 16-core machine).

## Consistent influence matrix (`res.consistent_imm`)

The primitive influence-matrix method's continuity argument (Kleiser-Schumann;
Canuto, Hussaini, Quarteroni & Zang 1988, sec. 7.3) is derived for *continuous*
differentiation operators. Two discrete identities have to hold for the stepped
state's divergence to vanish, $\nabla\cdot\nabla = L_k$ (that is,
$D_1 D_1 = D_2$) and $[D_1, D_2] = 0$; independent Fornberg fits satisfy
neither, and replacing the momentum wall rows by Dirichlet rows leaves a
residual that the divergence's own $D_1$ spreads into the interior. So a state
the legacy path steps carries a truncation-level discrete divergence, largest
at the walls: it converges under refinement and is inert for resolved fields,
but it is not zero.

The default advances the **wall-normal velocity and vorticity** instead of the
three velocity components and *reconstructs* the tangential pair from them.
Continuity is then an algebraic identity, exact at every row including the
walls, for any operator, grid or axis fit, and the pressure is eliminated
discretely, never formed. $D_1$ and $D_2$ stay individually Fornberg-fit and
the band stays at `fd_order`. The wall-normal velocity's equation is the
fourth-order one of Kim, Moin & Moser (1987), integrated as two second-order
banded solves that commute exactly. Tangential no-slip is not imposed but
*emerges* from the reconstruction, so the tangential wall values become a live
diagnostic of the influence matrix.

Per geometry:

- **Cartesian**: $(v, \omega_y)$, three banded solves per mode instead of four.
- **Annular**: $(u_r, \omega_r)$, whose two slots share one Helmholtz operator
  ($m_{\mathrm{eff}}^2 = m^2+1$, the spin block's diagonal): three solves
  instead of four, and three band families instead of four.
- **Pipe**: the pair's $-2im/r^2$ spin coupling cannot be lagged near the axis
  (measured contraction 1.13 on the mirrored fold, 19.1 on a fit in $x = r^2$),
  so the **spin quad** $(\Phi_\pm, \omega_\pm)$ is advanced through the
  $H_{k,\pm}$ families, which diagonalize that coupling exactly: five solves
  over three band families, with the quad's two free wall differences taken
  from the corrector iterate (four wall values against two conditions).

No geometry changes what it observes: the evolved scalars are derived from the
carried velocity at the top of each corrector pass and reconstructed away at
its exit, so snapshots, streams, diagnostics and a resume see the same physical
state under both formulations. The one exception is internal: the pipe also
carries the quad's two difference halves, which the velocity does not determine
(`outs.snapshot_embed_carry`). The influence coefficients cannot be carried,
which leaves a bounded truncation-level approximation in two wall rows per mode
(`cartesian._imm_iteration_vw`). Construction and boundary conditions: the
docstrings of `cartesian._imm_iteration` and of the three `_imm_iteration_vw`.

*Efficacy.* Measured at `fd_order = 8`, one step from a random IC, seed 7 (ten
steps from an axis-regular rolls IC on the pipe;
`tests/test_imm_continuity.py`), the stepped state's relative divergence,
legacy -> default:

| flow | `ny = 25` | `ny = 97` |
|---|---|---|
| plane-couette | 2.2e-2 -> 2.4e-16 | 2.8e-4 -> 1.0e-15 |
| taylor-couette | 2.9e-1 -> 2.2e-15 | 2.1e-3 -> 5.7e-15 |
| pipe | 1.1e-2 -> 1.0e-15 | 1.1e-5 -> 1.3e-14 |

Round-off everywhere, following no $h^p$ law (the mild growth with $N_y$ is the
longer $D_1$ dot product), which is why every bound on the default is asserted
at every `--ny`. The *temporal* order is restored too: from a relaxed state,
plane Couette's iterative-CN self-convergence goes from an error of `1.3e-2`
(`dt = 0.01`) at order ~0.4-0.7 on the legacy path to `6.3e-6` at order 2, and
Taylor-Couette and the pipe likewise (`tests/test_temporal_order.py`).

*Price.* What continuity gains, the tangential momentum combination that is not
imposed loses. The two schemes' answers from one random IC differ at truncation
level and converge under refinement with **no plateau**, which would mean an
error of formulation. The `CHI-MOM` figure of `tests/test_imm_continuity.py`,
an upper bound on that difference in momentum units, is `1.4e-2` at `ny = 25`
and `2.6e-4` at `ny = 97`. Nothing reads the residual back, so it neither
accumulates nor re-excites. The stepped energy budget closes as well or better
on the default (`tests/test_energy_budget.py`: plane Couette `2.6e-3` against
`4.1e-3`, plane Poiseuille `3.6e-4` against `6.2e-4`, Taylor-Couette and the
pipe within 4 %). Per Cartesian mode the pressure's discrete work is

```math
\langle \mathbf{u}, G_h p\rangle = -\langle \nabla_h\cdot
\mathbf{u}, p\rangle + \mathrm{Re}\, v^H \left(W D_1 + D_1^T W
\right) p ,
```

so on an exactly solenoidal field only the closure defect of $D_1$ against the
quadrature weights $W$ is left (the cylindrical forms carry the radial
weights). Operator storage *drops*; against that, $L(Lv)$ is applied in the
explicit half, and the reconstruction's $1/k^2$ ($1/(k_z^2 + m^2/r^2)$ in the
cylindrical geometries) amplifies the gravest mode by $1/k_{\min}$ ($O(1-10)$
for typical boxes).

*Rejected alternatives*, with their measurements: the `cartesian` Design notes
("Routes tried and retired") and the `annular` ones ("Decoupling the pair").

*Step cost.* The solve count falls on the Cartesian and annular geometries and
rises on the pipe, the one place where the default costs time ("The spin quad's
throughput"). Against that, the corrector contracts in fewer iterations: with
the formulation the only difference, the pipe's `c/it` falls from 1.00 to 0.10
and Taylor-Couette's from 0.09 to 0.00, because the reconstruction removes the
projection error the corrector was working against. (One configuration each: a
bonus, not a guarantee.)

## The split corrector stays opt-in

At realistic `dt` the unsplit corrector converges in ~1-2 iterations for
*every* flow (measured, a total-field Dean flow and a high-Wi viscoelastic one
included: unsplit `c` stays 2-3, far from the cap, at `dt = 0.01`), so it is
both correct and faster — the split measured a few % slower at production sizes
on GPU, up to tens of % on small problems. The split pays off only once `dt` is
pushed far enough that the unsplit corrector approaches
`max_corrector_iterations`: Dean at `dt = 0.15`, an unrealistically large step,
where the unsplit corrector hits the cap (`c = 10`) and fails while the split
converges it FFT-free.

## Where the cnab2 step bound binds

On the pipe, the rigged-CGL radial grid raises the admissible cnab2 `dt` from
`dt* ~ 0.0125` to `0.0175` at `32^3`, `Re = 1800`, while `iterative-cn` rides
`CFL_th ~ 1.5-2` there at growing corrector cost. Counter-rotating
Taylor-Couette needs a `dt` ~8x smaller; at coarser resolution the induced
corrector stress can trip the fallback into rescuing single steps (`ny = 32`
completes via fallbacks, while `ny = 48` diverges with the corrector still
converged).

## Implicit mean-flow coupling

Decisive for a total-field Dean flow: at `nz = 64`, `dt = 0.15` (mean-flow
`CFL_th ~ 0.5`) the coupling off NaNs by `t ~ 4` while the coupling on runs
clean, matching `iterative-cn` at ~4 FFT-free Picard iterations per step
against its ~4 FFT evaluations. Neutral where the limit is fluctuation-driven
(the pipe near the axis), and only mildly slowing the counter-rotating
Taylor-Couette blow-up.

## The default implicitness

Measured on the solver's own one-step propagator (pipe, `Re = 1`, `dt = 0.01`,
`fd_order = 4`), the trapezoidal rule's `1 - |mu|` is `6.3e-4` at `nr = 32`,
`3.8e-5` at `nr = 64` and `1.5e-5` at `Re = 100` / `nr = 256`, following the
formula to four digits in `dt` and *c*; the same mode appears in plane Couette
and Taylor-Couette and on the legacy `res.consistent_imm = False` path. At the
default `c = 0.5001` it is `1.0e-3` at `nr = 32` and `4.4e-4` at `nr = 64`, 11x
the trapezoidal value there, the gap widening with every refinement. In the
`tests/test_temporal_order.py` configuration the first-order coefficient `B` is
1.3 (pipe) and 0.33 (plane Couette), so at the default it stays below the
second-order error for `dt` above ~5e-4: the measured errors are within 10 % of
the trapezoidal rule's (smaller, in fact) at `dt = 0.01 ... 0.0025`, orders
2.04-2.16, which that study guards. `c = 0.501` buys a ten times firmer floor
for a ten times larger first-order term, which overtakes the second-order error
below `dt` ~ 3e-3 to 5e-3; `c = 0.51` is first order over the whole practical
range (errors 2-20x the trapezoidal rule's).

## The azimuthal wedge is resolved, not decimated

The FFT is purely index-based and never sees $\theta$, so it maps mode index
$j$ to grid index $p$ and returns one period of the field it was handed. Every
retained harmonic being a multiple of `m0`, that period *is* the wedge: the
`nz` (dealiased `nz_padded`) points span $[0, 2\pi/m_0)$ at spacing `lz/nz`,
`m0` times *finer* than the full circle at the same `nz`, exactly what
resolving `m0` times higher wavenumbers requires. Equivalently the code solves
in $\phi = m_0 \theta \in [0, 2\pi)$, with `m0` entering only where a physical
wavenumber (`Fourier.m`) or length (`lz`) is needed, and every `geo.lz`
consumer follows automatically (the CFL azimuthal spacing `nz/lz`, the
random-field and localized-rolls generators, the `analysis._core` lengths).
Pinned end to end by the `wedge_nonlinear` case in `tests/test_wedge.py`: a
wedge decimated over the full azimuth would evaluate the pseudo-spectral
product on an `m0`-times too coarse grid and fail it outright.
