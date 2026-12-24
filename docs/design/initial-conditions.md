# Initial conditions and transient growth

## `ic.mean_mode`

### Compatible and violating starts, measured

Plane Poiseuille flow at `re = 400`, `ny = 65`, `fd_order = 6`,
`constant_bulk_velocity`, `dt = 2e-4`, an otherwise laminar state carrying one
mean-mode profile of peak `0.05`. Both profiles, $\sin(\pi y)$ and $y(1-y^2)$,
are odd in $y$, so both have zero bulk and equal wall shears and leave the two
held-bulk rows inert; they differ only in $\partial_y^2\delta(\pm 1)$, which is
0 for the first and $\mp 6$ (scaled) for the second.

The wall shear of the compatible start changes linearly in $t$, that of the
violating one as $\sqrt{t}$, the adjustment layer of thickness $\sqrt{\nu t}$,
by 80 to 550 times as much between $t = 0.0002$ and 0.02. The excursion reaches
a physical diagnostic: the applied driving `-dPds'` peaks at 3.7e-7 for the
violating start against 2.0e-12 for the compatible one, though both hold the
bulk to round-off.

### The four rows are independent, measured

The even quartic $(1-y^2)(5-y^2)$ separates them: it satisfies the two
curvature rows to round-off and violates each of case B's extra ones at $O(1)$.
Laminar plane Poiseuille flow, $1-y^2$, violates **every** row of both cases:
legal as a base flow, never as a perturbation. Of the profiles that satisfy
them, $\sin(k\pi(y+1)/2)$ does case A for every $k$, and $\sin(m\pi y)$ case B
(odd, so both extra rows are inert).

### Projection along a fixed complement

Projecting a candidate along a *fixed* complement is a poor generator: the
natural complement $\mathrm{span}\lbrace (1-y^2),\  y(1-y^2)\rbrace$ is
exactly where a windowed random draw puts its near-wall curvature, so the
"correction" comes out an order of magnitude larger than the input and the
profile degenerates into a fixed polynomial shape.

### The kernel floor

At an extreme `random_wall_smoothness` (the filter's own $s_w$, not the
periodic $s$) the filter keeps only four or five wall-normal modes, and the
four constraint rows of case B become linearly dependent after smoothing, which
makes `C K C^T` singular. `_KERNEL_FLOOR` is a white component *inside* the
wall-vanishing space (it keeps the window factor), so it restores full rank
without breaking no-slip. At `1e-5` it holds `cond(C K C^T)` at 1.3e11 for
`s_w` from 0.95 to 0.99, ten times below the value at `1e-6`. At the default
`s_w = 0.4` it is invisible: the same step from `1e-6` moves the projected
draw's retained energy by 0.1 %.

### The compatibility tolerance

A profile that is compatible in the *continuum* still has a discrete residual
at truncation level, so `COMPAT_TOL` is measured, not set to an epsilon. Over
the compatible families ($\sin(k\pi (y+1)/2)$ for case A, $\sin(m\pi y)$ for
case B), restricted to modes with at least 8 points per wavelength, at
`fd_order` 4, 6 and 8 on 17 to 129 points, the worst relative residual is
5.6e-4 (17 points, tanh grid); it falls with `ny` down to round-off, which the
CGL grid's near-wall `D_2` entries amplify like `ny^4`. A profile that violates
a relation scores $O(1)$, so `5e-3` lies about a decade above the worst
compatible case and two below a violating one. An *unresolved* profile (~2
points per wavelength) scores `1.0` and is rejected, correctly: the grid cannot
carry it compatibly.

## `ic.random_field`

### Two knobs, not one

$A$ and the wall-normal filter follow different laws ($A$ is an amplitude and
the filter's weight an energy; $j$ counts modes where $|k|$ carries units), but
what forces two *numbers* is that $s$ moves a long way between uses while $s_w$
should not move at all. In the plane-Poiseuille $4\pi \times 2\pi$ box,
`init.random_smoothness = 0.4` puts 92 % of a mean-free perturbation's energy
inside $|k_z| \le 2$, while $s = 0.022$, a near-wall perturbation's value,
peaks at $\lambda^+ \approx 50$. Lowering $s_w$ with it would move the
wall-normal profile *away* from the wall ("The window sets the wall-normal
distribution" below), and $s_w$ also keeps grid-white Nyquist content out of
the legacy IMM boundary term (`tests/test_imm_continuity.py`). The
triply-periodic family has neither a filter nor a wall window: it carries
$|k_y|$ in $A$ and takes $s$ alone.

### Shape is not growth

Neither smoothness default is fitted to the $(y, k)$ shape a turbulent
difference field settles into, because that shape does not predict growth. At
the minimal plane-Couette box of Hamilton, Kim & Waleffe (*J. Fluid Mech.*
**287**, 317, 1995; $Re_\tau \approx 34$) the shape score peaks at
$s \approx 0.15$, while over 60 advective units the difference energy gains
2.07 decades at $s = 0.4$, 1.15 at 0.15 and 0.09 at 0.04 (two seeds each), the
seeds lying at $\lambda^{\ast+} = 218, 69, 17$ in a box 128 wall units wide. An
attractor's small-scale content is sustained by transfer from larger scales,
and energy seeded well below the scales the box can sustain goes to $k^2/Re$
first. Hence a turbulent partner's $s$ keeps a margin above the grid scale as
well as below the minimal unit.

### The scale-dependent window, measured

`random_wall_confinement` improves the $(y, k)$ overlap at both
$Re_\tau = 178.6$ and 34, and at the minimal box, where growth is measurable,
it is neutral: the same decades over 60 units with and without it, for both
seeds.

### The window sets the wall-normal distribution

Sweeping the filter's $s_w$ over $0.4 \to 0.01$ moves the energy-weighted
median wall distance of a windowed draw by under 5 %, and the wrong way: the
bare energy window $(1 - y^2)^2$ alone reproduces the full generator's profile.
Only the window can move it, since $1 - y^2$ peaks at the centre for any
$s_w$; hence the scale-dependent window (`scaled_wall_window`) rather than a
smaller `wall_smoothness`.

### Real products, measured

A mixed real-complex product copies the real matrix to complex for every mode,
about 7 MB per mode at `ny = 383`, which ranks sharing a cache turn into memory
traffic. `real_product` makes no copy.

### Per-mode keys, not one stream

NumPy has no random access into a single PRNG stream, so each mode draws from
its own key. A JAX version of these generators would use
`jax_threefry_partitionable` with a replicated key and draws under
`out_shardings` instead, which partitions one stream across devices directly.

## `analysis.transient_growth`

### The near-wall artefact, by scheme

Measured on a quasi-Keplerian Taylor-Couette flow, $\eta = 0.71$, $Re_i = 10^4$
and $Re_o = 7968.5$ ($R_\Omega = -1.2$), at $m = 4$, $k_z = 0$ and
`fd_order = 8`, with `--tg.dt 0.01`. The optimum is $G_{\max} = 13.042$ at
$t_{\mathrm{opt}} = 27.14$ under either scheme and at every resolution here,
and the profile $U_\theta = a_0 r + b_0/r$ has the largest strain rate
$b_0/r_i^2 = 0.358$, which bounds the continuum's numerical abscissa $\omega$:

| $N_y$ | scheme | early peak of $G$ | $\omega$ |
|---|---|---|---|
| 64 | default | 1.38 at t = 0.45 | +0.60 |
| 256 | default | 1.08 at t = 0.05 | +7.59 |
| 64 | legacy | 20.65 at t = 0.34 | +16.8 |
| 128 | legacy | none | +0.093 |

An $\omega$ above the bound measures the discrete operator's near-wall growth,
not the flow's. Under the default scheme that growth rises with $N_y$ while the
bump it drives stays below 1.4 and $G_{\max}$ converges ($G$ over $t \ge 4$ to
5.1e-4 at $N_y = 64$ and 2.1e-6 at 128, against 256). On the legacy path the
spike exceeds the physical peak at $N_y = 64$; at 128 the window keeps it out
from `--tg.dt 0.01` up and lets it back in at 0.003 ($\omega = 11.5$), and at
256 the path finds no clean rank gap at the default tolerances.

`--tg.dt` moves the rank gap in no fixed direction: from 0.003 to 0.03 at
$N_y = 128$ it widens from 8.7e3 to 4.2e4 on the legacy path and stays between
1.2e10 and 1.7e10 under the default scheme.
