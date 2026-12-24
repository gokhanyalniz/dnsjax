# Initial conditions and transient growth

## `ic.mean_mode`

### Compatible and violating starts, measured

Plane Poiseuille at `re = 400`, `ny = 65`, `fd_order = 6`,
`constant_bulk_velocity`, `dt = 2e-4`, an otherwise laminar state carrying one
mean-mode profile of peak `0.05`. Both profiles are **odd** in $y$, so both
have zero bulk and equal wall shears and leave the two held-bulk rows inert;
they differ only in $\partial_y^2\delta(\pm 1)$, which is $0$ for
$\sin(\pi y)$ and $\mp 6$ (scaled) for $y(1-y^2)$. The change
$\tau_{s,b}'(t) - \tau_{s,b}'(0)$:

| $t$ | 0.0002 | 0.001 | 0.005 | 0.02 | |
|---|---|---|---|---|---|
| compatible | 1.9e-9 | 9.7e-9 | 4.8e-8 | 1.9e-7 | linear in $t$ |
| violating | 1.1e-6 | 3.5e-6 | 7.8e-6 | 1.5e-5 | as $\sqrt{t}$ |

The violating trace over $\sqrt{t}$ is flat to 1.5 % across two decades: the
$\sqrt{\nu t}$ adjustment layer. The excursion is 80-550 times larger, most at
the earliest times, and it contaminates a physical diagnostic: the applied
driving `-dPds'` peaks at `3.7e-7` for the violating start against `2.0e-12`
for the compatible one, though both hold the bulk at `9e-18`.

### The four rows are independent, measured

Test profiles at `cgl`/`ny = 65`/`fd_order = 6`: $\sin(k\pi(y+1)/2)$ satisfies
case A for every $k$; $\sin(m\pi y)$ satisfies case B (odd, so both extra rows
are inert). The even quartic $(1-y^2)(5-y^2)$ separates them — machine-exact on
the two curvature rows and $O(1)$ on each of case B's extras (`1.000` and
`0.640`, its wall shears being $\mp 8$ and its bulk `6.4`) — which is what
makes the four rows independent statements. Laminar plane-Poiseuille $1-y^2$
violates **every** row of both cases (`1, 1` and `1, 1, 1, 0.667`): legal as a
base flow, never as a perturbation.

### Projection along a fixed complement

Projecting a candidate along a *fixed* complement is a poor generator: the
natural complement $\mathrm{span}\lbrace (1-y^2),\  y(1-y^2)\rbrace$ is
exactly where a windowed random draw puts its near-wall curvature, so the
"correction" comes out an order of magnitude larger than the input and the
profile degenerates into a fixed polynomial shape.

### The kernel floor

At an extreme `random_wall_smoothness` (the filter's own $s_w$, not the
periodic $s$) the filter keeps only four or five wall-normal modes (index 6 at
`s_w = 0.95`, 4 at `0.99`, `ny = 65`), and the four constraint rows of case B
become linearly dependent after smoothing, which makes `C K C^T` singular.
`_KERNEL_FLOOR` is a white component *inside* the wall-vanishing space (it
keeps the window factor), so it restores full rank without breaking no-slip. At
the default `s_w = 0.4` it is invisible: raising it from `1e-6` to `1e-5` moved
the projected draw's retained energy by 0.1 %, and lowered `cond(C K C^T)` from
1.3e12 to 1.3e11 at `s_w = 0.95`-`0.99`, which the fourth row needed.

### The compatibility tolerance

A profile that is compatible in the *continuum* still has a discrete residual
at truncation level, so `COMPAT_TOL` is measured, not set to an epsilon. The
worst relative residual over the compatible families ($\sin(k\pi (y+1)/2)$ for
case A, $\sin(m\pi y)$ for case B), restricted to modes with at least 8 points
per wavelength, over `fd_order` 4, 6 and 8:

| `ny` | 17 | 25 | 33 | 65 | 129 |
|---|---|---|---|---|---|
| cgl | 2.9e-4 | 4.3e-5 | 1.1e-5 | 3.6e-7 | 1.1e-8 |
| tanh | 5.6e-4 | 8.2e-5 | 1.4e-4 | 4.9e-6 | 1.7e-6 |

At large `ny` the floor is round-off, the CGL grid's near-wall `D_2` entries
growing like `ny^4`. A profile that violates a relation scores $O(1)$, so
`5e-3` lies about a decade above the worst compatible case and two below a
violating one. An *unresolved* profile (~2 points per wavelength) scores `1.0`
and is rejected, correctly: the grid cannot carry it compatibly.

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
the legacy IMM boundary term (`tests/test_imm_continuity.py`). So $s$ buys a
physical correlation length where there is a box length to measure it against,
and $s_w$ a polynomial-degree cutoff where there is not. The triply-periodic
family has neither a filter nor a wall window: it carries $|k_y|$ in $A$ and
takes $s$ alone.

### Shape is not growth

Neither smoothness default is fitted to the $(y, k)$ shape a turbulent
difference field settles into (scored against recorded ensembles), because that
shape is not a growth predictor: at the minimal plane-Couette box of Hamilton,
Kim & Waleffe (*J. Fluid Mech.* **287**, 317, 1995; $Re_\tau \approx 34$) the
score peaks at $s \approx 0.15$, while over 60 advective units the difference
energy gains 2.07 decades at $s = 0.4$, 1.15 at 0.15 and 0.09 at 0.04 (two
seeds, both) — a seed placed at $\lambda^{\ast+} = 218, 69, 17$ in a box whose
own span is 128 wall units. An attractor's small-scale content is sustained by
transfer from larger scales, and energy seeded well below the scales the box
can sustain goes to $k^2/Re$ first. Hence a turbulent partner's $s$ keeps a
margin above the grid scale as well as below the minimal unit.

### The scale-dependent window, measured

`random_wall_confinement` improves the $(y, k)$ overlap at both
$Re_\tau = 178.6$ and 34, and at the minimal box, where growth is measurable,
it is exactly neutral (2.07 and 1.65 decades over 60 units with it, the same
two numbers without).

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
traffic. At the per-rank block of a `1280 x 383 x 384` run on
`(np0, np1) = (64, 1)` the generator took 2.4-2.7 s with those copies and takes
1.5 s without them (one process, `7 x 640` modes); with eight ranks on eight
cores (`6 x 320` modes each), 7.0 s and 3.7 s.

### Per-mode keys, not one stream

NumPy has no random access into a single PRNG stream, so each mode draws from
its own key. A JAX version of these generators would use
`jax_threefry_partitionable` with a replicated key and draws under
`out_shardings` instead, which partitions one stream across devices directly.

## `analysis.transient_growth`

### The near-wall artefact, by scheme

Measured on a quasi-Keplerian Taylor-Couette flow, $\eta = 0.71$, $Re_i = 10^4$
and $Re_o = 7968.5$ ($R_\Omega = -1.2$), at $m = 4$, $k_z = 0$ and
`fd_order = 8`, with `--tg.dt 0.01` unless stated: $G(t)$ on 61 times to
$t = 60$, and on 81 to $t = 4$ for the early peak. The optimum is
$G_{\max} = 13.042$ at $t_{\mathrm{opt}} = 27.14$ in every row, and the profile
$U_\theta = a_0 r + b_0/r$ has the largest strain rate $b_0/r_i^2 = 0.358$,
which bounds the continuum's numerical abscissa $\omega$:

| $N_y$ | scheme | $G$, $t \ge 4$ | early peak | $\omega$ |
|---|---|---|---|---|
| 64 | default | 5.1e-4 | 1.38 at t = 0.45 | +0.60 |
| 128 | default | 2.1e-6 | 1.36 at t = 0.10 | +2.37 |
| 256 | default | reference | 1.08 at t = 0.05 | +7.59 |
| 64 | legacy | 5.3e-5 | 20.65 at t = 0.34 | +16.8 |
| 128 | legacy | 2.4e-7 | none | +0.093 |

($G$: the largest relative departure from the reference curve over $t \ge 4$;
early peak: the first local maximum of the samples on $[0, 4]$, every 0.05,
"none" where $G$ rises to $t = 4$.) At $N_y = 256$ the legacy path finds no
clean rank gap at the default tolerances (a singular-value ratio of 2.1 at the
cutoff). Against `--tg.dt` at $N_y = 128$, $\omega$ and the rank gap:

| `--tg.dt` | default | legacy |
|---|---|---|
| 0.003 | +2.37, 1.7e10 | +11.5, 8.7e3 |
| 0.01 | +2.37, 1.2e10 | +0.093, 1.9e4 |
| 0.03 | +2.22, 1.6e10 | +0.093, 4.2e4 |

Every $\omega$ but the legacy path's at $N_y = 128$ from `--tg.dt 0.01` up
exceeds the bound, so it measures the discrete operator's near-wall growth, not
the flow's. Under the default scheme that growth rises with $N_y$ while the
bump it drives stays below 1.4 and $G_{\max}$ converges; on the legacy path the
spike exceeds the physical peak at $N_y = 64$ and is gone at 128, where the
window keeps it out from `--tg.dt 0.01` up. The default scheme's $G$ and
$\omega$ are the same under the rotational base-flow coupling to four digits;
the legacy path's are not: the rotational coupling (rejected: the
`dnsjax.geometries.wall_bounded._base` Design notes, "The base-flow coupling's
form") gave it $\omega = +81.7$ and an early peak of 10.3 at $t = 0.05$ at
$N_y = 128$, and a step that does not converge at $N_y = 64$ at this `--tg.dt`.
