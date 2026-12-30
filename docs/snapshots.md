# Snapshots and external data access

The on-disk format, how a run resumes from one, the `dnsjax-info`
command that prints a snapshot's metadata, the NumPy-only reading API,
and the importer that packs a field produced elsewhere into a valid
snapshot. Start at the [README](../README.md) for the solver itself.

## The format

A snapshot is a **single uncompressed tar archive** (format version 6)
wrapping a **zarr3** store, a JSON metadata member (parameters, grid,
lineage, and the writing code's git revision), and one contiguous chunk
per state component, stored **in the solver's native spectral layout**
at true (unpadded) mode counts — saving, loading, and reading never
transpose — and in **physical components** for every geometry, the
cylindrical and annular ones included. The embedded parameters are the
flow-relevant, resolved values under their public names, the same
representation the startup printout and `--sample-toml` use; a snapshot
of an older format version is rejected, not translated. Each device
writes its disjoint byte ranges into the one file in parallel, either
concurrently (the default, for POSIX and parallel filesystems) or rank
by rank (`outs.snapshot_write_mode = "serial"`, for filesystems where
concurrent writes are unsafe). The bytes land in `<name>.tar.partial`
and are renamed into place only once complete and `fsync`-ed, so a
killed job leaves the previous snapshot intact and never a truncated
archive that could pass for a valid one. A write that fails with a
transient filesystem error (a parallel filesystem's client evicted, a
server failing over) is retried for up to 15.5 minutes before the run
ends on it. On read, the chunk layout is checked against the metadata,
and a damaged archive raises an error naming the file and the cause.
The layout, the write path (the reshard onto the file's layout,
GPUDirect Storage, the retries) and the metadata: the
[`dnsjax.snapshot`](../src/dnsjax/snapshot.py) module docstring; the
read checks: [Truncated archives](design/runs-and-snapshots.md#truncated-archives).

The archive is readable with ordinary tools — `tar xf` yields a valid
zarr3 store, and in the worst case each chunk is raw little-endian
complex data for `numpy.fromfile`.

### What is stored

The stored field is the spectral **perturbation** $\mathbf{u}'$ for the
base-flow systems (the laminar state is a zero array) and the **total**
field for a force-driven one. Each flow declares which
(`FlowSpec.total_field`); the JAX-free registry lists the set as
`dnsjax.flows.registry.total_field_systems`.

A snapshot can hold one more array beside the state, `carry/`: what the
solver carries from one step to the next and the velocity does not
determine. Nothing that reads the state sees it; the solver's own resume
does, and then continues the trajectory to round-off.

- Under `cnab2` it is the nonlinear term of the previous step, which the
  scheme combines with the current one. It has as many components as the
  state, so **a `cnab2` snapshot is twice the size of an `iterative-cn`
  one** (on the pipe, eight fields instead of five).
- On the pipe, and any flow built on its stepping, it is two fields that
  the default time stepper evolves rather than deriving them from the
  velocity (the `_cylindrical_stepping` module documents them), under
  either scheme.

`outs.snapshot_embed_carry = false` leaves the array out, where the disk
space matters more than an exact continuation. A resume without it takes
its first step with `iterative-cn`, as every new `cnab2` run does, and so
departs from the uninterrupted run by the difference between the two
schemes over that one step; the pipe re-derives its two fields from the
velocity, a one-off change of truncation size. The same happens for a
snapshot that a script or an older version wrote, for an initial
condition, and for any resume that starts a new trajectory, a re-grid
included. A line that starts with `Resume:` in the solver's output says
which of the two a resume did. A changed `step.dt` still uses the stored
term, weighted for the two step sizes.

### Other files in the same container

The **reduced-resolution snapshots** of the `[lowres]` section
(`lowres/lowres_<it>.tar`;
[Running](running.md#reduced-resolution-snapshots)) use this format and
its writer; what a file holds: the [`lowres`](../src/dnsjax/lowres.py)
module docstring. They are output, not checkpoints: `init.snapshot`
refuses one.

Another entry point may write arrays of its own in the same container
(3-D spectra, say, or budget cubes). Such an array, y-major like a
state, carries a metadata `kind` naming what it is, and every field
reader and `init.snapshot` refuses it by that name. A state snapshot
carries no `kind`, so every file written before the field existed still
reads as one.

## Resume and re-gridding

Resume is agnostic to the device count (precision must match — a
mismatch rejects), and re-grids **every changed axis** on load: the
wall-normal grid by interpolation — spectrally when both grids are
CGL-family (rebuilt in float64 from the recorded grid parameters, so a
single-precision run takes the spectral route too; the log line names
the route), by a local order-`fd_order` stencil for tanh or custom
grids — and each Fourier axis by inserting or dropping modes at its
high-wavenumber end, so a state can be picked up at a different
resolution (which, being a `res` change, starts a new trajectory rather
than continuing one). How a recorded extension section bears on a
resume: [Parameter layering](configuration.md).

`stop.max_sim_time` is a horizon measured from the run's own initial
condition rather than an absolute clock reading, so a resume asks for
that much *more* integration whatever time the snapshot carries — one
value serves an ensemble whose members were harvested at different
times. A run split across several launches therefore gets the whole
horizon again at each one; a fixed absolute end time is expressed by
shortening `max_sim_time` on the resume.

## Inspecting a snapshot

`dnsjax-info`, a console script installed with the package, prints a
snapshot's metadata and embedded stats without reading the state: it
reads the tar headers and the two JSON members alone, whatever the
state's size, and imports neither JAX nor NumPy. It takes any file of
this format, a reduced-resolution one included.

```bash
uv run dnsjax-info state00016.tar        # every record, TOML-shaped params
uv run dnsjax-info --time state*.tar     # t, it, isnap, step.dt: a row per file
uv run dnsjax-info --time --provenance --stats state*.tar
uv run dnsjax-info --raw state00016.tar  # the stored JSON, for programs
```

`--time` keeps the records that change from one snapshot to the next
within a run, `--provenance` adds those that change from one run segment
to the next (the code revision, the device layout, where the segment
started), and `--stats` adds the embedded diagnostics. `--raw` prints
JSON: the metadata member exactly as stored, or, with the other flags,
the selected records at their stored paths, one object per line for
several files. The views and the JSON shapes: the
[`dnsjax.tools.snapshot_info`](../src/dnsjax/tools/snapshot_info.py)
module docstring.

## Reading a snapshot without JAX

For post-processing, `dnsjax.analysis.snapshot_export.read_state` reads a
snapshot into NumPy arrays **without importing JAX or the solver runtime**,
pulling only the requested data off disk:

```python
from dnsjax.analysis.snapshot_export import read_state

data = read_state("state00001.tar")   # NumPy only — no JAX, no solver
u_z, u_r, u_theta = data.physical     # pipe: real fields, native (r, θ, z)
r, theta, z = data.physical_coords    # matching coordinate arrays
re = data.params.phys.re              # embedded parameters

# Cartesian systems return (u_x, u_y, u_z) in the native (y, z, x) layout:
u_x, u_y, u_z = read_state("state00002.tar").physical

# Select components, read only two wall-normal slabs off disk, and also
# return the spectral coefficients:
data = read_state(
    "state00001.tar",
    components=(0,),
    wall_normal_points=(0.2, 0.8),
    return_spectral=True,
)
```

The pipe's radial grid stops short of the axis, so a centreline value is an
interpolation. The mean axial velocity is even in $r$, which makes it
spectrally accurate on the default grids:

```python
from dnsjax.fd import axis_extrapolation_weights

data = read_state("state00001.tar", components=(0,))
r = data.physical_coords[0]
u_z = data.physical[0].mean(axis=(1, 2))   # the mean of the stored u_z'
centre = axis_extrapolation_weights(r, data.params.res.fd_order, "even") @ u_z
```

A field that is not averaged over $\theta$ has no such symmetry at a fixed
angle: pass `None` instead of `"even"`. Inside a script that already runs the
solver, `geometries.wall_bounded.cylindrical.interpolate_to_axis` does the
same for an array of any shape.

The animation below and the README's are made this way, with neither JAX
nor the solver:
the read takes a snapshot and NumPy, the drawing matplotlib
(`scripts/snapshot_figure.py`, in the `plots` group):

<a id="fig-streaks"></a>
<p align="center">
  <img src="figures/channel-streaks.webp" width="820"
       alt="Animation of the streamwise velocity fluctuations in a
            wall-parallel plane of turbulent channel flow at a friction
            Reynolds number of 180.">
</p>
<p align="center"><em>
Streamwise velocity fluctuations in turbulent channel flow at
Re<sub>&tau;</sub> &asymp; 180, in a 4&pi; &times; 2&pi; box, over 10
advective time units: the wall-parallel plane at
<i>y</i> = &minus;0.917, <i>y</i><sup>+</sup> = 14.9.<br>
<a href="../README.md#fig-planes">&#128279;&nbsp;See three planes
stacked in a 3D view.</a>
</em></p>

`read_pressure` reads the pressure member of a reduced-resolution
snapshot the same way, with the same physical/spectral switches and
wall-normal selection.

The companion `dnsjax.analysis.snapshot_ops` module provides `derivative`,
`gradient`, `divergence`, `curl`, and `integrate` that reproduce the
solver's *discrete* operators node-for-node, plus `to_physical` and
`to_spectral` for moving a field between the two representations. On
a flow with a metric of its own they carry it (`GeometryInfo.metric`);
how `integrate` splits one between the cross-section and the streamwise
direction is in its docstring.

Six more names round out the JAX-free API. `read_meta` returns a
snapshot's parsed metadata — resolution, grid, clock, lineage, the
writing code's git revision — and `read_stats` the physical diagnostics
of the state itself, which every state snapshot carries as its own
archive member unless `outs.snapshot_embed_stats` is turned off (a
reduced-resolution file carries none). `read_dat` reads a `.dat`
diagnostic stream (`stats.dat`, `steps.dat`, `corrector.dat`) into its
named columns, and `read_profile` the mean velocity profiles of
`profile.dat` into arrays.
`geometry_info` turns those parameters into the per-geometry axis and
component schema, and `Namespace` is the read-only view they are
returned through: it gives attribute access (`params.phys.re`) and item
access side by side, the latter for stats keys such as `E'` or
`tau'_s,b` that are not valid Python identifiers.

## Importing a field from elsewhere

`dnsjax.analysis.snapshot_import` covers the reverse direction: packing
a velocity field produced elsewhere (by another simulator, say) into a
valid snapshot — for a flow whose state is the velocity alone.

The importer is a library (not a CLI) and **assumes the field is already
in dnsjax's native layout**: components leading, axes $(y, z, x)$ for the
Cartesian and triply-periodic systems and $(r, \theta, z)$ for the
cylindrical and annular flows (pipe, Taylor–Couette) — whose components
are $(u_z, u_r, u_\theta)$ — so any axis permutation and component
reordering from the source code's conventions is the caller's first
step. The field is what a snapshot of that flow stores
([What is stored](#what-is-stored)): the perturbation for a base-flow
system, the total field for a force-driven one.

Two conventions. The resolutions are the solver's
nominal (physical) mode counts *without* the 3/2 dealiasing expansion —
never include dealiasing zero-padding in the field or the resolution
parameters — and every Fourier count must be **even**, so resample an
odd-sized source axis before importing it. And every wall-bounded flow
needs its wall-normal/radial grid points, **ascending** in dnsjax's
convention: bottom wall $-1$ to top wall $+1$ (Cartesian), near-axis to
the outer wall on $(0, 1]$ (the pipe), inner to outer radius (the
annulus); the triply-periodic systems take no grid. Parameters
go by the flow's public names, exactly as on the CLI:

```python
import numpy as np

from dnsjax.analysis.snapshot_import import convert_field_to_snapshot

# Plane-Couette: perturbation u' with components (u_x, u_y, u_z) over
# native axes (y, z, x) — shape (3, ny, nz, nx) — already in dnsjax's
# layout, sampled on the ascending wall-normal grid ys of length ny.
u = np.load("external_field.npy")           # (3, 65, 128, 128)
ys = -np.cos(np.linspace(0.0, np.pi, 65))   # CGL: -1 (bottom) → +1 (top)
convert_field_to_snapshot(
    u, "ic_plane_couette.tar",
    system="plane-couette", nx=128, ny=65, nz=128,
    lx=4.0, lz=4.0, wall_normal_grid=ys, re=400.0,
    space="physical",
)

# Pipe: (u_z, u_r, u_θ) over (r, θ, z), shape (3, nr, ntheta, nz); lz
# is the axial period (the sole free length — the azimuthal extent is
# the wedge 2π/m0), and rs ascends over the radii on (0, 1].
convert_field_to_snapshot(
    u_pipe, "ic_pipe.tar",
    system="pipe", nz=96, nr=49, ntheta=128,
    lz=6.0, m0=1, wall_normal_grid=rs, re=3000.0,
    space="physical",
)

# Taylor-Couette: same layout and resolution names as the pipe, driven
# by re1/re2/eta; rs_tc ascends from r_in = η/(1−η) to r_out = 1/(1−η).
convert_field_to_snapshot(
    u_tc, "ic_taylor_couette.tar",
    system="taylor-couette", nz=64, nr=49, ntheta=128,
    lz=4.0, wall_normal_grid=rs_tc,
    re1=400.0, re2=-200.0, eta=0.875,
    space="physical",
)
```

`space="spectral"` accepts already-transformed input in the same axis
order, with one restriction on where the half spectrum may sit: only the
**last** axis (the streamwise `nx` / axial `nz` slot) is the real-FFT
axis, holding its `n//2` non-negative modes (`nx//2`, or `nz//2` on the
pipe and the annulus; Nyquist optional, dropped); the other Fourier axes
must carry full two-sided spectra, and `input_norm` names the source's
FFT normalization. A source that
`rfft`-ed a different axis must be permuted so its half axis lands last.
The result is an ordinary snapshot: start a run from it with
`--init.snapshot ic_plane_couette.tar` (a wall-normal grid differing from
the run's is re-gridded at load).
