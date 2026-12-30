# Parameter layering

How the configuration layers combine, what an extension section is, and
where the field-by-field documentation lives. Start at the
[README](../README.md) for the solver itself and at
[`running.md`](running.md) for a worked run.

Configuration is applied in layers, lowest priority first:

**Per-flow defaults → parameters embedded in a resumed snapshot →
`parameters.toml` → command-line flags.**

Only explicitly set fields override a lower layer, and validation runs once
after the final layer. Every layer is parsed against the **selected flow's
parameter surface**: only that flow's parameters exist (an irrelevant key is
a hard error naming the flow), fields go by their geometry-natural public
names (a pipe has `--geo.lz`/`--res.nz`/`--res.nr`/`--res.ntheta` where a
plane channel has `--geo.lx`/`--res.nx`/`--res.ny`/`--res.nz`, and the
`[lowres]` resolution targets follow the same names), and per-flow
defaults (the pipe's moving frame `u_grid = 0.5`, its scheme-dependent
`grid_type`) are materialized before printing or recording. The
parameters that must be known before JAX initializes — the `dist`
fields and `res.double_precision` — are never
inherited from a snapshot, nor are the resume-decision fields
`init.snapshot` and `init.force_resume` (recorded for lineage only) or
the execution-only `solver` section. A snapshot that
records a parameter section nothing installed here registers (a
plugin's, in use when the snapshot was written) refuses to resume
unless `init.force_resume` is set, since that section may define the
trajectory; the startup banner then names what is left out.

A layer can set a field but never unset it: a `None` (`--outs.it_stats
None`) is indistinguishable from not setting the field at all. So every
optional output cadence is off at `0` as well as unset: that is how a
resume switches off a cadence it inherited from its snapshot, and how a
command line overrides one set in `parameters.toml`. The cadences are:

- `outs.it_stats`, `it_profile`, `it_steps`, `it_snapshot` and
  `it_corrector`;
- `lowres.it_lowres`;
- an extension section's cadences (its `off_cadences`).

A `0` is recorded as unset, so the next resume inherits "off". Two
cadences have no off state: `outs.it_error_check` and
`step.cfl_cadence`.

The wall-normal grid is one choice with two parameters, a named grid
(`geo.grid_type`) or a file (`geo.wall_grid`): a layer that sets one of
them replaces the other from the layers below. Setting both in one layer
is an error.

Not every section is owned by the core parameter model. An
**extension** registers a whole section of its own — parsed as
`--<name>.<field>` and `[<name>]`, shown in `--help` and
`--sample-toml`, validated strictly per flow (a section on a flow it
does not apply to is an error like any other irrelevant key),
recorded into snapshot metadata while it is configured, and optionally
trajectory-defining. A plugin package registers its sections through
the `dnsjax.extensions` entry point, as the repository's lab does
([`extending.md`](extending.md)); the analysis and preprocessing
entry points register their own on the same shared surface (`[tg]`
for the transient-growth CLI, `[perturb]` for
`scripts/snapshot_perturb.py`). A section name colliding with a core
one is rejected at registration, so the two namespaces cannot drift
into each other.

`uv run dnsjax --help` shows the global parameters and the flow list,
`--help <system>` one flow's full surface with per-field descriptions, and
`--sample-toml <system>` an annotated `parameters.toml` template with every
default commented out (all exit at the parser, before any device is
touched). The authoritative field-by-field documentation lives in
[`src/dnsjax/parameters.py`](../src/dnsjax/parameters.py) and the
per-flow specs under `src/dnsjax/flows/*/specs/`.
