# dnsjax-lab

The repository's second package (the root note's "Core and lab"):
flows, `dnsjax-twin`, the `[probes]` / `[force]` sections and analyses
in development, built on the core. The human overview: `README.md` here;
the lab flows' maths and checks: `docs/`.

## Layout (`src/dnsjax_lab/`)

```
flows/            SPECS; wall_bounded/: the flow modules and specs/
geometries/       wall_bounded/: the curved, viscoelastic, forced-annulus
                  operators and stepping
parameters.py     FIELDS: the lab flows' fields in the core sections
extensions/       [probes] and [force]: sections and their streams
twin/             dnsjax-twin (its own CLAUDE.md)
analysis/         twin/ (the twin streams' readers, JAX-free),
                  response/, toroidal.py, streamio.py (the readers'
                  rate-capped reads)
harmonics.py      the curved pipe's metric harmonics
```

## Meeting the core

- The entry points' objects (`lab/pyproject.toml`):
  `dnsjax_lab.flows.SPECS` (listed after the core's flows in each
  geometry), `dnsjax_lab.parameters.FIELDS` and the
  `dnsjax_lab.extensions` module, which registers its sections when
  imported. All three stay JAX-free, like the core's specs.
- Adding a lab flow: its `FlowSpec` in `flows/wall_bounded/specs/`,
  appended to `SPECS`; a new field in `FIELDS` and a `FieldSpec` in the
  spec; the flow module the spec names; rows in the lab halves of
  `tests/test_random_smoke.py` (and `test_laminar_smoke.py` for a
  closed-form laminar state). What a spec may import: the root's
  `docs/extending.md`.

## Analysis

- `analysis/response/` may use JAX and SciPy, lazily; `analysis/twin/`
  is JAX-free. Ensemble members aggregate on relative time while
  `extensions/probes.py` gates `probes.bin` on the absolute
  `it % it_probes`, so harvest parents at multiples of the probe
  cadence or `response.ensemble.aggregate_tree` refuses the set. The
  pipeline and the route trade-offs: `analysis/response/__init__.py`.
  Its per-mode generators come from the core's `--tg.save_operator`:
  change either end with the other.
- A `.bin` stream reader reads through `analysis/streamio.py`
  (`read_records`, `map_records`) and takes `read_cap`, so the cap
  reaches it; `scripts/random_ic_calibrate.py` alone still memory-maps
  its member streams directly, uncapped.
- `analysis/toroidal.ToroidalMetric` is the curved pipe's
  `GeometryInfo.metric`: change it with
  `geometries/wall_bounded/cylindrical_curved.py`.

## Tests

`tests/` mirrors the core's suite and shares its runners. The
conventions, the core/lab split of a script and the which-script index
of both suites: the core's `tests/CLAUDE.md` (read it before writing a
lab test).

## Scripts (`scripts/`)

Each script's module docstring is its manual. The indexes: `README.md`'s
"Scripts" for `performance/` and `diagnostics/`, and the `README.md` in
each of `docs/` (checks of prose, links, references and commit
messages), `refactor/` (the gate for a refactor that must change
nothing) and `release/`. `twin_spectral_maps.py` and
`performance/scaling_figure.py` need matplotlib: `uv run --group plots
python <path>`. The seeds in the benchmarks and diagnostics are fixed on
purpose.

At the top level, the ensemble and twin tools:

- `ensemble_setup.py`: JAX-free `harvest` / `build` / `build-twin` of
  ensemble member trees from a snapshot archive.
- `twin_postprocess.py`: rebuild a twin member's streams from its
  snapshot pairs (`[recon]`).
- `twin_spectral_maps.py`: `(λ, y)` maps, `(y, t)` / `(λ, t)`
  histories, moment budgets, decorrelation fronts and growth-law
  figures of the twin `(y, k)` streams over an ensemble.
- `random_ic_calibrate.py`: score and sweep the random IC's `(y, k)`
  shape against a recorded ensemble (`[calib]`).
- `twin_member_check.py`: JAX-free checks of one finished twin member
  (streams, spectra and budget against `twin.dat`, corrector, snapshot
  pairs) and whether it ran long enough to decorrelate (`--pool`).
