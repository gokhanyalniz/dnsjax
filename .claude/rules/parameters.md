---
paths:
  - "src/dnsjax/{parameters,param_surface,flow_spec,bootstrap}.py"
  - "src/dnsjax/flows/registry.py"
  - "src/dnsjax/flows/**/specs/*.py"
  - "src/dnsjax/extensions/__init__.py"
  - "src/dnsjax/analysis/transient_growth.py"
  - "lab/src/dnsjax_lab/parameters.py"
  - "lab/src/dnsjax_lab/extensions/__init__.py"
  - "lab/src/dnsjax_lab/twin/driver.py"
  - "lab/src/dnsjax_lab/flows/**/specs/*.py"
  - "tests/**/*.py"
  - "lab/tests/**/*.py"
  - "scripts/*.py"
  - "lab/scripts/**/*.py"
---

# Parameters

- The layer order, the per-flow surfaces and strict relevance: the
  `bootstrap.resolve_parameters` docstring. Another entry point passes
  its own `toml_path` / `extensions` / `own_extensions` / `prog`; the
  transient-growth CLI is the template. Field documentation: the
  `parameters.py` models, printed per flow by `--help <system>` /
  `--sample-toml <system>`.
- A core field reaches the CLI, TOML and `--help` only through a
  surface. One every flow takes unchanged goes in
  `flows.registry.GLOBAL_FIELDS`, the only fields the bare `--help`
  lists (a spec names one again only to give it a default of its own);
  any other gets a `FieldSpec` in each spec that takes it, and a
  `DeferredSpec` where it is planned but missing. A field added to an
  extension model needs nothing more, but a new entry point's own
  section goes in `own_extensions`, or its bare `--help` omits it.
  Guards: `tests/test_param_surface.py` (`case_coherence`,
  `case_help_completeness`).
- The CLI, TOML files and snapshot metadata use public names:
  cylindrical/annular `geo.lz`, `res.nz` (axial), `res.nr`,
  `res.ntheta` are internally `geo.lx`, `res.nx`, `res.ny`, `res.nz`.
  The `[lowres]` targets take the same names (the family specs'
  `FieldSpec` aliases).
- Per-flow defaults (`FieldSpec` defaults such as `phys.u_grid` and the
  rheology values; `FlowSpec.grid_type_default` for `geo.grid_type`) are
  re-materialized on every `update_parameters()` unless a layer set
  them. Scripts and tests set
  such a field through `update_parameters(Parameters(...))`; a direct
  `params.<section>.<field> = ...` is silently overwritten on the next
  pass (the `update_parameters` docstring).
- A deferred field (`DeferredSpec`) is refused on the CLI, in TOML and
  on direct assignment. `validate_parameters` guards direct assignment
  only for the knobs it names (`geo.m0`, `geo.grid_type`, the moving
  frame and the driving, the `[lowres]` targets); any other field a
  flow's surface lacks is refused by the CLI/TOML parse alone.
- A layer drops a `None`, so it can never unset a field (one of the
  two grid choices replaces the other:
  `parameters._drop_replaced_grid`). An optional
  output cadence is therefore off when unset **or 0**, and the merges
  turn a `0` back into unset. A new cadence joins
  `parameters.OFF_CADENCES` or its extension's
  `ParamExtension.off_cadences`; an all-or-none section also sets
  `reset_when_off`. A cadence whose unset means something else (the
  twin `*_ref`) keeps its `0` and is read through a helper
  (`dnsjax_lab.twin.driver.ref_cadence`).
- What a resume never inherits from a snapshot (the `[dist]` fields,
  `res.double_precision`, `[solver]`, `init.snapshot` /
  `init.force_resume`): the `parameters.py` module docstring and
  `read_snapshot_params`. A recorded section nothing registers refuses
  the resume unless `init.force_resume` (`bootstrap.resolve_parameters`,
  `parameters.unregistered_sections`).
- Extension sections: the core builds none in; the lab's `[probes]`
  and `[force]` register through the `dnsjax.extensions` entry point
  (`dnsjax_lab.extensions`). `[twin]` belongs to `dnsjax-twin`, `[tg]`
  to `analysis.transient_growth`, `[perturb]` to
  `scripts/snapshot_perturb.py`, `[recon]` to
  `lab/scripts/twin_postprocess.py`, `[calib]` to
  `lab/scripts/random_ic_calibrate.py`.
- Add no knob, and no per-hardware table of defaults, for a value
  nobody has measured: ship the measured default and point at the tool
  that tunes it.
- Every Fourier count is even (`validate_parameters`; `harmonics.py`
  says why). Odd *derived* sizes (`nz - 1`, padded sizes) are normal.
