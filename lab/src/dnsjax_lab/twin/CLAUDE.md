# dnsjax-twin

`driver.py` is the console script (`[twin]`, paired snapshots and
resume, stream wiring; `__main__.py` is its `python -m` shim);
`diagnostics.py`, `pressure.py`, `_binstream.py`, `spectra.py`,
`yspectra.py` and `cubes.py` compute and write the streams; the
readers are `dnsjax_lab.analysis.twin`. Formats and derivations: those module
docstrings. The human overview: `README.md` here.

- Every twin cadence counts from the member's own perturbation step
  (`twin.json`'s `parent_it`), not from the absolute `it`, so members
  meet on `t - parent_t` counted in steps.
- Both states write the per-state solver streams (`stats_twin.dat`,
  `steps_twin.dat`, `corrector_twin.dat`; byte-identical to the
  reference's at `twin.e0 = 0`), each with its own state's driving
  columns; `twin.dat` has none, and `[probes]` is reference-only.
- A resume never re-perturbs, and every `_TWIN_MATCH_KEYS` entry must be
  in the recorded `twin.json` and match it: a new key ends the resumes
  of the members recorded before it.
- `dnsjax_lab.analysis.twin.stored_fields` / `record_dtype` own the
  `(y, k)` stream layouts, for the eager reader and for
  `lab/scripts/twin_spectral_maps.py`'s memory map alike.
- A reader of a `twin_*.bin` stream, a script's included, takes its
  sidecar through `analysis.twin.spectra.read_sidecar`, which refuses
  the layouts older than the current one, and its rows through
  `analysis.twin.series.kept_rows`.
- Per-sample outputs (the 3-D cubes, `lowres/`, `lowres_delta/`) are
  dnsjax tars through `snapshot.write_archive`, one file per step;
  `_STREAM_FILES` names their directories so a fresh start refuses
  stale ones.
- Change a `[twin]` default only after reading its field description
  and the Design notes in `driver.py`: the defaults decide what a run
  costs and what its streams can answer.
- Offline tools: `lab/scripts/twin_postprocess.py`,
  `lab/scripts/twin_spectral_maps.py`, `lab/scripts/twin_member_check.py`
  and `lab/scripts/ensemble_setup.py build-twin` (`lab/CLAUDE.md`).
