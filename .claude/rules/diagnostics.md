---
paths:
  - "src/dnsjax/{__main__,measurements}.py"
  - "src/dnsjax/extensions/*.py"
  - "src/dnsjax/flows/**/*.py"
  - "src/dnsjax/geometries/**/*.py"
  - "lab/src/dnsjax_lab/{extensions,twin}/*.py"
  - "lab/src/dnsjax_lab/analysis/{response,twin}/*.py"
  - "lab/src/dnsjax_lab/{flows,geometries}/**/*.py"
  - "tests/test_{driving,energy_budget}.py"
  - "lab/tests/test_{probes,forcing}.py"
---

# Diagnostic streams

- Streams: `stats.dat` (`get_stats`), `steps.dat` (the CFL, through
  the `rhs.py` `measure_fn` hook) and `corrector.dat`, buffered on
  device; the lab's `probes.bin` + `probes.json` (`[probes]`,
  `dnsjax_lab.extensions.probes`, read by
  `dnsjax_lab.analysis.response.probes`) and `forcing.bin` +
  `forcing.json` (`[force]`, `dnsjax_lab.extensions.forcing`, read by
  `dnsjax_lab.analysis.response.ssi`). Buffering, flushing and the
  non-finite guard: the `__main__.py` module docstring.
- A text stream is a `dat_stream.DatStream`, in the solver and in
  `dnsjax_lab.twin.driver`. Its header rows are `#`-commented:
  `np.loadtxt` reads a stream bare, and a reader must `lstrip("#")` the header line before splitting it.
- Never align rows across files on a `.dat` `t`: it is written at
  `outs.stats_precision` significant digits. Count steps with `dt`
  (`dnsjax_lab.analysis.twin.series.relative_time`), or use a `.bin`
  stream's float64 `t`.
- Driving columns (`-dPds'`, `-dPdn'`, `-dPdz'`, last, under
  `phys.driving = "constant_bulk_velocity"` or
  `phys.block_mean_spanwise_velocity`) hold the applied force `-Π`:
  `Π` is the `(0, 0)` mode of `∂p/∂s`, so every force on a
  Navier-Stokes RHS is `-Π` (`ic/mean_mode.py`).
  - One column set runs through the geometry corrector's `aux`, the
    flow's `get_driving` and `__main__`'s buffer width, so
    `validate_parameters` rejects a driving knob the flow's surface
    lacks.
  - Names come from `CylindricalFlow.driving_key` in the cylindrical
    family and from module constants in the Cartesian and annular
    ones.
- Every stream with a JSON sidecar carries a `format_version` checked
  against its reader's floor; move writer and reader together when the
  stored meaning changes. The pairs, all in the lab (paths under
  `lab/src/dnsjax_lab/`):
  - `extensions/probes.py` -> `analysis/response/probes.py`;
  - `extensions/forcing.py` -> `analysis/response/ssi.py`;
  - `twin/spectra.py` -> `analysis/twin/spectra.py`;
  - `twin/driver.py` (`twin.json`) -> `analysis/twin/series.py`;
  - `twin/yspectra.py` -> `analysis/twin/yspectra.py`, whose floors
    deliberately stay below the writers' versions: a layout change is
    named by the sidecar's `suffixes`;
  - `twin/cubes.py` -> `analysis/twin/cubes.py`, by the tar
    metadata's `cube_version` (no sidecar).
