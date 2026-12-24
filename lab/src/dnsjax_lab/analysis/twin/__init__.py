r"""JAX-free offline analysis of twin-run (``dnsjax-twin``) outputs.

Layout (one module per concern; ``dnsjax_lab.analysis`` imports none
of them):

- :mod:`.series` -- readers for the ``.dat`` scalar streams
  (``twin.dat`` / ``twin_budget.dat``) and the ``twin.json`` member
  record; the column-generic :func:`~.series.read_dat` (the core's
  :func:`dnsjax.analysis.read_dat`), which also loads the per-state
  ``stats.dat`` / ``stats_twin.dat`` pair; per-component budget sums
  and the budget-closure residuals; the step-count clock
  (:func:`~.series.relative_time`) and the cadence grid
  (:func:`~.series.uniform_grid`).
- :mod:`.ensemble` -- member-tree aggregation of the twin streams on
  aligned relative time, the growth-rate fits (`$\lambda$` from
  the exponential phase, the algebraic-phase linear rate), and the
  members' distinct reference instants on absolute time, which every
  saturation level is averaged over.
- :mod:`.spectra` -- readers for the ``twin_spectra.bin`` stream
  and its reference counterpart, and the
  decorrelation ratio.
- :mod:`.yspectra` -- readers for the wall-normal-resolved
  ``twin_yspectra.bin`` / ``twin_ybudget.bin`` streams and the
  sidecar-driven record layout, which a memory-mapped reader shares;
  the quadrature contraction; the three-bin energies recovered from them; the
  mean-free spectra and fluctuation energy that normalize a
  difference spectrum; the shape overlap of two spectra, which
  ``lab/scripts/random_ic_calibrate.py`` scores an initial condition
  with; and the budget regrouped into the terms of the
  difference-energy balance (:func:`~.yspectra.balance_term`).
- :mod:`.cubes` -- readers for the 3-D ``(y, k_z, k_x)`` energy and
  budget cubes (``twin_spectra3d/``, ``twin_spectra3d_ref/``,
  ``twin_budget3d/``), one dnsjax tar per sample.

Everything here is importable without JAX (the
``lab/tests/test_twin_analysis.py`` guarantee).
"""

from dnsjax_lab.analysis.twin.cubes import (
    Cube,
    CubeSeries,
    cube_files,
    read_cube,
    read_cubes,
    read_twin_budget3d,
    read_twin_spectra3d,
    read_twin_spectra3d_ref,
)
from dnsjax_lab.analysis.twin.ensemble import (
    INSTANT_ATOL,
    aggregate_members,
    distinct_instants,
    fit_exponential_rate,
    fit_linear_rate,
)
from dnsjax_lab.analysis.twin.series import (
    ClosureResiduals,
    GridResolutionError,
    TwinSeries,
    budget_sums,
    closure_residuals,
    kept_rows,
    partner_of,
    read_dat,
    read_twin,
    relative_time,
    uniform_grid,
)
from dnsjax_lab.analysis.twin.spectra import (
    TwinSpectraData,
    TwinSpectraRefData,
    decorrelation_ratio,
    read_twin_spectra,
    read_twin_spectra_ref,
)
from dnsjax_lab.analysis.twin.yspectra import (
    BALANCE_PARTS,
    BALANCE_SOURCES,
    BALANCE_TERMS,
    LEGACY_SUFFIXES,
    YResolvedData,
    balance_term,
    balance_terms,
    bin_energies,
    fluctuation_energy,
    fluctuation_profile,
    integrate_y,
    mean_free_spectrum,
    mean_mode_name,
    mean_mode_profile,
    read_twin_ybudget,
    read_twin_yspectra,
    read_twin_yspectra_ref,
    record_dtype,
    shape_alignment,
    stored_fields,
    stored_suffixes,
)

__all__ = [
    "BALANCE_PARTS",
    "BALANCE_SOURCES",
    "BALANCE_TERMS",
    "ClosureResiduals",
    "Cube",
    "CubeSeries",
    "GridResolutionError",
    "INSTANT_ATOL",
    "LEGACY_SUFFIXES",
    "TwinSeries",
    "TwinSpectraData",
    "TwinSpectraRefData",
    "YResolvedData",
    "aggregate_members",
    "balance_term",
    "balance_terms",
    "bin_energies",
    "budget_sums",
    "closure_residuals",
    "cube_files",
    "decorrelation_ratio",
    "distinct_instants",
    "fit_exponential_rate",
    "fit_linear_rate",
    "fluctuation_energy",
    "fluctuation_profile",
    "integrate_y",
    "kept_rows",
    "mean_free_spectrum",
    "mean_mode_name",
    "mean_mode_profile",
    "partner_of",
    "read_cube",
    "read_cubes",
    "read_dat",
    "read_twin",
    "read_twin_budget3d",
    "read_twin_spectra",
    "read_twin_spectra3d",
    "read_twin_spectra3d_ref",
    "read_twin_spectra_ref",
    "read_twin_ybudget",
    "read_twin_yspectra",
    "read_twin_yspectra_ref",
    "record_dtype",
    "relative_time",
    "shape_alignment",
    "stored_fields",
    "stored_suffixes",
    "uniform_grid",
]
