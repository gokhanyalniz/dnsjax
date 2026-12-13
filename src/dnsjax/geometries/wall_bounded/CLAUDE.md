# Wall-bounded geometries

Each module's docstring is its manual. `_base.py` is the shared layer
(`apply_y_matrix`, the basis maps, `extract_mean_mode(s)`,
`pad_base_flow`, `frozen_profile_flow`, `build_wall_bounded_stepper`);
`cartesian.py`, `cylindrical.py` and `annular.py` are the geometries.
The pipe's stepping is `_cylindrical_stepping.py`, shared with the
lab's curved and viscoelastic pipes; `_*_primitive_imm.py` hold the
legacy primitive (velocity, pressure) path
(`res.consistent_imm = False`). The lab's
geometry modules (`lab/src/dnsjax_lab/geometries/wall_bounded/`):
`cylindrical_curved.py` adds the toroidal metric (its docstring is the
worked example of a new metric); `_viscoelastic_*.py` and
`*_viscoelastic.py` are the sPTT extension. The two shared stepping
modules (`_cylindrical_stepping.py`, the lab's
`_viscoelastic_stepping.py`) import neither geometry (the latter's
guard: `test_no_cross_geometry_import` in `lab/tests/`).

## Component basis (cylindrical, annular)

- The state is carried in the solver basis `u_± = u_r ± i u_θ` (plus
  the conformation spin components), and so are the RHS, the cnab2
  carry and every stepper interior. Everything outside the stepper
  (snapshots, diagnostics, extension streams, ICs, `dnsjax.analysis`,
  the TG export) sees physical `(u_z, u_r, u_θ)` (+ tensor).
- A state crosses once, never back: `_base.to_pm_basis` /
  `from_pm_basis`, re-exported by each flow module as
  `to_solver_basis` / `from_solver_basis` (9 components: the lab's
  `_viscoelastic_common.to_spin_basis` / `from_spin_basis`).
  `__main__` owns the field-level crossings; the lab's
  `dnsjax_lab.extensions.probes` and `.forcing` convert their own mode
  columns. An unconverted state steps without error and gives a wrong
  result; templates for converting a freshly built one: `__main__`'s
  post-IC line, `transient_growth._linear_step`.
- The pipe family carries two more trailing slots (the spin quad's
  difference halves): its `to_solver_basis` appends them,
  `from_solver_basis` drops them, and RHS arrays and the cnab2 carry
  never have them (a carry is seeded from `state[:n_components]`).
- The outgoing map is exported already jitted; never wrap a flow export
  in a jit of your own (it bakes the flow's global arrays in, which a
  multi-process run refuses). Cartesian carries physical `(u, v, w)`
  and has no basis pair.

## Stepping and the influence matrix

- `_l_bf` is the FFT-free linear coupling (base flow, moving frame,
  per `step.implicit_mean_coupling` the mean flow) that cnab2 and the
  split corrector keep implicit; `_get_rhs_core` adds the same base-flow
  and frame terms beside `rhs.get_nonlin`'s self-advection. Keep the
  frame term (`_base.frame_term`) a line of its own, never folded into
  the profile or the advective coefficient: a total-field flow forms no
  base-flow coupling (`_base.has_base_profile`) but keeps its frame
  term.
- Every geometry writes the base-flow coupling twice: whole in `_l_bf`
  (`_base.convective_base_coupling`; the pipe and the annulus on the
  solver basis, `_base.convective_base_coupling_pm`), and in two parts
  in `_get_rhs_core` (`_base.base_shear` into the physical product,
  `_base.add_base_advection` after the transforms). Change one with
  the other (guard: the split check of `tests/test_cnab2.py`).
- In the plane flows and the pipe, a streamwise-independent mode's
  spectrum that moves with the base profile is a defect, not
  truncation; the annulus has no such criterion (the `_base` Design
  notes, "The base-flow coupling's form").
- Each geometry's `_imm_iteration` and
  `Flow._derive_imm_homogeneous_data` dispatch on
  `Resolution.consistent_imm` between the default reconstruction
  (`_imm_iteration_vw`) and the legacy primitive path. The derivations:
  `cartesian._imm_iteration` (shared; the retired routes: the
  `cartesian` Design notes),
  `annular._imm_iteration_vw` (cylindrical),
  `_cylindrical_stepping._imm_iteration_vw` (the pipe's additions).
  Guards: `test_imm_continuity.py`, `test_random_smoke.py`,
  `test_temporal_order.py`.
- Import a legacy module lazily, never at module scope: it imports back
  from its geometry module. Keep it off the default step; the Neumann
  builders `cartesian.build_poisson_operator` takes from it under either
  flag are the one exception (the `_cartesian_primitive_imm` docstring).
- Setup computes the IMM columns and bulk response in one `jit` that
  takes the flow under construction (each geometry's `_imm_leaves`,
  shared with `_build_dt_leaves`). That relies on
  `sharding.register_dataclass_pytree` flattening an unassigned field
  as absent; a field the IMM methods read must be assigned before it.
- Operators are assembled directly in banded storage through
  `solvers._assemble_banded_operator` (e.g. `_build_Lk_dir_band_gpu`,
  `_build_Lv_dir_band_gpu`, `_build_Hk_band_gpu`). The band width is
  measured (`fd.matrix_half_bandwidth`), never assumed to be
  `fd_order`.
- `Fourier.mean_mask` is one-hot (`operators.pad_harmonics`), which
  every mean-mode and pin-row consumer relies on. Every geometry writes
  the mean mode each step; which flows may *perturb* it:
  `.claude/rules/initial-conditions.md`.

## Cylindrical and annular specifics

- Internal slots: `nx` axial (real FFT), `nz` azimuthal, `ny` radial;
  on the CLI/TOML surface they are `nz`, `ntheta` and `nr`. So
  Taylor-Couette's streamwise (azimuthal) resolution is internal `nz`,
  not `nx` as in the Cartesian family.
- The annulus orders its components `(u_z, u_r, u_θ)` like the pipe,
  not (streamwise, wall-normal, spanwise) (the `annular.py` docstring).
- Full-disc radial quadrature is parity-specific (`y_weights` /
  `y_weights_odd`). Every non-CGL grid (custom, tanh, in all three
  geometries) takes the composite rule at the highest order up to
  `fd_order` whose weights are all positive
  (`_base.quadrature_weights`); `dnsjax.analysis` keeps `fd_order`.
  There is no `r = 0` point: `cylindrical.interpolate_to_axis`.
- `geo.m0` (every cylindrical/annular surface but the curved pipe's):
  the pipe's parity `m_is_even` follows the physical `m = m0·h`, and
  `analysis/_core.radial_derivative` must use exactly that selector
  (guards: the `m0 = 2` pipe row of `test_snapshot_export.py` and
  `test_wedge.py`'s `wedge_cylindrical`).

## Optimization patterns

- For a mean-mode quantity, extract the mean mode first, and never
  stack fields to feed one extraction (`_base.extract_mean_modes` takes
  two in one collective).
- The square FD matrices (`D1`, `D2`, `A_base`, `D1_pos`,
  `A_base_pos`) are `_base.YMatrix`: `apply_y_matrix` applies one as
  a GEMM or a stencil (`solver.wall_normal_matvec`), and every other
  use takes `.dense` (`np.asarray` on one raises). The pipe's ghosts
  are plain `(g, c)` corners applied to the first `c` radial points;
  apply a parity-reduced matrix to a field through
  `_cylindrical_stepping._parity_y_matvec`, which owns the ghost axis.
- `apply_y_matrix` batches over the leading axis, so FD matvecs can be
  regrouped across IMM stages; which stacks go y-leading: its
  docstring and `PerModeBandedPallasOperator.solve`.
- The fused `A_base = D2 + (1/r) D1` replaces two matvecs where `D1 x`
  has no other consumer. It is not bit-identical: its guards are the
  ones `cylindrical._build_A_base` names, not the laminar smoke.

## Metric flows (the lab's toroidal pipe)

- Zero any source added to the `L_v,mod` solve on the wall row (a
  `divergence_defect` hook's included): that row is a Dirichlet
  identity, so the RHS value there becomes `u_r` at the wall and the
  corrector stops converging.
