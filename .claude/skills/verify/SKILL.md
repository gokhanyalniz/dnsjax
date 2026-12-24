---
name: verify
description: Launch the dnsjax solver and choose the check a change to it needs. Holds the launch rules (scratch directory, mpirun, several GPUs, stopping a run), the laminar smoke commands with their expected output, the twin and transient-growth launches, and a table from the kind of change to the check that covers it. Use before running or smoke-testing the solver, when asked to verify a change in this repository, and before committing one.
---

# Run the solver and check a change

Run each check once, after the last edit, and only the rows the change
reaches; report what ran with its result, and what was skipped. How to
run a test well (logs, one suite at a time): the root `CLAUDE.md`,
"Test-run discipline".

## Which check a change needs

| Changed | Check |
|---|---|
| docstrings, comments, type hints | no run: `uv run python lab/scripts/docs/prose_only.py HEAD` proves that nothing else changed (name a file whose type hints changed after `--allow-annotations`), `check_docstrings.py` and `check_refs.py` beside it read the prose |
| Markdown | `uv run python lab/scripts/docs/check_links.py FILE.md ...` and `uv run python lab/scripts/docs/md_lint.py HEAD` |
| one module of the solver or the lab | the script that `tests/CLAUDE.md`, "Which script a change reaches", names for it |
| stepping, a base flow, a wall solve | the 1D laminar smoke below, then the module's script |
| sharding, transforms, layouts, anything per mesh axis | the 2D laminar smoke as well: a `(1, N)` mesh hides a fault of the first axis |
| the nonlinear term | `tests/test_random_smoke.py` (the lab's flows: `lab/tests/test_random_smoke.py`): the laminar smoke has `u' = 0` and cannot see it |
| a refactor meant to change no output | `lab/scripts/refactor/verify.py` against a capture of the commit before it |
| the core, once its own scripts pass | both suites: a core change reaches the lab |

Ruff, email addresses, the PyPI copy of the README and the commit
message are the commit hooks' work (`prek.toml`).

## Launching

- Launch from a scratch directory: a run reads `./parameters.toml` and
  writes its `.dat` streams and snapshots to the cwd, so give
  `.venv/bin/dnsjax` by its absolute path there. Templates:
  `examples/*/parameters.toml`.
- Stop a live run with `rm RUNNING` (or SIGUSR1): it ends on a final
  snapshot. Status files, exit codes: the `run_status` docstring.
- Several processes: `mpirun -np N .venv/bin/dnsjax ...` (`uv run` does
  not compose with `mpirun`; `python -m dnsjax` is the same entry
  point). One process: `uv run dnsjax ...`; it may span several GPUs
  (`--dist.np0 4`) but not several CPU devices. `np0 * np1` counts
  devices. The launch contract, SLURM and the per-task-visibility trap:
  the `parameters.Distribution` docstring.

## Laminar smoke

On a 1D and a 2D mesh (any `ny` runs; one that `np0` divides skips the
y auto-pad). Expect `c/it = 0.00` (`c` counts corrections past the
first), a stepping error of O(1e-18) or less and `E'` of O(1e-32) or
less:

`mpirun -np 2 .venv/bin/dnsjax --dist.np1 2 --phys.system plane-couette --init.start_from_laminar True --stop.max_sim_time 0.04 --outs.it_stats 1 --res.nx 4 --res.nz 4 --res.ny 27`

`mpirun -np 4 .venv/bin/dnsjax --dist.np0 2 --dist.np1 2 --phys.system plane-couette --init.start_from_laminar True --stop.max_sim_time 0.04 --outs.it_stats 1 --res.nx 4 --res.nz 4 --res.ny 28`

## Other launches

- Twin runs (the lab's; Cartesian wall-bounded flows, fixed `dt`,
  launched like the solver; `lab/src/dnsjax_lab/twin/CLAUDE.md`):

  `.venv/bin/dnsjax-twin --init.snapshot parent.tar --twin.e0 1e-6 --twin.seed 3 --stop.max_sim_time 10`

- Transient growth (base-flow wall-bounded flows, one device):
  `uv run python -m dnsjax.analysis.transient_growth`. Converge `ny` /
  `nr` first: an unconverged `G_max` is an artefact (the module
  docstring, "Converging N_y").

## Reading a run

A flow that decays is a matter of regime or time, not a solver bug.
Sustained turbulence needs O(100) advective time units (smoke tests
reach at most `t = 1`), `Re` above sustainment (plane Couette:
~350-500) and a finite-amplitude perturbation in a domain at least the
minimal flow unit, which is itself only transiently turbulent.
