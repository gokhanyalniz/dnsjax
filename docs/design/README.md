# Design notes

Why the code is the way it is, where that takes more than a sentence:
the measurements behind a choice, the alternatives that were tried and
rejected, and the faults a rule guards against. A module whose docstring
has a "Design notes" section names its page here, and refers to an entry
by its title. What the code does now is in the docstrings.

| page | modules |
|---|---|
| [`solvers.md`](solvers.md) | the banded and dense solves: `solvers` |
| [`wall-bounded.md`](wall-bounded.md) | the influence-matrix passes and the base-flow coupling: `geometries.wall_bounded` |
| [`time-stepping.md`](time-stepping.md) | `timestep`, `rhs`, `fd` |
| [`parallel.md`](parallel.md) | transforms, mesh and launch: `fft`, `operators`, `sharding`, `bootstrap` |
| [`parameters.md`](parameters.md) | what the defaults rest on: `parameters` |
| [`runs-and-snapshots.md`](runs-and-snapshots.md) | `__main__`, `run_control`, `run_status`, `snapshot`, `snapshot_meta`, `seeding` |
| [`initial-conditions.md`](initial-conditions.md) | `ic.mean_mode`, `ic.random_field`, `analysis.transient_growth` |

An entry gives the number that decides, with its grid and versions where
they matter; a timing comes from a cluster or a GPU and names the
hardware. A number describes the code at the time it was measured: later
changes may move it without moving the conclusion.
