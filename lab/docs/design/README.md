# The lab's Design notes

Why the lab's code is the way it is, where that takes more than a
sentence: the counterpart of the solver's
[`docs/design/`](../../../docs/design/README.md), under the same rules. A
module whose docstring has a "Design notes" section names its page here,
and refers to an entry by its title. What the code does now is in the
docstrings.

| page | modules |
|---|---|
| [`curved-pipe.md`](curved-pipe.md) | the toroidal pipe: `geometries.wall_bounded.cylindrical_curved`, `flows.wall_bounded.curved_pipe` and its spec |
| [`viscoelastic.md`](viscoelastic.md) | the sPTT flows: `geometries.wall_bounded._viscoelastic_stepping`, `annular_viscoelastic`, `cylindrical_viscoelastic`, `flows.wall_bounded.viscoelastic_dean`, `viscoelastic_pipe` |
| [`twin.md`](twin.md) | the twin runs: `twin.driver`, `twin.diagnostics` |

The modules outside this table (the analysis packages, the scripts) keep their Design notes in their own docstrings.
