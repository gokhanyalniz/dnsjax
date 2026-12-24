# The lab's Design notes

The lab's counterpart of the solver's
[`docs/design/`](../../../docs/design/README.md), under the same rules: the
measurements and rejected alternatives behind the lab's code.

| page | modules |
|---|---|
| [`curved-pipe.md`](curved-pipe.md) | the toroidal pipe: `geometries.wall_bounded.cylindrical_curved`, `flows.wall_bounded.curved_pipe` and its spec |
| [`viscoelastic.md`](viscoelastic.md) | the sPTT flows: `geometries.wall_bounded._viscoelastic_stepping`, `annular_viscoelastic`, `cylindrical_viscoelastic`, `flows.wall_bounded.viscoelastic_dean`, `viscoelastic_pipe` |
| [`twin.md`](twin.md) | the twin runs: `twin.driver`, `twin.diagnostics` |

The modules outside this table (the analysis packages, the scripts) keep their
Design notes in their own docstrings.
