# Differentiability

What differentiates through a `dnsjax` time step, what does not, and the
two opt-in knobs that decide it. Start at the [README](../README.md) for
the solver itself and at [`numerics.md`](numerics.md) for the
formulation.

The interesting direction is **reverse** mode: `jax.grad` of a scalar
diagnostic with respect to an initial state is the shape an optimal
perturbation, a sensitivity map or a control problem starts from.
Forward mode (`jax.jvp`), alone or over a batch of directions with
`jax.vmap`, works on every configuration and needs nothing from this
page. A second derivative, forward over reverse (`jax.jvp` of
`jax.grad`), works wherever reverse mode does.

## What blocks reverse mode, and what does not

The 3/2-dealiased nonlinear term, the influence-matrix pass and the
banded LU sweep all differentiate as they stand. The one construct that
does not is the corrector's **dynamic trip count**: a `lax.while_loop`
has no transpose rule, so `jax.grad` of a step refuses outright.

| step | reverse mode |
|---|---|
| `iterative-cn`, any flow, default corrector | refused (`lax.while_loop`) |
| `cnab2`, wall-bounded, default corrector | refused (the coupling corrector is the same loop) |
| `cnab2`, triply-periodic | **works** — the explicit-AB2 step runs no corrector at all |
| either scheme, `step.corrector_iterations > 0` | **works** |

## The two knobs

**`step.corrector_iterations`** (default `0`, meaning iterate to
`corrector_tolerance`) runs exactly *n* corrections per step in a
static-trip-count loop, which lowers to a scan and differentiates. It is
a *different integrator* unless *n* covers what the dynamic corrector
used — `corrector.dat` is where that number comes from, and the
`TimeStepping` docstring in `src/dnsjax/parameters.py` carries the rest
of the trade-off, including the three things that change with it (the
iteration cap goes inert, the reported corrector error becomes a
diagnostic rather than a stop condition, and `cnab2`'s automatic redo
of a non-contracting step is dropped).

**`solver.gpu_kernel`** (default unset) pins which sweep reads the
banded factors. It is not needed for differentiability — the GPU kernel
has its own rule, below — but `"none"` selects the portable pure-JAX
sweep on a GPU, a loop of fixed length that differentiates with no
custom rule.

## Differentiating the banded solve

JAX cannot look inside a GPU kernel, so the wall-normal solve tells it
what the kernel computes, through `jax.lax.custom_linear_solve`: the
solution of $L (U x) = b$ for the stored factors. Differentiating that
equation gives every derivative:

- forward mode solves $A \dot{x} = \dot{b} - \dot{L} (U x) - L (\dot{U} x)$
  with $A = LU$, one more kernel call per direction;
- reverse mode solves with $A^{\mathsf{T}} = U^{\mathsf{T}} L^{\mathsf{T}}$,
  the *same sweep mirrored* on the stored factors, since the
  factorization has no pivoting: no un-inversion, no second
  factorization and no extra storage;
- the two compose, for the factors as well as the right-hand side.

A batch from `jax.vmap` joins the components of the solve in one kernel
call. The transposed sweep is derived in `src/dnsjax/banded_triton.py`;
the rule is `_kernel_solve` in `src/dnsjax/solvers.py`.

## Running the probe

The probe is a functionality check the repository's lab holds
([the lab](../README.md#the-lab)): one subprocess per stepping
configuration — the parameter singletons and the jitted steppers
capture their configuration at import and trace time — printing a
Markdown table of forward mode, a batch of it, reverse mode and a second
derivative, each against a central difference, for twelve
configurations, their cross product, or the same on a GPU. `--cost`
measures the time and the memory of a derivative instead.

## What is verified where

`tests/test_autodiff.py` pins the gradients themselves against finite
differences, and pins that the *default* configuration still refuses, so
the fixed-count rows cannot pass vacuously.
The same script compares every derivative of two whole steps solved by
the GPU kernel with the portable sweep's. `tests/test_banded_kernels.py`
pins those of a single solve against dense linear algebra, for the
right-hand side and for both factors, on one device and on a `(2, 2)`
mesh.

All of that runs on a CPU, where the kernel's own source is executed.
Two things remain to be verified on a GPU. First, the results of the
compiled kernels, the transposed one included: no check without a card
can see a miscompile such as the partial-tile one that whole-tile
padding avoids. Second, the lowering for CUDA of the *reverse* mode of a
solve on several devices: `shard_map`'s transpose compares cotangent
shardings, and against the abstract GPU mesh that the other lowering
checks use they do not compare equal. Forward mode, and each kernel, are
lowered without a GPU.
