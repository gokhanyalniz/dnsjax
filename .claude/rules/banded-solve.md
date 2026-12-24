---
paths:
  - "src/dnsjax/solvers.py"
  - "src/dnsjax/banded_*.py"
  - "tests/test_banded_*.py"
  - "tests/{_gpu_kernels,_triton_on_numpy}.py"
  - "lab/scripts/performance/{banded_solve_profile,solver_benchmark}.py"
  - "lab/scripts/performance/{kernel_ab,_pallas_reference}.py"
  - "lab/scripts/diagnostics/{triton_targets,grad_probe}.py"
---

# The banded solve and its GPU kernel

- The banded path exists to keep each per-mode wall-normal solve at
  O(Ny·p) memory. Never propose an `(Nkz, Nkx, Ny, Ny)` array, dense or
  triangular, as a fix; `solver.backend = "dense"` is the reference,
  not an option.
- After a kernel edit run `tests/test_banded_kernels.py`: on the CPU it
  executes the kernel's source and lowers it; on Linux with
  `--group gpu-kernel` it also compiles it, and
  `lab/scripts/diagnostics/triton_targets.py` does so per card. No
  check without a GPU sees a miscompile.
- Pad tiled arrays to whole tiles: Triton has been observed to miscompile
  the masked partial-tile path on a real GPU, invisibly to every check on
  a CPU (the `_tiled_solve` docstring).
- A kernel's offsets are 64-bit (`banded_triton`'s docstring); a new
  index expression starts from the cast `plane`.
- `solvers._kernel()` picks the kernel, the solve body and the factor
  storage: `_force_kernel`, then `parameters.gpu_kernel()`. A test sets
  `_force_kernel` (through `_gpu_kernels.py`) before building the
  operator.
- `_kernel_solve` is the kernel's one differentiation rule. The two
  portable sweeps, `_banded_solve_batched` (mode-outer) and
  `_banded_solve_mode_inner` (the CPU solve), differentiate through
  their own loops: never route either through it.
- What a kernel is compiled with is read at trace time, so a variant
  needs a fresh `jax.jit` traced inside its context
  (`kernel_ab.chosen`).
