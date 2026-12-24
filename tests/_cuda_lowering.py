r"""The as-run time step lowers for ``cuda``, without a GPU.

The runner both suites' ``test_cuda_lowering.py`` share; each script
lists its own cases and calls :func:`cli`.

A CPU run never traces what a GPU run steps through: the banded solve's
kernel (``solvers._kernel``), its whole-tile factor storage and the
dense wall-normal matvec that ``solver.wall_normal_matvec = "auto"``
picks there.  This lowers the step program a run calls, with the
``fourier`` and ``flow`` singletons as arguments, to StableHLO for
``cuda`` with every one of those chosen, the kernels compiled to
their GPU form on the way where Triton is installed (Linux).  Per case,
scheme and mesh, the plain and the measured step must both lower and hold
the case's number of kernel calls.  An operation that JAX cannot lower for
the platform, a kernel that its compiler refuses and a sharding that does
not type-check on the Explicit mesh each fail here.  Nothing is compiled
past StableHLO or executed, so XLA's own GPU passes, the kernels' numerics
(``test_banded_kernels.py``) and speed stay outside its reach.

How a machine without a GPU lowers for one: the devices are forced host
devices, on which the setup runs, its solves through the kernel's source
on the CPU; the lowering then takes abstract arguments on an abstract H100
mesh of the same shape (both: ``_gpu_kernels.py``).  ``jax.debug.print``
is replaced by a no-op for the lowering: its host callback needs a live
client of the target platform.

Each combination needs its own process: the parameter singletons, the
mesh and the stored factors are fixed at import.  A case is the system
(its name), its ``phys`` / ``geo`` overrides, the ``kernels`` in the
program of its iterative-cn step (cnab2's holds twice as many) and, for a
flow that refuses one of :data:`SCHEMES`, the ``schemes`` it takes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import _gpu_kernels
from _live import report

SCHEMES = ("iterative-cn", "cnab2")
MESHES = ((1, 1), (2, 2))


def _worker(
    case: dict, system: str, scheme: str, mesh: tuple, kernel: str
) -> None:
    """Lower the plain and the measured step of one combination."""
    from dnsjax.bootstrap import configure_jax_platform
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    np0, np1 = mesh
    update_parameters(
        Parameters(
            dist={"np0": np0, "np1": np1},
            phys={"system": system, **case["phys"]},
            geo=case["geo"],
            res={"nx": 8, "ny": 33, "nz": 8},
            step={"scheme": scheme},
            solver={"wall_normal_matvec": "dense"},
        )
    )
    padded_res.set_padded_resolution(params)
    validate_parameters()
    configure_jax_platform("cpu")

    import importlib

    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec

    from dnsjax.flows.registry import spec_for
    from dnsjax.sharding import sharding

    jax.debug.print = lambda *args, **kwargs: None
    # Before the flow is built: the kernel path fixes how the factors are
    # stored.
    spec = spec_for(system)
    with _gpu_kernels.executing(kernel):
        mod = importlib.import_module(spec.flow_module)
        state = getattr(mod, "to_solver_basis", lambda s: s)(mod.init_state())
        jax.block_until_ready(state)

    gpu_mesh = _gpu_kernels.abstract_gpu_mesh(
        (np0, np1), sharding.mesh.axis_names
    )

    def abstract(leaf):
        """The leaf's shape, dtype and partition on the GPU mesh."""
        if not isinstance(leaf, jax.Array):
            return leaf
        placed = isinstance(leaf.sharding, NamedSharding)
        partition = leaf.sharding.spec if placed else PartitionSpec()
        return jax.ShapeDtypeStruct(
            leaf.shape,
            leaf.dtype,
            sharding=NamedSharding(gpu_mesh, partition),
        )

    name = "step_cnab2" if scheme == "cnab2" else "predict_and_fully_correct"
    carry = (
        (jnp.zeros_like(state[: spec.n_components]),)
        if scheme == "cnab2"
        else ()
    )
    host_mesh = sharding.mesh
    for suffix in ("", "_measured"):
        # The jitted step with the singletons as arguments, from the
        # bound wrapper's closure.
        fn = getattr(mod, name + suffix)
        cells = dict(
            zip(
                fn.__code__.co_freevars,
                (c.cell_contents for c in fn.__closure__),
                strict=True,
            )
        )
        args = jax.tree.map(
            abstract, (state, *carry, cells["fourier"], cells["flow"])
        )
        sharding.mesh = gpu_mesh
        try:
            with (
                _gpu_kernels.lowering(kernel),
                jax.sharding.use_abstract_mesh(gpu_mesh),
            ):
                text = (
                    cells[f"_{name}{suffix}_jit"]
                    .trace(*args)
                    .lower(lowering_platforms=("cuda",))
                    .as_text()
                )
        finally:
            sharding.mesh = host_mesh
        kernels = text.count(f"@{_gpu_kernels.KERNELS[kernel]}")
        # Each corrector pass, the predictor's own included, solves every
        # system by the kernel: one that fell back would leave fewer.
        want = case["kernels"] * (2 if scheme == "cnab2" else 1)
        assert kernels == want, (
            f"{name}{suffix}: {kernels} kernel calls, not {want}"
        )
        ffts = len(re.findall(r"= \"?stablehlo\.fft\b", text))
        print(f"RESULT {name}{suffix}: {kernels} kernels, {ffts} FFTs")


# ── orchestrator ─────────────────────────────────────────────────────


def _main(
    cases: dict[str, dict],
    script: str,
    only: list[str],
    jobs: int,
    kernel: str,
) -> None:
    """Every combination in its own process, *jobs* at once."""
    rows = [
        (name, scheme, mesh)
        for name in only
        for scheme in cases[name].get("schemes", SCHEMES)
        for mesh in MESHES
    ]
    print(
        f"Lowering the step for cuda, {kernel} kernel: {len(rows)} "
        "combinations",
        flush=True,
    )

    def run(row) -> tuple[str, str]:
        name, scheme, (np0, np1) = row
        # One thread each, so that *jobs* children share the machine.
        env = {
            **os.environ,
            "DNSJAX_QUIET_STARTUP": "1",
            "NPROC": "1",
            "XLA_FLAGS": (
                f"--xla_force_host_platform_device_count={np0 * np1} "
                "--xla_cpu_multi_thread_eigen=false"
            ),
        }
        label = f"{name} {scheme} ({np0}, {np1})"
        cmd = [sys.executable, os.path.abspath(script), "--worker"]
        cmd += [name, scheme, str(np0), str(np1), "--kernel", kernel]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, env=env, timeout=900
        )
        out = [x for x in proc.stdout.splitlines() if x.startswith("RESULT")]
        if proc.returncode or len(out) != 2:
            why = (proc.stderr or proc.stdout).strip()[-600:]
            print(f"FAIL {label}: {why}", flush=True)
            return label, why
        steps = "; ".join(x.removeprefix("RESULT ") for x in out)
        print(f"PASS {label}: {steps}", flush=True)
        return label, ""

    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(run, rows))
    failures = [r for r in results if r[1]]
    sys.exit(report(len(results) - len(failures), failures))


def cli(cases: dict[str, dict], script: str) -> None:
    """Run *script*'s *cases*: all, ``--only`` some, or one ``--worker``."""
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--worker", nargs=4, metavar=("CASE", "SCHEME", "NP0", "NP1")
    )
    parser.add_argument(
        "--only", nargs="+", choices=list(cases), help="a subset of cases"
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="processes at once (default 4)"
    )
    parser.add_argument(
        "--kernel",
        choices=list(_gpu_kernels.KERNELS),
        default="triton",
        help="the kernel of the banded solves (default triton)",
    )
    args = parser.parse_args()
    if args.worker:
        name, scheme, np0, np1 = args.worker
        _worker(cases[name], name, scheme, (int(np0), int(np1)), args.kernel)
    else:
        only = args.only or list(cases)
        _main(cases, script, only, args.jobs, args.kernel)
