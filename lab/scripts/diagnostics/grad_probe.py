#!/usr/bin/env python3
r"""Probe which dnsjax stepping configurations differentiate.

Per configuration: does a time step admit forward mode
(:func:`jax.jvp`), a batch of it (:func:`jax.vmap`), reverse mode
(:func:`jax.grad`) and a second derivative, forward over reverse?  The
quantity differentiated is the perturbation kinetic energy after a few
steps, with respect to the initial spectral state -- the shape every
adjoint-based use starts from (optimal perturbations, sensitivity,
control).  Each result is compared with a central difference along one
random direction, because a derivative can return a number that is not
the derivative.

**Reading the table.**  ``jax.grad`` fails on any configuration whose
corrector iterates to a tolerance: a dynamic trip count
(``lax.while_loop``) has no reverse rule.  ``step.corrector_iterations
= n`` fixes the count, lowers to a scan, and differentiates -- the
opt-in the rest of the table is about.  The exception is
triply-periodic ``cnab2``, whose explicit-AB2 step runs no corrector at
all and so differentiates unconditionally.  See
``docs/differentiability.md``.  The exit status is 1 when a row does
anything else, or when a derivative misses its central difference by more
than :data:`REL_MAX`.

**One subprocess per configuration.**  A sweep cannot run in one
process (why: ``tests/test_autodiff.py``), so the script re-executes
itself with ``--child`` per row and parses one ``@@RESULT`` line back,
the same idiom as ``lab/scripts/performance/solver_benchmark.py``.  It
imports nothing from ``tests/``.

Usage::

    uv run python lab/scripts/diagnostics/grad_probe.py  # 12 rows, CPU
    uv run python lab/scripts/diagnostics/grad_probe.py --full
    uv run python lab/scripts/diagnostics/grad_probe.py \
        --dist.platform cuda
    uv run python lab/scripts/diagnostics/grad_probe.py --full \
        --dist.platform cuda --kernels triton mosaic

The default is CPU in double precision.  ``--dist.platform cuda`` needs
a GPU: there the banded solve and its transpose are compiled for the
card, which no check on another machine runs.

``--cost NX NY NZ`` adds what a derivative costs on that grid, for every
configuration with a fixed corrector count: the time of the energy alone
and, as multiples of it, of one forward and of one reverse derivative
(the fastest of five calls), and the temporaries of each compiled program.

``--solver.wall_normal_matvec banded`` (or ``dense``) steps the
wall-bounded configurations with the wall-normal derivatives applied that
way, and leaves the triply-periodic ones out.

``--full`` takes every kernel of the platform by its name, ``none`` (the
portable sweep) among them, and ``--kernels`` keeps the configurations that
solve through the named ones.

``--mesh 2 2`` steps on four devices, in this process: four GPUs, or on a
CPU ``XLA_FLAGS=--xla_force_host_platform_device_count=4``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jax

REPO = Path(__file__).resolve().parents[3]
PY = REPO / ".venv" / "bin" / "python3"
SELF = Path(__file__).resolve()
RESULT_TAG = "@@RESULT "

#: The largest relative gap between a gradient and its central
#: difference, whose own error is some 1e-9 at the step used.
REL_MAX = 1e-6

#: The ways of differentiating, and their names in the table.
MODES = {
    "jvp": "forward mode",
    "batch": "a batch of it",
    "grad": "reverse mode",
    "second": "second derivative",
}

#: ``(system, scheme, corrector_iterations, backend, gpu_kernel)``.
#: A ``None`` field is left unset (``gpu_kernel``: the platform's
#: default); ``backend`` and ``gpu_kernel`` are both ``None`` on the
#: triply-periodic rows, whose surface carries neither (the implicit
#: step is diagonal in spectral space).
_Row = tuple[str, str, int, str | None, str | None]

#: The curated default: every axis covered at least once, 12 rows.
ROWS: tuple[_Row, ...] = (
    ("kolmogorov", "iterative-cn", 0, None, None),
    ("kolmogorov", "iterative-cn", 3, None, None),
    ("kolmogorov", "cnab2", 0, None, None),
    ("kolmogorov", "cnab2", 3, None, None),
    ("plane-couette", "iterative-cn", 0, "banded", None),
    ("plane-couette", "iterative-cn", 3, "banded", None),
    ("plane-couette", "cnab2", 0, "banded", None),
    ("plane-couette", "cnab2", 3, "banded", None),
    ("plane-couette", "iterative-cn", 3, "dense", None),
    ("plane-couette", "iterative-cn", 3, "banded", "none"),
    ("pipe", "iterative-cn", 3, "banded", None),
    ("pipe", "cnab2", 3, "banded", None),
)

SYSTEMS = ("kolmogorov", "plane-couette", "pipe")
FLOW_MODULES = {
    "kolmogorov": "dnsjax.flows.triply_periodic.monochromatic",
    "plane-couette": "dnsjax.flows.wall_bounded.plane_couette",
    "pipe": "dnsjax.flows.wall_bounded.pipe",
}
#: Small enough that a row costs seconds, large enough that the
#: nonlinear term, the influence-matrix pass and the banded solve all
#: run on more than a trivial mode set.
NX, NY, NZ = 8, 17, 8
NY_PERIODIC = 16
N_STEPS = 2
#: The random IC's seed.  Fixed on purpose, like every seed in the
#: benchmarks and diagnostics (``init.random_seed`` itself defaults to
#: drawing one).
SEED = 1


def full_rows(platform: str) -> tuple[_Row, ...]:
    """The cross product behind ``--full``, each kernel by its name."""
    from dnsjax.parameters import GPU_KERNELS

    kernels = ("none",)
    kernels += tuple(k for k, on in GPU_KERNELS.items() if platform in on)
    rows: list[_Row] = []
    for system in SYSTEMS:
        for scheme in ("iterative-cn", "cnab2"):
            for n in (0, 3):
                if system == "kolmogorov":
                    rows.append((system, scheme, n, None, None))
                    continue
                for backend in ("banded", "dense"):
                    for kern in kernels if backend == "banded" else (None,):
                        rows.append((system, scheme, n, backend, kern))
    return tuple(rows)


def of_kernels(rows: tuple[_Row, ...], kernels: list[str]) -> tuple[_Row, ...]:
    """The *rows* that name one of *kernels*."""
    return tuple(row for row in rows if row[4] in kernels)


def label(row: _Row) -> str:
    """One-line human name for a configuration."""
    system, scheme, n, backend, kern = row
    bits = [system, scheme, "dynamic" if n == 0 else f"fixed n={n}"]
    if backend is not None:
        bits.append(backend)
    if kern is not None:
        bits.append(f"gpu_kernel={kern}")
    return " / ".join(bits)


# ── the child: one configuration, measured ───────────────────────


def run_child(a: argparse.Namespace) -> None:
    """Measure one configuration and print its ``@@RESULT`` line."""
    import importlib

    import jax
    import jax.numpy as jnp

    from dnsjax.bootstrap import configure_jax_platform
    from dnsjax.parameters import (
        Parameters,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    periodic = a.system == "kolmogorov"
    nx, ny, nz = a.cost or (NX, NY_PERIODIC if periodic else NY, NZ)
    solver: dict = {}
    if a.backend:
        solver["backend"] = a.backend
    if a.gpu_kernel:
        solver["gpu_kernel"] = a.gpu_kernel
    if a.matvec:
        solver["wall_normal_matvec"] = a.matvec
    update_parameters(
        Parameters(
            dist={"np0": a.mesh[0], "np1": a.mesh[1]},
            phys={"system": a.system, "re": 100.0},
            geo={"lx": 5.0} if a.system == "pipe" else {"lx": 5.0, "lz": 5.0},
            res={
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "fd_order": 4 if a.cost is None else 8,
                "double_precision": True,
            },
            step={
                "scheme": a.scheme,
                "dt": 0.005,
                "corrector_iterations": a.corrector_iterations,
            },
            solver=solver,
        )
    )
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(a.platform)

    mod = importlib.import_module(FLOW_MODULES[a.system])
    from dnsjax.ic.random_field import generate_random_state

    s0 = generate_random_state(0.1, 0.4, 0.4, 0.14, SEED)

    # Physical in, physical out: the basis crossing of
    # ``tests/test_autodiff.py``'s ``_energy_after_steps`` (its comment).
    to_solver = getattr(mod, "to_solver_basis", lambda x: x)
    from_solver = getattr(mod, "from_solver_basis", lambda x: x)

    def energy(state):
        """Perturbation energy after ``N_STEPS`` steps from *state*.

        The steppers donate their inputs, so a caller that keeps its
        own state hands them a copy.
        """
        s = to_solver(jnp.copy(state))
        if a.scheme == "cnab2":
            # RHS-shaped: 3 physical components in every row.
            carry = jnp.zeros_like(s[:3])
            _, carry, *_ = mod.step_cnab2(jnp.copy(s), carry)
            for _ in range(N_STEPS):
                s, carry, *_ = mod.step_cnab2(s, carry)
        else:
            for _ in range(N_STEPS):
                s, *_ = mod.predict_and_fully_correct(s)
        return mod.get_perturbation_energy(from_solver(s))

    if a.cost is not None:
        print(RESULT_TAG + json.dumps(_cost(energy, s0)))
        return

    rec: dict = {}

    def attempt(what: str, derivative: Callable, difference: Callable) -> None:
        """Record *derivative* and how far *difference* is from it."""
        try:
            ad, fd = float(derivative()), float(difference())
            rec[what], rec[f"{what}_ad"], rec[f"{what}_fd"] = "ok", ad, fd
            rec[f"{what}_rel"] = abs(fd - ad) / max(abs(fd), 1e-300)
        except Exception as exc:  # noqa: BLE001 - reported, not handled
            rec[what] = f"{type(exc).__name__}: {_first_line(exc)}"

    # Complex, so that the imaginary half of a derivative counts too.
    d = jax.jit(
        lambda: jax.random.normal(jax.random.key(0), s0.shape, s0.dtype),
        out_shardings=s0.sharding,
    )()
    eps = 1e-6

    def central(f: Callable) -> Callable:
        return lambda: (f(s0 + eps * d) - f(s0 - eps * d)) / (2 * eps)

    def pair(g: jax.Array) -> jax.Array:
        # For a real-valued function of a complex input jax.grad returns
        # df/dx - i df/dy, so the derivative along d is Re(sum(g d)).
        return jnp.real(jnp.sum(g * d))

    def forward(d: jax.Array) -> jax.Array:
        return jax.jvp(energy, (s0,), (d,))[1]

    slope = jax.grad(energy)
    attempt("jvp", lambda: forward(d), central(energy))
    attempt(
        "batch",
        lambda: jax.vmap(forward)(jnp.stack([0 * d, d]))[1],
        central(energy),
    )
    attempt("grad", lambda: pair(slope(s0)), central(energy))
    attempt(
        "second",
        lambda: pair(jax.jvp(slope, (s0,), (d,))[1]),
        central(lambda s: pair(slope(s))),
    )
    print(RESULT_TAG + json.dumps(rec))


def _cost(energy: Callable, s0: jax.Array) -> dict:
    """Seconds and temporaries of the energy and its two derivatives."""
    import jax

    out = {}
    for what, f in (
        ("value", energy),
        ("jvp", lambda s: jax.jvp(energy, (s,), (s,))),
        ("grad", jax.value_and_grad(energy)),
    ):
        program = jax.jit(f).lower(s0).compile()
        memory = program.memory_analysis()
        times = []
        for _ in range(6):
            start = time.perf_counter()
            jax.block_until_ready(program(s0))
            times.append(time.perf_counter() - start)
        out[what] = min(times[1:])
        out[f"{what}_mib"] = memory.temp_size_in_bytes / 2**20
    return out


def _first_line(exc: BaseException) -> str:
    """The first line of an exception, clipped."""
    text = str(exc).strip().splitlines()
    return (text[0] if text else "")[:200]


def _reason(message: str) -> str:
    """A table-width reason from a failure message.

    Reverse mode's refusal names the primitive it could not transpose,
    the cell's whole content; the rest of JAX's message is a paragraph
    of advice, too long for the table.
    """
    if "while_loop" in message:
        return "refused: `lax.while_loop`"
    return message[:60]


# ── the parent: spawn, collect, tabulate ─────────────────────────


def spawn(
    row: _Row,
    platform: str,
    timeout: int,
    mesh: list[int],
    cost: list[int] | None = None,
    matvec: str | None = None,
) -> dict:
    """Run one configuration in its own process; parse its result."""
    system, scheme, n, backend, kern = row
    cmd = [
        str(PY), str(SELF), "--child",
        "--system", system,
        "--scheme", scheme,
        "--corrector-iterations", str(n),
        "--dist.platform", platform,
        "--mesh", *map(str, mesh),
    ]  # fmt: skip
    if kern:
        cmd += ["--gpu-kernel", kern]
    if backend:
        cmd += ["--backend", backend]
    if cost:
        cmd += ["--cost", *map(str, cost)]
    if matvec:
        cmd += ["--solver.wall_normal_matvec", matvec]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO
        )
    except subprocess.TimeoutExpired:
        return dict.fromkeys(MODES, "timeout")
    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_TAG):
            return json.loads(line[len(RESULT_TAG) :])
    tail = (proc.stderr or proc.stdout).strip().splitlines()
    note = tail[-1][:90] if tail else f"exit {proc.returncode}"
    return dict.fromkeys(MODES, f"crash: {note}")


def render(rows: tuple[_Row, ...], results: list[dict]) -> str:
    """The Markdown table: each mode's distance from its difference."""
    out = [
        "| configuration | " + " | ".join(MODES.values()) + " |",
        "|---" * (1 + len(MODES)) + "|",
    ]
    for row, rec in zip(rows, results, strict=True):
        cells = [
            f"right to {rec[f'{mode}_rel']:.1e}"
            if rec.get(mode) == "ok"
            else f"**{_reason(str(rec.get(mode)))}**"
            for mode in MODES
        ]
        out.append(f"| {label(row)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def render_cost(rows: tuple[_Row, ...], results: list[dict]) -> str:
    """The Markdown table of ``--cost``."""
    out = [
        "| configuration | energy, ms | forward | reverse "
        "| temporaries, MiB: energy | forward | reverse |",
        "|---" * 7 + "|",
    ]
    for row, rec in zip(rows, results, strict=True):
        if "value" not in rec:
            out.append(f"| {label(row)} | **{rec['jvp']}** |" + " |" * 5)
            continue
        out.append(
            f"| {label(row)} | {1e3 * rec['value']:.2f} "
            f"| x{rec['jvp'] / rec['value']:.2f} "
            f"| x{rec['grad'] / rec['value']:.2f} "
            f"| {rec['value_mib']:.0f} | {rec['jvp_mib']:.0f} "
            f"| {rec['grad_mib']:.0f} |"
        )
    return "\n".join(out)


def fault(row: _Row, rec: dict) -> str | None:
    """What contradicts the module docstring in a row's result, if any."""
    system, scheme, iterations, *_ = row
    dynamic = iterations == 0 and not (
        system == "kolmogorov" and scheme == "cnab2"
    )
    for mode, name in MODES.items():
        said = str(rec.get(mode))
        if said != "ok":
            reverse = mode in ("grad", "second")
            if not (dynamic and reverse and "while_loop" in said):
                return f"{name}: {said}"
        elif not rec[f"{mode}_rel"] <= REL_MAX:
            off = rec[f"{mode}_rel"]
            return f"{name} off its central difference by {off:.1e}"
    return None


def main() -> None:
    from dnsjax.bootstrap import _VALID_PLATFORMS

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--system", choices=SYSTEMS, help=argparse.SUPPRESS)
    ap.add_argument("--scheme", help=argparse.SUPPRESS)
    ap.add_argument(
        "--corrector-iterations", type=int, default=0, help=argparse.SUPPRESS
    )
    ap.add_argument("--backend", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--gpu-kernel", default=None, help=argparse.SUPPRESS)
    ap.add_argument(
        "--cost",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        help="Time the derivatives on this grid instead of checking them.",
    )
    ap.add_argument(
        "--dist.platform",
        dest="platform",
        default="cpu",
        choices=_VALID_PLATFORMS,
        help="JAX backend the children run on (default cpu).",
    )
    ap.add_argument(
        "--solver.wall_normal_matvec",
        dest="matvec",
        choices=("dense", "banded"),
        help="How wall-normal derivatives are applied; wall-bounded only.",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Sweep the whole cross product instead of the 12 curated rows.",
    )
    ap.add_argument(
        "--kernels",
        nargs="+",
        metavar="K",
        help="Keep the rows that name one of these GPU kernels.",
    )
    ap.add_argument(
        "--mesh",
        type=int,
        nargs=2,
        default=[1, 1],
        metavar=("NP0", "NP1"),
        help="the device mesh of every configuration (default 1 1)",
    )
    ap.add_argument(
        "--timeout", type=int, default=900, help="Per-child timeout (s)."
    )
    a = ap.parse_args()

    if a.child:
        if a.system is None:
            ap.error("--child requires --system")
        run_child(a)
        return

    rows = full_rows(a.platform) if a.full else ROWS
    if a.cost:
        rows = tuple(row for row in rows if row[2] > 0)
    if a.matvec:
        rows = tuple(row for row in rows if row[0] != "kolmogorov")
    if a.kernels:
        rows = of_kernels(rows, a.kernels)
        if not rows:
            ap.error(f"no configuration names a kernel of {a.kernels}")
    print(f"grad_probe: {len(rows)} configurations on {a.platform}\n")
    results = []
    for i, row in enumerate(rows, 1):
        print(f"  [{i}/{len(rows)}] {label(row)}", flush=True)
        results.append(
            spawn(row, a.platform, a.timeout, a.mesh, a.cost, a.matvec)
        )

    if a.cost:
        print("\n" + render_cost(rows, results) + "\n")
        sys.exit(0 if all("value" in rec for rec in results) else 1)
    print("\n" + render(rows, results) + "\n")
    faults = [
        f"{label(row)}: {said}"
        for row, rec in zip(rows, results, strict=True)
        if (said := fault(row, rec)) is not None
    ]
    if faults:
        print("Not as the table's introduction says:")
        for line in faults:
            print(f"  {line}")
    sys.exit(1 if faults else 0)


if __name__ == "__main__":
    main()
