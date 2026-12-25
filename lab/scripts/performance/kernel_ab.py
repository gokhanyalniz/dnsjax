#!/usr/bin/env python3
r"""Compare the banded solve's GPU kernels, and tune them.

One process, on one GPU, on the flow and grid that the solver's own flags
describe.  ``--arms`` names the variants; the first is the reference that
the others are timed against::

    # how do the variants compare on this flow?
    .venv/bin/python lab/scripts/performance/kernel_ab.py \
        --arms triton triton:4x32 triton:trimmed triton:stencil mosaic \
        --dist.platform cuda --phys.system plane-couette \
        --res.nx 256 --res.ny 129 --res.nz 256
    # which tile and warp count?  the solves alone
    .venv/bin/python lab/scripts/performance/kernel_ab.py --solve-only \
        --arms triton triton:{1,2,4,8}x{16,32,64,128}:w{1,2,4,8} \
        --csv sweep.csv --dist.platform cuda ...
    # the fastest of such a table, per kernel
    .venv/bin/python lab/scripts/performance/kernel_ab.py --pick sweep.csv

An arm is a kernel (``triton`` or ``mosaic``) and, colon-separated, what
differs from its defaults: ``KZxKX``, the tile; ``wN``, Triton's warps per
program; ``trimmed``, the factors without the structural zeros
(``dnsjax.solvers._TRIM_KERNEL_FACTORS``); ``shared``, one set of factors
for the spanwise modes ``+k`` and ``-k`` (``_SHARE_KERNEL_FACTORS``), the two
rows of a program's tile, whose other side is then 32 modes long with Triton
and 128 with Mosaic; ``barriers``, Mosaic with the
barriers it inserts by itself (``dnsjax.banded_mosaic.AUTO_BARRIERS``);
``stencil``, the wall-normal derivatives as stencils instead of matrix
products (``solver.wall_normal_matvec = "banded"``), which changes the step
and not the solves.  (On a CPU every arm has stencils, unless the run sets
that option to ``dense``.)  A warp has 32 lanes and a Mosaic program four
warps, so a program's lanes carry `$2 m_z m_x / 32 w$` numbers each.  Arms
outside 1 to 4 are left out with a note, since at 8 the window of solved
rows alone fills half of a thread's registers.  So is a Mosaic tile (with
shared factors, each of its rows) that is no multiple of 128 modes, which its
layouts cannot hold, and a tile for shared factors that has not two rows.

Per arm, for ``Lk_op`` and ``Hk_op``:

- the largest difference from the portable sweep's solution, relative to
  the solution, on a random right-hand side.  An arm above ``--tol`` is
  wrong: it is reported, not timed, and the exit status is 1.  ``--check N``
  stops here, after N more solves with the components on either axis: a
  miscompiled program has been seen to change its answer from run to run;
- the time of one solve, and the size of the factors;

and, without ``--solve-only``, for the whole step from a random
perturbation: the time per step, the compiled program's memory, and the
difference between the final states.  An arm whose state is further from the
reference's than :func:`step_limit` is wrong too.  An arm that raises, such as
one that does not fit the card, is reported, and the next one goes on.

**Timing.**  Each arm is timed against the reference in ``--pairs``
alternating pairs whose order flips from one to the next, each sample at
least ``--sample-ms`` long: its calls are queued, and only the last is waited
for, so that the launches overlap the work.  The ratio arm / reference is the
median over the pairs, with its range.  The card holds the whole factors that
every arm is built from, the reference and one arm at a time.

``--csv FILE`` appends a row per arm and quantity.  ``--on-cpu`` executes the
kernels' own source on the CPU instead (``tests/_gpu_kernels.py``): it checks
this script and the arithmetic, and its times mean nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import importlib
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from dnsjax.parameters import KERNEL_TILES

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

FIELDS = [
    "device",
    "jax",
    "system",
    "scheme",
    "nx",
    "ny",
    "nz",
    "fd_order",
    "double",
    "corrector_iterations",
    "quantity",
    "arm",
    "reference",
    "status",
    "error",
    "ms",
    "reference_ms",
    "ratio",
    "ratio_min",
    "ratio_max",
    "factor_mib",
    "argument_mib",
    "temp_mib",
]


@dataclass(frozen=True)
class Arm:
    """One variant of the kernel."""

    name: str
    kernel: str
    tile: tuple[int, int]
    warps: int = 4
    trimmed: bool = False
    barriers: bool = False
    stencil: bool = False
    shared: bool = False

    @property
    def per_lane(self) -> float:
        """Numbers a lane carries: two columns of a tile's modes."""
        return 2 * math.prod(self.tile) / (32 * self.warps)

    @property
    def runs(self) -> bool:
        """Whether the kernel holds its tile (module docstring)."""
        kz, kx = self.tile
        if self.shared and kz != 2:
            return False
        lanes = kx if self.shared else kz * kx
        whole = self.kernel != "mosaic" or lanes % 128 == 0
        return whole and 1 <= self.per_lane <= 4


#: The tiles on shared factors.
SHARED_TILES = {"triton": (2, 32), "mosaic": (2, 128)}


def parse_arm(name: str) -> Arm:
    """The arm that *name* describes (module docstring)."""
    kernel, *rest = name.split(":")
    if kernel not in KERNEL_TILES:
        raise SystemExit(
            f"{name}: no kernel {kernel!r}, only {list(KERNEL_TILES)}"
        )
    tiles = SHARED_TILES if "shared" in rest else KERNEL_TILES
    chosen: dict = {"tile": tiles[kernel]}
    for part in rest:
        if part == "trimmed":
            chosen["trimmed"] = True
        elif part == "barriers" and kernel == "mosaic":
            chosen["barriers"] = True
        elif part in ("stencil", "shared"):
            chosen[part] = True
        elif part[0] == "w" and part[1:].isdigit() and kernel == "triton":
            chosen["warps"] = int(part[1:])
        elif len(sizes := part.split("x")) == 2 and all(
            s.isdigit() for s in sizes
        ):
            chosen["tile"] = (int(sizes[0]), int(sizes[1]))
        else:
            raise SystemExit(f"{name}: {kernel} has no variant {part!r}")
    return Arm(name=name, kernel=kernel, **chosen)


@contextlib.contextmanager
def chosen(arm: Arm, on_cpu: bool) -> Iterator[None]:
    """Trace the solver with *arm* as its kernel.

    What *arm* sets is read while a program is traced, or an operator
    stored, so both happen inside; the compiled program runs anywhere.
    """
    import dnsjax.solvers as solvers
    from dnsjax.parameters import params

    with contextlib.ExitStack() as stack:

        def put(owner: object, name: str, value: object) -> None:
            stack.callback(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, value)

        put(solvers, "_force_kernel", arm.kernel)
        put(solvers, "_TRIM_KERNEL_FACTORS", arm.trimmed)
        put(solvers, "_SHARE_KERNEL_FACTORS", arm.shared)
        put(params.solver, "tile_kz", arm.tile[0])
        put(params.solver, "tile_kx", arm.tile[1])
        if arm.stencil:
            put(params.solver, "wall_normal_matvec", "banded")
        if on_cpu:
            import _gpu_kernels

            stack.enter_context(_gpu_kernels.executing(arm.kernel))
        module = solvers._kernel_module()
        if arm.kernel == "mosaic":
            put(module, "AUTO_BARRIERS", arm.barriers)
        else:
            put(module, "NUM_WARPS", arm.warps)
        put(solvers, "_kernel_module", lambda: module)
        yield


def plain_factors(op: object, plane: tuple[int, int]) -> list[tuple]:
    """Each family's whole factors, unpadded, the diagonal plain."""
    nkz, nkx = plane
    L, U = op.L, op.U
    families = range(L.shape[0]) if L.ndim == 5 else [...]
    pairs = []
    for f in families:
        Lf, Uf = L[f][..., :nkz, :nkx], U[f][..., :nkz, :nkx]
        pairs.append((Lf, Uf.at[:, 0].set(1.0 / Uf[:, 0])))
    return pairs


def operator(pairs: list[tuple], arm: Arm) -> object:
    """The operator *arm* stores; call it inside :func:`chosen`."""
    import numpy as np

    from dnsjax import solvers

    trim = None
    if arm.trimmed:
        reach = np.max([solvers._row_reach(*pair) for pair in pairs], axis=0)
        trim = solvers._least_trim(*reach, pairs[0][0].shape[1])
    mirror = solvers._find_mirror(pairs) if arm.shared else None
    if arm.shared and mirror is None:
        raise ValueError("the factors at +k and -k differ")
    return solvers._pack_banded_factors(pairs, trim, mirror)


def step_limit(
    tol: float, iterations: int, corrector_tolerance: float
) -> float:
    """How far apart round-off can leave two arms' states after the steps.

    *tol* is the limit of one solve.  A corrector without a fixed count of
    *iterations* (0) stops at *corrector_tolerance*: a rounding error can
    cost it an iteration, which moves the state by about as much.
    """
    return 100 * tol + (0 if iterations else 10 * corrector_tolerance)


def queued(fn: Callable[[], object], calls: int) -> float:
    """Seconds per call of *calls* calls, the last one waited for."""
    import jax

    start = time.perf_counter()
    for _ in range(calls):
        last = fn()
    jax.block_until_ready(last)
    return (time.perf_counter() - start) / calls


def paired(
    reference: Callable[[], object],
    arm: Callable[[], object],
    pairs: int,
    sample_ms: float,
) -> tuple[float, float, list[float]]:
    """Median seconds of the arm and the reference, and the pairs' ratios.

    Both return the arrays that they compute, without waiting for them.
    """
    arms = (reference, arm)
    for fn in arms * 2:
        queued(fn, 1)
    once = queued(reference, 1)
    inner = max(1, math.ceil(1e-3 * sample_ms / once))
    times: tuple[list[float], list[float]] = ([], [])
    for pair in range(pairs):
        for which in (0, 1) if pair % 2 else (1, 0):
            times[which].append(queued(arms[which], inner))
    ratios = [a / r for r, a in zip(*times, strict=True)]
    return statistics.median(times[1]), statistics.median(times[0]), ratios


def pick(table: Path) -> dict[str, str]:
    """Each kernel's arm with the smallest geometric-mean ratio.

    Over the solves of *table*, among the arms that were right and timed on
    every one of them, the reference with its ratio of 1 included.
    """
    with table.open() as f:
        rows = [r for r in csv.DictReader(f) if r["quantity"] != "step"]
    cases = {tuple(r[k] for k in FIELDS[:11]) for r in rows}
    logs: dict[str, dict] = {}
    for r in rows:
        case = tuple(r[k] for k in FIELDS[:11])
        if r["status"] == "ok" and r["ratio"]:
            logs.setdefault(r["arm"], {})[case] = math.log(float(r["ratio"]))
    mean = {
        arm: statistics.fmean(of.values())
        for arm, of in logs.items()
        if len(of) == len(cases)
    }
    if not mean:
        raise SystemExit(f"{table}: no arm was timed on every solve")
    best: dict[str, str] = {}
    for arm in sorted(mean, key=mean.get):
        best.setdefault(arm.partition(":")[0], arm)
    return best


def jitted_step(mod: object, scheme: str) -> tuple[Callable, object, object]:
    """The step's function, ``fourier`` and ``flow`` behind the bound step."""
    name = "step_cnab2" if scheme == "cnab2" else "predict_and_fully_correct"
    fn = getattr(mod, name)
    cells = (c.cell_contents for c in fn.__closure__)
    bound = dict(zip(fn.__code__.co_freevars, cells, strict=True))
    step = bound[f"_{name}_jit"].__wrapped__
    return step, bound["fourier"], bound["flow"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compare and tune the banded solve's GPU kernels."
    )
    ap.add_argument("--arms", nargs="+", default=["triton"])
    ap.add_argument("--solve-only", action="store_true")
    ap.add_argument("--check", type=int, default=0, metavar="REPEATS")
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--sample-ms", type=float, default=50.0)
    ap.add_argument("--steps", type=int, default=5, help="steps per call")
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--on-cpu", action="store_true")
    ap.add_argument("--pick", type=Path, metavar="CSV")
    args, solver_args = ap.parse_known_args()
    if args.pick:
        for arm in pick(args.pick).values():
            print(arm)
        return 0

    arms = [parse_arm(name) for name in dict.fromkeys(args.arms)]
    reference, *others = arms
    for arm in [a for a in others if not a.runs]:
        print(f"left out: {arm.name}, {arm.per_lane:g} numbers per lane")
        others.remove(arm)
    sys.path.insert(0, str(REPO / "tests"))

    from dnsjax.bootstrap import (
        configure_jax_platform,
        platform_from_argv,
        resolve_parameters,
    )
    from dnsjax.parameters import padded_res, params, validate_parameters

    resolve_parameters(solver_args, toml_path=False)
    validate_parameters()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(
        platform_from_argv(), double_precision=params.res.double_precision
    )

    import jax
    import jax.numpy as jnp
    import numpy as np

    from dnsjax import solvers
    from dnsjax.flows.registry import spec_for
    from dnsjax.sharding import sharding

    if sharding.np0 * sharding.np1 != 1:
        raise SystemExit("one device only")
    if not args.on_cpu and jax.default_backend() != "gpu":
        raise SystemExit("needs a GPU, or --on-cpu")
    spec = spec_for(params.phys.system)
    if spec.geometry == "triply-periodic" or params.solver.backend != "banded":
        raise SystemExit("needs a wall-bounded flow and the banded backend")
    tol = args.tol or (1e-11 if params.res.double_precision else 1e-3)

    with chosen(reference, args.on_cpu):
        mod = importlib.import_module(spec.flow_module)
        step, fourier, flow = jitted_step(mod, params.step.scheme)
        jax.block_until_ready(flow)
    plane = (sharding.nz_spec, sharding.nx_spec)
    factors = {
        name: plain_factors(getattr(flow, name), plane)
        for name in ("Lk_op", "Hk_op")
    }
    # Every arm stores its own: these would only take room on the card.
    flow.Lk_op = flow.Hk_op = None
    common = {
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "system": params.phys.system,
        "scheme": params.step.scheme,
        "nx": params.res.nx,
        "ny": params.res.ny,
        "nz": params.res.nz,
        "fd_order": params.res.fd_order,
        "double": params.res.double_precision,
        "corrector_iterations": params.step.corrector_iterations,
        "reference": reference.name,
    }
    print(", ".join(f"{k} {v}" for k, v in common.items()), flush=True)
    records: list[dict] = []

    def record(**row: object) -> None:
        records.append(common | row)
        if args.csv:
            new = not args.csv.exists()
            with args.csv.open("a", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(records[-1])

    def right_hand_side(name: str) -> tuple:
        """Random, and the portable sweep's solution of it."""
        pairs = factors[name]
        shape = (params.res.ny, len(pairs), *plane)
        rng = np.random.default_rng(1)
        parts = rng.standard_normal((2, *shape))
        b = jnp.asarray(parts[0] + 1j * parts[1], sharding.complex_type)
        solve = jax.jit(solvers._banded_solve_mode_inner)
        want = [solve(*pair, b[:, c]) for c, pair in enumerate(pairs)]
        return b, jnp.stack(want, axis=1)

    def solver(
        arm: Arm, name: str, b: object, axis: int = 1
    ) -> tuple[Callable, float]:
        """*arm*'s compiled solve, and its factors' MiB."""
        with chosen(arm, args.on_cpu):
            op = operator(factors[name], arm)
            solve = (
                jax.jit(lambda op, b: op.solve(b, component_axis=axis))
                .lower(op, b)
                .compile()
            )
        size = sum(a.nbytes for a in jax.tree.leaves(op)) / 2**20
        return lambda: solve(op, b), size

    def difference(a: object, b: object) -> float:
        worst = float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))
        return worst if math.isfinite(worst) else math.inf

    wrong: set[Arm] = set()

    def failed(quantity: str, arm: Arm, err: Exception) -> None:
        said = f"{type(err).__name__}: {err}".splitlines()[0][:200]
        record(quantity=quantity, arm=arm.name, status=said)
        print(f"{quantity} {arm.name}: FAILED, {said}", flush=True)
        wrong.add(arm)

    def solved(name: str, arm: Arm, b: object, want: object) -> dict:
        """Check and time one arm's solve; its row of the table.

        An arm's factors are freed on return, the reference's excepted.
        """
        fn, size = solver(arm, name, b)
        error = difference(fn(), want)
        if args.check:
            first = jnp.swapaxes(b, 0, 1)
            other, _ = solver(arm, name, first, axis=0)
            error = max(
                error,
                *(difference(fn(), want) for _ in range(args.check)),
                *(
                    difference(jnp.swapaxes(other(), 0, 1), want)
                    for _ in range(args.check)
                ),
            )
        row = {"error": error, "factor_mib": size, "status": "ok"}
        if error > tol:
            row["status"] = "wrong"
            wrong.add(arm)
            print(f"{name} {arm.name}: WRONG by {error:.1e}", flush=True)
        elif args.check:
            print(f"{name} {arm.name}: right to {error:.1e}", flush=True)
        elif arm is reference:
            run[arm] = fn
            row["ratio"] = 1.0
            print(f"{name} {arm.name}: right to {error:.1e}", flush=True)
        elif reference in run:
            ms, ref, ratios = paired(
                run[reference], fn, args.pairs, args.sample_ms
            )
            row |= {
                "ms": 1e3 * ms,
                "reference_ms": 1e3 * ref,
                "ratio": statistics.median(ratios),
                "ratio_min": min(ratios),
                "ratio_max": max(ratios),
            }
            print(
                f"{name} {arm.name}: {1e3 * ms:.3f} ms against "
                f"{1e3 * ref:.3f}, ratio {row['ratio']:.3f} "
                f"({min(ratios):.3f} to {max(ratios):.3f}), right to "
                f"{error:.1e}, factors {size:.1f} MiB",
                flush=True,
            )
        return row

    for name in ("Lk_op", "Hk_op"):
        b, want = right_hand_side(name)
        run: dict[Arm, Callable] = {}
        for arm in (reference, *others):
            try:
                row = solved(name, arm, b, want)
            except Exception as err:  # noqa: BLE001 - reported, and counted
                failed(name, arm, err)
            else:
                record(quantity=name, arm=arm.name, **row)
        run.clear()
        del b, want
    if args.solve_only or args.check or reference in wrong:
        return int(bool(wrong))

    from dnsjax.ic.random_field import generate_random_state

    init = params.init
    start = generate_random_state(
        0.1,
        init.random_smoothness,
        init.random_wall_smoothness,
        init.random_wall_confinement,
        1,
    )
    start = getattr(mod, "to_solver_basis", lambda s: s)(start)
    carry = params.step.scheme == "cnab2"
    donated = (0, 1) if carry else (0,)

    def stepper(arm: Arm) -> tuple[Callable, Callable, object]:
        """Advance *arm*'s own copy of the state; read it; its memory."""
        with chosen(arm, args.on_cpu):
            own = copy.copy(flow)
            for name in ("Lk_op", "Hk_op"):
                setattr(own, name, operator(factors[name], arm))
            live = [start + 0]
            if carry:
                live.append(jnp.zeros_like(start[: spec.n_components]))
            program = (
                jax.jit(lambda *a: step(*a), donate_argnums=donated)
                .lower(*live, fourier, own)
                .compile()
            )

        def advance() -> list:
            for _ in range(args.steps):
                live[:] = program(*live, fourier, own)[: len(live)]
            return live

        return advance, lambda: live[0], program.memory_analysis()

    advance_ref, state_ref, _ = stepper(reference)
    calls_ref = [0]

    def run_ref() -> list:
        calls_ref[0] += 1
        return advance_ref()

    limit = step_limit(
        tol, params.step.corrector_iterations, params.step.corrector_tolerance
    )

    def stepped(arm: Arm) -> dict:
        """Time one arm's step; its row.  Its flow is freed on return."""
        advance, state, memory = stepper(arm)
        calls = [0]

        def run_arm() -> list:
            calls[0] += 1
            return advance()

        # Both arms from one state, so that the final ones compare.
        while calls[0] < calls_ref[0]:
            run_arm()
        ms, ref, ratios = paired(run_ref, run_arm, args.pairs, args.sample_ms)
        while calls[0] < calls_ref[0]:
            run_arm()
        error = difference(state(), state_ref())
        row = {
            "status": "ok" if error <= limit else "wrong",
            "error": error,
            "ms": 1e3 * ms / args.steps,
            "reference_ms": 1e3 * ref / args.steps,
            "ratio": statistics.median(ratios),
            "ratio_min": min(ratios),
            "ratio_max": max(ratios),
            "argument_mib": memory.argument_size_in_bytes / 2**20,
            "temp_mib": memory.temp_size_in_bytes / 2**20,
        }
        print(
            f"step {arm.name}: {row['ms']:.3f} ms against "
            f"{row['reference_ms']:.3f}, ratio {row['ratio']:.3f} "
            f"({min(ratios):.3f} to {max(ratios):.3f}); arguments "
            f"{row['argument_mib']:.1f} MiB, temporaries "
            f"{row['temp_mib']:.1f} MiB; states {error:.1e} apart after "
            f"{args.steps * calls[0]} steps",
            flush=True,
        )
        if error > limit:
            wrong.add(arm)
            print(f"step {arm.name}: WRONG, above {limit:.1e}", flush=True)
        return row

    for arm in [a for a in others if a not in wrong]:
        try:
            row = stepped(arm)
        except Exception as err:  # noqa: BLE001 - reported, and counted
            failed("step", arm, err)
        else:
            record(quantity="step", arm=arm.name, **row)
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
