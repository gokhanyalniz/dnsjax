#!/usr/bin/env python3
r"""Per-rank memory of one production run on candidate layouts, offline.

Before a run is submitted, the questions are how much memory each rank
needs on a given ``(np0, np1)`` grid and whether a node full of such
ranks fits.  XLA's own buffer assignment answers the data part: the
run's time step is
lowered **as the run calls it** (the ``fourier`` and ``flow``
singletons passed as arguments; a ``jit`` of the bound step would bake
them in as constants and measure a different program), compiled, and
read through ``memory_analysis()``.  Nothing executes, so the figures
are deterministic: no hardware, no timing noise.

A production problem does not fit on the machine that sizes it, so each
layout is compiled at a **reduced** problem, on that layout's own grid
of forced host devices, and extrapolated.  Every per-device array has
at most one streamwise extent -- the stored ``kx`` modes in spectral
space, the oversampled ``x`` points in physical space -- and both are
proportional to ``nx``, so a per-device byte count is ``c + k * nx``
along ``nx``, with ``c`` the arrays that have no streamwise axis (the
dense wall-normal matrices, the wavenumber vectors).  Each row
therefore compiles **two** reduced problems, at one and two ``kx``
modes per device (``nx = 2 np1`` and ``4 np1``; 16 and 32 when
``np1 = 1``; under ``--gpu``, one and two of the kernel's mode tiles
per device), fits ``c`` and ``k``, and evaluates the fit at the
production ``nx``, its ``x`` pads included (:func:`_production_nx`).
Scaling a single reduced problem instead would scale ``c`` too, and
overstate a layout with many ``kx`` modes per device several-fold.

Every axis but ``x`` keeps its production size, so its divisibility
pads and FFT-friendly roundings are the production ones -- with one
exception.  The reduced problems stay inside a memory budget
(``--child-field-mib``, the size of one reduced field; a few GiB of
peak per child at the default), which a layout with many ``kx`` modes
per device exceeds at the production wall-normal size.  Such a layout
is also reduced in ``ny`` (wall-bounded flows; to a multiple of
``np0``, so the reduced problem carries no wall-normal padding).  Its
arguments and outputs, all spectral, are scaled back by the spectral
rows, and its temporaries, which mix both spaces, by the larger of the
two per-device ratios: spectral rows, and physical rows, padding
included.  That overstates them where ``np0`` pads ``ny`` by much; raise
``--child-field-mib`` for the production size itself.  The printed ``y``
column shows the reduced size, so such rows can be told apart.  Under
``solver.backend = "dense"`` the factors grow as ``ny**2``, so ``ny``
always keeps its production size.

What is measured is the step program -- ``predict_and_fully_correct``,
or ``step_cnab2`` under ``step.scheme = "cnab2"`` -- per device:
arguments (the state and every operator, resident for the whole run),
temporaries, and outputs not aliased to an input.  ``--measured``
lowers its measured variant instead (``predict_and_fully_correct_measured``
or ``step_cnab2_measured``, which a run calls on the steps that record
``steps.dat`` or read the adaptive CFL).  A run calling both peaks at
about the larger of the two programs' temporaries, not their sum: a
plane Couette run at 256 x 129 x 128 on CPU writing ``steps.dat`` every
step peaked 0.21 GiB above the same run without it, where the two
programs' temporaries differ by 0.12 GiB.  ``--dump DIR`` keeps the
XLA dump of each layout's larger reduced problem, in
``DIR/<layout>-c<chunks>``, for :mod:`memory_peak` (beside this script)
to say what the temporaries hold.  What is *not* measured: each
process's own runtime (Python, jaxlib, the compiled programs, MPI
buffers).  The closing ``Peak host memory`` line of a small CPU run
measures that; pass it as ``--overhead-gib`` to compare a node's total
against ``--node-gib``.  It depends on the grid: it grows with each
rank's exchange partners, ``np0 + np1 - 2`` (the ``dnsjax.parameters``
Design notes, "Memory per exchange partner"), so measure it on the grid
in question, or scale it by that law.

**The setup.**  A run allocates its operators before its state, and
building them takes more than keeping them: a band is assembled, factored
whole, then cut, padded and stacked.  The ``setup`` column is the peak of
that: before each of the setup's programs (:data:`SETUP`), the arrays that
are alive, plus the program's own temporaries and outputs.  A node's total
takes whichever of setup and step is larger.

**The step on an NVIDIA GPU, without one.**  ``--gpu SPEC`` compiles
the same program for the GPU that *SPEC* describes and reads its
device-memory assignment: XLA's CUDA compiler runs in full (fusion,
layout, schedule, the banded solve's kernels, buffer assignment) on
compile-only devices.  It needs JAX's CUDA plugin and Triton, so Linux with
``dnsjax[cuda13]``, and neither a GPU nor a driver; on a Mac, a
container in a virtual machine does.  *SPEC* is a target
description in protobuf text, such as ``h100_sxm.txtpb`` in XLA's
``xla/backends/gpu/target_config/specs``.  The solver makes its choices
for a GPU: the banded kernel, whole-tile factors, the dense wall-normal
matvec.  With ``--dump``, the dump holds the optimized program and the
sequence of kernels and library calls a run would launch.  Outside its
reach: speed; the choices XLA makes by timing candidates on the device
(autotuning is off); and memory that is not in the program's buffer
assignment, the work areas of cuFFT among it.

Usage (from the repository root)::

    # the configuration of a parameters.toml, three layouts
    .venv/bin/python lab/scripts/performance/memory_budget.py \
        --toml parameters.toml \
        --layouts 128x1 1x128 4x32 --chunks 1 2 \
        --ranks-per-node 128 --overhead-gib 0.6 --node-gib 230
    # command-line parameters instead of a TOML
    .venv/bin/python lab/scripts/performance/memory_budget.py --solver-args \
        "--phys.system plane-poiseuille --res.nx 1280 --res.ny 385 \
         --res.nz 320" --layouts 1x128
    # the measured step, its dump read by memory_peak.py
    .venv/bin/python lab/scripts/performance/memory_budget.py --solver-args \
        "--phys.system plane-poiseuille --res.nx 1280 --res.ny 385 \
         --res.nz 320" --layouts 1x1 --measured --dump dumps
    python lab/scripts/performance/memory_peak.py dumps/1x1-c1
    # the memory of four H100s, on a machine without one
    python lab/scripts/performance/memory_budget.py --solver-args \
        "--phys.system plane-poiseuille --res.nx 512 --res.ny 385 \
         --res.nz 512" --layouts 2x2 --gpu h100_sxm.txtpb

One subprocess per reduced problem (the singletons are built at
import, so a problem needs a process of its own), run one at a time;
each forces ``np0 * np1`` CPU devices.  Expect a minute or two per row.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GIB = 2**30

#: The fewest wall-normal points a reduced problem keeps.
NY_MIN = 33

#: The reported quantities, as ``memory_analysis`` fields.
FIELDS = ("argument", "temp", "output", "alias", "setup")

#: The programs of :mod:`dnsjax.solvers` that build the banded operators.
SETUP = (
    "_assemble_banded_jit",
    "_factor_checked",
    "_trim_factors",
    "_kernel_storage",
    "_stack_arrays",
)

#: The step programs ``--dump`` keeps (an XLA module-name pattern).
STEP_MODULES = ".*(predict_and_fully_correct|step_cnab2).*"


def _layout(text: str) -> tuple[int, int]:
    a, b = text.lower().split("x")
    return int(a), int(b)


def _reduction(
    np0: int,
    np1: int,
    ny: int,
    nz: int,
    reduce_ny: bool,
    budget: int,
    tile: int = 1,
) -> tuple[tuple[int, int], int]:
    """``((nx_lo, nx_hi), ny_red)`` for one layout.

    *budget* bounds one reduced field, ``nx_hi * ny_red * nz`` doubles,
    in bytes.  ``ny`` shrinks only under *reduce_ny* and when the
    production size would exceed it, to a multiple of ``np0`` and no
    fewer than :data:`NY_MIN` points.  Under a *tile* of ``kx`` modes,
    which the GPU kernel pads a device's modes to, the two problems hold
    one tile and two: anything less grows in steps, not with ``nx``.
    """
    nx_lo = 2 * np1 * max(tile, 1 if np1 > 1 else 8)
    nx_hi = 2 * nx_lo
    ny_red = ny
    if reduce_ny and nx_hi * ny * nz * 8 > budget:
        rows = max(budget // (nx_hi * nz * 8), NY_MIN)
        ny_red = min(
            ny, max(np0 * (rows // np0), np0 * math.ceil(NY_MIN / np0))
        )
    return (nx_lo, nx_hi), ny_red


def _production_nx(p, np0: int, np1: int, tile: int = 1) -> float:
    """The ``nx`` at which the fit reproduces the production device.

    The stored ``kx`` modes per device and the oversampled ``x`` points
    are both proportional to ``nx`` before divisibility padding and
    FFT-friendly rounding; whichever of the two the production layout
    inflates more decides (the conservative reading).  The modes count
    in whole *tile*s (:func:`_reduction`).
    """
    from dnsjax.parameters import PaddedResolution

    q = p.model_copy(deep=True)
    q.dist.np0, q.dist.np1 = np0, np1
    pr = PaddedResolution()
    pr.set_padded_resolution(q)
    kx_dev = tile * math.ceil((p.res.nx // 2) / np1 / tile)
    return max(
        2 * np1 * kx_dev,
        2 * pr.nx_padded / p.phys.oversampling_factor,
        p.res.nx,
    )


def padded_sizes(p, np0: int, np1: int) -> tuple[int, int, int, int]:
    """``(y, z, kz, kx)`` of the parameters *p* on a ``(np0, np1)`` grid.

    Mirrors :mod:`dnsjax.sharding`, JAX-free: the physical wall-normal
    axis and the stored ``kz`` modes padded to multiples of ``np0``, the
    stored ``kx`` modes to multiples of ``np1``, and the oversampled
    ``z``, an FFT-friendly multiple of ``np1``.
    """
    from dnsjax.flows.registry import periodic_systems
    from dnsjax.parameters import PaddedResolution, round_up_padded

    q = p.model_copy(deep=True)
    q.dist.np0, q.dist.np1 = np0, np1
    pr = PaddedResolution()
    pr.set_padded_resolution(q)
    periodic = p.phys.system in periodic_systems
    return (
        pr.ny_padded if periodic else round_up_padded(p.res.ny, np0),
        pr.nz_padded,
        round_up_padded(p.res.nz - 1, np0),
        round_up_padded(p.res.nx // 2, np1),
    )


def _production_padding(p, np0: int, np1: int, wall: bool) -> str:
    """The production layout's pads, as its start-up lines report them."""
    y, z, kz, kx = padded_sizes(p, np0, np1)
    rows = f"y +{y - p.res.ny}, " if wall else ""
    return f"  [{rows}kz {kz}, kx {kx}, z_pad {z}]"


def _y_scales(ny: int, ny_red: int, np0: int) -> tuple[float, float]:
    """Production / reduced per-device wall-normal rows.

    The spectral rows' ratio, which arguments and outputs scale by, and
    an upper bound for the temporaries: the larger of that and the
    physical rows' ratio, padding included.
    """
    spec = ny / ny_red
    phys = math.ceil(ny / np0) / math.ceil(ny_red / np0)
    return spec, spec if ny_red == ny else max(phys, spec)


def _gpu_mesh(spec: Path, shape: tuple[int, int], axes: tuple):
    """An Explicit mesh of compile-only devices of the GPU *spec*."""
    import jax
    import numpy as np
    from jax.experimental import topologies

    devices = topologies.get_topology_desc(
        platform="cuda",
        target_config=spec.read_text(),
        topology=f"1x1x{math.prod(shape)}",
    ).devices
    return jax.sharding.Mesh(
        np.array(devices).reshape(shape),
        axes,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(shape),
    )


def _lower_on(mesh, step, args: tuple):
    """Lower the jitted *step* for *mesh*, placed as on the host's mesh."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec

    from dnsjax.sharding import sharding

    def abstract(leaf):
        if not isinstance(leaf, jax.Array):
            return leaf
        placed = isinstance(leaf.sharding, NamedSharding)
        partition = leaf.sharding.spec if placed else PartitionSpec()
        return jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, partition)
        )

    args = jax.tree.map(abstract, args)
    sharding.mesh = mesh
    # A host callback needs a live client of the target platform.
    jax.debug.print = lambda *args, **kwargs: None
    with jax.set_mesh(mesh):
        traced = step.trace(*args)
        # Mosaic writes its kernels for the default device's card.
        with jax.default_device(mesh.devices.flat[0]):
            return traced.lower()


@contextlib.contextmanager
def _setup_peak() -> Iterator[list[int]]:
    """Follow one device's memory while a flow is built.

    Yields a list whose one entry is the peak in bytes, as the module
    docstring's "The setup" defines it; every program runs as usual.
    """
    import jax

    import dnsjax.solvers as solvers

    def alive() -> int:
        """Bytes of one device's part of every live array."""
        return sum(
            math.prod(a.sharding.shard_shape(a.shape)) * a.itemsize
            for a in jax.live_arrays()
        )

    peak = [0]

    def followed(program):
        def call(*args, **kwargs):
            if not any(
                isinstance(leaf, jax.core.Tracer)
                for leaf in jax.tree.leaves((args, kwargs))
            ):
                m = program.lower(*args, **kwargs).compile().memory_analysis()
                own = m.temp_size_in_bytes + m.output_size_in_bytes
                peak[0] = max(peak[0], alive() + own - m.alias_size_in_bytes)
            return program(*args, **kwargs)

        return call

    held = {name: getattr(solvers, name) for name in SETUP}
    for name, program in held.items():
        setattr(solvers, name, followed(program))
    try:
        yield peak
    finally:
        peak[0] = max(peak[0], alive())
        for name, program in held.items():
            setattr(solvers, name, program)


def _card_args(args: argparse.Namespace) -> list[str]:
    """What makes the parameters those of a run on the card of ``--gpu``."""
    return ["--dist.platform", "cuda"] if args.gpu else []


def _child(args: argparse.Namespace) -> int:
    """Compile the step at one reduced problem; print one JSON line."""
    from dnsjax.bootstrap import (
        configure_jax_platform,
        platform_from_argv,
        resolve_parameters,
    )
    from dnsjax.parameters import (
        Parameters,
        gpu_kernel,
        padded_res,
        params,
        update_parameters,
        validate_parameters,
    )

    cli = shlex.split(args.solver_args) + [
        "--dist.np0",
        str(args.np0),
        "--dist.np1",
        str(args.np1),
        "--solver.rhs_transform_chunks",
        str(args.chunk),
        *_card_args(args),
    ]
    resolve_parameters(cli, toml_path=Path(args.toml) if args.toml else False)
    update_parameters(Parameters(res={"nx": args.nx_red, "ny": args.ny_red}))
    # The reduced snapshots' targets, sized for the production grid, are
    # no part of the step.
    params.lowres.nx = params.lowres.ny = params.lowres.nz = None
    validate_parameters()
    kernel = gpu_kernel()
    padded_res.set_padded_resolution(params)
    configure_jax_platform(
        platform_from_argv(), double_precision=params.res.double_precision
    )

    import importlib

    import jax
    import jax.numpy as jnp

    import dnsjax.solvers as solvers
    from dnsjax.flows.registry import spec_for
    from dnsjax.sharding import sharding

    if args.gpu:
        # What a GPU run chooses, before the flow stores its factors.
        # The setup runs on the host, where the kernel does not: its solves
        # return their right-hand sides, of which only the shapes count.
        solvers._force_kernel = kernel
        sweep, solvers._sweep = solvers._sweep, lambda f, b, *_: b
        if params.solver.wall_normal_matvec == "auto":
            params.solver.wall_normal_matvec = "dense"
    spec = spec_for(params.phys.system)
    with _setup_peak() as setup:
        mod = importlib.import_module(spec.flow_module)
    state = mod.init_state()
    to_solver = getattr(mod, "to_solver_basis", None)
    if to_solver is not None:
        state = to_solver(state)
    jax.block_until_ready(state)
    if args.gpu:
        solvers._sweep = sweep

    def cells(fn):
        """What the bound step closes over: the jitted step, its flow
        and its ``fourier``, a module global in the periodic family."""
        bound = dict(
            zip(
                fn.__code__.co_freevars,
                (c.cell_contents for c in fn.__closure__),
                strict=True,
            )
        )
        bound.setdefault("fourier", fn.__globals__.get("fourier"))
        return bound

    suffix = "_measured" if args.measured else ""
    if params.step.scheme == "cnab2":
        name = "step_cnab2"
        carry = (jnp.zeros_like(state[: spec.n_components]),)
    else:
        name, carry = "predict_and_fully_correct", ()
    c = cells(getattr(mod, name + suffix))
    step = c[f"_{name}{suffix}_jit"]
    step_args = (state, *carry, c["fourier"], c["flow"])
    if args.gpu:
        mesh = _gpu_mesh(
            args.gpu, (args.np0, args.np1), sharding.mesh.axis_names
        )
        if solvers._force_kernel == "triton":
            from dnsjax import banded_triton

            major, minor = mesh.devices.flat[0].compute_capability.split(".")
            banded_triton.COMPUTE_CAPABILITY = 10 * int(major) + int(minor)
        lowered = _lower_on(mesh, step, step_args)
    else:
        lowered = step.lower(*step_args)
    m = lowered.compile().memory_analysis()
    print(
        "MEMORY_BUDGET "
        + json.dumps(
            {
                "argument": m.argument_size_in_bytes,
                "output": m.output_size_in_bytes,
                "alias": m.alias_size_in_bytes,
                "temp": m.temp_size_in_bytes,
                "setup": setup[0],
            }
        ),
        flush=True,
    )
    return 0


def _run_child(
    args: argparse.Namespace,
    np0: int,
    np1: int,
    chunk: int,
    nx_red: int,
    ny_red: int,
    dump: Path | None = None,
) -> dict | None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        "--np0",
        str(np0),
        "--np1",
        str(np1),
        "--chunk",
        str(chunk),
        "--nx-red",
        str(nx_red),
        "--ny-red",
        str(ny_red),
        "--solver-args",
        args.solver_args,
    ]
    if args.toml:
        cmd += ["--toml", str(Path(args.toml).resolve())]
    if args.measured:
        cmd.append("--measured")
    if args.gpu:
        cmd += ["--gpu", str(args.gpu.resolve())]
    env = dict(os.environ)
    flags = f"--xla_force_host_platform_device_count={np0 * np1} "
    if dump is not None:
        flags += (
            f"--xla_dump_to={dump} --xla_dump_hlo_as_text "
            f"--xla_dump_hlo_module_re={STEP_MODULES} "
        )
    if args.gpu:
        flags += "--xla_gpu_autotune_level=0 "
    env["XLA_FLAGS"] = (flags + env.get("XLA_FLAGS", "")).strip()
    env["DNSJAX_QUIET_STARTUP"] = "1"
    proc = subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=REPO
    )
    for line in proc.stdout.splitlines():
        if line.startswith("MEMORY_BUDGET "):
            return json.loads(line.split(" ", 1)[1])
    print(
        f"  {np0}x{np1} chunks {chunk} at nx {nx_red}, ny {ny_red} failed, "
        f"exit {proc.returncode}:"
    )
    for ln in (proc.stdout + proc.stderr).splitlines()[-12:]:
        print(f"    | {ln}")
    return None


def _parser() -> argparse.ArgumentParser:
    """The options; :func:`_run_child` takes a namespace this parsed."""
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--toml", default=None, help="parameters.toml to read")
    ap.add_argument("--solver-args", default="", help="solver CLI flags")
    ap.add_argument(
        "--layouts",
        nargs="+",
        default=["1x1"],
        help="process grids NP0xNP1 (default: 1x1)",
    )
    ap.add_argument(
        "--chunks",
        type=int,
        nargs="+",
        default=None,
        help="solver.rhs_transform_chunks values (default: the problem's)",
    )
    ap.add_argument(
        "--ranks-per-node",
        type=int,
        default=None,
        help="for the node total (default: all of a layout's ranks)",
    )
    ap.add_argument(
        "--overhead-gib",
        type=float,
        default=0.0,
        help="added to every rank: interpreter, libraries (default: 0)",
    )
    ap.add_argument(
        "--node-gib",
        type=float,
        default=None,
        help="a node's memory, to mark the layouts that exceed it",
    )
    ap.add_argument(
        "--measured",
        action="store_true",
        help="lower the measured step (steps.dat, adaptive CFL)",
    )
    ap.add_argument(
        "--dump",
        type=Path,
        default=None,
        help="keep each layout's larger reduced XLA dump under DIR",
    )
    ap.add_argument(
        "--child-field-mib",
        type=float,
        default=48.0,
        help="largest reduced field (MiB); bounds each child's memory",
    )
    ap.add_argument(
        "--gpu",
        type=Path,
        default=None,
        metavar="SPEC",
        help="compile for the GPU this XLA target description names",
    )
    # Child-process plumbing.
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--np0", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--np1", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--chunk", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--nx-red", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--ny-red", type=int, help=argparse.SUPPRESS)
    return ap


def main() -> int:
    args = _parser().parse_args()
    if args.child:
        return _child(args)

    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.flows.registry import walled_systems
    from dnsjax.parameters import gpu_kernel, kernel_tile, params

    resolve_parameters(
        shlex.split(args.solver_args) + _card_args(args),
        toml_path=Path(args.toml) if args.toml else False,
    )
    prod = params.model_copy(deep=True)
    wall = prod.phys.system in walled_systems
    # Dense factors do not scale with the rows (module docstring).
    reduce_ny = wall and prod.solver.backend != "dense"
    ny, nz = prod.res.ny, prod.res.nz
    budget = int(args.child_field_mib * 2**20)
    kernel = gpu_kernel() if args.gpu and wall else None
    _, tile = kernel_tile(kernel) if kernel else (1, 1)
    print(
        f"{prod.phys.system}, {prod.res.nx} x {ny} x {nz}, fd_order "
        f"{prod.res.fd_order}, scheme {prod.step.scheme}"
        f"{' (measured step)' if args.measured else ''}, "
        f"{'double' if prod.res.double_precision else 'single'} precision"
        f", for {args.gpu.stem if args.gpu else 'the CPU'}"
    )
    if not args.gpu and prod.dist.platform != "cpu":
        print(
            f"note: dist.platform = {prod.dist.platform}, and these are the "
            "CPU program's figures; --gpu SPEC compiles a GPU's."
        )
    print(
        "\nGiB per rank at production size: args = state + operators "
        "(resident),\ntemp = the step's peak transient, out = outputs "
        "not aliased to inputs,\nrank = their sum, fixed = the part of it "
        "independent of nx; setup = the peak\nwhile the operators are "
        "built, before the state exists; y = the reduced\nwall-normal size "
        "when it is not the production one.\n"
    )
    head = (
        f"{'layout':>8} {'chunks':>6} {'args':>7} {'temp':>7} {'out':>6} "
        f"{'rank':>7} {'fixed':>6} {'setup':>7} {'node':>7}  {'y':>4}"
    )
    print(head)
    worst = 0
    for text in args.layouts:
        np0, np1 = _layout(text)
        ranks = np0 * np1
        per_node = min(args.ranks_per_node or ranks, ranks)
        (nx_lo, nx_hi), ny_red = _reduction(
            np0, np1, ny, nz, reduce_ny, budget, tile
        )
        nx_eval = _production_nx(prod, np0, np1, tile)
        y_spec, y_temp = _y_scales(ny, ny_red, np0)
        pads = _production_padding(prod, np0, np1, wall)
        for chunk in args.chunks or [prod.solver.rhs_transform_chunks]:
            lo = _run_child(args, np0, np1, chunk, nx_lo, ny_red)
            dump = (
                None
                if args.dump is None
                else args.dump.resolve() / f"{text}-c{chunk}"
            )
            hi = (
                _run_child(args, np0, np1, chunk, nx_hi, ny_red, dump)
                if lo
                else None
            )
            if lo is None or hi is None:
                worst = 1
                continue
            pred = {}
            fixed = 0.0
            for key in FIELDS:
                ys = y_temp if key == "temp" else y_spec
                k = (hi[key] - lo[key]) / (nx_hi - nx_lo)
                c = lo[key] - k * nx_lo
                pred[key] = (c + k * nx_eval) * ys / GIB
                if key in ("argument", "temp"):
                    fixed += c * ys / GIB
            out = pred["output"] - pred["alias"]
            rank = pred["argument"] + pred["temp"] + out
            node = per_node * (max(rank, pred["setup"]) + args.overhead_gib)
            line = (
                f"{text:>8} {chunk:>6} {pred['argument']:7.3f} "
                f"{pred['temp']:7.3f} {out:6.3f} {rank:7.3f} {fixed:6.3f} "
                f"{pred['setup']:7.3f} "
                f"{node:7.1f}  {ny_red if ny_red != ny else '':>4}"
            )
            if args.node_gib is not None:
                line += "  fits" if node <= args.node_gib else "  OVER"
            print(line + pads, flush=True)
    note = (
        f"\nnode = {args.ranks_per_node or 'all'} ranks x (the larger of "
        "rank and setup + "
        f"{args.overhead_gib:.2f} GiB per-process overhead)"
    )
    if args.node_gib is not None:
        note += f", against {args.node_gib:.0f} GiB"
    print(note + ".")
    return worst


if __name__ == "__main__":
    sys.exit(main())
