#!/usr/bin/env python3
r"""Layout and scaling sweep for one production run (JAX-free driver).

Before a production campaign on a new machine, the questions are which
process/device layout makes a step cheapest, what it costs in memory,
and how the step scales with the number of nodes.  This driver launches
the ordinary solver (``.venv/bin/dnsjax``) on one fixed problem over a
matrix of layouts, parses each run's closing summary (``s/t``,
``s/rhs``, the peak memory, the start-up phases), and prints one table
(and, with ``--csv``, one machine-readable row per run).  It launches,
it does not configure: the problem -- system, resolution, horizon -- is
whatever ``--solver-args`` (and ``--toml``) say, so the sweep measures
the run you intend to make.

Targets
-------
``--target cpu`` (a many-core node or several, e.g. 2 x 64-core AMD
EPYC 7742 per node): one rank per core, each pinned to one XLA thread
(the solver's default: :func:`dnsjax.bootstrap.configure_jax_runtime`).
Two launchers:

``--launcher mpirun`` (the default; one node)
    ``mpirun -np N --map-by core --bind-to core`` (Open MPI;
    ``--mpirun-args`` replaces the binding flags for another MPI).
    Sweeps the rank count (``--ranks``).
``--launcher srun`` (Slurm; run the driver inside the allocation)
    ``srun --nodes --ntasks --ntasks-per-node --cpus-per-task
    --hint=nomultithread --distribution --kill-on-bad-exit=1``.
    Sweeps the node count (``--nodes``), the ranks per node
    (``--tasks-per-node``), the cores per rank (``--cpus-per-task``,
    default the node's cores, ``--cores-per-node``, divided evenly,
    which is how an underpopulated node keeps its ranks spread over
    every memory channel) and the task placement (``--distribution``).
    The run directories must be on a filesystem every node sees
    (``--workdir``): a rank on another node cannot enter the driver
    node's ``/tmp``.

At each rank count every ``(np0, np1)`` factorization runs, or only those whose
``np0`` is listed in ``--np0`` and whose ``np1`` in ``--np1`` (``--np0 128 64``
keeps one ``(128, n/128)`` and one ``(64, n/64)`` grid at every rank count
``n``: a strong-scaling family).  Export ``MPITRAMPOLINE_LIB`` first
(``docs/cpu-collectives.md``): without it the collectives run over ``gloo``,
which is not what a production run should measure.

``--launch-prefix`` runs the launcher under another command.  The use
it is for: every rank imports some 800 Python modules from the shared
filesystem at start-up -- close to a thousand file opens and directory
listings per rank, more with the metadata lookups behind them -- which
on many full nodes is a burst a parallel filesystem's metadata server
serves slowly and at everyone's expense.  A tool that has one process
per node fetch the files and serve the node's ranks removes it -- e.g.
``--launch-prefix "spindle --slurm --python-prefix=..."`` with
``--srun-args=--overlap``, as the site documents it.  Under uv's
interpreter Spindle 0.13 also needs ``--reloc-aout=no
--reloc-exec=no``: a relocatable interpreter copied into Spindle's
cache looks for its standard library beside the copy ("No module named
'encodings'").

``--target gpu`` (e.g. 4 x NVIDIA H200 in one node)
    one process spanning every visible GPU (the launch the
    ``Distribution`` docstring recommends for a single node); sweeps the
    mesh (every factorization of ``--gpus``), optionally the kernel's
    tile (``--tiles``) and the precision (``--precisions``).

Arms and repeats
----------------
``--variant NAME=ARGS`` adds solver flags as a named arm (e.g.
``chunks2="--solver.rhs_transform_chunks 2"``); ``--exe NAME=COMMAND``
names a ``dnsjax`` executable per arm, so two checkouts of the code
can be compared in one sweep, or any command that takes the solver's
arguments: ``gpu_run.py`` runs a variant of the GPU kernel.
``--repeats R`` runs the whole row list R times, reversing the order on
every second pass, so drift over the allocation does not favour whichever
arm runs first.

What is reported
----------------
- ``s/t`` (wall seconds per unit of simulated time) and ``s/rhs``,
  both from the solver's own clock, which starts after the first,
  compiling, step;
- the efficiency against the fastest row at the smallest node count
  (``srun``, node-based: ``N0 T(N0) / (N T(N))``) or the smallest rank
  count (``mpirun``, rank-based), and with ``srun`` the cost in node
  hours per unit of simulated time (``CU/t``);
- the peak memory: the CPU ``Peak host memory`` line (per rank, and
  the fullest node with shared pages counted once) or the GPU
  ``Peak device memory`` line, and of a ``gpu_run.py --sample-memory``
  row the peak and the median while stepping; on CPU also what is still
  resident at the end (``Resident host memory``, the same two figures),
  which a start-up transient does not reach;
- the start-up phases from the solver's own timestamps: the first
  rank's ``Alive`` line (its interpreter up and the pre-JAX modules
  imported) to the distributed runtime (the JAX import, rank
  discovery), to the first step (initial condition, operators), and
  the first step itself (its compile); and ``boot``, the row's launch
  to the distributed runtime -- the launcher, every rank's interpreter
  and imports, the rank connection: everything an import cache such as
  Spindle can change;
- on several nodes, how many nodes the ``np0`` and the ``np1`` groups
  span (the solver's ``Device grid`` line);
- each row's deviation from a reference run (``dev``; "Agreement"
  below);
- each row's padding (CPU sweeps): ``--dry-run`` prints, for every
  layout, what the start-up diagnostics would report, without
  launching anything.

Rows that fail (an out-of-memory kill, a refused parameter, a timeout)
are reported with their status and the tail of their output, and the
sweep continues.  ``--workdir`` keeps each row's directory, and takes a
new one per sweep: the solver appends to the streams it finds.  Choose
a horizon of a few tens of steps at least, e.g. with
``--stop.max_wall_time`` so a row on more nodes takes more steps in the
same time.

Agreement
---------
Every row of a sweep runs one problem, so the layouts, the ``--exe``
checkouts and any ``--variant`` that changes no result
(``--solver.wall_normal_matvec dense``, say) agree to round-off.  Each
row's ``stats.dat`` is compared with a reference -- the file
``--stats-reference`` names, else the stream of the first row that ran
``ok`` -- over the times both carry: the row's ``dev`` is the largest
difference in any column, in units of the reference's largest
magnitude (one scale for all columns, since some columns hold only
round-off; ``_deviation``), a non-finite value counting as infinite.
Correct runs agree to ~1e-16, a gap that chaos widens only slowly; a
broken layout or a single-precision slip shows at 1e-8 or more.  With
``--stats-tolerance`` a row above it is reported as ``deviates``, and
one that shares no time with the reference past the first (the
initial state, which every run of the problem shares) as
``unchecked``, so a broken layout or arm fails the sweep instead of
merely timing well.  The row that becomes the reference is compared
with nothing: its ``dev`` reads ``ref`` (empty in the CSV, whose
``stats_reference`` column names each row's reference), and with
``--stats-tolerance`` it is ``unchecked`` unless another row agreed
with it.  A sweep of one row and no ``--stats-reference`` therefore
checks nothing, and says so, where a ``dev`` of 0 would read as a
pass.
The check needs the stream (``--outs.it_stats``, unset by default),
and two more conditions make it sharp: ``--outs.stats_precision 17``,
or the nine printed digits dominate the round-off; and a
deterministic start -- a snapshot, or a random field with a fixed
``--init.random_seed`` (an unset seed is drawn anew by every run).
At a fixed ``dt`` from one snapshot every row stamps the same times,
so a reference kept from an earlier sweep carries the check across
jobs, node counts and machines.

Usage (from the repository root)::

    # what would run, with each layout's padding
    .venv/bin/python lab/scripts/performance/node_benchmark.py \
        --target cpu --dry-run \
        --solver-args "--phys.system pipe --phys.re 2300 --geo.lz 20 \
            --res.nz 256 --res.nr 48 --res.ntheta 96 \
            --stop.max_sim_time 0.5 --outs.snapshot_save_initial False \
            --outs.snapshot_save_final False"
    # one node under Open MPI
    .venv/bin/python lab/scripts/performance/node_benchmark.py --target cpu \
        --ranks 16 32 64 128 --solver-args "..."
    # inside a Slurm allocation: 1-4 nodes, two grids per count
    .venv/bin/python lab/scripts/performance/node_benchmark.py --target cpu \
        --launcher srun --nodes 1 2 4 --tasks-per-node 128 \
        --np1 128 64 --repeats 2 --workdir "$PWD/bench" \
        --csv bench.csv --toml parameters.toml --solver-args "..."
    # rows that must reproduce an earlier run to round-off
    .venv/bin/python lab/scripts/performance/node_benchmark.py --target cpu \
        --ranks 4 --stats-reference ref/stats.dat \
        --stats-tolerance 1e-10 \
        --solver-args "... --outs.stats_precision 17"
    # the GPU node
    .venv/bin/python lab/scripts/performance/node_benchmark.py \
        --target gpu --gpus 4 \
        --tiles 2,32 1,32 2,64 --precisions double single \
        --solver-args "..."
    # harness self-check on any machine (2 CPU ranks, tiny problem;
    # its three layouts must agree)
    .venv/bin/python lab/scripts/performance/node_benchmark.py --cpu-smoke
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_budget import padded_sizes  # noqa: E402
from solver_benchmark import (  # noqa: E402
    CIT_PATTERN,
    SPRHS_PATTERN,
    SPT_PATTERN,
    _echo_tail,
    _to_text,
)

REPO = Path(__file__).resolve().parents[3]
DNSJAX = REPO / ".venv" / "bin" / "dnsjax"

#: The solver's closing peak-memory lines.
PEAK_PATTERN = re.compile(r"Peak device memory: ([\d.]+) GiB")
#: The line ``gpu_run.py --sample-memory`` adds.
STEPPING_PATTERN = re.compile(
    r"Stepping device memory: peak ([\d.]+) GiB, typical ([\d.]+) GiB"
)
HOST_PATTERN = re.compile(
    r"Peak host memory: ([\d.]+) GiB per rank .*?, ([\d.]+) GiB per node"
)
RESIDENT_PATTERN = re.compile(
    r"Resident host memory at the end: ([\d.]+) GiB per rank .*?, "
    r"([\d.]+) GiB per node"
)
#: Start-up timestamps (``Alive at`` is per rank, on stderr).
_STAMP = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)"
ALIVE_PATTERN = re.compile(rf"Alive at {_STAMP}")
INIT_PATTERN = re.compile(rf"Distribution initialized at {_STAMP}")
START_PATTERN = re.compile(rf"Started timestepping at {_STAMP}")
FIRST_PATTERN = re.compile(rf"First iteration over at {_STAMP}")
COLLECTIVES_PATTERN = re.compile(r"CPU cross-process collectives: (\S+)")
OOM_PATTERN = re.compile(r"oom[-_ ]kill|oom killed|out of memory", re.I)
#: The multi-node layout line (``sharding.node_spans``).
GRID_PATTERN = re.compile(
    r"Device grid on (\d+) nodes: each np0 group spans up to (\d+), "
    r"each np1 group up to (\d+)"
)

#: The stream every row is checked against the reference (``dev``).
STATS = "stats.dat"

#: Open MPI's rank-per-core binding.
OMPI_BINDING = ["--map-by", "core", "--bind-to", "core"]
#: The ``srun`` flags every row carries.
SRUN_FIXED = ["--hint=nomultithread", "--kill-on-bad-exit=1"]

#: The ``--cpu-smoke`` problem: small enough for a laptop, and seeded
#: and printed in full so that its layouts must agree.
SMOKE_ARGS = (
    "--phys.system plane-couette --phys.re 330 --geo.lx 5 --geo.lz 5 "
    "--res.nx 16 --res.ny 17 --res.nz 16 --stop.max_sim_time 0.1 "
    "--init.random_seed 1 --outs.it_stats 2 --outs.stats_precision 17 "
    "--outs.snapshot_save_initial False --outs.snapshot_save_final False"
)
#: The ``--cpu-smoke`` agreement tolerance: far above round-off, far
#: below any error a broken layout makes.
SMOKE_TOLERANCE = 1e-10


@dataclass
class Row:
    """One launch of the solver and, after it ran, what it reported."""

    label: str
    cmd: list[str]
    nodes: int = 1
    ranks: int = 1
    tpn: int | None = None
    cpt: int | None = None
    dist: str = ""
    np0: int = 1
    np1: int = 1
    variant: str = ""
    exe: str = ""
    repeat: int = 0
    result: dict = field(default_factory=dict)


def _factorizations(n: int) -> list[tuple[int, int]]:
    """Every ``(np0, np1)`` with ``np0 * np1 == n``."""
    return [(a, n // a) for a in range(1, n + 1) if n % a == 0]


def _named(items: list[str], default: tuple[str, str]) -> list[tuple]:
    """``NAME=VALUE`` strings as pairs; *default* when none are given."""
    if not items:
        return [default]
    out = []
    for item in items:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected NAME=VALUE, got {item!r}")
        out.append((name, value))
    return out


def _layouts(
    n: int, np0_filter: list[str], np1_filter: list[str]
) -> list[tuple[int, int]]:
    """The factorizations of *n* the ``--np0`` and ``--np1`` filters keep."""
    pairs = _factorizations(n)
    for axis, kept in ((0, np0_filter), (1, np1_filter)):
        if kept and kept != ["all"]:
            keep = {int(v) for v in kept}
            pairs = [p for p in pairs if p[axis] in keep]
    return pairs


def _cpu_rows(a: argparse.Namespace) -> list[Row]:
    """The CPU sweep, ``mpirun`` or ``srun``, before repeats."""
    solver = shlex.split(a.solver_args)
    variants = _named(a.variant, ("base", ""))
    exes = _named(a.exe, ("dnsjax", str(DNSJAX)))
    prefix = shlex.split(a.launch_prefix) if a.launch_prefix else []
    rows = []
    if a.launcher == "mpirun":
        binding = OMPI_BINDING
        if a.mpirun_args is not None:
            binding = shlex.split(a.mpirun_args)
        for n in a.ranks:
            for (np0, np1), (vn, va), (en, ep) in itertools.product(
                _layouts(n, a.np0, a.np1), variants, exes
            ):
                cmd = [
                    *prefix,
                    "mpirun",
                    *(["--oversubscribe"] if a.oversubscribe else []),
                    "-np",
                    str(n),
                    *binding,
                    *shlex.split(ep),
                    *_dist_args(np0, np1),
                    *solver,
                    *shlex.split(va),
                ]
                label = f"{n:4d} ranks  ({np0:3d}, {np1:3d})"
                rows.append(
                    Row(
                        _arm_label(label, vn, en, variants, exes),
                        cmd,
                        ranks=n,
                        np0=np0,
                        np1=np1,
                        variant=vn,
                        exe=en,
                    )
                )
        return rows
    extra = shlex.split(a.srun_args) if a.srun_args else []
    for nodes, tpn, dist in itertools.product(
        a.nodes, a.tasks_per_node, a.distribution
    ):
        cpts = a.cpus_per_task or [max(a.cores_per_node // tpn, 1)]
        for cpt in cpts:
            n = nodes * tpn
            for (np0, np1), (vn, va), (en, ep) in itertools.product(
                _layouts(n, a.np0, a.np1), variants, exes
            ):
                cmd = [
                    *prefix,
                    "srun",
                    f"--nodes={nodes}",
                    f"--ntasks={n}",
                    f"--ntasks-per-node={tpn}",
                    f"--cpus-per-task={cpt}",
                    f"--distribution={dist}",
                    *SRUN_FIXED,
                    *extra,
                    *shlex.split(ep),
                    *_dist_args(np0, np1),
                    *solver,
                    *shlex.split(va),
                ]
                label = (
                    f"{nodes:3d}n {tpn:3d}t c{cpt} {_short(dist)} "
                    f"({np0:3d},{np1:3d})"
                )
                rows.append(
                    Row(
                        _arm_label(label, vn, en, variants, exes),
                        cmd,
                        nodes=nodes,
                        ranks=n,
                        tpn=tpn,
                        cpt=cpt,
                        dist=dist,
                        np0=np0,
                        np1=np1,
                        variant=vn,
                        exe=en,
                    )
                )
    return rows


def _dist_args(np0: int, np1: int) -> list[str]:
    return [
        "--dist.platform",
        "cpu",
        "--dist.np0",
        str(np0),
        "--dist.np1",
        str(np1),
    ]


def _short(dist: str) -> str:
    """``block:cyclic`` -> ``bc``, for the row label."""
    return "".join(part[:1] for part in dist.split(":"))


def _arm_label(label: str, vn: str, en: str, variants, exes) -> str:
    if len(variants) > 1:
        label += f" {vn}"
    if len(exes) > 1:
        label += f" [{en}]"
    return label


def _tile_flags(solver: list[str], tile: tuple[int, int]) -> list[str]:
    """*tile* in the names that the flow *solver* selects gives it."""
    from dnsjax.flows.registry import spec_for
    from dnsjax.parameters import params

    at, system = "--phys.system", params.phys.system
    spec = spec_for(solver[solver.index(at) + 1] if at in solver else system)
    flags = []
    for name, size in zip(("tile_kz", "tile_kx"), tile, strict=True):
        flags += [f"--solver.{spec.alias('solver', name)}", str(size)]
    return flags


def _gpu_rows(a: argparse.Namespace) -> list[Row]:
    """The GPU sweep, with the same arms and launch prefix as the CPU's."""
    solver = shlex.split(a.solver_args)
    variants = _named(a.variant, ("base", ""))
    exes = _named(a.exe, ("dnsjax", str(DNSJAX)))
    prefix = shlex.split(a.launch_prefix) if a.launch_prefix else []
    tiles = [tuple(int(x) for x in t.split(",")) for t in a.tiles] or [None]
    rows = []
    for (np0, np1), tile, prec, (vn, va), (en, ep) in itertools.product(
        _layouts(a.gpus, a.np0, a.np1),
        tiles,
        a.precisions,
        variants,
        exes,
    ):
        extra = []
        if tile is not None:
            extra += _tile_flags(solver, tile)
        extra += ["--res.double_precision", str(prec == "double")]
        cmd = [
            *prefix,
            *shlex.split(ep),
            "--dist.platform",
            a.platform,
            "--dist.np0",
            str(np0),
            "--dist.np1",
            str(np1),
            *extra,
            *solver,
            *shlex.split(va),
        ]
        tag = f" tile {tile[0]}x{tile[1]}" if tile else ""
        rows.append(
            Row(
                _arm_label(
                    f"({np0}, {np1}){tag} {prec}", vn, en, variants, exes
                ),
                cmd,
                ranks=1,
                np0=np0,
                np1=np1,
                variant=vn,
                exe=en,
            )
        )
    return rows


def _padding(a: argparse.Namespace, rows: list[Row]) -> dict:
    """What each layout pads, from the resolved parameters (JAX-free).

    :func:`memory_budget.padded_sizes` against a lone device's.  Returns
    ``{(variant, np0, np1): text}``: an arm may change the grid.  An
    arm whose flags this checkout refuses has none, and its rows still
    run: they report the refusal, or belong to an ``--exe`` that knows
    the flag.
    """
    named = dict(_named(a.variant, ("base", "")))
    out = {}
    for variant in dict.fromkeys(row.variant for row in rows):
        layouts = {(r.np0, r.np1) for r in rows if r.variant == variant}
        argv = shlex.split(f"{a.solver_args} {named[variant]}")
        for layout, text in _layout_padding(a, argv, layouts).items():
            out[(variant, *layout)] = text
    return out


def _layout_padding(
    a: argparse.Namespace, argv: list[str], layouts: set
) -> dict:
    """:func:`_padding` of one arm, whose solver flags are *argv*."""
    from dnsjax.bootstrap import resolve_parameters
    from dnsjax.parameters import params

    try:
        resolve_parameters(argv, toml_path=Path(a.toml) if a.toml else False)
    except (SystemExit, ValueError) as exc:
        why = "" if isinstance(exc, SystemExit) else f": {exc}"
        text = f"unknown, this checkout refuses the arm's flags{why}"
        return dict.fromkeys(layouts, text)
    y1, z1, kz1, kx1 = padded_sizes(params, 1, 1)
    out = {}
    for key in layouts:
        y, z, kz, kx = padded_sizes(params, *key)
        out[key] = (
            f"y {y1}->{y}, z_pad {z1}->{z}, kz {kz1}->{kz}, "
            f"kx {kx1}->{kx}: physical x{y * z / (y1 * z1):.3f}, "
            f"spectral x{kz * kx / (kz1 * kx1):.3f}"
        )
    return out


def _stamp(pattern: re.Pattern, text: str, first: bool = True):
    hits = pattern.findall(text)
    if not hits:
        return None
    stamps = sorted(datetime.fromisoformat(h) for h in hits)
    return stamps[0] if first else stamps[-1]


def _parse(out: str, err: str, status: int) -> dict:
    """The run's closing summary and start-up phases."""
    rec: dict = {}
    for key, pat in (
        ("s_per_t", SPT_PATTERN),
        ("s_per_rhs", SPRHS_PATTERN),
        ("c_per_it", CIT_PATTERN),
        ("peak_device_gib", PEAK_PATTERN),
    ):
        hits = pat.findall(out)
        if hits:
            rec[key] = float(hits[-1])
    stepping = STEPPING_PATTERN.findall(out)
    if stepping:
        rec["stepping_peak_gib"] = float(stepping[-1][0])
        rec["stepping_typical_gib"] = float(stepping[-1][1])
    host = HOST_PATTERN.findall(out)
    if host:
        rec["host_rank_gib"] = float(host[-1][0])
        rec["host_node_gib"] = float(host[-1][1])
    resident = RESIDENT_PATTERN.findall(out)
    if resident:
        rec["host_rank_end_gib"] = float(resident[-1][0])
        rec["host_node_end_gib"] = float(resident[-1][1])
    coll = COLLECTIVES_PATTERN.findall(out)
    if coll:
        rec["collectives"] = coll[-1]
    grid = GRID_PATTERN.findall(out)
    if grid:
        nodes, span0, span1 = grid[-1]
        rec["grid_spans"] = f"nodes={nodes} np0={span0} np1={span1}"
    alive = _stamp(ALIVE_PATTERN, err + out)
    init = _stamp(INIT_PATTERN, out)
    start = _stamp(START_PATTERN, out)
    first = _stamp(FIRST_PATTERN, out)
    if alive and init:
        rec["t_init_s"] = (init - alive).total_seconds()
    if init and start:
        rec["t_setup_s"] = (start - init).total_seconds()
    if start and first:
        rec["t_first_step_s"] = (first - start).total_seconds()
    if status == -1:
        rec["status"] = "timeout"
    elif status != 0:
        oom = OOM_PATTERN.search(err + out) is not None
        rec["status"] = "OOM" if oom else f"exit {status}"
    elif "s_per_t" not in rec:
        rec["status"] = "no summary"
    else:
        rec["status"] = "ok"
    return rec


def _run(row: Row, a: argparse.Namespace, index: int) -> dict:
    """Run one row in its own directory; return its parsed record."""
    if a.workdir:
        wd = Path(a.workdir) / f"row{index:03d}"
        wd.mkdir(parents=True, exist_ok=True)
        ctx = nullcontext(str(wd))
    else:
        ctx = tempfile.TemporaryDirectory(prefix="dnsjax_node_")
    with ctx as wd:
        if a.toml:
            shutil.copy(a.toml, Path(wd) / "parameters.toml")
        t0 = time.time()
        try:
            # errors="replace": thousands of ranks share one pipe, and a
            # byte that is not UTF-8 there would make the strict decode
            # raise and lose the whole row's output.
            proc = subprocess.run(
                row.cmd,
                cwd=wd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=a.timeout,
            )
            out, err, status = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            out, err, status = _to_text(exc.stdout), _to_text(exc.stderr), -1
        t1 = time.time()
        stats = _read_stats(Path(wd) / STATS)
        if a.workdir:
            (Path(wd) / "out.log").write_text(out)
            (Path(wd) / "err.log").write_text(err)
    rec = _parse(out, err, status)
    rec.update(start_unix=round(t0, 1), end_unix=round(t1, 1), rowdir=wd)
    # The solver stamps local time, as time.time() reads it here.
    init = _stamp(INIT_PATTERN, out)
    if init:
        rec["t_boot_s"] = round(init.timestamp() - t0, 1)
    if stats is not None:
        rec["_stats"] = stats
    if rec["status"] != "ok":
        _echo_tail(" ".join(row.cmd[-8:]), out, err)
    return rec


def _read_stats(path: Path) -> dict | None:
    """A run's ``stats.dat`` as ``{column: values}``.

    ``None`` when the file is absent or unreadable (a run that died
    before its first flush).
    """
    if not path.is_file():
        return None
    import warnings

    from dnsjax.analysis import read_dat

    try:
        with warnings.catch_warnings():
            # A header-only stream: numpy warns, read_dat returns empties.
            warnings.simplefilter("ignore", UserWarning)
            return read_dat(path)
    except (OSError, ValueError):
        return None


def _deviation(stats: dict, ref: dict) -> tuple[float, int, str]:
    """``(dev, rows, column)``: how far *stats* strays from *ref*.

    Over the rows whose ``t`` both carry -- exact matches, since runs
    that agree step for step stamp identical times -- the largest
    difference in any column, in units of the reference's largest
    magnitude over all its columns, and the column it is in.  One scale
    serves every column because a column can hold nothing but
    round-off: one zero by construction (the bulk-velocity perturbation
    under constant-bulk driving) or one small and computed from large
    terms (the driving that holds the bulk) differs between two correct
    runs by O(1) of itself, measured, where on the common scale the
    same runs agree to ~1e-16.  Non-finite values are infinitely far;
    ``rows`` is 0 when no time is common, and a stream with no column
    in common is infinitely far.
    """
    import numpy as np

    _, ia, ib = np.intersect1d(stats["t"], ref["t"], return_indices=True)
    if ia.size == 0:
        return 0.0, 0, ""
    rows = int(ia.size)
    cols = [c for c in ref if c != "t" and c in stats]
    if not cols:
        return math.inf, rows, "no common column"
    worst, name = -1.0, ""
    for col in cols:
        diff = float(np.max(np.abs(stats[col][ia] - ref[col][ib])))
        diff = diff if math.isfinite(diff) else math.inf
        if diff > worst:
            worst, name = diff, col
    scale = max(float(np.max(np.abs(ref[col][ib]))) for col in cols)
    if not math.isfinite(scale):
        return math.inf, rows, name
    if scale == 0:
        return (0.0 if worst == 0 else math.inf), rows, name
    return worst / scale, rows, name


def _check_row(
    res: dict, ref: tuple[dict, str] | None, tol: float | None, label: str
) -> tuple[dict, str] | None:
    """Record a finished row's deviation from *ref*; return the reference.

    *ref* is ``(stream, name)``.  With no reference yet, the first
    ``ok`` row's stream becomes it, named by the row's *label*; that row
    is marked ``stats_reference = "self"`` and not compared, since a
    stream agrees with itself whatever it holds (whether anything else
    agreed with it is settled after the sweep, :func:`_check_reference`).
    With a tolerance, an ``ok`` row above it becomes ``deviates``, and
    one that cannot be compared -- no stream, or no common time past the
    first, the initial state every run of the problem shares --
    ``unchecked``.
    """
    stats = res.pop("_stats", None)
    if stats is not None:
        if ref is None and res["status"] == "ok":
            res["stats_reference"] = "self"
            return stats, label
        if ref is not None:
            dev, rows, col = _deviation(stats, ref[0])
            res.update(
                stats_dev=dev,
                stats_rows=rows,
                stats_column=col,
                stats_reference=ref[1],
            )
    if tol is not None and res["status"] == "ok":
        if res.get("stats_rows", 0) < 2:
            res["status"] = "unchecked"
        elif not res["stats_dev"] <= tol:
            res["status"] = "deviates"
    return ref


def _check_reference(rows: list[Row], tol: float | None) -> bool:
    """Settle the self-referenced row once the sweep has run.

    A row that served as the reference was never compared; with a
    tolerance it stays ``ok`` only if another row shares more than the
    initial state with it and agreed (``ok``).  Otherwise it becomes
    ``unchecked``.  Returns whether any row was compared with an
    independent run, whatever came of it.
    """
    compared = [
        r.result
        for r in rows
        if r.result.get("stats_reference") not in (None, "self")
        and r.result.get("stats_rows", 0) >= 2
    ]
    if tol is not None and not any(r["status"] == "ok" for r in compared):
        for r in rows:
            if (
                r.result.get("stats_reference") == "self"
                and r.result.get("status") == "ok"
            ):
                r.result["status"] = "unchecked"
    return bool(compared)


def _dev_text(res: dict) -> str:
    """A row's deviation for the table: ``ref``, or ``-`` if not compared."""
    if res.get("stats_reference") == "self":
        return "ref"
    if "stats_dev" not in res:
        return "-"
    if not res.get("stats_rows"):
        return "no t"
    return f"{res['stats_dev']:.1e}"


def _nodelist() -> list[str]:
    """The allocation's hosts in Slurm order (empty outside Slurm)."""
    nodes = os.environ.get("SLURM_JOB_NODELIST")
    if not nodes or shutil.which("scontrol") is None:
        return []
    proc = subprocess.run(
        ["scontrol", "show", "hostnames", nodes],
        capture_output=True,
        text=True,
    )
    return proc.stdout.split() if proc.returncode == 0 else []


def _summarize(rows: list[Row], a: argparse.Namespace) -> None:
    """Print the table; efficiencies against the best smallest row."""
    srun = a.target == "cpu" and a.launcher == "srun"
    size = (lambda r: r.nodes) if srun else (lambda r: r.ranks)
    ok = [r for r in rows if r.result.get("status") == "ok"]
    ref = None
    if ok:
        n_ref = min(size(r) for r in ok)
        ref = n_ref * min(r.result["s_per_t"] for r in ok if size(r) == n_ref)
    head = f"\n{'layout':<44} {'s/t':>10} {'eff':>5}"
    if srun:
        head += f" {'CU/t':>8}"
    head += f" {'mem GiB':>13} {'boot s':>7} {'start s':>8} {'dev':>8}"
    head += "  status"
    print(head)
    for r in rows:
        res = r.result
        spt = res.get("s_per_t")
        eff = f"{ref / (size(r) * spt):5.2f}" if spt and ref else "    -"
        line = f"{r.label:<44} "
        line += f"{spt:10.3e}" if spt else f"{'-':>10}"
        line += f" {eff}"
        if srun:
            line += f" {r.nodes * spt / 3600:8.2e}" if spt else f" {'-':>8}"
        if "host_rank_gib" in res:
            mem = f"{res['host_rank_gib']:.2f}/{res['host_node_gib']:.1f}"
        elif "peak_device_gib" in res:
            mem = f"{res['peak_device_gib']:.2f}"
        else:
            mem = "-"
        start = sum(
            res.get(k, 0.0)
            for k in ("t_init_s", "t_setup_s", "t_first_step_s")
        )
        boot = res.get("t_boot_s")
        line += f" {mem:>13} " + (f"{boot:7.1f}" if boot else f"{'-':>7}")
        line += f" {start:8.1f} {_dev_text(res):>8}"
        print(f"{line}  {res.get('status', '-')}")
    if srun:
        print(
            "\neff: N0 T(N0) / (N T(N)) against the fastest row at the "
            "smallest node count;\nCU/t: node hours per unit of simulated "
            "time; mem: peak GiB per rank / per node;\nboot: the row's "
            "launch to the distributed runtime; start: the first rank's\n"
            "Alive line to the end of the first (compiling) step."
        )
    if any("stats_reference" in r.result for r in rows):
        print(
            "dev: largest difference of the row's stats.dat from the "
            "reference over their\ncommon times, in units of the "
            "reference's largest magnitude (ref: the row\nthat is the "
            "reference, compared with nothing)."
        )


def _write_csv(rows: list[Row], path: str, hosts: list[str]) -> None:
    keys = [
        "label",
        "nodes",
        "ranks",
        "tasks_per_node",
        "cpus_per_task",
        "distribution",
        "np0",
        "np1",
        "variant",
        "exe",
        "repeat",
        "status",
        "s_per_t",
        "s_per_rhs",
        "c_per_it",
        "host_rank_gib",
        "host_node_gib",
        "host_rank_end_gib",
        "host_node_end_gib",
        "peak_device_gib",
        "stepping_peak_gib",
        "stepping_typical_gib",
        "t_init_s",
        "t_setup_s",
        "t_first_step_s",
        "t_boot_s",
        "collectives",
        "grid_spans",
        "stats_dev",
        "stats_rows",
        "stats_column",
        "stats_reference",
        "padding",
        "start_unix",
        "end_unix",
        "rowdir",
        "nodelist",
        "command",
    ]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "label": r.label.strip(),
                    "nodes": r.nodes,
                    "ranks": r.ranks,
                    "tasks_per_node": r.tpn,
                    "cpus_per_task": r.cpt,
                    "distribution": r.dist,
                    "np0": r.np0,
                    "np1": r.np1,
                    "variant": r.variant,
                    "exe": r.exe,
                    "repeat": r.repeat,
                    "nodelist": ",".join(hosts[: r.nodes]) if hosts else "",
                    "command": shlex.join(r.cmd),
                    **{k: r.result.get(k, "") for k in keys if k in r.result},
                }
            )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--target",
        choices=("cpu", "gpu"),
        default="cpu",
        help="CPU ranks, or one process over the node's GPUs (default: cpu)",
    )
    ap.add_argument("--solver-args", default="", help="the problem")
    ap.add_argument(
        "--toml", default=None, help="copied into each run as parameters.toml"
    )
    ap.add_argument(
        "--launcher",
        choices=("mpirun", "srun"),
        default="mpirun",
        help="what starts the CPU ranks (default: mpirun)",
    )
    ap.add_argument(
        "--ranks",
        type=int,
        nargs="+",
        default=[16, 32, 64, 128],
        help="mpirun: rank counts to sweep (default: 16 32 64 128)",
    )
    ap.add_argument(
        "--mpirun-args",
        default=None,
        help="in place of the rank-per-core binding "
        f"({' '.join(OMPI_BINDING)})",
    )
    ap.add_argument(
        "--oversubscribe",
        action="store_true",
        help="mpirun: allow more ranks than cores",
    )
    ap.add_argument(
        "--nodes",
        type=int,
        nargs="+",
        default=[1],
        help="srun: node counts to sweep (default: 1)",
    )
    ap.add_argument(
        "--tasks-per-node",
        type=int,
        nargs="+",
        default=[128],
        help="srun: ranks per node to sweep (default: 128)",
    )
    ap.add_argument(
        "--cores-per-node",
        type=int,
        default=128,
        help="srun: cores shared among a node's ranks (default: 128)",
    )
    ap.add_argument(
        "--cpus-per-task",
        type=int,
        nargs="+",
        default=None,
        help="srun: cores per rank (default: --cores-per-node divided evenly)",
    )
    ap.add_argument(
        "--distribution",
        nargs="+",
        default=["block:block"],
        help="srun: task placements to sweep (default: block:block)",
    )
    ap.add_argument("--srun-args", default=None, help="extra srun flags")
    ap.add_argument(
        "--launch-prefix",
        default=None,
        help="command the launcher runs under, e.g. 'spindle --slurm'",
    )
    ap.add_argument(
        "--np0", nargs="+", default=["all"], help="np0 values to keep"
    )
    ap.add_argument(
        "--np1", nargs="+", default=["all"], help="np1 values to keep"
    )
    ap.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME=ARGS",
        help="an arm with these solver flags added; repeatable",
    )
    ap.add_argument(
        "--exe",
        action="append",
        default=[],
        metavar="NAME=COMMAND",
        help="an arm that runs this dnsjax, or command; repeatable",
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="passes over the rows, every second one reversed (default: 1)",
    )
    ap.add_argument(
        "--workdir",
        default=None,
        help="keep run dirs here (one holding no earlier sweep's)",
    )
    ap.add_argument("--csv", default=None, help="write one row per run")
    ap.add_argument(
        "--stats-reference",
        default=None,
        help="stats.dat every row is checked against (default: the "
        "first row whose status is ok)",
    )
    ap.add_argument(
        "--stats-tolerance",
        type=float,
        default=None,
        help="largest deviation a row may show; above it the row "
        "'deviates' and the sweep fails",
    )
    ap.add_argument(
        "--platform",
        default="cuda",
        choices=["cuda", "rocm", "cpu"],
        help="GPU target: the solver's dist.platform (cpu: a rehearsal)",
    )
    ap.add_argument(
        "--gpus",
        type=int,
        default=4,
        help="gpu: devices in the mesh (default: 4)",
    )
    ap.add_argument(
        "--tiles",
        nargs="*",
        default=[],
        metavar="M0,M1",
        help="gpu: mode tiles to sweep (default: the solver's)",
    )
    ap.add_argument(
        "--precisions",
        nargs="+",
        choices=("double", "single"),
        default=["double"],
        help="gpu: precisions to sweep (default: double)",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="seconds a row may take (default: 3600)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print each row's command and padding, and run nothing",
    )
    ap.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="check the script itself: one and two ranks of a tiny problem",
    )
    a = ap.parse_args()

    if a.cpu_smoke:
        a.target, a.launcher, a.ranks, a.oversubscribe = (
            "cpu",
            "mpirun",
            [1, 2],
            True,
        )
        a.solver_args = a.solver_args or SMOKE_ARGS
        a.timeout = min(a.timeout, 600.0)
        if a.mpirun_args is None:
            a.mpirun_args = "--bind-to none"  # macOS cannot bind ranks
        if a.stats_tolerance is None:
            a.stats_tolerance = SMOKE_TOLERANCE
    if not a.solver_args and not a.toml:
        ap.error("--solver-args or --toml is required (the problem)")
    if a.workdir and any(Path(a.workdir).glob("row[0-9]*")):
        ap.error(
            f"--workdir {a.workdir} holds an earlier sweep's rows, whose "
            "streams the solver would append to: name a new directory"
        )
    ref = None
    if a.stats_reference:
        stream = _read_stats(Path(a.stats_reference))
        if stream is None:
            ap.error(f"--stats-reference: no stats in {a.stats_reference}")
        ref = (stream, a.stats_reference)
    launcher = a.launcher if a.target == "cpu" else None
    if launcher and not (a.dry_run or shutil.which(launcher)):
        ap.error(f"{launcher} not on PATH")
    if a.target == "cpu" and not os.environ.get("MPITRAMPOLINE_LIB"):
        print(
            "note: MPITRAMPOLINE_LIB is unset, so multi-rank runs use "
            "gloo collectives (docs/cpu-collectives.md)."
        )

    base = _cpu_rows(a) if a.target == "cpu" else _gpu_rows(a)
    if not base:
        ap.error("no layout has the --np0 and --np1 asked for")
    pads = _padding(a, base) if a.target == "cpu" else {}
    if a.dry_run:
        for row in base:
            print(f"{row.label}: {shlex.join(row.cmd)}")
            if (row.variant, row.np0, row.np1) in pads:
                text = pads[(row.variant, row.np0, row.np1)]
                print(f"    padding: {text}")
        return 0

    rows = []
    for rep in range(a.repeats):
        order = base if rep % 2 == 0 else base[::-1]
        for row in order:
            rows.append(Row(**{**row.__dict__, "repeat": rep, "result": {}}))
    hosts = _nodelist()
    for i, row in enumerate(rows):
        print(f"== [{i + 1}/{len(rows)}] {row.label}", flush=True)
        row.result = _run(row, a, i)
        if (row.variant, row.np0, row.np1) in pads:
            row.result["padding"] = pads[(row.variant, row.np0, row.np1)]
        res = row.result
        ref = _check_row(res, ref, a.stats_tolerance, row.label.strip())
        print(
            f"   {res['status']}"
            + (f", {res['s_per_t']:.3e} s/t" if "s_per_t" in res else "")
            + (
                f", {res['host_node_gib']:.0f} GiB per node"
                if "host_node_gib" in res
                else ""
            )
            + (f", dev {_dev_text(res)}" if "stats_reference" in res else ""),
            flush=True,
        )
    checked = _check_reference(rows, a.stats_tolerance)
    _summarize(rows, a)
    if not checked and any(
        r.result.get("stats_reference") == "self" for r in rows
    ):
        print(
            "\nnothing was checked against an independent run: the only "
            "stream is the\nreference row's own (give --stats-reference)."
        )
    if a.csv:
        _write_csv(rows, a.csv, hosts)
        print(f"\nwrote {a.csv}")
    return 0 if all(r.result.get("status") == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
