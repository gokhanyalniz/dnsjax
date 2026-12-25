#!/usr/bin/env python3
r"""Tables of GPU runs for the docs, from a CSV with a row per run.

The columns are :data:`COLUMNS`: the card, the nodes and the device mesh, the
problem, the kernel variant (``arm``, named as in ``kernel_ab.py``;
``portable`` is the pure-JAX sweep, ``fft`` a flow without a banded solve,
``release`` an earlier version of the solver), what the run was
launched for (``time``, or ``memory``, whose clock shared the machine with a
sampling thread and is not used) and what it reported.  A grid is given by
its physical points without the padding.

Printed as Markdown, per card:

- **time**: milliseconds per step, the mean of every timed run of a point
  with its range, and the seconds per right-hand side.  A point whose runs
  spread by more than :data:`SPREAD` of their mean is marked, and each run
  listed below the table;
- **memory**: the allocator's peak over the run, and the peak and the
  median while stepping.  An arm that no run sampled has its peak from its
  timed runs, the largest, and no figures while stepping;
- **scaling**, for a problem run on several GPUs: the speed-up against the
  same arm on one, and the parallel efficiency.  A mesh over two nodes is a
  point of its own beside the same mesh inside one.

``--reference ARM`` adds each point's time as a multiple of that arm's.  A
problem that did not fit a card reads "too big".

Usage::

    .venv/bin/python lab/scripts/performance/gpu_tables.py records.csv \
        [more.csv ...] [--arms triton portable] [--reference triton]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

COLUMNS = (
    "card", "nodes", "gpus", "np0", "np1", "system", "n_streamwise", "n_wall",
    "n_spanwise", "precision", "scheme", "arm", "jax", "repeat", "purpose",
    "status", "s_per_rhs", "s_per_step", "peak_gib", "stepping_peak_gib",
    "stepping_typical_gib",
)  # fmt: skip

#: The spread of a point's runs, over their mean, from which it is marked.
SPREAD = 0.05

_PROBLEM = ("system", "n_streamwise", "n_wall", "n_spanwise")
_HOW = ("precision", "scheme")


def read(paths: list[Path]) -> list[dict]:
    """Every run of the files; a missing column is an error."""
    rows = []
    for path in paths:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            missing = set(COLUMNS) - set(reader.fieldnames or ())
            if missing:
                raise SystemExit(f"{path}: no column {sorted(missing)}")
            rows += reader
    return rows


def points(rows: list[dict], purpose: str) -> dict[tuple, list[dict]]:
    """The runs launched for *purpose*, by card, problem, mesh and arm.

    The mesh is ``(nodes, np0, np1)``.
    """
    grouped = defaultdict(list)
    for r in rows:
        if r["purpose"] == purpose and r["status"] in ("ok", "too big"):
            problem = tuple(r[k] for k in _PROBLEM + _HOW)
            mesh = (int(r["nodes"]), int(r["np0"]), int(r["np1"]))
            grouped[r["card"], problem, mesh, r["arm"]].append(r)
    return grouped


def _order(key: tuple) -> tuple:
    """Cards and arms by name, problems by size, meshes by nodes and GPUs."""
    card, problem, mesh, arm = key
    system, *grid, precision, scheme = problem
    size = tuple(map(int, grid))
    how = (precision != "double", scheme != "iterative-cn")
    nodes, np0, np1 = mesh
    return (card, how, system, size, nodes, np0 * np1, mesh, arm)


def _named(problem: tuple) -> str:
    system, nx, ny, nz, precision, scheme = problem
    return f"{system} | {nx} x {ny} x {nz} | {precision}, {scheme}"


#: The mesh of a run on one GPU.
ONE = (1, 1, 1)


def _table(head: str, lines: list[str]) -> list[str]:
    return [head, "|---" * (head.count("|") - 1) + "|", *lines, ""]


def time_tables(rows: list[dict], reference: str | None) -> list[str]:
    """One table per card, one-GPU runs, and the marked points' runs."""
    timed = {k: v for k, v in points(rows, "time").items() if k[2] == ONE}
    out = []
    for card in sorted({k[0] for k in timed}):
        head = "| flow | grid | | arm | ms per step | range | s per RHS |"
        head += f" / {reference} |" if reference else ""
        lines, marked = [], []
        for key in sorted((k for k in timed if k[0] == card), key=_order):
            _, problem, mesh, arm = key
            line = f"| {_named(problem)} | {arm} |"
            runs = [r for r in timed[key] if r["status"] == "ok"]
            if not runs:
                lines.append(f"{line} too big |" + " |" * line_ends(head))
                continue
            ms = [1e3 * float(r["s_per_step"]) for r in runs]
            mean = fmean(ms)
            wide = len(ms) > 1 and max(ms) - min(ms) > SPREAD * mean
            if wide:
                said = ", ".join(f"{v:.4g}" for v in ms)
                marked.append(f"\\* {_named(problem)}, {arm}: {said} ms")
            line += f" {mean:.4g}{'\\*' if wide else ''} "
            line += f"| {min(ms):.4g}–{max(ms):.4g} ({len(ms)}) "
            line += f"| {fmean(float(r['s_per_rhs']) for r in runs):.3e} |"
            if reference:
                base = [
                    float(r["s_per_step"])
                    for r in timed.get((card, problem, mesh, reference), ())
                    if r["status"] == "ok"
                ]
                ratio = f"{mean / 1e3 / fmean(base):.3f}" if base else "-"
                line += f" {ratio} |"
            lines.append(line)
        out += [f"Time, {card}:", "", *_table(head, lines), *marked, ""]
    return out


def line_ends(head: str) -> int:
    """The cells of *head* right of the time."""
    return head.count("|") - 6


def memory_tables(rows: list[dict]) -> list[str]:
    """One table per card and mesh, from the runs that sampled their memory.

    An arm without such a run takes its largest peak from its timed ones.
    """
    held = points(rows, "memory")
    for key, runs in points(rows, "time").items():
        if key not in held:
            peak = max(runs, key=lambda r: float(r["peak_gib"] or 0))
            held[key] = [
                peak | {"stepping_peak_gib": "", "stepping_typical_gib": ""}
            ]
    out = []
    for card, mesh in sorted({(k[0], k[2]) for k in held}):
        lines = []
        for key in sorted(held, key=_order):
            if (key[0], key[2]) != (card, mesh):
                continue
            for r in held[key]:
                figures = [
                    r[k] or "-"
                    for k in (
                        "peak_gib",
                        "stepping_peak_gib",
                        "stepping_typical_gib",
                    )
                ]
                if r["status"] != "ok":
                    figures = ["too big", "", ""]
                cells = " | ".join(figures)
                lines.append(f"| {_named(key[1])} | {key[3]} | {cells} |")
        head = "| flow | grid | | arm | peak, GiB | peak stepping | typical |"
        where = card if mesh == ONE else f"{card}, {_mesh(mesh)}, per GPU"
        out += [f"Memory, {where}:", "", *_table(head, lines)]
    return out


def _mesh(mesh: tuple[int, int, int]) -> str:
    """A mesh as ``np0 x np1``, and the nodes it spans if several."""
    nodes, np0, np1 = mesh
    over = f" on {nodes} nodes" if nodes > 1 else ""
    return f"{np0} x {np1}{over}"


def scaling_tables(rows: list[dict]) -> list[str]:
    """Speed-up and efficiency of every mesh against one GPU."""
    timed = {
        key: fmean(float(r["s_per_step"]) for r in runs if r["s_per_step"])
        for key, runs in points(rows, "time").items()
        if any(r["status"] == "ok" for r in runs)
    }
    lines = []
    for key in sorted(timed, key=_order):
        card, problem, mesh, arm = key
        family = [
            k for k in timed if (k[0], k[1], k[3]) == (card, problem, arm)
        ]
        one = timed.get((card, problem, ONE, arm))
        if len(family) < 2 or one is None:
            continue
        gpus, up = mesh[1] * mesh[2], one / timed[key]
        lines.append(
            f"| {card} | {_named(problem)} | {arm} | {gpus} "
            f"| {_mesh(mesh)} | {1e3 * timed[key]:.4g} "
            f"| {up:.2f} | {up / gpus:.2f} |"
        )
    head = (
        "| card | flow | grid | | arm | GPUs | np0 x np1 | ms per step "
        "| speed-up | efficiency |"
    )
    return ["Scaling:", "", *_table(head, lines)] if lines else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--arms", nargs="+", help="the arms to show")
    ap.add_argument("--reference", help="the arm the times are divided by")
    a = ap.parse_args()
    rows = read(a.csv)
    if a.arms:
        rows = [r for r in rows if r["arm"] in a.arms]
    for lines in (
        time_tables(rows, a.reference),
        memory_tables(rows),
        scaling_tables(rows),
    ):
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
