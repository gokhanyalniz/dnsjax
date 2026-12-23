#!/usr/bin/env python3
r"""Plant defects one at a time and see whether a test notices.

Usage::

    mutate.py SPEC.toml [--commit REV] [--jobs N] [--only REGEX]
              [--work DIR] [--timeout SECONDS]

*SPEC* lists the defects, each a replacement of text in one file and the
command that should catch it::

    [[mutant]]
    name = "helmholtz sign"
    file = "src/dnsjax/fd.py"
    old = "return a - b"          # must occur exactly once
    new = "return a + b"
    test = "python tests/test_cartesian.py"
    expect = "killed"             # the default; or "survived"

Every defect is planted in a throwaway worktree of *REV* (default
``HEAD``), never in the tree this runs from; the file is restored after
each.  ``--jobs`` worktrees (default 2) work side by side, each with its
own ``.venv`` (``uv sync``), which ``test`` finds first on ``PATH``; it
runs from the worktree's root, without a shell.

Each distinct ``test`` runs first on the unchanged tree: one that fails
there cannot judge a defect.  A verdict is then

- ``killed``: the test failed (``killed (timeout)``: it ran out of time);
- ``survived``: it passed, so it does not see this defect;
- ``n/a``: *old* does not occur exactly once, the defect does not parse,
  or the test fails on the unchanged tree.

A survivor is a question, not yet a gap: the change may be equivalent,
or another test may own it.  Nor is every ``killed`` a detection: read
the log, since a defect that only crashes on import is caught by
anything.  Logs: ``WORK/mutate/NAME.log`` (*WORK* defaults to
``~/.cache/dnsjax-refactor``).  Exit status: 0 when every verdict is the
expected one, 1 otherwise, 2 when a worktree could not be made.
"""

from __future__ import annotations

import argparse
import ast
import os
import queue
import re
import shlex
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def run_test(tree: Path, command: str, log: Path, timeout: float) -> str:
    """``passed``, ``failed`` or ``timeout`` of *command* in *tree*."""
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["PATH"] = f"{tree}/.venv/bin:{env['PATH']}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with open(log, "w") as out:
        try:
            code = subprocess.run(
                shlex.split(command),
                cwd=tree,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            return "timeout"
        except OSError as e:
            print(e, file=out)
            return "failed"
    return "failed" if code else "passed"


def plant(tree: Path, mutant: dict, log: Path, timeout: float) -> str:
    """The verdict on one defect; the file is as before afterwards."""
    path = tree / mutant["file"]
    if not path.is_file():
        return "n/a (no such file)"
    source = path.read_text()
    if (n := source.count(mutant["old"])) != 1:
        return f"n/a (old text occurs {n} times)"
    changed = source.replace(mutant["old"], mutant["new"])
    if path.suffix == ".py":
        try:
            ast.parse(changed)
        except SyntaxError as e:
            return f"n/a (does not parse: {e.msg})"
    try:
        path.write_text(changed)
        verdict = run_test(tree, mutant["test"], log, timeout)
    finally:
        path.write_text(source)
    return {
        "passed": "survived",
        "failed": "killed",
        "timeout": "killed (timeout)",
    }[verdict]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("spec", type=Path)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", type=re.compile, default=re.compile(""))
    ap.add_argument("--work", type=Path, default="~/.cache/dnsjax-refactor")
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args()
    mutants = tomllib.loads(a.spec.read_text())["mutant"]
    mutants = [m for m in mutants if a.only.search(m["name"])]
    if len({m["name"] for m in mutants}) != len(mutants) or not mutants:
        ap.error("the mutants need distinct names, and at least one")
    logs = a.work.expanduser().resolve() / "mutate"
    logs.mkdir(parents=True, exist_ok=True)
    trees = [
        logs / f"wt-{os.getpid()}-{i}"
        for i in range(min(a.jobs, len(mutants)))
    ]
    git = ["git", "-C", REPO, "worktree"]

    def log(name: str) -> Path:
        return logs / (re.sub(r"[^\w.-]+", "-", name) + ".log")

    unexpected = 0
    try:
        for tree in trees:
            for cmd, cwd in (
                ([*git, "add", "--detach", tree, a.commit], None),
                (["uv", "sync", "-q"], tree),
            ):
                r = subprocess.run(
                    cmd, cwd=cwd, capture_output=True, text=True
                )
                if r.returncode:
                    print(r.stderr, file=sys.stderr)
                    return 2
        free: queue.Queue[Path] = queue.Queue()
        for tree in trees:
            free.put(tree)

        def on_a_tree(job, *args) -> tuple[str, float]:
            tree, start = free.get(), time.monotonic()
            try:
                return job(tree, *args, a.timeout), time.monotonic() - start
            finally:
                free.put(tree)

        with ThreadPoolExecutor(len(trees)) as pool:
            tests = sorted({m["test"] for m in mutants})
            clean = dict(
                zip(
                    tests,
                    pool.map(
                        lambda t: on_a_tree(run_test, t, log(f"clean-{t}")),
                        tests,
                    ),
                    strict=True,
                )
            )
            for test, (state, seconds) in clean.items():
                print(f"unchanged: {state} in {seconds:.0f} s: {test}")

            def judge(m: dict) -> tuple[str, float]:
                if clean[m["test"]][0] != "passed":
                    return "n/a (the test fails on the unchanged tree)", 0.0
                return on_a_tree(plant, m, log(m["name"]))

            for m, (verdict, seconds) in zip(
                mutants, pool.map(judge, mutants), strict=True
            ):
                want = m.get("expect", "killed")
                ok = verdict.split(" (")[0] == want
                unexpected += not ok
                note = "" if ok else f"  <-- expected {want}"
                print(f"{verdict}: {m['name']} [{seconds:.0f} s]{note}")
    finally:
        for tree in trees:
            subprocess.run(
                [*git, "remove", "--force", tree], capture_output=True
            )
    print(f"{len(mutants)} mutants, {unexpected} unexpected verdicts")
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
