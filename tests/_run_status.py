r"""Live runs of the run-status tests, core and lab.

The launched-run machinery both suites' ``test_run_status.py`` share
(the contract they pin: :mod:`dnsjax.run_status`): :class:`Run` watches
a launched run's output while it runs, :func:`check_stopped` judges a
graceful stop, :func:`live_natural` is the natural finish whose initial
snapshot a case of another entry point may start from, :func:`live_stop`
builds a stop case, :func:`live_stall` a stall case that
:func:`check_stalled` judges, :func:`live_self_signal` a case whose run
sends itself SIGTERM, and :func:`run_cases` runs a list of cases and
reports.
"""

from __future__ import annotations

import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import _self_signal
import _stall
from _live import _pump, report

from dnsjax import run_status as rs

BIN = Path(sys.executable).parent

# A box small enough that a step is milliseconds, with no horizon and
# no periodic snapshot: only the stop under test ends the run, and the
# final snapshot is the stop's own.
SOLVER = [
    "--phys.system",
    "plane-couette",
    "--phys.re",
    "400",
    "--res.nx",
    "16",
    "--res.ny",
    "33",
    "--res.nz",
    "16",
    "--init.random_seed",
    "1",
    "--stop.check_laminarization",
    "False",
    "--outs.it_snapshot",
    "0",
    "--outs.it_stats",
    "1",
]
LONG = ["--stop.max_sim_time", "1e6"]
#: A stall case's ``dist.max_stall_time``, in seconds: far above the
#: few milliseconds between two host syncs of the box above.
STALL = 3
#: The closing line every run prints (:class:`dnsjax.run_status.StallWatch`).
LONGEST = "Longest interval between host syncs: "
#: A hang detector, in seconds, for the cases judged by state: such a
#: run ends on its own or fails on what it prints, and only one that
#: does neither meets this bound.
HANG = 600

# Each rank records its pid (``exec`` keeps it), so one rank alone can
# be signalled.
PIDS = """#!/bin/sh
echo $$ > "pid.${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}"
exec "$@"
"""


def fields(path: Path) -> dict[str, str]:
    return rs.read_fields(path)


def end_files(d: Path) -> list[str]:
    return sorted(n for n in (rs.RUNNING, *rs.END_FILES) if (d / n).exists())


class Run:
    """A launched run whose output is watched while it runs.

    *env* adds variables to the launch's environment.
    """

    def __init__(
        self, cmd: list[str], cwd: Path, env: dict[str, str] | None = None
    ) -> None:
        env = {
            **{k: v for k, v in os.environ.items() if k != "XLA_FLAGS"},
            **(env or {}),
        }
        env.update(
            PYTHONUNBUFFERED="1", NO_COLOR="1", DNSJAX_QUIET_STARTUP="1"
        )
        print("+", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.out: list[str] = []
        self.err: list[str] = []
        self.pumps = [
            threading.Thread(target=_pump, args=(src, sink, acc), daemon=True)
            for src, sink, acc in (
                (self.proc.stdout, sys.stdout, self.out),
                (self.proc.stderr, sys.stderr, self.err),
            )
        ]
        for t in self.pumps:
            t.start()

    @property
    def stdout(self) -> str:
        return "".join(self.out)

    @property
    def stderr(self) -> str:
        return "".join(self.err)

    def wait_for(self, text: str, timeout: float = 600) -> None:
        """Block until *text* is in stdout; raise if the run ends first."""
        deadline = time.monotonic() + timeout
        while text not in self.stdout:
            if self.proc.poll() is not None:
                raise AssertionError(
                    f"exited {self.proc.returncode} before {text!r}"
                )
            if time.monotonic() > deadline:
                self.finish(0)
                raise AssertionError(f"no {text!r} within {timeout} s")
            time.sleep(0.2)

    def finish_unless(
        self, failed: Callable[[], bool], what: str, timeout: float = HANG
    ) -> int | None:
        """:meth:`finish`, unless *failed()* comes true first.

        *failed* is polled while the run lives; once it is true the run
        is ended and ``AssertionError(what)`` raised.  ``None``: hung.
        """
        deadline = time.monotonic() + timeout
        while self.proc.poll() is None and time.monotonic() < deadline:
            if failed():
                self.finish(0)
                raise AssertionError(what)
            time.sleep(0.2)
        return self.finish(0 if self.proc.poll() is None else 300)

    def finish(self, timeout: float = 300) -> int | None:
        """Wait for the exit (``None``: hung, then SIGTERM, then killed)."""
        try:
            rc: int | None = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # SIGTERM first: mpirun passes it on to its ranks, where a
            # SIGKILL of mpirun alone can orphan them.
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            rc = None
        for t in self.pumps:
            t.join(timeout=5)
        return rc


def solver(np: int, args: list[str], exe: str = "dnsjax") -> list[str]:
    base = [str(BIN / exe)]
    if np > 1:
        base = ["mpirun", "-np", str(np), "./pids.sh", *base]
        args = ["--dist.np1", str(np), *args]
    return [*base, *args]


def check_stopped(
    d: Path,
    run: Run,
    rc: int | None,
    request: str,
    np: int,
    also: Callable[[Path, str], str | None] | None = None,
) -> None:
    """Check a graceful stop of a run on *np* processes.

    Exit 0 and ``STOPPED``, a final snapshot the last ``stats.dat`` row
    reaches, the closing interval line, every process shut down.

    *also(d, snapshot_name)* adds an entry point's own check of what
    its stop wrote (a failure string, or ``None``).
    """
    if rc is None:
        raise AssertionError("hung after the stop request")
    if rc != 0:
        raise AssertionError(f"exit {rc} after the stop request")
    if end_files(d) != [rs.STOPPED]:
        raise AssertionError(f"status files {end_files(d)}")
    got = fields(d / rs.STOPPED)
    if f"stop requested ({request})" not in got["reason"]:
        raise AssertionError(f"reason {got['reason']!r}")
    snap = got.get("snapshot", "")
    name = snap.split(" ")[0]
    if not name or name == "state00000.tar" or not (d / name).is_file():
        raise AssertionError(f"no final snapshot ({snap!r})")
    if also is not None and (reason := also(d, name)):
        raise AssertionError(reason)
    t_snap = float(snap.split("t = ")[1].split(",")[0])
    rows = [
        ln
        for ln in (d / "stats.dat").read_text().splitlines()
        if not ln.startswith("#")
    ]
    t_last = float(rows[-1].split()[0])
    if abs(t_last - t_snap) > 1e-6 * max(1.0, abs(t_snap)):
        raise AssertionError(
            f"stats.dat ends at t = {t_last}, the snapshot is at {t_snap}"
        )
    if f"Stop requested ({request})" not in run.stdout:
        raise AssertionError("no 'Stop requested' line")
    if LONGEST not in run.stdout:
        raise AssertionError("no closing interval line")
    shutdowns = run.stderr.count("Shutdown at")
    if shutdowns != np:
        raise AssertionError(f"{shutdowns} of {np} processes shut down")


def live_natural(d: Path, ctx: dict) -> None:
    """A run reaching its horizon leaves FINISHED and no RUNNING.

    It runs watched (``dist.max_stall_time``): a watch that never fires
    changes nothing but the closing line.
    """
    args = [*SOLVER, "--stop.max_sim_time", "0.05"]
    run = Run(solver(1, [*args, "--dist.max_stall_time", "PT1M"]), d)
    rc = run.finish()
    assert rc == 0, f"exit {rc}"
    assert end_files(d) == [rs.FINISHED], end_files(d)
    got = fields(d / rs.FINISHED)
    assert "stop.max_sim_time reached" in got["reason"], got
    assert got["exit"] == "0", got
    assert got["snapshot"].startswith("state00001.tar"), got
    line = next(
        (ln for ln in run.stdout.splitlines() if ln.startswith(LONGEST)), ""
    )
    assert line.endswith("(dist.max_stall_time: 60 s)."), line
    ctx["parent"] = d / "state00000.tar"


def live_stop(
    np: int,
    how: str,
    launch: Callable[[dict], tuple[str, list[str]]] | None = None,
    also: Callable[[Path, str], str | None] | None = None,
):
    """A case stopping a live run on *np* processes, by *how*.

    *how*: ``"remove"`` (delete ``RUNNING``), ``"rank1"`` (``SIGUSR1``
    to rank 1 alone) or ``"launched"`` (``SIGUSR1`` to the launched
    process).  *launch(ctx)* gives another entry point and its
    arguments (default: the solver, long-running); *also* is passed to
    :func:`check_stopped`.
    """

    def case(d: Path, ctx: dict) -> None:
        exe, args = (
            ("dnsjax", [*SOLVER, *LONG]) if launch is None else launch(ctx)
        )
        cmd = solver(np, args, exe)
        if np > 1:
            shutil.copy(ctx["pids"], d / "pids.sh")
        run = Run(cmd, d)
        run.wait_for("First iteration over")
        if how == "remove":
            (d / rs.RUNNING).unlink()
            request = "RUNNING removed"
        elif how == "rank1":
            pid = int((d / "pid.1").read_text())
            os.kill(pid, signal.SIGUSR1)
            request = "SIGUSR1"
        else:  # the launched process: the solver, or mpirun
            run.proc.send_signal(signal.SIGUSR1)
            request = "SIGUSR1"
        check_stopped(d, run, run.finish(), request, np, also)

    return case


def _with(args: list[str], flag: str, value: str) -> list[str]:
    """*args* with *flag* given *value*, replaced or appended."""
    args = list(args)
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args += [flag, value]
    return args


def check_stalled(
    d: Path, run: Run, rc: int | None, took: float, np: int
) -> None:
    """Check the end of a run on *np* processes that stalled for good.

    Exit :data:`~dnsjax.run_status.EXIT_STALL` within the watch's
    bounds, *took* seconds after the first step's end; one
    ``TERMINATED`` block naming the stall at the last host sync before
    it; one ``FATAL`` line; no stack dump, and no process shut down
    normally.
    """
    if rc is None:
        raise AssertionError("hung: the stall watch did not end the run")
    if rc != rs.EXIT_STALL:
        raise AssertionError(f"exit {rc}, not {rs.EXIT_STALL}")
    bound = STALL + 2 * _stall.STALL_LAG + _stall.GRACE + 20
    if not STALL - 0.5 <= took <= bound:
        raise AssertionError(
            f"ended {took:.1f} s after the first step, outside "
            f"[{STALL - 0.5}, {bound}] s"
        )
    if end_files(d) != [rs.TERMINATED]:
        raise AssertionError(f"status files {end_files(d)}")
    blocks = (d / rs.TERMINATED).read_text().strip().split("\n\n")
    if len(blocks) != 1:
        raise AssertionError(f"{len(blocks)} TERMINATED blocks")
    got = fields(d / rs.TERMINATED)
    reason = got.get("reason", "")
    if not reason.startswith(
        "dist.max_stall_time exceeded: no host sync for"
    ) or not reason.endswith("it = 20"):
        raise AssertionError(f"reason {reason!r}")
    if got.get("exit") != str(rs.EXIT_STALL):
        raise AssertionError(f"exit line {got.get('exit')!r}")
    process = got.get("process", "")
    if (np > 1) != process.startswith(f"0 of {np} on "):
        raise AssertionError(f"process line {process!r}")
    if not got.get("snapshot", "").startswith("state00000.tar"):
        raise AssertionError(f"snapshot line {got.get('snapshot')!r}")
    fatal = run.stdout.count("FATAL: dist.max_stall_time exceeded")
    if fatal != 1:
        raise AssertionError(f"{fatal} FATAL lines")
    for marker in (
        "Traceback",
        "Timeout (",
        "Stack (most recent call first)",
        "Fatal Python error",
        "Check failure",
        "Process received signal",
        "Shutdown at",
    ):
        if marker in run.stdout or marker in run.stderr:
            raise AssertionError(f"{marker!r} in the output")


def live_stall(
    np: int,
    rank: int,
    helper: Path,
    launch: Callable[[dict], tuple[str, list[str]]] | None = None,
):
    """A case whose stall in a snapshot write the stall watch must end.

    Rank *rank* of *np* stalls for good in the stepping loop's first
    snapshot write.  *helper* runs the entry point with the stall applied
    (``tests/_stall.py``, or the lab's twin-driver helper); *launch* is
    :func:`live_stop`'s, of which only the arguments are used, *helper*
    standing in for the console script (default: the solver's,
    long-running).  The run's periodic snapshot is set to every 20
    steps, and its end judged by :func:`check_stalled`.
    """

    def case(d: Path, ctx: dict) -> None:
        args = [*SOLVER, *LONG] if launch is None else launch(ctx)[1]
        args = _with(args, "--outs.it_snapshot", "20")
        args += ["--dist.max_stall_time", f"PT{STALL}S"]
        cmd = [sys.executable, str(helper)]
        if np > 1:
            shutil.copy(ctx["pids"], d / "pids.sh")
            cmd = ["mpirun", "-np", str(np), "./pids.sh", *cmd]
            args = ["--dist.np1", str(np), *args]
        run = Run([*cmd, *args], d, env={"DNSJAX_TEST_STALL_RANK": str(rank)})
        run.wait_for("First iteration over")
        start = time.monotonic()
        rc = run.finish(timeout=120)
        check_stalled(d, run, rc, time.monotonic() - start, np)

    return case


#: Printed by each driver's flush on a termination signal.
FLUSHED = "Received signal 15;"


def live_self_signal(
    spec: str,
    helper: Path,
    launch: Callable[[dict], tuple[str, list[str]]] | None = None,
):
    """A case whose run sends itself SIGTERM (``tests/_self_signal.py``).

    *spec* is the helper's ``phase:where``; *helper* runs the entry
    point under it (``tests/_self_signal.py``, or the lab's twin-driver
    shim); *launch* is :func:`live_stop`'s, of which only the arguments
    are used (default: the solver's, long-running).  The verdict is the
    run's own end, judged by state: one marker line, exit 143 and one
    ``TERMINATED`` block naming SIGTERM.  A ``SystemExit`` report on
    stderr, an exit CPython discarded, fails the case at once, since a
    run that outlives one need never end.  For the ``loop`` phase the
    handler's flush is checked too: one :data:`FLUSHED` line and
    ``stats.dat`` rows past ``t0``.  Where in the run the exit lands
    after the signal is not judged.
    """
    phase = spec.partition(":")[0]

    def case(d: Path, ctx: dict) -> None:
        args = [*SOLVER, *LONG] if launch is None else launch(ctx)[1]
        run = Run(
            [sys.executable, str(helper), *args],
            d,
            env={"DNSJAX_TEST_SIGNAL": spec},
        )
        rc = run.finish_unless(
            lambda: "SystemExit" in run.stderr,
            "the exit was discarded (a SystemExit report on stderr) and "
            "the run went on",
        )
        if rc is None:
            raise AssertionError(f"no end within {HANG} s")
        marker = _self_signal.MARKER
        sent = [ln for ln in run.stdout.splitlines() if ln.startswith(marker)]
        if sent != [f"{marker} ({phase})"]:
            raise AssertionError(f"marker lines {sent}")
        if "SystemExit" in run.stderr:
            raise AssertionError("a discarded exit was reported")
        if rc != 128 + signal.SIGTERM:
            raise AssertionError(f"exit {rc}")
        if end_files(d) != [rs.TERMINATED]:
            raise AssertionError(f"status files {end_files(d)}")
        blocks = (d / rs.TERMINATED).read_text().strip().split("\n\n")
        if len(blocks) != 1:
            raise AssertionError(f"{len(blocks)} TERMINATED blocks")
        got = fields(d / rs.TERMINATED)
        if got.get("reason") != "signal 15 (SIGTERM)":
            raise AssertionError(f"reason {got.get('reason')!r}")
        if got.get("exit") != "143":
            raise AssertionError(f"exit line {got.get('exit')!r}")
        if phase != "loop":
            return
        flushes = run.stdout.count(FLUSHED)
        if flushes != 1:
            raise AssertionError(f"{flushes} flush lines")
        rows = [
            ln
            for ln in (d / "stats.dat").read_text().splitlines()
            if not ln.startswith("#")
        ]
        if len(rows) < 2 or float(rows[-1].split()[0]) <= float(
            rows[0].split()[0]
        ):
            raise AssertionError(f"stats.dat holds {len(rows)} rows")

    return case


def run_cases(cases: list[tuple[str, Callable]]) -> int:
    """Run *cases* in fresh directories of one temporary tree; report.

    A case is ``(name, f)``: ``f(d)`` for a name starting ``unit_``,
    else ``f(d, ctx)``, where ``ctx`` carries the rank-pid wrapper
    (``"pids"``) and what an earlier case leaves for a later one (the
    natural run's ``"parent"``).
    """
    passed, failures = 0, []
    tmp = Path(tempfile.mkdtemp(prefix="dnsjax_run_status_"))
    ctx: dict = {"pids": tmp / "pids.sh"}
    ctx["pids"].write_text(PIDS)
    ctx["pids"].chmod(ctx["pids"].stat().st_mode | stat.S_IXUSR)
    try:
        for name, case in cases:
            d = tmp / name
            d.mkdir()
            try:
                if name.startswith("unit_"):
                    case(d)
                else:
                    case(d, ctx)
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL  {name}: {exc}")
                failures.append((name, str(exc)))
            else:
                print(f"  PASS  {name}")
                passed += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return report(passed, failures)
