#!/usr/bin/env python3
r"""When a stepping run ends, and how it closes (``run_control``).

Drives a :class:`dnsjax.run_control.RunControl` through a loop of
scripted steps -- each hands it a corrector error and an iteration
count per state, and an ``E'`` -- inside a real
:class:`~dnsjax.run_status.RunStatus`, on one CPU device and without a
solver.  Checks

1. **the ways a run ends**, each with its printed line, its outcome and
   its exit code: the horizon, counted from ``init.t0``; the time
   budget and a stop request, polled before the first step and at the
   checks; a failed corrector, but not a fixed iteration count's error;
   a laminarized state;
2. **the error between two checks**: a spike there ends the run at the
   next check, one after the last check ends it at the close, and a
   checked interval leaves nothing behind for the next; with two states
   the larger error counts, whichever state has it;
3. **the abort on a non-finite value** in an error, in ``E'``, in a
   statistic, in a flushed row and in a row of the initial state: one
   ``FATAL`` line, every stream flushed once more, unchecked and in
   order, exit code 3, the reason in ``TERMINATED``;
4. **the flushes**: in the order given, after the first step and at the
   end, and on a termination signal even while a program is traced;
5. **the clocks**: the first step and its flush stay out of the timed
   seconds, a run of one step has none, and the closing line names the
   longest interval between two syncs.

The wiring of the two loops around it is checked by the scripts that
launch them (``test_run_status.py``, ``test_run_hooks.py``,
``test_wall_time_stop.py``).

Run::

    uv run python tests/test_run_control.py
"""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _one_device  # noqa: E402
from _live import report  # noqa: E402

_one_device.configure(
    phys={"system": "kolmogorov", "re": 100.0},
    res={"nx": 8, "ny": 8, "nz": 8},
)

import jax  # noqa: E402
from jax import numpy as jnp  # noqa: E402

from dnsjax.parameters import params  # noqa: E402
from dnsjax.run_control import RunControl  # noqa: E402
from dnsjax.run_status import (  # noqa: E402
    EXIT_CORRECTOR,
    EXIT_NON_FINITE,
    FINISHED,
    STOPPED,
    TERMINATED,
    Outcome,
    RunStatus,
)

DT = 0.25  # exact in binary, so the step counts are
SMALL = 1e-9  # below TOL
TOL = 1e-6
SPIKE = 1e-2


class Stream:
    """A buffered stream that reports *bad* at its next checked flush.

    Like the real ones it is reset before it reports, reads its buffer
    from the device, and takes *seconds* to write the first time.
    """

    def __init__(
        self,
        name: str,
        log: list,
        bad: str | None = None,
        seconds: float = 0.0,
    ) -> None:
        self.name, self.log = name, log
        self.bad, self.seconds = bad, seconds
        self.buffer = jnp.ones(3)

    def flush(self, check: bool = True) -> str | None:
        self.log.append((self.name, check, float(jnp.sum(self.buffer))))
        time.sleep(self.seconds)
        self.seconds = 0.0
        bad, self.bad = self.bad, None
        return bad if check else None


class Field:
    """A state still being computed: notes who waited for it."""

    def __init__(self, waited: list) -> None:
        self.waited = waited

    def block_until_ready(self) -> None:
        self.waited.append(self)


class Run:
    """A scripted run: its control and status, and what it left."""

    control: RunControl
    status: RunStatus
    seconds: float | None = None
    outcome: Outcome | None = None
    exit: int | str | None = None  # of an abort
    record = ""  # the final status file
    text = ""

    def __init__(self) -> None:
        self.flushes: list = []
        self.waited: list[Field] = []


def drive(
    errors: Sequence[Sequence[float]] = (),
    *,
    energies: Sequence[float] | None = None,
    make: Callable[[list], Sequence] = lambda log: (),
    verdicts: Sequence[str | None] = (),
    before: Callable[[int, Run], None] = lambda it, run: None,
    settings: dict | None = None,
    **options,
) -> Run:
    """Run the loop a driver writes, over scripted steps.

    Step ``i`` books *errors*``[i]`` (one per state; :data:`SMALL` past
    the end) and ``i + 1`` iterations per state, and its state is its
    ``E'``, *energies*``[i]``.  *make* builds the streams on the log,
    *before* runs ahead of step ``i``, and *settings* are the parameters
    of the case, by dotted name, put back afterwards.
    """
    settings = {
        "stop.max_sim_time": 12 * DT,
        "stop.check_laminarization": energies is not None,
        "step.corrector_tolerance": TOL,
        "outs.it_error_check": 5,
        **(settings or {}),
    }
    old = {}
    for name, value in settings.items():
        section, key = name.split(".")
        old[name] = getattr(getattr(params, section), key)
        setattr(getattr(params, section), key, value)

    def energy(state):
        assert energies is not None, "E' was read with the check off"
        return state

    run, out = Run(), io.StringIO()
    n_states = len(options.get("states", ("",)))
    with tempfile.TemporaryDirectory() as tmp:
        run.status = RunStatus(directory=tmp)
        try:
            with contextlib.redirect_stdout(out), run.status as status:
                control = run.control = RunControl(
                    time.perf_counter_ns(), status, energy, **options
                )
                control.start(make(run.flushes), verdicts)
                it, t = params.init.it0, params.init.t0
                while control.running(t):
                    i = it - params.init.it0
                    if i == 1:
                        fields = [Field(run.waited) for _ in range(n_states)]
                        control.first_step_done(t, it, *fields)
                    before(i, run)
                    step = errors[i] if i < len(errors) else [SMALL] * n_states
                    state = jnp.asarray(energies[i] if energies else 1.0)
                    t += DT
                    it += 1
                    control.book(
                        [jnp.asarray(e) for e in step],
                        [jnp.asarray(i + 1, jnp.int32)] * n_states,
                    )
                    control.check(t, it, state)
                control.stop(t, it)
                run.seconds = control.close(t, it)
                run.outcome = status.outcome = control.finish(t, it)
        except SystemExit as exc:
            run.exit = exc.code
        finally:
            for name in (FINISHED, STOPPED, TERMINATED):
                if (Path(tmp) / name).exists():
                    run.record = (Path(tmp) / name).read_text()
            for name, value in old.items():
                section, key = name.split(".")
                setattr(getattr(params, section), key, value)
    run.text = out.getvalue()
    return run


def expect_end(run: Run, status: str, reason: str, steps: int) -> None:
    assert run.exit is None, f"exited {run.exit}: {run.text}"
    assert run.outcome.status == status, run.outcome
    assert reason in run.outcome.reason, run.outcome
    assert run.control.n_steps == steps, run.control.n_steps


def expect_abort(run: Run, reason: str) -> None:
    assert run.exit == EXIT_NON_FINITE, f"exit {run.exit}: {run.text}"
    fatal = [ln for ln in run.text.splitlines() if ln.startswith("FATAL")]
    assert fatal == [f"FATAL: {reason}; aborting."], fatal
    assert reason in run.record, run.record


def three(bad: str | None = None) -> Callable[[list], Sequence]:
    """Streams ``a``, ``b`` (reporting *bad*) and ``c``, one absent."""
    return lambda log: (
        Stream("a", log),
        None,
        Stream("b", log, bad),
        Stream("c", log),
    )


def flushed(run: Run) -> str:
    """The flushes as ``a`` (checked) and ``a-`` (unchecked)."""
    return " ".join(f"{n}" + ("" if ok else "-") for n, ok, _ in run.flushes)


# ── The ways a run ends ─────────────────────────────────────────────


def test_horizon() -> None:
    run = drive(
        settings={
            "init.t0": 100.0,
            "init.it0": 7,
            "stop.max_sim_time": 4 * DT,
        },
        make=three(),
        loop="scripted steps",
    )
    expect_end(run, FINISHED, "stop.max_sim_time reached", 4)
    assert run.outcome.exit_code == 0
    assert "Stopping at t = 1.010000e+02 (init.t0" in run.text, run.text
    assert "Started scripted steps at" in run.text
    assert "Stopped scripted steps at" in run.text
    assert run.control.corrections == 1 + 2 + 3 + 4
    assert run.control.first_corrections == 1
    assert flushed(run) == "a b c a b c", flushed(run)


def test_horizon_from_zero_is_not_announced() -> None:
    assert "Stopping at" not in drive().text


def test_no_time_takes_no_step() -> None:
    run = drive(settings={"stop.max_wall_time": timedelta(0)})
    expect_end(run, FINISHED, "stop.max_wall_time reached", 0)
    assert run.seconds is None and "First iteration" not in run.text


def test_time_runs_out_at_a_check() -> None:
    run = drive(
        before=lambda i, run: time.sleep(0.1 if i == 2 else 0),
        settings={"stop.max_wall_time": timedelta(seconds=0.1)},
    )
    expect_end(run, FINISHED, "stop.max_wall_time reached", 5)


def test_request() -> None:
    def before(i, run):
        if i == 6:
            run.status.running.unlink()

    run = drive(before=before)
    expect_end(run, STOPPED, "stop requested (RUNNING removed)", 10)
    assert "Stop requested (RUNNING removed) at t=2.5, it=10." in run.text


def test_laminarized() -> None:
    run = drive(
        energies=[1.0] * 7 + [1e-12] * 5,
        settings={"stop.laminarization_threshold": 1e-9},
    )
    expect_end(run, FINISHED, "laminarized", 10)
    assert (
        "Laminarized: E' = 1.000e-12 < 1.000e-09 at t=2.5, it=10." in run.text
    ), run.text


# ── The corrector error ─────────────────────────────────────────────


def test_spike_between_checks() -> None:
    run = drive([[SMALL], [SPIKE]])
    expect_end(run, TERMINATED, "corrector failed to converge", 5)
    assert run.outcome.exit_code == EXIT_CORRECTOR
    assert (
        "Corrector failed to converge in the steps up to t=1.25, it=5: "
        "max error 1.000e-02 (c=5 on the last step)." in run.text
    ), run.text


def test_checks_count_from_the_start() -> None:
    run = drive([[SPIKE]], settings={"init.it0": 3})
    expect_end(run, TERMINATED, "corrector failed to converge", 5)


def test_spike_after_the_last_check() -> None:
    run = drive([[SMALL]] * 11 + [[SPIKE]])
    expect_end(run, TERMINATED, "corrector failed to converge", 12)
    assert run.control.last_error == SPIKE


def test_fixed_count_is_no_verdict() -> None:
    # The first interval's spike must be gone from the last one's.
    run = drive(
        [[SPIKE], *[[SMALL]] * 7, [3 * TOL]],
        settings={"step.corrector_iterations": 2},
    )
    expect_end(run, FINISHED, "stop.max_sim_time reached", 12)
    assert run.control.last_error == 3 * TOL, run.control.last_error
    assert (
        "Corrector ran its fixed 2 iterations; the largest final "
        "correction norm in the steps up to t=3.0, it=12 is 3.000e-06, "
        "above step.corrector_tolerance (1.000e-06)." in run.text
    ), run.text


def test_either_state_counts() -> None:
    for errors in ([SPIKE, SMALL], [SMALL, SPIKE]):
        for at, steps in ((1, 5), (11, 12)):
            run = drive(
                [[SMALL, SMALL]] * at + [errors],
                states=("reference", "perturbed"),
            )
            expect_end(run, TERMINATED, "corrector failed", steps)
            assert "max error 1.000e-02.\n" in run.text, run.text
            assert run.control.corrections == steps * (steps + 1)
            assert run.control.first_corrections == 2


def test_nan_after_the_last_check_is_left_to_the_statistics() -> None:
    run = drive([[SMALL]] * 11 + [[math.nan]])
    expect_end(run, FINISHED, "stop.max_sim_time reached", 12)
    assert "Corrector" not in run.text, run.text
    assert math.isnan(run.control.last_error)


# ── The abort ───────────────────────────────────────────────────────


def test_nonfinite_error() -> None:
    run = drive([[SMALL], [math.nan], [SMALL]], make=three())
    expect_abort(
        run,
        "non-finite corrector error (nan) in the steps up to "
        "t = 1.250000e+00, it = 5",
    )
    assert flushed(run) == "a b c a- b- c-", flushed(run)


def test_nonfinite_error_names_the_state() -> None:
    run = drive([[SMALL, math.inf]], states=("reference", "perturbed"))
    expect_abort(
        run,
        "non-finite corrector error (inf) in the perturbed state in the "
        "steps up to t = 1.250000e+00, it = 5",
    )


def test_nonfinite_energy() -> None:
    run = drive(energies=[math.nan] * 12)
    expect_abort(
        run,
        "non-finite perturbation energy E' (nan) at t = 1.250000e+00, it = 5",
    )


def test_nonfinite_row() -> None:
    run = drive(make=three("b is nan"))
    expect_abort(run, "b is nan")
    assert flushed(run) == "a b a- b- c-", flushed(run)


def test_nonfinite_initial_row() -> None:
    run = drive(make=three("later"), verdicts=(None, "first", "second"))
    expect_abort(run, "first")
    assert flushed(run) == "a- b- c-", flushed(run)
    assert "Started" not in run.text


def test_nonfinite_statistics() -> None:
    fine = {"D": jnp.ones(()), "I": jnp.zeros(())}
    broken = {**fine, "E": jnp.asarray(math.nan), "I": jnp.asarray(math.inf)}
    for args, reason in (
        (("initial", 0.5), "initial statistic(s) I, E at t = 5.000000e-01"),
        (
            ("final", 0.5, 3),
            "final statistic(s) I, E at t = 5.000000e-01, it = 3",
        ),
    ):

        def before(i, run, when=args[0], at=args[1:]):
            run.control.require_finite(when, fine, *at)
            run.control.require_finite(when, broken, *at)

        run = drive(before=before, make=three())
        expect_abort(run, f"non-finite {reason}")
        assert flushed(run) == "a- b- c-", flushed(run)


# ── The signal, the clocks ──────────────────────────────────────────


def test_signal_flush_while_tracing() -> None:
    # The action a real signal would run, inside a trace.  ``b`` has a
    # non-finite row, which must not turn the termination into an abort.
    actions: list = []

    def before(i, run):
        if i == 0:

            @jax.jit
            def interrupted(x):
                actions[-1](15)
                return x + 1

            interrupted(jnp.ones(3))

    register = RunStatus.on_termination_signal
    RunStatus.on_termination_signal = lambda _, action: actions.append(action)
    try:
        run = drive(make=three("unseen"), before=before)
    finally:
        RunStatus.on_termination_signal = register
    expect_end(run, FINISHED, "stop.max_sim_time reached", 12)
    assert flushed(run) == "a- b- c- a b c a b c", flushed(run)
    assert "Received signal 15; buffers flushed, exiting.\n" in run.text


def test_clock_waits_for_every_state() -> None:
    # Async dispatch: the first step may still be running.
    assert len(set(drive().waited)) == 1
    run = drive([[SMALL] * 2], states=("reference", "perturbed"))
    assert len(set(run.waited)) == 2, run.waited


def test_clock_leaves_out_the_first_step() -> None:
    pause = 0.4
    run = drive(
        before=lambda i, run: time.sleep(pause if i == 0 else 0),
        make=lambda log: (Stream("a", log, seconds=pause),),
    )
    alive = float(run.text.split("alive for ")[1].split("s.")[0])
    assert run.seconds is not None and 0 < run.seconds < pause / 2, run.seconds
    assert alive >= 2 * pause, alive


def test_one_step_has_no_timing() -> None:
    run = drive(settings={"stop.max_sim_time": DT}, make=three())
    expect_end(run, FINISHED, "stop.max_sim_time reached", 1)
    assert run.seconds is None
    assert "Longest interval" not in run.text and "Peak" not in run.text
    assert flushed(run) == "a b c", flushed(run)


def test_longest_interval() -> None:
    run = drive(before=lambda i, run: time.sleep(0.2 if i == 7 else 0))
    assert "from it = 5 to 10" in run.text, run.text
    # The last stretch is measured too, up to the close.
    run = drive(before=lambda i, run: time.sleep(0.2 if i == 11 else 0))
    assert "from it = 10 to 12" in run.text, run.text


def main() -> int:
    tests = {n: f for n, f in globals().items() if n.startswith("test_")}
    passed, failures = 0, []
    for name, test in tests.items():
        try:
            test()
        except Exception as exc:
            traceback.print_exc()
            failures.append((name, f"{type(exc).__name__}: {exc}"))
        else:
            passed += 1
            print(f"  PASS  {name}", flush=True)
    return report(passed, failures)


if __name__ == "__main__":
    sys.exit(main())
