#!/usr/bin/env python3
r"""Run the solver with a kernel variant, a timed window, a memory watch.

The run is the ordinary one, ``dnsjax`` with the same arguments, started
in this process, which can then do what the command line cannot:

``--arm ARM``
    solve with *ARM*, a variant named as in ``kernel_ab.py`` (``triton``,
    ``triton:4x32:w2``, ``mosaic:2x64``, ...): the warps of a program, the
    trimmed and the shared factors and Mosaic's barriers are no options of
    the solver.
    On a CPU, where no kernel runs, its source is executed instead, which
    checks a command line and is slow.
``--sample-memory [MS]``
    read the allocator of every device each *MS* milliseconds (5 unless
    given) while the solver steps, between the two readings of its clock,
    and print::

        Stepping device memory: peak 1.23 GiB, typical 1.10 GiB (412 samples).

    both of the device whose peak is largest, the typical figure being the
    median.  The solver's own ``Peak device memory`` covers the whole run,
    start-up included.  XLA frees a step's work area once the step is
    launched, for later work on the device runs after it, so that samples
    between launches would miss the area while the device uses it.  Such a
    run therefore sets ``CUDA_LAUNCH_BLOCKING=1`` (NVIDIA only), under which
    each launch waits for its kernel.  A use shorter than the distance of
    two samples can still pass between them.  Take no timing from such a
    run.

``--step-seconds S``
    end the run once its clock has gone *S* seconds, by the solver's own
    stop request.  ``stop.max_wall_time`` counts from the launch, so that a
    slow start would leave little to time.

``node_benchmark.py`` launches all of it through ``--exe``, and records the
memory line.  Without ``--arm`` the script needs nothing of the checkout it
is in, so the interpreter of another one can run it on that solver.

Usage::

    .venv/bin/python lab/scripts/performance/gpu_run.py --arm triton:w2 \
        --sample-memory -- --dist.platform cuda \
        --phys.system plane-couette ...
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import statistics
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def bytes_in_use() -> list[int] | None:
    """What each device's allocator holds; ``None`` without statistics."""
    import jax

    held = [device.memory_stats() for device in jax.local_devices()]
    if not all(held):
        return None
    return [stats["bytes_in_use"] for stats in held]


class Sampler:
    """Samples of :func:`bytes_in_use`, taken by a thread."""

    def __init__(
        self,
        interval_ms: float,
        read: Callable[[], list[int] | None] = bytes_in_use,
    ):
        self._interval, self._read = 1e-3 * interval_ms, read
        self._samples: list[list[int]] = []
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._over.wait(self._interval):
            held = self._read()
            if held is None:
                return
            self._samples.append(held)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._over.set()
        if self._thread.ident is not None:  # a run of one step never starts
            self._thread.join()

    def summary(self) -> str:
        """The line of the module docstring."""
        if not self._samples:
            return "Stepping device memory: no samples (no allocator figures)."
        devices: Sequence[tuple[int, ...]] = list(
            zip(*self._samples, strict=True)
        )
        busiest = max(devices, key=max)
        peak, typical = max(busiest), statistics.median(busiest)
        return (
            f"Stepping device memory: peak {peak / 2**30:.3f} GiB, typical "
            f"{typical / 2**30:.3f} GiB ({len(busiest)} samples)."
        )


@contextlib.contextmanager
def stepping(sampler: Sampler | None, seconds: float | None) -> Iterator[None]:
    """Sample while the solver's clock runs, and stop it after *seconds*."""
    from dnsjax.run_control import RunControl

    opened, closed = RunControl.first_step_done, RunControl.close

    def first_step_done(self: RunControl, *given: object) -> None:
        opened(self, *given)
        if sampler is not None:
            sampler.start()
        if seconds is not None:
            timer = threading.Timer(
                seconds, os.kill, (os.getpid(), signal.SIGUSR1)
            )
            timer.daemon = True
            timer.start()

    def close(self: RunControl, *given: object) -> float | None:
        if sampler is not None:
            sampler.stop()
        return closed(self, *given)

    with (
        mock.patch.object(RunControl, "first_step_done", first_step_done),
        mock.patch.object(RunControl, "close", close),
    ):
        yield


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the solver with a variant of the GPU kernel.",
        allow_abbrev=False,
    )
    ap.add_argument("--arm")
    ap.add_argument(
        "--sample-memory", type=float, nargs="?", const=5.0, metavar="MS"
    )
    ap.add_argument("--step-seconds", type=float, metavar="S")
    args, solver_args = ap.parse_known_args()
    solver_args = [a for a in solver_args if a != "--"]
    if args.sample_memory:  # read when the driver starts, hence here
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    # Nothing below imports a module that reads the parameters: the solver
    # sets them, and configures JAX, before it calls ``run``.
    import dnsjax.__main__ as solver

    arm = None
    if args.arm:
        sys.path[:0] = [str(HERE), str(HERE.parents[2] / "tests")]
        import kernel_ab

        arm = kernel_ab.parse_arm(args.arm)
        if not arm.runs:
            ap.error(f"{args.arm}: {arm.per_lane:g} numbers per lane")
    sampler = Sampler(args.sample_memory) if args.sample_memory else None
    run = solver.run

    def run_so(*given: object) -> object:
        import jax

        with contextlib.ExitStack() as stack:
            if arm is not None:
                on_cpu = jax.default_backend() == "cpu"
                stack.enter_context(kernel_ab.chosen(arm, on_cpu))
            stack.enter_context(stepping(sampler, args.step_seconds))
            return run(*given)

    solver.run = run_so
    status = solver.main(solver_args)
    if sampler is not None:
        print(sampler.summary(), flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
