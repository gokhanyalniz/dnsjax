r"""Buffered text streams of diagnostics (``stats.dat``, ``steps.dat``, ...).

A :class:`DatStream` accumulates rows on the device and appends them to
its file every ``outs.nbuffer`` rows, which avoids a host-device sync per
sample.  A flush is ``fsync``-ed, so flushed rows are on disk at once
(and visible to other clients of a networked filesystem).  Whoever owns
the stream flushes it at the points where the file must be complete
(:mod:`dnsjax.run_control`, "Flush points").

A file starts with a ``#``-commented header row (``t`` and the column
names, :func:`write_dat_header`), then holds whitespace-aligned rows of
``outs.stats_precision`` significant digits, so ``numpy.loadtxt`` reads
it with no extra flags; :func:`dnsjax.analysis.read_dat` also reads one
whose columns changed at a resume.

Importable before JAX is configured: a stream reaches for JAX when it is
made.
"""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from .parameters import params

if TYPE_CHECKING:
    from jax import Array


def write_dat_header(path: Path, columns: list[str], width: int) -> None:
    """Head *path* with a ``#``-commented row naming *columns*.

    Creates the file.  In one that exists (a resume appends to it) it
    writes nothing when the last header row names the same columns, and
    otherwise adds one, so that the rows that follow are never read
    under names that are not theirs: a resume that starts holding a
    bulk velocity records a column its predecessor did not.

    The ``#`` replaces one leading space of the first column's
    padding, so the header stays aligned with rows of *width*
    characters per column.  A reader that wants the column names must
    ``lstrip("#")`` the header line before splitting it.
    """
    if path.exists():
        last = None
        with open(path) as f:
            for line in f:
                if line.startswith("#"):
                    last = line
        if last is not None:
            if last.lstrip("#").split() == columns:
                return
            print(
                f"{path}: this run records other columns than the "
                "rows already there; a new header row names them."
            )
    padded = [
        n.rjust(width - 1 if i == 0 else width) for i, n in enumerate(columns)
    ]
    with open(path, "a") as f:
        f.write("#" + " ".join(padded) + "\n")


def stats_row(stats: Mapping, driving: Mapping) -> "Array":
    """One ``stats.dat`` row: the sorted stats, then the driving.

    Both dicts come back from ``jit`` in sorted key order, and the
    driving is appended rather than merged so it stays the **last**
    column whatever the stats keys are named.
    """
    import jax.numpy as jnp

    return jnp.stack(
        [jnp.asarray(v) for v in stats.values()]
        + [jnp.asarray(v) for v in driving.values()]
    )


class PositiveColumns:
    """Warns, once per column, of a value that must stay positive.

    *meanings* maps a column to what a value of zero or below says about
    the run (``FlowSpec.positive_stats``); columns a row does not hold
    are ignored.  :meth:`warning` only composes the message: the caller
    prints it on the main process.
    """

    def __init__(self, meanings: Mapping[str, str]) -> None:
        self._pending = dict(meanings)

    def warning(self, row: Mapping[str, float], t: float) -> str | None:
        """What to print for *row* at time *t*; ``None`` if nothing new."""
        bad = [c for c in self._pending if c in row and float(row[c]) <= 0]
        if not bad:
            return None
        return "\n".join(
            f"WARNING: {c} = {float(row[c]):.3e} at t = {t:.6g}: "
            f"{self._pending.pop(c)}  This is reported once."
            for c in bad
        )


class DatStream:
    """One buffered ``.dat`` file with the columns ``t`` and *names*.

    Every process makes the stream and calls its methods at the same
    points; the main process alone writes.  :meth:`push` and
    :meth:`flush` return the message of the non-finite check, ``None``
    when all is well and on every other process: the caller aborts the
    run on it.  A flush also prints the warnings of *positive* for the
    rows it writes.
    """

    def __init__(
        self,
        path: str | Path,
        names: Iterable[str],
        positive: PositiveColumns | None = None,
    ) -> None:
        from jax import numpy as jnp

        from .sharding import sharding

        self.path = Path(path)
        self.names = list(names)
        self._positive = positive or PositiveColumns({})
        columns = ["t", *self.names]
        self._digits = params.outs.stats_precision - 1
        self._width = max(
            params.outs.stats_precision + 7, max(len(n) for n in columns)
        )
        self._buffer = jnp.zeros(
            (params.outs.nbuffer, len(self.names)), dtype=sharding.float_type
        )
        self._times: list[float] = []
        self._main: bool = sharding.main_device
        if self._main:
            write_dat_header(self.path, columns, self._width)

    def push(self, values: "Array", t: float) -> str | None:
        """Buffer one row at time *t*; flush, checked, a full buffer."""
        self._buffer = self._buffer.at[len(self._times)].set(values)
        self._times.append(t)
        if len(self._times) == self._buffer.shape[0]:
            return self.flush()
        return None

    def flush(self, check: bool = True) -> str | None:
        """Write the buffered rows durably and empty the buffer.

        With *check* the rows are scanned for non-finite values, after
        the write, so that the offending rows are on disk for a
        post-mortem; the message names the first of them.
        """
        if not self._times:
            return None
        bad = self._write(check) if self._main else None
        self._times.clear()
        return bad

    def _write(self, check: bool) -> str | None:
        import numpy as np

        times, p, width = self._times, self._digits, self._width
        data = np.asarray(self._buffer[: len(times)])
        with open(self.path, "a") as f:
            for t, row in zip(times, data, strict=True):
                f.write(
                    " ".join(f"{v:.{p}e}".rjust(width) for v in (t, *row))
                    + "\n"
                )
            f.flush()
            os.fsync(f.fileno())
        for t, row in zip(times, data, strict=True):
            named = dict(zip(self.names, row, strict=True))
            if (warning := self._positive.warning(named, t)) is not None:
                print(warning, flush=True)
        finite = np.isfinite(data)
        if not check or finite.all():
            return None
        i, j = (int(v) for v in np.argwhere(~finite)[0])
        return (
            f"non-finite diagnostic in {self.path.name}: "
            f"{self.names[j]} = {data[i, j]} at t = {times[i]:.{p}e}"
        )
