r"""Shared buffered-binary-stream machinery for the twin writers.

The ``dnsjax-twin`` binary streams -- ``twin_spectra*.bin``
(:mod:`dnsjax_lab.twin.spectra`), ``twin_yspectra*.bin`` and
``twin_ybudget.bin`` (:mod:`dnsjax_lab.twin.yspectra`) -- differ only in
*what* they record.  Everything around that is one state machine, the
one of ``extensions.probes.ProbeStream``, written once here: an
on-device buffer of a few records, host-side timestamps, disk I/O and
the sidecar on the main process, index resets on **all** ranks, an
``fsync``-ed append, and a post-write non-finite scan whose message
the driver aborts on.

What a subclass supplies
------------------------
Its own :data:`FORMAT_VERSION`, ``_MATCH_KEYS`` and sidecar dict, per
stream on purpose (a stream's stored *meaning* changes independently
of its siblings'), plus the field table ``((name, shape), ...)``, the
value dtype, the buffer depth and the two paths.

Why the buffer is flat
----------------------
Fields of one stream need not share a shape: ``twin_yspectra`` mixes
`$(3, N_y, n_{k_z})$` and `$(3, N_y, n_{k_x})$` blocks.  The device
buffer is therefore ``(nbuffer, total_flat)`` with per-field offsets,
and the structured record dtype restores the real shapes at write
time, so the indirection leaves the **on-disk layout** that of the
records alone.
"""

import json
import os
import shlex
from pathlib import Path

import numpy as np
from jax import Array
from jax import numpy as jnp

from dnsjax.param_surface import recorded_params_dump
from dnsjax.parameters import params
from dnsjax.sharding import sharding
from dnsjax.snapshot_meta import git_hash, write_sidecar_json


def perturbation_record(twin_values) -> dict:
    """The ``[twin]`` values that drew the perturbation, for a record."""
    names = ("seed", "e0", "smoothness", "wall_smoothness", "wall_confinement")
    return {name: getattr(twin_values, name) for name in names}


def run_sidecar(twin_values) -> dict:
    """The sidecar keys every stream has: the run's box, step, provenance."""
    return {
        "system": params.phys.system,
        "lx": params.geo.lx,
        "lz": params.geo.lz,
        "value_dtype": "<f8" if params.res.double_precision else "<f4",
        "dt": params.step.dt,
        "double_precision": params.res.double_precision,
        "twin": perturbation_record(twin_values),
        "git_hash": git_hash(),
        "params": recorded_params_dump(params),
    }


class BinStream:
    """Buffered binary record stream with a JSON sidecar.

    Construct once, :meth:`record` each sample, and let :meth:`flush`
    run at the run's flush points (:mod:`dnsjax.run_control`); both
    return the non-finite diagnostic message the caller aborts on
    (``None`` when clean).
    """

    def __init__(
        self,
        *,
        fields: tuple[tuple[str, tuple[int, ...]], ...],
        sidecar: dict,
        match_keys: tuple[str, ...],
        bin_path: Path,
        json_path: Path,
        value_dtype: str,
        nbuffer: int,
        float_type=None,
    ) -> None:
        self._fields = fields
        self._match_keys = match_keys
        self._sidecar = sidecar
        self.bin_path = bin_path
        self.json_path = json_path
        self.record_dtype = np.dtype(
            [("t", "<f8")]
            + [(name, value_dtype, shape) for name, shape in fields]
        )
        sizes = [int(np.prod(shape)) for _, shape in fields]
        self._offsets = np.cumsum([0] + sizes)
        self._buffer = jnp.zeros(
            (nbuffer, int(self._offsets[-1])),
            dtype=float_type or sharding.float_type,
        )
        self._nbuffer = nbuffer
        self._ts: list[float] = []
        self._idx: int = 0
        self._open_files()

    def _open_files(self) -> None:
        """Validate/append or create the ``.bin``/``.json`` pair.

        Validation runs identically on every rank (shared
        filesystem); only the main process writes the sidecar.
        """
        if self.bin_path.exists() and not self.json_path.exists():
            raise SystemExit(
                f"[twin] {self.bin_path} exists without its "
                f"{self.json_path.name} sidecar; move it away."
            )
        if self.json_path.exists():
            with open(self.json_path) as f:
                old = json.load(f)
            mismatch = [
                k for k in self._match_keys if old.get(k) != self._sidecar[k]
            ]
            if mismatch:
                raise SystemExit(
                    f"[twin] existing {self.json_path.name} does not "
                    f"match this run (differs in: {', '.join(mismatch)}); "
                    f"move the old {self.bin_path.name}/"
                    f"{self.json_path.name} pair away to start a fresh "
                    "stream."
                )
            n_bytes = (
                self.bin_path.stat().st_size if self.bin_path.exists() else 0
            )
            n_records, rest = divmod(n_bytes, self.record_dtype.itemsize)
            if rest:
                raise SystemExit(self._incomplete(n_records, rest))
            sharding.print(
                f"[twin] appending to {self.bin_path} ({n_records} records)."
            )
        elif sharding.main_device:
            # Atomic: every rank tested ``json_path.exists()`` above,
            # so a path that exists must already be complete
            # (:func:`~dnsjax.snapshot_meta.write_sidecar_json`).
            write_sidecar_json(self.json_path, self._sidecar)

    def _incomplete(self, n_records: int, rest: int) -> str:
        """The refusal of a stream that ends inside a record.

        The sidecar matched, so the record size is this run's, and a run
        killed during an append leaves such a file.  Appending to it
        would misplace every later record; cutting data is left to the
        user, with the command that does it.
        """
        size = self.record_dtype.itemsize
        path = shlex.quote(str(self.bin_path.resolve()))
        return (
            f"[twin] {self.bin_path} ends in an incomplete record ({rest} "
            f"of its {size} B), as a run killed while writing it leaves it. "
            f"Cut the file to the {n_records} whole record(s) before it, "
            "then resume again:\n"
            '  python3 -c "import os, sys; os.truncate(sys.argv[1], '
            f'{n_records * size})" {path}'
        )

    def record(self, values: dict[str, Array], t: float) -> str | None:
        """Buffer one sample; flush when the buffer fills."""
        flat = jnp.concatenate(
            [values[name].reshape(-1) for name, _ in self._fields]
        )
        self._buffer = self._buffer.at[self._idx].set(flat)
        self._ts.append(t)
        self._idx += 1
        if self._idx == self._nbuffer:
            return self.flush()
        return None

    def flush(self, check: bool = True) -> str | None:
        """Append the buffered records durably; reset on all ranks."""
        if self._idx == 0:
            return None
        bad = None
        if sharding.main_device:
            data = np.asarray(self._buffer[: self._idx])
            rec = np.zeros(self._idx, dtype=self.record_dtype)
            rec["t"] = np.asarray(self._ts)
            for i, (name, shape) in enumerate(self._fields):
                block = data[:, self._offsets[i] : self._offsets[i + 1]]
                rec[name] = block.reshape((self._idx, *shape))
            with open(self.bin_path, "ab") as f:
                f.write(rec.tobytes())
                f.flush()
                os.fsync(f.fileno())
            if check:
                bad = self._non_finite(data)
        self._ts.clear()
        self._idx = 0
        return bad

    def _non_finite(self, data: np.ndarray) -> str | None:
        """Name the first non-finite value, mapping the flat offset back."""
        finite = np.isfinite(data)
        if finite.all():
            return None
        row, col = (int(v) for v in np.argwhere(~finite)[0])
        which = int(np.searchsorted(self._offsets, col, side="right") - 1)
        return (
            f"non-finite {self.bin_path.stem} value in "
            f"{self._fields[which][0]} at t = {self._ts[row]:.6e}"
        )
