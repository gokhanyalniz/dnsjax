r"""Readers for the twin ``(k_z, k_x)`` spectra streams (JAX-free).

Format and conventions: the :mod:`dnsjax_lab.twin.spectra` writer
docstring, which has the two layouts of the reference spectrum
`$E^{(1)}(k_z, k_x)$` (its own ``twin_spectra_ref.bin``, or inside a
pre-split member's ``twin_spectra.bin``, ``includes_ref``).  Summing
``twin_spectra.bin``'s `$E_\Delta(k_z, k_x)$` over its true
(unpadded) modes reproduces ``twin.dat``'s ``E_d``.

:func:`read_twin_spectra` returns either layout the same way: its
``e_ref`` is taken from whichever stream holds the reference, placed
on the difference stream's sample times (both are written from one
``t``, so the match is exact) with ``nan`` rows where the reference
has no sample at that time.  :func:`read_twin_spectra_ref` returns the
reference on its own times.

The readers tolerate a truncated trailing record (a kill mid-write)
and drop the rows a resume repeats
(:func:`dnsjax_lab.analysis.twin.series.kept_rows`).  Each takes
``read_cap``, in MB/s, to read by ``pread`` at most that fast
(:mod:`dnsjax_lab.analysis.streamio`); unset, the process's cap
applies, full speed unless one is set.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from dnsjax_lab.analysis import streamio
from dnsjax_lab.analysis.twin.series import kept_rows

#: Oldest ``twin_spectra.json`` schema this reader understands
#: (``dnsjax_lab.twin.spectra.FORMAT_VERSION`` is the writer's).
MIN_FORMAT_VERSION: int = 1

#: Oldest ``twin_spectra_ref.json`` schema (the writer's is
#: ``dnsjax_lab.twin.spectra.REF_FORMAT_VERSION``).
MIN_REF_FORMAT_VERSION: int = 1


@dataclass(frozen=True)
class TwinSpectraData:
    r"""One twin spectra stream, parsed.

    ``e_delta`` (and ``e_ref``, ``None`` when not recorded) have
    shape ``(n_t, n_kz, n_kx)`` on the true mode grid; ``kz`` /
    ``kx`` are the *physical* wavenumbers (harmonics
    `$\times\, 2\pi/L$`, in the stored axis order); ``meta`` is
    the sidecar dict.
    """

    t: np.ndarray
    e_delta: np.ndarray
    e_ref: np.ndarray | None
    kz: np.ndarray
    kx: np.ndarray
    meta: dict


@dataclass(frozen=True)
class TwinSpectraRefData:
    r"""The reference spectrum on its own sample times.

    ``e_ref`` is ``(n_t, n_kz, n_kx)``; the rest as in
    :class:`TwinSpectraData`, ``meta`` the sidecar it came from.
    """

    t: np.ndarray
    e_ref: np.ndarray
    kz: np.ndarray
    kx: np.ndarray
    meta: dict


def read_stream(
    path: str | Path,
    stem: str,
    floor: int,
    layout: Callable[[dict], np.dtype],
    counts: tuple[str, str],
    limit: streamio.Throttle | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray]:
    """``(records, t, meta, kz, kx)`` of one twin stream.

    The records of one trajectory
    (:func:`dnsjax_lab.analysis.twin.series.kept_rows`).  Refused below
    the format version *floor*.  *layout* gives the record dtype from
    the sidecar, *counts* the sidecar keys of the two wavenumber counts,
    *limit* is the read's throttle
    (:func:`dnsjax_lab.analysis.streamio.throttle`).
    """
    bin_path, json_path = streamio.stream_pair(path, stem)
    if not json_path.is_file():
        raise FileNotFoundError(f"no sidecar {json_path}")
    with open(json_path) as fh:
        meta = json.load(fh)
    version = int(meta.get("format_version", 0))
    if version < floor:
        raise ValueError(
            f"{json_path}: format_version {version} predates the "
            f"reader floor {floor}; re-run with the current writer."
        )

    # A kill mid-write leaves a partial trailing record, never read:
    # the complete prefix is intact (append-only + fsync per flush).
    records = streamio.read_records(bin_path, layout(meta), throttle=limit)
    if records.size == 0:
        raise ValueError(f"{bin_path}: no complete records")
    t = records["t"].astype(np.float64)
    keep = kept_rows(t, str(bin_path))

    waves = []
    for axis, count in zip("zx", counts, strict=True):
        harmonics = np.asarray(meta[f"k{axis}_harmonics"], dtype=np.float64)
        if harmonics.size != int(meta[count]):
            raise ValueError(
                f"{json_path}: {harmonics.size} k{axis}_harmonics do not "
                f"match {count} = {meta[count]}."
            )
        waves.append(2.0 * np.pi / float(meta[f"l{axis}"]) * harmonics)
    return records[keep], t[keep], meta, *waves


def _layout(meta: dict, stem: str) -> np.dtype:
    """The record of ``twin_spectra`` or of ``twin_spectra_ref``."""
    if stem == "twin_spectra_ref":
        names = ["e_ref"]
    else:
        names = ["e_delta"] + (["e_ref"] if meta["includes_ref"] else [])
    shape = int(meta["n2"]), int(meta["n3"])
    return np.dtype(
        [("t", "<f8")] + [(name, meta["value_dtype"], shape) for name in names]
    )


def _read(path: str | Path, stem: str, limit: streamio.Throttle | None):
    """:func:`read_stream` of one of this module's two streams."""
    floor = (
        MIN_REF_FORMAT_VERSION
        if stem == "twin_spectra_ref"
        else MIN_FORMAT_VERSION
    )
    layout = partial(_layout, stem=stem)
    return read_stream(path, stem, floor, layout, ("n2", "n3"), limit)


def on_times(
    t: np.ndarray, t_src: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """*values* (sampled at *t_src*) placed on the times *t*.

    Exact matching -- the twin writers stamp both streams of a pair
    with the same ``t`` -- and a ``nan`` row wherever *t_src* has no
    sample.  Float64.
    """
    out = np.full((t.size, *values.shape[1:]), np.nan)
    index = {float(v): i for i, v in enumerate(t_src)}
    for i, v in enumerate(t):
        j = index.get(float(v))
        if j is not None:
            out[i] = values[j]
    return out


def read_twin_spectra_ref(
    path: str | Path = ".", *, read_cap: float | None = None
) -> TwinSpectraRefData:
    """The reference spectrum of a run directory, in either layout.

    From ``twin_spectra_ref.bin`` when the run has it, else from the
    ``e_ref`` of a pre-split ``twin_spectra.bin``; refused when neither
    holds one (``twin.spectra_ref`` was off).  *path* is the run
    directory or either stream's ``.bin`` / ``.json``; *read_cap*
    (MB/s) caps the read (module docstring).
    """
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    return _read_ref(directory, streamio.throttle(read_cap))


def _read_ref(
    directory: Path, limit: streamio.Throttle | None
) -> TwinSpectraRefData:
    """:func:`read_twin_spectra_ref` of a directory, on a throttle."""
    alone = (directory / "twin_spectra_ref.json").is_file()
    stem = "twin_spectra_ref" if alone else "twin_spectra"
    records, t, meta, kz, kx = _read(directory, stem, limit)
    if "e_ref" not in records.dtype.names:
        raise ValueError(
            f"{directory} carries no reference spectra "
            "(twin.spectra_ref was off)."
        )
    return TwinSpectraRefData(
        t, records["e_ref"].astype(np.float64), kz, kx, meta
    )


def read_twin_spectra(
    path: str | Path = ".", *, read_cap: float | None = None
) -> TwinSpectraData:
    """Read a stream (a run directory, the ``.bin``, or the ``.json``).

    ``e_ref`` comes from whichever layout holds the reference, on the
    difference stream's times (module docstring); ``None`` when the
    run recorded none.  *read_cap* (MB/s) caps both files' reads.
    """
    limit = streamio.throttle(read_cap)
    records, t, meta, kz, kx = _read(path, "twin_spectra", limit)
    directory = streamio.stream_pair(path, "twin_spectra")[0].parent
    if meta["includes_ref"]:
        e_ref = records["e_ref"].astype(np.float64)
    elif (directory / "twin_spectra_ref.json").is_file():
        ref = _read_ref(directory, limit)
        e_ref = on_times(t, ref.t, ref.e_ref)
    else:
        e_ref = None
    return TwinSpectraData(
        t=t,
        e_delta=records["e_delta"].astype(np.float64),
        e_ref=e_ref,
        kz=kz,
        kx=kx,
        meta=meta,
    )


def decorrelation_ratio(
    data: TwinSpectraData, floor: float = 0.0
) -> np.ndarray:
    r"""`$E_\Delta(k) / (2 E^{(1)}(k))$` per record and mode.

    Two fully decorrelated, statistically identical fields give 1
    (the difference of independent fields carries twice the energy
    of each) in every mode without a mean: not at `$(0, 0)$`, where the
    mean flow is common to both and cancels from the difference alone.
    Modes whose reference energy is at or below *floor* return ``nan``
    (empty reference scales carry no decorrelation information).
    Requires a stream written with ``twin.spectra_ref``.
    """
    if data.e_ref is None:
        raise ValueError(
            "the stream carries no reference spectra "
            "(twin.spectra_ref was off)."
        )
    denom = 2.0 * data.e_ref
    out = np.full_like(data.e_delta, np.nan)
    ok = denom > (2.0 * floor)
    out[ok] = data.e_delta[ok] / denom[ok]
    return out
